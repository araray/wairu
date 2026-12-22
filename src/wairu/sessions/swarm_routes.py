"""Model grants for review workers and their durable admission records."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass

from wairu.router import EFFORTS
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.deferred_tools import validate_swarm_tool_schema
from wairu.sessions.journal import contract_digest

SWARM_POOL_VERSION = 5
SWARM_SCOPED_ROLES_VERSION = 6
SWARM_WRITER_ROLES_VERSION = 7
SWARM_TOOL_SCHEMA_VERSION = 8
SWARM_ROLE_VERSIONS = (4, SWARM_POOL_VERSION, SWARM_SCOPED_ROLES_VERSION, SWARM_WRITER_ROLES_VERSION)
OPERATOR_REPLAY_SCOPE = 1
SWARM_DESTINATION_CHANGED = "swarm_destination_changed"
_POOL_NAME = re.compile(r"[\w.-]+")


class RouteEvidenceError(ValueError):
    """A completion lacks the route evidence required for its tool calls and answer."""


class WorkerRouteChanged(ValueError):
    """The configured route no longer matches a worker's approved route."""


def split_route(grant: str) -> tuple[str, str]:
    if not isinstance(grant, str) or not re.fullmatch(r"[\w.-]+/[^?#\s]+", grant):
        raise ValueError("A swarm route must be a configured PROVIDER/MODEL")
    provider, model = grant.split("/", 1)
    return provider, model


def split_worker_route(grant: str) -> tuple[str, str, str | None]:
    if not isinstance(grant, str):
        raise ValueError("Choose a configured PROVIDER/MODEL for the worker")
    base, separator, query = grant.partition("?")
    provider, model = split_route(base)
    if not separator:
        return provider, model, None
    key, equals, effort = query.partition("=")
    if key != "effort" or not equals or effort not in EFFORTS:
        raise ValueError("Use one supported ?effort=LEVEL after the worker model")
    return provider, model, effort


def worker_grant(provider: str, model: str, effort: str | None) -> str:
    base = f"{provider}/{model}"
    return f"{base}?effort={effort}" if effort else base


def pool_grant(grant: str) -> str | None:
    if not isinstance(grant, str) or not grant.startswith("pool:"):
        return None
    name = grant.removeprefix("pool:")
    if not _POOL_NAME.fullmatch(name):
        raise ValueError("Use a configured pool name after pool:")
    return name


def canonical_worker_route(reference: str) -> str:
    """Accept operator route syntax and retain the existing grant spelling."""
    if not isinstance(reference, str):
        raise ValueError("Choose a configured INSTANCE:MODEL or pool:NAME for the worker")
    if pool_grant(reference) is not None:
        return reference
    canonical = re.sub(r"^([\w.-]+):", r"\1/", reference, count=1)
    split_worker_route(canonical)
    return canonical


def guarded_pool_names(client) -> tuple[str, ...]:
    """List public pool names from an already loaded guarded routing client."""
    if getattr(client, "supports_guarded_chat_pools", False) is not True:
        return ()
    return _pool_names(client.routing)


def configured_guarded_pool_names(config_path) -> tuple[str, ...]:
    """Discover configured pools without opening provider or storage clients."""
    from llmcore.api import LLMCore

    if (getattr(LLMCore, "supports_guarded_chat_pools", False) is not True
            or getattr(LLMCore, "supports_optional_default_provider", False) is not True):
        return ()
    return _pool_names(configured_pool_routing(config_path))


def configured_pool_routing(config_path, *, load_dotenv_file=False):
    """Parse the profile used by a detached coordinator, without opening clients."""
    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError
    from llmcore.routing import RoutingManager

    from wairu.config import llmcore_config_path

    try:
        config = LLMCore.load_config(llmcore_config_path(config_path), load_dotenv_file=load_dotenv_file)
        return RoutingManager(None, config=config)
    except (LLMCoreError, OSError, ValueError):
        raise ValueError("Could not read configured provider pools.") from None


def _pool_names(routing) -> tuple[str, ...]:
    return tuple(sorted(name for name in routing.pools() if isinstance(name, str) and _POOL_NAME.fullmatch(name)))


@dataclass(frozen=True)
class MemberRoute:
    grant: str
    provider: str  # Adapter identity used in the producer's usage envelope.
    instance: str | None = None
    destination_revision: str | None = None
    listed_effort: bool = False
    openrouter_quote: dict | None = None
    openrouter_policy_scope: str | None = None

    def __post_init__(self):
        grant_instance, grant_model, effort = split_worker_route(self.grant)
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("Missing swarm route provider identity")
        if self.instance is not None:
            if not isinstance(self.instance, str) or not re.fullmatch(r"[\w.-]+", self.instance):
                raise ValueError("Invalid configured swarm instance")
        if self.destination_revision is not None and (
            not self.instance or not isinstance(self.destination_revision, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.destination_revision)
        ):
            raise ValueError("Invalid native swarm destination revision")
        if type(self.listed_effort) is not bool or (self.listed_effort and not (self.instance and effort)):
            raise ValueError("Listed worker effort requires a pinned instance and effort")
        scope = self.openrouter_policy_scope
        if scope is not None and (
            self.provider != "openrouter" or not self.instance
            or not isinstance(scope, str) or not re.fullmatch(r"[0-9a-f]{64}", scope)
        ):
            raise ValueError("Invalid pinned OpenRouter routing policy")
        if self.openrouter_quote is not None:
            from llmcore.providers.openrouter_spending import OpenRouterTextQuote

            quote = OpenRouterTextQuote.from_record(self.openrouter_quote)
            if not (quote.local_tools and self.destination_revision and effort == getattr(quote, "reasoning_effort", None)
                    and (self.provider, self.instance, grant_model) == (quote.provider, quote.configured_instance, quote.model)
                    and grant_instance == self.instance):
                raise ValueError("Managed OpenRouter coding requires a pinned local-function quote")

    @property
    def model(self) -> str:
        return split_worker_route(self.grant)[1]

    @property
    def target(self) -> str:
        instance, model, _ = split_worker_route(self.grant)
        return f"{instance}:{model}#{self.instance or instance}"

    def request_options(self) -> dict:
        _, _, effort = split_worker_route(self.grant)
        options: dict = {"target": self.target, "provider_name": self.provider, "model_name": self.model}
        if self.openrouter_quote is not None:
            from llmcore.providers.openrouter_spending import OpenRouterTextQuote

            options["openrouter_quote"] = OpenRouterTextQuote.from_record(self.openrouter_quote)
            return options
        if self.listed_effort:
            options["reasoning_effort"] = effort
        elif effort is not None:
            # Guarded native streams require effort to travel on the pinned target.
            options["target"] = f"{self.target}?effort={effort}"
            if self.provider == "deepseek":
                options["thinking"] = {"type": "disabled" if effort == "none" else "enabled"}
        return options

    def record(self) -> dict[str, str | bool | dict]:
        return {
            "grant": self.grant,
            "provider": self.provider,
            **({"instance": self.instance} if self.instance else {}),
            **({"destination_revision": self.destination_revision} if self.destination_revision else {}),
            **({"listed_effort": True} if self.listed_effort else {}),
            **({"openrouter_quote": self.openrouter_quote} if self.openrouter_quote is not None else {}),
            **({"openrouter_policy_scope": self.openrouter_policy_scope} if self.openrouter_policy_scope else {}),
        }

    def destination_bindings(self) -> dict[str, str]:
        if self.destination_revision:
            return {f"{self.provider}:{self.model}#{self.instance}": self.destination_revision}
        return {}

    def supports_guarded_tool_cutoff(self, client) -> bool:
        supports = getattr(client, "can_recover_guarded_tool_cutoff", None)
        return self.openrouter_quote is None and callable(supports) and supports(self.target) is True


WorkerRoute = MemberRoute | CodingPool


def worker_startup_providers(config_path, routes: list[str | WorkerRoute]) -> tuple[str, ...]:
    """Collect the named instances the detached coordinator can use."""
    providers = []
    pools = set()
    for route in routes:
        if isinstance(route, CodingPool):
            providers.extend(offer["instance"] for offer in route.offers)
        elif isinstance(route, MemberRoute) and route.instance:
            providers.append(route.instance)
        else:
            grant = route.grant if isinstance(route, MemberRoute) else route
            if name := pool_grant(grant):
                pools.add(name)
            else:
                providers.append(split_worker_route(grant)[0])
    if pools:
        from llmcore.routing.models import Target

        configured = configured_pool_routing(config_path, load_dotenv_file=True).pools()
        for name in sorted(pools):
            if name not in configured:
                raise ValueError(f"Unknown guarded chat pool {name!r}")
            for spec in configured[name]:
                target = Target.parse(spec)
                providers.append(target.instance or target.provider)
    return tuple(dict.fromkeys(providers))


def read_member_route(record: dict) -> WorkerRoute:
    if isinstance(record, dict):
        fields = set(record)
        if "openrouter_policy_scope" in fields and record["openrouter_policy_scope"] is None:
            raise ValueError("Missing saved OpenRouter routing policy scope")
        native = fields - {"listed_effort", "openrouter_policy_scope"}
        if native == {"grant", "provider", "instance", "destination_revision", "openrouter_quote"} and (
            record["openrouter_quote"] is not None and ("listed_effort" not in record or record["listed_effort"] is True)
        ):
            return MemberRoute(**record)
        if native in ({"grant", "provider"}, {"grant", "provider", "instance"},
                      {"grant", "provider", "instance", "destination_revision"}) and (
            "listed_effort" not in record or record["listed_effort"] is True
        ):
            return MemberRoute(**record)
        if fields == {"grant", "pool"} and (name := pool_grant(record["grant"])):
            return CodingPool.from_record(name, record["pool"])
    raise ValueError("Invalid swarm member route record")


def workflow_review_route_records(review):
    return review.get("member_routes", [review["route"]] * len(review["files"]))


async def verify_worker_efforts(client, routes) -> None:
    """Confirm provider-listed levels before writing a new swarm admission."""
    required = {
        (route.instance, route.model, split_worker_route(route.grant)[2])
        for route in routes if isinstance(route, MemberRoute) and route.listed_effort and route.openrouter_quote is None
    }
    if not required:
        return
    from wairu.repl.model_catalog import native_openrouter_efforts
    from wairu.repl.route_picker import model_effort_choices

    listings = await native_openrouter_efforts(client, {(instance, model) for instance, model, _ in required})
    for instance, model, effort in sorted(required):
        choices = model_effort_choices(client, instance, model, advertised=listings.get((instance, model)) or ())
        if effort not in choices:
            raise ValueError(f"Worker effort {effort} is no longer listed for {instance}:{model} ({', '.join(choices)}).")


def pinned_route(route: WorkerRoute | None) -> bool:
    return isinstance(route, CodingPool) or (isinstance(route, MemberRoute) and route.instance is not None)


def swarm_route_digest(routes, sources) -> str:
    return contract_digest({
        "routes": [route.record() if route is not None else None for route in routes],
        "continuations": [
            {key: source[key] for key in ("agent_id", "source_id", "generation")} for source in sources
        ],
    })


def swarm_manifest_version(opened: dict):
    version = opened.get("version")
    return opened.get("worker_tool_schema_profile") if version == SWARM_TOOL_SCHEMA_VERSION else version


def manifest_routes(opened: dict) -> list[WorkerRoute | None]:
    raw_version = opened.get("version")
    if type(raw_version) is not int:
        raise ValueError("Unsupported swarm receipt version")
    if raw_version == SWARM_TOOL_SCHEMA_VERSION:
        if not (opened.get("worker_checkpoint") or opened.get("worker_transport")):
            raise ValueError("Swarm tool schema budgets require recorded workers")
        items = opened.get("items")
        validate_swarm_tool_schema(opened.get("worker_tool_schema"), len(items) if isinstance(items, list) else 0)
    elif {"worker_tool_schema", "worker_tool_schema_profile"} & opened.keys():
        raise ValueError("Unsupported Swarm tool schema profile")
    version = swarm_manifest_version(opened)
    if type(version) is not int or version not in (1, 2, 3, *SWARM_ROLE_VERSIONS):
        raise ValueError("Unsupported swarm receipt version")
    if version < SWARM_POOL_VERSION and "pool_binding" in opened:
        raise ValueError("Swarm pool binding requires a pool-capable roster")
    pooled = version == SWARM_POOL_VERSION or "pool_binding" in opened
    if (not pooled and (version == 1 or (version in SWARM_ROLE_VERSIONS and "continuations" not in opened))
            and "member_routes" not in opened and "inherited_worker_route" not in opened):
        return []
    records = opened.get("member_routes")
    if (
        version not in (2, 3, *SWARM_ROLE_VERSIONS)
        or not isinstance(records, list)
        or not isinstance(opened.get("items"), list)
        or len(records) != len(opened["items"])
        or not records
    ):
        raise ValueError("Invalid swarm route manifest")
    routes = []
    from wairu.sessions.swarm_continuations import continuation_records

    continuing = len(continuation_records(opened))
    for pos, record in enumerate(records):
        if version >= 3 and pos >= continuing and record is None:
            routes.append(None)
        else:
            route = read_member_route(record)
            if isinstance(route, CodingPool) and not pooled:
                raise ValueError("Worker pools require a pool binding")
            if isinstance(route, MemberRoute):
                managed = bool(opened.get("worker_transport") and opened.get("budget_id") and route.provider == "openrouter")
                if managed != (route.openrouter_quote is not None):
                    raise ValueError("A managed OpenRouter worker requires its admitted endpoint quote and guarded budget")
            if pos < continuing and not pinned_route(route):
                raise ValueError("A continuing worker requires its original configured route")
            routes.append(route)
    if pooled and (
        "fork" in opened or not any(isinstance(route, CodingPool) for route in routes)
        or not all(pinned_route(route) for route in routes)
        or opened.get("pool_binding") != contract_digest({"member_routes": records})
    ):
        raise ValueError("Invalid swarm pool binding")
    if "fork" in opened:
        history = opened["fork"]
        first = routes[0]
        if not isinstance(history, dict) or first is None or not first.instance or any(r != first for r in routes):
            raise ValueError("Invalid inherited swarm route")
        if (history.get("instance"), history.get("provider"), history.get("model")) != (
            first.instance,
            first.provider,
            first.model,
        ):
            raise ValueError("Forked worker route differs from its admitted parent")
    if "inherited_worker_route" in opened:
        from wairu.sessions.tool_routes import ToolRoute

        inherited = ToolRoute.from_receipt(opened["inherited_worker_route"])
        fresh = routes[continuing:]
        if (
            not inherited or not fresh
            or {"fork", "worker_preset", "operator_submission", "worker_transport"} & opened.keys()
            or any(not isinstance(route, MemberRoute) or route.instance != inherited.instance
                   or route.grant != worker_grant(inherited.instance, inherited.model, None) for route in fresh)
        ):
            raise ValueError("Fresh workers differ from the inherited parent route")
    return routes


def operator_recovery_routes(opening: dict, selected: list[dict]) -> list[WorkerRoute]:
    """Use the original bootstrap for batches with whole-configuration pins."""
    if opening.get("worker_replay_scope") == OPERATOR_REPLAY_SCOPE:
        return [read_member_route(member["requested_route"]) for member in selected]
    if "worker_preset" in opening:
        return [read_member_route(route) for route in opening["worker_preset_routes"]]
    return [route for route in manifest_routes(opening) if route is not None]


def worker_replay_config(config: dict, route: WorkerRoute) -> dict:
    """Bind model, provider and shared request settings for a pinned worker."""
    instances = {offer["instance"] for offer in route.offers} if isinstance(route, CodingPool) else {route.instance}
    return {
        **config,
        "providers": {name: value for name, value in config["providers"].items() if name.lower() in instances},
        "llmcore": {key: value for key, value in config["llmcore"].items()
                    if key not in {"default_provider", "default_model"}},
        "worker_route": route.record(),
        "worker_replay_scope": OPERATOR_REPLAY_SCOPE,
    }


class RoutedWorkerSlots:
    """Prefer the least represented waiting route whenever a worker slot opens."""

    def __init__(self, routes: list[WorkerRoute | None], limit: int):
        self.limit = limit
        self.pending = {
            i: r.grant if isinstance(r, CodingPool) else (r.instance or r.provider, r.model) if r else None
            for i, r in enumerate(routes, 1)
        }
        self.active = Counter()
        self.changed = asyncio.Condition()

    @asynccontextmanager
    async def slot(self, ordinal: int):
        route = self.pending[ordinal]
        acquired = False

        def eligible():
            if self.active.total() >= self.limit:
                return False
            first = min(self.pending, key=lambda i: (self.active[self.pending[i]], i))
            return ordinal == first

        try:
            async with self.changed:
                await self.changed.wait_for(eligible)
                del self.pending[ordinal]
                self.active[route] += 1
                acquired = True
                self.changed.notify_all()
            yield
        finally:
            async with self.changed:
                self.pending.pop(ordinal, None)
                if acquired:
                    self.active[route] -= 1
                self.changed.notify_all()
