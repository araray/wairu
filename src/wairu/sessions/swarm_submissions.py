"""Read-only swarm batches submitted by the operator without a parent model call."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.swarm_continuations import (
    continuation_records,
    continued_source_pins,
    current_member,
    member_ref,
)
from wairu.sessions.swarm_routes import MemberRoute, manifest_routes, pool_grant, split_route

_FIELDS = {
    "description", "prompt_template", "items", "resume_agent_ids",
    "model", "member_models", "role", "member_roles",
    "preset", "worker", "member_workers",
}
_EXPLICIT_CHOICES = {"model", "member_models", "role", "member_roles"}
_MAX_MANIFEST = 1024 * 1024
_READERS = {"list_dir", "glob", "grep", "read_file_lines", "read_file"}


def _unique_keys(pairs, label):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate {label} manifest key {key!r}")
        result[key] = value
    return result


def _nonfinite(value, label):
    raise ValueError(f"Invalid JSON value {value} in {label} manifest")


def read_manifest(path: Path, label: str):
    with path.open("rb") as stream:
        content = stream.read(_MAX_MANIFEST + 1)
    if len(content) > _MAX_MANIFEST:
        raise ValueError(f"A {label} manifest must be at most 1 MiB")
    try:
        return json.loads(content.decode("utf-8"), object_pairs_hook=lambda pairs: _unique_keys(pairs, label),
                          parse_constant=lambda value: _nonfinite(value, label))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Use a UTF-8 JSON {label} manifest") from exc


def read_submission(path: Path, *, preset: str | None = None) -> dict:
    return validate_submission(read_manifest(path, "swarm"), preset=preset)


def _manifest_route(value: str) -> str:
    if pool_grant(value) is not None:
        return value
    canonical = re.sub(r"^([\w.-]+):", r"\1/", value, count=1)
    split_route(canonical)
    return canonical


def validate_submission(args, *, preset: str | None = None) -> dict:
    from wairu.plugins.swarm import _review_inputs

    if not isinstance(args, dict) or args.keys() - _FIELDS:
        raise ValueError("Use a JSON object with supported swarm manifest fields: " + ", ".join(sorted(_FIELDS)))
    if "preset" in args and (not isinstance(args["preset"], str) or not args["preset"].strip()):
        raise ValueError("preset must be a nonempty swarm preset selector")
    if preset is not None:
        if "preset" in args and args["preset"] != preset:
            raise ValueError("The manifest preset differs from --preset")
        args["preset"] = preset
    if "preset" in args:
        if args.keys() & _EXPLICIT_CHOICES:
            raise ValueError("Choose a swarm preset or explicit model and role fields")
    elif args.keys() & {"worker", "member_workers"}:
        raise ValueError("Named workers require a swarm preset")
    items, _, instructions = _review_inputs(
        args.get("description"), args.get("prompt_template"), args.get("items", []), args.get("resume_agent_ids", {}),
    )
    if "resume_agent_ids" in args:
        args["resume_agent_ids"] = instructions
    for common, per_member in (("model", "member_models"), ("role", "member_roles"), ("worker", "member_workers")):
        if not args.keys() & {common, per_member}:
            continue
        if not items or (common in args and per_member in args):
            raise ValueError(f"Choose either {common} or {per_member} for fresh items")
        if common in args:
            if not isinstance(args[common], str) or not args[common].strip():
                raise ValueError(f"{common} must be a nonempty string")
        elif (not isinstance(args[per_member], list) or len(args[per_member]) != len(items)
              or any(not (isinstance(value, str) and value.strip()) and not (common == "role" and value is None)
                     for value in args[per_member])):
            raise ValueError(f"Supply one {common} per fresh item in {per_member}")
    if "model" in args:
        args["model"] = _manifest_route(args["model"])
    if "member_models" in args:
        args["member_models"] = [_manifest_route(route) for route in args["member_models"]]
    try:
        # Refuse escaped lone surrogates before interacting with any model or journal.
        json.dumps(args, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("A swarm manifest must contain valid Unicode text") from exc
    return args


def operator_parent(workspace: str) -> str:
    return "operator-swarm-" + contract_digest({"workspace": workspace})[:24]


@dataclass(frozen=True)
class OperatorSubmission:
    batch: str
    sha256: str
    tower_plan: dict | None = None
    readers: dict | None = None
    destinations: dict | None = None
    source_pins: list | None = None

    @classmethod
    def bind(cls, workspace, request_id, args, budget, *, readers=None, destinations=None, source_pins=None):
        key = uuid.UUID(request_id).hex if request_id is not None else uuid.uuid4().hex
        batch = contract_digest({"parent": operator_parent(workspace), "request_id": key})[:32]
        ordered = {**args}
        if "resume_agent_ids" in args:
            ordered["resume_agent_ids"] = list(args["resume_agent_ids"].items())
        request = {"arguments": ordered, "budget": budget}
        if readers is not None:
            request.update(readers=readers, destinations=destinations)
        if source_pins is not None:
            request["source_pins"] = source_pins
        return cls(batch, contract_digest(request), readers=readers, destinations=destinations, source_pins=source_pins)

    def record(self):
        if self.tower_plan is not None:
            return {"version": 2, "sha256": self.sha256, "tower": self.tower_plan}
        if self.readers is not None:
            return {"version": 3, "sha256": self.sha256, "readers": self.readers, "destinations": self.destinations,
                    **({"source_pins": self.source_pins} if self.source_pins is not None else {})}
        return {"version": 1, "sha256": self.sha256}


def valid_reader_grants(workspace, readers):
    return (isinstance(readers, dict) and bool(readers) and readers.keys() <= _READERS
            and all(isinstance(roots, list) and roots and all(
                isinstance(root, str) and Path(root).is_absolute() and Path(root).is_relative_to(workspace)
                and ".." not in Path(root).parts for root in roots
            ) and roots == sorted(set(roots)) for roots in readers.values()))


def operator_admission(body, workspace):
    if "operator_submission" not in body:
        return None
    marker = body["operator_submission"]
    if isinstance(marker, dict) and marker.get("version") == 2:
        from wairu.sessions.tower_missions import validate_launch

        validate_launch(body, workspace, marker)
        return marker
    if (not isinstance(marker, dict) or type(marker.get("version")) is not int or marker["version"] not in (1, 3)
            or marker.keys() - ({"source_pins"} if marker["version"] == 3 else set())
               != ({"version", "sha256", "readers", "destinations"} if marker["version"] == 3 else {"version", "sha256"})
            or not isinstance(marker["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", marker["sha256"])
            or body.get("session_id") != operator_parent(workspace)
            or not body.get("member_routes") or not (body.get("worker_checkpoint") or body.get("worker_transport"))
            or any(field in body for field in ("parent_effect", "member_worktrees", "fork", "peer_group", "peer_messages",
                                               "task_board", "wake_request", "nested_reviewers"))):
        raise ValueError("Invalid operator swarm admission")
    if marker["version"] == 3:
        if not valid_reader_grants(workspace, marker["readers"]) or body.get("policy", {}).get("readers") != marker["readers"]:
            raise ValueError("The background swarm exceeds its admitted reader scope")
        destinations = marker["destinations"]
        routes = manifest_routes(body)
        if (not isinstance(destinations, dict) or not all(isinstance(r, MemberRoute) and r.instance for r in routes)
                or destinations.keys() != {route.grant for route in routes}
                or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in destinations.values())
                or any(route.destination_revision and route.destination_revision != destinations[route.grant] for route in routes)):
            raise ValueError("The background swarm differs from its admitted destinations")
        if marker.get("source_pins", []) != continued_source_pins(continuation_records(body)):
            raise ValueError("The background swarm differs from its approved continuation sources")
    return marker


def operator_manifest(journal, workspace, batch, *, submission=None):
    try:
        with journal.transaction() as db:
            row = db.execute(
                """SELECT p.workspace,p.parent,p.category,e.kind,e.body FROM streams p
                   JOIN events e ON e.stream=p.id AND e.seq=1 WHERE p.id=?""",
                (batch,),
            ).fetchone()
    except (FileNotFoundError, UninitializedJournal):
        return None
    if row is None:
        return None
    if (row["workspace"], row["parent"], row["category"], row["kind"]) != (
        workspace, operator_parent(workspace), "swarm", "batch.opened",
    ):
        raise ValueError("No operator swarm exists at that address in this workspace")
    body = json.loads(row["body"])
    marker = operator_admission(body, workspace)
    if marker is None:
        raise ValueError("Invalid operator swarm admission")
    if submission is not None and marker != submission.record():
        raise ValueError("This request ID already names a different swarm submission")
    return body


def fresh_routes(args, config):
    if not args.get("items"):
        return []
    if "member_models" in args:
        return args["member_models"]
    if "model" not in args:
        settings = config.get("wairu", {})
        provider = settings.get("default_provider")
        model = settings.get("default_model")
        if not provider or not model:
            raise ValueError("Select a configured model as PROVIDER/MODEL in the swarm manifest")
        args["model"] = f"{provider}/{model}"
    return [args["model"]]


def _operator_worker(journal, workspace, worker):
    parent = operator_parent(workspace)
    try:
        batch, ordinal = member_ref(current_member(journal, workspace, parent, worker))
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No source operator swarm in this workspace") from None
    opening = operator_manifest(journal, workspace, batch)
    if opening is None:
        raise ValueError("No source operator swarm in this workspace")
    choices = manifest_routes(opening)
    if ordinal > len(choices) or not choices[ordinal - 1]:
        raise ValueError("The source worker has no admitted route")
    return opening, choices[ordinal - 1]


def continuation_routes(journal, workspace, instructions):
    return [_operator_worker(journal, workspace, worker)[1].grant for worker in instructions]


def bind_operator_follow(journal, workspace, args, request_id):
    """Bind a follow-up to the saved scope without resolving an already admitted request again."""
    if request_id is not None:
        batch = OperatorSubmission.bind(workspace, request_id, args, None).batch
        if replay := operator_manifest(journal, workspace, batch):
            marker = replay["operator_submission"]
            budget = replay.get("budget_id")
            return budget, OperatorSubmission.bind(
                workspace, request_id, args, budget, readers=marker.get("readers"),
                destinations=marker.get("destinations"), source_pins=marker.get("source_pins"),
            )
    worker, = args["resume_agent_ids"]
    opening, _ = _operator_worker(journal, workspace, worker)
    if opening["operator_submission"]["version"] == 2:
        raise ValueError("Use a read-only operator review worker with swarm follow")
    if opening["operator_submission"]["version"] == 3:
        from wairu.sessions.swarm_follow_up import scoped_follow_up

        follow = scoped_follow_up(journal, workspace, args["resume_agent_ids"])
        return follow.budget, follow.submission(workspace, request_id, args)
    budget = opening.get("budget_id")
    return budget, OperatorSubmission.bind(workspace, request_id, args, budget)


def workspace_reader_roots(config, workspace):
    configured = config.get("allowed_dirs", [])
    if not isinstance(configured, list) or not all(isinstance(root, str) and root.strip() for root in configured):
        raise ValueError("Reader allowed_dirs must be a list of paths")
    roots = set()
    for root in configured or [str(workspace)]:
        path = Path(root).expanduser().resolve()
        if workspace.is_relative_to(path):
            roots.add(str(workspace))
        elif path.is_relative_to(workspace):
            roots.add(str(path))
    return sorted(roots)


def _reader_roots_still_granted(granted, allowed):
    return all(Path(root).resolve() == Path(root) and any(Path(root).is_relative_to(a) for a in allowed)
               for root in granted)


async def operator_swarm(client, journal, workspace, config, runtime, *, routes, budget, roles, worker_preset=None,
                         worktrees=None, tower_survey_only=False, allow_peers=False, reader_grants=None):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_READS
    from wairu.sessions.tool_dispatch import ToolDispatcher

    settings = config.get("wairu", {})
    if reader_grants is not None and (worktrees or not valid_reader_grants(workspace, reader_grants)):
        raise ValueError("Invalid background swarm reader grants")
    tools = []
    plugins = [("files", FilesPlugin)] if worktrees else [("files", FilesPlugin), ("shell", ShellPlugin)]
    if tower_survey_only:
        plugins = []
    names = WORKTREE_READS | WORKTREE_EDITS if worktrees else _READERS
    for name, plugin_type in plugins:
        section = settings.get("plugins", {}).get(name, {})
        if worktrees:
            if not section.get("enabled", True):
                raise ValueError("Tower writers require the native files plugin")
        else:
            roots = workspace_reader_roots(section, Path(workspace))
            if not roots:
                continue
            section = {**section, "allowed_dirs": roots}
        plugin = plugin_type(section)
        await plugin.initialize()
        for tool in plugin.get_tools():
            if tool.name not in names:
                continue
            if reader_grants is not None:
                granted = reader_grants.get(tool.name)
                if not granted:
                    continue
                if not await asyncio.to_thread(_reader_roots_still_granted, granted, plugin.allowed_dirs):
                    raise ValueError("The configured reader roots have changed")
                reader = copy(plugin)
                reader.allowed_dirs = granted
                tool = replace(tool, handler=getattr(reader, tool.name))
            tools.append(tool)
    allowed = None
    if worktrees:
        from wairu.personas import default_persona_name, resolve_persona

        persona = default_persona_name(config)
        allowed = resolve_persona(persona, config).tool_allow if persona else None
    dispatcher = ToolDispatcher(client, operator_parent(workspace), tools=tools, coding_loop=True, tool_allow=allowed)
    workers = SubagentsPlugin(settings.get("subagents", {}))
    await workers.initialize()
    workers.set_llmcore(client)
    workers.configure_parent(dispatcher=dispatcher)
    scoped, policy = workers.review_scope()
    if reader_grants is not None and policy["readers"] != reader_grants:
        raise ValueError("The configured swarm readers have changed")
    if not tower_survey_only and not scoped:
        raise ValueError("There are no granted readers in this workspace")
    swarm = LocalSwarm(dispatcher, workers, journal=journal, runtime=runtime,
                       worker_compaction_config=settings.get("swarm_compaction", {}))
    await asyncio.to_thread(swarm.set_enabled, True, budget_id=budget, routes=routes, roles=roles,
                            guarded_streams=budget is not None, worker_preset=worker_preset, worktree_grants=worktrees,
                            allow_peers=allow_peers)
    return swarm


def bootstrap_route(routes):
    """Use an admitted native route to initialize llmcore without sending a request."""
    direct = [split_route(route) for route in routes if not pool_grant(route)]
    return direct[0] if direct else (None, None)
