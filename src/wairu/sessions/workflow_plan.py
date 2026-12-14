"""Compile an explicitly typed Grimoire ritual into an immutable workflow graph."""

from __future__ import annotations

import json
import re
from graphlib import CycleError, TopologicalSorter

from wairu.sessions.coding_program_contract import (
    ACP_PROGRAM_WORKFLOW_VERSION,
    ACP_VERSIONED_PROGRAM_WORKFLOW_VERSION,
    PROGRAM_EDITOR_MODES,
    PROGRAM_TOOLS,
    PROGRAM_WORKFLOW_VERSION,
    VERSIONED_PROGRAM_EDITOR,
    valid_owner,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.program_sandbox import MAX_PROGRAM_BYTES
from wairu.sessions.workflow_review_policy import (
    DEFAULT_REVIEW_MEMBERS,
    PEER_WAIT,
    STREAM_IDLE,
    validate_review_profile,
)

MAX_STEPS = 32
MAX_DEFINITION_BYTES = 128 * 1024
MAX_WORKFLOW_JOBS = 4
READ = "files.read_file_lines"
GLOB = "files.glob"
GIT_CHANGED = "git.changed_files"
INDEX_RANKED = "index.ranked_files"
PATCH = "files.patch_file"
ASK = "model.ask"
REVIEW = "swarm.review"
PRESENT = "artifacts.present"
COUNCIL = "council.review"
PROGRAM = "program.run"
MAX_PROGRAM_CALLS = 16
MAX_PLAN_PROGRAM_CALLS = 128
MAPPED_FILE_TOOLS = frozenset({READ, PATCH, PRESENT})
MAPPED_MODEL_TOOLS = frozenset({ASK, COUNCIL})
COUNCIL_POLICY_PLAN_VERSION = 16
SWARM_PROFILE_PLAN_VERSION = 17
SWARM_BUDGET_WAIT_PLAN_VERSION = 18
SWARM_ROLE_PLAN_VERSION = 19
SWARM_ROUTE_PLAN_VERSION = 20
SWARM_ENGINE_PLAN_VERSION = 21
SWARM_SOURCE_PLAN_VERSION = 22
SWARM_STREAM_IDLE_PLAN_VERSION = 23
COLLECTION_OUTPUTS = {"count": int, "items": list, "text": str}
MAX_MAPPED_ITEMS = 16
MAX_MAPPED_CALLS = 128
ROSTER_TOOLS = frozenset({GLOB, GIT_CHANGED, INDEX_RANKED})
OUTPUT_TYPES = {
    READ: {"path": str, "revision": str, "text": str, "truncated": bool},
    GLOB: {"files": list, "count": int},
    GIT_CHANGED: {"files": list, "count": int, "base": str, "head": str, "omitted": int},
    INDEX_RANKED: {"files": list, "count": int, "search_id": str, "ranking_sha256": str, "omitted": int},
    PATCH: {"path": str, "revision": str},
    ASK: {
        "text": str,
        "provider": str,
        "instance": str,
        "model": str,
        "prompt_tokens": int,
        "completion_tokens": int,
    },
    REVIEW: {"batch": str, "count": int, "text": str},
    PRESENT: {"artifact": str, "bytes": int, "revision": str, "media_type": str, "label": str},
    COUNCIL: {"council": str, "rounds": int, "status": str, "recommendation": str, "text": str},
    PROGRAM: {"result": dict, "text": str, "count": int},
}
GIT_ARGUMENTS = {
    "base": {"type": "string", "required": True},
    "head": {"type": "string", "required": True},
    "path": {"type": "string"},
}
INDEX_ARGUMENTS = {
    "search_id": {"type": "string", "required": True},
    "path": {"type": "string"},
    "limit": {"type": "integer"},
}
MODEL_ARGUMENTS = {
    "instruction": {"type": "string", "required": True},
    "evidence": {"type": "string"},
}
REVIEW_ARGUMENTS = {
    "description": {"type": "string", "required": True},
    "prompt_template": {"type": "string", "required": True},
    "items": {"type": "array", "required": True},
    "role": {"type": "string"},
    "member_roles": {"type": "array"},
    "route": {"type": "string"},
    "member_routes": {"type": "array"},
    "engine": {"type": "string"},
    "member_engines": {"type": "array"},
    "source": {"type": "string"},
}
REVIEW_SELECTORS = {"role", "member_roles", "route", "member_routes", "engine", "member_engines", "source"}
PRESENT_ARGUMENTS = {
    "path": {"type": "string", "required": True},
    "label": {"type": "string"},
    "expected_revision": {"type": "string"},
}
COUNCIL_ARGUMENTS = {
    "question": {"type": "string", "required": True},
    "options": {"type": "array", "required": True},
    "evidence": {"type": "string"},
    "require_recommendation": {"type": "boolean"},
}
PROGRAM_ARGUMENTS = {
    "path": {"type": "string", "required": True},
    "source": {"type": "string", "required": True},
    "tools": {"type": "array", "required": True},
    "inputs": {"type": "object"},
    "max_calls": {"type": "integer"},
    "timeout_seconds": {"type": "integer"},
}
_TYPES = {"string": str, "integer": int, "boolean": bool}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")


def _name(value: object) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _names(values: object) -> bool:
    return (
        isinstance(values, list)
        and all(_name(value) for value in values)
        and len(set(values)) == len(values)
    )


def _size(value: dict) -> int:
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def map_argument(tool: str) -> str:
    return "evidence" if tool in MAPPED_MODEL_TOOLS else "path"


def _graph(ritual, schemas: dict) -> dict[str, dict]:
    if not 1 <= len(ritual.steps) <= MAX_STEPS:
        raise ValueError(f"A workflow needs between 1 and {MAX_STEPS} steps")
    graph = {}
    for step in ritual.steps:
        extra = step.model_extra or {}
        if not _name(step.id) or step.id in graph:
            raise ValueError("Workflow step IDs must be unique identifiers")
        if (
            set(extra) != {"wairu"}
            or step.spell is not None
            or step.when is not None
            or step.conjure
            or step.output
        ):
            raise ValueError(f"Step {step.id} needs a typed wairu block")
        spec = extra["wairu"]
        if not isinstance(spec, dict) or set(spec) - {
            "tool",
            "arguments",
            "needs",
            "exports",
            "when",
            "for_each",
            "collect",
            "item_budget_nusd",
        }:
            raise ValueError(f"Step {step.id} has an invalid wairu block")
        tool = spec.get("tool")
        if not isinstance(tool, str) or tool not in schemas:
            raise ValueError(f"Step {step.id} uses an unavailable workflow tool")
        arguments, exports, needs = (
            spec.get("arguments"),
            spec.get("exports", []),
            spec.get("needs", []),
        )
        schema = schemas[tool]
        if (
            not isinstance(arguments, dict)
            or not arguments.keys() <= schema.keys()
            or any(arg.get("required") and name not in arguments for name, arg in schema.items())
        ):
            raise ValueError(f"Step {step.id} has missing or unsupported arguments")
        if (
            not _names(exports)
            or not set(exports) <= OUTPUT_TYPES[tool].keys()
            or not _names(needs)
        ):
            raise ValueError(f"Step {step.id} has invalid dependencies or exports")
        mapped = "for_each" in spec
        mapped_model = mapped and tool in MAPPED_MODEL_TOOLS
        collect = spec.get("collect", [])
        budget = spec.get("item_budget_nusd")
        if mapped_model:
            if type(budget) is not int or not 0 < budget <= 2**63 - 1:
                raise ValueError(f"Step {step.id} needs a positive item_budget_nusd")
        elif "item_budget_nusd" in spec:
            raise ValueError(f"Step {step.id} can set item_budget_nusd only for mapped model calls or councils")
        if mapped:
            binding = arguments.get(map_argument(tool))
            if (
                tool not in MAPPED_FILE_TOOLS | MAPPED_MODEL_TOOLS
                or not isinstance(binding, dict) or set(binding) != {"item"}
                or binding["item"] is not True
                or "expected_revision" in arguments or not _names(collect)
                or not set(collect) <= COLLECTION_OUTPUTS.keys()
            ):
                raise ValueError(f"Step {step.id} needs a supported mapped tool and a roster-bound {map_argument(tool)}")
        elif "collect" in spec:
            raise ValueError(f"Step {step.id} can collect results only from a mapped roster")
        graph[step.id] = {
            "id": step.id,
            "tool": tool,
            "arguments": dict(arguments),
            "exports": exports,
            "needs": needs,
            "when": spec.get("when", True),
            **({"for_each": spec["for_each"], "collect": collect} if mapped else {}),
            **({"item_budget_nusd": budget} if mapped_model else {}),
        }
    return graph


def _value_type(value, inputs: dict, graph: dict, dependencies: set[str]) -> type:
    if not isinstance(value, dict):
        return type(value)
    if set(value) == {"input"} and _name(value["input"]) and value["input"] in inputs:
        return type(inputs[value["input"]])
    if set(value) == {"step", "output"} and _name(value["step"]) and _name(value["output"]):
        source = graph.get(value["step"])
        mapped = source is not None and "for_each" in source
        if source is not None and value["output"] in source["collect" if mapped else "exports"]:
            dependencies.add(value["step"])
            return (COLLECTION_OUTPUTS if mapped else OUTPUT_TYPES[source["tool"]])[value["output"]]
    raise ValueError(
        "Workflow reference must select an input or an explicitly exported step output"
    )


def _condition(condition, inputs: dict, graph: dict, dependencies: set[str]) -> None:
    if type(condition) is bool:
        return
    if isinstance(condition, dict) and set(condition) in (
        {"value", "equals"},
        {"value", "contains"},
    ):
        kind = _value_type(condition["value"], inputs, graph, dependencies)
        if "contains" in condition and kind is str and isinstance(condition["contains"], str):
            return
        if "equals" in condition and kind in _TYPES.values() and type(condition["equals"]) is kind:
            return
    raise ValueError("A condition needs a boolean, typed equality, or text containment")


def _discovery_roster(value, graph, dependencies):
    if (
        not isinstance(value, dict) or set(value) != {"step", "output"}
        or not _name(value["step"]) or value["output"] != "files"
        or (source := graph.get(value["step"])) is None
        or source["tool"] not in ROSTER_TOOLS or "files" not in source["exports"]
    ):
        raise ValueError("Use an explicitly exported files.glob list, git.changed_files list or index.ranked_files list")
    dependencies.add(value["step"])


def plan_version(
    steps: list[dict], *, model: bool, jobs: int = 1,
    program_owner: dict | None = None, program_editor: str | None = None, council: dict | None = None,
    swarm_review: dict | None = None,
    review_roles: dict | None = None, review_routes: dict | None = None, review_engines: dict | None = None,
) -> int:
    if type(jobs) is not int or not 1 <= jobs <= MAX_WORKFLOW_JOBS:
        raise ValueError(f"Workflow concurrency must be between 1 and {MAX_WORKFLOW_JOBS}")
    tools = {step["tool"] for step in steps}
    if program_editor is not None and (program_owner is None or program_editor not in PROGRAM_EDITOR_MODES):
        raise ValueError("An editor program requires an exact coding owner and editor mode")
    if program_owner is not None:
        if not valid_owner(program_owner) or len(steps) != 1 or tools != {PROGRAM} or model or jobs != 1:
            raise ValueError("A coding program needs an exact owner and one isolated step")
        if program_editor == VERSIONED_PROGRAM_EDITOR:
            return ACP_VERSIONED_PROGRAM_WORKFLOW_VERSION
        return ACP_PROGRAM_WORKFLOW_VERSION if program_editor else PROGRAM_WORKFLOW_VERSION
    if swarm_review is not None:
        if REVIEW not in tools or not model:
            raise ValueError("Workflow Swarm capacity requires a review step and model authority")
        validate_review_profile(swarm_review)
    stream_idle = swarm_review is not None and STREAM_IDLE in swarm_review
    role_steps = any(step["tool"] == REVIEW and {"role", "member_roles"} & step["arguments"].keys() for step in steps)
    if role_steps or review_roles is not None:
        if (not role_steps or not model or not isinstance(review_roles, dict)
                or review_roles.keys() != {"system", "bindings"}
                or not isinstance(review_roles["system"], str) or not review_roles["system"].strip()
                or not isinstance(review_roles["bindings"], dict)):
            raise ValueError("Workflow review roles require a pinned Grimoire catalog")
    route_steps = any(step["tool"] == REVIEW and {"route", "member_routes"} & step["arguments"].keys() for step in steps)
    if route_steps or review_routes is not None:
        if REVIEW not in tools or not model or not isinstance(review_routes, dict) or not review_routes:
            raise ValueError("Workflow reviewer routes require pinned model grants")
    engine_steps = any(step["tool"] == REVIEW and {"engine", "member_engines"} & step["arguments"].keys() for step in steps)
    source_steps = any(step["tool"] == REVIEW and "source" in step["arguments"] for step in steps)
    if engine_steps or review_engines is not None:
        if (not engine_steps or not model or not isinstance(review_engines, dict)
                or "lite" not in review_engines or review_engines["lite"] is not None
                or review_engines.keys() - {"lite", "darwin"}
                or ("darwin" in review_engines and (
                    not isinstance(review_engines["darwin"], dict)
                    or review_engines["darwin"].get("workflow_reader") is not True
                ))):
            raise ValueError("Workflow reviewer engines require pinned engine bindings")
        if not stream_idle:
            return SWARM_SOURCE_PLAN_VERSION if source_steps else SWARM_ENGINE_PLAN_VERSION
    if stream_idle:
        return SWARM_STREAM_IDLE_PLAN_VERSION
    if source_steps:
        return SWARM_SOURCE_PLAN_VERSION
    if review_routes is not None:
        return SWARM_ROUTE_PLAN_VERSION
    if role_steps:
        return SWARM_ROLE_PLAN_VERSION
    if swarm_review is not None:
        return SWARM_BUDGET_WAIT_PLAN_VERSION if PEER_WAIT in swarm_review else SWARM_PROFILE_PLAN_VERSION
    if COUNCIL in tools and (
        "generation_policy" in (council or {}).get("roster", {})
        or any(step["tool"] == COUNCIL and "require_recommendation" in step["arguments"] for step in steps)
    ):
        return COUNCIL_POLICY_PLAN_VERSION
    if PROGRAM in tools:
        return 12
    if any("for_each" in step and step["tool"] in MAPPED_MODEL_TOOLS for step in steps):
        return 11
    if INDEX_RANKED in tools:
        return 10
    if GIT_CHANGED in tools:
        return 9
    if any("for_each" in step for step in steps):
        return 8
    if GLOB in tools:
        return 7
    if jobs > 1:
        return 6
    if COUNCIL in tools:
        return 5
    if PRESENT in tools:
        return 4
    if REVIEW in tools:
        return 3
    return 2 if model else 1


def mapped_call_limit(steps):
    limit = sum("for_each" in step for step in steps) * MAX_MAPPED_ITEMS
    if limit > MAX_MAPPED_CALLS:
        raise ValueError(f"A workflow can reserve at most {MAX_MAPPED_CALLS} mapped calls")
    return limit


def program_call_limit(steps):
    limit = sum(step["arguments"]["max_calls"] for step in steps if step["tool"] == PROGRAM)
    if limit > MAX_PLAN_PROGRAM_CALLS:
        raise ValueError(f"A workflow can reserve at most {MAX_PLAN_PROGRAM_CALLS} program calls")
    return limit


def _review_selectors(arguments, inputs, graph, dependencies, limit, *, field):
    member_field = f"member_{field}s"
    if field in arguments:
        if member_field in arguments:
            raise ValueError(f"Use either {field} or {member_field} in a workflow review")
        selectors = [arguments[field]]
    elif member_field in arguments:
        selectors = arguments[member_field]
        items = arguments["items"]
        if (not isinstance(selectors, list) or not 1 <= len(selectors) <= limit
                or (isinstance(items, list) and len(selectors) != len(items))):
            raise ValueError(f"{member_field} requires one {field} or null per reviewed file")
    else:
        return None
    selected = []
    for value in selectors:
        if value is None and member_field in arguments:
            continue
        if ((isinstance(value, dict) and "step" in value)
                or _value_type(value, inputs, graph, dependencies) is not str):
            raise ValueError(f"Workflow reviewer {field}s must come from the ritual or operator inputs")
        selected.append(bound_value(value, inputs, {}))
    return selected


def _program_arguments(step, tools, inputs, graph, dependencies):
    args = step["arguments"]
    source, bindings = args["source"], args["tools"]
    if type(source) is not str or not source.strip() or len(source.encode()) > MAX_PROGRAM_BYTES:
        raise ValueError("A program needs a literal Python function body up to 16 KiB")
    if (
        not isinstance(bindings, list) or any(
            type(item) is not str or item not in PROGRAM_TOOLS or item not in tools for item in bindings
        ) or len(bindings) != len(set(bindings))
    ):
        raise ValueError("Program bindings must be distinct, available native read or patch grants")
    if _value_type(args["path"], inputs, graph, dependencies) is not str or (
        isinstance(args["path"], dict) and "step" in args["path"]
    ):
        raise ValueError("A program scope must come from the ritual or operator inputs")
    payload = args.setdefault("inputs", {})
    if not isinstance(payload, dict) or not all(_name(key) for key in payload):
        raise ValueError("Program inputs must be named JSON values")
    for value in payload.values():
        if type(value) not in (str, int, bool, dict):
            raise ValueError("Program inputs must be scalar values or typed references")
        _value_type(value, inputs, graph, dependencies)
    for field, default, cap in (("max_calls", 8, MAX_PROGRAM_CALLS), ("timeout_seconds", 10, 30)):
        value = args.setdefault(field, default)
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError(f"Program {field} must be an integer from 1 to {cap}")


def compile_workflow(
    ritual,
    inputs: dict,
    tools: dict,
    *,
    layer: str,
    runtime: str,
    model: dict | None = None,
    council: dict | None = None,
    swarm_review: dict | None = None,
    enroll_review_roles=None,
    enrolled_review_routes: dict | None = None,
    enroll_review_engines=None,
    jobs: int = 1,
    discovery_runtime: str | None = None,
    program_runtime: dict | None = None,
    program_owner: dict | None = None,
    program_editor: str | None = None,
) -> dict:
    if not isinstance(inputs, dict) or any(
        not _name(key) or type(value) not in _TYPES.values() for key, value in inputs.items()
    ):
        raise ValueError("Workflow inputs must name scalar strings, integers, or booleans")
    schemas = {name: tool.parameters for name, tool in tools.items()}
    if GLOB in tools:
        schemas[GIT_CHANGED] = GIT_ARGUMENTS
        schemas[INDEX_RANKED] = INDEX_ARGUMENTS
    if model is not None:
        schemas[ASK] = MODEL_ARGUMENTS
        schemas[REVIEW] = REVIEW_ARGUMENTS
    if READ in tools:
        schemas[PRESENT] = PRESENT_ARGUMENTS
    if council is not None:
        schemas[COUNCIL] = COUNCIL_ARGUMENTS
    if program_runtime is not None:
        schemas[PROGRAM] = PROGRAM_ARGUMENTS
    graph = _graph(ritual, schemas)
    maximum_mapped_calls = mapped_call_limit(graph.values())
    discovery = any(step["tool"] in ROSTER_TOOLS for step in graph.values())
    if discovery and not discovery_runtime:
        raise ValueError("File discovery requires a configured workflow search policy")
    review = any(step["tool"] == REVIEW for step in graph.values())
    if swarm_review is not None:
        validate_review_profile(swarm_review)
    review_limit = DEFAULT_REVIEW_MEMBERS if swarm_review is None else swarm_review["max_members"]
    if model is not None and not (review or any(step["tool"] == ASK for step in graph.values())):
        raise ValueError("Model authority requires a model.ask or swarm.review workflow step")
    mapped_model = any("item_budget_nusd" in step for step in graph.values())
    if (review or mapped_model) and (READ not in tools or tools[READ].requires_approval):
        raise ValueError("Workflow reviews require the native file reader")
    if council is not None and not any(step["tool"] == COUNCIL for step in graph.values()):
        raise ValueError("Council authority requires a council.review workflow step")
    ranks = {name: index for index, name in enumerate(graph)}
    selectors = {}
    for step in graph.values():
        dependencies = set(step["needs"])
        schema = schemas[step["tool"]]
        if step["tool"] == PROGRAM:
            _program_arguments(step, tools, inputs, graph, dependencies)
        if "for_each" in step:
            _discovery_roster(step["for_each"], graph, dependencies)
        if step["tool"] == REVIEW:
            if "source" in step["arguments"]:
                mode = step["arguments"]["source"]
                if isinstance(mode, dict) and set(mode) == {"input"}:
                    _value_type(mode, inputs, graph, dependencies)
                    mode = bound_value(mode, inputs, {})
                if mode not in ("worktree", "git-head"):
                    raise ValueError("A workflow review source must be worktree or git-head")
                roster = step["arguments"]["items"]
                if mode == "git-head":
                    _discovery_roster(roster, graph, dependencies)
                    if graph[roster["step"]]["tool"] != GIT_CHANGED:
                        raise ValueError("A git-head review requires a git.changed_files roster")
            for field in ("role", "route", "engine"):
                choices = _review_selectors(step["arguments"], inputs, graph, dependencies, review_limit, field=field)
                if choices is not None:
                    selectors.setdefault(field, set()).update(choices)
        for name, value in (() if step["tool"] == PROGRAM else step["arguments"].items()):
            if "for_each" in step and name == map_argument(step["tool"]):
                continue
            if step["tool"] == REVIEW and name in REVIEW_SELECTORS:
                continue
            if step["tool"] == REVIEW and name == "items":
                if isinstance(value, list):
                    if not 2 <= len(value) <= review_limit or any(
                        _value_type(item, inputs, graph, dependencies) is not str for item in value
                    ):
                        raise ValueError(f"A fixed review roster needs 2 to {review_limit} string items")
                else:
                    _discovery_roster(value, graph, dependencies)
                continue
            if step["tool"] == COUNCIL and name == "options":
                if (
                    not isinstance(value, list)
                    or not 2 <= len(value) <= 8
                    or any(
                        (isinstance(option, dict) and "step" in option)
                        or _value_type(option, inputs, graph, dependencies) is not str
                        for option in value
                    )
                ):
                    raise ValueError(
                        "A council needs 2 to 8 string options from the ritual or inputs"
                    )
                continue
            if _value_type(value, inputs, graph, dependencies) is not _TYPES.get(
                schema[name].get("type")
            ):
                raise ValueError(f"Step {step['id']} has an invalid type for {name}")
            if step["tool"] == GLOB and isinstance(value, dict) and "step" in value:
                raise ValueError(
                    "Discovery directory and pattern must come from the ritual or inputs"
                )
            if step["tool"] == GIT_CHANGED and isinstance(value, dict) and "step" in value:
                raise ValueError("Git workflow commits and scope must come from the ritual or operator inputs")
            if step["tool"] == INDEX_RANKED and isinstance(value, dict) and "step" in value:
                raise ValueError("Ranked workflow search ID, scope and limit must come from the ritual or operator inputs")
            if (
                step["tool"] == ASK
                and name == "instruction"
                and isinstance(value, dict)
                and "step" in value
            ):
                raise ValueError(
                    "A model instruction must be declared directly or supplied by the operator"
                )
            if step["tool"] == REVIEW and isinstance(value, dict) and "step" in value:
                raise ValueError(
                    "Review instructions must be declared directly or supplied by the operator"
                )
            if (
                step["tool"] == COUNCIL
                and name in {"question", "require_recommendation"}
                and isinstance(value, dict)
                and "step" in value
            ):
                raise ValueError(f"Council {name} must come from the ritual or operator inputs")
        _condition(step["when"], inputs, graph, dependencies)
        if not dependencies <= graph.keys():
            raise ValueError(f"Step {step['id']} has an unknown dependency")
        step["needs"] = sorted(dependencies, key=ranks.__getitem__)

    ordered = []
    sorter = TopologicalSorter({name: step["needs"] for name, step in graph.items()})
    try:
        sorter.prepare()
    except CycleError as exc:
        raise ValueError("Workflow dependencies contain a cycle") from exc
    while sorter.is_active():
        ready = sorted(sorter.get_ready(), key=ranks.__getitem__)
        ordered.extend(graph[name] for name in ready)
        sorter.done(*ready)
    maximum_program_calls = program_call_limit(ordered)
    review_roles = None
    if "role" in selectors:
        if enroll_review_roles is None:
            raise ValueError("Workflow review roles require the configured Grimoire catalog")
        review_roles = enroll_review_roles(sorted(selectors["role"]))
    review_routes = None
    if "route" in selectors or enrolled_review_routes:
        from wairu.sessions.swarm_routes import (
            MemberRoute,
            canonical_worker_route,
            read_member_route,
        )
        from wairu.sessions.workflow_models import workflow_member_route

        default = workflow_member_route(model).grant
        wanted = {canonical_worker_route(route) for route in selectors.get("route", ())}
        wanted.add(default)
        candidates = enrolled_review_routes or {}
        if missing := wanted - candidates.keys():
            raise ValueError(f"Enroll each additional reviewer route with --review-route ({', '.join(sorted(missing))})")
        review_routes = {grant: candidates[grant] for grant in sorted(wanted)}
        for grant, packet in review_routes.items():
            route = read_member_route(packet)
            if not isinstance(route, MemberRoute) or route.grant != grant or not route.destination_revision:
                raise ValueError("Workflow reviewer routes require exact native destinations")
    review_engines = None
    if "engine" in selectors:
        if selectors["engine"] - {"lite", "darwin"}:
            raise ValueError("Choose lite or darwin for a workflow reviewer engine")
        review_engines = {"lite": None}
        if "darwin" in selectors["engine"]:
            if enroll_review_engines is None:
                raise ValueError("Darwin workflow reviewers require the hosted engine")
            review_engines["darwin"] = enroll_review_engines()
    plan = {
        "version": plan_version(
            ordered, model=model is not None, jobs=jobs, program_owner=program_owner, program_editor=program_editor,
            council=council, swarm_review=swarm_review, review_roles=review_roles, review_routes=review_routes,
            review_engines=review_engines,
        ),
        "ritual": ritual.id,
        "ritual_version": ritual.version,
        "layer": layer,
        "inputs": inputs,
        "runtime": runtime,
        "steps": ordered,
        **({"model": model} if model is not None else {}),
        **({"council": council} if council is not None else {}),
        **({"swarm_review": swarm_review} if swarm_review is not None else {}),
        **({"review_roles": review_roles} if review_roles is not None else {}),
        **({"review_routes": review_routes} if review_routes is not None else {}),
        **({"review_engines": review_engines} if review_engines is not None else {}),
        **({"jobs": jobs} if jobs > 1 else {}),
        **({"discovery_runtime": discovery_runtime} if discovery else {}),
        **({"maximum_mapped_calls": maximum_mapped_calls} if maximum_mapped_calls else {}),
        **({"program_runtime": program_runtime, "maximum_program_calls": maximum_program_calls}
           if maximum_program_calls else {}),
        **({"program_owner": program_owner} if program_owner is not None else {}),
        **({"program_editor": program_editor} if program_editor is not None else {}),
    }
    if _size(plan) > MAX_DEFINITION_BYTES:
        raise ValueError("Workflow definition or inputs are too large")
    return {**plan, "sha256": contract_digest(plan)}


def bound_value(value, inputs: dict, outcomes: dict):
    if isinstance(value, list):
        return [bound_value(item, inputs, outcomes) for item in value]
    if not isinstance(value, dict):
        return value
    if "input" in value:
        return inputs[value["input"]]
    return outcomes[value["step"]]["outputs"][value["output"]]


def condition_matches(condition, inputs: dict, outcomes: dict) -> bool:
    if type(condition) is bool:
        return condition
    value = bound_value(condition["value"], inputs, outcomes)
    return value == condition["equals"] if "equals" in condition else condition["contains"] in value
