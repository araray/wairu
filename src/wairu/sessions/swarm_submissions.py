"""Read-only swarm batches submitted by the operator without a parent model call."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.swarm_continuations import current_member, member_ref
from wairu.sessions.swarm_routes import manifest_routes, pool_grant, split_route

_FIELDS = {
    "description", "prompt_template", "items", "resume_agent_ids",
    "model", "member_models", "role", "member_roles",
    "preset", "worker", "member_workers",
}
_EXPLICIT_CHOICES = {"model", "member_models", "role", "member_roles"}
_MAX_MANIFEST = 1024 * 1024
_READERS = {"list_dir", "glob", "grep", "read_file_lines", "read_file"}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate swarm manifest key {key!r}")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError(f"Invalid JSON value {value} in swarm manifest")


def read_submission(path: Path, *, preset: str | None = None) -> dict:
    from wairu.plugins.swarm import _review_inputs

    with path.open("rb") as stream:
        content = stream.read(_MAX_MANIFEST + 1)
    if len(content) > _MAX_MANIFEST:
        raise ValueError("A swarm manifest must be at most 1 MiB")
    try:
        args = json.loads(content.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Use a UTF-8 JSON swarm manifest") from exc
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

    @classmethod
    def bind(cls, workspace, request_id, args, budget):
        key = uuid.UUID(request_id).hex if request_id is not None else uuid.uuid4().hex
        batch = contract_digest({"parent": operator_parent(workspace), "request_id": key})[:32]
        ordered = {**args}
        if "resume_agent_ids" in args:
            ordered["resume_agent_ids"] = list(args["resume_agent_ids"].items())
        return cls(batch, contract_digest({"arguments": ordered, "budget": budget}))

    def record(self):
        return {"version": 1, "sha256": self.sha256}


def operator_admission(body, workspace):
    if "operator_submission" not in body:
        return None
    marker = body["operator_submission"]
    if (not isinstance(marker, dict) or marker.keys() != {"version", "sha256"}
            or type(marker["version"]) is not int or marker["version"] != 1
            or not isinstance(marker["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", marker["sha256"])
            or body.get("session_id") != operator_parent(workspace)
            or not body.get("member_routes") or not (body.get("worker_checkpoint") or body.get("worker_transport"))
            or any(field in body for field in ("parent_effect", "member_worktrees", "fork", "peer_group", "peer_messages",
                                               "task_board", "wake_request", "nested_reviewers"))):
        raise ValueError("Invalid operator swarm admission")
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


def continuation_routes(journal, workspace, instructions):
    routes = []
    parent = operator_parent(workspace)
    for worker in instructions:
        batch, ordinal = member_ref(current_member(journal, workspace, parent, worker))
        opening = operator_manifest(journal, workspace, batch)
        if opening is None:
            raise ValueError("No source operator swarm in this workspace")
        choices = manifest_routes(opening)
        if ordinal > len(choices) or not choices[ordinal - 1]:
            raise ValueError("The source worker has no admitted route")
        routes.append(choices[ordinal - 1].grant)
    return routes


def _workspace_readers(config, workspace):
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


async def operator_swarm(client, journal, workspace, config, runtime, *, routes, budget, roles, worker_preset=None):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.tool_dispatch import ToolDispatcher

    settings = config.get("wairu", {})
    tools = []
    for name, plugin_type in (("files", FilesPlugin), ("shell", ShellPlugin)):
        section = settings.get("plugins", {}).get(name, {})
        roots = _workspace_readers(section, Path(workspace))
        if roots:
            plugin = plugin_type({**section, "allowed_dirs": roots})
            await plugin.initialize()
            tools.extend(tool for tool in plugin.get_tools() if tool.name in _READERS)
    dispatcher = ToolDispatcher(client, operator_parent(workspace), tools=tools, coding_loop=True)
    workers = SubagentsPlugin(settings.get("subagents", {}))
    await workers.initialize()
    workers.set_llmcore(client)
    workers.configure_parent(dispatcher=dispatcher)
    if not workers.review_scope()[0]:
        raise ValueError("There are no granted readers in this workspace")
    swarm = LocalSwarm(dispatcher, workers, journal=journal, runtime=runtime,
                       worker_compaction_config=settings.get("swarm_compaction", {}))
    await asyncio.to_thread(swarm.set_enabled, True, budget_id=budget, routes=routes, roles=roles,
                            guarded_streams=budget is not None, worker_preset=worker_preset)
    return swarm


def bootstrap_route(routes):
    """Use an admitted native route to initialize llmcore without sending a request."""
    direct = [split_route(route) for route in routes if not pool_grant(route)]
    return direct[0] if direct else (None, None)
