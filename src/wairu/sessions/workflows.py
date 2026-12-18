"""Dispatch typed ritual steps through the local tool host and durable receipts."""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from contextlib import AsyncExitStack
from copy import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.personas import default_persona_name, resolve_persona
from wairu.plugins.registry import workspace_plugin_config
from wairu.plugins.rune_catalog import RuneCatalog
from wairu.plugins.text_edits import file_revision
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.coding_program_contract import (
    VERSIONED_PROGRAM_EDITOR,
    program_editor_authority,
    program_id,
    require_live_program,
)
from wairu.sessions.coding_receipts import UnsettledTurn, reconcile_edit
from wairu.sessions.council_search import (
    RANKED_SEARCH_REVOKED as _SEARCH_REVOKED,
    SearchGrantRevoked,
    inactive_search_grants,
    require_search_grant,
)
from wairu.sessions.editor_edit import EDITOR_EDIT_CONFLICT, prepare_editor_apply
from wairu.sessions.hooks import PRE_TOOL_BLOCKED_ERROR, build_hook_runner, build_post_tool_summary
from wairu.sessions.journal import (
    JournalConflict,
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
    drain_write,
)
from wairu.sessions.mutation_preview import MutationPreview, compute_mutation_preview
from wairu.sessions.program_sandbox import ProgramFailure, run_program
from wairu.sessions.schedule_rules import local_owner_uid
from wairu.sessions.spending import valid_budget_denial
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.sessions.tool_artifacts import RETENTION_SECONDS, artifact_directory, read_artifact
from wairu.sessions.tool_outcomes import tool_outcome_ok
from wairu.sessions.workflow_artifacts import artifact_state, prepare_present, run_present
from wairu.sessions.workflow_councils import (
    prepare_council, run_council, validate_council_recovery, waiting_council_budget,
)
from wairu.sessions.workflow_discovery import (
    MAX_ROSTER_BYTES,
    MAX_SCAN_ENTRIES,
    discover_files,
    pattern_parts,
    roster_provenance,
    roster_revisions,
)
from wairu.sessions.workflow_git import (
    bind_review_git_head,
    discover_git_files,
    git_arguments,
    prepare_git_roster,
    validate_git_roster,
)
from wairu.sessions.workflow_index import (
    discover_index_files,
    index_arguments,
    validate_index_roster,
)
from wairu.sessions.workflow_maps import (
    artifact_scope,
    child_plan,
    collect_results,
    expand_map,
    freeze_items,
    mapped_ids,
    model_item,
    quote_model_item,
    require_item_revision,
    validate_child_event,
    workflow_call_id,
)
from wairu.sessions.workflow_model_recovery import (
    MODEL_BUDGET_WAIT,
    MODEL_RETRY,
    model_attempt_id,
    model_retry_number,
    run_workflow_model,
    validate_model_retry,
    waiting_model_budget,
)
from wairu.sessions.workflow_models import MODEL_TIMEOUT_SECONDS, prepare_model
from wairu.sessions.workflow_plan import (
    ASK,
    COUNCIL,
    GIT_CHANGED,
    GLOB,
    INDEX_RANKED,
    MAPPED_MODEL_TOOLS,
    MAX_MAPPED_ITEMS,
    MAX_STEPS,
    OUTPUT_TYPES,
    PATCH,
    PRESENT,
    PROGRAM,
    READ,
    REVIEW,
    ROSTER_TOOLS,
    bound_value,
    condition_matches,
    mapped_call_limit,
    plan_version,
    program_call_limit,
)
from wairu.sessions.workflow_programs import (
    binding_digest,
    binding_step,
    introduce_binding,
    program_exports,
    program_request,
    require_binding,
    verify_binding_event,
)
from wairu.sessions.workflow_review_policy import DEFAULT_REVIEW_MEMBERS, review_profile
from wairu.sessions.workflow_swarms import (
    prepare_review,
    review_policy,
    review_reader_allowed,
    run_review,
    validate_review_recovery,
    waiting_review_budget,
)

if TYPE_CHECKING:
    from wairu.plugins.builtin.files import FilesPlugin

CATEGORY = "workflow"
YIELDED = "workflow.yielded"
WORKER_RESUMED = "workflow.resumed"
WORKER_BLOCKED = "workflow.worker_blocked"
ACTIVE_STATES = frozenset({"ready", "awaiting_approval", "recovery_pending"})
_OWNER = "local-operator"
_COMPLETE = frozenset({"succeeded", "skipped", "failed", "denied", "unconfirmed"})
_FAILED = frozenset({"failed", "denied", "unconfirmed"})
_SERVICE_STEPS = frozenset({ASK, COUNCIL, REVIEW, PRESENT, PROGRAM})
_ROSTER_RECEIPTS = {GIT_CHANGED: validate_git_roster, INDEX_RANKED: validate_index_roster}
_MAX_READ_CHARS = 8192
_MAX_DIFF_BYTES = 64 * 1024
_MAX_SOURCE_BYTES = 16 * 1024 * 1024


async def execute_tool(tool_def, arguments, *, retry_policy=None):
    """Load the tool runtime only when a workflow invokes a tool."""
    from wairu.sessions.tool_dispatch import execute_tool as dispatch

    return await dispatch(tool_def, arguments, retry_policy=retry_policy)


class WorkflowTools:
    """Use the built-in file handlers under the effective local tool policy."""

    def __init__(self, root: Path, config: dict, files: FilesPlugin, tools: dict, *, provider_config=None) -> None:
        self.root = root
        self.files = files
        self.tools = tools
        self._swarm_settings = config.get("subagents", {})
        self._protocol_settings = config.get("protocol", {})
        hooks = config.get("hooks", {})
        self.hooks = build_hook_runner(hooks, provider_config=provider_config)
        self.has_tool_hooks = bool(
            self.hooks and (self.hooks.has_pre_tool or self.hooks.has_post_tool)
        )
        self._set_discovery_limit(DEFAULT_REVIEW_MEMBERS)
        self.digest = contract_digest(
            {
                "version": 1,
                "file_plugin_version": files.version,
                "roots": files.allowed_dirs,
                "owner_uid": os.geteuid() if hasattr(os, "geteuid") else None,
                "max_read_chars": files.max_read_size,
                "hooks": hooks,
                "tools": {
                    name: [td.parameters, td.requires_approval, td.risk_level]
                    for name, td in tools.items()
                    if name != GLOB
                },
            }
        )

    def _set_discovery_limit(self, max_members: int):
        self.discovery_limit = min(self.files.max_glob_results, max_members)
        discovery = self.tools.get(GLOB)
        self.discovery_digest = (
            contract_digest(
                {
                    "version": 1,
                    "entries": MAX_SCAN_ENTRIES,
                    "roster_bytes": MAX_ROSTER_BYTES,
                    "matches": self.discovery_limit,
                    "tool": [
                        discovery.parameters,
                        discovery.requires_approval,
                        discovery.risk_level,
                    ],
                }
            )
            if discovery and self.discovery_limit > 0
            else None
        )

    def for_review(self, profile: dict | None) -> WorkflowTools:
        max_members = DEFAULT_REVIEW_MEMBERS if profile is None else profile["max_members"]
        if min(self.files.max_glob_results, max_members) == self.discovery_limit:
            return self
        scoped = copy(self)
        scoped._set_discovery_limit(max_members)
        return scoped

    @classmethod
    async def load(cls, root: Path, config: dict) -> WorkflowTools:
        from wairu.plugins.builtin.files import FilesPlugin

        section = config.get("wairu", {})
        settings = workspace_plugin_config(section.get("plugins")).get("files", {})
        directories = await asyncio.to_thread(
            _workflow_roots, root, settings.get("allowed_dirs", [])
        )
        files = FilesPlugin({**settings, "allowed_dirs": directories})
        await files.initialize()
        files.max_read_size = min(files.max_read_size, _MAX_READ_CHARS)
        if files.max_read_size <= 0:
            raise ValueError("Workflow file reads require a positive configured size limit")
        persona = default_persona_name(config)
        allowed = resolve_persona(persona, config).tool_allow if persona else None
        tools = (
            {
                f"files.{td.name}": td
                for td in files.get_tools()
                if f"files.{td.name}" in OUTPUT_TYPES and (allowed is None or td.name in allowed)
            }
            if directories and settings.get("enabled", True)
            else {}
        )
        catalog = RuneCatalog(
            None, tool_policy=section.get("grimoire", {}).get("tool_policy"), register_runes=False
        )
        catalog.register_plugin("wairu", tools.values())
        return cls(root, section, files, tools, provider_config=config)

    @property
    def swarm_policy(self) -> dict:
        return review_policy(self._swarm_settings)

    @property
    def swarm_review_profile(self) -> dict:
        return review_profile(self._swarm_settings, self._protocol_settings)

    @property
    def keep_journal_open(self) -> bool:
        from wairu.sessions.tool_dispatch import keep_coding_journal_open_from_config

        return keep_coding_journal_open_from_config(self._protocol_settings)

    @property
    def swarm_reader_allowed(self) -> bool:
        reader = self.tools.get(READ)
        return bool(reader and not reader.requires_approval and review_reader_allowed(self._swarm_settings))

    def target(self, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("Choose a workflow target within this workspace")
        relative = self.root / Path(value).expanduser()
        return str(resolve_workspace_path(str(relative), self.files.allowed_dirs))

    def definition(self, tool: str):
        # Verified rosters use the same file-enumeration grant as a glob.
        return self.tools[GLOB if tool in _ROSTER_RECEIPTS else tool]

    def validate_static_paths(self, plan: dict) -> None:
        for step in plan["steps"]:
            if step["tool"] in (ASK, COUNCIL) or "for_each" in step:
                continue
            if step["tool"] in ROSTER_TOOLS:
                args = {key: bound_value(value, plan["inputs"], {}) for key, value in step["arguments"].items()}
                if step["tool"] == GIT_CHANGED:
                    git_arguments(self, args)
                elif step["tool"] == INDEX_RANKED:
                    index_arguments(self, args)
                else:
                    self.prepare(GLOB, args)
                continue
            values = (
                step["arguments"]["items"]
                if step["tool"] == REVIEW
                else [step["arguments"]["path"]]
            )
            if isinstance(values, dict):  # An exported collection will bind at runtime.
                continue
            for value in values:
                if not isinstance(value, dict) or "input" in value:
                    self.target(bound_value(value, plan["inputs"], {}))

    def prepare(self, tool: str, arguments: dict, *, versioned_editor: bool = False) -> dict:
        if tool == GLOB:
            pattern_parts(arguments["pattern"])
            return {"arguments": {**arguments, "path": self.target(arguments.get("path", "."))}}
        arguments = {**arguments, "path": self.target(arguments["path"])}
        if tool == READ:
            cap = arguments.get("max_chars", 0)
            if cap < 0:
                raise ValueError("max_chars must be a nonnegative integer")
            arguments["max_chars"] = min(cap or self.files.max_read_size, self.files.max_read_size)
            return {"arguments": arguments}
        preview = compute_mutation_preview("patch_file", arguments, definition=self.tools[tool])
        if (
            preview is None
            or preview.error
            or preview.proposed_revision is None
            or preview.revision is None
        ):
            raise ValueError("The exact patch preview could not be prepared")
        if arguments.get("expected_revision") not in (None, "", preview.revision):
            raise ValueError("The pinned file revision changed before preview")
        if preview.path != arguments["path"] or len(preview.diff.encode()) > _MAX_DIFF_BYTES:
            raise ValueError("The patch preview exceeds the workflow scope or size limit")
        if preview.proposed_revision == preview.revision:
            raise ValueError("The patch would leave the file bytes unchanged")
        request = {
            "arguments": {**arguments, "expected_revision": preview.revision},
            "diff": preview.diff,
            "proof": {
                "path": preview.path,
                "before": preview.revision,
                "after": preview.proposed_revision,
            },
        }
        if versioned_editor and preview.proposed_text is not None:
            if operation := prepare_editor_apply([preview.proposed_text]):
                request["versioned"] = operation
        return request

    async def invoke(self, tool: str, arguments: dict, *, journal=None) -> dict:
        definition = self.definition(tool)
        if self.hooks and not await asyncio.to_thread(
            self.hooks.run_pre_tool,
            definition.name,
            definition.risk_level,
            arguments,
        ):
            return {"success": False, "error": PRE_TOOL_BLOCKED_ERROR}
        try:
            path = await asyncio.to_thread(self.target, arguments["path"])
            if path != arguments["path"]:
                return {"success": False, "error": "The authorized file path changed"}
            if tool == GIT_CHANGED:
                payload = await discover_git_files(self, **arguments)
            elif tool == INDEX_RANKED:
                if journal is None:
                    raise ValueError("Ranked workflows require their scoped journal")
                payload = await discover_index_files(self, journal, **arguments)
            elif tool == GLOB:
                payload = await asyncio.to_thread(discover_files, self, **arguments)
            elif await asyncio.to_thread(_source_size, path) > _MAX_SOURCE_BYTES:
                return {"success": False, "error": "The workflow source file exceeds 16 MiB"}
        except SearchGrantRevoked:
            return {"success": False, "error": _SEARCH_REVOKED}
        except (OSError, ValueError, RuntimeError) as exc:
            return {"success": False, "error": str(exc)}
        result = (
            {"success": True, "result": payload}
            if tool in ROSTER_TOOLS
            else await execute_tool(definition, arguments)
        )
        if self.hooks:
            await asyncio.to_thread(
                self.hooks.run_post_tool,
                definition.name,
                definition.risk_level,
                build_post_tool_summary(definition.name, result),
            )
        return result


def _project(events: list[dict], run_id: str, workspace: str) -> dict:
    opening = events[0]["body"]
    plan = opening["plan"]
    schedule = opening.get("schedule")
    jobs = plan.get("jobs", 1)
    owner = plan.get("program_owner")
    editor_mode = plan.get("program_editor")
    version = plan_version(
        plan["steps"], model="model" in plan, jobs=jobs, program_owner=owner, program_editor=editor_mode,
        council=plan.get("council"), swarm_review=plan.get("swarm_review"), review_roles=plan.get("review_roles"),
        review_routes=plan.get("review_routes"),
        review_engines=plan.get("review_engines"),
    )
    if plan.get("version") != version or plan.get("sha256") != contract_digest(
        {k: v for k, v in plan.items() if k != "sha256"}
    ):
        raise ValueError("Unknown or inconsistent workflow definition")
    if version >= 8 and plan.get("maximum_mapped_calls", 0) != mapped_call_limit(plan["steps"]):
        raise ValueError("Inconsistent mapped workflow call limit")
    if any(step["tool"] == PROGRAM for step in plan["steps"]) and (
        not plan.get("program_runtime") or plan.get("maximum_program_calls") != program_call_limit(plan["steps"])
    ):
        raise ValueError("Inconsistent workflow program limits")
    if owner and (schedule or run_id != program_id(owner)):
        raise ValueError("Program workflow differs from its original coding call")
    specs = {step["id"]: step for step in plan["steps"]}
    outcomes = {sid: {"state": "pending"} for sid in specs}
    cancelled = False
    claimed = False
    for event in events[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "workflow.cancelled":
            cancelled = True
            continue
        if kind == "workflow.dispatched" and jobs > 1:
            continue
        if schedule and kind == "workflow.claimed":
            claimed = True
            continue
        if schedule and kind == WORKER_RESUMED:
            prior = events[event["seq"] - 2]
            if not claimed or cancelled or prior["kind"] != YIELDED or body != {"yield_seq": prior["seq"]}:
                raise ValueError("A scheduled workflow must resume from its exact yield receipt")
            continue
        if schedule and kind in {YIELDED, WORKER_BLOCKED}:
            continue
        if kind == "step.expanded":
            spec = specs.get(body["step"])
            if spec is None or "for_each" not in spec:
                raise ValueError("Unknown mapped workflow step")
            expand_map(run_id, spec, outcomes, body)
            continue
        if kind == "step.program_call":
            spec = specs.get(body["step"])
            if spec is None or spec["tool"] != PROGRAM:
                raise ValueError("Unknown workflow program")
            introduce_binding(run_id, spec["id"], outcomes, body)
            continue
        if kind not in {"step.approval_requested", "step.decided", "step.started", "step.finished",
                        "step.evidence_started", "step.recovery_pending", MODEL_RETRY}:
            raise ValueError("Unknown workflow receipt")
        if (record := outcomes.get(body.get("step"))) is None:
            raise ValueError("Unknown workflow step in receipt")
        tool = specs.get(record.get("map_step", body["step"]), {}).get("tool")
        if tool == ASK and kind == "step.finished" and "budget_denial" in body:
            if not valid_budget_denial(body["budget_denial"]):
                raise ValueError("Invalid workflow model budget denial")
        if kind == MODEL_RETRY:
            if tool != ASK:
                raise ValueError("Only a workflow model step can authorize a model retry")
            validate_model_retry(record["call_id"], record, body)
            record["model_attempt"] = {
                "number": body["number"], "attempt": body["attempt"], "sequence": event["seq"],
            }
            continue
        if kind == "step.recovery_pending":
            service = body.get("service")
            if (set(body) != {"step", "state", "reason", "recovery_pending", "service"}
                    or tool not in {REVIEW, COUNCIL, ASK} or record["state"] != "running"
                    or body.get("state") != "running" or body.get("recovery_pending") is not True
                    or not isinstance(service, dict)):
                raise ValueError("Workflow recovery must refer to its original started service")
            child, sequence = {
                REVIEW: ("batch", "generation"), COUNCIL: ("council", "through_seq"), ASK: ("call_id", "attempt_number"),
            }[tool]
            if (service.get(child) != record.get("call_id") or type(service.get(sequence)) is not int
                    or service[sequence] < (1 if tool == ASK else 0)):
                raise ValueError("Workflow recovery differs from its original child")
            if tool == COUNCIL:
                validate_council_recovery(service, body["reason"])
            elif tool == REVIEW:
                validate_review_recovery(service, body["reason"], len(record["request"]["review"]["files"]))
            if tool == ASK:
                number = record.get("model_attempt", {}).get("number", 1)
                denial = service.get("budget_denial")
                if (service["attempt_number"] != number
                        or service.get("attempt") != model_attempt_id(record["call_id"], number)
                        or ("retry_number" in service and service["retry_number"] != (
                            number - 1 if service.get("spend_state") is None else number
                        ))):
                    raise ValueError("Workflow model recovery differs from its latest attempt")
                if ("budget_denial" in service and not valid_budget_denial(denial)) or (
                    body["reason"] == MODEL_BUDGET_WAIT and (
                        service.get("spend_state") is not None or ("retry_number" in service) != (number > 1)
                        or not denial or denial["scope"] != "workspace"
                    )
                ):
                    raise ValueError("Invalid workflow model budget wait")
        elif "map_step" in record:
            validate_child_event(run_id, workspace, kind, body, record)
        elif "program_step" in record and kind != "step.evidence_started":
            verify_binding_event(run_id, kind, body, record, editor_mode)
        elif kind == "step.evidence_started":
            raise ValueError("Evidence admission requires a mapped child")
        elif (kind in {"step.approval_requested", "step.started"} and body["step"] in specs
              and specs[body["step"]]["tool"] == REVIEW):
            spec = specs[body["step"]]
            mode = bound_value(spec["arguments"].get("source", "worktree"), plan["inputs"], {})
            files = body["request"]["review"]["files"]
            if mode == "git-head":
                upstream = spec["arguments"]["items"]["step"]
                if files != bind_review_git_head(workspace, outcomes[upstream]):
                    raise ValueError("Workflow review differs from the approved Git roster")
            elif any("git" in binding for binding in files):
                raise ValueError("A working-tree review cannot use a committed source")
        elif kind == "step.finished" and body.get("state") == "succeeded":
            spec = specs[body["step"]]
            if spec["tool"] == PROGRAM:
                calls = record.get("program_calls", [])
                if (
                    record["state"] != "running" or body.get("program_count") != len(calls)
                    or any(outcomes[sid]["state"] != "succeeded" for sid in calls)
                    or set(body.get("outputs", ())) != set(spec["exports"])
                ):
                    raise ValueError("Program settlement differs from its ordered call receipts")
            if validate := _ROSTER_RECEIPTS.get(spec["tool"]):
                if record["state"] != "running" or set(body.get("outputs", ())) != set(spec["exports"]):
                    raise ValueError("Roster settlement lacks its exact request and exports")
                validate(
                    body.get("collection"), body["outputs"], record["request"]["arguments"], workspace,
                    max_items=plan.get("swarm_review", {}).get("max_members", DEFAULT_REVIEW_MEMBERS),
                )
        _apply(outcomes, body)
    last = events[-1]
    return {
        "plan": plan,
        "state": "cancelled" if cancelled else _state(outcomes),
        "steps": outcomes,
        "through_seq": last["seq"],
        **({"schedule": schedule, "claimed": claimed} if schedule else {}),
        **({"worker": last["body"]} if last["kind"] == WORKER_BLOCKED else {}),
        **({"yielded": last["body"]} if last["kind"] == YIELDED else {}),
        **({"resumed": last["body"]} if last["kind"] == WORKER_RESUMED else {}),
    }


def _state(outcomes: dict) -> str:
    states = {step["state"] for step in outcomes.values()}
    if states <= _COMPLETE:
        if states & _FAILED:
            return "partial" if "succeeded" in states else "failed"
        return "completed"
    if "awaiting_approval" in states:
        return "awaiting_approval"
    return "recovery_pending" if any(step.get("recovery_pending") for step in outcomes.values()) else "ready"


def _require_owner(run: dict) -> None:
    if "schedule" in run and run["schedule"]["owner_uid"] != local_owner_uid():
        raise ValueError("This workflow occurrence belongs to a different local operator")


def _expired(record: dict, now: int) -> bool:
    expiry = record.get("approval_expires_at")
    return record["state"] == "awaiting_approval" and expiry is not None and now >= expiry


def _apply(outcomes: dict, body: dict) -> None:
    record = outcomes[body["step"]]
    if record.get("recovery_pending") and body.get("state") in _COMPLETE:
        record.pop("recovery_pending")
        record.pop("reason", None)
    record.update({key: value for key, value in body.items() if key != "step"})


class WorkflowApprovalError(ValueError):
    """An exact offer could not be inspected or decided."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _ProgramPaused(Exception):
    """The worker is awaiting a native decision and will replay its receipts."""


class _WorkflowWriter(JournalWriter):
    program_plan = None
    program_editor = None

    async def record(self, command, kind, body, *, before_insert=None):
        hook = before_insert
        program_guard = self.program_plan is not None and kind in {
            "step.started", "step.program_call", "step.approval_requested", "step.decided",
        }
        approval_notice = kind == "step.approval_requested" and "approval_expires_at" in body
        if program_guard or approval_notice:
            def before_insert(db):
                if program_guard:
                    require_live_program(db, self.workspace, self.id, self.program_plan)
                if hook is not None:
                    hook(db)
                if approval_notice:
                    from wairu.sessions.workflow_notifications import enqueue_approval_notification

                    enqueue_approval_notification(db, self.workspace, self.id, self.tail + 1)

        return await super().record(command, kind, body, before_insert=before_insert)


class Workflows:
    """One private event stream per admitted, workspace-bound workflow."""

    def __init__(self, journal: SessionJournal, workspace: Path) -> None:
        self.journal = journal
        self.workspace = str(workspace)

    def _writer(self, run_id: str | None = None) -> JournalWriter:
        return _WorkflowWriter(self.journal, self.workspace, _OWNER, CATEGORY, run_id)

    def open(self, plan: dict) -> dict:
        run_id = uuid.uuid4().hex
        with self.journal.transaction(write=True) as db:
            self.open_in_transaction(db, run_id, plan)
        return self.show(run_id)

    def open_in_transaction(self, db, run_id: str, plan: dict, *, schedule: dict | None = None):
        self.journal.append_in_transaction(
            db,
            stream=run_id,
            workspace=self.workspace,
            parent=_OWNER,
            category=CATEGORY,
            expected_tail=0,
            command="open",
            kind="workflow.opened",
            body={"plan": plan, **({"schedule": schedule} if schedule else {})},
        )

    def _events(self, run_id: str) -> list[dict]:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Expected a workflow run ID")
        try:
            events = list(self.journal.replay(self.workspace, CATEGORY, run_id))
        except (OSError, UninitializedJournal) as exc:
            raise ValueError("Unknown workflow in this workspace") from exc
        if not events or events[0]["kind"] != "workflow.opened":
            raise ValueError("Unknown workflow protocol")
        return events

    def show(self, run_id: str) -> dict:
        return {"id": run_id, **_project(self._events(run_id), run_id, self.workspace)}

    def artifact_receipts(self, run_id: str):
        """Project only successfully published snapshots in committed order."""
        events = self._events(run_id)
        run = _project(events, run_id, self.workspace)
        rows = []
        for event in events:
            body = event["body"]
            if (
                event["kind"] == "step.finished" and body.get("state") == "succeeded"
                and (artifact := body.get("artifact")) and run["steps"][body["step"]]["state"] == "succeeded"
                and run["steps"][body["step"]].get("artifact") == artifact
            ):
                rows.append((event["seq"], {**artifact_scope(body["step"], run["steps"][body["step"]]), **artifact}))
        return run["through_seq"], rows

    def list(self, limit: int) -> list[dict]:
        try:
            rows = self.journal.streams(self.workspace, CATEGORY, limit=limit)
        except (FileNotFoundError, UninitializedJournal):
            return []
        return [self.show(row["id"]) for row in rows]

    def artifacts(self, run_id: str) -> dict:
        directory = artifact_directory(self.journal.path, run_id)
        run = self.show(run_id)
        return {
            "id": run["id"],
            "artifacts": [
                {**artifact_scope(step, record), **artifact, "state": artifact_state(directory, artifact)}
                for step, record in run["steps"].items()
                if record["state"] == "succeeded" and (artifact := record.get("artifact"))
            ],
        }

    def read_artifact(
        self, run_id: str, artifact_id: str, offset: int, limit: int
    ) -> tuple[dict, bytes]:
        run = self.show(run_id)
        for step, record in run["steps"].items():
            if (
                record["state"] == "succeeded"
                and (artifact := record.get("artifact"))
                and artifact["artifact_id"] == artifact_id
            ):
                directory = artifact_directory(self.journal.path, run_id)
                return {**artifact_scope(step, record), **artifact}, read_artifact(directory, artifact, offset, limit)
        raise ValueError("Unknown artifact in this workflow")

    def approval_status(self, run_id: str, approval: str, *, step: str | None = None, review=False) -> dict:
        events = self._events(run_id)
        run = _project(events, run_id, self.workspace)
        _require_owner(run)
        for sid, record in run["steps"].items():
            if (step is None or step == sid) and record.get("approval") == approval:
                break
        else:
            raise WorkflowApprovalError("not_found", "No pending workflow step matches that approval")
        result = {"run_id": run_id, "step": sid, "approval": approval, "through_seq": run["through_seq"]}
        for event in reversed(events):
            if event["kind"] == "step.decided" and event["body"]["step"] == sid and event["body"]["approval"] == approval:
                return {**result, "state": event["body"]["decision"], "decision_seq": event["seq"]}
        if record.get("reason") == "approval_expired":
            return {**result, "state": "expired"}
        if run["state"] == "cancelled" or record["state"] != "awaiting_approval":
            return {**result, "state": "withdrawn"}
        if run["plan"].get("program_owner"):
            try:
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    require_live_program(db, self.workspace, run_id, run["plan"])
            except JournalConflict:
                return {**result, "state": "withdrawn"}
        if _expired(record, int(time.time())):
            return {**result, "state": "expired"}
        if review:
            request = record["request"]
            parent = record.get("map_step", sid)
            tool = record.get("program_tool") or next(
                spec["tool"] for spec in run["plan"]["steps"] if spec["id"] == parent
            )
            if contract_digest({"call_id": record["call_id"], "tool": tool, "request": request}) != approval:
                raise WorkflowApprovalError("conflict", "The recorded request differs from the reviewed digest")
            result.update(tool=tool, request=request, call_id=record["call_id"])
            if "approval_expires_at" in record:
                result["approval_expires_at"] = record["approval_expires_at"]
        return {**result, "state": "pending"}

    async def decide_receipt(self, run_id: str, approval: str, approved: bool, *, step: str | None = None) -> dict:
        writer = self._writer(run_id)
        decision = "approved" if approved else "denied"
        status = self.approval_status(run_id, approval, step=step)
        if status["state"] == decision:
            return status
        with writer.claim():
            status = self.approval_status(run_id, approval, step=step, review=True)
            state, sid = status["state"], status["step"]
            if state == decision:
                return status
            if state == "expired":
                raise WorkflowApprovalError("expired", "This scheduled workflow approval expired")
            if state == "withdrawn":
                raise WorkflowApprovalError("conflict", "The workflow approval was withdrawn")
            if state != "pending":
                raise WorkflowApprovalError("conflict", "The matching approval has already been decided")
            writer.tail = status["through_seq"]
            plan = self.show(run_id)["plan"]
            if plan.get("program_owner"):
                writer.program_plan = plan
            sequence = await writer.record(
                f"decision:{sid}", "step.decided",
                {"step": sid, "state": decision, "decision": decision, "approval": approval},
            )
        return {
            "run_id": run_id, "approval": approval, "step": sid, "state": decision,
            "through_seq": sequence, "decision_seq": sequence,
        }

    async def decide(self, run_id: str, approval: str, approved: bool) -> dict:
        await self.decide_receipt(run_id, approval, approved)
        return self.show(run_id)

    async def cancel(self, run_id: str) -> dict:
        writer = self._writer(run_id)
        with writer.claim():
            run = self.show(run_id)
            _require_owner(run)
            if run["state"] in ACTIVE_STATES:
                writer.tail = run["through_seq"]
                try:
                    await writer.record("cancel", "workflow.cancelled", {})
                except JournalConflict:
                    if self.show(run_id)["state"] != "cancelled":
                        raise
            elif run["state"] != "cancelled":
                raise ValueError("This workflow has already settled")
        return self.show(run_id)

    async def run(
        self,
        run_id: str,
        host: WorkflowTools,
        *,
        model_client=None,
        saved_model_client=None,
        council_client=None,
        review_client=None,
        grimoire_runtime=None,
        worker_cursor: int | None = None,
        worker_capture=None,
        council_capture=None,
        model_capture=None,
        review_retry: tuple[str, int] | None = None,
        council_retry: tuple[str, int] | None = None,
        model_retry: tuple[str, int] | None = None,
        program_owner=None,
        program_editor=None,
    ) -> dict:
        writer = self._writer(run_id)
        async with AsyncExitStack() as lifetime:
            lifetime.enter_context(writer.claim())
            run = self.show(run_id)
            _require_owner(run)
            plan = run["plan"]
            if plan.get("program_owner") != program_owner:
                raise ValueError("Resume this program from its owning coding turn")
            if program_editor_authority(plan.get("program_editor")) != getattr(program_editor, "program_editor_mode", None):
                raise UnsettledTurn("editor_handoff_pending", "Resume with the original editor program mode and file access")
            if program_owner is not None:
                writer.program_plan = plan
                writer.program_editor = program_editor
            writer.tail = run["through_seq"]
            if worker_cursor is not None and worker_cursor != writer.tail:
                return run
            schedule = run.get("schedule")
            if schedule and schedule["due_utc"] > int(time.time()):
                return run
            if review_retry:
                sid, member = review_retry
                record = run["steps"].get(sid, {})
                if (run["state"] not in ACTIVE_STATES or not record.get("recovery_pending")
                        or {"ordinal": member, "state": "provider_outcome_unknown"}
                        not in record.get("service", {}).get("pending_reviewers", ())):
                    raise ValueError("Select an unconfirmed provider request from a pending workflow review")
            if council_retry:
                sid, sequence = council_retry
                record = run["steps"].get(sid, {})
                if (run["state"] not in ACTIVE_STATES or not record.get("recovery_pending")
                        or not any(item["started_seq"] == sequence
                                   for item in record.get("service", {}).get("unconfirmed", ()))):
                    raise ValueError("Select an unconfirmed provider request from a pending workflow Council")
            if model_retry:
                sid, number = model_retry
                if run["state"] not in ACTIVE_STATES or model_retry_number(run["steps"].get(sid, {})) != number:
                    raise ValueError("Select the displayed retry number from a pending workflow model step")
            if run["state"] not in ACTIVE_STATES:
                if schedule and run["state"] != "cancelled" and "yielded" not in run:
                    await self._yield_occurrence(writer, run["steps"])
                    return self.show(run_id)
                return run
            host = host.for_review(plan.get("swarm_review"))
            if plan["runtime"] != host.digest or (
                "discovery_runtime" in plan and plan["discovery_runtime"] != host.discovery_digest
            ):
                raise ValueError("Workflow tool policy changed since admission")
            outcomes = run["steps"]
            jobs = plan.get("jobs", 1)
            if "model" in plan and model_client is None:
                raise ValueError("This workflow requires its configured guarded model client")
            if "council" in plan and ((model_client is None and council_client is None) or grimoire_runtime is None):
                raise ValueError(
                    "This workflow requires its guarded council client and Grimoire runtime"
                )

            await lifetime.enter_async_context(writer.journal.retain_wal(enabled=host.keep_journal_open))
            if schedule:
                try:
                    if not run["claimed"]:
                        await writer.record("claim", "workflow.claimed", {})
                    elif "yielded" in run:
                        # The admitted request may consume the funds that made the old yield due.
                        # Leave a runnable parent receipt before driving native requests.
                        cursor = run["through_seq"]
                        await writer.record(f"resume:{cursor}", WORKER_RESUMED, {"yield_seq": cursor})
                except JournalConflict:
                    current = self.show(run_id)
                    if current["state"] == "cancelled":
                        return current
                    raise
                now = int(time.time())
                for sid, record in outcomes.items():
                    if _expired(record, now):
                        await self._save(
                            writer,
                            outcomes,
                            sid,
                            "finished",
                            state="denied",
                            reason="approval_expired",
                        )

            pending_searches = {
                sid: record["search_grant"] for sid, record in outcomes.items()
                if record["state"] == "awaiting_approval" and record.get("search_grant")
            }
            if pending_searches:
                revoked = await asyncio.to_thread(
                    inactive_search_grants, self.journal, self.workspace, set(pending_searches.values()),
                )
                for sid, grant in pending_searches.items():
                    if grant in revoked:
                        await self._save(writer, outcomes, sid, "finished", state="failed", reason=_SEARCH_REVOKED)

            scheduler = None
            model_steps = {step["id"]: step for step in plan["steps"] if step["tool"] == ASK}
            ready_model_states = {
                record["state"] for sid, record in outcomes.items()
                if record["state"] in {"approved", "running"}
                and (spec := model_steps.get(record.get("map_step", sid))) is not None
                and ("map_step" in record or "for_each" not in spec)
            }
            if ready_model_states:
                routes = RouteScheduler(self.journal, self.workspace)
                if jobs > 1:
                    await writer.record(
                        f"dispatch:{writer.tail + 1}", "workflow.dispatched", {"jobs": jobs}
                    )
                    scheduled_model = True
                else:
                    groups = await asyncio.to_thread(routes.capacities)
                    instance = plan["model"]["instance"]
                    scheduled_model = any(instance in group["instances"] for group in groups)
                generation = writer.tail
                if scheduled_model or "running" in ready_model_states:
                    # Retire the lost coordinator's slot even if the group
                    # was removed before this recovery.
                    await asyncio.to_thread(routes.start_generation, run_id, generation, recover_existing=jobs == 1)
                if scheduled_model:
                    scheduler = routes
                    ordinals = {step["id"]: index for index, step in enumerate(plan["steps"], 1)}

            async def service_step(step, record, recovering):
                if step["tool"] == PRESENT:
                    # Keep the stream lease through publication and quota release.
                    result, cancelled = await drain_write(
                        run_present(writer, host, record, recovering=recovering)
                    )
                    if cancelled:
                        raise cancelled
                    return result
                request = record["request"]
                if step["tool"] == COUNCIL:
                    return await run_council(
                        model_client,
                        grimoire_runtime,
                        writer,
                        step["id"],
                        record["call_id"],
                        request,
                        capture=council_capture,
                        scoped_client=council_client,
                        **({"retry_request": council_retry[1]} if council_retry and step["id"] == council_retry[0] else {}),
                    )
                if step["tool"] == REVIEW:
                    return await run_review(
                        model_client,
                        self.journal,
                        self.workspace,
                        host,
                        run_id,
                        step["id"],
                        record["call_id"],
                        request,
                        worker_capture=worker_capture,
                        scoped_client=review_client,
                        saved_client=saved_model_client,
                        **({"retry_member": review_retry[1]} if review_retry and step["id"] == review_retry[0] else {}),
                    )
                ordinal = None
                if scheduler:
                    if parent := record.get("map_step"):
                        ordinal = MAX_STEPS + (ordinals[parent] - 1) * MAX_MAPPED_ITEMS + record["ordinal"]
                    else:
                        ordinal = ordinals[step["id"]]
                return await run_workflow_model(
                    model_client,
                    writer,
                    step["id"],
                    record,
                    recovering=recovering,
                    capture=model_capture,
                    saved_client=saved_model_client,
                    retry=model_retry[1] if model_retry and step["id"] == model_retry[0] else None,
                    schedule=scheduler.bind(
                        run_id,
                        generation,
                        ordinal,
                        time.time() + MODEL_TIMEOUT_SECONDS,
                        shared_only=jobs == 1,
                    )
                    if scheduler
                    else None,
                )

            async def drive(step):
                await self._drive_step(
                    writer,
                    host,
                    plan,
                    outcomes,
                    step,
                    service_step,
                    approval_ttl=schedule["approval_ttl_seconds"] if schedule else None,
                )

            if jobs == 1:
                for step in plan["steps"]:
                    await drive(step)
            else:
                await self._drive_parallel(
                    plan["steps"], outcomes, drive, jobs, host.has_tool_hooks
                )
            if schedule:
                await self._yield_occurrence(writer, outcomes)
        return self.show(run_id)

    async def defer_worker(self, run_id: str, cursor: int) -> dict:
        """Park a scheduled run whose host could not be loaded or validated."""
        writer = self._writer(run_id)
        with writer.claim():
            run = self.show(run_id)
            _require_owner(run)
            if (
                run.get("schedule")
                and (run["through_seq"] == cursor or run.get("resumed", {}).get("yield_seq") == cursor)
                and run["state"] in ACTIVE_STATES
            ):
                writer.tail = run["through_seq"]
                try:
                    await writer.record(
                        f"blocked:{cursor}",
                        WORKER_BLOCKED,
                        {"reason": "worker_configuration_unavailable"},
                    )
                except JournalConflict:
                    if self.show(run_id)["state"] != "cancelled":
                        raise
        return self.show(run_id)

    @staticmethod
    async def _yield_occurrence(writer, outcomes):
        waiting = [record for record in outcomes.values() if record["state"] == "awaiting_approval"]
        grants = sorted({
            record["search_grant"] for record in outcomes.values()
            if record.get("search_grant") and (record["state"] == "awaiting_approval" or record.get("recovery_pending"))
        })
        budgets, required = {}, {}
        for record in outcomes.values():
            if waiting_budget := waiting_model_budget(record) or waiting_council_budget(record) or waiting_review_budget(record):
                budget, limit, amount = waiting_budget
                budgets[budget] = min(limit, budgets.get(budget, limit))
                required[budget] = min(amount, required.get(budget, amount))
        await writer.record(
            f"yield:{writer.tail + 1}",
            YIELDED,
            {
                "state": _state(outcomes),
                "approval_expiry": min((record["approval_expires_at"] for record in waiting), default=None),
                **({"waiting_search_grants": grants} if grants else {}),
                **({"waiting_budget_extensions": budgets, "waiting_budget_funds": required} if budgets else {}),
            },
        )

    async def _drive_parallel(self, steps, outcomes, drive, jobs, has_tool_hooks):
        parallel = {ASK, COUNCIL}
        if not has_tool_hooks:
            parallel.update((READ, REVIEW, *ROSTER_TOOLS))
        cohort = []
        for step in steps:
            if step["tool"] in parallel and "for_each" not in step:
                cohort.append(step)
            else:
                await self._drive_cohort(cohort, outcomes, drive, jobs)
                cohort.clear()
                await drive(step)
        await self._drive_cohort(cohort, outcomes, drive, jobs)

    @staticmethod
    async def _drive_cohort(steps, outcomes, drive, jobs):
        pending = {
            step["id"]: step
            for step in steps
            if outcomes[step["id"]]["state"] not in _COMPLETE | {"awaiting_approval"}
        }

        async def attempt(step):
            try:
                await drive(step)
            except Exception as exc:
                # Stop issuing new work on internal errors and let in-flight siblings settle.
                return exc
            return None

        running = set()
        failure = None
        async with asyncio.TaskGroup() as group:
            while pending or running:
                ready = [
                    step
                    for step in pending.values()
                    if all(outcomes[dep]["state"] in _COMPLETE for dep in step["needs"])
                ]
                for step in ready[: jobs - len(running)]:
                    pending.pop(step["id"])
                    running.add(group.create_task(attempt(step)))
                if not running:
                    break
                done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                failure = next(
                    (error for task in done if (error := task.result()) is not None), None
                )
                if failure is not None:
                    break
        if failure is not None:
            raise failure

    async def _drive_step(self, writer, host, plan, outcomes, step, service_step, *, approval_ttl):
        sid, tool = step["id"], step["tool"]
        inputs = plan["inputs"]
        record = outcomes[sid]
        state = record["state"]
        editor_mode = plan.get("program_editor") if tool == PATCH and "program_step" in record else None
        editor_handoff = program_editor_authority(editor_mode) == "handoff"
        if state in _COMPLETE or state == "awaiting_approval":
            return
        if any(outcomes[dep]["state"] not in _COMPLETE for dep in step["needs"]):
            return
        if any(outcomes[dep]["state"] != "succeeded" for dep in step["needs"]):
            await self._save(
                writer, outcomes, sid, "finished", state="skipped", reason="dependency_unsatisfied"
            )
            return
        if "for_each" in step:
            await self._drive_map(writer, host, plan, outcomes, step, service_step, approval_ttl=approval_ttl)
            return
        if state == "running":
            if tool == PROGRAM:
                await self._drive_program(writer, host, plan, outcomes, step, service_step, approval_ttl)
            elif tool in _SERVICE_STEPS:
                await self._execute_service(writer, outcomes, step, service_step, recovering=True)
            else:
                await self._recover(writer, host, outcomes, step, record)
            return
        if not condition_matches(step["when"], inputs, outcomes):
            await self._save(
                writer, outcomes, sid, "finished", state="skipped", reason="condition_false"
            )
            return
        call_id = workflow_call_id(writer.id, sid)
        mapped_target = str(host.root / record["path"]) if "map_step" in record else None
        item = None
        if cap := record.get("item_budget_nusd"):
            item = model_item(record["path"], record["bound_revision"], cap)
        search_grant = None
        if mapped_target is not None:
            origin = outcomes[record["map_step"]]["expansion"]["source"]
            search_grant = origin.get("index", {}).get("search_id")
        try:
            arguments = {} if tool == PROGRAM else {
                key: bound_value(value, inputs, outcomes)
                for key, value in step["arguments"].items()
            }
            if mapped_target is not None:
                if host.target(mapped_target) != mapped_target:
                    raise ValueError("A mapped file changed its resolved path")
                if item is None:
                    arguments["path"] = mapped_target
            if item is not None:
                if state == "approved":
                    await asyncio.to_thread(require_item_revision, host, mapped_target, item["revision"])
                    request = record["request"]
                else:
                    if record.get("evidence_started") and host.has_tool_hooks:
                        await self._save(
                            writer, outcomes, sid, "finished", state="unconfirmed",
                            reason="mapped_evidence_hook_outcome_unknown",
                        )
                        return
                    if not record.get("evidence_started") and not await self._save(
                        writer, outcomes, sid, "evidence_started",
                        search_grant=search_grant, evidence_started=True,
                    ):
                        return
                    arguments["evidence"] = await quote_model_item(host, mapped_target, item)
                    request = (
                        prepare_model(arguments, plan["model"], call_id) if tool == ASK
                        else prepare_council(arguments, plan["council"])
                    )
                    request["item"] = item
            elif tool == PROGRAM:
                request = program_request(host, step, plan, outcomes)
            elif tool == ASK:
                request = prepare_model(arguments, plan["model"], call_id)
            elif tool == COUNCIL:
                request = prepare_council(arguments, plan["council"])
            elif tool == REVIEW:
                discovery = None
                pins = None
                git_files = None
                if isinstance(source := step["arguments"]["items"], dict):
                    upstream = source["step"]
                    if not arguments["items"]:
                        await self._save(
                            writer,
                            outcomes,
                            sid,
                            "finished",
                            state="skipped",
                            reason="no_discovered_files",
                        )
                        return
                    discovery = {
                        "step": upstream,
                        "call_id": outcomes[upstream]["call_id"],
                        "roster_sha256": contract_digest(arguments["items"]),
                    }
                    upstream_record = outcomes[upstream]
                    pins = roster_revisions(upstream_record)
                    discovery.update(roster_provenance(upstream_record))
                    search_grant = discovery.get("index", {}).get("search_id")
                    if arguments.get("source") == "git-head":
                        git_files = bind_review_git_head(self.workspace, upstream_record)
                request = await asyncio.to_thread(
                    prepare_review, host, arguments, plan["model"], discovery=discovery, expected_revisions=pins,
                    profile=plan.get("swarm_review"), review_roles=plan.get("review_roles"),
                    review_routes=plan.get("review_routes"),
                    review_engines=plan.get("review_engines"),
                    git_files=git_files,
                )
            elif tool == PRESENT:
                request = await asyncio.to_thread(prepare_present, host, arguments)
            elif tool == GIT_CHANGED:
                request = await prepare_git_roster(host, arguments)
            elif tool == INDEX_RANKED:
                args = await asyncio.to_thread(index_arguments, host, arguments)
                search_grant = args["search_id"]
                request = {"arguments": args}
            elif editor_handoff and state == "approved":
                request = record["request"]
            elif editor_mode == VERSIONED_PROGRAM_EDITOR:
                request = await asyncio.to_thread(host.prepare, tool, arguments, versioned_editor=True)
            else:
                request = await asyncio.to_thread(host.prepare, tool, arguments)
            if editor_mode:
                request = {**request, "editor": editor_mode}
            if mapped_target is not None and item is None and request["arguments"]["path"] != mapped_target:
                raise ValueError("A mapped file changed its resolved path")
            if "program_step" in record and request["arguments"]["path"] != record["program_arguments"]["path"]:
                raise ValueError("A program binding changed its resolved path")
        except (OSError, ValueError, RuntimeError) as exc:
            await self._save(writer, outcomes, sid, "finished", state="failed", reason=str(exc))
            return
        needs_approval = (
            tool in _SERVICE_STEPS or tool == PATCH or host.definition(tool).requires_approval
        )
        if needs_approval:
            approval = contract_digest({"call_id": call_id, "tool": tool, "request": request})
            if state != "approved":
                await self._save(
                    writer,
                    outcomes,
                    sid,
                    "approval_requested",
                    search_grant=search_grant,
                    state="awaiting_approval",
                    call_id=call_id,
                    approval=approval,
                    request=request,
                    **(
                        {"approval_expires_at": int(time.time()) + approval_ttl}
                        if approval_ttl
                        else {}
                    ),
                )
                return
            if approval != record["approval"]:
                await self._save(
                    writer,
                    outcomes,
                    sid,
                    "finished",
                    state="failed",
                    reason="approved_request_changed",
                )
                return
        if editor_mode == "buffer":
            proof = request["proof"]
            if problem := await writer.program_editor.check_editor_buffer(
                MutationPreview(proof["path"], revision=proof["before"], proposed_revision=proof["after"]),
            ):
                await self._save(writer, outcomes, sid, "finished", state="failed", reason=problem)
                return
        started = await self._save(
            writer,
            outcomes,
            sid,
            "started",
            search_grant=search_grant,
            state="running",
            call_id=call_id,
            request=request,
            **({"expires_at": int(time.time()) + RETENTION_SECONDS} if tool == PRESENT else {}),
        )
        if not started:
            return
        if tool == PROGRAM:
            await self._drive_program(writer, host, plan, outcomes, step, service_step, approval_ttl)
        elif tool in _SERVICE_STEPS:
            await self._execute_service(writer, outcomes, step, service_step, recovering=False)
        elif editor_handoff:
            await self._confirm_program_edit(writer, host, outcomes, step, outcomes[sid])
        else:
            await self._execute(writer, host, outcomes, step, request)

    async def _confirm_program_edit(self, writer, host, outcomes, step, record):
        sid, native = step["id"], record["request"]
        proof = native["proof"]
        try:
            target = await asyncio.to_thread(host.target, proof["path"])
        except (OSError, ValueError, RuntimeError):
            target = None
        if target != proof["path"]:
            raise UnsettledTurn("editor_handoff_changed", "The reviewed program edit left its scope")
        owner = writer.program_plan["program_owner"]
        request = {
            "turn_id": owner["turn"], "step": owner["step"], "call_id": record["call_id"],
            "request_id": record["approval"], "file": proof, "diff": native["diff"],
            "workflow_id": writer.id, "workflow_step": sid, "parent_call_id": owner["call_id"],
        }
        decision = await writer.program_editor.confirm_editor_edit(request, versioned=native.get("versioned"))
        if decision is True:
            await self._settle(
                writer, outcomes, step, {"path": proof["path"], "revision": proof["after"]},
                recovery="editor_acknowledged",
            )
        else:
            reason = "editor_revision_conflict" if decision == EDITOR_EDIT_CONFLICT else "editor_edit_skipped"
            await self._save(writer, outcomes, sid, "finished", state="failed", reason=reason)

    async def _drive_program(self, writer, host, plan, outcomes, step, service_step, approval_ttl):
        sid = step["id"]
        record = outcomes[sid]
        request = record["request"]
        calls = record.get("program_calls", [])
        ordinal = 0
        if calls:
            child = outcomes[calls[-1]]
            if child["state"] == "awaiting_approval":
                return
            if child["state"] == "running":
                pending_step = binding_step(calls[-1], child)
                if program_editor_authority(child["request"].get("editor")) == "handoff":
                    await self._confirm_program_edit(writer, host, outcomes, pending_step, child)
                else:
                    await self._recover(writer, host, outcomes, pending_step, child)

        async def call(tool, raw):
            nonlocal ordinal
            ordinal += 1
            if ordinal > request["arguments"]["max_calls"]:
                raise ProgramFailure("Program exceeded its native call limit")
            digest = binding_digest(tool, raw)
            identifier = f"{sid}:{ordinal}"
            if child := outcomes.get(identifier):
                if child["program_sha256"] != digest:
                    raise ProgramFailure("Program replay did not reproduce the original binding")
            else:
                arguments = await asyncio.to_thread(require_binding, host, request["arguments"], tool, raw)
                body = {
                    "step": sid, "id": identifier, "tool": tool, "arguments": arguments,
                    "call_id": workflow_call_id(writer.id, identifier), "program_sha256": digest,
                }
                await self._record_step(writer, identifier, "program_call", body, None)
                introduce_binding(writer.id, sid, outcomes, body)
                child = outcomes[identifier]
            await self._drive_step(
                writer, host, plan, outcomes, binding_step(identifier, child),
                service_step, approval_ttl=approval_ttl,
            )
            if child["state"] == "awaiting_approval":
                raise _ProgramPaused
            if child["state"] != "succeeded":
                detail = child.get("reason", child["state"])
                raise ProgramFailure(f"Program binding {identifier} settled as {detail}")
            return child["outputs"]

        try:
            value = await run_program(request["runtime"], request["arguments"], call)
            if ordinal != len(record.get("program_calls", [])):
                raise ProgramFailure("Program completed without consuming its original bindings")
            exported = program_exports(value, ordinal)
        except _ProgramPaused:
            return
        except (JournalConflict, UnsettledTurn):
            raise
        except (OSError, ValueError) as exc:
            children = [outcomes[child] for child in record.get("program_calls", [])]
            for identifier, child in zip(record.get("program_calls", []), children, strict=True):
                if child["state"] not in _COMPLETE:
                    await self._save(
                        writer, outcomes, identifier, "finished", state="skipped", reason="program_ended",
                    )
            state = "unconfirmed" if any(child["state"] == "unconfirmed" for child in children) else "failed"
            await self._save(writer, outcomes, sid, "finished", state=state, reason=str(exc)[:1024])
            return
        await self._save(
            writer, outcomes, sid, "finished", state="succeeded", program_count=ordinal,
            outputs={key: exported[key] for key in step["exports"]},
        )

    async def _drive_map(self, writer, host, plan, outcomes, step, service_step, *, approval_ttl):
        sid = step["id"]
        record = outcomes[sid]
        if record["state"] == "pending":
            if not condition_matches(step["when"], plan["inputs"], outcomes):
                await self._save(writer, outcomes, sid, "finished", state="skipped", reason="condition_false")
                return
            try:
                expansion = await asyncio.to_thread(freeze_items, host, step, outcomes)
            except (OSError, ValueError) as exc:
                await self._save(writer, outcomes, sid, "finished", state="failed", reason=str(exc))
                return
            body = {"step": sid, "state": "running", "call_id": workflow_call_id(writer.id, sid), "expansion": expansion}
            guard = expansion["source"].get("index", {}).get("search_id")
            try:
                await self._record_step(writer, sid, "expanded", body, guard)
            except SearchGrantRevoked:
                await self._save(writer, outcomes, sid, "finished", state="failed", reason=_SEARCH_REVOKED)
                return
            expand_map(writer.id, step, outcomes, body)
        children = [(child, outcomes[child]) for child in mapped_ids(sid, record)]

        async def drive(child):
            sub = outcomes[child["id"]]
            if sub["state"] in _COMPLETE:
                return
            if reason := sub.get("map_error"):
                await self._save(writer, outcomes, child["id"], "finished", state="failed", reason=reason)
                return
            await self._drive_step(
                writer, host, plan, outcomes, child, service_step, approval_ttl=approval_ttl,
            )

        specs = [child_plan(step, child, outcome) for child, outcome in children]
        if step["tool"] in MAPPED_MODEL_TOOLS | {READ} and not host.has_tool_hooks and plan.get("jobs", 1) > 1:
            await self._drive_cohort(specs, outcomes, drive, plan["jobs"])
        else:
            for child in specs:
                await drive(child)
        if all(outcome["state"] in _COMPLETE for _, outcome in children):
            await self._save(writer, outcomes, sid, "finished", **collect_results(step, children))

    async def _execute_service(self, writer, outcomes, step, service_step, *, recovering):
        sid = step["id"]
        record = outcomes[sid]
        result = await service_step(step, record, recovering)
        if result.get("recovery_pending"):
            grant = record.get("search_grant")
            if step["tool"] in {COUNCIL, REVIEW} and grant and await asyncio.to_thread(
                inactive_search_grants, writer.journal, writer.workspace, (grant,),
            ):
                service = result["service"]
                unsent = service.get("through_seq") == 0 or service.get("generation") == 0 or (
                    service.get("budget_waiting") and not (
                        service.get("unconfirmed") or service.get("pending_reviewers") or service.get("prior_unconfirmed")
                    )
                )
                await self._save(
                    writer, outcomes, sid, "finished", reason=_SEARCH_REVOKED,
                    state="failed" if unsent else "unconfirmed", service=service,
                )
                return
            if any(record.get(key) != value for key, value in result.items()):
                body = {"step": sid, **result}
                await writer.record(f"recovery_pending:{sid}:{writer.tail + 1}", "step.recovery_pending", body)
                _apply(outcomes, body)
            return
        if step["tool"] == REVIEW and result.get("reason") == _SEARCH_REVOKED:
            if prior := record.get("service", {}).get("prior_unconfirmed"):
                result["state"] = "unconfirmed"
                result["service"]["prior_unconfirmed"] = prior
        value = result.pop("value", None)
        if value is not None:
            result["outputs"] = {key: value[key] for key in step["exports"]}
        await self._save(writer, outcomes, sid, "finished", **result)

    async def _recover(self, writer, host, outcomes, step, record):
        request, sid, tool = record["request"], step["id"], step["tool"]
        if host.has_tool_hooks:
            await self._save(
                writer,
                outcomes,
                sid,
                "finished",
                state="unconfirmed",
                reason="hook_outcome_unknown",
            )
            return
        if tool == READ or tool in ROSTER_TOOLS:
            recovery = {
                READ: "read_replayed", GLOB: "discovery_replayed", GIT_CHANGED: "git_comparison_replayed",
                INDEX_RANKED: "ranked_roster_replayed",
            }[tool]
            await self._execute(writer, host, outcomes, step, request, recovery=recovery)
            return
        try:
            recovered = await asyncio.to_thread(
                reconcile_edit,
                {
                    "id": record["call_id"],
                    "name": host.tools[tool].name,
                    "arguments": request["arguments"],
                },
                host.tools[tool],
                request["proof"],
            )
        except UnsettledTurn:
            await self._save(
                writer,
                outcomes,
                sid,
                "finished",
                state="unconfirmed",
                reason="post_image_unconfirmed",
            )
        else:
            await self._settle(
                writer, outcomes, step, recovered["result"], recovery="post_image_observed"
            )

    async def _execute(self, writer, host, outcomes, step, request, *, recovery=None):
        sid, tool = step["id"], step["tool"]
        if tool == INDEX_RANKED:
            result = await host.invoke(tool, request["arguments"], journal=writer.journal)
        else:
            result = await host.invoke(tool, request["arguments"])
        payload = result.get("result") or {}
        success = tool_outcome_ok(host.definition(tool).name, result)
        if success and tool == READ and "map_step" in outcomes[sid] and (
            payload.get("path") != request["arguments"]["path"]
            or payload.get("revision") != request["arguments"]["expected_revision"]
        ):
            await self._save(writer, outcomes, sid, "finished", state="failed", reason="mapped_read_binding_changed")
            return
        if proof := request.get("proof"):
            revision = await asyncio.to_thread(_observed_revision, proof["path"])
            if (
                success
                and (
                    payload.get("path") != proof["path"]
                    or payload.get("revision") != proof["after"]
                    or revision != proof["after"]
                )
            ) or (not success and revision != proof["before"]):
                await self._save(
                    writer,
                    outcomes,
                    sid,
                    "finished",
                    state="unconfirmed",
                    reason="post_image_unconfirmed",
                )
                return
        if not success:
            await self._save(
                writer,
                outcomes,
                sid,
                "finished",
                state="failed",
                reason=(result.get("error") or payload.get("error") or "tool_failed")[:1024],
            )
            return
        await self._settle(writer, outcomes, step, payload, recovery=recovery, discovery_limit=host.discovery_limit)

    async def _settle(self, writer, outcomes, step, payload, *, recovery, discovery_limit=DEFAULT_REVIEW_MEMBERS):
        if step["tool"] == READ and "text" in step["exports"]:
            payload = {
                **payload,
                "text": "\n".join(row.partition("|")[2] for row in payload["lines"]),
            }
        outputs = {key: payload.get(key) for key in step["exports"]}
        if any(
            type(value) is not OUTPUT_TYPES[step["tool"]][key] for key, value in outputs.items()
        ):
            await self._save(
                writer,
                outcomes,
                step["id"],
                "finished",
                state="failed",
                reason="invalid_tool_output",
            )
            return
        tool = step["tool"]
        if validate := _ROSTER_RECEIPTS.get(tool):
            validate(
                payload.get("collection"), outputs, outcomes[step["id"]]["request"]["arguments"], self.workspace,
                max_items=discovery_limit,
            )
        await self._save(
            writer,
            outcomes,
            step["id"],
            "finished",
            search_grant=payload["search_id"] if tool == INDEX_RANKED else None,
            state="succeeded",
            outputs=outputs,
            **({"revision": payload["revision"]} if tool not in ROSTER_TOOLS else {}),
            **({"collection": payload["collection"]} if tool in _ROSTER_RECEIPTS else {}),
            **({"recovery": recovery} if recovery else {}),
        )

    @staticmethod
    async def _record_step(writer, sid, kind, body, search_grant):
        guard = partial(require_search_grant, workspace=writer.workspace, identifier=search_grant) if search_grant else None
        await writer.record(f"{kind}:{sid}", f"step.{kind}", body, **({"before_insert": guard} if guard else {}))

    async def _save(self, writer, outcomes, sid, kind, *, search_grant=None, **fields):
        body = {"step": sid, **fields, **({"search_grant": search_grant} if search_grant else {})}
        try:
            await self._record_step(writer, sid, kind, body, search_grant)
        except SearchGrantRevoked:
            body = {"step": sid, "state": "failed", "reason": _SEARCH_REVOKED}
            await self._record_step(writer, sid, "finished", body, None)
            _apply(outcomes, body)
            return False
        _apply(outcomes, body)
        return True


def _observed_revision(path: str) -> str | None:
    try:
        candidate = Path(path)
        if str(candidate.resolve()) == path:
            if candidate.is_file():
                return file_revision(candidate)
            if not candidate.exists():
                return "absent"
    except (OSError, RuntimeError):
        pass
    return None


def _source_size(path: str) -> int:
    try:
        return Path(path).stat().st_size
    except FileNotFoundError:
        return 0


def _workflow_roots(root: Path, configured: list[str]) -> list[str]:
    if not configured:
        return [str(root)]
    roots = set()
    for raw in configured:
        path = Path(raw).expanduser().resolve()
        if path.is_relative_to(root):
            roots.add(str(path))
        elif root.is_relative_to(path):
            roots.add(str(root))
    return sorted(roots)
