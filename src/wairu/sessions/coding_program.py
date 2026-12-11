"""Run a model-proposed program as a durable child of its recorded coding turn."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from grimoire.rituals.parser import parse_ritual

from wairu.plugins.base import ToolDefinition
from wairu.plugins.builtin.files import FilesPlugin
from wairu.sessions.coding_program_contract import (
    PROGRAM_TOOL,
    PROGRAM_TOOLS,
    VERSIONED_PROGRAM_EDITOR,
    owner_scope,
    program_effect,
)
from wairu.sessions.coding_receipts import ProgramApprovalRequired, UnsettledTurn
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, contract_digest
from wairu.sessions.mutation_preview import MutationPreview
from wairu.sessions.program_sandbox import MAX_PROGRAM_BYTES, ProgramFailure, program_runtime
from wairu.sessions.workflow_plan import MAX_PROGRAM_CALLS, PATCH, PROGRAM, compile_workflow
from wairu.sessions.workflows import ACTIVE_STATES, WorkflowApprovalError, Workflows, WorkflowTools

_STEP = "program"
_MODEL_RESULT_BYTES = 16 * 1024


@dataclass(frozen=True)
class CodingProgram:
    host: WorkflowTools
    editor: object | None = None


async def _requires_recorded_turn(**_arguments):
    raise ValueError("Program execution requires an owning recorded coding turn")


def program_definition(bindings):
    return ToolDefinition(
        PROGRAM_TOOL,
        (
            "Run a Python function body in an isolated worker with inputs and tools. "
            "Set path to a workspace-relative directory. Return a JSON value. "
            "Declare the qualified file bindings you need and call them by the final name, "
            "for example tools.read_file_lines(path='a.txt'). The user reviews the program "
            "and independently approves each proposed patch. Use this tool alone in a tool round."
        ),
        {"type": "object", "additionalProperties": False,
         "required": ["path", "source", "tools"], "properties": {
             "path": {"type": "string"},
             "source": {"type": "string", "maxLength": MAX_PROGRAM_BYTES},
             "tools": {"type": "array", "uniqueItems": True, "items": {"type": "string", "enum": list(bindings)}},
             "inputs": {"type": "object", "additionalProperties": {"type": ["string", "integer", "boolean"]}},
             "max_calls": {"type": "integer", "minimum": 1, "maximum": MAX_PROGRAM_CALLS},
             "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 30},
         }},
        handler=_requires_recorded_turn, requires_approval=True, risk_level="high", exclusive=True,
    )


def _covers_roots(allowed, roots):
    native_roots = [Path(path).expanduser().resolve() for path in allowed]
    return not native_roots or all(
        any(Path(path).is_relative_to(grant) for grant in native_roots) for path in roots
    )


async def prepare_program_host(config, workspace, entries, allowed, hooks, *, editor_mode=None):
    if not allowed(PROGRAM_TOOL) or any(td.name == PROGRAM_TOOL for td, _ in entries):
        return None
    root = Path(workspace)
    host = await WorkflowTools.load(root, config)
    selected = {}
    for tool in sorted(PROGRAM_TOOLS):
        if editor_mode == "handoff" and tool == PATCH and host.has_tool_hooks:
            continue
        name = tool.rsplit(".", 1)[1]
        definition = host.tools.get(tool)
        pair = next(((td, source) for td, source in entries if td.name == name), None)
        if definition is None or pair is None or not allowed(name):
            continue
        native, source = pair
        plugin = getattr(native.handler, "__self__", None)
        if (
            source is not None or type(plugin) is not FilesPlugin or getattr(plugin, "worker_checkout", None)
            or getattr(native.handler, "__func__", None) is not getattr(FilesPlugin, name)
            or native.execution_target == "remote"
            or any(getattr(native, key) != getattr(definition, key)
                   for key in ("parameters", "requires_approval", "risk_level"))
        ):
            continue
        if not await asyncio.to_thread(_covers_roots, plugin.allowed_dirs, host.files.allowed_dirs):
            continue
        if name == "read_file_lines" and host.files.max_read_size > plugin.max_read_size:
            continue
        selected[tool] = definition
    if not selected or getattr(host.hooks, "settings", None) != getattr(hooks, "settings", None):
        return None
    return WorkflowTools(root, config.get("wairu", {}), host.files, selected, provider_config=config)


def _plan(host, profile, owner, arguments, editor_mode):
    scope = arguments.get("path")
    if type(scope) is not str or not scope or scope.startswith(("/", "~")) or ".." in scope.split("/"):
        raise ProgramFailure("Choose a program directory relative to the recorded workspace")
    target = host.target(scope)
    if not Path(target).is_relative_to(host.root) or not Path(target).is_dir():
        raise ProgramFailure("Choose an existing program directory inside the recorded workspace")
    inputs = arguments.get("inputs", {})
    if type(inputs) is not dict or any(type(value) not in (str, int, bool) for value in inputs.values()):
        raise ProgramFailure("Model program inputs must be named scalar values")
    ritual = parse_ritual({"id": "wairu/coding-program", "steps": [{
        "id": _STEP, "wairu": {"tool": PROGRAM, "arguments": {**arguments, "path": target},
                             "exports": ["result", "text", "count"]},
    }]})
    return compile_workflow(
        ritual, {}, host.tools, layer="recorded-coding", runtime=host.digest,
        program_runtime=profile["runtime"], program_owner=owner,
        program_editor=editor_mode,
    )


async def enroll_program_profile(host):
    try:
        runtime = await program_runtime()
    except ProgramFailure:
        return None
    return {"runtime": runtime, "host_sha256": host.digest, "bindings": list(host.tools)}


async def _decide(store, workflow, sid, record, prompt):
    digest = record["approval"]
    task = asyncio.create_task(prompt(sid, record))
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=0.1)
            busy = False
            prompt_error = None
            if done:
                try:
                    await store.decide_receipt(workflow, digest, task.result(), step=sid)
                except CoordinatorBusy:
                    busy = True
                except (JournalConflict, WorkflowApprovalError):
                    # A second terminal may already have decided this exact offer.
                    pass
                except UnsettledTurn as exc:
                    prompt_error = exc
            status = await asyncio.to_thread(store.approval_status, workflow, digest, step=sid)
            if status["state"] in {"approved", "denied"}:
                return
            if status["state"] != "pending" or (done and not busy):
                if prompt_error is not None and status["state"] == "pending":
                    raise prompt_error
                raise UnsettledTurn("program_approval_changed", "The native program offer is no longer pending")
            if busy:
                await asyncio.sleep(0.05)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def execute_coding_program(receipts, step, call, program, definition, approve, allowed):
    host, editor = program.host, program.editor
    editor_mode = receipts.program_editor_mode
    profile = receipts.program_profile
    owner = owner_scope(receipts.id, step, call)
    store = Workflows(receipts.journal, host.root)
    key = receipts.call_key(step, call["id"])
    original = (receipts.effects.get(key, {}).get("proof") or {}).get("program")
    if original is None:
        plan_editor = editor_mode
        if editor_mode == "handoff" and getattr(editor, "versioned_edit", False) is True:
            plan_editor = VERSIONED_PROGRAM_EDITOR
        try:
            plan = await asyncio.to_thread(_plan, host, profile, owner, call["arguments"], plan_editor)
        except (ValueError, OSError) as exc:
            return False, None, str(exc)[:512]
        effect = program_effect(owner, plan["sha256"])
        await receipts.add_call(
            "effect.started", step, call["id"], call_id=call["id"], proof={"program": effect},
            before_insert=partial(store.open_in_transaction, run_id=effect["workflow"], plan=plan),
        )
    else:
        effect = original
    workflow = effect["workflow"]
    report = await asyncio.to_thread(store.show, workflow)
    if report["plan"]["sha256"] != effect["plan_sha256"] or report["plan"].get("program_owner") != owner:
        raise UnsettledTurn("contract_changed", "The program workflow does not match the recorded coding call")

    async def prompt(sid, record):
        request = record["request"]
        tool = definition if sid == _STEP else host.definition(record["program_tool"])
        preview, details = None, {**request["arguments"], "workflow": workflow, "workflow_step": sid}
        if sid == _STEP:
            details["runtime"] = request["runtime"]["profile"]
            if editor_mode:
                details["editor"] = report["plan"]["program_editor"]
        if proof := request.get("proof"):
            preview = MutationPreview(
                proof["path"], is_creation=proof["before"] == "absent", diff=request["diff"],
                revision=proof["before"], proposed_revision=proof["after"],
            )
        if editor is not None:
            return await editor.approve_program(tool, details, preview, owner, workflow, sid, record)
        return await approve(tool, details, preview, record["approval"])

    def require_grants():
        if not allowed(PROGRAM_TOOL) or any(not allowed(tool.rsplit(".", 1)[1]) for tool in host.tools):
            raise UnsettledTurn("policy_blocked", "The active native tool grants changed while the program was open")

    while report["state"] in ACTIVE_STATES:
        require_grants()
        pending = [(sid, record) for sid, record in report["steps"].items() if record["state"] == "awaiting_approval"]
        if pending:
            [(sid, record)] = pending
            if approve is None:
                tool = PROGRAM_TOOL if sid == _STEP else record["program_tool"]
                raise ProgramApprovalRequired(workflow, sid, record["approval"], tool)
            await _decide(store, workflow, sid, record, prompt)
            require_grants()
        after = await store.run(workflow, host, program_owner=owner, program_editor=editor)
        if after["through_seq"] == report["through_seq"]:
            raise UnsettledTurn("program_outcome_unknown", "The native program did not advance")
        report = after

    record = report["steps"][_STEP]
    if record["state"] == "unconfirmed":
        raise UnsettledTurn("program_outcome_unknown", f"Inspect the original program workflow {workflow}")
    payload = {"workflow": workflow, "through_seq": report["through_seq"], "state": report["state"]}
    if report["state"] != "completed":
        return False, payload, record.get("reason", report["state"])
    outputs = record["outputs"]
    payload["count"] = outputs["count"]
    text = outputs["text"]
    if len(text.encode()) <= _MODEL_RESULT_BYTES:
        payload["value"] = outputs["result"]["value"]
    else:
        payload["retained"] = {"bytes": len(text.encode()), "sha256": contract_digest(outputs["result"])}
    return True, payload, None
