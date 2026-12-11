"""Scope program bindings and project the durable calls made by a workflow worker."""

from __future__ import annotations

from pathlib import Path

from wairu.sessions.coding_program_contract import (
    VERSIONED_PROGRAM_EDITOR,
    program_editor_authority,
)
from wairu.sessions.editor_edit import valid_editor_apply
from wairu.sessions.journal import contract_digest
from wairu.sessions.program_sandbox import ProgramFailure, frame_bytes
from wairu.sessions.workflow_maps import workflow_call_id
from wairu.sessions.workflow_plan import OUTPUT_TYPES, PATCH, PROGRAM_TOOLS, bound_value

_ARG_TYPES = {"string": str, "integer": int, "boolean": bool}
_IMMUTABLE = {"program_step", "program_tool", "program_arguments", "program_sha256", "program_path", "ordinal"}
_MAX_CALL_ARGUMENT_BYTES = 32 * 1024


def program_request(host, step, plan, outcomes):
    arguments = step["arguments"]
    data = {key: bound_value(value, plan["inputs"], outcomes) for key, value in arguments["inputs"].items()}
    path = host.target(bound_value(arguments["path"], plan["inputs"], outcomes))
    if not Path(path).is_dir():
        raise ProgramFailure("A program scope must be an existing workspace directory")
    request = {**arguments, "path": path, "inputs": data}
    frame_bytes({key: request[key] for key in ("source", "inputs", "tools")})
    return {"arguments": request, "runtime": plan["program_runtime"]}


def require_binding(host, request, tool, arguments):
    if type(tool) is not str or tool not in request["tools"]:
        raise ProgramFailure("Program tool is outside the approved binding list")
    fields = host.definition(tool).parameters
    if (
        arguments.keys() - fields.keys()
        or any(field.get("required") and key not in arguments for key, field in fields.items())
        or any(type(value) is not _ARG_TYPES.get(fields[key]["type"]) for key, value in arguments.items())
        or len(frame_bytes(arguments)) > _MAX_CALL_ARGUMENT_BYTES
    ):
        raise ProgramFailure("Program arguments do not match the native tool schema or size limit")
    root = request["path"]
    relative = arguments["path"]
    if any(part in {"", ".", ".."} for part in relative.split("/")) or "\x00" in relative:
        raise ProgramFailure("Program tools require a literal path relative to the approved directory")
    try:
        if host.target(root) != root or not Path(root).is_dir():
            raise ProgramFailure("The approved program directory changed")
        target = host.target(str(Path(root) / relative))
    except (OSError, UnicodeError, RuntimeError) as exc:
        raise ProgramFailure("The program path could not bind within the approved directory") from exc
    if not Path(target).is_relative_to(root):
        raise ProgramFailure("Program binding path is outside the approved directory")
    return {**arguments, "path": target}


def introduce_binding(run_id, step, outcomes, body):
    parent = outcomes[step]
    request = parent.get("request", {}).get("arguments", {})
    calls = parent.get("program_calls", [])
    ordinal = len(calls) + 1
    sid = f"{step}:{ordinal}"
    tool, args = body.get("tool"), body.get("arguments")
    if (
        parent["state"] != "running" or ordinal > request.get("max_calls", 0)
        or (calls and outcomes[calls[-1]]["state"] != "succeeded")
        or body.get("id") != sid or sid in outcomes or body.get("call_id") != workflow_call_id(run_id, sid)
        or type(tool) is not str or tool not in PROGRAM_TOOLS or tool not in request["tools"]
        or type(args) is not dict or type(args.get("path")) is not str
        or not Path(args["path"]).is_absolute() or not Path(args["path"]).is_relative_to(request["path"])
        or ".." in Path(args["path"]).parts or type(body.get("program_sha256")) is not str
    ):
        raise ValueError("Program call receipt is outside its admitted workflow binding")
    parent["program_calls"] = [*calls, sid]
    outcomes[sid] = {
        "state": "pending", "program_step": step, "program_tool": tool, "ordinal": ordinal,
        "program_arguments": args, "program_sha256": body["program_sha256"],
        "program_path": Path(args["path"]).relative_to(request["path"]).as_posix(),
    }


def binding_step(sid, record):
    tool = record["program_tool"]
    return {
        "id": sid, "tool": tool, "arguments": record["program_arguments"], "needs": [], "when": True,
        "exports": list(OUTPUT_TYPES[tool]),
    }


def verify_binding_event(run_id, kind, body, record, editor_mode=None):
    if _IMMUTABLE.intersection(body):
        raise ValueError("A program call receipt cannot change its binding")
    if kind in {"step.approval_requested", "step.started"}:
        request = body.get("request", {})
        args = request.get("arguments", {})
        if (
            body.get("call_id") != workflow_call_id(run_id, body["step"])
            or args.get("path") != record["program_arguments"]["path"]
            or request.get("editor") != (editor_mode if record["program_tool"] == PATCH else None)
            or (record["state"] == "approved" and record.get("request") != body.get("request"))
        ):
            raise ValueError("A program call differs from its bound path or approved request")
        if "versioned" in request:
            proof = request.get("proof")
            if (
                editor_mode != VERSIONED_PROGRAM_EDITOR or record["program_tool"] != PATCH
                or not isinstance(proof, dict) or set(proof) != {"path", "before", "after"}
                or proof["path"] != args["path"] or proof["before"] != args.get("expected_revision")
                or proof["after"] == "absent" or not valid_editor_apply(request["versioned"], [proof])
            ):
                raise ValueError("A program editor operation differs from its exact patch preview")
        if kind == "step.approval_requested" and (
            record["state"] != "pending" or body.get("approval") != contract_digest({
                "call_id": body["call_id"], "tool": record["program_tool"], "request": body["request"],
            })
        ):
            raise ValueError("Invalid program binding offer")
    elif "request" in body or "call_id" in body:
        raise ValueError("A program binding outcome cannot replace the native request")
    if kind == "step.decided" and (
        record["state"] != "awaiting_approval" or body.get("approval") != record["approval"]
        or body.get("state") != body.get("decision") or body.get("decision") not in {"approved", "denied"}
    ):
        raise ValueError("A program binding decision differs from its native offer")
    if (
        kind == "step.finished" and body.get("state") == "succeeded"
        and program_editor_authority(editor_mode) == "handoff" and record["program_tool"] == PATCH
    ):
        proof = record.get("request", {}).get("proof") or {}
        if (
            record["state"] != "running" or not proof
            or body.get("outputs") != {"path": proof["path"], "revision": proof["after"]}
            or body.get("recovery") != "editor_acknowledged"
        ):
            raise ValueError("The program edit lacks its exact editor acknowledgment")


def binding_digest(tool, arguments):
    # Use the exact request before path binding. The same code must retrace
    # the original order to receive previously settled results.
    frame_bytes(arguments)
    return contract_digest({"tool": tool, "arguments": arguments})


def program_exports(value, count):
    return {"result": {"value": value}, "text": frame_bytes(value).decode("ascii"), "count": count}
