"""Recover recorded MCP tool catalogs and unanswered effects."""

import asyncio
import json
from hashlib import sha256
from pathlib import Path

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.mcp_output import (
    MCP_ARTIFACT_BYTES,
    MCP_INLINE_BYTES,
    MCP_OUTPUT_VERSION,
    retain_mcp_output,
    valid_mcp_output,
)
from wairu.sessions.tool_observation import unique_observation_fields

MCP_OWNER_RESULT = "mcp_operator_observation"
_SOURCE = "operator_observation"
_ERROR_PREFIX = "Operator-observed MCP failure: "


def valid_mcp_catalog_names(names):
    return (isinstance(names, list)
            and all(isinstance(name, str) and name and name.isprintable() for name in names)
            and names == sorted(set(names)))


def project_recorded_mcp_catalog(definitions, attempt, advertisable):
    """Select recorded MCP definitions and their eligible bindings."""
    current = {}
    blocked = set()
    for tool in definitions:
        binding = getattr(getattr(tool, "handler", None), "mcp_contract", None)
        if isinstance(binding, str):
            if advertisable(tool):
                current[tool.name] = binding
            else:
                blocked.add(tool.name)
    observed = current.keys() | blocked
    if not observed or not attempt:
        return current, blocked, set()
    from wairu.sessions.tool_inventory_receipts import saved_catalog_members

    names = attempt.get("mcp_catalog_names")
    if names is None:
        names = saved_catalog_members(attempt["tool_inventory"], current)
        if names is None:
            return current, blocked, set()
    eligible = set(names)
    original = {name: binding for name, binding in current.items() if name in eligible}
    expected = attempt.get("mcp_catalog_sha256")
    # Earlier receipts can propose a subset from their inventory. The
    # dispatcher still has to match the saved digest of the entire runtime.
    if expected is not None and contract_digest(original) != expected:
        return current, blocked, set()
    saved_blocked = attempt.get("mcp_catalog_blocked_names")
    known = (eligible | set(saved_blocked) if saved_blocked is not None
             else saved_catalog_members(attempt["tool_inventory"], observed, include_blocked=True))
    added = current.keys() - eligible
    if known is not None:
        added.update(observed - known)
    return original, blocked - added, added


def _validate_observation(observation):
    if isinstance(observation, dict):
        if observation.get("success") is True and observation.keys() == {"success", "result"}:
            return
        if (observation.get("success") is False and observation.keys() == {"success", "error"}
                and isinstance(observation["error"], str) and observation["error"].strip()):
            return
    raise ValueError('Use {"success":true,"result":VALUE} or {"success":false,"error":"MESSAGE"}.')


def _check_size(observation, *, inline=False):
    try:
        encoded = json.dumps(observation, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Use valid, finite UTF-8 JSON for the observed MCP result.") from None
    if len(encoded) > MCP_INLINE_BYTES and (inline or observation["success"] is False):
        raise ValueError("The observed MCP result must be at most 8 KiB of JSON.")
    if len(encoded) > MCP_ARTIFACT_BYTES:
        raise ValueError("The observed MCP result must be at most 16 MiB of JSON.")
    return len(encoded)


def read_mcp_observation(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError("Choose a JSON file containing the observed MCP result.")
    with path.open("rb") as source:
        data = source.read(MCP_ARTIFACT_BYTES + 1)
    if len(data) > MCP_ARTIFACT_BYTES:
        raise ValueError("The observed MCP result must be at most 16 MiB of JSON.")
    try:
        observation = json.loads(data.decode("utf-8"), object_pairs_hook=unique_observation_fields)
    except (ValueError, RecursionError):
        raise ValueError("Use valid UTF-8 JSON with unique field names.") from None
    _validate_observation(observation)
    _check_size(observation)
    return observation


def _result(call, observation):
    success = observation["success"]
    return {
        "tool_name": call["name"], "call_id": call["id"], "success": success, "recovery": MCP_OWNER_RESULT,
        "result": {"source": _SOURCE, "result": observation["result"]} if success else None,
        **({} if success else {"error": _ERROR_PREFIX + observation["error"]}),
    }


def _retain_observation(turn, call, key, result):
    if turn.opened.get("mcp_output") != MCP_OUTPUT_VERSION:
        raise ValueError("This turn supports inline MCP observations up to 8 KiB.")
    contract = turn.effects[key]["proof"]["mcp_contract"]
    retained = retain_mcp_output(turn, call["name"], contract, result)
    if "mcp_output" not in retained:
        if retained["result"].get("gap") == "size_limit":
            raise ValueError("The normalized MCP observation exceeds the 16 MiB output limit.")
        raise ValueError("Could not retain the MCP observation. Check local tool output storage and quota.")
    retained["result"]["source"] = _SOURCE
    return retained


def _same_observation(saved, result):
    if (artifact := saved.get("mcp_output")) and result["success"]:
        data = json.dumps(result["result"], ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
        return artifact["retained_bytes"] == len(data) and artifact["sha256"] == sha256(data).hexdigest()
    return contract_digest(saved) == contract_digest(result)


def resolvable_mcp_effect(turn, step, key):
    proof = turn.effects.get(key, {}).get("proof") or {}
    return (
        turn.stream_category == "coding" and turn.step_scoped and key in turn.effects and key not in turn.results
        and isinstance(proof, dict) and set(proof) == {"mcp_contract"}
        and step == max(turn.steps, default=-1) and turn.inflight is None
        and not (turn.closed or turn.cancelled or turn.archive_request or turn.archived)
    )


def validate_mcp_owner_result(turn, body, sequence):
    metadata, result, step = body.get("mcp_owner_result"), body["result"], body.get("step")
    key = turn.call_key(step, result["call_id"])
    call = next((row for row in turn.steps.get(step, {}).get("calls", ()) if row["id"] == result["call_id"]), None)
    if (not isinstance(metadata, dict) or metadata.keys() != {"effect_sequence", "reviewed_at"}
            or type(metadata["reviewed_at"]) is not int or metadata["reviewed_at"] != sequence - 1
            or type(metadata["effect_sequence"]) is not int or metadata["effect_sequence"] != turn.effect_sequences.get(key)
            or body.get("executed") is not True or body.get("pending") is not None
            or body.keys() - {"editor_edit_handoff", "editor_patch", "step", "executed", "pending", "result", "mcp_owner_result"}
            or not call or not resolvable_mcp_effect(turn, step, key)):
        raise ValueError("The operator observation does not match a pending recorded MCP effect.")
    payload = result.get("result")
    if "mcp_output" in result:
        if (set(result) != {"tool_name", "call_id", "success", "recovery", "result", "mcp_output"}
                or result.get("tool_name") != call["name"] or result.get("success") is not True
                or result.get("recovery") != MCP_OWNER_RESULT or turn.opened.get("mcp_output") != MCP_OUTPUT_VERSION
                or not valid_mcp_output(result["mcp_output"], payload) or payload.get("source") != _SOURCE
                or turn.effects[key]["proof"] != {"mcp_contract": result["mcp_output"]["source_contract"]}):
            raise ValueError("The retained MCP observation has invalid provenance.")
        return
    error = result.get("error")
    observation = {"success": result.get("success")}
    if isinstance(payload, dict) and "result" in payload:
        observation["result"] = payload["result"]
    if isinstance(error, str) and error.startswith(_ERROR_PREFIX):
        observation["error"] = error.removeprefix(_ERROR_PREFIX)
    _validate_observation(observation)
    _check_size(observation, inline=True)
    if result != _result(call, observation):
        raise ValueError("The owner-recovered MCP result has invalid provenance.")


def resolve_mcp_result(turn, effect, at, path):
    """Attach a result read from an operator-supplied JSON file."""
    return record_mcp_observation(turn, effect, at, read_mcp_observation(path))


def record_mcp_observation(turn, effect, at, observation):
    """Record the supplied result without opening a connector or sending to a model."""
    from wairu.sessions.turn_cancellation import require_no_cancel

    _validate_observation(observation)
    size = _check_size(observation)
    with turn.claim():
        turn.load()
        parent = turn.opened.get("parent_session", "")
        if turn.parent and turn.parent != parent:
            raise ValueError("This turn belongs to a different interactive session.")
        turn.parent = parent
        step, call = next(((step, call) for step, model in turn.steps.items() for call in model["calls"]
                           if turn.effect_sequences.get(turn.call_key(step, call["id"])) == effect), (None, None))
        if call is None:
            raise ValueError("Unknown tool effect receipt in this turn.")
        key = turn.call_key(step, call["id"])
        result = _result(call, observation)
        metadata = {"effect_sequence": effect, "reviewed_at": at}
        existing = turn.results.get(key)
        if existing is not None:
            if (existing.get("mcp_owner_result") != metadata
                    or not _same_observation(existing["result"], result)):
                raise ValueError("This tool effect already has a recorded result.")
            result = existing["result"]
        else:
            if turn.tail != at:
                raise JournalConflict("Turn changed. Inspect its current recovery cursor.")
            if not resolvable_mcp_effect(turn, step, key):
                raise ValueError("Choose a pending recorded MCP effect.")
            if size > MCP_INLINE_BYTES:
                with turn.journal.transaction() as db:
                    require_no_cancel(db, turn.workspace, turn.id, "effect.started")
                result = _retain_observation(turn, call, key, result)
            fields = {"result": result, "executed": True, "pending": None, "mcp_owner_result": metadata}
            validate_mcp_owner_result(turn, {**fields, "step": step}, at + 1)

            def before_insert(db):
                require_no_cancel(db, turn.workspace, turn.id, "effect.started")

            asyncio.run(turn.add_call("tool.result", step, call["id"], before_insert=before_insert, **fields))
        return {"turn_id": turn.id, "tool": call["name"], "effect_sequence": effect,
                "result_sequence": turn.result_sequences[key], "success": result["success"],
                **({"artifact_id": result["mcp_output"]["artifact_id"]} if "mcp_output" in result else {})}
