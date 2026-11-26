"""Attach an operator's observation to an exact unanswered MCP tool call."""

import asyncio
import json
from pathlib import Path

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.mcp_output import MCP_INLINE_BYTES

MCP_OWNER_RESULT = "mcp_operator_observation"
_SOURCE = "operator_observation"
_ERROR_PREFIX = "Operator-observed MCP failure: "


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return result


def _validate_observation(observation):
    if isinstance(observation, dict):
        if observation.get("success") is True and observation.keys() == {"success", "result"}:
            return
        if (observation.get("success") is False and observation.keys() == {"success", "error"}
                and isinstance(observation["error"], str) and observation["error"].strip()):
            return
    raise ValueError('Use {"success":true,"result":VALUE} or {"success":false,"error":"MESSAGE"}.')


def _check_size(observation):
    try:
        encoded = json.dumps(observation, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Use valid, finite UTF-8 JSON for the observed MCP result.") from None
    if len(encoded) > MCP_INLINE_BYTES:
        raise ValueError("The observed MCP result must be at most 8 KiB of JSON.")


def read_mcp_observation(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError("Choose a JSON file containing the observed MCP result.")
    with path.open("rb") as source:
        data = source.read(MCP_INLINE_BYTES + 1)
    if len(data) > MCP_INLINE_BYTES:
        raise ValueError("The observed MCP result must be at most 8 KiB of JSON.")
    try:
        observation = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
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
    error = result.get("error")
    observation = {"success": result.get("success")}
    if isinstance(payload, dict) and "result" in payload:
        observation["result"] = payload["result"]
    if isinstance(error, str) and error.startswith(_ERROR_PREFIX):
        observation["error"] = error.removeprefix(_ERROR_PREFIX)
    _validate_observation(observation)
    _check_size(observation)
    if result != _result(call, observation):
        raise ValueError("The owner-recovered MCP result has invalid provenance.")


def resolve_mcp_result(turn, effect, at, path):
    """Attach a result read from an operator-supplied JSON file."""
    return record_mcp_observation(turn, effect, at, read_mcp_observation(path))


def record_mcp_observation(turn, effect, at, observation):
    """Record the supplied result without opening a connector or sending to a model."""
    from wairu.sessions.turn_cancellation import require_no_cancel

    _validate_observation(observation)
    _check_size(observation)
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
                    or contract_digest(existing["result"]) != contract_digest(result)):
                raise ValueError("This tool effect already has a recorded result.")
        else:
            if turn.tail != at:
                raise JournalConflict("Turn changed. Inspect its current recovery cursor.")
            fields = {"result": result, "executed": True, "pending": None, "mcp_owner_result": metadata}
            validate_mcp_owner_result(turn, {**fields, "step": step}, at + 1)

            def before_insert(db):
                require_no_cancel(db, turn.workspace, turn.id, "effect.started")

            asyncio.run(turn.add_call("tool.result", step, call["id"], before_insert=before_insert, **fields))
        return {"turn_id": turn.id, "tool": call["name"], "effect_sequence": effect,
                "result_sequence": turn.result_sequences[key], "success": result["success"]}
