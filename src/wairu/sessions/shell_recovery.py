"""Record an operator observation for an interrupted local shell invocation."""

import asyncio
import json
from pathlib import Path

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.tool_observation import unique_observation_fields

SHELL_OWNER_RESULT = "shell_operator_observation"
UNVERIFIED_SHELL_REASON = "Marked unverified from the recovery menu."
_MAX_BYTES = 8192
_UNKNOWN_PREFIX = "Operator could not verify the original shell outcome: "


def local_shell_proof(call):
    return {"local_shell": contract_digest(call["arguments"])}


def matches_local_shell(turn, step, key, proof):
    return (
        turn.stream_category == "coding" and turn.step_scoped
        and turn.approvals.get(key, {}).get("approved") is True
        and any(turn.call_key(step, call["id"]) == key and call["name"] == "run_command"
                and proof == local_shell_proof(call) for call in turn.steps.get(step, {}).get("calls", ()))
    )


def resolvable_shell_effect(turn, step, key):
    return (
        key in turn.effects and key not in turn.results
        and step == max(turn.steps, default=-1) and turn.inflight is None
        and not (turn.closed or turn.cancelled or turn.archive_request or turn.archived)
        and matches_local_shell(turn, step, key, turn.effects[key].get("proof"))
    )


def validate_shell_observation(observation):
    valid = False
    if isinstance(observation, dict):
        if observation.keys() == {"unknown"}:
            valid = isinstance(observation["unknown"], str) and bool(observation["unknown"].strip())
        elif {"returncode", "stdout", "stderr"} <= observation.keys() <= {"returncode", "stdout", "stderr", "timed_out"}:
            code, timed_out = observation["returncode"], observation.get("timed_out", False)
            valid = (type(code) is int and -2**31 <= code < 2**31 and type(timed_out) is bool
                     and (not timed_out or code == -1)
                     and all(isinstance(observation[stream], str) for stream in ("stdout", "stderr")))
    if not valid:
        raise ValueError('Use {"returncode":0,"stdout":"…","stderr":"…"} or {"unknown":"What you could verify"}.')
    if "returncode" in observation:
        observation = {"timed_out": False, **observation}
    try:
        size = len(json.dumps(observation, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except UnicodeError as exc:
        raise ValueError("The shell observation must contain valid UTF-8 text.") from exc
    if size > _MAX_BYTES:
        raise ValueError("The shell observation must fit within 8 KiB.")


def prepare_darwin_shell_observation(observation: dict) -> dict:
    from wairu.sessions.saved_commands import shell_evidence_allowed

    validate_shell_observation(observation)
    texts = [value for value in observation.values() if isinstance(value, str)]
    if not shell_evidence_allowed(None, *texts):
        raise ValueError("Remove credential values from the shell observation.")
    return {"timed_out": False, **observation} if "returncode" in observation else observation


def read_shell_observation(path):
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValueError("Choose a regular JSON file containing the observed shell result.")
    with source.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("The shell observation must fit within 8 KiB.")
    try:
        observation = json.loads(data.decode("utf-8"), object_pairs_hook=unique_observation_fields)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Use valid UTF-8 JSON with unique field names.") from exc
    validate_shell_observation(observation)
    return observation


def _result(call_id, observation):
    result = {"tool_name": "run_command", "call_id": call_id, "recovery": SHELL_OWNER_RESULT}
    if "unknown" in observation:
        return {**result, "success": False, "result": None, "error_code": "outcome_unknown",
                "error": _UNKNOWN_PREFIX + observation["unknown"]}
    return {**result, "success": True, "result": {
        "timed_out": False, **observation, "source": "operator_observation",
    }}


def validate_shell_owner_result(turn, body, sequence):
    observation, result, step = body.get("shell_owner_result"), body["result"], body.get("step")
    call_id = result["call_id"]
    key = turn.call_key(step, call_id)
    if (not isinstance(observation, dict) or observation.keys() != {"effect_sequence", "reviewed_at"}
            or type(observation["effect_sequence"]) is not int or observation["effect_sequence"] != turn.effect_sequences.get(key)
            or type(observation["reviewed_at"]) is not int or observation["reviewed_at"] != sequence - 1
            or body.keys() - {"editor_edit_handoff", "editor_patch", "step", "executed", "pending", "result", "shell_owner_result"}
            or body.get("executed") is not True or body.get("pending") is not None
            or not resolvable_shell_effect(turn, step, key)):
        raise ValueError("The observation does not match a pending recorded local shell effect.")
    if isinstance(payload := result.get("result"), dict):
        observed = {field: value for field, value in payload.items() if field != "source"}
    elif isinstance(error := result.get("error"), str) and error.startswith(_UNKNOWN_PREFIX):
        observed = {"unknown": error.removeprefix(_UNKNOWN_PREFIX)}
    else:
        raise ValueError("The observed shell result is invalid.")
    validate_shell_observation(observed)
    if type(result.get("success")) is not bool or result != _result(call_id, observed):
        raise ValueError("The shell result differs from the recorded observation.")


def _effect_call(turn, effect):
    for step, model in turn.steps.items():
        for call in model["calls"]:
            if turn.effect_sequences.get(turn.call_key(step, call["id"])) == effect:
                return step, call
    raise ValueError("Unknown tool effect receipt in this turn.")


def describe_shell_effect(turn, effect):
    step, call = _effect_call(turn, effect)
    if not resolvable_shell_effect(turn, step, turn.call_key(step, call["id"])):
        raise ValueError("Choose a pending recorded local shell effect.")
    return format_shell_arguments(call["arguments"])


def format_shell_arguments(arguments: dict) -> str:
    args = json.dumps(arguments, ensure_ascii=True)
    preview = args if len(args) <= 2048 else args[:2048] + "…"
    return f"Approved shell arguments\n{preview}"


def record_shell_observation(turn, effect, at, observation):
    """Settle one exact call under its coordinator lease with the owner's evidence."""
    from wairu.sessions.turn_cancellation import require_no_cancel

    validate_shell_observation(observation)
    with turn.claim():
        turn.load()
        parent = turn.opened.get("parent_session", "")
        if turn.parent and turn.parent != parent:
            raise ValueError("This turn belongs to a different interactive session.")
        turn.parent = parent
        step, call = _effect_call(turn, effect)
        call_id = call["id"]
        key = turn.call_key(step, call_id)
        result = _result(call_id, observation)
        metadata = {"effect_sequence": effect, "reviewed_at": at}
        fields = {"result": result, "executed": True, "pending": None, "shell_owner_result": metadata}
        if existing := turn.results.get(key):
            if existing.get("shell_owner_result") != metadata or existing["result"] != result:
                raise ValueError("This tool effect already has a recorded result.")
        else:
            if turn.tail != at:
                raise JournalConflict("Turn changed. Inspect its current recovery cursor.")
            validate_shell_owner_result(turn, {**fields, "step": step}, at + 1)

            def before_insert(db):
                require_no_cancel(db, turn.workspace, turn.id, "effect.started")

            asyncio.run(turn.add_call("tool.result", step, call_id, before_insert=before_insert, **fields))
        return {"turn_id": turn.id, "effect_sequence": effect, "result_sequence": turn.result_sequences[key],
                "outcome": "observed" if result["success"] else "unknown"}
