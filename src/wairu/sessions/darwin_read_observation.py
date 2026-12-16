"""Checkpoint bounded native source reads before Darwin consumes their result."""

from wairu.sessions.editor_line_reader import READ_EDITOR_TOOL, is_editor_line_reader
from wairu.sessions.journal import contract_digest

READ_OBSERVATION = "pending_read_observation"
SOURCE_READERS = frozenset({"read_file_lines", "read_file_ranges"})
_OBSERVATION_READERS = SOURCE_READERS | {READ_EDITOR_TOOL}


def is_observation_reader(tool) -> bool:
    from wairu.sessions.darwin_source_guidance import workspace_read_resolver

    if tool.name == READ_EDITOR_TOOL:
        return is_editor_line_reader(tool)
    return tool.name in SOURCE_READERS and workspace_read_resolver(tool) is not None


def read_observation_limit(config: dict, *, headless: bool = False) -> int:
    setting = "headless_read_observation_bytes" if headless else "repl_read_observation_bytes"
    limit = config.get(setting, 0)
    if type(limit) is not int or not 0 <= limit <= 65536:
        raise ValueError(f"[wairu.darwin].{setting} must be an integer from 0 to 65536.")
    return limit


def recover_read_decisions(config: dict) -> bool:
    enabled = config.get("recover_read_decisions", False)
    if type(enabled) is not bool:
        raise ValueError("[wairu.darwin].recover_read_decisions must be a boolean.")
    return enabled


def check_read_decision_policy(config: dict, cycle, hooks, *, headless: bool) -> bool:
    if not recover_read_decisions(config):
        return False
    if not read_observation_limit(config, headless=headless):
        setting = "headless_read_observation_bytes" if headless else "repl_read_observation_bytes"
        raise ValueError(f"recover_read_decisions requires a positive {setting}.")
    if getattr(hooks, "has_post_tool", False):
        raise ValueError("recover_read_decisions requires a profile without a post-tool hook.")
    if not all(getattr(cycle, capability, False) is True for capability in (
        "supports_act_resume", "supports_native_decision_resume", "supports_observe_resume",
    )):
        raise ValueError("The installed llmcore cannot recover native Darwin read decisions.")
    return True


class DarwinReadObservation:
    def __init__(self, recording, limit: int, snapshot_limits: dict, evidence_allowed):
        self._recording = recording
        self._limit = limit
        self._snapshot_limits = snapshot_limits
        self._evidence_allowed = evidence_allowed

    async def save(self, state, call, result, *, plain=None) -> None:
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        from wairu.sessions.darwin_stream import DarwinStop

        if result.is_error or not 0 < (size := len(result.content.encode("utf-8"))) <= self._limit:
            return
        try:
            act = ActResumeCheckpoint.capture(state)
        except ValueError:
            return  # A synthetic action has no native OBSERVE continuation.
        eligible = _plain_observation_matches(plain, act, result) if plain is not None else act.action.name in _OBSERVATION_READERS
        if act.session_id != self._recording.session_id or act.action != call or not eligible or result.tool_call_id != call.id:
            raise DarwinStop("effect_checkpoint_failed", "The Darwin read result does not match the active action.")
        row = {"act": act.model_dump(mode="json"), "result": result.model_dump(mode="json"), "bytes": size}
        if plain is not None:
            row["plain"] = plain
        if not self._evidence_allowed(row):
            return
        decision = self._recording.extra.get("pending_native_decision")
        if decision is not None:
            expected = act.model_dump(mode="json", include={"session_id", "iteration", "action"})
            if decision.get("proposal") != expected:
                raise DarwinStop("effect_checkpoint_failed", "The Darwin read result differs from the saved decision.")
        snapshot = state.to_resume_snapshot(**self._snapshot_limits)
        # ACT increments this count after ToolManager returns. Recovery starts at OBSERVE.
        snapshot["metrics"]["total_tool_calls"] += 1
        try:
            await self._recording.checkpoint(session_id=act.session_id, extra={
                "state": snapshot,
                READ_OBSERVATION: {**row, "digest": contract_digest(row)},
                **({"pending_native_decision": None} if decision is not None else {}),
            })
        except Exception as exc:
            raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin read result.") from exc

    def load(self, saved: dict, eligible_tools: set[str]):
        from llmcore.agents.cognitive.models import ObserveResumeCheckpoint

        fields = {"act", "result", "bytes", "digest"}
        if not isinstance(saved, dict) or saved.keys() - {"plain"} != fields:
            raise ValueError("Invalid Darwin read observation.")
        row = {key: value for key, value in saved.items() if key != "digest"}
        if contract_digest(row) != saved["digest"] or type(row["bytes"]) is not int:
            raise ValueError("The saved Darwin read observation failed its integrity check.")
        accounting = ({"tool_call_already_counted": True}
                      if "tool_call_already_counted" in ObserveResumeCheckpoint.model_fields else {})
        checkpoint = ObserveResumeCheckpoint(**row["act"], result=row["result"], **accounting)
        plain = row.get("plain")
        if (checkpoint.session_id != self._recording.session_id or checkpoint.action.name not in eligible_tools
                or checkpoint.result.is_error or not 0 < row["bytes"] <= self._limit
                or ("plain" in row and not _plain_observation_matches(plain, checkpoint, checkpoint.result))
                or (checkpoint.action.name == "read_file" and "plain" not in row)
                or len(checkpoint.result.content.encode("utf-8")) != row["bytes"]):
            raise ValueError("The saved Darwin read observation does not match the admitted reader or byte limit.")
        return checkpoint


def _plain_observation_matches(row, checkpoint, result):
    return (isinstance(row, dict) and checkpoint.action.name == row.get("tool") == "read_file"
            and checkpoint.iteration == row.get("iteration") and checkpoint.action.id == row.get("call")
            and contract_digest(result.content) == row.get("digest"))


def read_observation_metadata(saved: dict) -> dict:
    """Keep source bytes private when describing the recovery boundary."""
    return {"tool": saved["act"]["action"]["name"], "iteration": saved["act"]["iteration"], "bytes": saved["bytes"]}
