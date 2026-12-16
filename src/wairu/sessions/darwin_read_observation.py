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
        snapshot = state.to_resume_snapshot(**self._snapshot_limits)
        # ACT increments this count after ToolManager returns. Recovery starts at OBSERVE.
        snapshot["metrics"]["total_tool_calls"] += 1
        try:
            await self._recording.checkpoint(session_id=act.session_id, extra={
                "state": snapshot,
                READ_OBSERVATION: {**row, "digest": contract_digest(row)},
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
