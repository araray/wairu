"""Checkpoint bounded native source reads before Darwin consumes their result."""

from wairu.sessions.editor_line_reader import READ_EDITOR_TOOL, is_editor_line_reader
from wairu.sessions.journal import contract_digest
from wairu.sessions.process_jobs import SWARM_ARCHIVE_READERS

READ_OBSERVATION = "pending_read_observation"
READ_POST_HOOK = "pending_read_post_hook"
MAX_READ_OBSERVATION_BYTES = 65_536
SOURCE_READERS = frozenset({"read_file_lines", "read_file_ranges"})
WORKSPACE_SEARCH_READERS = frozenset({"grep", "glob"})
_OBSERVATION_READERS = SOURCE_READERS | {READ_EDITOR_TOOL}


def is_observation_reader(tool, *, workspace_searches: bool = False, swarm_results: bool = False) -> bool:
    from wairu.sessions.darwin_source_guidance import workspace_read_resolver

    if tool.name in SWARM_ARCHIVE_READERS and swarm_results:
        from wairu.sessions.tool_dispatch import _native_job_plugin

        return _native_job_plugin(tool, tool.name) is not None
    if tool.name == READ_EDITOR_TOOL:
        return is_editor_line_reader(tool)
    names = SOURCE_READERS | WORKSPACE_SEARCH_READERS if workspace_searches else SOURCE_READERS
    return tool.name in names and workspace_read_resolver(tool) is not None


def observe_workspace_searches(config: dict, *, default: bool = False) -> bool:
    enabled = config.get("observe_workspace_searches", default)
    if type(enabled) is not bool:
        raise ValueError("[wairu.darwin].observe_workspace_searches must be a boolean.")
    return enabled


def read_observation_limit(config: dict, *, headless: bool = False) -> int:
    setting = "headless_read_observation_bytes" if headless else "repl_read_observation_bytes"
    return _observation_limit(config, setting)


def swarm_result_observation_limit(config: dict) -> int:
    return _observation_limit(config, "repl_swarm_result_observation_bytes")


def _observation_limit(config, setting):
    limit = config.get(setting, 0)
    if type(limit) is not int or not 0 <= limit <= MAX_READ_OBSERVATION_BYTES:
        raise ValueError(f"[wairu.darwin].{setting} must be an integer from 0 to {MAX_READ_OBSERVATION_BYTES}.")
    return limit


def recover_read_decisions(config: dict) -> bool:
    enabled = config.get("recover_read_decisions", False)
    if type(enabled) is not bool:
        raise ValueError("[wairu.darwin].recover_read_decisions must be a boolean.")
    return enabled


def check_read_decision_policy(config: dict, cycle, *, headless: bool) -> bool:
    if not recover_read_decisions(config):
        return False
    if not read_observation_limit(config, headless=headless):
        setting = "headless_read_observation_bytes" if headless else "repl_read_observation_bytes"
        raise ValueError(f"recover_read_decisions requires a positive {setting}.")
    if not all(getattr(cycle, capability, False) is True for capability in (
        "supports_act_resume", "supports_native_decision_resume", "supports_observe_resume",
    )):
        raise ValueError("The installed llmcore cannot recover native Darwin read decisions.")
    return True


def read_post_hook_scope(hooks):
    from wairu.sessions.hooks import HookRunner

    if getattr(hooks, "has_post_tool", False):
        if not isinstance(hooks, HookRunner):
            raise ValueError("Darwin read recovery requires a recordable post-tool hook.")
        return hooks.post_tool_scope()
    return None


class DarwinReadObservation:
    def __init__(self, recording, limit: int, snapshot_limits: dict, evidence_allowed, *, workspace_searches: bool = False,
                 swarm_result_bytes: int = 0):
        self._recording = recording
        self._limit = limit
        self._snapshot_limits = snapshot_limits
        self._evidence_allowed = evidence_allowed
        self.workspace_searches = workspace_searches
        self.swarm_result_bytes = swarm_result_bytes

    def _limit_for(self, name):
        return self.swarm_result_bytes if name in SWARM_ARCHIVE_READERS else self._limit

    async def save(self, state, call, result, *, plain=None, post_hook=None) -> bool:
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        from wairu.sessions.darwin_stream import DarwinStop

        if result.is_error or not 0 < (size := len(result.content.encode("utf-8"))) <= self._limit_for(call.name):
            return False
        try:
            act = ActResumeCheckpoint.capture(state)
        except ValueError:
            return False  # A synthetic action has no native OBSERVE continuation.
        readers = _OBSERVATION_READERS | (WORKSPACE_SEARCH_READERS if self.workspace_searches else set())
        if self.swarm_result_bytes:
            readers |= SWARM_ARCHIVE_READERS
        eligible = _plain_observation_matches(plain, act, result) if plain is not None else act.action.name in readers
        if act.session_id != self._recording.session_id or act.action != call or not eligible or result.tool_call_id != call.id:
            raise DarwinStop("effect_checkpoint_failed", "The Darwin read result does not match the active action.")
        row = {"act": act.model_dump(mode="json"), "result": result.model_dump(mode="json"), "bytes": size}
        if plain is not None:
            row["plain"] = plain
        if not self._evidence_allowed(row):
            return False
        decision = self._recording.extra.get("pending_native_decision")
        if decision is not None:
            expected = act.model_dump(mode="json", include={"session_id", "iteration", "action"})
            if decision.get("proposal") != expected:
                raise DarwinStop("effect_checkpoint_failed", "The Darwin read result differs from the saved decision.")
        snapshot = state.to_resume_snapshot(**self._snapshot_limits)
        # ACT increments this count after ToolManager returns. Recovery starts at OBSERVE.
        snapshot["metrics"]["total_tool_calls"] += 1
        digest = contract_digest(row)
        try:
            await self._recording.checkpoint(session_id=act.session_id, extra={
                "state": snapshot,
                READ_OBSERVATION: {**row, "digest": digest},
                **({"pending_native_decision": None} if decision is not None else {}),
                **({READ_POST_HOOK: {**post_hook, "observation": digest}} if post_hook is not None else {}),
            })
        except Exception as exc:
            raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin read result.") from exc
        return True

    async def run_post_hook(self, state, call, result, *, plain, hooks, risk, payload, effects):
        from wairu.sessions.hooks import build_post_tool_summary, observe_post_tool_hook, valid_post_tool_summary

        scope = read_post_hook_scope(hooks)
        if scope != self._recording.opening["darwin_config"].get("read_post_hook_scope") or scope is None:
            raise ValueError("The saved Darwin read does not match the post-tool hook policy.")
        summary = build_post_tool_summary(call.name, payload)
        safe_summary = summary if valid_post_tool_summary(call.name, summary) and self._evidence_allowed(summary) else None
        hook = {"tool": call.name, "scope": scope, "risk": risk, "summary": safe_summary}
        observed = await self.save(state, call, result, plain=plain, post_hook=hook)
        # Keep the original live hook contract even when no replayable result fit the cap.
        started_fields = ({READ_POST_HOOK: {**hook, "summary": None, "observation": None},
                           "pending_native_decision": None} if not observed else None)
        return await effects.run_tool_hook(
            "post_tool", call.name, observe_post_tool_hook, hooks, call.name, risk, payload,
            started_fields=started_fields, settled_fields={READ_POST_HOOK: None} if observed else None,
        )

    async def restore_post_hook(self, hooks, effects):
        from functools import partial

        from wairu.sessions.hooks import observe_post_tool_hook, valid_post_tool_summary

        hook = self._recording.extra[READ_POST_HOOK]
        read = self._recording.extra[READ_OBSERVATION]
        if (hook["observation"] != read["digest"] or hook["scope"] != read_post_hook_scope(hooks)
                or not valid_post_tool_summary(hook["tool"], hook["summary"])
                or not self._evidence_allowed(hook["summary"])):
            raise ValueError("The saved Darwin read hook does not match its retained input or policy.")
        await effects.run_tool_hook(
            "post_tool", hook["tool"], partial(observe_post_tool_hook, prepared_summary=hook["summary"]),
            hooks, hook["tool"], hook["risk"], None, settled_fields={READ_POST_HOOK: None},
        )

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
                or (checkpoint.action.name in WORKSPACE_SEARCH_READERS and not self.workspace_searches)
                or checkpoint.result.is_error or not 0 < row["bytes"] <= self._limit_for(checkpoint.action.name)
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
