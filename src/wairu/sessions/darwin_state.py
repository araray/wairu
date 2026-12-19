"""Cycle state for Darwin runs hosted by Wairu."""

from hashlib import sha256
from typing import Any
from uuid import uuid4

from llmcore.agents.cognitive.models import EnhancedAgentState, ObserveResumeCheckpoint
from llmcore.models import ToolCall
from pydantic import PrivateAttr

from wairu.sessions.darwin_attempts import ATTEMPT_CHECKPOINT_FAILED
from wairu.sessions.darwin_effects import EFFECT_STOP_REASONS

_LEGACY_ACTIVITY_KEYS = frozenset({
    "using_activity_fallback",
    "pending_activities_text",
    "parsed_activity_requests",
})
_WORKSPACE_READS = frozenset({"read_file", "read_file_lines", "read_file_ranges", "list_dir", "glob", "grep", "search_code"})
DARWIN_FOREGROUND_OPTIONS = (
    "markdown_plan_steps", "plan_action_budget", "plan_tool_guidance", "plan_repair_evidence", "single_native_proposal",
)
DARWIN_RECORDED_OPTIONS = ("typed_history_arguments", "preserve_snapshot_history", *DARWIN_FOREGROUND_OPTIONS)


def darwin_state_option(config: dict, name: str) -> bool:
    supported = name in EnhancedAgentState.model_fields
    enabled = config.get(name, supported and name != "plan_repair_evidence")
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{name} must be a boolean.")
    if enabled and not supported:
        raise ValueError(f"The installed llmcore does not support Darwin's {name} option.")
    return enabled


class WairuDarwinState(EnhancedAgentState):
    """Allow text proposals translated to tools, and guard the legacy ACT branch.

    llmcore translates registered text-tool proposals before setting the
    fallback flag. Only its separate activity executor needs that flag.
    It reads it from working memory at the start of ACT.
    """

    _workspace_read_generation: str = PrivateAttr(default="")
    _file_pre_image: ObserveResumeCheckpoint | None = PrivateAttr(default=None)

    def get_working_memory(self, key: str, default: Any = None) -> Any:
        if key == "using_activity_fallback":
            return False
        return super().get_working_memory(key, default)

    def set_working_memory(self, key: str, value: Any) -> None:
        if key not in _LEGACY_ACTIVITY_KEYS:
            super().set_working_memory(key, value)
        elif key == "using_activity_fallback" and value and not self.is_finished:
            raise PermissionError("Darwin text activity does not name a tool available through Wairu")

    def invalidate_workspace_reads(self) -> None:
        """Start a fresh cache scope for host workspace observations."""
        self._workspace_read_generation = uuid4().hex

    def scope_file_pre_image(self, observation: ObserveResumeCheckpoint) -> None:
        self._file_pre_image = observation

    def action_cache_key(self, tool_call: ToolCall) -> str:
        key = super().action_cache_key(tool_call)
        observation = getattr(self, "_file_pre_image", None)
        if (observation is not None and self.current_iteration is not None
                and observation.iteration == self.current_iteration.iteration_number and observation.action == tool_call):
            # The original observation did not establish an executed edit.
            return sha256(f"{key}/pre-image/{observation.iteration}".encode()).hexdigest()
        generation = self._workspace_read_generation
        if generation and tool_call.name in _WORKSPACE_READS:
            return sha256(f"{key}/{generation}".encode()).hexdigest()
        return key


def bind_darwin_state(state: Any, *, goal: str, session_id: str) -> WairuDarwinState:
    """Adopt old state without replaying a saved legacy activity."""
    if state is None:
        return WairuDarwinState(goal=goal, session_id=session_id)
    if not isinstance(state, WairuDarwinState):
        if isinstance(state, EnhancedAgentState):
            # The model's private state carries restored iteration counters.
            adopted = WairuDarwinState.model_construct()
            adopted.__setstate__(state.model_copy().__getstate__())
            state = adopted
        else:
            state = WairuDarwinState.model_validate(state, from_attributes=True)
        # Restored effects may have settled after the saved agent checkpoint.
        state.invalidate_workspace_reads()
    for key in _LEGACY_ACTIVITY_KEYS:
        state.working_memory.pop(key, None)
    if not state.is_finished and state.termination_reason in ({"deadline", "cost_limit", ATTEMPT_CHECKPOINT_FAILED} | EFFECT_STOP_REASONS):
        state.termination_reason = None
    if state.pending_tool_call is not None and state.pending_tool_call.name.startswith("activity:"):
        state.pending_tool_call = None
        state.pending_validation = None
        state.awaiting_human_approval = False
        state.pending_approval_prompt = None
    return state
