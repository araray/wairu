"""Cycle state for Darwin runs hosted by Wairu."""

from typing import Any

from llmcore.agents.cognitive.models import EnhancedAgentState

from wairu.sessions.darwin_attempts import ATTEMPT_CHECKPOINT_FAILED
from wairu.sessions.darwin_effects import EFFECT_STOP_REASONS

_LEGACY_ACTIVITY_KEYS = frozenset({
    "using_activity_fallback",
    "pending_activities_text",
    "parsed_activity_requests",
})


class WairuDarwinState(EnhancedAgentState):
    """Allow text proposals translated to tools, and guard the legacy ACT branch.

    llmcore translates registered text-tool proposals before setting the
    fallback flag. Only its separate activity executor needs that flag.
    It reads it from working memory at the start of ACT.
    """

    def get_working_memory(self, key: str, default: Any = None) -> Any:
        if key == "using_activity_fallback":
            return False
        return super().get_working_memory(key, default)

    def set_working_memory(self, key: str, value: Any) -> None:
        if key not in _LEGACY_ACTIVITY_KEYS:
            super().set_working_memory(key, value)
        elif key == "using_activity_fallback" and value and not self.is_finished:
            raise PermissionError("Darwin text activity does not name a tool available through Wairu")


def bind_darwin_state(state: Any, *, goal: str, session_id: str) -> WairuDarwinState:
    """Adopt old state without replaying a saved legacy activity."""
    if state is None:
        return WairuDarwinState(goal=goal, session_id=session_id)
    if isinstance(state, EnhancedAgentState) and not isinstance(state, WairuDarwinState):
        # The model's private state carries restored iteration counters.
        adopted = WairuDarwinState.model_construct()
        adopted.__setstate__(state.model_copy().__getstate__())
        state = adopted
    elif not isinstance(state, WairuDarwinState):
        state = WairuDarwinState.model_validate(state, from_attributes=True)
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
