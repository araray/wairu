# tests/conftest.py
from __future__ import annotations

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

logging.getLogger("aiosqlite").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Shared LLMCore double
# ---------------------------------------------------------------------------

#: Default raw provider payload carrying a single run_command tool call.
DEFAULT_TOOL_CALL_RESPONSE: dict[str, Any] = {
    "message": {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "function": {
                    "name": "run_command",
                    "arguments": {"command": "ls -la", "timeout": 10},
                }
            }
        ],
    }
}


class MockLLMCore:
    """Reusable two-phase LLMCore double for tool-dispatch tests.

    Simulates the common tool-call → text-response flow:

    * First ``chat()`` call returns ``first_text`` (empty by default —
      real models emit no text when making tool calls) and makes
      ``get_last_raw_response()`` yield ``tool_call_response``.
    * Every later ``chat()`` call returns ``final_text``, and the raw
      response becomes a plain assistant message wrapping it.

    Introspection for assertions: ``call_count`` (number of ``chat()``
    calls) and ``chat_messages`` (the ``message`` argument of each call).

    Extracted from the hand-rolled mocks in
    tests/integration/test_manager_tool_loop.py and
    tests/unit/test_tool_denial_no_feedback.py; request it via the
    ``make_mock_llmcore`` factory fixture.
    """

    def __init__(
        self,
        tool_call_response: dict[str, Any] | None = None,
        final_text: str = "Task completed. GOAL_COMPLETE",
        first_text: str = "",
        sessions: list[Any] | None = None,
    ):
        self.call_count = 0
        self.chat_messages: list[str] = []
        self._tool_call_response = tool_call_response or DEFAULT_TOOL_CALL_RESPONSE
        self._final_text = final_text
        self._first_text = first_text
        #: Stored chat sessions served by list_sessions()/get_session()
        #: (objects with at least ``id``; optionally ``messages``,
        #: ``metadata``, ``updated_at`` — e.g. SimpleNamespace).
        self.sessions: list[Any] = list(sessions or [])

    async def chat(self, message: str = "", session_id: str = "", **kwargs: Any) -> str:
        self.call_count += 1
        self.chat_messages.append(message)
        return self._first_text if self.call_count == 1 else self._final_text

    def get_last_raw_response(self, session_id: str = "") -> dict[str, Any] | None:
        if self.call_count == 0:
            return None
        if self.call_count == 1:
            return self._tool_call_response
        return {"message": {"role": "assistant", "content": self._final_text}}

    def get_last_interaction_context_info(self, session_id: str = "") -> None:
        return None

    async def list_sessions(self, limit: int | None = None) -> list[Any]:
        return self.sessions[:limit] if limit else list(self.sessions)

    async def get_session(self, session_id: str) -> Any:
        for session in self.sessions:
            if getattr(session, "id", None) == session_id:
                return session
        raise KeyError(f"Session not found: {session_id}")

    def estimate_cost(self, **kwargs: Any) -> Any:
        cost = MagicMock()
        cost.pricing_source = "unavailable"
        cost.total_cost = 0.0
        return cost

    async def close(self) -> None:
        pass

    @staticmethod
    async def create(**kwargs: Any) -> MockLLMCore:
        return MockLLMCore()


@pytest.fixture
def make_mock_llmcore() -> type[MockLLMCore]:
    """Factory fixture: call it like the MockLLMCore constructor.

    Example::

        def test_x(make_mock_llmcore):
            llm = make_mock_llmcore(tool_call_response=RAW, final_text="done")
    """
    return MockLLMCore
