# tests/unit/test_f6_episodic_capture.py
"""Unit tests for F6 session-end episodic capture (REPL cleanup + fly close).

All tests run against a fake LongTermMemory delivered through a fake plugin
registry — no real metastore is touched.
"""

from __future__ import annotations

from typing import Any

from wairu.repl.session import REPLSession
from wairu.sessions.manager import AutonomousSession

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLongTermMemory:
    def __init__(self, events: list[str] | None = None) -> None:
        self.stored: list[dict[str, Any]] = []
        self.events = events if events is not None else []

    async def store(self, text, *, tags=None, importance=None, tier="semantic", session_id=None):
        self.events.append("store")
        self.stored.append(
            {"text": text, "tags": tags, "tier": tier, "session_id": session_id}
        )
        return {"id": f"ent-{len(self.stored)}", "stored": True}


class FakeMemoryPlugin:
    def __init__(self, memory: Any) -> None:
        self._memory = memory

    async def get_long_term_memory(self) -> Any:
        return self._memory


class FakeRegistry:
    def __init__(self, memory: Any, events: list[str] | None = None) -> None:
        self._plugin = FakeMemoryPlugin(memory)
        self.events = events if events is not None else []

    def get(self, name: str) -> Any:
        return self._plugin if name == "memory" else None

    async def notify_session_end(self, session_id: str) -> None:
        self.events.append("notify_session_end")

    async def shutdown(self) -> None:
        self.events.append("registry_shutdown")


def _repl_session(memory: Any, tmp_path, events: list[str] | None = None) -> REPLSession:
    session = REPLSession(session_id="repl1", enable_tui=False)
    session._data_dir = tmp_path
    session._session_dir = tmp_path / "sessions"
    session._session_dir.mkdir(parents=True, exist_ok=True)
    session._plugin_registry = FakeRegistry(memory, events=events)
    return session


def _fly_session(memory: Any, events: list[str] | None = None) -> AutonomousSession:
    session = AutonomousSession.__new__(AutonomousSession)
    session.session_id = "fly1"
    session.goal = "Refactor the parser"
    session._iteration = 2
    session._last_response = "Parser refactored; tests green"
    session._tools_used = {"run_command", "patch_file"}
    session._episode_captured = False
    session._plugin_registry = FakeRegistry(memory, events=events)
    # Attributes touched by close()
    session._resource_monitor = None
    session._mcp_sources = []
    session._semantiscan_api = None
    session._memory_backend = None
    session._darwin_observability = None
    session._darwin_observability_sink = None
    session._darwin_observability_cursor = 0
    session._llmcore = None
    session._tool_dispatcher = None
    session._goal_manager = None
    session._context_synthesizer = None
    session._recent_source = None
    session._escalation_manager = None
    session._agent_state = None
    session._research_check_cost = 0.0
    session._research_check_tokens = 0
    return session


# ---------------------------------------------------------------------------
# REPL capture
# ---------------------------------------------------------------------------


class TestREPLEpisodicCapture:
    async def test_capture_content(self, tmp_path):
        memory = FakeLongTermMemory()
        session = _repl_session(memory, tmp_path)
        session._turn_count = 3
        session._tools_used = {"read_file_lines", "grep"}
        session._record_turn("user", "Please fix the login bug")
        session._record_turn("assistant", "Looking at auth.py")
        session._record_turn("user", "carry on")
        session._record_turn("assistant", "Fixed and verified.")

        await session._capture_episode()

        assert len(memory.stored) == 1
        episode = memory.stored[0]
        assert episode["tier"] == "episodic"
        assert episode["session_id"] == "repl1"
        assert "Goal: Please fix the login bug" in episode["text"]
        assert "Outcome: Fixed and verified." in episode["text"]
        assert "Tools used: grep, read_file_lines" in episode["text"]
        assert "(3 turn(s))" in episode["text"]

    async def test_no_capture_without_real_turns(self, tmp_path):
        memory = FakeLongTermMemory()
        session = _repl_session(memory, tmp_path)
        session._turn_count = 0

        await session._capture_episode()
        assert memory.stored == []

    async def test_capture_fires_once(self, tmp_path):
        memory = FakeLongTermMemory()
        session = _repl_session(memory, tmp_path)
        session._turn_count = 1
        session._record_turn("user", "hello")

        await session._capture_episode()
        await session._capture_episode()
        assert len(memory.stored) == 1

    async def test_disabled_memory_degrades(self, tmp_path):
        session = _repl_session(None, tmp_path)  # plugin returns None (disabled)
        session._turn_count = 2
        await session._capture_episode()  # must not raise

    async def test_no_registry_degrades(self, tmp_path):
        memory = FakeLongTermMemory()
        session = _repl_session(memory, tmp_path)
        session._plugin_registry = None
        session._turn_count = 2
        await session._capture_episode()
        assert memory.stored == []

    async def test_cleanup_captures_before_plugin_shutdown(self, tmp_path):
        events: list[str] = []
        memory = FakeLongTermMemory(events=events)
        session = _repl_session(memory, tmp_path, events=events)
        session._turn_count = 1
        session._record_turn("user", "do the thing")

        await session.cleanup()

        assert "store" in events
        assert events.index("store") < events.index("registry_shutdown")

    async def test_tool_activity_tracks_names(self, tmp_path):
        session = _repl_session(FakeLongTermMemory(), tmp_path)
        session._on_tool_activity("grep", {"pattern": "x"}, "running")
        session._on_tool_activity("grep", {"pattern": "x"}, "done")
        session._on_tool_activity("", {}, "done")
        assert session._tools_used == {"grep"}


# ---------------------------------------------------------------------------
# Fly capture
# ---------------------------------------------------------------------------


class TestFlyEpisodicCapture:
    async def test_capture_content(self):
        memory = FakeLongTermMemory()
        session = _fly_session(memory)

        await session._capture_episode()

        assert len(memory.stored) == 1
        episode = memory.stored[0]
        assert episode["tier"] == "episodic"
        assert episode["session_id"] == "fly-fly1"
        assert "Goal: Refactor the parser" in episode["text"]
        assert "Outcome: Parser refactored; tests green" in episode["text"]
        assert "Tools used: patch_file, run_command" in episode["text"]
        assert "(2 turn(s))" in episode["text"]

    async def test_no_capture_without_iterations(self):
        memory = FakeLongTermMemory()
        session = _fly_session(memory)
        session._iteration = 0

        await session._capture_episode()
        assert memory.stored == []

    async def test_close_captures_before_plugin_shutdown(self):
        events: list[str] = []
        memory = FakeLongTermMemory(events=events)
        session = _fly_session(memory, events=events)

        await session.close()

        assert "store" in events
        assert events.index("store") < events.index("registry_shutdown")

    async def test_capture_fires_once(self):
        memory = FakeLongTermMemory()
        session = _fly_session(memory)
        await session._capture_episode()
        await session._capture_episode()
        assert len(memory.stored) == 1

    async def test_post_iteration_tracks_outcome_and_tools(self):
        session = _fly_session(FakeLongTermMemory())
        session._last_response = ""
        session._tools_used = set()
        session._resource_monitor = None
        session._goal_manager = None
        session._recent_source = None

        await session._post_iteration(
            {
                "response": "step done",
                "tools_executed": [
                    {"tool_name": "grep"},
                    {"tool_name": "run_command"},
                    "not-a-dict",
                    {"no_name": True},
                ],
            }
        )
        # Empty response must not clobber the last outcome.
        await session._post_iteration({"response": "", "tools_executed": []})

        assert session._last_response == "step done"
        assert session._tools_used == {"grep", "run_command"}
