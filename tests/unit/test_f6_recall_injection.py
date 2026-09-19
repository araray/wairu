# tests/unit/test_f6_recall_injection.py
"""Unit tests for F6 pre-turn long-term memory recall injection.

Covers the fly ContextSynthesizer source (LongTermMemoryContextSource), its
registration gating in AutonomousSession, and the REPL system-prompt block.
All against fakes — no real metastore or LLM.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from wairu.repl.session import REPLSession
from wairu.sessions.long_term_memory_source import LongTermMemoryContextSource
from wairu.sessions.manager import AutonomousSession

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLongTermMemory:
    def __init__(self, results=None, recall_top_k=3):
        self.results = results or []
        self.recall_top_k = recall_top_k
        self.queries: list[tuple[str, int]] = []

    async def recall(self, query, top_k=5):
        self.queries.append((query, top_k))
        return self.results


def _memory_getter(memory):
    async def _get():
        return memory

    return _get


class FakeMemoryPlugin:
    def __init__(self, memory):
        self._memory = memory

    async def get_long_term_memory(self):
        return self._memory


class FakeRegistry:
    def __init__(self, memory):
        self._plugin = FakeMemoryPlugin(memory)

    def get(self, name):
        return self._plugin if name == "memory" else None


# ---------------------------------------------------------------------------
# LongTermMemoryContextSource (fly)
# ---------------------------------------------------------------------------


class TestContextSource:
    async def test_injects_recalled_memories(self):
        memory = FakeLongTermMemory(
            results=[{"text": "We use sqlite for the metastore"}], recall_top_k=3
        )
        source = LongTermMemoryContextSource(
            _memory_getter(memory), lambda: "fix the db layer", priority=80
        )

        chunk = await source.get_context(task="fix the db layer")

        assert chunk.source == "long_term_memory"
        assert "Long-term memory (recalled)" in chunk.content
        assert "We use sqlite for the metastore" in chunk.content
        assert chunk.priority == 80
        assert memory.queries == [("fix the db layer", 3)]

    async def test_falls_back_to_goal_query(self):
        memory = FakeLongTermMemory(results=[{"text": "m"}])
        source = LongTermMemoryContextSource(_memory_getter(memory), lambda: "the goal")

        await source.get_context()  # no task passed
        assert memory.queries == [("the goal", 3)]

    async def test_empty_results_inject_nothing(self):
        memory = FakeLongTermMemory(results=[])
        source = LongTermMemoryContextSource(_memory_getter(memory), lambda: "goal")
        chunk = await source.get_context(task="goal")
        assert chunk.content == ""
        assert chunk.tokens == 0

    async def test_no_memory_injects_nothing(self):
        source = LongTermMemoryContextSource(_memory_getter(None), lambda: "goal")
        chunk = await source.get_context(task="goal")
        assert chunk.content == ""

    async def test_blank_query_skips_recall(self):
        memory = FakeLongTermMemory(results=[{"text": "m"}])
        source = LongTermMemoryContextSource(_memory_getter(memory), lambda: "   ")
        chunk = await source.get_context()
        assert chunk.content == ""
        assert memory.queries == []

    async def test_recall_errors_degrade_silently(self):
        class Exploding(FakeLongTermMemory):
            async def recall(self, query, top_k=5):
                raise RuntimeError("db down")

        source = LongTermMemoryContextSource(
            _memory_getter(Exploding()), lambda: "goal"
        )
        chunk = await source.get_context(task="goal")  # must not raise
        assert chunk.content == ""


# ---------------------------------------------------------------------------
# AutonomousSession registration gating
# ---------------------------------------------------------------------------


def _bare_session(memory_section: dict) -> AutonomousSession:
    session = AutonomousSession.__new__(AutonomousSession)
    session.goal = "the goal"
    session._context_synthesizer = MagicMock()
    session._plugin_registry = None
    session._runtime_config = {"wairu": {"memory": memory_section}}
    return session


class TestFlyRegistration:
    def test_registers_source_when_enabled(self):
        session = _bare_session({"long_term": True})
        session._register_long_term_memory_source()

        call = session._context_synthesizer.add_source.call_args
        assert call is not None
        assert call.args[0] == "long_term_memory"
        assert call.kwargs.get("priority") == 80
        assert isinstance(call.args[1], LongTermMemoryContextSource)

    def test_skips_when_disabled(self):
        session = _bare_session({"long_term": False})
        session._register_long_term_memory_source()
        session._context_synthesizer.add_source.assert_not_called()

    def test_skips_without_synthesizer(self):
        session = _bare_session({"long_term": True})
        session._context_synthesizer = None
        session._register_long_term_memory_source()  # must not raise


# ---------------------------------------------------------------------------
# REPL system-prompt injection
# ---------------------------------------------------------------------------


def _repl_session(memory) -> REPLSession:
    session = REPLSession(session_id="repl1", enable_tui=False)
    session._plugin_registry = FakeRegistry(memory)
    return session


class TestREPLInjection:
    async def test_block_built_from_recall(self):
        memory = FakeLongTermMemory(
            results=[{"text": "user prefers ruff"}], recall_top_k=2
        )
        session = _repl_session(memory)

        block = await session._build_long_term_memory_block("lint this")

        assert "Long-term memory (recalled)" in block
        assert "user prefers ruff" in block
        assert memory.queries == [("lint this", 2)]  # configured top_k honored

    async def test_empty_results_yield_empty_block(self):
        session = _repl_session(FakeLongTermMemory(results=[]))
        assert await session._build_long_term_memory_block("q") == ""

    async def test_disabled_memory_yields_empty_block(self):
        session = _repl_session(None)  # plugin returns None (disabled)
        assert await session._build_long_term_memory_block("q") == ""

    async def test_recall_errors_degrade_silently(self):
        class Exploding(FakeLongTermMemory):
            async def recall(self, query, top_k=5):
                raise RuntimeError("boom")

        session = _repl_session(Exploding())
        assert await session._build_long_term_memory_block("q") == ""

    async def test_system_prompt_includes_block(self):
        session = _repl_session(None)
        block = "--- Long-term memory (recalled) ---\n- fact\n--- End long-term memory ---"
        prompt = session._build_repl_system_prompt(memory_block=block)
        assert block in prompt

    async def test_system_prompt_without_block_unchanged(self):
        session = _repl_session(None)
        prompt = session._build_repl_system_prompt()
        assert "Long-term memory" not in prompt


# ---------------------------------------------------------------------------
# REPL per-turn delivery (P5: the system prompt is only sent once)
# ---------------------------------------------------------------------------


class _FakeTurn:
    response_text = "ok"


class FakeDispatcher:
    """Minimal ToolDispatcher double tracking the P5 system-message state."""

    def __init__(self):
        self.system_message_sent = False
        self.calls: list[tuple[str, str]] = []

    async def run_turn(self, message, system_prompt, *, provider=None, model=None):
        self.calls.append((message, system_prompt))
        self.system_message_sent = True
        return _FakeTurn()


class TestREPLPerTurnDelivery:
    """Recall must reach the model on EVERY turn, not just the first.

    The REPL dispatcher is non-windowed: it sends the system prompt only on
    the first chat of the llmcore session (P5), and llmcore ignores
    system_message for existing sessions.  So the F6 block rides the system
    prompt on turn 1 and the user message from turn 2 on.
    """

    async def test_first_turn_block_in_system_prompt(self):
        memory = FakeLongTermMemory(results=[{"text": "user prefers ruff"}])
        session = _repl_session(memory)
        session._tool_dispatcher = FakeDispatcher()

        await session._run_cognitive_cycle("first question")

        message, prompt = session._tool_dispatcher.calls[0]
        assert message == "first question"
        assert "Long-term memory (recalled)" in prompt

    async def test_later_turns_block_rides_user_message(self):
        memory = FakeLongTermMemory(results=[{"text": "user prefers ruff"}])
        session = _repl_session(memory)
        dispatcher = FakeDispatcher()
        session._tool_dispatcher = dispatcher

        await session._run_cognitive_cycle("first question")
        await session._run_cognitive_cycle("second question")

        message, prompt = dispatcher.calls[1]
        assert "Long-term memory (recalled)" in message
        assert "user prefers ruff" in message
        assert message.endswith("second question")
        # Not ALSO in the (discarded) system prompt.
        assert "Long-term memory" not in prompt

    async def test_later_turns_without_recall_message_unchanged(self):
        session = _repl_session(FakeLongTermMemory(results=[]))
        dispatcher = FakeDispatcher()
        dispatcher.system_message_sent = True
        session._tool_dispatcher = dispatcher

        await session._run_cognitive_cycle("plain question")

        message, _prompt = dispatcher.calls[0]
        assert message == "plain question"
