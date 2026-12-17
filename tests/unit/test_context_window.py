# tests/unit/test_context_window.py
"""
Unit tests for the C-1 lite-loop context bounding (sliding window).

Covers:
- ContextWindowPolicy.from_config: defaults, disabling, coercion.
- build_history_window: turn cap, token cap, contiguity, absolute cap.
- ToolDispatcher windowed mode: a mock llmcore records what it receives —
  50 fat turns must be windowed under both caps with an elision marker,
  sent via explicitly_staged_items with save_session=False.

These tests use the real ``llmcore`` package (models + token counting);
they intentionally do NOT stub ``sys.modules`` like test_tool_dispatch.py.
"""

from __future__ import annotations

import re
from typing import Any

# Load the real llmcore up front: test_tool_dispatch.py installs fake
# "llmcore"/"llmcore.models" modules via sys.modules.setdefault() at import
# time, and this module is collected first (alphabetical order).  With the
# real package already in sys.modules those setdefault() calls become
# no-ops, so both files can run in the same pytest invocation.
import llmcore.models  # noqa: F401
import pytest

from wairu.config import load_default_config
from wairu.sessions.context_window import (
    ContextWindowPolicy,
    build_history_window,
    count_text_tokens,
    elision_marker,
)
from wairu.sessions.tool_dispatch import ToolDispatcher

_MARKER_RE = re.compile(r"^\[(\d+) older turns elided\]$")


async def test_recorded_watermark_requires_native_context_preparation(tmp_path):
    from wairu.sessions.automatic_compaction import compaction_policy
    from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn
    from wairu.sessions.journal import SessionJournal

    turn = CodingReceipts(SessionJournal(tmp_path), str(tmp_path), parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", compaction=compaction_policy({"auto": "literal"}))
    dispatcher = ToolDispatcher(object(), "owner", context_window=ContextWindowPolicy())

    with pytest.raises(UnsettledTurn, match="requires native session preparation"):
        await dispatcher.run_turn("Check.", "", receipts=turn)

    assert turn.context_pressure is None and turn.active_handoff is None


def test_opening_byte_pressure_allows_only_subthreshold_token_growth():
    from wairu.sessions.automatic_compaction import _replacement_outcome, valid_opening_pressure_bytes

    pressure = {"before_bytes": 180_000, "after_bytes": 70_000, "watermark_bytes": 128_000,
                "before_tokens": 100, "after_tokens": 150, "watermark_tokens": 200,
                "budget": {"prompt_tokens_available": 300}}
    assert valid_opening_pressure_bytes({"opening_threshold_bytes": 128_000}, pressure)
    assert not valid_opening_pressure_bytes({}, pressure)
    assert _replacement_outcome(pressure) == "compacted"
    assert _replacement_outcome({**pressure, "after_tokens": 200}) == "no_reduction"
    assert _replacement_outcome({**pressure, "after_bytes": 180_000}) == "no_reduction"


def test_pool_pressure_accounts_for_each_members_output_reserve_before_selecting_an_allowance():
    from types import SimpleNamespace

    from llmcore.context.budgeting import build_context_budget

    from wairu.sessions.automatic_compaction import _capped_pool_pressure_budget, _replacement_outcome
    from wairu.sessions.trace_context import context_pressure_fields

    base = build_context_budget(context_window_tokens=8000, reserved_output_tokens=500,
                                safety_margin_tokens=100, tool_schema_tokens=1000)
    pool = SimpleNamespace(offers=[
        {"instance": "small-window", "model": "small", "quote": {"input_limit": 8000, "output_limit": 100}},
        {"instance": "large-reserve", "model": "large", "quote": {"input_limit": 9000, "output_limit": 2500}},
    ])
    budget, native = _capped_pool_pressure_budget(pool, base, "model-window")
    assert native["instance"] == "large-reserve" and budget.context_window_tokens == 9000
    assert native["input_limit_tokens"] == 6400 and native["message_limit_tokens"] == 5400

    budget, native = _capped_pool_pressure_budget(pool, base, 2300)
    assert budget.prompt_tokens_available == 5400 and native["input_limit_tokens"] == 2300
    assert native["message_limit_tokens"] == 1300
    pressure = {"before_tokens": 3000, "after_tokens": 1301, "budget": budget.to_dict(), "pool_input_budget": native}
    assert _replacement_outcome(pressure) == "still_over_budget"
    assert _replacement_outcome({**pressure, "after_tokens": 1300}) == "compacted"
    observed = context_pressure_fields(pressure)
    assert observed["input_limit_tokens"] == 2300 and observed["message_limit_tokens"] == 1300


def _role_value(role: Any) -> str:
    """Normalise a Message.role (enum or str) to its string value."""
    return str(getattr(role, "value", role))


# =========================================================================
# ContextWindowPolicy.from_config
# =========================================================================


class TestContextWindowPolicyFromConfig:
    def test_empty_section_returns_defaults(self):
        policy = ContextWindowPolicy.from_config({})
        assert policy == ContextWindowPolicy(
            max_history_turns=40, max_history_tokens=24000, max_context_tokens=32000
        )

    def test_non_dict_section_returns_defaults(self):
        assert ContextWindowPolicy.from_config(None) == ContextWindowPolicy()
        assert ContextWindowPolicy.from_config("nope") == ContextWindowPolicy()

    def test_disabled_returns_none(self):
        assert ContextWindowPolicy.from_config({"enabled": False}) is None

    def test_all_caps_zero_returns_none(self):
        section = {
            "max_history_turns": 0,
            "max_history_tokens": 0,
            "max_context_tokens": 0,
        }
        assert ContextWindowPolicy.from_config(section) is None

    def test_custom_values_honoured(self):
        policy = ContextWindowPolicy.from_config(
            {"max_history_turns": 6, "max_history_tokens": 500, "max_context_tokens": 900}
        )
        assert policy is not None
        assert policy.max_history_turns == 6
        assert policy.max_history_tokens == 500
        assert policy.max_context_tokens == 900

    def test_malformed_values_fall_back_to_defaults(self):
        policy = ContextWindowPolicy.from_config(
            {"max_history_turns": "many", "max_history_tokens": None, "max_context_tokens": True}
        )
        assert policy == ContextWindowPolicy()

    def test_shipped_default_config_parses_to_defaults(self):
        section = load_default_config()["wairu"]["context"]
        policy = ContextWindowPolicy.from_config(section)
        assert policy == ContextWindowPolicy(
            max_history_turns=40, max_history_tokens=24000, max_context_tokens=32000
        )


# =========================================================================
# build_history_window
# =========================================================================


def _turns(n: int, content: str = "hello world") -> list[tuple[str, str]]:
    """n alternating (role, content) turns, oldest first."""
    return [("user" if i % 2 == 0 else "assistant", f"{content} {i}") for i in range(n)]


class TestBuildHistoryWindow:
    def test_empty_history(self):
        policy = ContextWindowPolicy()
        assert build_history_window([], policy) == ([], 0)

    def test_turn_cap_keeps_most_recent(self):
        turns = _turns(10)
        policy = ContextWindowPolicy(
            max_history_turns=4, max_history_tokens=0, max_context_tokens=0
        )
        kept, elided = build_history_window(turns, policy)
        assert kept == turns[-4:]
        assert elided == 6

    def test_token_cap_bounds_window(self):
        fat = "lorem ipsum dolor sit amet " * 40
        turns = _turns(20, content=fat)
        per_turn = max(count_text_tokens(t[1]) for t in turns)
        budget = per_turn * 3  # roughly three turns
        policy = ContextWindowPolicy(
            max_history_turns=0, max_history_tokens=budget, max_context_tokens=0
        )
        kept, elided = build_history_window(turns, policy)
        assert kept  # at least the newest turn fits
        assert len(kept) + elided == len(turns)
        assert sum(count_text_tokens(c) for _, c in kept) <= budget
        # window is a contiguous suffix of the history
        assert kept == turns[-len(kept) :]

    def test_selection_stops_at_first_oversized_turn(self):
        small = "tiny"
        fat = "word " * 5000
        turns = [("user", small), ("assistant", fat), ("user", small), ("assistant", small)]
        budget = count_text_tokens(small) * 10
        policy = ContextWindowPolicy(
            max_history_turns=0, max_history_tokens=budget, max_context_tokens=0
        )
        kept, elided = build_history_window(turns, policy)
        # The fat turn blocks everything older than it, even though the
        # oldest small turn would fit the remaining budget.
        assert kept == turns[-2:]
        assert elided == 2

    def test_absolute_cap_shrinks_budget_via_reserved_tokens(self):
        turns = _turns(10, content="alpha beta gamma delta " * 20)
        per_turn = count_text_tokens(turns[-1][1])
        policy = ContextWindowPolicy(
            max_history_turns=0,
            max_history_tokens=per_turn * 8,
            max_context_tokens=per_turn * 4,
        )
        # Without reservations the absolute cap allows ~4 turns.
        kept_free, _ = build_history_window(turns, policy)
        assert len(kept_free) <= 4
        # Reserving 3 turns' worth of prompt shrinks the window further.
        kept_reserved, _ = build_history_window(turns, policy, reserved_tokens=per_turn * 3)
        assert len(kept_reserved) < len(kept_free)

    def test_no_token_cap_keeps_all_within_turn_cap(self):
        turns = _turns(5)
        policy = ContextWindowPolicy(
            max_history_turns=50, max_history_tokens=0, max_context_tokens=0
        )
        kept, elided = build_history_window(turns, policy)
        assert kept == turns
        assert elided == 0

    def test_elision_marker_format(self):
        assert elision_marker(12) == "[12 older turns elided]"
        assert _MARKER_RE.match(elision_marker(3))


# =========================================================================
# ToolDispatcher windowed mode (mock llmcore records what it receives)
# =========================================================================


class RecordingLLMCore:
    """Mock LLMCore that records every chat() call's kwargs."""

    def __init__(self, responses: list[str] | None = None):
        self.chat_calls: list[dict[str, Any]] = []
        self._responses = list(responses or [])

    async def chat(
        self,
        message: str,
        *,
        session_id: str | None = None,
        system_message: str | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        enable_rag: bool = False,
        save_session: bool = True,
        tools: list[Any] | None = None,
        explicitly_staged_items: list[Any] | None = None,
        **kwargs: Any,
    ) -> str:
        self.chat_calls.append(
            {
                "message": message,
                "session_id": session_id,
                "system_message": system_message,
                "save_session": save_session,
                "tools": tools,
                "explicitly_staged_items": explicitly_staged_items,
            }
        )
        return self._responses.pop(0) if self._responses else "ack"

    def get_last_raw_response(self, session_id: str) -> None:
        return None  # never any tool calls in these tests


FAT = "context explosion payload lorem ipsum dolor sit amet " * 120  # ~1k tokens


class TestToolDispatcherWindowedMode:
    async def test_fifty_fat_turns_stay_under_both_caps_with_marker(self):
        policy = ContextWindowPolicy(
            max_history_turns=40, max_history_tokens=24000, max_context_tokens=32000
        )
        responses = [f"{FAT} response {i}" for i in range(26)]
        llm = RecordingLLMCore(responses=responses)
        d = ToolDispatcher(llm, "sid", tools=[], context_window=policy)

        # 25 turns x (user + assistant) = 50 fat history turns, then one more
        # call whose staged window we inspect.
        for i in range(26):
            await d.run_turn(f"{FAT} message {i}", "SYS")

        last = llm.chat_calls[-1]
        staged = last["explicitly_staged_items"]
        assert staged, "windowed mode must stage the history explicitly"

        # Marker first: total elided == all 50 prior turns minus the window.
        marker = staged[0]
        match = _MARKER_RE.match(marker.content)
        assert match, f"expected elision marker, got: {marker.content!r}"
        assert _role_value(marker.role) == "system"
        history_items = staged[1:]
        assert int(match.group(1)) == 50 - len(history_items)

        # Both caps hold for the replayed history.
        assert len(history_items) <= policy.max_history_turns
        replayed_tokens = sum(count_text_tokens(m.content) for m in history_items)
        assert replayed_tokens <= policy.max_history_tokens

        # Absolute cap holds for the whole assembled payload.
        total_tokens = (
            replayed_tokens
            + count_text_tokens(last["system_message"])
            + count_text_tokens(last["message"])
        )
        assert total_tokens <= policy.max_context_tokens

        # The window is the most recent contiguous suffix, newest last.
        assert history_items[-1].content.endswith("response 24")
        roles = {_role_value(m.role) for m in history_items}
        assert roles <= {"user", "assistant"}

    async def test_windowed_mode_is_stateless_llmcore_side(self):
        policy = ContextWindowPolicy()
        llm = RecordingLLMCore()
        d = ToolDispatcher(llm, "sid", tools=[], context_window=policy)
        await d.run_turn("one", "SYS")
        await d.run_turn("two", "SYS")

        for call in llm.chat_calls:
            # Nothing persisted: llmcore has no stored history to replay.
            assert call["save_session"] is False
            # The system message is sent on EVERY call (stateless session).
            assert call["system_message"] == "SYS"

        # First call has no history yet; second replays turn one, no marker.
        assert llm.chat_calls[0]["explicitly_staged_items"] is None
        staged = llm.chat_calls[1]["explicitly_staged_items"]
        assert [(_role_value(m.role), m.content) for m in staged] == [
            ("user", "one"),
            ("assistant", "ack"),
        ]

    async def test_empty_assistant_response_not_replayed(self):
        policy = ContextWindowPolicy()
        llm = RecordingLLMCore(responses=["", "second"])
        d = ToolDispatcher(llm, "sid", tools=[], context_window=policy)
        await d.run_turn("one", "SYS")
        await d.run_turn("two", "SYS")

        staged = llm.chat_calls[1]["explicitly_staged_items"]
        contents = [m.content for m in staged]
        assert contents == ["one"]  # empty assistant turn skipped

    async def test_windowed_mode_never_chats_under_the_plain_session_id(self):
        """Resumed sessions may have history persisted under the plain id.

        llmcore's load_or_create_session would replay ALL of that stored
        history on top of the staged window and ignore the per-iteration
        system prompt.  Windowed mode therefore chats under a uniquely
        suffixed id, exposed via .session_id for callers that query
        llmcore per-session state (cost/context info).
        """
        policy = ContextWindowPolicy()
        llm = RecordingLLMCore()
        d = ToolDispatcher(llm, "fly-abc123", tools=[], context_window=policy)

        # Never the plain id (which a legacy save_session=True run may have
        # persisted history under), but derived from it and stable.
        assert d.session_id != "fly-abc123"
        assert d.session_id.startswith("fly-abc123-w")

        await d.run_turn("one", "SYS")
        await d.run_turn("two", "SYS")
        assert [c["session_id"] for c in llm.chat_calls] == [d.session_id, d.session_id]

        # A second dispatcher (e.g. another resume) gets a fresh id again.
        d2 = ToolDispatcher(llm, "fly-abc123", tools=[], context_window=policy)
        assert d2.session_id != d.session_id

    async def test_legacy_mode_unchanged_without_policy(self):
        llm = RecordingLLMCore()
        d = ToolDispatcher(llm, "sid", tools=[])
        await d.run_turn("hello", "SYS")
        await d.run_turn("again", "SYS")

        # Legacy mode keeps the exact session id it was given.
        assert d.session_id == "sid"
        for call in llm.chat_calls:
            assert call["save_session"] is True
            assert call["explicitly_staged_items"] is None
            assert call["session_id"] == "sid"
        # P5: system message only on the first chat of the session.
        assert llm.chat_calls[0]["system_message"] == "SYS"
        assert llm.chat_calls[1]["system_message"] is None


class StreamingRecordingLLMCore(RecordingLLMCore):
    """RecordingLLMCore that honours ``stream=True`` with chunked deltas (F2)."""

    async def chat(self, message: str, *, stream: bool = False, **kwargs: Any) -> Any:
        text = await super().chat(message, **kwargs)
        self.chat_calls[-1]["stream"] = stream
        if not stream:
            return text

        async def _gen() -> Any:
            for i in range(0, len(text), 5):
                yield text[i : i + 5]

        return _gen()


class TestWindowedAttachSession:
    """F2 /resume: attaching in windowed mode resets history and re-suffixes."""

    async def test_attach_session_windowed_resets_history_and_resuffixes(self):
        llm = RecordingLLMCore(responses=["a", "b"])
        d = ToolDispatcher(llm, "sid", tools=[], context_window=ContextWindowPolicy())
        await d.run_turn("one", "SYS")
        old_id = d.session_id
        assert d._history  # the first turn was recorded

        d.attach_session("new")

        assert d.session_id.startswith("new-w")
        assert d.session_id != old_id
        assert d._history == []
        await d.run_turn("two", "SYS")
        assert llm.chat_calls[1]["session_id"] == d.session_id


class TestWindowedStreaming:
    """F2 x C-1: streaming composes with the sliding window."""

    async def test_windowed_chat_streams_and_records_full_text(self):
        tokens: list[str] = []
        llm = StreamingRecordingLLMCore(responses=["windowed answer"])
        d = ToolDispatcher(
            llm,
            "sid",
            tools=[],
            context_window=ContextWindowPolicy(),
            on_token=tokens.append,
        )
        result = await d.run_turn("hi", "SYS")

        assert result.response_text == "windowed answer"
        assert "".join(tokens) == "windowed answer"
        assert llm.chat_calls[0]["stream"] is True
        # The full accumulated text (not a generator repr) enters the window.
        assert ("assistant", "windowed answer") in d._history
        # Windowed invariants hold on the streamed path too.
        assert llm.chat_calls[0]["save_session"] is False
        assert llm.chat_calls[0]["system_message"] == "SYS"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
