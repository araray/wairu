"""Unit tests for the runtime engine toggle (lite | darwin | auto) (task).

Covers:

* :func:`wairu.repl.session.normalize_engine` parsing/validation.
* :attr:`REPLSession.active_engine` resolution (override vs config default).
* :meth:`REPLSession.set_engine` switching, invalid input, and the
  Darwin-unavailable degrade path (stay on the current engine, clear message).
* the ``/engine`` slash command (show / switch / invalid / degrade).
* :meth:`REPLSession._maybe_run_darwin_turn` honouring the active engine:
  forced under ``darwin``, router-gated under ``auto``, skipped under ``lite``.
* ``run --engine`` threading into :class:`REPLSession`.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import VALID_ENGINES, REPLSession, normalize_engine


def make_session(
    darwin_config: dict | None = None,
    *,
    llmcore: bool = True,
    complexity: str = "complex",
) -> REPLSession:
    """A REPLSession wired for engine-toggle unit tests (no ``initialize()``)."""
    session = REPLSession(enable_tui=False)
    session._config = {"wairu": {"darwin": dict(darwin_config or {})}}
    if llmcore:
        session._llmcore = MagicMock()
    session._router = SimpleNamespace(
        classify=lambda text: SimpleNamespace(complexity=SimpleNamespace(value=complexity))
    )
    return session


# ---------------------------------------------------------------------------
# normalize_engine
# ---------------------------------------------------------------------------


class TestNormalizeEngine:
    def test_valid_values_passthrough(self):
        assert normalize_engine("lite") == "lite"
        assert normalize_engine("darwin") == "darwin"
        assert normalize_engine("auto") == "auto"

    def test_case_and_whitespace_insensitive(self):
        assert normalize_engine("DARWIN") == "darwin"
        assert normalize_engine("  Auto ") == "auto"

    def test_invalid_and_empty_are_none(self):
        assert normalize_engine("bogus") is None
        assert normalize_engine("") is None
        assert normalize_engine("   ") is None
        assert normalize_engine(None) is None

    def test_valid_engines_constant(self):
        assert VALID_ENGINES == ("lite", "darwin", "auto")


# ---------------------------------------------------------------------------
# active_engine resolution + get_session_info
# ---------------------------------------------------------------------------


class TestActiveEngine:
    def test_default_is_lite(self):
        assert make_session().active_engine == "lite"

    def test_config_repl_routing_defaults_to_auto(self):
        assert make_session({"repl_routing": True}).active_engine == "auto"

    def test_constructor_override_wins_over_config(self):
        session = make_session({"repl_routing": True})
        session._engine_override = "darwin"
        assert session.active_engine == "darwin"

    def test_constructor_engine_param_normalized(self):
        assert REPLSession(enable_tui=False, engine="DARWIN")._engine_override == "darwin"
        assert REPLSession(enable_tui=False, engine="bogus")._engine_override is None
        assert REPLSession(enable_tui=False)._engine_override is None

    def test_session_info_reports_engine(self):
        session = make_session({"repl_routing": True})
        assert session.get_session_info()["engine"] == "auto"

    def test_darwin_available_reflects_llmcore(self):
        assert make_session().darwin_available is True
        assert make_session(llmcore=False).darwin_available is False
        s = make_session()
        s._darwin_unavailable = True
        assert s.darwin_available is False


# ---------------------------------------------------------------------------
# set_engine
# ---------------------------------------------------------------------------


class TestSetEngine:
    def test_engine_switch_honors_an_explicit_darwin_recording_override(self):
        session = REPLSession(record_turns=True, engine="lite")
        session._config = {"wairu": {"darwin": {"repl_record_turns": False}}}
        session._llmcore = MagicMock()

        assert session.set_engine("darwin")[0]
        assert not session.darwin_recording_enabled and not session._record_coding_turns
        assert session.set_engine("lite")[0]
        assert session._record_coding_turns

    def test_budgeted_lite_keeps_its_engine(self):
        session = REPLSession(record_turns=True, engine="lite", budget="bound")
        session._llmcore = MagicMock()

        changed, message = session.set_engine("darwin")
        assert not changed and "budgeted run" in message
        assert session.active_engine == "lite" and session._record_coding_turns

    def test_goal_activation_survives_lite_auto_switch_and_disarms_for_darwin(self):
        session = REPLSession(record_turns=True, engine="lite")
        session._llmcore = MagicMock()
        session.conversation_goal_armed = "active-goal"

        assert session.set_engine("auto")[0]
        assert session.conversation_goal_armed == "active-goal"
        changed, message = session.set_engine("darwin")
        assert changed and "/goal resume" in message
        assert session.conversation_goal_armed is None

    @pytest.mark.parametrize(("allow_fork", "task_board"), [(True, None), (False, {"id": "work"})])
    async def test_recorded_auto_keeps_lite_swarm_authority(self, allow_fork, task_board):
        session = make_session()
        session._lite_recording = True
        session._swarm = swarm = SimpleNamespace(enabled=True, allow_fork=allow_fork, task_board=task_board,
                                                 set_enabled=MagicMock())

        assert session.set_engine("auto")[0]
        assert await session._recorded_auto_engine("A complex task", {}) == "lite"
        changed, message = session.set_engine("darwin")
        assert not changed and "Swarm grant requires Lite" in message
        assert session.active_engine == "auto"
        assert session.set_engine("lite")[0]
        swarm.set_enabled.assert_not_called()

    def test_saved_darwin_turn_keeps_recording_after_resume(self):
        session = REPLSession(engine="darwin", resume_darwin_turn=SimpleNamespace())
        session._llmcore = MagicMock()

        assert session.darwin_recording_enabled and not session._record_coding_turns
        assert session.set_engine("lite")[0] and session._record_coding_turns

    def test_switch_to_darwin_and_auto_and_lite(self):
        session = make_session()
        changed, msg = session.set_engine("darwin")
        assert changed and session.active_engine == "darwin"
        assert "darwin" in msg

        changed, _ = session.set_engine("auto")
        assert changed and session.active_engine == "auto"

        changed, _ = session.set_engine("lite")
        assert changed and session.active_engine == "lite"

    def test_case_insensitive(self):
        session = make_session()
        changed, _ = session.set_engine("DARWIN")
        assert changed and session.active_engine == "darwin"

    def test_no_op_when_already_active(self):
        session = make_session()
        changed, msg = session.set_engine("lite")
        assert changed is False
        assert "already" in msg.lower()

    def test_invalid_engine_rejected(self):
        session = make_session()
        changed, msg = session.set_engine("bogus")
        assert changed is False
        assert "Unknown engine" in msg
        assert session.active_engine == "lite"

    def test_darwin_rejected_without_llmcore(self):
        session = make_session(llmcore=False)
        changed, msg = session.set_engine("darwin")
        assert changed is False
        assert "no LLM" in msg
        assert session.active_engine == "lite"

    def test_auto_rejected_without_llmcore(self):
        session = make_session(llmcore=False)
        changed, _msg = session.set_engine("auto")
        assert changed is False
        assert session.active_engine == "lite"

    def test_darwin_rejected_when_marked_unavailable(self):
        session = make_session()
        session._darwin_unavailable = True
        changed, msg = session.set_engine("darwin")
        assert changed is False
        assert "unavailable" in msg
        assert session.active_engine == "lite"

    def test_lite_always_allowed_even_without_llmcore(self):
        session = make_session(llmcore=False)
        session._engine_override = "auto"  # pretend we started in auto
        changed, _ = session.set_engine("lite")
        assert changed and session.active_engine == "lite"


# ---------------------------------------------------------------------------
# /engine slash command
# ---------------------------------------------------------------------------


class TestEngineCommand:
    async def test_show_no_arg(self, capsys):
        handler = REPLCommandHandler(make_session())
        assert await handler.handle("/engine") is True
        out = capsys.readouterr().out
        assert "Active engine" in out
        assert "lite" in out
        assert "available" in out

    async def test_show_reports_unavailable(self, capsys):
        handler = REPLCommandHandler(make_session(llmcore=False))
        await handler.handle("/engine")
        assert "unavailable" in capsys.readouterr().out

    def test_recorded_auto_can_select_trace_capture_before_engine_selection(self):
        from wairu.sessions.trace_capture import interactive_trace_capture

        session = make_session()
        session._lite_recording = True
        assert session.set_engine("auto")[0]
        assert interactive_trace_capture(session, "capture context").endswith("Prepared context and HTTP timings")
        for engine in ("lite", "darwin"):
            with session.use_recorded_engine(engine):
                assert session.trace_capture_status() == "Prepared context and HTTP timings"

    async def test_darwin_capture_context_enables_comparison_without_bodies(self, tmp_path):
        from wairu.sessions.trace_capture import interactive_trace_capture

        session = make_session()
        session.set_engine("darwin")
        session._config["wairu"]["interactive"] = {"trace_capture": "context"}
        assert "Prepared context and HTTP timings · profile" in session.trace_capture_status()
        session._trace_dir = tmp_path / "darwin traces"
        assert "Prepared context and HTTP timings" in interactive_trace_capture(session, "capture context")
        recorder = await session._open_darwin_trace()
        assert recorder is not None
        assert session._trace_dir.stat().st_mode & 0o777 == 0o700
        await recorder.aclose(0)
        header = json.loads(session.latest_darwin_trace.path.read_text().splitlines()[0])
        assert header["schema"] == "wairu.trace.v4" and header["context_comparison"]
        assert "http_bodies" not in header

    async def test_switch_to_darwin(self, capsys):
        session = make_session()
        handler = REPLCommandHandler(session)
        assert await handler.handle("/engine darwin") is True
        assert session.active_engine == "darwin"
        assert "switched" in capsys.readouterr().out.lower()

    async def test_switch_back_to_lite(self, capsys):
        session = make_session()
        handler = REPLCommandHandler(session)
        await handler.handle("/engine darwin")
        capsys.readouterr()
        assert await handler.handle("/engine lite") is True
        assert session.active_engine == "lite"

    async def test_switch_keeps_a_pending_turn_on_its_original_engine(self, capsys):
        session = make_session()
        session._pending_recorded_turn = AsyncMock(return_value="saved-turn")
        session._session_plan = AsyncMock()
        handler = REPLCommandHandler(session)

        assert await handler.handle("/engine darwin") is True
        assert session.active_engine == "lite"
        assert "Turn saved-turn is pending" in capsys.readouterr().out
        session._session_plan.assert_not_awaited()

    async def test_invalid_arg_stays_put(self, capsys):
        session = make_session()
        handler = REPLCommandHandler(session)
        assert await handler.handle("/engine bogus") is True
        assert session.active_engine == "lite"
        assert "Unknown engine" in capsys.readouterr().out

    async def test_darwin_degrades_when_unavailable(self, capsys):
        session = make_session(llmcore=False)
        handler = REPLCommandHandler(session)
        assert await handler.handle("/engine darwin") is True
        assert session.active_engine == "lite"
        assert "Cannot switch" in capsys.readouterr().out

    async def test_engine_registered_in_help(self, capsys):
        handler = REPLCommandHandler(make_session())
        await handler.handle("/help")
        assert "/engine" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _maybe_run_darwin_turn honours the active engine
# ---------------------------------------------------------------------------


def _stub_darwin_path(session: REPLSession) -> AsyncMock:
    """Replace the real Darwin build/run with a sentinel-returning stub."""
    session._ensure_repl_darwin_manager = AsyncMock(return_value=object())
    run = AsyncMock(return_value="darwin-answer")
    session._run_darwin_turn = run
    return run


class TestMaybeRunDarwinTurnHonoursEngine:
    async def test_lite_skips_darwin(self):
        session = make_session()  # active engine lite
        run = _stub_darwin_path(session)
        assert await session._maybe_run_darwin_turn("anything") is None
        session._ensure_repl_darwin_manager.assert_not_awaited()
        run.assert_not_awaited()

    async def test_darwin_forces_every_turn_even_non_complex(self):
        session = make_session(complexity="simple")
        session.set_engine("darwin")
        run = _stub_darwin_path(session)
        assert await session._maybe_run_darwin_turn("a simple hello") == "darwin-answer"
        run.assert_awaited_once()

    async def test_auto_routes_complex_turn(self):
        session = make_session({"repl_routing": True}, complexity="complex")  # auto
        run = _stub_darwin_path(session)
        assert await session._maybe_run_darwin_turn("do a complex refactor") == "darwin-answer"
        run.assert_awaited_once()

    async def test_auto_skips_non_complex_turn(self):
        session = make_session({"repl_routing": True}, complexity="simple")  # auto
        run = _stub_darwin_path(session)
        assert await session._maybe_run_darwin_turn("hi") is None
        run.assert_not_awaited()

    async def test_darwin_unavailable_short_circuits(self):
        session = make_session(complexity="simple")
        session.set_engine("darwin")
        session._darwin_unavailable = True
        run = _stub_darwin_path(session)
        assert await session._maybe_run_darwin_turn("hello") is None
        session._ensure_repl_darwin_manager.assert_not_awaited()
        run.assert_not_awaited()


# ---------------------------------------------------------------------------
# run --engine threading
# ---------------------------------------------------------------------------


class TestRunEngineThreading:
    @pytest.mark.parametrize("next_profile", [False, True])
    async def test_engine_threads_into_session(self, monkeypatch, next_profile):
        import wairu.cli.commands.run as run_mod

        captured: dict = {}

        class FakeSession:
            fresh_conversation = None
            session_selection = None
            startup_route_notice = None
            startup_credential_missing = False
            has_turn_to_resume = False

            def __init__(self, **kwargs):
                captured.update(kwargs)

            async def initialize(self):
                return None

            async def run(self):
                return None

            async def cleanup(self):
                return None

        monkeypatch.setattr(run_mod, "REPLSession", FakeSession)
        await run_mod._run_interactive(
            config=None,
            provider=None,
            model=None,
            session_id=None,
            enable_tui=False,
            early_config={},
            persona=None,
            engine="darwin",
            next_profile=next_profile,
        )
        assert captured.get("next_profile", False) is next_profile
        assert captured["engine"] == "darwin"

    async def test_invalid_engine_warns_and_threads_none(self, monkeypatch, capsys):
        import wairu.cli.commands.run as run_mod

        captured: dict = {}

        class FakeSession:
            fresh_conversation = None
            session_selection = None
            startup_route_notice = None
            startup_credential_missing = False
            has_turn_to_resume = False

            def __init__(self, **kwargs):
                captured.update(kwargs)

            async def initialize(self):
                return None

            async def run(self):
                return None

            async def cleanup(self):
                return None

        monkeypatch.setattr(run_mod, "REPLSession", FakeSession)
        await run_mod._run_interactive(
            config=None,
            provider=None,
            model=None,
            session_id=None,
            enable_tui=False,
            early_config={},
            persona=None,
            engine="bogus",
        )
        assert captured["engine"] is None
        assert "Unknown engine" in capsys.readouterr().out


@pytest.mark.parametrize("engine", ["lite", "darwin", "auto"])
@pytest.mark.parametrize("next_profile", [False, True])
def test_run_command_forwards_engine(engine, next_profile, monkeypatch):
    """`run_command` forwards --engine down to `_run_interactive`."""
    import wairu.cli.commands.run as run_mod

    captured: dict = {}

    async def fake_interactive(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(run_mod, "_run_interactive", fake_interactive)
    run_mod.run_command(early_config={}, engine=engine, next_profile=next_profile)
    assert captured["engine"] == engine
    assert captured.get("record_turns", False) == next_profile


async def test_recorded_auto_uses_a_turn_local_engine_and_keeps_lite_fallback():
    session = REPLSession(record_turns=True, engine="auto")
    session._llmcore = MagicMock()
    session._router = SimpleNamespace(classify=MagicMock(return_value=SimpleNamespace(complexity="complex")))
    session._session_plan = AsyncMock(return_value={"state": "inactive"})
    session._ensure_repl_darwin_manager = AsyncMock(side_effect=[None, object()])
    chosen = []

    async def chat_turn(prompt, **options):
        chosen.append((session.active_engine, session._record_coding_turns))
        return True

    session._chat_turn = chat_turn
    assert await session._chat("Use Lite when Darwin cannot start")
    assert await session._chat("Use Darwin when its manager is ready")
    assert await session._chat("Inspect the staged file", draft_images=[{"saved_ref": "test"}])
    assert chosen == [("lite", True), ("darwin", False), ("lite", True)]
    assert session.active_engine == "auto" and session._record_coding_turns
    assert session._router.classify.call_count == 2


@pytest.mark.parametrize(
    ("complexity", "allow_images", "metered", "expected"),
    [
        ("complex", True, True, "darwin"),
        ("simple", True, True, "lite"),
        ("complex", False, True, "lite"),
        ("complex", True, False, "lite"),
    ],
)
async def test_recorded_auto_image_respects_runtime_and_operator_limits(
    monkeypatch, complexity, allow_images, metered, expected,
):
    from wairu.sessions.handoff_images import encode_draft_image

    session = make_session({"repl_auto_images": allow_images}, complexity=complexity)
    session._lite_recording = True
    assert session.set_engine("auto")[0]
    session._session_plan = AsyncMock(return_value={"state": "inactive"})
    session._ensure_repl_darwin_manager = AsyncMock(return_value=object())
    monkeypatch.setattr("wairu.sessions.darwin_stream.darwin_model_calls_metered", lambda manager: metered)
    image = encode_draft_image(b"GIF89asaved terminal fixture")

    assert await session._recorded_auto_engine("Read this image", {"draft_images": [image]}) == expected
    assert session._ensure_repl_darwin_manager.await_count == int(complexity == "complex" and allow_images)
