# tests/unit/test_media_repl_headless.py
"""
F12 image-attach surfaces: the REPL /image command + headless --image.

No real model calls: the REPL command is driven against a fake session, and
the headless path patches print_cmd's llmcore/tool wiring and its dispatcher
so the attachment is observed without a provider.
"""

from __future__ import annotations

from typing import Any

from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import REPLSession
from wairu.sessions.tool_dispatch import ToolTurnResult

runner = CliRunner()

# A minimal (invalid but non-empty) PNG-ish byte payload.
_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


# ---------------------------------------------------------------------------
# REPLSession.stage_image_attachment
# ---------------------------------------------------------------------------


class TestStageImageAttachment:
    def test_stage_queues_and_returns_info(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        session = REPLSession(enable_tui=False)

        info = session.stage_image_attachment(str(f))

        assert info["media_type"] == "image/png"
        assert info["count"] == 1
        assert len(session._pending_attachments) == 1
        assert "data" in session._pending_attachments[0]

    def test_stage_accumulates(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        session = REPLSession(enable_tui=False)
        session.stage_image_attachment(str(f))
        info = session.stage_image_attachment(str(f))
        assert info["count"] == 2

    def test_stage_missing_raises(self, tmp_path):
        session = REPLSession(enable_tui=False)
        try:
            session.stage_image_attachment(str(tmp_path / "nope.png"))
        except FileNotFoundError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected FileNotFoundError")
        assert session._pending_attachments == []


# ---------------------------------------------------------------------------
# /image command
# ---------------------------------------------------------------------------


class FakeSession:
    """Minimal session double for the /image command."""

    def __init__(self, stage_error: Exception | None = None):
        self.stage_error = stage_error
        self.staged: list[str] = []
        self.process_calls: list[str] = []
        self._pending_attachments: list[dict[str, Any]] = []

    def stage_image_attachment(self, path: str) -> dict[str, Any]:
        if self.stage_error is not None:
            raise self.stage_error
        self.staged.append(path)
        self._pending_attachments.append({"data": "..", "media_type": "image/png"})
        return {"path": path, "media_type": "image/png", "count": len(self.staged)}

    async def process_input(self, message: str) -> None:
        self.process_calls.append(message)


class TestImageCommand:
    async def test_stage_without_message(self, capsys):
        session = FakeSession()
        handler = REPLCommandHandler(session)
        assert await handler.handle("/image /path/to/pic.png") is True
        assert session.staged == ["/path/to/pic.png"]
        assert session.process_calls == []
        assert "Attached" in capsys.readouterr().out

    async def test_stage_with_inline_message_dispatches(self, capsys):
        session = FakeSession()
        handler = REPLCommandHandler(session)
        await handler.handle("/image /path/to/pic.png what is shown here?")
        assert session.staged == ["/path/to/pic.png"]
        assert session.process_calls == ["what is shown here?"]

    async def test_alias_img(self, capsys):
        session = FakeSession()
        handler = REPLCommandHandler(session)
        await handler.handle("/img /path/to/pic.png")
        assert session.staged == ["/path/to/pic.png"]

    async def test_missing_path_reports_error(self, capsys):
        session = FakeSession(stage_error=FileNotFoundError("nope"))
        handler = REPLCommandHandler(session)
        await handler.handle("/image /missing.png caption")
        out = capsys.readouterr().out
        assert "not found" in out.lower()
        # A failed attach must NOT dispatch the inline message.
        assert session.process_calls == []

    async def test_no_args_shows_usage(self, capsys):
        session = FakeSession()
        handler = REPLCommandHandler(session)
        await handler.handle("/image")
        assert "Usage" in capsys.readouterr().out
        assert session.staged == []


# ---------------------------------------------------------------------------
# Headless --image
# ---------------------------------------------------------------------------


class _CaptureDispatcher:
    """Fake ToolDispatcher recording the attachments passed to run_turn."""

    last_attachments: Any = "unset"

    def __init__(self, llmcore: Any, session_id: str, **kwargs: Any):
        self.session_id = session_id

    async def run_turn(self, prompt: str, system_prompt: str, **kwargs: Any) -> ToolTurnResult:
        _CaptureDispatcher.last_attachments = kwargs.get("attachments")
        return ToolTurnResult(response_text="described")


def _patch_headless(monkeypatch, llm):
    import wairu.cli.commands.print_cmd as print_cmd

    async def fake_create(config: Any, provider: Any, model: Any, **_kwargs: Any) -> Any:
        return llm

    async def fake_load(llmcore: Any, session_id: str, **_kwargs: Any):
        return None, []

    monkeypatch.setattr(print_cmd, "_create_llmcore", fake_create)
    monkeypatch.setattr(print_cmd, "_load_tools", fake_load)
    monkeypatch.setattr(print_cmd, "ToolDispatcher", _CaptureDispatcher)


class TestHeadlessImage:
    def test_image_flows_to_run_turn(self, monkeypatch, make_mock_llmcore, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        _CaptureDispatcher.last_attachments = "unset"
        _patch_headless(monkeypatch, make_mock_llmcore(final_text="described"))

        result = runner.invoke(app, ["-p", "look at this", "--image", str(f)])

        assert result.exit_code == 0
        attachments = _CaptureDispatcher.last_attachments
        assert isinstance(attachments, list) and len(attachments) == 1
        assert attachments[0]["media_type"] == "image/png"

    def test_no_image_passes_none(self, monkeypatch, make_mock_llmcore):
        _CaptureDispatcher.last_attachments = "unset"
        _patch_headless(monkeypatch, make_mock_llmcore(final_text="ok"))

        result = runner.invoke(app, ["-p", "no image here"])

        assert result.exit_code == 0
        assert _CaptureDispatcher.last_attachments is None

    def test_missing_image_fails_fast(self, monkeypatch, make_mock_llmcore, tmp_path):
        _patch_headless(monkeypatch, make_mock_llmcore())

        result = runner.invoke(app, ["-p", "look", "--image", str(tmp_path / "nope.png")])

        assert result.exit_code == 1
