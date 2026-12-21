"""Graceful degradation when the optional ``textual`` package is absent.

These tests run in BOTH CI legs — including the minimal-deps leg that installs
wairu WITHOUT textual — so they must never import textual themselves. Absence
is simulated in-process with a meta-path finder that blocks ``textual`` imports,
proving that plain ``import wairu.*`` / ``wairu run --help`` keep working and
that ``wairu run --tui`` falls back to the standard REPL with a message rather
than crashing.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.text import Text
from typer.testing import CliRunner


class _BlockTextual:
    """A meta-path finder that makes ``import textual`` raise (simulated absence)."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "textual" or fullname.startswith("textual."):
            raise ModuleNotFoundError(f"No module named {fullname!r} (blocked)", name=fullname)
        return None


@contextlib.contextmanager
def _textual_absent():
    """Temporarily hide ``textual`` (and the lazy TUI module) from imports."""
    blocker = _BlockTextual()
    saved_meta = list(sys.meta_path)
    hidden = {
        name: module
        for name, module in sys.modules.items()
        if name == "textual"
        or name.startswith("textual.")
        or name == "wairu.tui.textual_app"
    }
    for name in hidden:
        del sys.modules[name]
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path[:] = saved_meta
        sys.modules.update(hidden)


def test_textual_available_reports_false_when_absent():
    with _textual_absent():
        from wairu.cli.commands.run import _textual_available

        assert _textual_available() is False


@contextlib.contextmanager
def _fresh_cli_without_textual():
    """Isolate the CLI package and restore both the import cache and its parent."""
    import wairu

    def take_cli_modules():
        return {name: sys.modules.pop(name) for name in tuple(sys.modules)
                if name == "wairu.cli" or name.startswith("wairu.cli.")}

    with _textual_absent():
        saved = take_cli_modules()
        parent = vars(wairu).pop("cli", None)
        try:
            yield importlib.import_module("wairu.cli.main")
        finally:
            take_cli_modules()
            sys.modules.update(saved)
            if parent is None:
                vars(wairu).pop("cli", None)
            else:
                wairu.cli = parent


def test_import_wairu_cli_works_without_textual():
    from wairu.cli.commands import run
    import wairu

    with _fresh_cli_without_textual() as main_mod:
        assert hasattr(main_mod, "app")
        assert "textual" not in sys.modules

    assert wairu.cli.commands.run is run is importlib.import_module("wairu.cli.commands.run")


def test_run_help_works_without_textual():
    with _fresh_cli_without_textual() as main_mod:
        result = CliRunner().invoke(main_mod.app, ["run", "--help"])
        assert result.exit_code == 0
        assert "--tui" in Text.from_ansi(result.stdout).plain


@pytest.mark.asyncio
async def test_tui_launch_degrades_to_repl_with_message(capsys):
    """``--tui`` with textual absent prints a message and runs the plain REPL."""
    from wairu.cli.commands import run as run_mod

    with _textual_absent():
        assert run_mod._textual_available() is False

        fake_session = MagicMock()
        fake_session.initialize = AsyncMock()
        fake_session.run = AsyncMock()
        fake_session.cleanup = AsyncMock()
        fake_session.startup_route_notice = ""
        fake_session.startup_credential_missing = False
        fake_session.has_turn_to_resume = False

        # Replace the session class so no real llmcore/config work happens.
        original = run_mod.REPLSession
        run_mod.REPLSession = lambda **kwargs: fake_session  # type: ignore[assignment]
        try:
            await run_mod._run_interactive(
                config=None,
                provider="deepseek",
                model="deepseek-chat",
                session_id=None,
                enable_tui=True,
                early_config={},
                launch_textual=True,
            )
        finally:
            run_mod.REPLSession = original

        # Collapse rich's word-wrapping before matching the message.
        out = " ".join(capsys.readouterr().out.lower().split())
        assert "textual" in out
        assert "falling back to the standard repl" in out
        # Fell back to the standard REPL rather than the Textual app.
        fake_session.run.assert_awaited_once()
        fake_session.cleanup.assert_awaited_once()
