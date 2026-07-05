# tests/unit/test_project_context.py
"""
Unit tests for F3 project intelligence: WAIRU.md context loading and
system prompt injection (REPL + fly).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from wairu.project_context import (
    DEFAULT_CONTEXT_FILE,
    ProjectContextConfig,
    build_project_context_block,
    find_context_file,
    load_context_text,
)
from wairu.repl.session import REPLSession
from wairu.sessions.manager import AutonomousSession


class MockSessionManager:
    """Minimal SessionManager stand-in exposing only ``config_path``."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path


def _make_fly_session() -> AutonomousSession:
    return AutonomousSession(
        session_id="proj-ctx-001",
        goal="test goal",
        provider=None,
        model=None,
        max_iterations=1,
        max_cost_usd=1.0,
        deadline=None,
        manager=MockSessionManager(),
    )


class TestProjectContextConfig:
    """[wairu.project] section parsing."""

    def test_defaults(self):
        config = ProjectContextConfig.from_config(None)
        assert config.enabled is True
        assert config.context_file == DEFAULT_CONTEXT_FILE
        assert config.max_chars == 8000

    def test_overrides(self):
        config = ProjectContextConfig.from_config(
            {"enabled": False, "context_file": "CONTEXT.md", "max_chars": 123}
        )
        assert config.enabled is False
        assert config.context_file == "CONTEXT.md"
        assert config.max_chars == 123

    def test_bad_values_fall_back(self):
        config = ProjectContextConfig.from_config(
            {"context_file": "", "max_chars": "not-a-number"}
        )
        assert config.context_file == DEFAULT_CONTEXT_FILE
        assert config.max_chars == 8000

    def test_negative_max_chars_clamped(self):
        assert ProjectContextConfig.from_config({"max_chars": -5}).max_chars == 0


class TestFindContextFile:
    """Nearest-wins walk-up from the working directory."""

    def test_found_in_start_dir(self, tmp_path):
        (tmp_path / "WAIRU.md").write_text("root context")
        assert find_context_file(tmp_path) == tmp_path / "WAIRU.md"

    def test_nearest_wins_over_parent(self, tmp_path):
        (tmp_path / "WAIRU.md").write_text("outer")
        subdir = tmp_path / "pkg" / "inner"
        subdir.mkdir(parents=True)
        (subdir / "WAIRU.md").write_text("inner")
        assert find_context_file(subdir) == subdir / "WAIRU.md"

    def test_walks_up_to_git_root(self, tmp_path):
        (tmp_path / ".git").mkdir()
        (tmp_path / "WAIRU.md").write_text("at git root")
        subdir = tmp_path / "src" / "deep"
        subdir.mkdir(parents=True)
        assert find_context_file(subdir) == tmp_path / "WAIRU.md"

    def test_stops_at_git_root(self, tmp_path):
        # A context file ABOVE the git root must not leak in.
        (tmp_path / "WAIRU.md").write_text("outside the repo")
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        assert find_context_file(repo) is None

    def test_missing_returns_none(self, tmp_path):
        (tmp_path / ".git").mkdir()
        assert find_context_file(tmp_path) is None

    def test_custom_name(self, tmp_path):
        (tmp_path / "CONTEXT.md").write_text("custom")
        (tmp_path / "WAIRU.md").write_text("default name — must be ignored")
        assert find_context_file(tmp_path, "CONTEXT.md") == tmp_path / "CONTEXT.md"


class TestLoadContextText:
    """Reading + size cap."""

    def test_reads_and_strips(self, tmp_path):
        path = tmp_path / "WAIRU.md"
        path.write_text("# Project\n\nSome context.\n")
        assert load_context_text(path) == "# Project\n\nSome context."

    def test_truncates_with_marker(self, tmp_path):
        path = tmp_path / "WAIRU.md"
        path.write_text("x" * 500)
        text = load_context_text(path, max_chars=100)
        assert text is not None
        assert text.startswith("x" * 100)
        assert "truncated at 100 characters" in text
        assert "WAIRU.md" in text

    def test_zero_cap_disables_truncation(self, tmp_path):
        path = tmp_path / "WAIRU.md"
        path.write_text("y" * 200)
        assert load_context_text(path, max_chars=0) == "y" * 200

    def test_empty_file_returns_none(self, tmp_path):
        path = tmp_path / "WAIRU.md"
        path.write_text("   \n")
        assert load_context_text(path) is None

    def test_unreadable_returns_none(self, tmp_path):
        assert load_context_text(tmp_path / "missing.md") is None


class TestBuildProjectContextBlock:
    """Composite block assembly."""

    def test_block_with_context_file(self, tmp_path):
        (tmp_path / "WAIRU.md").write_text("Use tabs, never spaces.")
        block = build_project_context_block(cwd=tmp_path)
        assert "--- Project context (WAIRU.md) ---" in block
        assert "Use tabs, never spaces." in block
        assert "--- End project context ---" in block

    def test_empty_without_context_file(self, tmp_path):
        (tmp_path / ".git").mkdir()  # bound the walk-up
        assert build_project_context_block(cwd=tmp_path) == ""

    def test_disabled_returns_empty(self, tmp_path):
        (tmp_path / "WAIRU.md").write_text("content")
        assert build_project_context_block(cwd=tmp_path, config={"enabled": False}) == ""

    def test_raw_dict_config_respected(self, tmp_path):
        (tmp_path / "NOTES.md").write_text("z" * 300)
        block = build_project_context_block(
            cwd=tmp_path, config={"context_file": "NOTES.md", "max_chars": 50}
        )
        assert "--- Project context (NOTES.md) ---" in block
        assert "truncated at 50 characters" in block

    def test_defaults_to_cwd(self, tmp_path, monkeypatch):
        (tmp_path / "WAIRU.md").write_text("from cwd")
        monkeypatch.chdir(tmp_path)
        assert "from cwd" in build_project_context_block()


class TestREPLInjection:
    """REPL system prompt carries the project context section."""

    @pytest.fixture
    def session(self):
        return REPLSession(
            config_path=None,
            provider="mock",
            model="mock-model",
            session_id="proj-repl",
            enable_tui=False,
        )

    def test_prompt_includes_block(self, session):
        session._project_context_block = (
            "--- Project context (WAIRU.md) ---\nAlways run make lint.\n"
            "--- End project context ---"
        )
        prompt = session._build_repl_system_prompt()
        assert "Always run make lint." in prompt
        assert prompt.startswith("You are Wairu")

    def test_prompt_without_block_unchanged(self, session):
        prompt = session._build_repl_system_prompt()
        assert "Project context" not in prompt

    def test_build_block_reads_config_section(self, session, tmp_path, monkeypatch):
        (tmp_path / "WAIRU.md").write_text("repl context here")
        monkeypatch.chdir(tmp_path)
        session._config = {"wairu": {"project": {"max_chars": 100}}}
        block = session._build_project_context_block()
        assert "repl context here" in block

    def test_build_block_disabled_via_config(self, session, tmp_path, monkeypatch):
        (tmp_path / "WAIRU.md").write_text("repl context here")
        monkeypatch.chdir(tmp_path)
        session._config = {"wairu": {"project": {"enabled": False}}}
        assert session._build_project_context_block() == ""


class TestFlyInjection:
    """Autonomous (fly) system prompt carries the project context section."""

    @pytest.mark.asyncio
    async def test_prompt_includes_block(self):
        session = _make_fly_session()
        session._project_context_block = (
            "--- Project context (WAIRU.md) ---\nShip small diffs.\n"
            "--- End project context ---"
        )
        prompt = await session._build_system_prompt()
        assert "Ship small diffs." in prompt

    @pytest.mark.asyncio
    async def test_prompt_without_block_unchanged(self):
        session = _make_fly_session()
        prompt = await session._build_system_prompt()
        assert "Project context" not in prompt

    def test_build_block_reads_config_section(self, tmp_path, monkeypatch):
        (tmp_path / "WAIRU.md").write_text("fly context here")
        monkeypatch.chdir(tmp_path)
        session = _make_fly_session()
        session._runtime_config = {"wairu": {"project": {}}}
        assert "fly context here" in session._build_project_context_block()

    def test_build_block_disabled_via_config(self, tmp_path, monkeypatch):
        (tmp_path / "WAIRU.md").write_text("fly context here")
        monkeypatch.chdir(tmp_path)
        session = _make_fly_session()
        session._runtime_config = {"wairu": {"project": {"enabled": False}}}
        assert session._build_project_context_block() == ""

    def test_build_block_never_raises(self, monkeypatch):
        session = _make_fly_session()
        monkeypatch.setattr(
            "wairu.project_context.build_project_context_block",
            MagicMock(side_effect=RuntimeError("boom")),
        )
        assert session._build_project_context_block() == ""
