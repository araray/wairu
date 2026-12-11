# tests/unit/test_project_context.py
"""
Unit tests for F3 project intelligence: WAIRU.md context loading, git
awareness, and system prompt injection (REPL + fly).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from wairu.project_context import (
    DEFAULT_CONTEXT_FILE,
    ProjectContextConfig,
    build_project_context_block,
    capture_project_context,
    collect_git_state,
    detect_project_info,
    find_context_file,
    generate_wairu_md,
    load_context_text,
    looks_like_project,
    write_wairu_md,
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


requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "HOME": str(repo),  # isolate from user gitconfig
        },
    )


@pytest.fixture
def scratch_repo(tmp_path):
    """A real git repo with two commits and one dirty file."""
    repo = tmp_path / "scratch"
    repo.mkdir()
    _git(repo, "init", "--initial-branch=feature/ctx")
    (repo / "a.txt").write_text("one")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "first commit subject")
    (repo / "b.txt").write_text("two")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-m", "second commit subject")
    (repo / "a.txt").write_text("changed but not committed")
    return repo


@requires_git
class TestCollectGitState:
    """Best-effort git 'Repository state' block."""

    def test_scratch_repo_state(self, scratch_repo):
        state = collect_git_state(scratch_repo)
        assert state is not None
        assert "Branch: feature/ctx" in state
        assert "Uncommitted changes: 1 file(s)" in state
        assert "Recent commits:" in state
        assert "  - second commit subject" in state
        assert "  - first commit subject" in state
        # Newest first.
        assert state.index("second commit subject") < state.index("first commit subject")

    def test_non_git_dir_returns_none(self, tmp_path):
        plain = tmp_path / "plain"
        plain.mkdir()
        assert collect_git_state(plain) is None

    def test_git_missing_returns_none(self, scratch_repo, monkeypatch):
        def _no_git(*args, **kwargs):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr("wairu.project_context.subprocess.run", _no_git)
        assert collect_git_state(scratch_repo) is None

    def test_block_includes_repository_state(self, scratch_repo):
        (scratch_repo / "WAIRU.md").write_text("project notes")
        block = build_project_context_block(cwd=scratch_repo)
        assert "--- Project context (WAIRU.md) ---" in block
        assert "--- Repository state ---" in block
        assert "Branch: feature/ctx" in block
        assert "--- End repository state ---" in block

    def test_git_block_without_context_file(self, scratch_repo):
        block = build_project_context_block(cwd=scratch_repo)
        assert "--- Repository state ---" in block
        assert "Project context" not in block

    def test_replay_binding_uses_instructions_and_ignores_the_generated_dirty_count(self, scratch_repo):
        notes = scratch_repo / "WAIRU.md"
        notes.write_text("Uncommitted changes: record this instruction verbatim.")
        original = capture_project_context(cwd=scratch_repo)
        (scratch_repo / "new.txt").write_text("new checkout data")
        modified = capture_project_context(cwd=scratch_repo)
        assert "Uncommitted changes: 2 file(s)" in original.prompt
        assert "Uncommitted changes: 3 file(s)" in modified.prompt
        assert "record this instruction verbatim" in modified.binding
        assert original.binding == modified.binding
        notes.write_text("A different project instruction.")
        assert capture_project_context(cwd=scratch_repo).binding != original.binding

    def test_git_key_disables_repository_state(self, scratch_repo):
        (scratch_repo / "WAIRU.md").write_text("project notes")
        block = build_project_context_block(cwd=scratch_repo, config={"git": False})
        assert "project notes" in block
        assert "Repository state" not in block

    def test_non_git_dir_silent_skip_in_block(self, tmp_path):
        plain = tmp_path / "plain"
        plain.mkdir()
        (plain / "WAIRU.md").write_text("still injected")
        block = build_project_context_block(cwd=plain)
        assert "still injected" in block
        assert "Repository state" not in block


class TestDetectProjectInfo:
    """Manifest-driven language/tooling/command detection."""

    def test_python_project(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "demo-proj"\n\n[tool.ruff]\nline-length = 100\n'
            "\n[tool.pytest.ini_options]\ntestpaths = ['tests']\n"
        )
        info = detect_project_info(tmp_path)
        assert info.name == "demo-proj"
        assert "Python" in info.languages
        assert "pyproject.toml" in info.tooling
        assert info.test_command == "pytest"
        assert info.lint_command == "ruff check ."

    def test_node_project(self, tmp_path):
        (tmp_path / "package.json").write_text(
            '{"name": "webapp", "scripts": {"test": "vitest", "lint": "eslint ."}}'
        )
        (tmp_path / "tsconfig.json").write_text("{}")
        info = detect_project_info(tmp_path)
        assert info.name == "webapp"
        assert "TypeScript" in info.languages
        assert info.test_command == "npm test"
        assert info.lint_command == "npm run lint"

    def test_npm_default_test_stub_ignored(self, tmp_path):
        (tmp_path / "package.json").write_text(
            '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}'
        )
        assert detect_project_info(tmp_path).test_command is None

    def test_bare_directory_falls_back_to_dir_name(self, tmp_path):
        info = detect_project_info(tmp_path)
        assert info.name == tmp_path.resolve().name
        assert info.languages == []
        assert info.test_command is None

    def test_malformed_manifests_are_ignored(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text("not [valid toml")
        (tmp_path / "package.json").write_text("{broken json")
        info = detect_project_info(tmp_path)
        assert info.name == tmp_path.resolve().name

    def test_non_dict_manifest_sections_are_ignored(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text('project = "not-a-table"\ntool = 5\n')
        info = detect_project_info(tmp_path)
        assert info.name == tmp_path.resolve().name
        assert "Python" in info.languages


class TestGenerateWairuMd:
    """`wairu init` WAIRU.md generation."""

    def test_generated_content(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "genproj"\n')
        (tmp_path / "src" / "genproj").mkdir(parents=True)
        (tmp_path / "tests").mkdir()
        (tmp_path / "node_modules").mkdir()  # must be skipped in the map
        (tmp_path / ".git").mkdir()  # hidden — skipped too
        content = generate_wairu_md(tmp_path)
        assert content.startswith("# genproj")
        assert "- Language: Python" in content
        assert "- Test: `pytest`" in content
        assert "src/\n  genproj/" in content
        assert "tests/" in content
        assert "node_modules" not in content
        assert ".git" not in content
        assert "## Conventions" in content

    def test_write_creates_when_missing(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n')
        created = write_wairu_md(tmp_path)
        assert created == tmp_path / "WAIRU.md"
        assert created.read_text().startswith("# x")

    def test_write_never_overwrites(self, tmp_path):
        target = tmp_path / "WAIRU.md"
        target.write_text("hand-written — precious")
        assert write_wairu_md(tmp_path) is None
        assert target.read_text() == "hand-written — precious"

    def test_looks_like_project(self, tmp_path):
        assert looks_like_project(tmp_path) is False
        (tmp_path / "pyproject.toml").write_text("")
        assert looks_like_project(tmp_path) is True


class TestInitCommand:
    """`wairu init` CLI: generates WAIRU.md alongside the user config."""

    @pytest.fixture
    def runner(self):
        from typer.testing import CliRunner

        return CliRunner()

    @pytest.fixture
    def app(self):
        from wairu.cli.main import app

        return app

    @pytest.fixture
    def user_config(self, tmp_path, monkeypatch):
        """Point the user config path into the tmp dir."""
        config_path = tmp_path / "config" / "config.toml"
        monkeypatch.setattr(
            "wairu.config.get_user_config_path", lambda: config_path
        )
        return config_path

    def test_init_creates_config_and_wairu_md(
        self, runner, app, user_config, tmp_path, monkeypatch
    ):
        project = tmp_path / "proj"
        project.mkdir()
        (project / "pyproject.toml").write_text('[project]\nname = "initproj"\n')
        monkeypatch.chdir(project)
        result = runner.invoke(app, ["init"])
        assert result.exit_code == 0
        assert user_config.exists()
        assert (project / "WAIRU.md").read_text().startswith("# initproj")

    def test_init_skips_wairu_md_outside_projects(
        self, runner, app, user_config, tmp_path, monkeypatch
    ):
        empty = tmp_path / "not-a-project"
        empty.mkdir()
        monkeypatch.chdir(empty)
        result = runner.invoke(app, ["init"])
        assert result.exit_code == 0
        assert not (empty / "WAIRU.md").exists()

    def test_init_never_overwrites_existing_wairu_md(
        self, runner, app, user_config, tmp_path, monkeypatch
    ):
        project = tmp_path / "proj"
        project.mkdir()
        (project / "pyproject.toml").write_text("")
        (project / "WAIRU.md").write_text("precious")
        monkeypatch.chdir(project)
        result = runner.invoke(app, ["init", "--force"])
        assert result.exit_code == 0
        assert (project / "WAIRU.md").read_text() == "precious"

    def test_init_exits_1_when_nothing_to_do(
        self, runner, app, user_config, tmp_path, monkeypatch
    ):
        user_config.parent.mkdir(parents=True)
        user_config.write_text("# existing config")
        project = tmp_path / "proj"
        project.mkdir()
        (project / "pyproject.toml").write_text("")
        (project / "WAIRU.md").write_text("existing")
        monkeypatch.chdir(project)
        result = runner.invoke(app, ["init"])
        assert result.exit_code == 1
        assert user_config.read_text() == "# existing config"
        assert (project / "WAIRU.md").read_text() == "existing"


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

    @pytest.mark.parametrize(("project", "native_guidance", "scoped"), [
        ({}, True, True),
        ({}, False, False),
        ({"scoped_instructions": False}, True, False),
        ({"context_file": "PROJECT.md"}, True, False),
    ])
    def test_next_defaults_keep_the_legacy_loader_when_needed(self, tmp_path, monkeypatch, project, native_guidance, scoped):
        from llmcore.api import LLMCore

        async def native_chat(self, *, request_guidance=None):
            pass

        async def legacy_chat(self, **kwargs):
            pass

        monkeypatch.setattr(LLMCore, "chat", native_chat if native_guidance else legacy_chat)
        monkeypatch.setattr(LLMCore, "chat_with_usage", native_chat)
        (tmp_path / project.get("context_file", "WAIRU.md")).write_text("Old project notes.")
        monkeypatch.chdir(tmp_path)
        session = REPLSession(record_turns=True, scoped_instructions_default=True)
        session._config = {"wairu": {"project": project}}
        assert session._scoped_recorded_instructions() is scoped
        assert ("Old project notes." in session._build_project_context_block()) is not scoped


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
