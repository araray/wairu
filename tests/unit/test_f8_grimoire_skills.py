"""
F8 — Grimoire skills & recipes: runes-as-tools + rituals.

Exercises the real grimoire API against tmp-path ``*.rune.yaml`` /
``*.spell.md`` / ``*.ritual.yaml`` spec files (grimoire is installed in the
venv). Covers: config gating (both switches), the risk floor, schema mapping,
the contract-only ``skill_describe`` fallback (no executable per-command
tools), session wiring in both flavours, the ``/skills`` list/show/run flows,
and the REPL skill-suggestion hint.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from wairu.plugins.grimoire_runes import (
    SKILL_DESCRIBE_TOOL,
    GrimoireSkillsConfig,
    RuneToolSource,
    build_rune_sources,
    rune_command_to_definition,
    rune_risk_floor,
)

# ---------------------------------------------------------------------------
# Fixtures — a real grimoire repo on disk
# ---------------------------------------------------------------------------

_GIT_RUNE = """
id: devtools/git
name: Git diagnostics
description: Common git commands for diagnostics
tags: [devtools, vcs]
risk_level: low
permissions: [read_fs]
commands:
  - name: status
    summary: Show working tree status
    params:
      - name: porcelain
        type: bool
        required: false
        default: true
    risk_level: low
  - name: reset_hard
    summary: Hard reset the working tree (dangerous)
    risk_level: high
    execution_target: local
"""

_HELLO_SPELL = """---
id: greetings/hello
name: Hello
description: Greet a person warmly
tags: [greetings]
---
# SYSTEM
You are friendly.
# USER
Say hello to {{ name }}.
"""

_DEMO_RITUAL = """
id: rituals/demo
name: Demo recipe
description: Render a greeting and check two conditions
steps:
  - id: greet
    spell: greetings/hello
    conjure:
      vars:
        name: World
    output:
      capture: greeting
  - id: omitted
    when: missing_flag
    spell: greetings/hello
  - id: check
    when: greeting
"""

_MISSING_RITUAL = """
id: rituals/broken
name: Broken recipe
description: References a spell that does not exist
steps:
  - id: nope
    spell: greetings/does_not_exist
"""


def _write_repo(root: Path, *, with_runes: bool = True) -> Path:
    """Write a minimal but real grimoire repo under ``root``."""
    (root / "runes" / "contracts").mkdir(parents=True)
    (root / "spells").mkdir(parents=True)
    (root / "rituals").mkdir(parents=True)
    (root / "grimoire.yaml").write_text("name: test-grim\nversion: 0.1.0\n")
    if with_runes:
        (root / "runes" / "contracts" / "git.rune.yaml").write_text(_GIT_RUNE)
    (root / "spells" / "hello.spell.md").write_text(_HELLO_SPELL)
    (root / "rituals" / "demo.ritual.yaml").write_text(_DEMO_RITUAL)
    (root / "rituals" / "broken.ritual.yaml").write_text(_MISSING_RITUAL)
    return root


@pytest.fixture()
def repo_path(tmp_path: Path) -> Path:
    return _write_repo(tmp_path / "grim")


@pytest.fixture()
def grimoire_section(repo_path: Path) -> dict[str, Any]:
    """A ``[wairu.grimoire]`` section that enables skills for ``repo_path``."""
    return {
        "enabled": True,
        "repo_path": str(repo_path),
        "skills": {"enabled": True},
    }


@pytest.fixture()
def source(grimoire_section: dict[str, Any]) -> RuneToolSource:
    return build_rune_sources(grimoire_section)[0]


def _record_console(monkeypatch: pytest.MonkeyPatch, module: Any) -> io.StringIO:
    """Swap ``module.console`` for a StringIO-backed one and return the buffer."""
    buffer = io.StringIO()
    monkeypatch.setattr(module, "console", Console(file=buffer, width=200, markup=True))
    return buffer


# ---------------------------------------------------------------------------
# Config gating
# ---------------------------------------------------------------------------


class TestConfigGating:
    def test_skills_switch_is_the_only_gate(self, repo_path: Path) -> None:
        """W3: [wairu.grimoire.skills] enabled alone gates skills — the
        legacy [wairu.grimoire] enabled master switch is deprecated/ignored
        (grimoire is always-on infrastructure)."""
        on = GrimoireSkillsConfig.from_section(
            {"repo_path": str(repo_path), "skills": {"enabled": True}}
        )
        assert on.enabled is True
        assert on.repo_path == str(repo_path)

        skills_off = GrimoireSkillsConfig.from_section(
            {"repo_path": str(repo_path), "skills": {"enabled": False}}
        )
        assert skills_off.enabled is False

        # The deprecated master switch no longer vetoes skills.
        legacy_off = GrimoireSkillsConfig.from_section(
            {"enabled": False, "repo_path": str(repo_path), "skills": {"enabled": True}}
        )
        assert legacy_off.enabled is True

        # Missing skills sub-table → disabled by default.
        assert GrimoireSkillsConfig.from_section({"enabled": True}).enabled is False
        # Malformed section never raises.
        assert GrimoireSkillsConfig.from_section("nope").enabled is False

    def test_user_repo_path_preferred_over_legacy_alias(self, repo_path: Path) -> None:
        config = GrimoireSkillsConfig.from_section(
            {
                "user_repo_path": str(repo_path),
                "repo_path": "/legacy/ignored",
                "skills": {"enabled": True},
            }
        )
        assert config.repo_path == str(repo_path)

    def test_tags_parsed(self, repo_path: Path) -> None:
        config = GrimoireSkillsConfig.from_section(
            {
                "repo_path": str(repo_path),
                "skills": {"enabled": True, "tags": ["devtools"]},
            }
        )
        assert config.tags == ["devtools"]

    def test_build_rune_sources_gating(self, repo_path: Path) -> None:
        enabled = {"repo_path": str(repo_path), "skills": {"enabled": True}}
        assert len(build_rune_sources(enabled)) == 1

        assert build_rune_sources(
            {"repo_path": str(repo_path), "skills": {"enabled": False}}
        ) == []
        # Enabled but no shared instance and no repo_path → nothing.
        assert build_rune_sources({"skills": {"enabled": True}}) == []

    def test_shared_instance_wins_over_repo_path(self, repo_path: Path) -> None:
        """With a shared facade the source reads it (no standalone load)."""
        from grimoire import Grimoire

        shared = Grimoire(repo_path)
        sources = build_rune_sources({"skills": {"enabled": True}}, grimoire=shared)
        assert len(sources) == 1
        source = sources[0]
        names = [tool.name for tool in source.get_tool_definitions()]
        assert names == ["skill_describe"]

    def test_shared_instance_filters_internal_namespaces(self, repo_path: Path) -> None:
        """Runtime plugin/MCP runes and llmcore contracts are NOT skills."""
        from grimoire import Grimoire
        from grimoire.bind.wairu import register_wairu_plugin_tools

        from wairu.plugins.base import ToolDefinition as WairuTool

        async def handler(**kwargs: Any) -> Any:  # pragma: no cover
            return kwargs

        shared = Grimoire(repo_path)
        register_wairu_plugin_tools(
            shared,
            [
                WairuTool(
                    name="probe",
                    description="p",
                    parameters={},
                    handler=handler,
                )
            ],
            plugin_name="p",
        )
        source = build_rune_sources({"skills": {"enabled": True}}, grimoire=shared)[0]
        assert source.get_tool_definitions()  # loads
        rune_ids = [str(r.id) for r in source.list_runes()]
        assert "wairu/plugins/p/probe" not in rune_ids
        assert all(not rid.startswith("llmcore/") for rid in rune_ids)
        assert source.get_rune("wairu/plugins/p/probe") is None


# ---------------------------------------------------------------------------
# Risk floor
# ---------------------------------------------------------------------------


class TestRiskFloor:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("none", "medium"),
            ("low", "medium"),
            ("medium", "medium"),
            ("high", "high"),
            (None, "medium"),
            ("bogus", "medium"),
        ],
    )
    def test_string_and_none(self, value: Any, expected: str) -> None:
        assert rune_risk_floor(value) == expected

    def test_risklevel_enum(self) -> None:
        from grimoire.models import RiskLevel

        assert rune_risk_floor(RiskLevel.LOW) == "medium"
        assert rune_risk_floor(RiskLevel.HIGH) == "high"


# ---------------------------------------------------------------------------
# Schema mapping
# ---------------------------------------------------------------------------


class TestSchemaMapping:
    def test_command_to_definition(self, source: RuneToolSource) -> None:
        source.get_tool_definitions()  # trigger load
        rune = source.get_rune("devtools/git")
        assert rune is not None
        status = rune.get_command("status")

        async def _noop(**_kwargs: Any) -> Any:
            return None

        definition = rune_command_to_definition(rune, status, _noop)
        assert definition.name == "devtools_git__status"
        assert definition.requires_approval is True
        # rune/command risk is "low" → floored to "medium".
        assert definition.risk_level == "medium"
        assert definition.permissions == ["read_fs"]
        assert "porcelain" in definition.parameters["properties"]
        assert definition.parameters["type"] == "object"

    def test_high_risk_command_is_preserved(self, source: RuneToolSource) -> None:
        source.get_tool_definitions()
        rune = source.get_rune("devtools/git")
        reset = rune.get_command("reset_hard")

        async def _noop(**_kwargs: Any) -> Any:
            return None

        definition = rune_command_to_definition(rune, reset, _noop)
        assert definition.risk_level == "high"
        assert definition.execution_target == "local"


# ---------------------------------------------------------------------------
# Contract-only source behaviour
# ---------------------------------------------------------------------------


class TestRuneToolSource:
    def test_offers_only_skill_describe(self, source: RuneToolSource) -> None:
        defs = source.get_tool_definitions()
        assert [d.name for d in defs] == [SKILL_DESCRIBE_TOOL]
        describe = defs[0]
        # Read-only introspection: no approval, low risk, idempotent.
        assert describe.requires_approval is False
        assert describe.risk_level == "low"
        assert describe.idempotent is True
        assert source.state == "loaded"

    def test_no_executable_per_command_tools(self, source: RuneToolSource) -> None:
        names = {d.name for d in source.get_tool_definitions()}
        assert "devtools_git__status" not in names
        assert "devtools_git__reset_hard" not in names

    def test_empty_repo_offers_no_tools(self, tmp_path: Path) -> None:
        empty = _write_repo(tmp_path / "empty", with_runes=False)
        src = build_rune_sources(
            {"enabled": True, "repo_path": str(empty), "skills": {"enabled": True}}
        )[0]
        assert src.get_tool_definitions() == []
        assert src.state == "empty"

    async def test_skill_describe_lists_all(self, source: RuneToolSource) -> None:
        result = await source.execute(SKILL_DESCRIBE_TOOL, {})
        skills = result["skills"]
        assert len(skills) == 1
        entry = skills[0]
        assert entry["rune_id"] == "devtools/git"
        assert entry["risk_level"] == "medium"  # floored from "low"
        assert entry["commands"] == ["status", "reset_hard"]
        assert "contract-only" in result["note"].lower()

    async def test_skill_describe_rune_detail(self, source: RuneToolSource) -> None:
        result = await source.execute(SKILL_DESCRIBE_TOOL, {"rune_id": "devtools/git"})
        by_cmd = {c["command"]: c for c in result["commands"]}
        assert by_cmd["status"]["tool_name"] == "devtools_git__status"
        assert by_cmd["status"]["risk_level"] == "medium"
        assert by_cmd["status"]["requires_approval"] is True
        assert "porcelain" in by_cmd["status"]["parameters"]["properties"]
        assert by_cmd["reset_hard"]["risk_level"] == "high"

    async def test_skill_describe_single_command(self, source: RuneToolSource) -> None:
        result = await source.execute(
            SKILL_DESCRIBE_TOOL, {"rune_id": "devtools/git", "command": "reset_hard"}
        )
        assert len(result["commands"]) == 1
        assert result["commands"][0]["command"] == "reset_hard"

    async def test_skill_describe_unknown_rune(self, source: RuneToolSource) -> None:
        result = await source.execute(SKILL_DESCRIBE_TOOL, {"rune_id": "nope/nope"})
        assert "error" in result
        assert "devtools/git" in result["available"]

    async def test_skill_describe_unknown_command(self, source: RuneToolSource) -> None:
        result = await source.execute(
            SKILL_DESCRIBE_TOOL, {"rune_id": "devtools/git", "command": "fly"}
        )
        assert "error" in result
        assert "status" in result["available"]

    async def test_execute_unknown_tool_raises(self, source: RuneToolSource) -> None:
        source.get_tool_definitions()
        # A rune command is NOT executable (contract-only) — only skill_describe.
        with pytest.raises(LookupError):
            await source.execute("devtools_git__status", {})

    def test_load_failure_degrades(self, tmp_path: Path) -> None:
        # repo_path points at a file, not a directory → GrimoireRepo.load raises.
        bogus = tmp_path / "not-a-dir"
        bogus.write_text("x")
        src = build_rune_sources(
            {"enabled": True, "repo_path": str(bogus), "skills": {"enabled": True}}
        )[0]
        assert src.get_tool_definitions() == []
        assert src.state == "failed"

    async def test_close_releases_repo(self, source: RuneToolSource) -> None:
        source.get_tool_definitions()
        assert source.repo is not None
        await source.close()
        assert source.state == "closed"
        assert source.repo is None

    def test_accessors(self, source: RuneToolSource) -> None:
        source.get_tool_definitions()
        assert [r.id for r in source.list_runes()] == ["devtools/git"]
        assert "rituals/demo" in {r.id for r in source.list_rituals()}
        assert source.get_ritual("rituals/demo") is not None
        assert source.get_ritual("rituals/missing") is None
        assert source.ritual_evaluator() is not None


# ---------------------------------------------------------------------------
# Session wiring (fly manager + REPL)
# ---------------------------------------------------------------------------


_CONFIG_TEMPLATE = """
[wairu.grimoire]
enabled = true
repo_path = "{repo}"

[wairu.grimoire.skills]
enabled = true
"""


class _MockManager:
    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path


class TestManagerWiring:
    def _make_session(self, tmp_path: Path, config_text: str | None):
        from wairu.sessions.manager import AutonomousSession

        config_path: Path | None = None
        if config_text is not None:
            config_path = tmp_path / "config.toml"
            config_path.write_text(config_text)
        return AutonomousSession(
            session_id="f8-001",
            goal="test",
            provider="ollama",
            model="llama3.2",
            max_iterations=1,
            max_cost_usd=1.0,
            deadline=None,
            manager=_MockManager(config_path),
        )

    def test_enabled_skills_become_dispatcher_source(self, tmp_path: Path, repo_path: Path):
        session = self._make_session(
            tmp_path, _CONFIG_TEMPLATE.format(repo=repo_path.as_posix())
        )
        session._llmcore = object()
        session._init_tool_dispatcher()

        assert len(session._grimoire_sources) == 1
        src = session._grimoire_sources[0]
        assert isinstance(src, RuneToolSource)
        assert src.state == "new"  # lazy: not loaded at setup
        assert src in session._tool_dispatcher._sources

    def test_disabled_skills_no_source(self, tmp_path: Path):
        session = self._make_session(tmp_path, "[wairu]\ndefault_provider = 'ollama'\n")
        session._llmcore = object()
        session._init_tool_dispatcher()
        assert session._grimoire_sources == []

    def test_broken_bridge_degrades(self, tmp_path: Path, repo_path: Path, monkeypatch, caplog):
        import wairu.plugins.grimoire_runes as bridge

        def boom(_section: Any) -> list[Any]:
            raise RuntimeError("kaboom")

        monkeypatch.setattr(bridge, "build_rune_sources", boom)
        session = self._make_session(
            tmp_path, _CONFIG_TEMPLATE.format(repo=repo_path.as_posix())
        )
        session._llmcore = object()
        with caplog.at_level("WARNING", logger="wairu.sessions.manager"):
            session._init_tool_dispatcher()
        assert session._grimoire_sources == []
        assert any("Grimoire rune tool sources skipped" in r.message for r in caplog.records)


class TestReplWiring:
    def test_build_grimoire_sources(self, repo_path: Path):
        from wairu.repl.session import REPLSession

        session = REPLSession(enable_tui=False)
        session._config = {
            "wairu": {
                "grimoire": {
                    "enabled": True,
                    "repo_path": str(repo_path),
                    "skills": {"enabled": True},
                }
            }
        }
        sources = session._build_grimoire_sources()
        assert len(sources) == 1
        assert isinstance(sources[0], RuneToolSource)
        assert session._grimoire_sources == sources

    def test_zero_config_returns_empty(self):
        from wairu.repl.session import REPLSession

        session = REPLSession(enable_tui=False)
        session._config = {"wairu": {}}
        assert session._build_grimoire_sources() == []

    def test_init_procedural_builds_selector(self, repo_path: Path):
        from wairu.repl.session import REPLSession

        session = REPLSession(enable_tui=False)
        session._config = {
            "wairu": {
                "grimoire": {
                    "enabled": True,
                    "repo_path": str(repo_path),
                    "skills": {"enabled": True},
                }
            }
        }
        session._init_grimoire_procedural()
        assert session._grimoire is not None
        assert session._grimoire_procedural_selector is not None

    def test_init_procedural_disabled_is_noop(self):
        from wairu.repl.session import REPLSession

        session = REPLSession(enable_tui=False)
        session._config = {"wairu": {"grimoire": {"enabled": False}}}
        session._init_grimoire_procedural()
        assert session._grimoire is None
        assert session._grimoire_procedural_selector is None


# ---------------------------------------------------------------------------
# /skills command flows
# ---------------------------------------------------------------------------


class _FakePromptSession:
    def __init__(self, answer: str) -> None:
        self._answer = answer
        self.prompts: list[str] = []

    async def prompt_async(self, text: str) -> str:
        self.prompts.append(text)
        return self._answer


class _FakeReplSession:
    def __init__(self, source: Any, answer: str = "y") -> None:
        self._grimoire_sources = [source] if source is not None else []
        self._prompt_session = _FakePromptSession(answer)


def _handler(source: Any, answer: str = "y"):
    from wairu.repl.commands import REPLCommandHandler

    return REPLCommandHandler(_FakeReplSession(source, answer))


class TestSkillsCommand:
    async def test_disabled_prints_enable_hint(self, monkeypatch, tmp_path):
        import wairu.repl.commands as commands

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        buffer = _record_console(monkeypatch, commands)
        handler = _handler(None)
        assert await handler._cmd_skills("") is True
        assert "Grimoire skills are disabled" in buffer.getvalue()

    async def test_list(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source)
        assert await handler._cmd_skills("") is True
        out = buffer.getvalue()
        assert "devtools/git" in out
        assert "rituals/demo" in out

    async def test_show(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source)
        assert await handler._cmd_skills("show devtools/git") is True
        out = buffer.getvalue()
        assert "devtools_git__status" in out
        # High-risk command surfaces its preserved risk.
        assert "high" in out

    async def test_show_unknown(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source)
        await handler._cmd_skills("show nope/nope")
        assert "Unknown skill" in buffer.getvalue()

    async def test_run_confirmed(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source, answer="y")
        assert await handler._cmd_skills("run rituals/demo") is True
        out = buffer.getvalue()
        assert "Recipe plan" in out
        assert "greet" in out
        # A confirmation was requested and the step ran.
        assert handler.session._prompt_session.prompts
        assert "no tools ran" in out

    async def test_run_cancelled(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source, answer="n")
        await handler._cmd_skills("run rituals/demo")
        assert "cancelled" in buffer.getvalue().lower()

    async def test_run_missing_spell_aborts(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source, answer="y")
        await handler._cmd_skills("run rituals/broken")
        out = buffer.getvalue()
        assert "missing spell" in out.lower()
        # No confirmation is requested when the plan cannot run.
        assert handler.session._prompt_session.prompts == []

    async def test_run_unknown(self, monkeypatch, source: RuneToolSource):
        import wairu.repl.commands as commands

        buffer = _record_console(monkeypatch, commands)
        handler = _handler(source)
        await handler._cmd_skills("run rituals/ghost")
        assert "Unknown recipe" in buffer.getvalue()


@pytest.mark.parametrize("theme", [None, "minuano", "farol", "revoada", "cais"])
async def test_avui_recipe_review_renders_only_after_explicit_selection(source, monkeypatch, tmp_path, theme):
    import asyncio
    from threading import Event as ThreadEvent
    from types import SimpleNamespace

    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import EventEmitter, VirtualClock
    from grimoire.rituals.evaluator import RitualEvaluator

    from wairu.tui.avui_app import WairuAvui

    rendered = []
    entered = ThreadEvent()
    release = ThreadEvent()
    block = False
    original = RitualEvaluator.evaluate

    def evaluate(self, ritual, variables, defaults):
        if block:
            entered.set()
            assert release.wait(8)
        rendered.append(ritual.id)
        return original(self, ritual, variables, defaults)

    monkeypatch.setattr(RitualEvaluator, "evaluate", evaluate)
    session = SimpleNamespace(_grimoire_sources=[source], get_transcript=lambda: [], attach_ui=lambda ui: None)
    if theme:
        from wairu.repl.appearance import save_theme

        session.next_profile = True
        session.config_path = tmp_path / "wairu.toml"
        save_theme(session.config_path, theme, next_profile=True)
    backend = HeadlessBackend(HeadlessConfig(Size(90, 28)))
    host = WairuAvui(session, backend)
    if theme:
        assert host.theme.current == theme
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "recipe-test")

    async def wait_for(condition):
        async with asyncio.timeout(4):
            while not condition():  # noqa: ASYNC110 - wait for the rendered AVUI frame
                await asyncio.sleep(0.01)

    async def submit(command):
        await wait_for(lambda: host.composer.mounted and not host.composer.submission_pending)
        host.composer.set_text(command)
        assert host.composer.submit()

    def key(value):
        backend.push_event(emitter.emit("input.key.pressed", {"key": value, "repeat": False}))

    async def open_review():
        await submit("/skills run rituals/demo")
        await wait_for(lambda: host.recipe_review.is_open and not host.recipe_review.action_row_rect.empty)
        await wait_for(lambda: "Render" in backend.plain_text())

    async def render():
        # Exercise both directions as soon as the dialog is visible.
        for index, shortcut in ((0, "Tab"), (1, "Tab"), (0, "Shift+Tab"), (1, "Tab")):
            key(shortcut)
            target = f"/action/{index}"
            await wait_for(lambda target=target: host.surface.tree.focused_widget.identifier.endswith(target))
        key("Enter")
        await wait_for(lambda: not host.recipe_review.is_open)

    try:
        await open_review()
        assert "Capture to greeting" in backend.plain_text()
        assert "Say hello to World." not in backend.plain_text()
        assert rendered == []
        key("Ctrl+C")
        await wait_for(host.turn.done)
        assert rendered == []
        assert not host.recipe_review.is_open
        assert host.surface.tree.focused_widget is host.composer

        await submit("/skills run rituals/broken")
        await wait_for(host.turn.done)
        assert not host.recipe_review.is_open
        assert "greetings/does_not_exist (missing)" in host.model.blocks[-1].content

        await open_review()
        assert rendered == []
        await render()
        await wait_for(host.turn.done)
        assert rendered == ["rituals/demo"]
        assert host.surface.tree.focused_widget is host.composer
        result = host.model.blocks[-1].content
        assert "Say hello to World." in result
        assert "omitted · skipped" in result
        assert "check · no spell (no-op)" in result

        block = True
        await open_review()
        await render()
        await wait_for(entered.is_set)
        assert "Rendering recipe" in host.status.text
        await submit("/cancel")
        await wait_for(host.turn.done)
        assert host.turn.cancelled()
        assert host.model.blocks[-1].content == "Recipe run cancelled"
        release.set()
        await wait_for(lambda: len(rendered) == 2)
        assert sum(row.content.startswith("Recipe result") for row in host.model.blocks) == 1
    finally:
        release.set()
        host.app.stop(reason="test complete")
        await run


# ---------------------------------------------------------------------------
# REPL skill-suggestion hint
# ---------------------------------------------------------------------------


class _FakeSelector:
    def __init__(self, selection: Any) -> None:
        self._selection = selection
        self.calls: list[str] = []

    async def select_for_goal(self, goal: str) -> Any:
        self.calls.append(goal)
        return self._selection


class TestSuggestionHint:
    async def test_hint_shown_for_spell_match(self, monkeypatch):
        import wairu.repl.session as session_mod
        from wairu.integrations.grimoire_procedural import (
            ProceduralSelection,
            ProceduralSpellRecommendation,
        )
        from wairu.repl.session import REPLSession

        buffer = _record_console(monkeypatch, session_mod)
        session = REPLSession(enable_tui=False)
        selection = ProceduralSelection(
            spells=(
                ProceduralSpellRecommendation(
                    spell_id="engineering/root_cause",
                    name="Root Cause",
                    version="1.0.0",
                    description="Analyze a bug and isolate causes",
                    score=0.8,
                ),
            )
        )
        session._grimoire_procedural_selector = _FakeSelector(selection)
        await session._maybe_show_skill_suggestion("why does the test fail?")
        out = buffer.getvalue()
        assert "skill hint" in out
        assert "engineering/root_cause" in out
        assert "/skills" in out

    async def test_no_selector_is_noop(self, monkeypatch):
        import wairu.repl.session as session_mod
        from wairu.repl.session import REPLSession

        buffer = _record_console(monkeypatch, session_mod)
        session = REPLSession(enable_tui=False)
        session._grimoire_procedural_selector = None
        await session._maybe_show_skill_suggestion("anything")
        assert buffer.getvalue() == ""

    async def test_no_matches_is_noop(self, monkeypatch):
        import wairu.repl.session as session_mod
        from wairu.integrations.grimoire_procedural import ProceduralSelection
        from wairu.repl.session import REPLSession

        buffer = _record_console(monkeypatch, session_mod)
        session = REPLSession(enable_tui=False)
        session._grimoire_procedural_selector = _FakeSelector(ProceduralSelection())
        await session._maybe_show_skill_suggestion("anything")
        assert buffer.getvalue() == ""
