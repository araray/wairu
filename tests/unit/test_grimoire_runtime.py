# tests/unit/test_grimoire_runtime.py
"""Tests for the shared Grimoire control-plane runtime (W0, plan §3.2).

Covers layer composition (llmcore-builtin < wairu-core < user), pack
completeness (every REQUIRED_SPELLS id renders from the bundled packs),
fail-loud startup validation (broken overlay → ConfigurationError naming
spell + layer), the deprecated-config warnings, prompt_map resolution, and
the reload replay hook contract the W3 rune catalog fills.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from wairu.exceptions import ConfigurationError
from wairu.integrations.grimoire_runtime import (
    LLMCORE_LAYER,
    REQUIRED_SPELLS,
    USER_LAYER,
    WAIRU_LAYER,
    GrimoireRuntime,
    build_grimoire_runtime,
)
from wairu.sessions import signals


def _write_spell(
    root: Path,
    spell_id: str,
    body: str,
    *,
    role: str = "USER",
    required_vars: tuple[str, ...] = (),
) -> None:
    """Author a minimal spell file inside a user overlay repo."""
    rel = Path("spells") / (spell_id + ".spell.md")
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    variables_block = ""
    if required_vars:
        lines = ["variables:"]
        for name in required_vars:
            lines.append(f"  {name}:")
            lines.append("    type: string")
            lines.append("    required: true")
        variables_block = "\n".join(lines) + "\n"
    path.write_text(
        textwrap.dedent(
            f"""\
            ---
            id: {spell_id}
            name: test override
            version: 1.0.0
            """
        )
        + variables_block
        + textwrap.dedent(
            f"""\
            ---

            # {role}
            {body}
            """
        )
    )


def _scaffold_user_repo(tmp_path: Path) -> Path:
    root = tmp_path / "user-grimoire"
    (root / "spells").mkdir(parents=True)
    (root / "grimoire.yaml").write_text(
        "name: user-overlay\nversion: 1.0.0\nspell_paths: [spells/]\n"
    )
    return root


@pytest.fixture(scope="module")
def bundled_runtime() -> GrimoireRuntime:
    """One bundled-only runtime shared by the read-only tests."""
    return build_grimoire_runtime({})


class TestBundledComposition:
    def test_layers_are_llmcore_then_wairu(self, bundled_runtime):
        assert bundled_runtime.grimoire.layers == [LLMCORE_LAYER, WAIRU_LAYER]
        assert bundled_runtime.user_layer is None

    def test_pack_completeness_every_required_spell_renders(self, bundled_runtime):
        """THE bundled-pack gate: each REQUIRED_SPELLS id renders non-empty."""
        for required in REQUIRED_SPELLS:
            text = bundled_runtime.render(required.spell_id, **required.sample_vars)
            assert text.strip(), f"spell {required.spell_id} rendered empty"

    def test_required_spells_cover_the_wairu_surface(self):
        ids = {required.spell_id for required in REQUIRED_SPELLS}
        assert ids == {
            "wairu/council/independent_review",
            "wairu/council/facilitate",
            "wairu/headless/system",
            "wairu/headless/response_schema",
            "wairu/headless/response_repair",
            "wairu/tools/native_guidance",
            "wairu/repl/system",
            "wairu/fly/system",
            "wairu/fly/iteration",
            "wairu/fly/continuation_tool_results",
            "wairu/fly/retry_tools_approved",
            "wairu/turn/continuation_direct_answer",
            "wairu/subagents/worker_system",
            "wairu/subagents/nested_worker_system",
            "wairu/subagents/post_edit_evidence",
            "wairu/subagents/continuation",
            "wairu/subagents/continue_after_tool_limit",
            "wairu/subagents/peer_assignment",
            "wairu/subagents/guarded_peer_assignment",
            "wairu/subagents/peer_observation",
            "wairu/subagents/cross_peer_assignment",
            "wairu/solvers/premature_complete",
            "wairu/solvers/plan_exhausted",
            "research/goal",
        }

    def test_wairu_spells_resolve_from_wairu_core(self, bundled_runtime):
        grimoire = bundled_runtime.grimoire
        assert grimoire.resolve_layer("wairu/fly/system", "spell") == WAIRU_LAYER

    def test_render_system_accepts_system_only_spell(self, bundled_runtime):
        text = bundled_runtime.render_system("wairu/headless/system")
        assert text.startswith("You are Wairu, an AI coding assistant")

    def test_render_system_rejects_user_role_spell(self, bundled_runtime):
        with pytest.raises(ConfigurationError) as exc_info:
            bundled_runtime.render_system(
                "wairu/fly/iteration",
                goal="g",
                iteration="1",
                max_iterations="2",
                augmentation_section="",
                plan_block="",
            )
        assert "SYSTEM" in str(exc_info.value)

    def test_render_strict_missing_required_variable_raises(self, bundled_runtime):
        from grimoire.exceptions import MissingVariableError

        with pytest.raises(MissingVariableError):
            bundled_runtime.render("research/goal")  # topic is required

    def test_token_variables_reach_the_rendered_text(self, bundled_runtime):
        text = bundled_runtime.render(
            "wairu/fly/continuation_tool_results",
            goal_complete_token=signals.GOAL_COMPLETE,
            needs_escalation_token=signals.NEEDS_ESCALATION,
        )
        assert signals.GOAL_COMPLETE in text
        assert signals.NEEDS_ESCALATION in text


class TestUserOverlay:
    def test_user_override_wins_and_unshadow_on_delete(self, tmp_path):
        root = _scaffold_user_repo(tmp_path)
        _write_spell(
            root,
            "wairu/turn/continuation_direct_answer",
            "OVERRIDDEN continuation.",
        )
        runtime = build_grimoire_runtime({"user_repo_path": str(root)})
        assert runtime.user_layer == USER_LAYER
        assert runtime.grimoire.layers == [LLMCORE_LAYER, WAIRU_LAYER, USER_LAYER]
        assert (
            runtime.grimoire.resolve_layer("wairu/turn/continuation_direct_answer", "spell")
            == USER_LAYER
        )
        assert runtime.render("wairu/turn/continuation_direct_answer") == (
            "OVERRIDDEN continuation."
        )

        # Deleting the override un-shadows the bundled spell on reload.
        (root / "spells" / "wairu" / "turn" / "continuation_direct_answer.spell.md").unlink()
        runtime.reload()
        assert "OVERRIDDEN" not in runtime.render("wairu/turn/continuation_direct_answer")

    def test_missing_user_repo_is_scaffolded(self, tmp_path):
        root = tmp_path / "brand-new-overlay"
        assert not root.exists()
        runtime = build_grimoire_runtime({"user_repo_path": str(root)})
        assert root.exists()
        assert runtime.grimoire.layers == [LLMCORE_LAYER, WAIRU_LAYER, USER_LAYER]

    def test_read_only_inspection_does_not_scaffold_missing_overlay(self, tmp_path):
        root = tmp_path / "missing-overlay"
        with pytest.raises(ConfigurationError):
            build_grimoire_runtime({"user_repo_path": str(root)}, validate=False, overlay_writable=False)
        assert not root.exists()

    def test_unparseable_overlay_spell_fails_startup(self, tmp_path):
        root = _scaffold_user_repo(tmp_path)
        bad = root / "spells" / "broken.spell.md"
        bad.write_text("---\nid: [unclosed\n---\n\n# USER\nx\n")
        with pytest.raises(ConfigurationError):
            build_grimoire_runtime({"user_repo_path": str(root)})

    def test_override_missing_required_variable_names_spell_and_layer(self, tmp_path):
        """A user override that breaks a required spell aborts startup."""
        root = _scaffold_user_repo(tmp_path)
        # Override declaring a required variable wairu never passes: the
        # strict conjure of the startup validation must raise.
        _write_spell(
            root,
            "wairu/headless/system",
            "Broken {{ never_provided }}.",
            role="SYSTEM",
            required_vars=("never_provided",),
        )
        with pytest.raises(ConfigurationError) as exc_info:
            build_grimoire_runtime({"user_repo_path": str(root)})
        message = str(exc_info.value)
        assert "wairu/headless/system" in message
        assert USER_LAYER in message

    def test_nonexistent_parent_error_propagates_loudly(self, tmp_path):
        # A file (not a directory) at the path cannot be scaffolded or loaded.
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("plain file")
        with pytest.raises(ConfigurationError):
            build_grimoire_runtime({"user_repo_path": str(blocker)})


class TestConfigParsing:
    def test_enabled_key_is_deprecated_and_ignored(self, caplog):
        with caplog.at_level("WARNING"):
            runtime = build_grimoire_runtime({"enabled": False})
        # Grimoire loads regardless of the legacy switch.
        assert runtime.grimoire.layers == [LLMCORE_LAYER, WAIRU_LAYER]
        assert any("'enabled' is deprecated" in rec.message for rec in caplog.records)

    def test_repo_path_alias_honored_with_warning(self, tmp_path, caplog):
        root = _scaffold_user_repo(tmp_path)
        with caplog.at_level("WARNING"):
            runtime = build_grimoire_runtime({"repo_path": str(root)})
        assert runtime.user_layer == USER_LAYER
        assert any("'repo_path' is deprecated" in rec.message for rec in caplog.records)

    def test_user_repo_path_wins_over_legacy_alias(self, tmp_path):
        new_root = _scaffold_user_repo(tmp_path)
        runtime = build_grimoire_runtime(
            {"user_repo_path": str(new_root), "repo_path": str(tmp_path / "ignored")}
        )
        assert runtime.user_layer == USER_LAYER
        assert (tmp_path / "ignored").exists() is False

    def test_non_mapping_section_treated_as_empty(self):
        runtime = build_grimoire_runtime(None)
        assert runtime.grimoire.layers == [LLMCORE_LAYER, WAIRU_LAYER]

    def test_prompt_map_redirects_wairu_render(self, tmp_path):
        root = _scaffold_user_repo(tmp_path)
        _write_spell(root, "custom/continuation", "Custom continuation body.")
        runtime = build_grimoire_runtime(
            {
                "user_repo_path": str(root),
                "prompt_map": {
                    "wairu/turn/continuation_direct_answer": "custom/continuation"
                },
            }
        )
        assert runtime.render("wairu/turn/continuation_direct_answer") == (
            "Custom continuation body."
        )

    def test_prompt_map_to_broken_spell_fails_validation(self, tmp_path):
        root = _scaffold_user_repo(tmp_path)
        runtime_cfg = {
            "user_repo_path": str(root),
            "prompt_map": {"wairu/repl/system": "does/not/exist"},
        }
        with pytest.raises(ConfigurationError) as exc_info:
            build_grimoire_runtime(runtime_cfg)
        assert "wairu/repl/system" in str(exc_info.value)


class TestReloadReplay:
    def test_reload_replays_registered_hooks(self):
        runtime = build_grimoire_runtime({}, validate=False)
        calls: list[GrimoireRuntime] = []
        runtime.add_reload_hook(calls.append)
        runtime.reload()
        assert calls == [runtime]

    def test_reload_hook_failure_does_not_break_reload(self, caplog):
        runtime = build_grimoire_runtime({}, validate=False)

        def boom(_runtime: GrimoireRuntime) -> None:
            raise RuntimeError("replay failed")

        seen: list[GrimoireRuntime] = []
        runtime.add_reload_hook(boom)
        runtime.add_reload_hook(seen.append)
        with caplog.at_level("WARNING"):
            runtime.reload()
        assert seen == [runtime]
        assert any("replay hook failed" in rec.message for rec in caplog.records)

    def test_runtime_runes_are_replayable_after_reload(self):
        """The W3 contract: runtime runes drop on reload, the hook restores."""
        from grimoire.bind.wairu import register_wairu_plugin_tools

        from wairu.plugins.base import ToolDefinition

        async def handler(**kwargs):  # pragma: no cover - never called
            return kwargs

        tool = ToolDefinition(
            name="probe_tool",
            description="probe",
            parameters={"x": {"type": "string"}},
            handler=handler,
        )
        runtime = build_grimoire_runtime({}, validate=False)

        def replay(rt: GrimoireRuntime) -> None:
            register_wairu_plugin_tools(rt.grimoire, [tool], plugin_name="probe")

        replay(runtime)
        runtime.add_reload_hook(replay)
        rune_id = "wairu/plugins/probe/probe_tool"
        assert runtime.grimoire.get_rune(rune_id) is not None
        runtime.reload()
        assert runtime.grimoire.get_rune(rune_id) is not None
