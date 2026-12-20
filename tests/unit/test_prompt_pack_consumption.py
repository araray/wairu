# tests/unit/test_prompt_pack_consumption.py
"""W2 gates: wairu consumes the ``wairu-core`` pack — and ONLY the pack.

Three test classes:

* ``TestRetiredLiterals`` — the deleted prompt constants must not survive
  anywhere under ``src/wairu`` ``.py`` files (spells are the only home).
* ``TestTokenContract`` — every pack spell carrying
  ``attributes.contract == "goal_complete_v1"`` renders with the module
  constants from :mod:`wairu.sessions.signals` and the resulting token
  round-trips through :func:`~wairu.sessions.signals.parse_control_signal`
  — prompts and parsers cannot drift.
* ``TestSurfaceRenders`` — the consumer seams produce pack-rendered text
  (headless/REPL/fly system prompts, iteration prompt composition, retry
  augmentation, research goal, subagent prompts, solver correctives).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import wairu
from wairu.integrations.grimoire_runtime import bundled_runtime
from wairu.sessions import signals

SRC_ROOT = Path(wairu.__file__).parent

#: Distinctive fragments of every retired model-facing literal.  Each was a
#: hardcoded constant/f-string before W2; they now live ONLY in the pack's
#: ``.spell.md`` files.
RETIRED_LITERAL_FRAGMENTS: tuple[str, ...] = (
    # print_cmd.HEADLESS_SYSTEM_PROMPT
    "You are Wairu, an AI coding assistant running in non-interactive",
    # repl base text
    "You are Wairu, an interactive AI coding assistant",
    # manager fly static prompt
    "You are an autonomous AI agent executing a goal",
    # tool_dispatch.TOOL_RESULTS_CONTINUATION
    "Analyze the tool output above and continue",
    # the direct-answer continuation (print_cmd + repl duplicates)
    "Use the tool results above to answer the user's request",
    # fly.py retry augmentation (both duplicated sites)
    "The operator approved one retry of each call below.",
    # research goal template
    "Research the following topic and produce a structured report",
    # subagent worker system prompt
    "You are a focused sub-agent working on ONE scoped task",
    # subagent continuation
    "Continue working toward the task. If it is already complete",
    # solver premature-complete corrective
    "IMPORTANT: Your previous response indicated",
    # solver plan-exhausted push
    "IMPORTANT: All plan steps have been executed",
    # fly iteration prompt tail
    "Analyze the goal and decide what action to take next",
)


def _python_sources() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


class TestRetiredLiterals:
    def test_fixture_scans_the_real_tree(self):
        files = _python_sources()
        assert len(files) > 40  # sanity: we really are scanning src/wairu
        assert any(f.name == "tool_dispatch.py" for f in files)

    @pytest.mark.parametrize("fragment", RETIRED_LITERAL_FRAGMENTS)
    def test_retired_literal_absent_from_python_sources(self, fragment):
        offenders = [
            str(path.relative_to(SRC_ROOT))
            for path in _python_sources()
            if fragment in path.read_text(encoding="utf-8")
        ]
        assert offenders == [], (
            f"retired prompt literal {fragment!r} found in {offenders} — "
            "model-facing text lives in src/wairu/prompts spells only"
        )

    def test_fragments_live_in_the_pack(self):
        """Sanity inverse: each fragment DOES exist in exactly the spells."""
        pack_root = SRC_ROOT / "prompts"
        spell_text = "\n".join(
            path.read_text(encoding="utf-8") for path in pack_root.rglob("*.spell.md")
        )
        for fragment in RETIRED_LITERAL_FRAGMENTS:
            # Token-bearing spells template the tokens, so compare with the
            # placeholders rendered.
            rendered = spell_text.replace("{{ goal_complete_token }}", signals.GOAL_COMPLETE)
            rendered = rendered.replace(
                "{{ needs_escalation_token }}", signals.NEEDS_ESCALATION
            )
            assert fragment in rendered, f"{fragment!r} missing from the pack"


#: Spell ids that MUST carry the goal_complete_v1 contract attribute.
EXPECTED_CONTRACT_SPELLS = {
    "wairu/fly/system",
    "wairu/fly/continuation_tool_results",
    "wairu/subagents/worker_system",
    "wairu/subagents/nested_worker_system",
    "wairu/subagents/continuation",
    "wairu/solvers/premature_complete",
    "wairu/solvers/plan_exhausted",
}

#: Representative extra variables for contract spells that require them.
_CONTRACT_EXTRA_VARS: dict[str, dict[str, str]] = {
    "wairu/solvers/premature_complete": {"progress_pct": "10", "next_step_block": ""},
}


def _contract_spells() -> list[str]:
    grimoire = bundled_runtime().grimoire
    return sorted(
        spell.id
        for spell in grimoire.list_spells()
        if (getattr(spell, "attributes", None) or {}).get("contract") == "goal_complete_v1"
    )


class TestTokenContract:
    def test_expected_contract_spells_are_tagged(self):
        assert set(_contract_spells()) >= EXPECTED_CONTRACT_SPELLS

    @pytest.mark.parametrize("spell_id", sorted(EXPECTED_CONTRACT_SPELLS))
    def test_contract_spell_renders_the_module_tokens(self, spell_id):
        runtime = bundled_runtime()
        rendered = runtime.render(
            spell_id,
            goal_complete_token=signals.GOAL_COMPLETE,
            needs_escalation_token=signals.NEEDS_ESCALATION,
            **_CONTRACT_EXTRA_VARS.get(spell_id, {}),
        )
        assert signals.GOAL_COMPLETE in rendered

        # The token the prompt instructs is EXACTLY what the parser detects:
        # a synthetic reply following the instruction fires goal_complete.
        match = re.search(re.escape(signals.GOAL_COMPLETE), rendered)
        assert match is not None
        reply = f"All steps done and verified.\n{match.group(0)}"
        parsed = signals.parse_control_signal(reply)
        assert parsed.goal_complete is True

    @pytest.mark.parametrize("spell_id", sorted(EXPECTED_CONTRACT_SPELLS))
    def test_contract_spell_escalation_round_trip(self, spell_id):
        runtime = bundled_runtime()
        rendered = runtime.render(
            spell_id,
            goal_complete_token=signals.GOAL_COMPLETE,
            needs_escalation_token=signals.NEEDS_ESCALATION,
            **_CONTRACT_EXTRA_VARS.get(spell_id, {}),
        )
        if signals.NEEDS_ESCALATION not in rendered:
            pytest.skip("spell does not instruct the escalation token")
        parsed = signals.parse_control_signal(
            f"{signals.NEEDS_ESCALATION}: need a human decision"
        )
        assert parsed.needs_escalation is True
        assert parsed.escalation_message == "need a human decision"


class TestSurfaceRenders:
    """Consumer seams produce pack-rendered text."""

    def test_headless_system_prompt_from_pack(self):
        from wairu.cli.commands.print_cmd import _build_system_prompt

        runtime = bundled_runtime()
        base = _build_system_prompt(runtime, [])
        assert base == runtime.render_system("wairu/headless/system")
        assert base.startswith("You are Wairu, an AI coding assistant")

    def test_headless_system_prompt_appends_tools_block(self):
        from wairu.cli.commands.print_cmd import _build_system_prompt
        from wairu.plugins.base import ToolDefinition

        async def handler(**kwargs):  # pragma: no cover
            return kwargs

        tool = ToolDefinition(
            name="probe", description="probe tool", parameters={}, handler=handler
        )
        runtime = bundled_runtime()
        prompt = _build_system_prompt(runtime, [tool])
        assert prompt.startswith(runtime.render_system("wairu/headless/system"))
        assert "probe" in prompt

    def test_repl_system_prompt_base_from_pack(self):
        from wairu.repl.session import REPLSession

        session = REPLSession(session_id="pack-repl-test")
        prompt = session._build_repl_system_prompt()
        assert prompt.startswith("You are Wairu, an interactive AI coding assistant")

    def test_fly_iteration_prompt_composition(self):
        """augmentation_section/plan_block reproduce the old conditionals."""
        runtime = bundled_runtime()
        base = runtime.render(
            "wairu/fly/iteration",
            augmentation_section="",
            goal="G",
            iteration="3",
            max_iterations="10",
            plan_block="",
        )
        assert base.startswith("Goal: G\n\nIteration: 3 of 10\n")
        assert "Analyze the goal and decide what action to take next" in base

        full = runtime.render(
            "wairu/fly/iteration",
            augmentation_section="AUG\n\n",
            goal="G",
            iteration="3",
            max_iterations="10",
            plan_block="Current plan:\n  1. a\n\n",
        )
        assert full.startswith("AUG\n\nGoal: G")
        assert "Current plan:\n  1. a\n\nAnalyze the goal" in full

    def test_fly_retry_augmentation_helper(self):
        from wairu.cli.commands.fly import _tools_approved_augmentation

        approved = [
            {"tool_name": "run_command", "arguments": {"command": "git status --short"}},
            {"tool_name": "web_fetch", "arguments": {"url": "https://example.test/approved"}},
        ]
        text = _tools_approved_augmentation(None, approved)
        assert text.startswith("The operator approved one retry of each call below.")
        assert json.loads(text.split("```json\n", 1)[1].split("\n```", 1)[0]) == [
            {"name": offer["tool_name"], "arguments": offer["arguments"]} for offer in approved
        ]

    def test_research_goal_from_pack(self):
        from wairu.cli.commands.research import _render_research_goal

        goal = _render_research_goal("  Topic X  ", None)
        assert goal.startswith("Research the following topic")
        assert "Topic: Topic X" in goal
        assert "## References" in goal

    def test_subagent_prompts_from_pack(self):
        from wairu.subagents import subagent_continuation, subagent_system_prompt

        system = subagent_system_prompt()
        assert system.startswith("You are a focused sub-agent")
        assert signals.GOAL_COMPLETE in system
        assert signals.NEEDS_ESCALATION in system

        continuation = subagent_continuation()
        assert continuation.startswith("Continue working toward the task")
        assert signals.GOAL_COMPLETE in continuation

    def test_solver_correctives_from_pack(self):
        from wairu.solvers.proactive import ProactiveSolver

        solver = ProactiveSolver()
        premature = solver._render_spell(
            "wairu/solvers/premature_complete",
            progress_pct="42",
            next_step_block="Next step (2/5): do it\nFocus on completing this step now.",
        )
        assert "42% done" in premature
        assert premature.endswith("Focus on completing this step now.")

        exhausted = solver._render_spell("wairu/solvers/plan_exhausted")
        assert exhausted.startswith("IMPORTANT: All plan steps have been executed")
        assert signals.GOAL_COMPLETE in exhausted

    def test_dispatcher_default_continuation_is_pack_fly_render(self):
        from wairu.sessions.tool_dispatch import default_tool_results_continuation

        text = default_tool_results_continuation()
        assert text == bundled_runtime().render(
            "wairu/fly/continuation_tool_results",
            goal_complete_token=signals.GOAL_COMPLETE,
            needs_escalation_token=signals.NEEDS_ESCALATION,
        )
        assert signals.GOAL_COMPLETE in text
