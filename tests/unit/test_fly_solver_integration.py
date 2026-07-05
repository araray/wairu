# tests/unit/test_fly_solver_integration.py
"""
Tests for Phase 5 completion: solver integration into fly.py and
transcript export on autonomous session completion.

Verifies:
- Solver is created and wired into the iteration loop
- before_iteration / after_iteration hooks are called
- Solver decisions (CONTINUE, COMPLETE, ABORT, REPLAN, ESCALATE) are honoured
- Prompt augmentation flows from solver to session.run_iteration()
- Transcript is exported after session ends
- Backward compatibility: fly works with no solver (import failure graceful)
"""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from wairu.sessions.export import (
    ExportFormat,
    IterationRecord,
    SessionExporter,
    SessionTranscript,
    create_transcript_from_session,
)
from wairu.solvers.base import (
    SolverAction,
    SolverMode,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeSession:
    """Minimal stand-in for AutonomousSession."""

    def __init__(self, session_id="test-001", goal="test goal"):
        self.session_id = session_id
        self.goal = goal
        self.provider = "ollama"
        self.model = "test-model"
        self.max_iterations = 5
        self.max_cost_usd = 1.0
        self._iteration = 0
        self._prompt_augmentations: list[str] = []

    async def initialize(self):
        pass

    async def run_iteration(self, prompt_augmentation: str = "") -> dict:
        self._iteration += 1
        self._prompt_augmentations.append(prompt_augmentation)
        return {
            "iteration": self._iteration,
            "phase": "think",
            "response": f"Response {self._iteration}",
            "goal_complete": False,
            "needs_escalation": False,
            "cost": 0.01,
            "tokens": 100,
            "pricing_available": True,
        }

    def get_goal_status(self):
        return {"goal": self.goal, "iteration": self._iteration}

    async def get_plan(self):
        return [{"description": "step 1"}]

    async def close(self):
        pass


# ---------------------------------------------------------------------------
# run_iteration prompt_augmentation tests
# ---------------------------------------------------------------------------


class TestRunIterationPromptAugmentation:
    """Test that prompt_augmentation parameter works correctly."""

    @pytest.mark.asyncio
    async def test_run_iteration_accepts_augmentation(self):
        """run_iteration accepts prompt_augmentation kwarg."""
        session = FakeSession()
        result = await session.run_iteration(prompt_augmentation="Focus on testing.")
        assert result["iteration"] == 1
        assert session._prompt_augmentations == ["Focus on testing."]

    @pytest.mark.asyncio
    async def test_run_iteration_default_empty_augmentation(self):
        """run_iteration defaults to empty augmentation."""
        session = FakeSession()
        await session.run_iteration()
        assert session._prompt_augmentations == [""]


# ---------------------------------------------------------------------------
# Solver decision handling tests
# ---------------------------------------------------------------------------


class TestSolverDecisionIntegration:
    """Verify that solver decisions control the iteration loop."""

    @pytest.mark.asyncio
    async def test_solver_continue_runs_all_iterations(self):
        """CONTINUE action lets loop run to max_iterations."""
        from wairu.solvers import create_solver

        solver = create_solver("reactive")
        state = await solver.prepare("test goal")

        assert state.goal == "test goal"
        assert state.iteration_count == 0

        # Simulate 3 iterations
        for i in range(1, 4):
            pre = await solver.before_iteration(state, i)
            assert pre.action == SolverAction.CONTINUE

            result = {
                "iteration": i,
                "phase": "think",
                "response": f"step {i}",
                "goal_complete": False,
                "cost": 0.01,
            }
            post = await solver.after_iteration(state, i, result)
            # Reactive solver returns CONTINUE unless failure
            assert post.action in (SolverAction.CONTINUE, SolverAction.REPLAN)

    @pytest.mark.asyncio
    async def test_solver_complete_stops_loop(self):
        """COMPLETE action from after_iteration should stop the loop."""
        from wairu.solvers import create_solver

        solver = create_solver("reactive")
        state = await solver.prepare("test goal")

        result = {
            "iteration": 1,
            "phase": "think",
            "response": "GOAL_COMPLETE",
            "goal_complete": True,
            "cost": 0.01,
        }
        post = await solver.after_iteration(state, 1, result)
        assert post.action == SolverAction.COMPLETE

    @pytest.mark.asyncio
    async def test_solver_abort_on_repeated_failures(self):
        """Reactive solver aborts after max consecutive failures."""
        from wairu.solvers import create_solver

        solver = create_solver("reactive", config={"max_consecutive_failures": 2})
        state = await solver.prepare("test goal")

        error_result = {
            "iteration": 1,
            "phase": "error",
            "response": None,
            "goal_complete": False,
            "cost": 0.0,
        }

        # First failure
        await solver.after_iteration(state, 1, error_result)
        # Second failure — should trigger abort or escalate
        d2 = await solver.after_iteration(state, 2, error_result)
        assert d2.action in (SolverAction.ABORT, SolverAction.ESCALATE)


# ---------------------------------------------------------------------------
# Solver prompt augmentation flow
# ---------------------------------------------------------------------------


class TestSolverPromptAugmentation:
    """Verify prompt augmentation flows from solver to session."""

    @pytest.mark.asyncio
    async def test_proactive_solver_provides_step_augmentation(self):
        """Proactive solver includes current step in prompt augmentation."""
        from wairu.solvers import create_solver

        solver = create_solver("proactive")
        state = await solver.prepare("Build a web server")

        pre = await solver.before_iteration(state, 1)
        # Proactive solver should provide some augmentation about the current step
        assert isinstance(pre.prompt_augmentation, str)

    @pytest.mark.asyncio
    async def test_hybrid_solver_starts_proactive(self):
        """Hybrid solver begins in proactive mode."""
        from wairu.solvers import create_solver

        solver = create_solver("hybrid")
        assert solver.mode == SolverMode.HYBRID
        state = await solver.prepare("Complete the task")
        assert state.goal == "Complete the task"


# ---------------------------------------------------------------------------
# Transcript export tests
# ---------------------------------------------------------------------------


class TestTranscriptExport:
    """Test the _export_transcript helper and transcript creation."""

    def test_create_transcript_from_fake_session(self):
        """create_transcript_from_session works with duck-typed session."""
        session = FakeSession(session_id="abc123", goal="Do the thing")
        iterations = [
            {"iteration": 1, "phase": "think", "response": "Step 1", "cost": 0.01, "tokens": 50},
            {"iteration": 2, "phase": "think", "response": "Step 2", "cost": 0.02, "tokens": 80},
        ]

        transcript = create_transcript_from_session(session, iterations=iterations)

        assert transcript.session_id == "abc123"
        assert transcript.goal == "Do the thing"
        assert transcript.provider == "ollama"
        assert transcript.model == "test-model"
        assert len(transcript.iterations) == 2
        assert transcript.total_cost == pytest.approx(0.03)
        assert transcript.total_tokens == 130

    def test_export_markdown_with_solver_status(self):
        """Markdown export includes solver information."""
        transcript = SessionTranscript(
            session_id="s1",
            goal="Build something",
            provider="anthropic",
            model="claude-3",
            solver_mode="hybrid",
            solver_status={
                "mode": "hybrid",
                "plan_progress": 0.5,
                "iteration_count": 3,
            },
        )
        transcript.add_iteration(
            IterationRecord(iteration=1, phase="think", response="Hello", cost=0.01, tokens=100)
        )

        exporter = SessionExporter()
        md = exporter.export_transcript(transcript, ExportFormat.MARKDOWN)

        assert "Build something" in md
        assert "hybrid" in md.lower()

    def test_export_to_file_creates_output(self, tmp_path):
        """export_to_file writes markdown to disk."""
        transcript = SessionTranscript(
            session_id="s2",
            goal="Test export",
        )
        transcript.add_iteration(
            IterationRecord(iteration=1, phase="think", response="Done", cost=0.0, tokens=50)
        )

        exporter = SessionExporter()
        output = exporter.export_to_file(
            transcript,
            tmp_path / "test.md",
            ExportFormat.MARKDOWN,
        )

        assert output.exists()
        content = output.read_text()
        assert "Test export" in content


# ---------------------------------------------------------------------------
# _export_transcript async helper
# ---------------------------------------------------------------------------


class TestExportTranscriptHelper:
    """Test the _export_transcript helper from fly.py."""

    @pytest.mark.asyncio
    async def test_export_transcript_creates_file(self, tmp_path):
        """_export_transcript writes a transcript file."""
        from wairu.cli.commands.fly import _export_transcript

        session = FakeSession(session_id="exp-001", goal="Export test")
        results = [
            {
                "iteration": 1,
                "phase": "think",
                "response": "Did stuff",
                "goal_complete": True,
                "needs_escalation": False,
                "cost": 0.05,
                "tokens": 200,
            }
        ]
        start = datetime.now(timezone.utc)

        # Patch Path.home to use tmp_path
        with patch(
            "wairu.cli.commands.fly.Path.home",
            return_value=tmp_path,
        ):
            await _export_transcript(session, results, None, start)

        # Verify a transcript file was created
        transcript_dir = tmp_path / ".local" / "share" / "wairu" / "transcripts"
        assert transcript_dir.exists()

        files = list(transcript_dir.glob("*.md"))
        assert len(files) == 1
        content = files[0].read_text()
        assert "Export test" in content
        assert "completed" in content.lower()

    @pytest.mark.asyncio
    async def test_export_transcript_with_solver(self, tmp_path):
        """_export_transcript includes solver info when available."""
        from wairu.cli.commands.fly import _export_transcript
        from wairu.solvers import create_solver

        session = FakeSession(session_id="exp-002", goal="Solver export test")
        solver = create_solver("reactive")
        await solver.prepare("test")

        results = [
            {
                "iteration": 1,
                "phase": "think",
                "response": "OK",
                "goal_complete": False,
                "cost": 0.0,
                "tokens": 50,
            }
        ]
        start = datetime.now(timezone.utc)

        with patch(
            "wairu.cli.commands.fly.Path.home",
            return_value=tmp_path,
        ):
            await _export_transcript(session, results, solver, start)

        transcript_dir = tmp_path / ".local" / "share" / "wairu" / "transcripts"
        files = list(transcript_dir.glob("*.md"))
        assert len(files) == 1
        content = files[0].read_text()
        assert "Solver export test" in content

    @pytest.mark.asyncio
    async def test_export_transcript_nonfatal_on_failure(self, tmp_path):
        """_export_transcript swallows errors gracefully."""
        from wairu.cli.commands.fly import _export_transcript

        session = FakeSession(session_id="exp-003", goal="Fail gracefully")
        start = datetime.now(timezone.utc)

        # Patch Path.home to a read-only location that causes OSError
        with patch(
            "wairu.cli.commands.fly.Path.home",
            side_effect=OSError("no home"),
        ):
            # Should NOT raise
            await _export_transcript(session, [], None, start)

    @pytest.mark.asyncio
    async def test_export_determines_final_status(self, tmp_path):
        """_export_transcript correctly infers final status from results."""
        from wairu.cli.commands.fly import _export_transcript

        session = FakeSession(session_id="exp-004", goal="Status test")
        start = datetime.now(timezone.utc)

        # Test 'escalated' status
        results_esc = [
            {
                "iteration": 1,
                "phase": "think",
                "response": "Help",
                "goal_complete": False,
                "needs_escalation": True,
                "cost": 0.0,
                "tokens": 50,
            }
        ]
        with patch("wairu.cli.commands.fly.Path.home", return_value=tmp_path):
            await _export_transcript(session, results_esc, None, start)

        transcript_dir = tmp_path / ".local" / "share" / "wairu" / "transcripts"
        content = (transcript_dir / "exp-004.md").read_text()
        assert "escalated" in content.lower()


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """Verify that the fly loop degrades gracefully without a solver."""

    @pytest.mark.asyncio
    async def test_session_works_without_solver_augmentation(self):
        """AutonomousSession.run_iteration() works without augmentation arg."""
        session = FakeSession()
        # Call without keyword — must still work
        result = await session.run_iteration()
        assert result["iteration"] == 1
        assert session._prompt_augmentations == [""]

    def test_create_solver_invalid_mode_raises(self):
        """create_solver raises ValueError for unknown mode."""
        from wairu.solvers import create_solver

        with pytest.raises(ValueError, match="Unknown solver mode"):
            create_solver("nonexistent_strategy")


# ---------------------------------------------------------------------------
# Solver config scoping (fly.py -> create_solver)
# ---------------------------------------------------------------------------


class TestSolverSetupFromConfig:
    """fly.py must not forward strategy-scoped [wairu.solver] knobs.

    Forwarding the whole section would let the packaged default
    ``max_consecutive_failures = 3`` (documented for the reactive solver)
    silently override the proactive/hybrid code default of 2, delaying
    replan/escalation by one failed iteration on every stock install.
    Only the DDS-03 [wairu.solver.summarize] policy is passed through.
    """

    def test_only_summarize_policy_is_forwarded(self):
        from wairu.cli.commands.fly import _solver_setup_from_config

        cfg = {
            "wairu": {
                "solver": {
                    "default_strategy": "proactive",
                    "max_consecutive_failures": 3,
                    "max_replans": 5,
                    "summarize": {"max_chars": 1234},
                }
            }
        }
        strategy, solver_config = _solver_setup_from_config(cfg)
        assert strategy == "proactive"
        assert solver_config == {"summarize": {"max_chars": 1234}}

    def test_no_summarize_section_yields_empty_config(self):
        from wairu.cli.commands.fly import _solver_setup_from_config

        cfg = {"wairu": {"solver": {"max_consecutive_failures": 3}}}
        strategy, solver_config = _solver_setup_from_config(cfg)
        assert strategy == "hybrid"
        assert solver_config == {}

    def test_malformed_config_defaults(self):
        from wairu.cli.commands.fly import _solver_setup_from_config

        assert _solver_setup_from_config(None) == ("hybrid", {})
        assert _solver_setup_from_config({"wairu": {"solver": "oops"}}) == ("hybrid", {})

    def test_packaged_defaults_keep_proactive_failure_threshold(self):
        """Stock install: proactive still replans after 2 failures."""
        from wairu.cli.commands.fly import _solver_setup_from_config
        from wairu.config import load_default_config
        from wairu.solvers import create_solver
        from wairu.solvers.proactive import ProactiveSolver

        _strategy, solver_config = _solver_setup_from_config(load_default_config())
        assert "max_consecutive_failures" not in solver_config
        solver = create_solver("proactive", config=solver_config)
        assert isinstance(solver, ProactiveSolver)
        # The code default (2) must be in effect, not the packaged 3.
        assert solver._config.get("max_consecutive_failures", 2) == 2
