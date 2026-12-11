"""Exercise pinned read-only Tower missions and their native report handoff."""

import json
import os
import signal
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_missions import launch_record
from wairu.sessions.tower_plans import plan_status, preview_plan
from wairu.sessions.tower_timeline import inspect_tower_timeline
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def after_survey_settlement(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    if kind == 'member.result' and 'Committed left.txt' in body['result']['summary']:
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

JournalWriter.record = after_survey_settlement
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="uses a real process cut at the worker settlement")
def test_installed_avui_survey_recovers_a_sealed_report_and_unblocks_a_mixed_wave(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    origin = repo(tmp_path / "source")
    monkeypatch.chdir(origin)
    candidate = tmp_path / "writer"
    report = "Committed left.txt line 1 contains the base value."
    plan_file = origin / "plan.json"
    (origin / "left.txt").write_text("uncommitted owner material\n")
    (origin / "private.txt").write_text("untracked note\n")

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.routed = [], [], {}
            self.survey_calls = 0

        def answer(self, body):
            messages = body["messages"]
            tools = {tool["function"]["name"] for tool in body["tools"]}
            user = next(row["content"] for row in messages if row["role"] == "user")

            def feedback(identifier):
                pair = fixture.native_feedback(messages, identifier)
                return pair[-1][1] if pair and pair[-1][0] == "reply" else None

            if "Mission inspect\n" in user:
                self.survey_calls += 1
                assert tools == {"tower_survey_list", "tower_survey_read"}
                assert "uncommitted owner material" not in str(messages) and "untracked note" not in str(messages)
                if raw := feedback("committed"):
                    data = json.loads(raw)
                    assert data["head"] == base and data["blob"] == blob
                    assert data["lines"] == [{"line": 1, "column": 0, "text": "base"}]
                    return report + " GOAL_COMPLETE"
                if raw := feedback("outside"):
                    assert "outside the admitted survey scopes" in raw
                    return "committed", "tower_survey_read", {"path": "left.txt"}
                if raw := feedback("tree"):
                    data = json.loads(raw)
                    assert [row["path"] for row in data["entries"]] == ["left.txt"]
                    return "outside", "tower_survey_read", {"path": "right.txt"}
                return "tree", "tower_survey_list", {}
            mission = "write" if "Mission write\n" in user else "crosscheck"
            assert f"Mission {mission}\n" in user and "tower_survey_reports" in tools and report not in user
            if mission == "crosscheck":
                assert tools == {"tower_survey_reports", "tower_survey_list", "tower_survey_read"}
            if feedback("edit"):
                return "Writer finished the patch. GOAL_COMPLETE"
            if raw := feedback("survey-report"):
                self.routed[mission] = json.loads(raw)
                if mission == "write":
                    return "edit", "patch_file", {"path": "right.txt", "old_string": "base",
                                                  "new_string": "writer consumed the survey"}
                return "Crosscheck done. GOAL_COMPLETE"
            if raw := feedback("allowed-reports"):
                assert [row["mission"] for row in json.loads(raw)["surveys"]] == ["inspect"]
                return "survey-report", "tower_survey_reports", {"mission": "inspect"}
            return "allowed-reports", "tower_survey_reports", {}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        base = tower.set_mode(True)["head"]
        blob = git(origin, "rev-parse", f"{base}:left.txt")
        budget = BudgetLedger(journal, str(origin)).create(1_000_000_000, 400)
        route = f"deepseek:{fixture.MODEL}"
        plan_file.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "inspect", "kind": "survey", "scope": ["left.txt"], "route": route,
             "objective": "Inspect the committed base value."},
            {"id": "write", "path": str(candidate), "owns": ["right.txt"], "route": route, "depends": ["inspect"],
             "objective": "Use the survey finding to edit right.txt."},
            {"id": "crosscheck", "kind": "survey", "scope": ["right.txt"], "route": route, "depends": ["inspect"],
             "objective": "Review the first survey's conclusion."},
        ]}))
        identifier, _, digest = preview_plan(tower, plan_file)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([sys.executable, "-B", "-c", _CUT, *options], env, origin, 60, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tower plan plan.json\r")
            peer.terminal(b"Survey scope left.txt")
            peer.send(f"/tower plan plan.json --apply {digest}\r".encode())
            peer.terminal("crosscheck · waiting · needs inspect".encode())
            peer.send(f"/tower run {identifier}\r".encode())
            peer.terminal(b"Starting Tower batch")
            assert peer.process.wait(timeout=45) == -signal.SIGKILL

        first, waiting_writer, waiting_survey = plan_status(tower, identifier)["missions"]
        assert first["state"] == "survey complete" and first["proof"]["head"] == base
        assert {waiting_writer["state"], waiting_survey["state"]} == {"ready"}
        first_batch = first["proof"]["batch"]
        assert launch_record(tower, first_batch)["worktrees"] == [None]
        assert git(origin, "rev-parse", "HEAD") == base
        assert not candidate.exists() and tower.status()["assignments"] == []

        with Peer([str(entry), *options], env, origin, 60, tmp_path / "resume.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower survey {first_batch} 1\r".encode())
            peer.terminal(report.encode())
            peer.send(f"/tower run {identifier}\r".encode())
            peer.terminal("crosscheck · survey complete".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert model.survey_calls == 4 and not model.failures
    timeline = inspect_tower_timeline(tower, first_batch)
    launch, sealed = timeline["tower_events"]
    assert launch["plan"] == identifier and launch["number"] == 1
    assert sealed["kind"] == "tower.survey_report" and sealed["sha256"] == first["proof"]["sha256"]
    assert report not in json.dumps(timeline)
    assert model.routed.keys() == {"write", "crosscheck"}
    assert all(row["sha256"] == first["proof"]["sha256"] and row["summary"] == report for row in model.routed.values())
    _, writer, crosscheck = plan_status(tower, identifier)["missions"]
    assert writer["state"] == "awaiting review" and crosscheck["state"] == "survey complete"
    wave = launch_record(tower, writer["batch"])
    assert wave["worktrees"][1] is None and crosscheck["batch"] == writer["batch"]
    assert set(wave["survey_inputs"]) == {"write", "crosscheck"}
    assert (candidate / "right.txt").read_text() == "writer consumed the survey\n"
    assert (origin / "left.txt").read_text() == "uncommitted owner material\n"
    assert git(origin, "rev-parse", "HEAD") == base
