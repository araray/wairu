"""Qualify a reviewed Tower dependency graph through the installed AVUI."""

import json
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions import tower_plans
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_landing import apply_landing, preview_landing
from wairu.sessions.worktrees import Worktrees


def specification(root, budget, model):
    return {"budget": budget, "missions": [
        {"id": "parser", "objective": "Update the parser.", "route": f"deepseek:{model}",
         "path": str(root / "parser"), "owns": ["left.txt"]},
        {"id": "guide", "objective": "Update the guide to match the parser.", "route": f"deepseek:{model}",
         "path": str(root / "guide"), "owns": ["right.txt"], "depends": ["parser"]},
    ]}


def test_tower_plan_rejects_cycles_and_unknown_dependencies_before_admission(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    monkeypatch.chdir(origin)
    journal = SessionJournal(tmp_path / "journal")
    tower = Tower(Worktrees(journal, origin))
    tower.set_mode(True)
    budget = BudgetLedger(journal, str(origin)).create(1_000_000_000, 320)
    spec = specification(tmp_path, budget, "deepseek-flash")
    spec["missions"][0]["depends"] = ["guide"]
    path = origin / "plan.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="dependency cycle"):
        tower_plans.preview_plan(tower, path)
    spec["missions"][1]["depends"] = ["missing"]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Prerequisites must name missions"):
        tower_plans.preview_plan(tower, path)
    assert journal.streams(tower.workspace, "tower-plan") == []
    assert tower.status()["assignments"] == []


def test_installed_tower_watches_for_landing_then_launches_the_dependent_mission(tmp_path, monkeypatch):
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
    path = origin / "plan.json"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.calls = {"parser": 0, "guide": 0, "notes": 0}

        def answer(self, body):
            messages = body["messages"]
            objective = next(row["content"] for row in messages if row["role"] == "user")
            mission, = [key for key in self.calls if f"Mission {key}\n" in objective]
            self.calls[mission] += 1
            if mission == "guide":
                if not (evidence := fixture.native_feedback(messages, "imported-parser")):
                    return "imported-parser", "read_file_lines", {"path": "left.txt"}
                assert "parser after landing" in evidence[-1][1]
            if not fixture.native_feedback(messages, "edit"):
                target, old, new = {
                    "parser": ("left", "base", "parser after landing"),
                    "guide": ("right", "base", "guide sees the new parser"),
                    "notes": ("right", "guide sees the new parser", "guide and release notes"),
                }[mission]
                return "edit", "patch_file", {"path": f"{target}.txt", "old_string": old, "new_string": new}
            return "Finished. GOAL_COMPLETE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        original = tower.set_mode(True)["head"]
        budget = BudgetLedger(journal, str(origin)).create(1_000_000_000, 320)
        spec = specification(tmp_path, budget, fixture.MODEL)
        profile = origin / "checks.toml"
        argv = [sys.executable, "-c", "assert open('left.txt').read() == 'parser after landing\\n'"]
        profile.write_text(f'version=1\n[[checks]]\nname="parser"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n')
        spec["missions"][0]["verifier_profile"] = "checks.toml"
        spec["missions"].append({"id": "notes", "objective": "Add the release notes after the guide.",
                                 "route": f"deepseek:{fixture.MODEL}", "path": str(tmp_path / "notes"),
                                 "owns": ["right.txt"], "depends": ["guide"]})
        path.write_text(json.dumps(spec))
        identifier, _, digest = tower_plans.preview_plan(tower, path)
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                   "--provider", "deepseek", "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer(command, env, origin, 75, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tower plan plan.json\r")
            peer.terminal(digest.encode())
            peer.send(f"/tower plan plan.json --apply {digest}\r".encode())
            peer.terminal("guide · waiting · needs parser".encode())
            assert not model.requests and tower.status()["assignments"] == []
            path.unlink()
            profile.unlink()

            def cut_before_binding(*args, **options):
                raise RuntimeError("cut before the wave binds its native batch")

            with monkeypatch.context() as cut:
                cut.setattr(tower_plans, "_preview_launch", cut_before_binding)
                with pytest.raises(RuntimeError, match="before the wave binds"):
                    tower_plans.next_wave(tower, identifier)
            [reserved] = tower.status()["assignments"]
            assert reserved["path"] == str(tmp_path / "parser") and not model.requests
            pending = tower_plans.next_wave(tower, identifier)
            tower_plans.set_paused(tower, identifier)
            with pytest.raises(ValueError, match="paused before"), journal.transaction(write=True) as db:
                tower_plans.require_wave_launch(db, pending.batch, pending.record())

            peer.send(f"/tower run {identifier} --watch\r".encode())
            peer.terminal(b"watching for ready missions")
            parser, guide, _ = tower_plans.plan_status(tower, identifier)["missions"]
            assert parser["assignment"] == reserved["assignment"] and parser["state"] == "awaiting review"
            assert guide["state"] == "waiting" and not Path(guide["path"]).exists()
            assert model.calls == {"parser": 2, "guide": 0, "notes": 0}
            peer.kill()

        def prepare(row, name):
            checkout = Path(row["path"])
            git(checkout, "add", name)
            git(checkout, "commit", "-qm", "finished mission")
            head = git(checkout, "rev-parse", "HEAD")
            base = git(origin, "rev-parse", "HEAD")
            checks = ()
            if row.get("verification"):
                verification = tower.worktrees.verify_profile(row["assignment"], base, head)
                assert verification["state"] == "passed"
                checks = tuple(check["seq"] for check in verification["checks"])
            verdict = tower.worktrees.review(row["assignment"], base, head, "operator", "approve", [], checks)
            tower.worktrees.prepare(row["assignment"], verdict["seq"])
            return verdict["seq"], head

        def land(row, sequence):
            _, digest = preview_landing(tower, row["assignment"], sequence)
            apply_landing(tower, row["assignment"], sequence, digest)

        with Peer(command, env, origin, 75, tmp_path / "restart.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower run {identifier} --watch\r".encode())
            peer.terminal(b"watching for ready missions")
            parser_review, parser_head = prepare(parser, "left.txt")
            assert tower_plans.plan_status(tower, identifier)["missions"][1]["blocked_by"] == ["parser"]
            assert git(origin, "rev-parse", "HEAD") == original and not Path(guide["path"]).exists()
            peer.send(f"/tower pause {identifier}\r".encode())
            peer.terminal(" · paused · main".encode())
            land(parser, parser_review)
            assert tower_plans.plan_status(tower, identifier)["paused"]
            assert model.calls["guide"] == 0 and not Path(guide["path"]).exists()
            peer.send(f"/tower run {identifier} --watch\r".encode())
            peer.terminal(b"Starting Tower batch")
            peer.terminal(b"watching for ready missions")
            parser, guide, notes = tower_plans.plan_status(tower, identifier)["missions"]
            assert parser["state"] == "landed" and guide["state"] == "awaiting review"
            assert tower.worktrees.show(guide["assignment"])["base"] == parser_head
            assert notes["state"] == "waiting" and not Path(notes["path"]).exists()
            guide_review, guide_head = prepare(guide, "right.txt")
            land(guide, guide_review)
            peer.terminal(b"Starting Tower batch")
            peer.terminal(b"watching for ready missions")
            notes = tower_plans.plan_status(tower, identifier)["missions"][2]
            assert notes["state"] == "awaiting review" and tower.worktrees.show(notes["assignment"])["base"] == guide_head
            notes_review, _ = prepare(notes, "right.txt")
            land(notes, notes_review)
            peer.terminal(" · complete · main".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    view = tower_plans.plan_status(tower, identifier)
    assert view["complete"] and len(view["waves"]) == 3
    assert [row["state"] for row in view["missions"]] == ["landed", "landed", "landed"]
    assert not model.failures and model.calls == {"parser": 2, "guide": 3, "notes": 2}
    assert (origin / "left.txt").read_text() == "parser after landing\n"
    assert (origin / "right.txt").read_text() == "guide and release notes\n"
