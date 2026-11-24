"""Qualify the path from a native finding to an approved, scoped follow-up."""

import json
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_drafts import draft_status, list_drafts
from wairu.sessions.tower_findings import (
    list_findings,
    preview_plan_resolution,
    show_finding,
    triage_finding,
)
from wairu.sessions.tower_landing import preview_artifact
from wairu.sessions.tower_missions import launch_record, preview_launch
from wairu.sessions.tower_plans import list_plans, plan_status, plans_for_finding
from wairu.sessions.worktrees import Worktrees


def test_installed_avui_only_gives_linked_workers_the_reviewed_finding(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    executable = Path(sys.executable).with_name("wairu")
    if not executable.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    root = repo(tmp_path / "source")
    monkeypatch.chdir(root)
    manifest = root / "mission.json"
    details = "The legacy parser reverses items with matching labels."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.finding, self.snapshots, self.received = None, [], None

        def answer(self, body):
            messages = body["messages"]
            user = next(row["content"] for row in messages if row["role"] == "user")

            def feedback(call):
                paired = fixture.native_feedback(messages, call)
                return paired[-1][1] if paired and paired[-1][0] == "reply" else None

            tools = {row["function"]["name"] for row in body.get("tools", [])}
            if "Mission reporter\n" in user:
                if raw := feedback("report"):
                    self.finding = json.loads(raw)["id"]
                    return "Finding recorded. GOAL_COMPLETE"
                return "report", "tower_finding", {
                    "kind": "bug", "title": "Unstable order", "details": details, "path": "right.txt", "line": 1,
                    "suggestion": "Preserve the original item order.",
                }
            if "Mission investigate\n" in user:
                assert tools == {"tower_survey_list", "tower_survey_read", "tower_plan_findings"}
                assert details not in user
                if raw := feedback("current"):
                    data = json.loads(raw)
                    assert data["head"] == updated and data["lines"][0]["text"] == "new baseline"
                    return "Finding compared with the new baseline. GOAL_COMPLETE"
                if raw := feedback("pinned"):
                    self.received = json.loads(raw)
                    return "current", "tower_survey_read", {"path": "right.txt"}
                if raw := feedback("unlinked"):
                    assert "linked to this mission" in raw
                    return "pinned", "tower_plan_findings", {"id": self.finding}
                if raw := feedback("index"):
                    record, = json.loads(raw)["findings"]
                    assert record["id"] == self.finding and record["revision"] == 2 and record["state"] == "routed"
                    return "unlinked", "tower_plan_findings", {"id": "0" * 32}
                return "index", "tower_plan_findings", {}
            if "Mission sanity\n" in user:
                assert tools == {"tower_survey_list", "tower_survey_read"} and details not in user
                if feedback("read"):
                    return "Independent survey finished. GOAL_COMPLETE"
                return "read", "tower_survey_read", {"path": "right.txt"}

            brief = json.loads(user.partition("\n\n")[0])
            assert not tools and self.finding not in brief["instruction"]
            evidence = brief["evidence"]
            assert evidence["allowed_paths"] == [] and evidence["allowed_reads"] == ["right.txt"]
            assert set(evidence["findings"]) == {self.finding}
            snapshot = evidence["findings"][self.finding]
            assert snapshot["report"]["source"]["head"] == original and snapshot["report"]["evidence"]["path"] == "right.txt"
            assert snapshot["report"]["details"] == details and snapshot["file_status"] == "changed at draft base"
            self.snapshots.append(snapshot)
            survey = {"kind": "survey", "scope": ["right.txt"], "objective": "Compare the report with the current base."}
            if "Leave the finding unlinked" in brief["instruction"]:
                return json.dumps({"missions": [{**survey, "id": "sanity"}]})
            return json.dumps({"missions": [
                {**survey, "id": "investigate", "findings": [self.finding]},
                {**survey, "id": "sanity", "objective": "Take an independent look at the baseline."},
            ]})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        original = tower.set_mode(True)["head"]
        reporter = tower.assign(tmp_path / "reporter", ["left.txt"])["assignment"]
        receiver = tower.assign(tmp_path / "receiver", ["right.txt"])["assignment"]
        ledger = BudgetLedger(journal, str(root.resolve()))
        budget = ledger.create(1_000_000_000, 1800)
        route = f"deepseek:{fixture.MODEL}"
        manifest.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "reporter", "assignment": reporter, "route": route, "objective": "Report an issue you observe."},
        ]}))
        launch = preview_launch(tower, manifest)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([str(executable), *options], env, root, 90, tmp_path / "finding-plan.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower launch mission.json --apply {launch.sha256}\r".encode())
            peer.terminal(b"Finding recorded.")
            [finding], _ = list_findings(tower)
            identifier = finding["id"]
            (root / "right.txt").write_text("new baseline\n")
            git(root, "add", "right.txt")
            git(root, "commit", "-qm", "advance the draft baseline")
            updated = git(root, "rev-parse", "HEAD")
            command = f"/tower draft --route {route} --budget {budget} --kind survey --reads right.txt --finding {identifier}"

            peer.send(f"{command} -- Inspect the finding before triage.\r".encode())
            peer.terminal(b"changed at draft base")
            [first] = list_drafts(tower)
            stale = draft_status(tower, first["id"])
            peer.send(f"/tower findings route {identifier} {receiver} --at 1\r".encode())
            peer.terminal("routed · revision 2".encode())
            peer.send(f"/tower draft apply {first['id']} {stale['sha256']}\r".encode())
            peer.terminal(b"Draft again to use its current revision.")
            assert list_plans(tower) == []

            peer.send(f"{command} -- Leave the finding unlinked.\r".encode())
            peer.terminal(b"Every selected finding needs at least one follow-up mission")
            peer.send(f"{command} -- Compare the recorded issue with the current baseline.\r".encode())
            peer.terminal(f"Finding {identifier} · revision 2".encode())
            fresh, = [row for row in list_drafts(tower) if row["state"] == "drafted" and row["id"] != first["id"]]
            proposal = draft_status(tower, fresh["id"])
            peer.send(f"/tower draft apply {fresh['id']} {proposal['sha256']}\r".encode())
            peer.terminal("sanity · ready".encode())
            plan = proposal["plan_id"]
            assert plans_for_finding(tower, identifier) == [{"id": plan, "revision": 2, "missions": ["investigate"]}]
            peer.send(f"/tower findings show {identifier}\r".encode())
            peer.terminal(f"Plan {plan} · finding revision 2 · investigate".encode())
            peer.send(f"/tower findings resolve {identifier} --plan {plan}\r".encode())
            peer.terminal(b"at least one linked build or artifact")
            peer.send(f"/tower findings dismiss {identifier} --at 2 --reason 'Superseded after planning'\r".encode())
            peer.terminal("dismissed · revision 3".encode())
            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("sanity · survey complete".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert [snapshot["report"]["revision"] for snapshot in model.snapshots] == [1, 2, 2]
    assert model.received == model.snapshots[-1] and not model.failures
    assert show_finding(tower, identifier)["state"] == "dismissed"
    view = plan_status(tower, plan)
    assert view["complete"] and view["findings"] == {identifier: model.received}
    marker = launch_record(tower, view["missions"][0]["batch"])
    assert marker["finding_inputs"] == {"investigate": {identifier: model.received}}
    assert len(list_plans(tower)) == 1
    assert len(ledger.status(budget, attempts=True)["attempts"]) == len(model.requests)


def test_installed_avui_resolves_a_finding_from_its_exact_linked_landings_and_survey(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    executable = Path(sys.executable).with_name("wairu")
    if not executable.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    root = repo(tmp_path / "source")
    monkeypatch.chdir(root)
    manifest = root / "mission.json"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.finding = None

        def answer(self, body):
            messages = body["messages"]
            user = next(row["content"] for row in messages if row["role"] == "user")
            if "Mission reporter\n" in user:
                if receipt := fixture.native_feedback(messages, "report"):
                    self.finding = json.loads(receipt[-1][1])["id"]
                    return "Finding recorded. GOAL_COMPLETE"
                return "report", "tower_finding", {
                    "kind": "bug", "title": "Unexpected placeholder", "details": "The text is still a placeholder.",
                    "path": "right.txt", "line": 1,
                }
            if "Mission replace\n" in user:
                if fixture.native_feedback(messages, "patch"):
                    return "Replacement prepared. GOAL_COMPLETE"
                return "patch", "patch_file", {"path": "right.txt", "old_string": "base", "new_string": "complete"}
            if "Mission inspect\n" in user:
                if receipt := fixture.native_feedback(messages, "read"):
                    assert json.loads(receipt[-1][1])["lines"][0]["text"] == "complete"
                    return "Verified the integrated replacement. GOAL_COMPLETE"
                return "read", "tower_survey_read", {"path": "right.txt"}
            brief = json.loads(user.partition("\n\n")[0])
            assert set(brief["evidence"]["findings"]) == {self.finding}
            return json.dumps({"missions": [
                {"id": "replace", "kind": "artifact", "objective": "Replace the placeholder text.",
                 "owns": ["right.txt"], "deliverables": ["right.txt"], "findings": [self.finding]},
                {"id": "inspect", "kind": "survey", "objective": "Verify the integrated replacement.",
                 "scope": ["right.txt"], "depends": ["replace"], "findings": [self.finding]},
                {"id": "separate", "kind": "survey", "objective": "Check the other file independently.",
                 "scope": ["left.txt"], "depends": ["inspect"]},
            ]})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, root))
        tower.set_mode(True)
        reporter = tower.assign(tmp_path / "reporter", ["left.txt"])["assignment"]
        ledger = BudgetLedger(journal, str(root))
        budget = ledger.create(1_000_000_000, 1800)
        route = f"deepseek:{fixture.MODEL}"
        manifest.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "reporter", "assignment": reporter, "route": route, "objective": "Report an issue you observe."},
        ]}))
        launch = preview_launch(tower, manifest)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([str(executable), *options], env, root, 100, tmp_path / "finding-resolution.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower launch mission.json --apply {launch.sha256}\r".encode())
            peer.terminal(b"Finding recorded.")
            [finding], _ = list_findings(tower)
            identifier = finding["id"]
            peer.send((f"/tower draft --route {route} --budget {budget} --kind artifact --kind survey "
                       f"--owns right.txt --reads right.txt --reads left.txt --finding {identifier} "
                       "-- Replace the placeholder text and verify it.\r").encode())
            peer.terminal(b"Key deliverables right.txt")
            [draft] = list_drafts(tower)
            proposal = draft_status(tower, draft["id"])
            plan = proposal["plan_id"]
            resolve = f"/tower findings resolve {identifier} --plan {plan}"
            peer.send(f"/tower draft apply {draft['id']} {proposal['sha256']}\r".encode())
            peer.terminal("replace · ready".encode())
            peer.send(f"{resolve}\r".encode())
            peer.terminal(b"Complete it before resolving.")

            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("replace · awaiting acceptance".encode())
            writer, _, _ = plan_status(tower, plan)["missions"]
            candidate = Path(writer["path"])
            git(candidate, "add", "right.txt")
            git(candidate, "commit", "-qm", "replace placeholder")
            commit = git(candidate, "rev-parse", "HEAD")
            _, digest = preview_artifact(tower, writer["assignment"])
            peer.send(f"/tower artifact {writer['batch']} 1 --accept {digest}\r".encode())
            peer.terminal(f"Accepted and integrated {commit}".encode())
            with pytest.raises(ValueError, match="Follow-up mission inspect is ready"):
                preview_plan_resolution(tower, identifier, plan)

            peer.send(f"/tower run {plan}\r".encode())
            peer.terminal("inspect · survey complete".encode())
            peer.send(f"/tower findings route {identifier} {writer['assignment']} --at 1\r".encode())
            peer.terminal("routed · revision 2".encode())
            git(candidate, "commit", "--allow-empty", "-qm", "advance the assignment after landing")

            peer.send(f"{resolve}\r".encode())
            peer.terminal(f"Resolve finding {identifier}".encode())
            first = preview_plan_resolution(tower, identifier, plan)
            assert first["revision"] == 2 and first["plan"]["finding_revision"] == 1
            assert first["commit"] == first["target_head"] == commit
            assert [row["id"] for row in first["plan"]["missions"]] == ["replace", "inspect"]
            assert plan_status(tower, plan)["missions"][-1]["state"] == "ready"
            git(root, "commit", "--allow-empty", "-qm", "unrelated target change")
            peer.send(f'{resolve} --at 2 --apply {first["sha256"]} --reason "Confirmed result"\r'.encode())
            peer.terminal(b"resolution preview changed")
            assert show_finding(tower, identifier)["state"] == "routed"
            fresh = preview_plan_resolution(tower, identifier, plan)
            assert fresh["sha256"] != first["sha256"] and fresh["commit"] == commit
            peer.send(f'{resolve} --at 2 --apply {fresh["sha256"]} --reason "Confirmed result"\r'.encode())
            peer.terminal("resolved · revision 3".encode())
            peer.terminal(f"Resolution plan {plan}".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    git(root, "commit", "--allow-empty", "-qm", "advance target after decision")
    result = show_finding(tower, identifier)
    assert result["revision"] == 3 and result["reason"] == "Confirmed result"
    assert result["resolution"] == {key: fresh[key] for key in ("commit", "target_head", "plan", "sha256")}
    assert triage_finding(tower, identifier, 2, "resolve", plan=plan, apply=fresh["sha256"],
                          reason="Confirmed result") == result
    assert not model.failures
