"""Exercise the repository Tower against real managed Git worktrees."""

import json
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.worktrees import Worktrees


def test_tower_teardown_fences_the_review_and_reopens_a_partially_applied_plan(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "journal")
    worktrees = Worktrees(journal, origin)
    tower = Tower(worktrees)
    assert tower.status()["assignments"] == []
    assert not journal.path.exists()
    (origin / "owner.txt").write_text("Keep the owner's local changes.\n")
    assert tower.set_mode(True)["base"] == "refs/heads/main"
    branch_before = git(origin, "symbolic-ref", "HEAD")

    clean = tower.assign(tmp_path / "tower clean", ["left.txt"], require_verification=True)
    adopted = worktrees.create(tmp_path / "adopted", "main", ["right.txt"])
    tower.enroll(adopted["assignment"])
    dirty = tower.assign(tmp_path / "dirty", ["left.txt"])
    unrelated = worktrees.create(tmp_path / "unrelated", "main", [])
    local_only = Path(dirty["path"]) / "untracked.txt"
    local_only.write_text("keep\n")
    assert git(origin, "symbolic-ref", "HEAD") == branch_before
    assert not (Path(clean["path"]) / "owner.txt").exists()
    from_managed = Tower(Worktrees(journal, Path(clean["path"])))
    assert from_managed.status()["base"] == "refs/heads/main"
    ineligible = {row["assignment"]: row["reason"] for row in from_managed.preview_teardown()["skipped"]}
    assert "another checkout" in ineligible[clean["assignment"]]

    # Carry a commit not present on the target through removal and a restarted coordinator.
    clean_path = Path(clean["path"])
    (clean_path / "left.txt").write_text("committed candidate\n")
    git(clean_path, "add", "left.txt")
    git(clean_path, "commit", "-qm", "candidate")
    candidate_head = git(clean_path, "rev-parse", "HEAD")
    snapshot = tower.preview_teardown()
    assert {row["assignment"] for row in snapshot["proposal"]["checkouts"]} == {
        clean["assignment"], adopted["assignment"],
    }
    assert [row["assignment"] for row in snapshot["skipped"]] == [dirty["assignment"]]
    with journal.transaction() as db:
        assert not db.execute("SELECT 1 FROM streams WHERE category='tower-teardown'").fetchone()

    late = Path(adopted["path"]) / "new.txt"
    late.write_text("added after preview\n")
    with pytest.raises(ValueError, match="preview changed"):
        tower.apply_teardown(snapshot["digest"])
    assert clean_path.exists() and late.exists()
    late.unlink()

    class Interrupted(BaseException):
        pass

    retire = worktrees.retire

    def interrupt_after_removal(assignment, at, head):
        retire(assignment, at, head)
        raise Interrupted()

    monkeypatch.setattr(worktrees, "retire", interrupt_after_removal)
    with pytest.raises(Interrupted):
        tower.apply_teardown(snapshot["digest"])

    restarted = Tower(Worktrees(journal, origin))
    result = restarted.apply_teardown(snapshot["digest"])
    assert {row["state"] for row in result["outcomes"]} == {"retired"}
    assert restarted.apply_teardown(snapshot["digest"]) == result
    for outcome in result["outcomes"]:
        assert not Path(outcome["path"]).exists()
        assert git(origin, "rev-parse", outcome["ref"]) == outcome["head"]
    assert git(origin, "rev-parse", clean["branch"]) == candidate_head
    assert local_only.read_text() == "keep\n"
    assert Path(unrelated["path"]).is_dir()
    assert (origin / "owner.txt").read_text() == "Keep the owner's local changes.\n"
    assert restarted.set_mode(False)["base"] == "refs/heads/main"
    git(origin, "branch", "release")
    assert restarted.set_mode(True, "release")["base"] == "refs/heads/release"
    assert git(origin, "symbolic-ref", "HEAD") == branch_before
    assert restarted.preview_teardown()["proposal"]["checkouts"] == []
    assert Tower(Worktrees(journal, origin)).status()["base"] == "refs/heads/release"


def test_tower_teardown_can_stop_between_checkouts_and_resume_the_same_review(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "journal")
    worktrees = Worktrees(journal, origin)
    tower = Tower(worktrees)
    tower.set_mode(True)
    tower.assign(tmp_path / "first", [])
    tower.assign(tmp_path / "second", [])
    preview = tower.preview_teardown()
    checkouts = preview["proposal"]["checkouts"]
    stop = Event()

    stop.set()
    assert tower.apply_teardown(preview["digest"], stop=stop)["base"] is None
    assert all(Path(entry["path"]).is_dir() for entry in checkouts)
    with journal.transaction() as db:
        assert not db.execute("SELECT 1 FROM streams WHERE category='tower-teardown'").fetchone()
    stop.clear()

    retire = worktrees.retire

    def stop_after_one_checkout(assignment, at, head):
        result = retire(assignment, at, head)
        stop.set()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(worktrees, "retire", stop_after_one_checkout)
        partial = tower.apply_teardown(preview["digest"], stop=stop)
    assert partial["remaining"] == 1
    assert [entry["state"] for entry in partial["outcomes"]] == ["retired"]
    assert not Path(checkouts[0]["path"]).exists()
    assert Path(checkouts[1]["path"]).is_dir()

    final = tower.apply_teardown(preview["digest"])
    assert final["remaining"] == 0
    assert {entry["state"] for entry in final["outcomes"]} == {"retired"}
    assert all(not Path(entry["path"]).exists() for entry in checkouts)


def test_installed_avui_inspects_tower_during_an_approval_and_retires_from_its_preview(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = repo(tmp_path / "checkout")
    checkout = tmp_path / "assignment with spaces"
    source = workspace / "quote.py"
    source.write_text(fixture.ORIGINAL)

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "tower-edit", *fixture.tool_steps("wairu")[1]
            assert fixture.native_feedback(body["messages"], "tower-edit")[1][2] is False
            return "TOWER-MAIN-TURN-DONE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        tower = Tower(Worktrees(journal, workspace))
        command = [
            str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
            "--model", fixture.MODEL, "--session", "owner", "--record-turns", "--tui-backend", "avui",
        ]
        with Peer(command, env, workspace, 65, tmp_path / "tower.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tower on\r")
            peer.terminal(b"Base main")
            peer.send(f'/tower assign "{checkout}" --owns left.txt\r'.encode())
            peer.terminal(b"Owns left.txt")
            [assignment] = tower.status()["assignments"]
            assert checkout.is_dir() and not model.requests
            peer.send(b"Apply the fixture edit to quote.py.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/tower status\r")
            peer.terminal(f"Assignment {assignment['assignment']}".encode())
            peer.send(b"/tower teardown\r")
            peer.terminal(f"Eligible {assignment['assignment']}".encode())
            digest = tower.preview_teardown()["digest"]
            peer.terminal(digest.encode())
            assert checkout.is_dir() and source.read_text() == fixture.ORIGINAL and len(model.requests) == 1
            peer.send(b"/allow 1\r")
            peer.terminal(b"TOWER-MAIN-TURN-DONE")
            peer.terminal(b"turn 1")
            peer.send(f"/tower teardown --apply {digest}\r".encode())
            peer.terminal(f"Retired {assignment['assignment']}".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not model.failures and len(model.requests) == 2
    assert source.read_text() == fixture.EXPECTED and not checkout.exists()


def test_tower_launch_rechecks_the_mode_revision_and_current_base(tmp_path, monkeypatch):
    from wairu.sessions.tower_missions import preview_launch, require_launch_admission

    workspace = repo(tmp_path / "checkout")
    monkeypatch.chdir(workspace)
    journal = SessionJournal(tmp_path / "journal")
    worktrees = Worktrees(journal, workspace)
    tower = Tower(worktrees)
    tower.set_mode(True)
    checkout = tower.assign(tmp_path / "assigned", ["left.txt"])
    budget = BudgetLedger(journal, str(workspace)).create(100_000, 320)
    path = tmp_path / "missions.json"
    manifest = {"budget": budget, "missions": [{
        "id": "fix", "objective": "Fix left.txt", "assignment": checkout["assignment"],
        "route": "openrouter:thinkingmachines/inkling-2-mini",
    }]}
    path.write_text(json.dumps(manifest))
    submission = preview_launch(tower, path)
    path.write_text(json.dumps({**manifest, "peer_messages": False}))
    assert preview_launch(tower, path) == submission
    path.write_text(json.dumps({**manifest, "peer_messages": True}))
    enabled = preview_launch(tower, path)
    assert enabled.tower_plan["peer_messages"] is True and enabled.sha256 != submission.sha256
    path.write_text(json.dumps({**manifest, "peer_messages": 1}))
    with pytest.raises(ValueError, match="a JSON boolean"):
        preview_launch(tower, path)
    path.write_text(json.dumps(manifest))
    with journal.transaction(write=True) as db:
        require_launch_admission(db, submission.batch, submission.record())
    tower.set_mode(False)
    tower.set_mode(True)
    with pytest.raises(ValueError, match="Tower changed"), journal.transaction(write=True) as db:
        require_launch_admission(db, submission.batch, submission.record())
    git(workspace, "commit", "--allow-empty", "-qm", "advance the base")
    with pytest.raises(ValueError, match="current Tower base"):
        preview_launch(tower, path)


def test_installed_tower_reviews_a_completed_writer_and_recovers_its_running_sibling(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.tower_landing import preview_landing
    from wairu.sessions.tower_missions import batch_status, preview_launch
    from wairu.sessions.tower_rebase import preview_rebase
    from wairu.sessions.tower_reviewed_landing import HANDOFF_REVIEW
    from wairu.sessions.tower_reviews import admit_review, preview_review
    from wairu.sessions.tower_timeline import inspect_tower_timeline
    from wairu.sessions.worktree_handoffs import WorktreeHandoffs

    workspace = repo(tmp_path / "checkout")
    manifest = workspace / "missions.json"
    config = tmp_path / "wairu.toml"
    original = {name: (workspace / f"{name}.txt").read_text() for name in ("left", "right")}
    checked = tmp_path / "verifier-invocations"
    argv = [sys.executable, "-c", "import sys; from pathlib import Path; "
            "assert Path('left.txt').read_text() == 'Mission left updated this file.\\n'; "
            "open(sys.argv[1], 'a').write('checked\\n')", str(checked)]
    (workspace / "checks.toml").write_text(
        f'version=1\n[[checks]]\nname="candidate"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n'
    )

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.right_held, self.release = Event(), Event()
            self.counts = {"left": 0, "right": 0, "chat": 0, "review": 0}
            self.right_delivery = []

        def answer(self, body):
            messages = body["messages"]
            users = "\n".join(row["content"] for row in messages if row["role"] == "user")
            if users.startswith("{") and (evidence := json.loads(users).get("review_evidence")):
                assert evidence["paths"] == ["left.txt"] and "+Mission left updated this file." in evidence["diff"]
                assert not body.get("tools") and evidence["verifications"][0]["state"] == "passed"
                self.counts["review"] += 1
                return json.dumps({"choice": "approve", "rationale": "Scoped edit.",
                                   "strongest_objection": "Check other callers.", "verification": "Test passed."})
            which = next((key for key in ("left", "right") if f"Mission {key}\n" in users), None)
            if which is None:
                assert "Can I use the main chat now?" in users
                self.counts["chat"] += 1
                return "TOWER-CHAT-AVAILABLE"
            self.counts[which] += 1
            route = "/secondary/v1/chat/completions" if which == "right" else "/v1/chat/completions"
            assert self.requests[-1]["path"] == route
            tools = {tool["function"]["name"] for tool in body["tools"]}
            required = {"glob", "grep", "read_file_lines", "patch_file", "tower_finding", "tower_findings_inbox"}
            assert required <= tools <= required | {"edit_file", "patch_files"}
            if not (feedback := fixture.native_feedback(messages, which)):
                edit = (which, "patch_file", {"path": f"{which}.txt", "old_string": original[which],
                                              "new_string": f"Mission {which} updated this file.\n"})
                if which == "left":
                    return [edit, ("outside", "patch_file", {"path": "right.txt", "old_string": original["right"],
                                                             "new_string": "Outside owned paths"})]
                return edit
            effect = json.loads(feedback[-1][1])
            assert Path(effect["path"]).name == f"{which}.txt" and effect["replaced"] == 1
            if which == "left":
                assert "denied" in fixture.native_feedback(messages, "outside")[-1][1].lower()
            else:
                self.right_delivery.append(feedback[-1][1])
                if len(self.right_delivery) == 1:
                    def hold():
                        self.right_held.set()
                        self.release.wait(90)
                        return None
                    return hold
            return f"Completed {which}. GOAL_COMPLETE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        config.write_text(config.read_text() + (
            f'\n[providers.secondary]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
            f'base_url="{endpoint}/secondary/v1"\ndefault_model="{fixture.MODEL}"\nthinking="disabled"\n'
            '\n[wairu.council.presets.release]\nrevision=1\n'
            'seats=["primary=deepseek/deepseek-flash","second=deepseek/deepseek-chat"]\n'
        ))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, workspace))
        tower.set_mode(True)
        budget = BudgetLedger(journal, str(workspace)).create(1_000_000_000, 320)
        command = [str(entry), "--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--session", "owner", "--record-turns", "--tui-backend", "avui"]
        monkeypatch.chdir(workspace)
        left_path = tmp_path / "left"
        with Peer(command, env, workspace, 130, tmp_path / "launch.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(("/tower assign ../left --owns left.txt --verifier-profile checks.toml "
                       f"--reviewer-preset release --review-budget {budget}\r").encode())
            peer.terminal(b"Owns left.txt")
            [left] = tower.status()["assignments"]
            assert left["reviewer_profile"]["preset"]["name"] == "release"
            assignments = {"left": left, "right": tower.assign(tmp_path / "right", ["right.txt"])}
            specification = {"budget": budget, "missions": [
                {"id": name, "assignment": row["assignment"], "objective": f"Edit only {name}.txt",
                 "route": f"{'deepseek' if name == 'left' else 'secondary'}:{fixture.MODEL}"}
                for name, row in assignments.items()
            ]}
            manifest.write_text(json.dumps(specification))
            submission = preview_launch(tower, manifest)
            apply = f"/tower launch missions.json --apply {submission.sha256}\r".encode()
            peer.send(b"/tower launch missions.json\r")
            peer.terminal(submission.sha256.encode())
            assert not model.requests
            stale = {**specification, "missions": [{**specification["missions"][0], "objective": "Changed"},
                                               specification["missions"][1]]}
            manifest.write_text(json.dumps(stale))
            peer.send(apply)
            peer.terminal(b"Tower launch preview changed")
            assert not model.requests and journal.streams(str(workspace), "swarm") == []
            manifest.write_text(json.dumps(specification))
            try:
                peer.send(apply)
                peer.terminal(f"Starting Tower batch {submission.batch}".encode())
                assert model.right_held.wait(30), (model.counts, model.failures)
                deadline = time.monotonic() + 12
                while batch_status(tower, submission.batch)[1]["members"][0]["state"] != "completed":
                    assert time.monotonic() < deadline, model.failures
                    time.sleep(0.04)
                peer.send(b"Can I use the main chat now?\r")
                peer.terminal(b"TOWER-CHAT-AVAILABLE")
                peer.terminal(b"turn 1")
                peer.send(f"/tower batch {submission.batch}\r".encode())
                peer.terminal("2. right · started".encode())
                peer.send(f"/tower stop {submission.batch} 2 2\r".encode())
                peer.terminal(b"Stale generation 2.")

                review = f"/tower review {submission.batch} 1"
                peer.send(f"{review}\r".encode())
                peer.terminal(b"assignment is not a clean checkout")
                left_edit = left_path / "left.txt"
                left_edit.write_text("changed after the worker settled\n")
                git(left_path, "add", "left.txt")
                git(left_path, "commit", "-qm", "different bytes")
                peer.send(f"{review}\r".encode())
                peer.terminal(b"differs from the submitted files")
                left_edit.write_text("Mission left updated this file.\n")
                git(left_path, "add", "left.txt")
                git(left_path, "commit", "--amend", "-qm", "verified worker candidate")
                _, digest = preview_review(tower, submission.batch, 1)
                peer.send(f"{review}\r".encode())
                peer.terminal(digest.encode())
                assert not checked.exists() and not model.counts["review"]

                git(left_path, "commit", "--allow-empty", "-qm", "new revision with the same bytes")
                with pytest.raises(ValueError, match="Tower review preview changed"):
                    admit_review(tower, submission.batch, 1, digest)
                _, digest = preview_review(tower, submission.batch, 1)

                append = journal.append_in_transaction

                def interrupt_tower_link(db, **event):
                    if event["kind"] == "tower.reviewed_candidate":
                        raise RuntimeError("interrupted before Tower link")
                    return append(db, **event)

                with monkeypatch.context() as cut:
                    cut.setattr(journal, "append_in_transaction", interrupt_tower_link)
                    with pytest.raises(RuntimeError, match="interrupted"):
                        admit_review(tower, submission.batch, 1, digest)
                assert WorktreeHandoffs(tower.worktrees).list() == []

                review_apply = f"{review} --apply {digest}\r".encode()
                peer.send(review_apply)
                peer.terminal(b"candidate \xc2\xb7 passed")
                [handoff] = WorktreeHandoffs(tower.worktrees).list()
                assert handoff["state"] == "reviewed" and handoff["council"]["recommendation"] == "approve"
                assert checked.read_text() == "checked\n" and model.counts["review"] == 2
                assert batch_status(tower, submission.batch)[1]["members"][1]["state"] == "started"
                assignment = assignments["left"]["assignment"]
                before = git(left_path, "rev-parse", "HEAD")
                (workspace / "release-note.txt").write_text("Another change landed while the worker ran.\n")
                git(workspace, "add", "release-note.txt")
                git(workspace, "commit", "-qm", "advance the target while preserving mission scope")
                onto = git(workspace, "rev-parse", "HEAD")
                with pytest.raises(ValueError, match="no settled swarm result"):
                    preview_rebase(tower, assignments["right"]["assignment"])
                with pytest.raises(ValueError, match="current target"):
                    preview_review(tower, submission.batch, 1)
                rebase, pending = preview_rebase(tower, assignment)
                assert not pending and rebase["head"] == before
                assert rebase["writer"] == {"batch": submission.batch, "member": 1, "generation": 1}
                assert rebase["source"]["checkpoint"]["head"] == handoff["base"]
                peer.send(f"/tower rebase {assignment}\r".encode())
                peer.terminal(b"Tower rebase preview")
                peer.send(f"/tower rebase {assignment} --apply {contract_digest(rebase)}\r".encode())
                peer.terminal(b"Original commit retained")
                after = git(left_path, "rev-parse", "HEAD")
                assert after != before and git(left_path, "merge-base", after, onto) == onto

                proposal, digest = preview_review(tower, submission.batch, 1)
                assert proposal["rebase"]["before"] == before and proposal["pins"]["head"] == after
                peer.send(f"{review}\r".encode())
                peer.terminal(digest.encode())
                peer.send(f"{review} --apply {digest}\r".encode())
                peer.terminal(b"candidate \xc2\xb7 passed")
                [rebased_handoff] = [row for row in WorktreeHandoffs(tower.worktrees).list() if row["head"] == after]
                directly, _ = preview_landing(tower, assignment, HANDOFF_REVIEW)
                assert directly["handoff"]["id"] == rebased_handoff["id"] and (directly["base"], directly["head"]) == (onto, after)
                checks = tuple(check["seq"] for check in rebased_handoff["verification"]["checks"])
                verdict = tower.worktrees.review(assignment, onto, after, "operator", "approve", [], checks,
                                                 rebased_handoff["council"]["id"])
                publication = tower.worktrees.prepare(assignment, verdict["seq"])
                _, landing = preview_landing(tower, assignment, verdict["seq"])
                peer.send(f"/tower land {assignment} {verdict['seq']} --apply {landing}\r".encode())
                peer.terminal(b"Integrated")
                assert git(workspace, "rev-parse", "HEAD") == after
                assert batch_status(tower, submission.batch)[1]["members"][1]["state"] == "started"
                peer.send(f"/tower timeline {submission.batch} 1\r".encode())
                peer.terminal("timeline · member 1".encode())
                peer.terminal(b"Mission admitted")
                peer.kill()
            finally:
                model.release.set()

        with Peer(command, env, workspace, 75, tmp_path / "resume.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower resume {submission.batch} --generation 1 --member 2 --retry-unknown\r".encode())
            peer.terminal("completed · generation 2".encode())
            peer.send(apply)
            peer.terminal("completed · generation 2".encode())
            peer.send(review_apply)
            peer.terminal(b"candidate \xc2\xb7 passed")
            peer.kill()

    plan, state = batch_status(tower, submission.batch)
    assert plan == submission.tower_plan and [row["state"] for row in state["members"]] == ["completed", "completed"]
    attached = Tower(Worktrees(journal, Path(assignments["right"]["path"])))
    assert batch_status(attached, submission.batch)[1] == state
    timeline = inspect_tower_timeline(attached, submission.batch, 1)
    rows = timeline["tower_events"]
    assert {row["member"] for row in rows} == {1}
    assert [row["at"] for row in rows] == sorted(row["at"] for row in rows)
    last = {row["kind"]: row for row in rows}
    assert last["tower.rebase_settled"]["head"] == after
    assert last["tower.reviewed_candidate"]["rebased_from"] == before
    assert last["tower.reviewed_candidate"]["worker_result"] == last["tower.rebase_settled"]["worker_result"]
    assert last["handoff.verified"]["checks"][0]["state"] == "passed"
    assert last["handoff.reviewed"]["recommendation"] == "approve"
    assert last["worktree.prepared"]["review_seq"] == last["tower.land_settled"]["review"] == verdict["seq"]
    assert last["tower.land_settled"]["head"] == after
    assert timeline["worker_events"] and "Mission left updated this file." not in json.dumps(timeline)
    result = subprocess.run([str(entry), "swarm", "timeline", submission.batch, "--member", "1"],
                            env=env, cwd=workspace, check=True, capture_output=True, timeout=30)
    assert json.loads(result.stdout) == timeline
    foreign = Tower(Worktrees(journal, repo(tmp_path / "foreign")))
    with pytest.raises(ValueError, match="Unknown Tower batch in this repository"):
        inspect_tower_timeline(foreign, submission.batch, 1)
    handoffs = WorktreeHandoffs(tower.worktrees).list()
    assert len(handoffs) == 2 and handoff in handoffs
    assert checked.read_text() == "checked\nchecked\n"
    [handoff] = [item for item in handoffs if item["head"] == after and item["base"] == onto]
    assert handoff["state"] == "reviewed" and handoff["council"]["recommendation"] == "approve"
    assert model.counts == {"left": 2, "right": 3, "chat": 1, "review": 4} and not model.failures
    assert model.right_delivery[0] == model.right_delivery[1]
    assert git(workspace, "rev-parse", publication["branch"]) == handoff["head"]
    assert git(workspace, "rev-parse", "HEAD") == handoff["head"]
    for name, row in assignments.items():
        sibling = "left" if name == "right" else "right"
        expected = "Mission left updated this file.\n" if name == "left" else original[name]
        assert (workspace / f"{name}.txt").read_text() == expected
        assert (Path(row["path"]) / f"{name}.txt").read_text() == f"Mission {name} updated this file.\n"
        assert (Path(row["path"]) / f"{sibling}.txt").read_text() == original[sibling]
