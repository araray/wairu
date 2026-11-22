"""Exercise private writable swarm assignments through the native AVUI parent."""

import json
import signal
import sys
import threading
from pathlib import Path

import pytest

import wairu

PROMPT = "Run two independent fixes using the granted worktrees."
FINAL = "WORKTREE_SWARM_COMPLETE"
HOST = """
import asyncio
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def add(self, kind, key, **body):
    if (os.getenv("CUT_WRITER_RESULT") and kind == "tool.result"
        and self.worker.member == 2 and body["result"]["tool_name"] == "patch_file"):
        while True:
            events = self.worker.journal.replay(self.worker.workspace, "swarm", self.worker.batch)
            if any(e["kind"] == "member.result" and e["body"]["ordinal"] == 1 for e in events):
                os.killpg(os.getpid(), signal.SIGKILL)
            await asyncio.sleep(0.02)
    await original(self, kind, key, **body)

RecordedWorkerTurn.add = add
main()
"""


@pytest.mark.parametrize("guarded", [False, True], ids=["buffered", "guarded"])
def test_writable_swarm_recovers_edit_in_its_original_assignment(tmp_path, monkeypatch, guarded):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    origin = tmp_path / "origin"
    origin.mkdir()
    items = ("left.txt", "right.txt")
    for item in items:
        (origin / item).write_text(f"committed {item}\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    (origin / "left.txt").write_text("owner staged\n")
    fixture.git(origin, "add", "left.txt")
    (origin / "keep.txt").write_text("owner untracked\n")
    before = fixture.snapshot(origin), fixture.git_state(origin)
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    timeout = 45

    class Script:
        lock = threading.Lock()
        requests = []
        failures = []
        assignments = []
        steps = {item: [] for item in items}
        council_packets = []

        def answer(self, body):
            messages = body["messages"]
            users = "\n".join(msg["content"] for msg in messages if msg["role"] == "user")
            names = {tool["function"]["name"] for tool in body.get("tools") or []}
            if users.startswith("{"):
                brief = json.loads(users)
                if (packet := brief.get("review_evidence")):
                    assert packet["schema"] == "wairu.worktree.review.v1"
                    assert brief["options"] == ["approve", "changes-requested"] and "previous_round" not in brief
                    assert not names and "quoted code" in messages[0]["content"]
                    assert "+worker left.txt" in packet["diff"]
                    assert "worker right.txt" not in users and "owner staged" not in users
                    assert "PRIVATE_VERIFIER_MARKER" not in users and packet["paths"] == ["left.txt"]
                    assert [receipt["state"] for receipt in packet["verifications"]] == ["passed"]
                    if guarded:
                        assert packet["verifications"][0]["check"] == "left-only"
                        assert len(packet["verification_round"]) == 32 and len(packet["profile_sha256"]) == 64
                    self.council_packets.append(packet)
                    choice = "changes-requested" if guarded and body["model"] == "deepseek-chat" else "approve"
                    return json.dumps({
                        "choice": choice, "rationale": "The candidate edits the assigned line.",
                        "strongest_objection": "The fixture does not test other callers.",
                        "verification": "Run the wider test suite before integration.",
                    })
            if fixture.TITLE in users:
                return "Worktree assignments"
            if PROMPT in users:
                pair = fixture.native_feedback(messages, "delegate-writers")
                if pair:
                    raw = json.loads(pair[-1][1])
                    assert all(member["ok"] for member in raw["members"])
                    return FINAL
                assert "agent_swarm" in names
                return "delegate-writers", "agent_swarm", {
                    "description": "Fix two independent files", "prompt_template": "Fix managed item {{item}}.",
                    "items": list(items), "member_worktrees": self.assignments,
                }
            item, = [item for item in items if f"Fix managed item {item}." in users]
            steps = self.steps[item]
            steps.append(len(steps))
            assert names == {"read_file_lines", "patch_file", "edit_file"}
            if len(steps) == 1:
                return f"read-{item}", "read_file_lines", {"path": item}
            if len(steps) == 2:
                result = fixture.native_feedback(messages, f"read-{item}")
                assert f"committed {item}" in result[-1][1] and "owner staged" not in result[-1][1]
                edit = (f"patch-{item}", "patch_file", {
                    "path": item, "old_string": f"committed {item}", "new_string": f"worker {item}",
                })
                if item == "right.txt":
                    return edit
                return [edit, ("reject-sibling", "patch_file", {
                    "path": "right.txt", "old_string": "", "new_string": "outside the assignment",
                }), ("reject-git", "patch_file", {
                    "path": ".git", "old_string": "", "new_string": "change metadata",
                }), ("reject-origin", "patch_file", {
                    "path": str(origin / "left.txt"), "old_string": "", "new_string": "change owner",
                })]
            assert len(steps) == 3
            received = fixture.native_feedback(messages, f"patch-{item}")[-1][1]
            assert item in received
            if item == "right.txt":
                assert "post_image_observed" in received
            else:
                for rejected in ("reject-sibling", "reject-git", "reject-origin"):
                    assert "denied" in fixture.native_feedback(messages, rejected)[-1][1].lower()
            return f"Fixed {item}. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as base_url:
        env, _ = fixture.configure("wairu", tmp_path, base_url)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        launch = [*config, "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL]

        def cli(*args):
            code, expired, output, error = fixture.invoke(host, [*config, *args], env, origin, timeout)
            assert not expired and code == 0, (output + error).decode(errors="replace")
            return json.loads(output)

        def refused(*args, reason):
            code, expired, output, error = fixture.invoke(host, [*config, *args], env, origin, timeout)
            detail = " ".join((output + error).decode(errors="replace").replace("│", " ").split())
            assert not expired and code != 0 and reason in detail, detail

        worktrees = [tmp_path / "left assignment", tmp_path / "right assignment"]
        verifier = [sys.executable, "-c",
                    "from pathlib import Path; assert Path('left.txt').read_text().strip() == 'worker left.txt'; "
                    "assert Path('right.txt').read_text().strip() == 'committed right.txt'; print('PRIVATE_VERIFIER_MARKER')"]
        profile = tmp_path / "verifier.toml"
        profile.write_text(
            f'version = 1\n[[checks]]\nname = "left-only"\nargv = {json.dumps(verifier)}\ntimeout_seconds = 10\n',
        )
        created = [
            cli("worktree", "create", str(path), "--target", "main", "--owns", name,
                *(["--verifier-profile", str(profile)] if guarded and name == "left.txt" else ["--require-verification"]))
            for path, name in zip(worktrees, items, strict=True)
        ]
        script.assignments = [entry["assignment"] for entry in created]
        grant = "/swarm on " + " ".join("--worktree " + aid for aid in script.assignments)
        budget = None
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
            grant += f" --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}"
        with Peer([str(host), *launch, "--record-turns", "--session", "owner"],
                  {**env, "CUT_WRITER_RESULT": "1"}, origin, timeout, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send(PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            assert peer.process.wait(timeout=timeout) == -signal.SIGKILL

        [turn] = cli("turn", "list")
        [batch] = cli("swarm", "list")
        batch_id = batch["id"]
        inspection = cli("swarm", "status", batch_id)
        assert [m["state"] for m in inspection["members"]] == ["completed", "started"]
        assert [m["worktree"]["assignment"] for m in inspection["members"]] == script.assignments
        assert (worktrees[1] / "right.txt").read_text() == "worker right.txt\n"
        count = len(script.requests)
        recovery = f"/swarm recover {batch_id} --generation 1 --member 2 --retry-unknown\r".encode()
        with Peer([str(host), *launch, "--resume-turn", turn["id"]],
                  env, origin, timeout, tmp_path / "reopened.log") as peer:
            peer.terminal(b"swarm_pending")
            fixture.git(worktrees[1], "switch", "--detach")
            peer.send(recovery)
            peer.terminal(b"registered checkout or base")
            assert len(script.requests) == count
            fixture.git(worktrees[1], "switch", created[1]["branch"].removeprefix("refs/heads/"))
            peer.send(recovery)
            peer.terminal(FINAL.encode())

        assert not script.failures
        assert len(script.requests) == count + 2
        assert script.steps == {"left.txt": [0, 1, 2], "right.txt": [0, 1, 2]}
        roster = cli("swarm", "status", batch_id)
        assert roster["generation"] == 2
        assert roster["members"][0]["result"] == inspection["members"][0]["result"]
        assert [m["state"] for m in roster["members"]] == ["completed", "completed"]
        assert cli("turn", "show", turn["id"])["closed"]
        if budget:
            ledger = cli("budget", "show", budget, "--attempts")
            assert ledger["held"] == 0 and ledger["settled"] > 0
            assert len(ledger["attempts"]) == 6
            assert {attempt["state"] for attempt in ledger["attempts"]} == {"settled"}
            assert sum("/generation/2/member/2" in attempt["owner"] for attempt in ledger["attempts"]) == 1
        assert (fixture.snapshot(origin), fixture.git_state(origin)) == before
        assert (worktrees[0] / "left.txt").read_text() == "worker left.txt\n"
        assert (worktrees[0] / "right.txt").read_text() == "committed right.txt\n"
        assert (worktrees[1] / "left.txt").read_text() == "committed left.txt\n"
        assert (worktrees[1] / "right.txt").read_text() == "worker right.txt\n"
        fixture.git(worktrees[0], "add", "left.txt")
        fixture.git(worktrees[0], "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "reviewed left")
        head = fixture.git(worktrees[0], "rev-parse", "HEAD").strip()
        verification_round = None
        if guarded:
            profile.unlink()
            verification_round = cli(
                "worktree", "verify-profile", script.assignments[0], "--base", created[0]["base"], "--head", head,
            )
            [verification] = verification_round["checks"]
            assert cli("swarm", "status", batch_id)["members"][0]["worktree"]["verification_round"] == verification_round
        else:
            verification = cli(
                "worktree", "verify", script.assignments[0], "--base", created[0]["base"], "--head", head, "--", *verifier,
            )
        assert verification["state"] == "passed"
        council = cli(
            "council", "run", "--worktree", script.assignments[0], "--base", created[0]["base"], "--head", head,
            *([] if guarded else ["--verification", str(verification["seq"])]), "--seat", f"primary=deepseek/{fixture.MODEL}",
            "--seat", "second=deepseek/deepseek-chat",
            *(["--budget", budget, "--guarded-stream"] if guarded else []),
        )
        assert len(script.council_packets) == 2 and script.council_packets[0] == script.council_packets[1]
        assert council["review_evidence"]["head"] == head
        assert council["recommendation"] == (None if guarded else "approve")
        if guarded:
            after_review = cli("budget", "show", budget, "--attempts")
            review_charges = [
                row for row in after_review["attempts"] if row["owner"].startswith(f"council/{council['council_id']}/")
            ]
            assert len(after_review["attempts"]) == 8 and len(review_charges) == 2
            assert {row["state"] for row in review_charges} == {"settled"} and after_review["held"] == 0
        assert cli("council", "show", council["council_id"]) == council
        assert cli("worktree", "show", script.assignments[0])["reviews"] == []
        review_args = (
            "worktree", "review", script.assignments[0], "--base", created[0]["base"], "--head", head,
            "--reviewer", "fixture observer", "--decision", "approve", "--verification", str(verification["seq"]),
            "--council", council["council_id"],
        )
        if guarded:
            refused(*review_args, reason="The council was unresolved")
            refused(*review_args, "--council-seat", "second", reason="does not match the requested decision")
        reviewed = cli(*review_args, *(["--council-seat", "primary"] if guarded else []))
        assert reviewed["council"]["evidence_sha256"] == council["review_evidence"]["sha256"]
        assert {row["seat"] for row in reviewed["council"]["voters"]} == ({"primary"} if guarded else {"primary", "second"})
        published = cli("worktree", "prepare", script.assignments[0], "--review", str(reviewed["seq"]))
        assert published["council"] == reviewed["council"]
        projected = cli("swarm", "status", batch_id)["members"][0]["worktree"]["review"]
        assert projected == {"seq": reviewed["seq"], "decision": "approve", "base": created[0]["base"],
                             "head": head, "published_branch": published["branch"], "verifications": [verification["seq"]],
                             "council": reviewed["council"],
                             **({"verification_round": verification_round["round"]} if verification_round else {})}
        with Peer([str(host), *config, "swarm", "attach", batch_id], env, origin, timeout,
                  tmp_path / "inspector.log") as peer:
            peer.terminal(b"Enter Details")
            peer.send(b"\x1bOB")
            if verification_round:
                peer.terminal(b"Verifier round")
                peer.terminal(verification_round["round"][:8].encode())
                peer.terminal(b"left-only")
            peer.terminal(f"Review #{reviewed['seq']}".encode())
            if not verification_round:
                peer.terminal(f"Verifier receipts #{verification['seq']}".encode())
            peer.terminal(b"Prepared branch")
            peer.terminal(b"Council advice")
        if not guarded:
            (worktrees[0] / "left.txt").write_text("candidate after council\n")
            fixture.git(worktrees[0], "add", "left.txt")
            fixture.git(worktrees[0], "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qm", "new candidate")
            changed = fixture.git(worktrees[0], "rev-parse", "HEAD").strip()
            fresh = cli(
                "worktree", "verify", script.assignments[0], "--base", created[0]["base"], "--head", changed,
                "--", sys.executable, "-c", "assert open('left.txt').read().strip() == 'candidate after council'",
            )
            refused(
                "worktree", "review", script.assignments[0], "--base", created[0]["base"], "--head", changed,
                "--reviewer", "fixture observer", "--decision", "approve", "--verification", str(fresh["seq"]),
                "--council", council["council_id"], reason="council did not review this exact worktree evidence",
            )
            assert len(script.council_packets) == 2
