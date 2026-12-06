"""The elected task claim and its native feedback survive a coordinator kill."""

import fcntl
import json
import shlex
import socket
import struct
import sys
import termios
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import pytest

import wairu
from tests.integration.test_companion_socket import local_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_tasks import read_board

FAULT_HOST = """
import asyncio
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions import tool_dispatch

record_call = tool_dispatch.record_board_call

async def hold_after_claim(turn, step, call, definition):
    receipt = await record_call(turn, step, call, definition)
    if call['id'].startswith('claim-'):
        Path('claim-committed').touch()
        await asyncio.Event().wait()
    return receipt

tool_dispatch.record_board_call = hold_after_claim
main()
"""


def test_shared_task_claim_survives_parent_process_loss(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    journal = SessionJournal(tmp_path / "home" / ".local/share/wairu/journal")
    prompt = "Run the board assignment review."
    workers_reached_claim = threading.Barrier(2)
    rejected = []
    adopted = []

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            names = {row["function"]["name"] for row in body.get("tools", ())}
            if fixture.TITLE in json.dumps(messages) and not names:
                return "Task Board Fixture"
            if "agent_swarm" in names:
                if fixture.native_feedback(messages, "delegate-board"):
                    return "The swarm submitted its report."
                return "delegate-board", "agent_swarm", {
                    "description": "Review the board", "prompt_template": "Board member {{item}}",
                    "items": ["alpha", "beta"],
                }
            if fixture.native_feedback(messages, "delegate-board"):
                return "The swarm submitted its report."
            [member] = [name for name in ("alpha", "beta") if f"Board member {name}" in json.dumps(messages)]

            def reply(call):
                exchange = fixture.native_feedback(messages, call)
                return exchange[-1][1] if len(exchange) == 2 else None

            if (claim_offer := reply("claim-offer")) is not None:
                claimed = json.loads(claim_offer)["task"]
                original = json.loads(reply(f"claim-{member}"))["task"]
                assert "offer" not in claimed and claimed["owner"]["generation"] == 2
                assert claimed["owner"]["worker_id"] == original["owner"]["worker_id"]
                adopted.append(member)
                return "Exact report submitted. GOAL_COMPLETE"
            if not {"team_task_list", "team_task_update"} <= names:
                raise ValueError("Expected task board tools in the enrolled worker")
            if (listing := reply(f"list-{member}")) is None:
                return f"list-{member}", "team_task_list", {}
            pending, blocked = json.loads(listing)["tasks"]
            assert pending["id"] == "research" and pending["ready"] and pending["revision"] == 1
            assert not blocked["ready"] and blocked["blocked_by"] == ["research"]
            if (claim := reply(f"claim-{member}")) is None:
                def simultaneous():
                    workers_reached_claim.wait(timeout=30)
                    return f"claim-{member}", "team_task_update", {
                        "id": "research", "expected_revision": 1, "action": "claim",
                    }

                return simultaneous
            if "Read it and retry" in claim:
                rejected.append(member)
                return "The other worker owns the claim. GOAL_COMPLETE"
            pinned = json.loads(claim)["task"]
            assert pinned["owner"]["generation"] == 1 and pinned["revision"] == 2
            if (stale := reply("old-claim-submit")) is None:
                return "old-claim-submit", "team_task_update", {
                    "id": "research", "expected_revision": 2, "action": "submit", "report": "Old generation",
                }
            assert "different worker position" in stale
            if (takeover := reply("adopt-claim")) is None:
                return "adopt-claim", "team_task_update", {"id": "research", "expected_revision": 2, "action": "adopt"}
            fresh = json.loads(takeover)["task"]
            assert fresh["revision"] == 3 and fresh["owner"]["generation"] == 2
            assert fresh["owner"]["worker_id"] == pinned["owner"]["worker_id"]
            if (submit := reply("submit-claim")) is None:
                return "submit-claim", "team_task_update", {
                    "id": "research", "expected_revision": 3, "action": "submit", "report": "Reviewed both paths.",
                }
            assert json.loads(submit)["task"]["state"] == "submitted"
            return "claim-offer", "team_task_update", {
                "id": "follow-up", "expected_revision": 2, "action": "claim",
            }

    script = Script()
    with fixture.serve(script) as address:
        env, _ = fixture.configure("wairu", tmp_path, address)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        config = ["--config", str(tmp_path / "wairu.toml")]
        run_args = [*config, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                    "--model", fixture.MODEL]

        def cli(*flags, ok=True):
            result = run([entry, *config, *flags], env=env, cwd=workspace, capture_output=True, text=True, timeout=30)
            assert (result.returncode == 0) == ok, result.stderr
            return json.loads(result.stdout) if ok else result.stderr

        parent = "owner"
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "384")["budget_id"]
        board = cli("swarm", "board", "create", "--parent", parent)["id"]
        options = ("--parent", parent)
        cli("swarm", "board", "add", board, "research", "Review sources", "--description", "Collect evidence.", *options)
        cli("swarm", "board", "add", board, "ship", "Decide on the report", "--description", "Consider the finding.",
            "--depends", "research", *options)
        cycle = cli("swarm", "board", "update", board, "research", "1", "dependencies", "--depends", "ship", *options, ok=False)
        assert "dependency cycle" in cycle
        assert "Unknown task board" in cli("swarm", "board", "show", board, "--parent", "other", ok=False)

        command = [sys.executable, "-c", FAULT_HOST, *run_args, "--record-turns", "--session", parent]
        with Peer(command, env, workspace, 80, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            args = shlex.join(["/swarm", "on", "--guarded-stream", "--budget", budget,
                               "--route", f"deepseek/{fixture.MODEL}", "--board", board])
            peer.send(f"{args}\r".encode())
            peer.terminal(b"Local swarm on.")
            peer.send(prompt.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            deadline = time.monotonic() + 55
            while True:
                batches = journal.streams(str(workspace), "swarm")
                if batches and (workspace / "claim-committed").exists():
                    roster = read_swarm(journal, str(workspace), batches[0]["id"])
                    if any(row["state"] == "completed" for row in roster["members"]):
                        break
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            peer.kill()

        [turn] = cli("turn", "list")
        prior = read_board(journal, str(workspace), parent, board)
        owner = prior["tasks"][0]["owner"]
        assert owner["generation"] == 1 and prior["tasks"][0]["revision"] == 2
        assert len(rejected) == 1 and prior["tasks"][1]["state"] == "pending"
        cli("swarm", "board", "add", board, "follow-up", "Follow up", "--description", "Check the remaining issue.", *options)
        offered = cli("swarm", "board", "assign", board, "follow-up", "1", "--worker", owner["worker_id"], *options)
        assert offered["offer"] == {"worker_id": owner["worker_id"]} and not offered["ready"]
        with Peer([entry, *run_args, "--resume-turn", turn["id"]], env, workspace, 90, tmp_path / "recovery.log") as peer:
            peer.terminal(b"swarm_pending")
            peer.send(f"/swarm recover {owner['batch']} --generation 1 --member {owner['member']}\r".encode())
            peer.terminal(b"The swarm submitted its report.")
            peer.send(f"/swarm board {board}\r".encode())
            peer.terminal(b"Swarm tasks")
            peer.terminal(b"r4")
            peer.terminal(b"submitted")
            peer.send(b"l")
            peer.terminal(b"research history")
            peer.send(b"w")
            peer.terminal(b"Swarm timeline")
            peer.terminal(b"team_task_update")
            peer.send(b"\x1b")
            peer.terminal(b"research history")
            peer.send(b"\x1b")
            peer.terminal(b"Swarm tasks")
            peer.send(b"a")
            peer.terminal(b"Review research")
            peer.terminal(b"Reviewed both paths.")

            with ExitStack() as attach:
                transport = []
                environment = env
                if hasattr(socket, "SO_PEERCRED"):
                    directory = attach.enter_context(TemporaryDirectory(prefix="wairu-board-"))
                    path = Path(directory) / "host.sock"
                    host = attach.enter_context(local_host(workspace, tmp_path / "home", path, command=[entry, *config, "host"]))
                    deadline = time.monotonic() + 15
                    while not path.is_socket():
                        assert host.poll() is None and time.monotonic() < deadline
                        time.sleep(0.025)
                    transport = ["--socket", str(path)]
                    observed_home = tmp_path / "observer"
                    observed_home.mkdir()
                    environment = {**env, "HOME": str(observed_home)}
                other = attach.enter_context(Peer([entry, *config, "swarm", "board", "attach", board, *options, *transport],
                                                 environment, workspace, 35, tmp_path / "review.log"))
                fcntl.ioctl(other.output, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
                other.terminal(b"Swarm tasks")
                other.send(b"a")
                other.terminal(b"Review research")
                other.send(b"/accept Need no additional changes.\r")
                other.terminal(b"Decision recorded")
                other.send(b"\x1b")
                assert other.process.wait(timeout=10) == 0
                if transport:
                    assert not (Path(environment["HOME"]) / ".local/share/wairu/journal").exists()

            peer.send(b"/accept This offer is older.\r")
            markers = {b"Task changed", b"r1 ready"}
            markers.remove(peer.terminal(*markers))
            peer.terminal(*markers)
            peer.send(b"\x1b")
            peer.terminal(b"The swarm submitted its report.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        final = cli("swarm", "board", "show", board, *options)
        report, dependent, accepted_offer = final["tasks"]
        assert report["revision"] == 5 and report["state"] == "completed"
        assert report["submission"]["report"] == "Reviewed both paths." and dependent["ready"]
        assert report["decision"] == {"action": "accept", "reason": "Need no additional changes."}
        assert not script.failures, script.failures
        assert len(adopted) == 1
        assert report["owner"]["worker_id"] == owner["worker_id"] and report["owner"]["generation"] == 2
        assert accepted_offer["state"] == "claimed" and accepted_offer["owner"]["worker_id"] == owner["worker_id"]
        result = cli("swarm", "board", "update", board, "research", "3", "accept", "--reason", "Checked.", *options, ok=False)
        assert "revision 5" in result
        timeline = cli("swarm", "timeline", owner["batch"])
        assert timeline["batch_id"] == owner["batch"]
        history = cli("swarm", "board", "history", board, "--after", "3", *options)
        assert history["next_after"] == final["at"] == 10
        research = [event["task"] for event in history["events"] if event["task"]["id"] == "research"]
        assert [event["state"] for event in research] == ["claimed", "claimed", "submitted", "completed"]
        assert [event["last_worker_action"]["action"] for event in research[:3]] == ["claim", "adopt", "submit"]
        assert research[0]["owner"] == owner
        follow_up = [event["task"] for event in history["events"] if event["task"]["id"] == "follow-up"]
        assert [task["revision"] for task in follow_up] == [1, 2, 3] and follow_up[1]["offer"] == offered["offer"]
        cli("swarm", "board", "revoke", board, *options)
        frozen = cli("swarm", "board", "history", board, "--after", str(final["at"]), *options)
        assert frozen["revoked"] and [event["kind"] for event in frozen["events"]] == ["board.revoked"]


@pytest.mark.parametrize("checked_writer", [False, True])
def test_parent_tool_offers_pinned_spec_task_atomically(tmp_path, monkeypatch, checked_writer):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer
    from wairu.sessions.swarm_tasks import update_task
    from wairu.spec_board import import_spec_board
    from wairu.spec_swarm import SPEC_TASK_PREAMBLE
    from wairu.specflow import SpecSettings

    workspace = tmp_path / "project"
    spec = workspace / "specs/001-example"
    spec.mkdir(parents=True)
    (workspace / ".specify").mkdir()
    (workspace / ".specify/feature.json").write_text('{"feature_directory":"specs/001-example"}')
    (spec / "spec.md").write_text("# Example\nOriginal requirement.\nUnrelated requirement.\n")
    (spec / "tasks.md").write_text("- [ ] T001 Check the first requirement.\n- [ ] T002 Follow up.\n")
    parent = "spec-owner"
    assignment = None
    journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
    verified = []

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            tools = {row["function"]["name"]: row["function"]["parameters"] for row in body.get("tools", ())}

            def feedback(call):
                result = fixture.native_feedback(messages, call)
                return result[-1][1] if len(result) == 2 else None

            if fixture.TITLE in json.dumps(messages) and not tools:
                return "Pinned board fixture"
            if "agent_swarm" in tools:
                assert "board_tasks" in tools["agent_swarm"]["properties"]
                if feedback("fresh-swarm"):
                    return "The pinned task is submitted."
                if stale := feedback("stale-swarm"):
                    assert "selected task changed" in stale
                    call_id, list_id = "fresh-swarm", "list-new"
                else:
                    call_id, list_id = "stale-swarm", "list-old"
                if not (listing := feedback(list_id)):
                    return list_id, "team_task_board", {}
                ready, blocked = json.loads(listing)["tasks"]
                assert ready["ready"] and ready["spec_task"]["id"] == "T001"
                assert not blocked["ready"] and blocked["blocked_by"] == ["T001"]
                return call_id, "agent_swarm", {"description": "Review the selected board task",
                    "prompt_template": "{{item}}", "board_tasks": [{"id": ready["id"], "expected_revision": ready["revision"]}],
                    **({"member_worktrees": [assignment]} if checked_writer else {})}
            if submitted := feedback("submit"):
                assert json.loads(submitted)["task"]["state"] == "submitted"
                return "Checked the original requirement. GOAL_COMPLETE"
            assert "team_task_update" in tools
            if claimed := feedback("claim"):
                assert json.loads(claimed)["task"]["revision"] == 4
                if checked_writer:
                    if edit := feedback("writer-edit"):
                        assert json.loads(edit)["draft_check"]["state"] == "passed"
                    elif original := feedback("writer-read"):
                        return "writer-edit", "patch_file", {
                            "path": "example.txt", "old_string": "original", "new_string": "verified",
                            "expected_revision": json.loads(original)["revision"],
                        }
                    elif denied := feedback("premature-submission"):
                        assert "no passing result" in denied
                        return "writer-read", "read_file_lines", {"path": "example.txt", "offset": 1, "limit": 2}
                    else:
                        return "premature-submission", "team_task_update", {
                            "id": "T001", "expected_revision": 4, "action": "submit", "report": "Unverified draft.",
                        }
                return "submit", "team_task_update", {"id": "T001", "expected_revision": 4, "action": "submit",
                                                       "report": "Checked the original requirement."}
            if refused := feedback("other-task"):
                assert "limited to its offered task T001" in refused
                return "claim", "team_task_update", {"id": "T001", "expected_revision": 3, "action": "claim"}
            prompt = next(row["content"] for row in messages if row["role"] == "user")
            assert "Your offered board task is T001 at revision 3" in prompt
            assert "Send each team_task_update as a standalone tool call." in prompt
            assert "Unrelated requirement" not in prompt and "New checkout text" not in prompt
            task_data = prompt.split(SPEC_TASK_PREAMBLE, 1)[1]
            packet, end = json.JSONDecoder().raw_decode(task_data)
            assert packet["sources"][0]["lines"] == ["Original requirement."]
            if checked_writer:
                assert "Wairu runs the pinned draft check candidate" in task_data[end:]
            verified.append(packet["task"]["id"])
            return "other-task", "team_task_list", {"id": "T002"}

    with fixture.serve(script := Script()) as address:
        env, flags = fixture.configure("wairu", tmp_path, address)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        board = import_spec_board(journal, workspace, SpecSettings(), "speckit", None, parent, [],
                                  source=["T001=specs/001-example/spec.md:2-2"], depends=["T002=T001"])["board"]
        entry = Path(sys.executable).with_name("wairu")
        config = flags[:2]

        def cli(*args, expected=0):
            result = run([entry, *config, *args], cwd=workspace, env=env, capture_output=True, text=True, timeout=50)
            assert result.returncode == expected, (args, result.stdout, result.stderr)
            return json.loads(result.stdout) if not expected else result.stdout + result.stderr

        if checked_writer:
            (workspace / "example.txt").write_text("original\n")
            fixture.git(workspace, "init", "-q", "-b", "main")
            fixture.git(workspace, "config", "user.name", "fixture")
            fixture.git(workspace, "config", "user.email", "fixture@example.invalid")
            fixture.git(workspace, "add", ".")
            fixture.git(workspace, "commit", "-qm", "fixture")
            profile = tmp_path / "profile.toml"
            verify = "from pathlib import Path; assert Path('example.txt').read_text() == 'verified\\n'"
            profile.write_text(f'version=1\n[[checks]]\nname="candidate"\n'
                               f'argv={json.dumps([sys.executable, "-B", "-c", verify])}\ntimeout_seconds=10\n')
            assignment = cli("worktree", "create", str(tmp_path / "writer"), "--target", "main", "--owns", "example.txt",
                             "--require-verification", "--verifier-profile", str(profile))["assignment"]
        else:
            (spec / "spec.md").write_text("# Example\nNew checkout text.\nUnrelated requirement.\n")
        budget_id = cli("budget", "create", "--usd", "1", "--max-output-tokens", "384")["budget_id"]
        command = [entry, *config, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--record-turns", "--session", parent]
        with Peer(command, env, workspace, 120, tmp_path / "native-board.log") as peer:
            peer.terminal(b"Enter sends")
            grant = shlex.join(["/swarm", "on", "--guarded-stream", "--budget", budget_id,
                                "--route", f"deepseek/{fixture.MODEL}", "--board", board,
                                *(["--worktree", assignment, "--draft-check", f"{assignment}=candidate"]
                                  if checked_writer else [])])
            peer.send(f"{grant}\r".encode())
            peer.terminal(b"Local swarm on.")
            peer.send(b"Use the pinned board task to verify the requirement.\r")
            peer.terminal(b"/allow 1")
            update_task(journal, str(workspace), parent, board, "T001", 1, "dependencies", depends=[])
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            assert journal.streams(str(workspace), "swarm") == []
            peer.send(b"/allow 2\r")
            peer.terminal(b"The pinned task is submitted.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

    assert not script.failures and verified == ["T001"], script.failures
    [batch] = journal.streams(str(workspace), "swarm")
    roster = read_swarm(journal, str(workspace), batch["id"])
    assert roster["spec_board"]["tasks"][0]["revision"] == 2 and roster["state"] == "completed"
    [turn] = journal.streams(str(workspace), "coding")
    reviews = [row["body"]["review_arguments"] for row in journal.events(str(workspace), "coding", turn["id"])
               if row["kind"] == "approval.requested"]
    assert [row["board_tasks"][0]["expected_revision"] for row in reviews] == [1, 2]
    assert all("Original requirement." in row["assignments"][0] for row in reviews)
    [report, dependent] = read_board(journal, str(workspace), parent, board)["tasks"]
    assert report["state"] == "submitted" and report["revision"] == 5
    assert report["owner"]["worker_id"] == f"{batch['id']}/1" and dependent["blocked_by"] == ["T001"]
    if checked_writer:
        [member] = roster["members"]
        assert member["result"]["verified_draft"] == report["submission"]["worktree"]["draft_check"]
        assert all(review["draft_checks"][assignment]["check"] == "candidate" for review in reviews)
        selector = f"{batch['id']}/1@1"
        council = cli("council", "run", "--spec-draft", selector, "--seat", f"reader=deepseek:{fixture.MODEL}",
                      "--seat", f"checker=deepseek:{fixture.MODEL}", "--max-rounds", "1", "--preview-roster")
        assert council["evidence_preview"]["swarm"]["draft"]["board_submission"]["revision"] == 5
        board_args = (board, "T001", "5", "accept", "--parent", parent, "--reason", "Too early.")
        assert "verified landing" in cli("swarm", "board", "update", *board_args, expected=2)
        args = ("swarm", "commit", batch["id"], "1", "--generation", "1", "--json")
        preview = cli(*args)
        commit = cli(*args, "--apply", preview["sha256"])
        revision_args = ("--base", preview["source"]["checkpoint"]["head"], "--head", commit["head"])
        cli("worktree", "verify-profile", assignment, *revision_args)
        review = cli("worktree", "review", assignment, *revision_args, "--reviewer", "fixture", "--decision", "approve")
        land_args = ("worktree", "land", assignment, str(review["seq"]))
        landing = cli(*land_args)
        cli(*land_args, "--apply", landing["digest"])
        reconcile = ("spec", "reconcile", selector)
        plan = cli(*reconcile)
        settled = cli(*reconcile, "--apply", plan["sha256"])
        finish = ("spec", "board-complete", board, settled["sha256"], "--parent", parent, "--revision", "5")
        assert cli(*finish)["task"]["revision"] == 6
        assert cli(*finish)["reused"]
        assert read_board(journal, str(workspace), parent, board)["tasks"][1]["ready"]
        assert (workspace / "example.txt").read_text() == "verified\n"
        assert (spec / "tasks.md").read_text().startswith("- [x] T001")
