"""A worker's next native tool request must use current worktree evidence."""

import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import pytest

import wairu
from benchmarks import replacement
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal

_STOP = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def cut(self, kind, key, **body):
    await record(self, kind, key, **body)
    if (kind, body.get('step')) == stop_at:
        os._exit(74)

RecordedWorkerTurn.add = cut
main()
"""


@pytest.mark.parametrize(("read_tool", "removed"), [("read_file_ranges", False), ("grep", False),
                                                   ("read_file_ranges", True)])
def test_lite_rechecks_the_immediately_preceding_read_before_resend(tmp_path, monkeypatch, read_tool, removed):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    old, sampled, latest = "tag prior limit 41\n", "tag corrected limit 73\n", "tag newer limit 96\n"
    neighbor = "tag unaffected constraint\n"
    (origin / "limits.txt").write_text(old)
    (origin / "neighbor.txt").write_text(neighbor)
    if read_tool == "grep":
        (origin / "tail.txt").write_text("tag omitted from the first page\n")
    replacement.git(origin, "init", "-qb", "main")
    replacement.git(origin, "add", ".")
    replacement.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    new_cursor = {"path": str(checkout / "limits.txt"), "expected_revision": byte_revision(sampled.encode())}
    sampled_revision = "missing" if removed else new_cursor["expected_revision"]

    class Worker:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if len(self.requests) == 1:
                if read_tool == "grep":
                    return "paired", "grep", {"pattern": "tag", "view": "lines", "max_results": 2}
                return "paired", "read_file_ranges", {"ranges": [
                    {"path": "limits.txt", "limit": 1}, {"path": "neighbor.txt", "limit": 1},
                ]}
            if len(self.requests) == 2:
                path = checkout / "limits.txt"
                observed = path.read_text() if path.exists() else None
                assert observed == (None if removed else sampled)
                exchange = replacement.native_feedback(messages, "paired")
                assert [item[0] for item in exchange] == ["call", "reply"]
                payload = exchange[-1][1]
                assert old.strip() not in payload and neighbor.strip() in payload
                report = json.loads(payload)
                if read_tool == "grep":
                    assert report["rerun_search"] is True and "next_search" not in report
                    [retired] = report["superseded_files"]
                else:
                    retired = report["results"][0]
                if removed:
                    assert retired["source_state"] == "missing" and retired["path"] == new_cursor["path"]
                    return "Verified the removed file and the current neighboring constraint. GOAL_COMPLETE"
                assert retired["read_current"] == new_cursor
                return "fresh", "read_file_lines", {**new_cursor, "limit": 1}
            assert len(self.requests) == 3
            feedback = replacement.native_feedback(messages, "fresh")[-1][1]
            assert sampled.strip() in feedback
            return "Verified the corrected limit at 73. GOAL_COMPLETE"

    worker = Worker()
    with replacement.serve(worker) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = os.environ.get("PYTHONPATH", str(Path(wairu.__file__).resolve().parents[1]))
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        with Path(flags[1]).open("a") as profile:
            profile.write("\n[wairu.plugins.files]\nbatch_reads=true\n")
        cli = Path(sys.executable).with_name("wairu")

        def invoke(args, *, stop_at=None, status=0):
            command = [cli, *flags[:2], *args]
            if stop_at is not None:
                command[:1] = [sys.executable, "-B", "-c", f"stop_at = {stop_at!r}\n{_STOP}"]
                status = 74
            code, expired, out, err = replacement.invoke(command[0], command[1:], env, origin, 45)
            assert (code, expired, worker.failures) == (status, False, []), (code, out, err, worker.failures)
            return json.loads(out) if stop_at is None else None

        assignment = invoke(("worktree", "create", str(checkout), "--target", "main", "--owns", "limits.txt"))["assignment"]
        invoke(("swarm", "run", "--task", "Verify the current limit and preserve the neighboring constraint.",
                "--model", f"deepseek:{replacement.MODEL}", "--worktree", f"1={assignment}"),
               stop_at=("tool.result", 0))
        assert len(worker.requests) == 1
        [batch] = invoke(("swarm", "list"))

        def restore_sample():
            if removed:
                (checkout / "limits.txt").unlink()
            else:
                (checkout / "limits.txt").write_text(sampled)

        # A profile change must not alter the recovery policy saved at admission.
        with Path(flags[1]).open("a") as profile:
            profile.write("\n[wairu.swarm_compaction]\nworktree_live_staged_sources=false\n")
        restore_sample()
        resume = ("swarm", "resume", batch["id"], "--member", "1", "--generation")
        invoke((*resume, "1", "--retry-unknown"), stop_at=("attempt.started", 1))
        assert len(worker.requests) == 1
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(origin), "swarm-turn")
        rows = list(journal.replay(str(origin), "swarm-turn", turn["id"]))
        [original_read] = [row for row in rows if row["kind"] == "tool.result"]
        [pending] = [row["body"] for row in rows if row["kind"] == "attempt.started" and row["body"]["step"] == 1]
        assert pending["worktree_retry_sources"]["limits.txt"] == {
            "tool": read_tool, "revision": sampled_revision, "result_sequence": original_read["seq"],
        }
        assert old.strip() in json.dumps(original_read["body"])
        if read_tool == "grep":
            assert "next_search" in original_read["body"]["result"]["result"]

        (checkout / "limits.txt").write_text(latest)
        blocked = invoke((*resume, "2", "--retry-unknown"), status=1)
        assert blocked["members"][0]["result"]["recovery_state"] == "worker_retry_source_changed"
        report = invoke(("swarm", "recovery", batch["id"]))
        assert "limits.txt" in report["workers"][0]["reason"]
        assert len(worker.requests) == 1 and (checkout / "limits.txt").read_text() == latest
        if read_tool == "grep":
            monkeypatch.syspath_prepend(str(Path(replacement.__file__).parent))
            from replacement_interactive import Peer

            terminal_env = {**env, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1"}
            for launcher in ("wairu", "wairu-next"):
                next_ui = launcher == "wairu-next"
                if next_ui and (find_spec("avui") is None or not (cli.parent / launcher).exists()):
                    continue
                command = [str(cli.parent / launcher), *flags[:2], "run", "--session", report["session_id"]]
                with Peer(command, terminal_env, origin, 30, tmp_path / f"{launcher}-recovery.log", screen=next_ui,
                          dimensions=(24, 80)) as peer:
                    if next_ui:
                        peer.visible("Enter sends")
                    else:
                        peer.terminal(b"wairu [")
                    peer.send(f'/swarm recovery {batch["id"]}\r'.encode())
                    if next_ui:
                        peer.visible("Swarm recovery", "limits.txt")
                    else:
                        peer.terminal(b"Swarm recovery")
                        peer.terminal(b"limits.txt")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=15) == 0
            assert invoke(("swarm", "recovery", batch["id"])) == report
            assert len(worker.requests) == 1

        restore_sample()
        resumed = invoke((*resume, "3"))
        assert resumed["members"][0]["state"] == "completed" and len(worker.requests) == (2 if removed else 3)
        timeline = invoke(("swarm", "timeline", batch["id"]))["worker_events"]
        samples = [event["worktree_retry_sources"] for event in timeline
                   if event.get("step") == 1 and event.get("worktree_retry_sources")]
        assert samples == [{"files": 2, "missing": int(removed), "rechecked": value} for value in (False, True)]
    assert (origin / "limits.txt").read_text() == old
    assert (checkout / "neighbor.txt").read_text() == neighbor
