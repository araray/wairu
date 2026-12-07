"""Exercise mixed-engine operator Swarm and the original worktree effects."""

import json
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

from benchmarks import replacement as fixture
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal

_CUT_WORKER = """
import asyncio
import os
import signal

from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def cut(self, kind, key, **options):
    boundary = os.environ["DARWIN_CUT_BOUNDARY"]
    patch_effect = kind == "tool.result" and options["result"]["tool_name"] == "patch_file"
    patch_reply = kind == "attempt.settled" and any(call["name"] == "patch_file" for call in options["calls"])
    if self.worker.engine and (patch_effect if boundary == "effect" else patch_reply):
        assert options["result"]["success"] if patch_effect else options["worker_usage"]["completion_tokens"]
        while not any(event["kind"] == "member.result" and event["body"]["ordinal"] == 1
                      for event in self.journal.replay(self.workspace, "swarm", self.worker.batch)):
            await asyncio.sleep(0.02)
        os.kill(os.getpid(), signal.SIGKILL)
    return await original(self, kind, key, **options)

RecordedWorkerTurn.add = cut
main()
"""


@pytest.mark.parametrize(
    ("boundary", "reflection"),
    [("effect", "on_action"), ("model", "on_action"), ("effect", "on_failure")],
)
def test_darwin_resumes_a_managed_patch_and_preserves_the_lite_sibling(tmp_path, boundary, reflection):
    from llmcore.api import LLMCore

    if not hasattr(LLMCore, "run_hosted_tool_engine"):
        pytest.skip("requires llmcore hosted Darwin")
    entry = Path(sys.executable).with_name("wairu")
    wrapper = tmp_path / "cut-worker"
    wrapper.write_text(f"#!{sys.executable}\n" + _CUT_WORKER)
    wrapper.chmod(0o700)
    workspace, checkout = tmp_path / "origin", tmp_path / "writer"
    workspace.mkdir()
    (workspace / "assigned.txt").write_text("state=pending\n")
    (workspace / "other.txt").write_text("untouched\n")
    fixture.git(workspace, "init", "-qb", "main")
    fixture.git(workspace, "add", ".")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    skip_successful_reflection = reflection == "on_failure"
    patch_phase = 3 if skip_successful_reflection else 4
    verify_phase = 4 if skip_successful_reflection else 6
    final_phase = 5 if skip_successful_reflection else 8

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.phases = 0

        def answer(self, wire):
            messages = wire["messages"]
            text = "\n".join(row["content"] or "" for row in messages)
            tools = {tool["function"]["name"] for tool in wire.get("tools", ())}
            if "Inspect only the origin" in text:
                assert "patch_file" not in tools
                return "Lite review settled. GOAL_COMPLETE"
            assert "Update and verify assigned.txt" in text
            self.phases += 1
            if self.phases == 1:
                assert not tools
                return "Plan:\n1. Read, patch, and verify the assignment.\nReasoning:\nPrivate fixture plan."
            if not skip_successful_reflection and self.phases in (3, 5, 7):
                assert not tools
                return "Evaluation: Private fixture reflection.\nProgress: 20%\nStep_Completed: no"
            assert {"read_file_lines", "patch_file"} <= tools
            compact_catalog = "Admitted tooling:\nUse the native function schemas attached to this request."
            assert (compact_catalog in text) is skip_successful_reflection
            if self.phases in (2, verify_phase):
                return f"read-{self.phases}", "read_file_lines", {"path": "assigned.txt"}
            if self.phases == patch_phase:
                assert "state=pending" in text
                return "patch", "patch_file", {
                    "path": "assigned.txt", "old_string": "state=pending", "new_string": "state=done",
                    "expected_revision": byte_revision(b"state=pending\n"),
                }
            assert self.phases == final_phase and "state=done" in text
            return "Final Answer: Verified the managed patch. GOAL_COMPLETE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        full_context = '\n[wairu.swarm_darwin]\nreflection_mode="on_action"\nrequire_final_answer=false\ncompact_context=false\n'
        with config.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n")
            if not skip_successful_reflection:
                stream.write(full_context)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def command(*args, cut=False):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, ["--config", str(config), *args],
                {**env, "DARWIN_CUT_BOUNDARY": boundary}, workspace, 75,
            )
            assert not expired and code == (-signal.SIGKILL if cut else 0), (stdout + stderr).decode(errors="replace")
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt")["assignment"]
        command("swarm", "run", "--task", "Inspect only the origin", "--task", "Update and verify assigned.txt",
                "--worktree", f"2={assignment}", "--member-engine", "2=darwin", "--model", f"deepseek:{fixture.MODEL}",
                cut=True)
        assert (checkout / "assigned.txt").read_text() == ("state=done\n" if boundary == "effect" else "state=pending\n")
        assert model.phases == patch_phase
        [batch] = command("swarm", "list")
        if skip_successful_reflection:
            with config.open("a") as stream:
                stream.write(full_context)
        roster = command("swarm", "resume", batch["id"], "--generation", "1", "--retry-unknown", "--member", "2")
        reader, writer = roster["members"]
        assert reader["state"] == writer["state"] == "completed", writer
        assert reader["engine"] == "lite" and writer["engine"] == "darwin"
        assert writer["engine_policy"]["compact_context"] is skip_successful_reflection
        assert reader.get("generation", 1) == 1 and writer["generation"] == 2
        assert writer["result"]["worktree_writes"] == 1 and model.phases == final_phase
        assert (workspace / "assigned.txt").read_text() == "state=pending\n"
        assert (checkout / "other.txt").read_bytes() == (workspace / "other.txt").read_bytes()
        events = [
            event for stream in journal.streams(str(workspace), "swarm-turn")
            for event in journal.replay(str(workspace), "swarm-turn", stream["id"])
        ]
        recovered = [event["body"] for event in events if event["kind"] == "tool.result"
                     and event["body"]["result"]["tool_name"] == "patch_file"]
        assert len(recovered) == 1 and recovered[0]["result"].get("recovery") == (
            "post_image_observed" if boundary == "effect" else None
        )
        timeline = command("swarm", "timeline", batch["id"], "--member", "2")
        phases = [event for event in timeline["worker_events"]
                  if event.get("darwin_phase") and event["kind"] == "attempt.started"]
        resumed = [event for event in timeline["worker_events"] if event.get("provider_reply_recovered")]
        assert len(phases) == final_phase and [event["darwin_phase"] for event in phases[:2]] == [
            "cognitive.plan", "cognitive.think",
        ]
        assert len([event for event in phases if event["darwin_phase"] == "cognitive.reflect"]) == (
            0 if skip_successful_reflection else 3
        )
        assert [event["original_attempt_sequence"] for event in resumed] == (
            [phases[3]["sequence"]] if boundary == "model" else []
        )
        assert not model.failures
