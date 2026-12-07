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
    final_reply = kind == "attempt.settled" and options["text"].startswith("Final Answer:")
    if self.worker.engine and {"effect": patch_effect, "model": patch_reply, "final": final_reply}[boundary]:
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
    [("effect", "on_action"), ("model", "on_action"), ("effect", "on_failure"), ("final", "on_failure")],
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
    custom_guidance = skip_successful_reflection and boundary == "effect"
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
            has_write = skip_successful_reflection and self.phases > patch_phase
            guidance = "Original writer evidence guidance" if custom_guidance else "Wairu recorded post-edit evidence"
            assert (guidance in text) is has_write
            assert "Updated writer evidence guidance" not in text
            if has_write:
                assert '"path":"assigned.txt"' in text
                assert byte_revision(b"state=done\n") in text
                assert ('"whole_file":true' in text) is (self.phases == final_phase)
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
        full_context = (
            '\n[wairu.swarm_darwin]\nreflection_mode="on_action"\nrequire_final_answer=false\n'
            'compact_context=false\npost_edit_evidence_paths=0\n'
        )
        evidence_context = '\n[wairu.swarm_darwin]\npost_edit_evidence_paths=8\n'
        if custom_guidance:
            overlay = tmp_path / "prompt-overlay"
            spell = overlay / "spells" / "edit-evidence.spell.md"
            spell.parent.mkdir(parents=True)
            (overlay / "grimoire.yaml").write_text("name: writer-tests\nversion: 1.0.0\nspell_paths: [spells/]\n")
            spell.write_text(
                "---\nid: wairu/subagents/post_edit_evidence\nname: Writer test evidence\nversion: 1.0.0\n"
                "---\n\n# SYSTEM\nOriginal writer evidence guidance\n"
            )
        with config.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n")
            stream.write(evidence_context if skip_successful_reflection else full_context)
            if custom_guidance:
                stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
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
        assert (checkout / "assigned.txt").read_text() == ("state=pending\n" if boundary == "model" else "state=done\n")
        assert model.phases == (final_phase if boundary == "final" else patch_phase)
        [batch] = command("swarm", "list")
        if skip_successful_reflection:
            config.write_text(config.read_text().replace(evidence_context, full_context, 1))
            if custom_guidance:
                spell.write_text(spell.read_text().replace("Original writer", "Updated writer"))
        roster = command("swarm", "resume", batch["id"], "--generation", "1", "--retry-unknown", "--member", "2")
        reader, writer = roster["members"]
        assert reader["state"] == writer["state"] == "completed", writer
        assert reader["engine"] == "lite" and writer["engine"] == "darwin"
        assert writer["engine_policy"]["compact_context"] is skip_successful_reflection
        assert writer["engine_policy"]["post_edit_evidence_paths"] == (8 if skip_successful_reflection else 0)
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
        recovered_phase = {"model": [phases[3]["sequence"]], "final": [phases[-1]["sequence"]]}
        assert [event["original_attempt_sequence"] for event in resumed] == recovered_phase.get(boundary, [])
        assert [event["darwin_edit_evidence"]["read_backs"] for event in phases if "darwin_edit_evidence" in event] == (
            [0, 1] if skip_successful_reflection else []
        )
        assert not model.failures
