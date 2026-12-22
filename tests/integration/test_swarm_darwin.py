"""Exercise mixed-engine operator Swarm and the original worktree effects."""

import inspect
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import replacement as fixture
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.swarm_darwin import _supports_reserved_edit_scope


@pytest.mark.parametrize(("editor", "interrupted"), [
    ("patch_file", False), ("edit_file", False), ("patch_files", False), ("patch_files", True),
])
def test_darwin_reports_revision_pinned_anchor_candidates(tmp_path, editor, interrupted):
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    source = "first marker\npending\nsecond marker\npending\n"
    (origin / "source.txt").write_text(source)
    (origin / "other.txt").write_text("unchanged\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    expected = byte_revision(source.encode())

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            if phase == 1:
                return "Plan:\n1. Update the second occurrence.\nReasoning:\nFind a unique anchor."
            if not wire.get("tools"):
                return "Evaluation: Keep working from the latest observation.\nProgress: 20%\nStep_Completed: no"
            decision = sum(bool(request["body"].get("tools")) for request in self.requests)
            if decision == 1:
                first = {"path": "source.txt", "expected_revision": expected}
                edit = {"old": "pending", "new": "done"}
                if editor == "patch_file":
                    arguments = {**first, "old_string": "pending", "new_string": "done"}
                elif editor == "edit_file":
                    arguments = {**first, "edits": [edit], "atomic": True}
                else:
                    arguments = {"files": [
                        {"path": "other.txt", "expected_revision": byte_revision(b"unchanged\n"),
                         "edits": [{"old": "unchanged", "new": "candidate"}]},
                        {**first, "edits": [edit]},
                    ]}
                return "ambiguous", editor, arguments
            if decision == 2:
                text = "\n".join(message["content"] or "" for message in wire["messages"])
                history_start = re.search(r'\{\s*"recent_iterations":', text)
                assert history_start is not None, text[-2000:]
                history, _ = json.JSONDecoder().raw_decode(text[history_start.start():])
                result = next(iteration["tool_result"] for iteration in reversed(history["recent_iterations"])
                              if iteration.get("tool_result"))
                content = result["calls"][0]["content"] if "calls" in result else result["content"]
                assert "[edit_anchor_mismatch]" in content
                assert 'Refresh only "source.txt"' in content
                assert str(checkout) not in content
                assert (checkout / "source.txt").read_text() == source
                assert (checkout / "other.txt").read_text() == "unchanged\n"
                hints = json.loads(content.split("Candidate reads at the rejected revision:\n", 1)[1])
                assert [(hint["line"], hint["basis"]) for hint in hints] == [(2, "exact_anchor"), (4, "exact_anchor")]
                read = hints[1]["before_read"]
                assert read["expected_revision"] == expected
                return "reread-target", "read_file_lines", read
            if decision == 3:
                return "exact-edit", "patch_file", {
                    "path": "source.txt", "expected_revision": expected,
                    "old_string": "second marker\npending", "new_string": "second marker\ndone",
                }
            return "Final Answer: Updated the second occurrence. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update({key: os.environ[key] for key in ("PYTHONPATH", "TIKTOKEN_CACHE_DIR") if key in os.environ})
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                          "\n[wairu.swarm_darwin]\nanchor_repair_feedback=true\n")
        entry = Path(sys.executable).with_name("wairu")
        wrapper = tmp_path / "cut-anchor-repair"
        if interrupted:
            wrapper.write_text(f"#!{sys.executable}\n" + _CUT_ANCHOR_REPAIR)
            wrapper.chmod(0o700)

        def command(*args, cut=False):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, [*flags[:2], *args], env, origin, 45,
            )
            assert not writer.failures, writer.failures
            assert not expired and code == (-signal.SIGKILL if cut else 0), (stdout + stderr).decode(errors="replace")
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main",
                             "--owns", "source.txt", "--owns", "other.txt")["assignment"]
        result = command("swarm", "run", "--task", "Change the second marker's pending to done.",
                         "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}",
                         "--member-engine", "1=darwin", "--require-edit-path", "1=source.txt", cut=interrupted)
        if interrupted:
            assert len(writer.requests) == 2
            [batch] = command("swarm", "list")
            config.write_text(config.read_text().replace("anchor_repair_feedback=true", "anchor_repair_feedback=false"))
            [recovery] = command("swarm", "recovery", batch["id"])["workers"]
            assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
            result = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        timeline = command("swarm", "timeline", result["batch_id"])
        events = timeline["worker_events"]
        first_result = next(event for event in events if event["kind"] == "tool.result")
        assert first_result["tool"] == editor and first_result["error_code"] == "edit_anchor_mismatch"
        assert not any(event["kind"] in {"approval.requested", "approval.decided", "effect.started"}
                       for event in events if event["sequence"] < first_result["sequence"])
        assert result["members"][0]["state"] == "completed"
        assert (checkout / "source.txt").read_text() == source.replace("second marker\npending", "second marker\ndone")
        assert (checkout / "other.txt").read_text() == "unchanged\n"


_CUT_ANCHOR_REPAIR = """
import os
import signal

from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original_add = RecordedWorkerTurn.add

async def add(self, kind, key, **body):
    result = await original_add(self, kind, key, **body)
    if kind == "tool.result" and body["result"].get("error_code") == "edit_anchor_mismatch":
        os.kill(os.getpid(), signal.SIGKILL)
    return result

RecordedWorkerTurn.add = add
main()
"""


@pytest.mark.parametrize("mode", ["control", "repair", "reopen", "exhausted", "deliberated", "restore-windows",
                                  "line-repair", "line-reopen"])
def test_darwin_can_repair_an_anchor_at_its_last_tool_position(tmp_path, mode):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    filler = "An unrelated source row for this window.\n" * 20
    second = f"{filler}first marker\npending\n{filler}second marker\npending\n"
    before = {"first.txt": "state=pending\n", "second.txt": second}
    after = {"first.txt": "state=done\n", "second.txt": second.replace("second marker\npending", "second marker\ndone")}
    for name, text in before.items():
        (origin / name).write_text(text)
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    enabled = mode != "control"
    direct = mode != "deliberated"
    line_patch = mode in {"line-repair", "line-reopen"}
    completed = mode in {"repair", "reopen", "deliberated", "restore-windows"} or line_patch
    interrupted = mode in {"reopen", "restore-windows", "line-reopen"}
    marker = "Verified numbered source for this edit decision."

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            decision = sum(bool(request["body"].get("tools")) for request in self.requests)
            if not wire.get("tools"):
                if enabled and decision == 2:
                    assert not direct
                    if len(self.requests) == 3:
                        return "Evaluation: Correct the rejection.\nProgress: 20%\nStep_Completed: no"
                    return "Plan:\n1. Correct the rejected replacement.\nReasoning:\nUse both saved pages."
                return "Final Answer: The recorded edits are settled. GOAL_COMPLETE"
            patch = next(tool["function"] for tool in wire["tools"] if tool["function"]["name"] == "patch_files")
            assert ("line_edits" in patch["parameters"]["properties"]["files"]["items"]["properties"]) == line_patch
            if decision == 1:
                ranges = [{"path": name, "limit": 60} for name in before]
                if line_patch:
                    ranges[-1].update(offset=43, limit=2)
                return "source", "read_file_ranges", {"ranges": ranges}
            assert decision in {2, 3}
            assert {tool["function"]["name"] for tool in wire["tools"]} <= {"patch_files", "patch_file", "edit_file"}
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            assert "Native tool positions remaining: 1" in text
            assert all((checkout / name).read_text() == original for name, original in before.items())
            if decision == 3:
                assert enabled
                if line_patch:
                    assert '[edit_anchor_mismatch]' in text and 'Candidate anchor locations' not in text
                    assert 'patch_files can use line_edits' in text
                    packet = json.loads(text.split(marker, 1)[1].splitlines()[1])
                    assert [window["path"] for window in packet] == list(before)
                    first, last = packet
                    [pending] = [row for row in last["lines"] if row.endswith("|pending")]
                    line = int(pending.split("|", 1)[0])
                    return "patch-lines", "patch_files", {"files": [
                        {"path": first["path"], "expected_revision": first["revision"],
                         "edits": [{"old": "state=pending", "new": "state=done"}]},
                        {"path": last["path"], "expected_revision": last["revision"],
                         "line_edits": [{"start_line": line, "end_line": line, "lines": ["done"]}]},
                    ]}
                assert '[edit_anchor_mismatch]' in text and 'Candidate anchor locations at the rejected revision:' in text
                packet = json.loads(text.split(marker, 1)[1].splitlines()[1])
                assert [window["path"] for window in packet] == ["second.txt", "second.txt", "first.txt"]
                assert "21|first marker" in packet[0]["lines"] and "22|pending" in packet[0]["lines"]
                assert "43|second marker" in packet[1]["lines"] and "44|pending" in packet[1]["lines"]
                assert packet[2]["lines"] == ["1|state=pending"]
                assert sum(len("\n".join(window["lines"])) for window in packet) <= 500
                assert '"next_read"' not in text
            old = "second marker\npending" if decision == 3 and completed else "pending"
            if line_patch:
                old = "an imagined anchor absent from every source line"
            change = "resolved" if decision == 3 and mode == "exhausted" else "done"
            edits = [{"old": "state=pending", "new": "state=done"}, {"old": old, "new": old.replace("pending", change)}]
            return f"patch-{decision}", "patch_files", {"files": [
                {"path": name, "expected_revision": byte_revision(before[name].encode()), "edits": [edit]}
                for name, edit in zip(before, edits, strict=True)
            ]}

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update({key: os.environ[key] for key in ("PYTHONPATH", "TIKTOKEN_CACHE_DIR") if key in os.environ})
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\nbatch_reads=true\n'
                         '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                         'max_tool_attempts=2\nreserve_edit_tool_positions=1\nscope_reserved_edit_decisions=true\n'
                         f'anchor_repair_feedback=true\nanchor_repair_retries={int(enabled)}\n'
                         f'direct_anchor_repair={str(direct).lower()}\n'
                         f'revisioned_line_patches={str(line_patch).lower()}\n'
                         'edit_correction_excerpt_chars=500\n[wairu.subagents]\nrequired_edit_retry_turns=0\n')
        entry = Path(sys.executable).with_name("wairu")
        wrapper = tmp_path / "cut-anchor-repair"
        if interrupted:
            script = _CUT_ANCHOR_REPAIR
            if mode == "restore-windows":
                script = script.replace('kind == "tool.result" and body["result"].get("error_code") == "edit_anchor_mismatch"',
                                        'kind == "attempt.started" and len(body.get("darwin_edit_correction_source", {}).get("windows", ())) == 3')
            wrapper.write_text(f"#!{sys.executable}\n" + script)
            wrapper.chmod(0o700)

        def command(*args, cut=False):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, [*flags[:2], *args], env, origin, 75,
            )
            assert not writer.failures, writer.failures
            assert not expired and code == (-signal.SIGKILL if cut else 0), (stdout + stderr).decode(errors="replace")
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "first.txt",
                             "--owns", "second.txt")["assignment"]
        run = command("swarm", "run", "--task", "Change the first file's state and the second marked state to done.",
                      "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}", "--member-engine",
                      "1=darwin", "--require-edit-path", "1=first.txt", "--require-edit-path", "1=second.txt",
                      cut=interrupted)
        if interrupted:
            assert len(writer.requests) == 2
            [batch] = command("swarm", "list")
            if mode in {"reopen", "line-reopen"}:
                [recovery] = command("swarm", "recovery", batch["id"])["workers"]
                assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
            updated = profile.read_text().replace("direct_anchor_repair=true", "direct_anchor_repair=false")
            if line_patch:
                updated = updated.replace("revisioned_line_patches=true", "revisioned_line_patches=false")
            else:
                updated = updated.replace("revisioned_line_patches=false", "revisioned_line_patches=true")
            updated = updated.replace("edit_correction_excerpt_chars=500",
                                      "edit_correction_excerpt_chars=500\nedit_correction_anchor_windows=0")
            profile.write_text(updated)
            retry = ("--retry-unknown",) if mode == "restore-windows" else ()
            run = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", *retry)
        assert run["members"][0]["state"] == ("completed" if completed else "failed")
        assert len(writer.requests) == (3 if not enabled else 4 if direct else 6)
        events = command("swarm", "timeline", run["batch_id"])["worker_events"]
        focused = [row["darwin_edit_correction_source"] for row in events
                   if len(row.get("darwin_edit_correction_source", {}).get("windows", ())) == 3]
        assert len(focused) == (2 if mode == "restore-windows" else int(enabled and not line_patch))
        if focused:
            assert all(record == focused[0] for record in focused)
        rejections = [row for row in events if row.get("error_code") == "edit_anchor_mismatch"]
        assert len(rejections) == (2 if mode == "exhausted" else 1)
        assert not [row for row in events if row["kind"] in {"approval.decided", "effect.started"}
                    and row.get("tool") == "patch_files" and row["sequence"] < rejections[-1]["sequence"]]
        assert len([row for row in events if row["kind"] == "tool.result" and row.get("tool") == "read_file_ranges"]) == 1
        assert all((checkout / name).read_text() == text for name, text in (after if completed else before).items())
        assert not fixture.git(origin, "status", "--porcelain")


_CUT_WORKER = """
import asyncio
import os
import signal
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def cut(self, kind, key, **options):
    boundary = os.environ["DARWIN_CUT_BOUNDARY"]
    patch_effect = kind == "tool.result" and options["result"]["tool_name"] == "patch_file"
    patch_reply = kind == "attempt.settled" and any(call["name"] == "patch_file" for call in options["calls"])
    final_reply = kind == "attempt.settled" and options["text"].startswith("Final Answer:")
    if boundary in {"approval", "queued", "recovery", "context-cut", "context-local-cut", "context-excerpt-cut", "pool-input-cut"}:
        result = await original(self, kind, key, **options)
        approval = boundary == "approval" and kind == "approval.decided" and options.get("approved") and options.get("file")
        pool_cut = boundary == "pool-input-cut" and kind == "attempt.pool_input_refused"
        if self.worker.engine and (approval or pool_cut):
            while not any(event["kind"] == "member.result" and event["body"]["ordinal"] == 1
                          for event in self.journal.replay(self.workspace, "swarm", self.worker.batch)):
                await asyncio.sleep(0.02)
            os.kill(os.getpid(), signal.SIGKILL)
        if self.worker.engine and boundary.startswith("context-") and kind == "attempt.context_rejected":
            assert options["retry_history"]
            os.kill(os.getpid(), signal.SIGKILL)
        if self.worker.engine and boundary == "queued" and patch_effect:
            Path("edit-settled").touch()
            while not Path("allow-next-phase").exists():
                await asyncio.sleep(.025)
        if self.worker.engine and boundary == "recovery" and kind in {"attempt.capacity_retry", "attempt.owner_retry"}:
            os.kill(os.getpid(), signal.SIGKILL)
        return result
    if self.worker.engine and {"effect": patch_effect, "model": patch_reply, "final": final_reply,
                               "steered-model": patch_reply}[boundary]:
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
    ("boundary", "reflection", "budget_route"),
    [("effect", "on_action", None), ("model", "on_action", None), ("effect", "on_failure", None),
     ("final", "on_failure", None), ("steered-model", "on_failure", None), ("queued", "on_failure", None),
     ("sent", "on_failure", None),
     pytest.param("approval", "on_failure", "direct", id="budget-saved-approval"),
     pytest.param("model", "on_action", "direct", id="budget-saved-reply"),
     pytest.param("queued", "on_failure", "direct", id="budget-queued-retry"),
     pytest.param("sent", "on_failure", "direct", id="budget-unconfirmed-resend"),
     pytest.param("contention", "on_failure", "direct", id="budget-contention"),
     pytest.param("context-cut", "on_failure", "direct", id="context-cut"),
     pytest.param("context-live", "on_failure", "direct", id="context-live"),
     pytest.param("context-exhausted", "on_failure", "direct", id="context-exhausted"),
     pytest.param("context-live", "on_failure", "pool", id="context-pool"),
     pytest.param("context-local", "on_failure", "direct", id="context-local"),
     pytest.param("context-local-only", "on_failure", "direct", id="context-local-only"),
     pytest.param("context-local-only", "on_failure", None, id="context-local-only-scheduled"),
     pytest.param("context-local-cut", "on_failure", "direct", id="context-local-cut"),
     pytest.param("context-local", "on_failure", "pool", id="context-local-pool"),
     pytest.param("pool-input-cut", "on_failure", "pool", id="pool-input-cut"),
     pytest.param("pool-input-exhausted", "on_failure", "pool", id="pool-input-exhausted"),
     pytest.param("context-excerpt", "on_failure", "direct", id="context-excerpt"),
     pytest.param("context-excerpt-cut", "on_failure", "direct", id="context-excerpt-cut"),
     pytest.param("model", "on_failure", "pool", id="pool-saved-fallback"),
     pytest.param("queued", "on_failure", "pool", id="pool-queued-fallback"),
     pytest.param("sent", "on_failure", "pool", id="pool-uncertain-fallback")],
)
def test_darwin_resumes_a_managed_patch_and_preserves_the_lite_sibling(tmp_path, boundary, reflection, budget_route):
    from llmcore.agents.cognitive.hosted_tools import HostedToolModelRequest
    from llmcore.api import LLMCore

    if not hasattr(LLMCore, "run_hosted_tool_engine"):
        pytest.skip("requires llmcore hosted Darwin")
    guarded, pooled = budget_route is not None, budget_route == "pool"
    pool_exhausted = boundary == "pool-input-exhausted"
    pool_input = boundary in {"pool-input-cut", "pool-input-exhausted"}
    context_retry = boundary.startswith("context-")
    context_limit = boundary.startswith("context-local")
    cap_only = boundary == "context-local-only" or pool_exhausted
    context_stopped = cap_only or boundary == "context-exhausted"
    context_excerpt = boundary.startswith("context-excerpt")
    excerpt_chars = 160
    keep_retry_tail = boundary == "context-excerpt-cut" and (
        "retry_excerpt_keep_tail" in inspect.signature(LLMCore.describe_hosted_tool_engine).parameters
    )
    context_live = context_stopped or boundary in {"context-live", "context-local", "context-excerpt"}
    if pooled and not getattr(LLMCore, "supports_guarded_chat_pools", False):
        pytest.skip("requires llmcore guarded pools")
    if context_retry and not cap_only and not hasattr(HostedToolModelRequest, "reduced_history_prompt"):
        pytest.skip("requires hosted history projection")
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
    steer = boundary == "steered-model"
    sent = boundary == "sent"
    interrupted_verification = boundary in {"queued", "sent"}
    fallback_queued = pooled and boundary == "queued"
    needs_resend_authority = sent or fallback_queued
    scoped = boundary == "final" and _supports_reserved_edit_scope()
    show_budget = steer and hasattr(HostedToolModelRequest, "budget")
    instruction = "Owner adjustment for the next phase. Verify the assigned file after the edit."
    patch_phase = 3 if skip_successful_reflection else 4
    verify_phase = 4 if skip_successful_reflection else 6
    final_phase = 5 if skip_successful_reflection else 8
    fallback_phase = verify_phase if interrupted_verification else patch_phase

    def retry_source(text):
        history, _ = json.JSONDecoder().raw_decode(text[text.index('{"recent_iterations":'):])
        return history["recent_iterations"][-1]["tool_result"]

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.phases = 0
            self.reader_calls = 0
            self.follow_phases = 0
            self.waiting = threading.Event()
            self.proceed = threading.Event()
            self.interrupted_request = None
            self.throttled = False
            self.context_rejected = None

        def answer(self, wire):
            messages = wire["messages"]
            if pool_input:
                from llmcore.context.native_input import measure_native_input

                estimated, size = measure_native_input(wire)
                with (tmp_path / "native-measurements.jsonl").open("a") as output:
                    output.write(json.dumps({"path": self.requests[-1]["path"], "tokens": estimated, "bytes": size,
                                             "output_limit": wire.get("max_tokens")}) + "\n")
            text = "\n".join(row["content"] or "" for row in messages)
            tools = {tool["function"]["name"] for tool in wire.get("tools", ())}
            if "Extend the verified file with a marker" in text:
                history = text.index("Historical evidence from the previous assignment")
                context = text.index("Admitted context:" if tools else "CONTEXT:")
                assert text.index("Extend the verified file with a marker") < context < history
                assert text.index("Update and verify assigned.txt") > history
                assert any("The current assignment and newer operator instructions govern this run" in row["content"]
                           for row in messages if row["role"] == "system")
                assert "Update and verify assigned.txt" in text and "state=done" in text
                if steer:
                    assert instruction in text
                self.follow_phases += 1
                if show_budget and tools:
                    assert f"Native tool positions remaining: {8 - self.follow_phases}." in text
                if self.follow_phases == 1:
                    assert not tools
                    return "Plan:\n1. Read the verified state.\n2. Add the marker.\nReasoning:\nKeep the prior edit."
                if self.follow_phases == 2:
                    return "follow-read", "read_file_lines", {"path": "assigned.txt"}
                if self.follow_phases == 3:
                    return "follow-patch", "patch_file", {
                        "path": "assigned.txt", "old_string": "state=done", "new_string": "state=done\nmarker=verified",
                        "expected_revision": byte_revision(b"state=done\n"),
                    }
                assert self.follow_phases == 4
                return "Final Answer: Added the marker to the verified file. GOAL_COMPLETE"
            if "Inspect only the origin" in text:
                self.reader_calls += 1
                assert "patch_file" not in tools
                return "Lite review settled. GOAL_COMPLETE"
            assert "Update and verify assigned.txt" in text
            if context_retry and self.phases == final_phase - 1:
                assert not cap_only, "The oversized final phase must stay local"
                if not context_limit and self.context_rejected is None:
                    assert "state=done" in text
                    self.context_rejected = text
                    return fixture.HttpFailure(400, {"code": "context_length_exceeded", "message": "fixture limit"})
                assert "older_iterations_omitted" in text
                if context_excerpt:
                    assert '"older_iterations_omitted":0' in text
                    assert '"truncated":true' in text
                    original, reduced = retry_source(self.context_rejected), retry_source(text)
                    assert original["tool_call_id"] == reduced["tool_call_id"]
                    assert reduced["truncated"] is True and len(reduced["content"]) == excerpt_chars
                    if keep_retry_tail:
                        head, marker, tail = reduced["content"].partition("\n[... omitted ...]\n")
                        assert marker and head and tail
                        assert original["content"].startswith(head) and original["content"].endswith(tail)
                    else:
                        assert reduced["content"] == original["content"][:excerpt_chars]
                    assert "state=done" in reduced["content"], reduced
                if not context_limit:
                    assert len(text.encode()) < len(self.context_rejected.encode())
                if boundary == "context-exhausted":
                    return fixture.HttpFailure(400, {"code": "context_length_exceeded", "message": "fixture limit"})
            if pooled and not pool_input and self.phases == fallback_phase - 1 and not self.throttled:
                assert not self.requests[-1]["path"].startswith("/fallback/")
                self.throttled = True
                return fixture.HttpFailure(429, {"message": "requests per minute exceeded"}, headers={"Retry-After": "4"})
            self.phases += 1
            if pooled and not pool_input and not fallback_queued and self.phases == fallback_phase:
                assert self.requests[-1]["path"].startswith("/fallback/")
            phase = self.phases - (sent and self.phases > verify_phase)
            if steer:
                assert text.count(instruction) == (1 if self.phases == patch_phase else 0)
            if show_budget and tools:
                assert f"Native tool positions remaining: {8 - self.phases}." in text
                assert f"Model requests remaining after this one: {14 - self.phases}." in text
            if self.phases == 1:
                assert not tools
                return "Plan:\n1. Read, patch, and verify the assignment.\nReasoning:\nPrivate fixture plan."
            if not skip_successful_reflection and self.phases in (3, 5, 7):
                assert not tools
                assert any(row["role"] == "user" and row["content"].startswith("Context supplied for this run:\n")
                           for row in messages)
                return "Evaluation: Private fixture reflection.\nProgress: 20%\nStep_Completed: no"
            if scoped and self.phases == patch_phase:
                assert tools == {"edit_file", "patch_file", "patch_files"}
                assert "Verified numbered source for this edit decision." in text
            else:
                assert {"read_file_lines", "patch_file"} <= tools
            compact_catalog = "Admitted tooling:\nUse the native function schemas attached to this request."
            assert (compact_catalog in text) is skip_successful_reflection
            has_write = skip_successful_reflection and phase > patch_phase
            guidance = "Original writer evidence guidance" if custom_guidance else "Wairu recorded post-edit evidence"
            assert (guidance in text) is has_write
            assert "Updated writer evidence guidance" not in text
            if has_write:
                assert '"path":"assigned.txt"' in text
                assert byte_revision(b"state=done\n") in text
                assert ('"whole_file":true' in text) is (phase == final_phase)
            if phase in (2, verify_phase):
                answer = f"read-{phase}", "read_file_lines", {"path": "assigned.txt"}
                if sent and phase == verify_phase:
                    if self.interrupted_request is None:
                        self.interrupted_request = wire

                        def hold_interrupted_reply():
                            self.waiting.set()
                            assert self.proceed.wait(40)

                        return hold_interrupted_reply
                    assert wire == self.interrupted_request
                if steer and self.phases == 2:
                    def wait_for_owner():
                        self.waiting.set()
                        assert self.proceed.wait(40)
                        return answer
                    return wait_for_owner
                return answer
            if self.phases == patch_phase:
                assert "state=pending" in text
                return "patch", "patch_file", {
                    "path": "assigned.txt", "old_string": "state=pending", "new_string": "state=done",
                    "expected_revision": byte_revision(b"state=pending\n"),
                }
            assert phase == final_phase and "state=done" in text
            return "Final Answer: Verified the managed patch. GOAL_COMPLETE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        full_context = (
            '\n[wairu.swarm_darwin]\nreflection_mode="on_action"\nrequire_final_answer=false\n'
            'compact_context=false\npost_edit_evidence_paths=0\nmax_calls_per_reply=1\nshow_tool_budget=false\n'
        )
        evidence_context = f'\n[wairu.swarm_darwin]\npost_edit_evidence_paths=8\nshow_tool_budget={str(steer).lower()}\n'
        if context_retry and not cap_only:
            evidence_context += "retry_history_iterations=1\n"
        if context_limit:
            evidence_context += "max_phase_input_tokens=3000\n"
        if pool_input:
            evidence_context += "max_phase_input_tokens=12000\npool_input_fallback=true\n"
        if context_excerpt:
            if boundary == "context-excerpt":
                evidence_context += "retry_excerpt_keep_tail=false\n"
            evidence_context += (
                f"[wairu.swarm_darwin.history_limits]\niterations=1\nretry_excerpt_chars={excerpt_chars}\n"
            )
        if scoped:
            evidence_context += (
                "scope_reserved_edit_decisions=true\nreserve_edit_tool_positions=5\nedit_correction_excerpt_chars=200\n"
                "edit_correction_max_paths=0\n"
            )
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
            if pooled:
                primary = "deepseek"
                if pool_input:
                    from llmcore.model_cards.registry import get_model_card_registry

                    primary = "restricted"
                    user_cards = tmp_path / "cards"
                    card = get_model_card_registry().get("deepseek", fixture.MODEL).model_dump(mode="json")
                    card.update(provider=primary, context={**card["context"], "max_input_tokens": 3824})
                    card_directory = user_cards / primary
                    card_directory.mkdir(parents=True)
                    (card_directory / f"{fixture.MODEL}.json").write_text(json.dumps(card))
                    stream.write(
                        f'\n[model_cards]\nuser_cards_path={json.dumps(str(user_cards))}\n'
                        f'\n[providers.{primary}]\ntype="deepseek"\n'
                        f'api_key="{fixture.KEY}"\nbase_url="{endpoint}/restricted/v1"\n'
                        f'default_model="{fixture.MODEL}"\nthinking="disabled"\n'
                    )
                stream.write(
                    '\n[providers.fallback]\ntype="deepseek"\n'
                    f'api_key="{fixture.KEY}"\nbase_url="{endpoint}/fallback/v1"\n'
                    f'default_model="{fixture.MODEL}"\nthinking="disabled"\n'
                    '\n[routing.pools.writer]\nstrategy="priority"\n'
                    f'targets=["{primary}:{fixture.MODEL}", "fallback:{fixture.MODEL}"]\n'
                )
                if pool_exhausted:
                    stream.write("max_attempts=1\n")
            stream.write(evidence_context if skip_successful_reflection else full_context)
            if custom_guidance:
                stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def command(*args, cut=False, cut_boundary=boundary, expected=0):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, ["--config", str(config), *args],
                {**env, "DARWIN_CUT_BOUNDARY": cut_boundary}, workspace, 180,
            )
            assert not model.failures, model.failures
            assert not expired and code == (-signal.SIGKILL if cut else expected), (stdout + stderr).decode(errors="replace")
            return None if cut else json.loads(stdout) if stdout else stderr.decode(errors="replace")

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt")["assignment"]
        launch = ("swarm", "run", "--task", "Inspect only the origin", "--task", "Update and verify assigned.txt",
                  "--worktree", f"2={assignment}", "--member-engine", "2=darwin", "--model", f"deepseek:{fixture.MODEL}",
                  "--require-edit", "2")
        if pooled:
            launch += ("--model", "pool:writer")
        budget = None
        if guarded:
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(journal, str(workspace))
            budget = ledger.create(50_000_000_000, 1024)
            if boundary == "contention":
                quote = command("budget", "quote", budget, f"deepseek:{fixture.MODEL}")
                budget = ledger.create(quote["ceiling"], 1024)
            launch += ("--budget", budget)
        if boundary == "contention":
            roster = command(*launch)
            reader, writer = roster["members"]
            assert writer["state"] == "failed" and "budget_denied" in writer["result"]["error"]
            if reader["state"] != "completed":
                assert reader["state"] == "failed" and "budget_denied" in reader["result"]["error"]
            [charge] = ledger.status(budget, attempts=True)["attempts"]
            assert charge["state"] == "settled"
            assert model.phases + model.reader_calls == 1
            assert (checkout / "assigned.txt").read_text() == "state=pending\n"
            command("budget", "extend", budget, "--usd", "50")
            resumed = command("swarm", "resume", roster["batch_id"], "--generation", "1",
                              *(part for member in (reader, writer) if member["state"] == "failed"
                                for part in ("--member", str(member["ordinal"]))))
            assert all(member["state"] == "completed" for member in resumed["members"]), resumed
            assert model.reader_calls == 1 and model.phases == final_phase
            assert (checkout / "assigned.txt").read_text() == "state=done\n"
            charges = ledger.status(budget, attempts=True)["attempts"]
            assert len(charges) == final_phase + 1 and all(row["state"] == "settled" for row in charges)
            assert charge in charges
            if charge["owner"].endswith("/member/2"):
                usage = command("swarm", "usage", roster["batch_id"], "--attempts", "--member", "2")
                assert any(row["state"] == "not_sent" and row["usage"] is None for row in usage["attempts"])
            return
        if boundary == "queued":
            from wairu.sessions.swarm_scheduling import RouteScheduler

            scheduler = RouteScheduler(journal, str(workspace))
            held_route = "fallback" if fallback_queued else "deepseek"
            scheduler.set_route_limit(held_route, fixture.MODEL, 1)
            holder = JournalWriter(journal, str(workspace), "occupier", "swarm")
            with holder.claim():
                child = subprocess.Popen(
                    [str(wrapper), "--config", str(config), *launch], cwd=workspace,
                    env={**env, "DARWIN_CUT_BOUNDARY": boundary}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                try:
                    deadline = time.monotonic() + 55
                    while not (workspace / "edit-settled").exists():
                        assert child.poll() is None and time.monotonic() < deadline
                        time.sleep(.025)
                    scheduler.start_generation(holder.id, 1)
                    occupant = scheduler.bind(holder.id, 1, 1, time.time() + 60)
                    while scheduler.poll("held-slot", occupant, held_route, fixture.MODEL) != 0:
                        assert child.poll() is None and time.monotonic() < deadline
                        time.sleep(.025)
                    (workspace / "allow-next-phase").touch()
                    with journal.transaction() as db:
                        while not db.execute("""SELECT 1 FROM swarm_slots WHERE state='queued'
                            AND member=2 AND provider=? AND request_stream IS NOT NULL""", (held_route,)).fetchone():
                            assert child.poll() is None and time.monotonic() < deadline
                            time.sleep(.025)
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.communicate(timeout=10)
                scheduler.finish("held-slot", "completed")
        elif sent:
            child = subprocess.Popen(
                [str(entry), "--config", str(config), *launch], cwd=workspace, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                assert model.waiting.wait(40)
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=10)
                model.proceed.set()
        elif steer:
            from wairu.sessions.swarm_inbox import read_message, submit_message
            from wairu.sessions.swarm_receipts import read_swarm

            with ThreadPoolExecutor(max_workers=1) as executor:
                pending = executor.submit(command, *launch, cut=True)
                try:
                    assert model.waiting.wait(35)
                    [opened] = journal.streams(str(workspace), "swarm")
                    active = read_swarm(journal, str(workspace), opened["id"])
                    queued = submit_message(
                        journal, str(workspace), active["session_id"], opened["id"], 2, 1, "owner-steer", instruction,
                    )
                finally:
                    model.proceed.set()
                pending.result(timeout=75)
        elif context_live:
            live_roster = command(*launch)
        else:
            command(*launch, cut=True)
        assert (checkout / "assigned.txt").read_text() == (
            "state=pending\n" if boundary in ("approval", "model", "steered-model") or (pool_input and model.phases < patch_phase)
            else "state=done\n"
        )
        stopped_at = (
            final_phase if boundary == "final" or (context_live and not context_stopped)
            else final_phase - 1 if context_retry else patch_phase + sent
        )
        assert 0 < model.phases < final_phase if pool_input else model.phases == stopped_at
        [batch] = command("swarm", "list")
        if skip_successful_reflection:
            config.write_text(config.read_text().replace(evidence_context, full_context, 1))
            if custom_guidance:
                spell.write_text(spell.read_text().replace("Original writer", "Updated writer"))
        generation = 2
        if context_live:
            roster, generation = live_roster, 1
        elif boundary in {"approval", "context-cut", "context-local-cut", "context-excerpt-cut", "pool-input-cut"}:
            _, writer_action = command("swarm", "recovery", batch["id"])["workers"]
            assert writer_action["action"] == "resume" and writer_action["retry_unknown"] is False
            if pool_input:
                assert writer_action["pool_input_preflight"]["instance"] == "restricted"
            roster = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "2")
        elif interrupted_verification:
            _, writer_action = command("swarm", "recovery", batch["id"])["workers"]
            assert writer_action["retry_unknown"] is needs_resend_authority
            retry = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "2")
            if needs_resend_authority:
                if not guarded:
                    assert "Ineligible swarm members" in command(*retry, expected=2)
                retry += ("--retry-unknown",)
            else:
                assert "never sent" in writer_action["reason"]
            command(*retry, cut=True, cut_boundary="recovery")
            assert model.phases == stopped_at
            if needs_resend_authority:
                recovery = command("swarm", "recovery", batch["id"])
                _, writer_action = recovery["workers"]
                assert writer_action["action"] == "resume" and writer_action["retry_unknown"] is False
                assert any(
                    choice["action"] == "resume" and choice["members"] == [2] and choice["retry_unknown"] is False
                    for choice in recovery["choices"]
                )
            roster = command("swarm", "resume", batch["id"], "--generation", "2", "--member", "2")
            generation = 3
        else:
            if pooled:
                original_config = config.read_text()
                recorded_attempts = ledger.status(budget, attempts=True)["attempts"]
                requests_before = len(model.requests)
                try:
                    config.write_text(original_config.replace("/fallback/v1", "/changed/v1"))
                    refused = command("swarm", "resume", batch["id"], "--generation", "1",
                                      "--retry-unknown", "--member", "2", expected=2)
                    assert "pool membership" in refused
                    assert len(model.requests) == requests_before
                    assert ledger.status(budget, attempts=True)["attempts"] == recorded_attempts
                finally:
                    config.write_text(original_config)
            roster = command("swarm", "resume", batch["id"], "--generation", "1", "--retry-unknown", "--member", "2")
        reader, writer = roster["members"]
        if context_stopped:
            assert reader["state"] == "completed" and writer["state"] == "failed"
            assert writer["result"]["recovery_state"] == "context_recovery_stopped"
            assert writer["result"]["worktree_writes"] == 1 and (checkout / "assigned.txt").read_text() == "state=done\n"
            _, action = command("swarm", "recovery", batch["id"])["workers"]
            assert action["action"] is None
            assert action["worktree_writes"] == 1
            assert action["inspect_context"] == f"wairu swarm timeline {batch['id']} --member 2 --tree"
            assert action["export_patch"] == f"wairu swarm diff {batch['id']} 2 --generation 1 --patch"
            usage = command("swarm", "usage", batch["id"], "--attempts", "--member", "2")
            expected_requests = final_phase if cap_only else final_phase + 2
            assert len(model.requests) == expected_requests and not model.failures
            if cap_only:
                [refusal] = [row for row in usage["attempts"] if row.get("reason") == "phase_input_limit"]
                assert refusal["state"] == "not_sent" and refusal["usage"] is None
                assert refusal["source"] == "stream_step" and refusal["darwin_phase"] == "cognitive.think"
                assert writer["engine_policy"]["max_phase_input_tokens"] == (12000 if pool_exhausted else 3000)
                assert "retry_history_iterations" not in writer["engine_policy"]
                assert "pinned input cap" in action["reason"] and "retry excerpts" not in action["reason"]
                timeline = command("swarm", "timeline", batch["id"], "--member", "2")
                [local] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.context_rejected"]
                assert local["request_not_sent"] is True
                context = local["context_rejection"]
                assert context["input_tokens"] > context["input_limit"] == (2800 if pool_exhausted else 3000)
                if pool_exhausted:
                    [member_refusal] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.pool_input_refused"]
                    assert member_refusal["context_rejection"] == context
                    assert context["context_window"] == 3824 and context["reserved_tokens"] == 1024
                    assert not any(row["path"].startswith("/fallback/") for row in model.requests)
                if guarded:
                    charges = ledger.status(budget, attempts=True)["attempts"]
                    assert len(charges) == expected_requests and all(row["state"] == "settled" for row in charges)
            else:
                assert "retry excerpts" in action["reason"]
                assert sum(row.get("phase_state") == "context_rejected" for row in usage["attempts"]) == 2

            (checkout / "other.txt").write_text("operator's later change\n")
            patch_args = ("swarm", "diff", batch["id"], "2", "--generation", "1", "--patch")
            code, expired, patch, stderr = fixture.invoke(
                entry, ["--config", str(config), *patch_args], env, workspace, 40,
            )
            assert not expired and code == 0, stderr.decode()
            assert b"assigned.txt" in patch and b"other.txt" not in patch and str(checkout).encode() not in patch
            export = tmp_path / "recorded-edit.patch"
            export.write_bytes(patch)
            adopter = tmp_path / "adopter"
            fixture.git(workspace, "worktree", "add", "--detach", str(adopter), "HEAD")
            fixture.git(adopter, "apply", "--check", str(export))
            fixture.git(adopter, "apply", str(export))
            assert (adopter / "assigned.txt").read_bytes() == b"state=done\n"
            assert (adopter / "other.txt").read_bytes() == b"untouched\n"
            assert (checkout / "other.txt").read_text() == "operator's later change\n"
            assert "byte limit" in command(*patch_args, "--max-bytes", "1", expected=2)
            (checkout / "assigned.txt").write_text("later edited target\n")
            assert "differs from its recorded post-image" in command(*patch_args, expected=2)
            assert len(model.requests) == expected_requests
            return
        assert reader["state"] == writer["state"] == "completed", writer
        assert writer["required_edit"] is True and "required_edit" not in reader
        if guarded:
            spend = command("budget", "show", budget, "--attempts")
            charges = spend["attempts"]
            prefix = f"swarm/{batch['id']}/generation/"
            assert {row["owner"].split("/")[-1] for row in charges} == {"1", "2"}
            assert all(row["owner"].startswith(prefix) for row in charges)
            assert sum(row["state"] == "settled" for row in charges) == final_phase + 1
            assert sum(row["state"] in {"started", "unknown"} for row in charges) == (
                int(sent) + int(pooled and not pool_input) + int(context_retry and not context_limit)
            )
        if pooled and not pool_input:
            pool = writer["requested_route"]["pool"]
            assert pool["name"] == "writer" and all(offer.get("destination_revision") for offer in pool["offers"])
            usage = command("swarm", "usage", batch["id"], "--attempts", "--member", "2")
            [rejected] = [row for row in usage["attempts"]
                          if row["state"] == "unknown" and row["phase_state"] == "unconfirmed"]
            assert rejected["configured_instance"] == "deepseek" and rejected["phase_state"] == "unconfirmed"
            attempt = [row for row in usage["attempts"] if row["start_sequence"] == rejected["start_sequence"]]
            if fallback_queued:
                assert attempt == [rejected]
            else:
                assert {row["configured_instance"] for row in attempt} == {"deepseek", "fallback"}
                assert {row["state"] for row in attempt} == {"unknown", "started" if sent else "settled"}
                assert len({row["id"] for row in attempt}) == 2
        assert reader["engine"] == "lite" and writer["engine"] == "darwin"
        assert writer["engine_policy"]["compact_context"] is skip_successful_reflection
        if context_excerpt:
            assert writer["engine_policy"]["retry_excerpt_keep_tail"] is keep_retry_tail
        assert writer["engine_policy"]["post_edit_evidence_paths"] == (8 if skip_successful_reflection else 0)
        assert writer["engine_policy"]["max_calls_per_reply"] == (4 if skip_successful_reflection else 1)
        if not guarded:
            assert roster["worker_compaction"] == "literal"
        assert reader.get("generation", 1) == 1 and writer.get("generation", 1) == generation
        assert writer["result"]["worktree_writes"] == 1 and model.phases == final_phase + sent
        transcript = writer["result"]["transcript"]
        assert transcript["messages"] == (9 if steer else 8) and transcript["session_id"] == writer["result"]["session_id"]
        assert writer["result"]["worktree_checkpoint"]["head"] == fixture.git(workspace, "rev-parse", "HEAD").strip()
        assert (workspace / "assigned.txt").read_text() == "state=pending\n"
        assert (checkout / "other.txt").read_bytes() == (workspace / "other.txt").read_bytes()
        events = [
            event for stream in journal.streams(str(workspace), "swarm-turn")
            for event in journal.replay(str(workspace), "swarm-turn", stream["id"])
        ]
        openings = {event["body"]["worker"]["member"]: event["body"]
                    for event in events if event["kind"] == "turn.opened"}
        if not guarded:
            assert openings[1]["compaction"]["rolling_threshold_tokens"] == 24_000
        assert "compaction" not in openings[2]
        recovered = [event["body"] for event in events if event["kind"] == "tool.result"
                     and event["body"]["result"]["tool_name"] == "patch_file"]
        assert len(recovered) == 1 and recovered[0]["result"].get("recovery") == (
            "post_image_observed" if boundary == "effect" else None
        )
        if boundary == "approval":
            call_id = recovered[0]["result"]["call_id"]
            assert sum(event["kind"] == "approval.decided" and event["body"]["call_id"] == call_id
                       for event in events) == 1
            assert sum(event["kind"] == "effect.started" and event["body"]["call_id"] == call_id
                       for event in events) == 1
        timeline = command("swarm", "timeline", batch["id"], "--member", "2")
        phases = [event for event in timeline["worker_events"]
                  if event.get("darwin_phase") and event["kind"] == "attempt.started"]
        resumed = [event for event in timeline["worker_events"] if event.get("provider_reply_recovered")]
        assert len(phases) == final_phase + interrupted_verification + context_retry + pool_input
        assert [event["darwin_phase"] for event in phases[:2]] == [
            "cognitive.plan", "cognitive.think",
        ]
        if guarded:
            assert all(type(event.get("darwin_spend_available")) is int for event in phases)
        assert [event["darwin_budget"] for event in phases if "darwin_budget" in event] == (
            [{"tool_positions": 8 - phase, "later_model_requests": 14 - phase} for phase in range(2, 6)]
            if show_budget else []
        )
        assert len([event for event in phases if event["darwin_phase"] == "cognitive.reflect"]) == (
            0 if skip_successful_reflection else 3
        )
        recovered_phase = {"model": [phases[patch_phase - 1]["sequence"]], "final": [phases[-1]["sequence"]]}
        expected_recovered = [phases[patch_phase - 1]["sequence"]] if steer else recovered_phase.get(boundary, [])
        assert [event["original_attempt_sequence"] for event in resumed] == expected_recovered
        if scoped:
            [reserved] = [phase for phase in phases if "darwin_reserved_edit_tools" in phase]
            assert reserved["step"] == patch_phase - 1
            assert reserved["darwin_edit_correction_source"]["rows"] == 1
        if steer:
            delivery = read_message(journal, str(workspace), roster["session_id"], batch["id"], sequence=queued["sequence"])
            assert delivery["delivery"] == {
                "state": "delivered", "confirmed_generation": 1, "latest": {"generation": 1, "state": "delivered"},
            }
            [steered] = [event["body"] for event in events if event["kind"] == "attempt.started"
                         and event["body"].get("guarded_input")]
            assert steered["step"] == patch_phase - 1
            assert steered["guarded_input"]["sequence"] == queued["sequence"]
            assert phases[patch_phase - 1]["inbox_delivery"]["entries"][0]["state"] == "delivered"
        if pool_input:
            [refusal] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.pool_input_refused"]
            assert refusal["request_not_sent"] and refusal["context_refused_route"]["configured_instance"] == "restricted"
            assert refusal["step"] == final_phase - 1
            assert refusal["context_rejection"]["input_tokens"] > refusal["context_rejection"]["input_limit"]
            assert refusal["context_rejection"]["reserved_tokens"] == 1024
            assert refusal["context_rejection"]["input_limit"] == 2800
            usage = command("swarm", "usage", batch["id"], "--attempts", "--member", "2")
            [unsent] = [row for row in usage["attempts"] if row.get("reason") == "phase_input_limit"]
            assert unsent["state"] == "not_sent" and unsent["configured_instance"] == "restricted" and unsent["usage"] is None
            assert any(row["provider"] == "deepseek" and row.get("tariff_provider") == "restricted" for row in usage["attempts"])
            assert any(row["path"].startswith("/fallback/") for row in model.requests)
            [retried] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.undispatched_retry"]
            assert retried["original_attempt_sequence"] == refusal["original_attempt_sequence"]
        evidence_reads = [0, 0, 1] if interrupted_verification else ([0, 1] if skip_successful_reflection else [])
        if pool_input:
            evidence_reads.append(1)
        if context_retry:
            evidence_reads += [1]
            [rejection] = [event for event in events if event["kind"] == "attempt.context_rejected"]
            assert rejection["body"]["retry_history"] is True
            original, reduced = phases[-2:]
            assert reduced["darwin_context_retry"] == rejection["seq"]
            assert reduced["darwin_context"]["user_bytes"] < original["darwin_context"]["user_bytes"]
            usage = command("swarm", "usage", batch["id"], "--attempts", "--member", "2")
            if context_limit:
                [denied] = [row for row in usage["attempts"] if row.get("reason") == "phase_input_limit"]
                assert denied["state"] == "not_sent" and denied["usage"] is None
                assert writer["engine_policy"]["max_phase_input_tokens"] == 3000
                assert writer["engine_policy"]["retry_history_iterations"] == 1
                assert rejection["body"]["request_not_sent"] is True
                limit = rejection["body"]["rejection"]
                assert limit["input_tokens"] > limit["input_limit"] == 3000
                [projected] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.context_rejected"]
                assert projected["request_not_sent"] is True and projected["context_rejection"]["input_limit"] == 3000
                assert len(model.requests) == final_phase + 1 + int(pooled)
            else:
                [denied] = [row for row in usage["attempts"] if row.get("phase_state") == "context_rejected"]
                assert denied["unconfirmed_hold"] > 0 and denied["usage"] is None
            if pooled:
                [charge] = [row for row in usage["attempts"] if row.get("start_sequence") == reduced["sequence"]]
                assert charge["configured_instance"] == denied["configured_instance"]
        assert [event["darwin_edit_evidence"]["read_backs"] for event in phases if "darwin_edit_evidence" in event] == evidence_reads
        if interrupted_verification:
            kind = "attempt.owner_retry" if needs_resend_authority else "attempt.capacity_retry"
            [retry] = [event for event in timeline["worker_events"] if event["kind"] == kind]
            original, replacement = phases[verify_phase - 1:verify_phase + 1]
            assert original["sequence"] == retry["original_attempt_sequence"]
            assert replacement["retry_sequence"] == retry["sequence"]
            assert replacement["darwin_context"] == original["darwin_context"]
            if guarded:
                assert replacement["darwin_spend_available"] == original["darwin_spend_available"]
            if needs_resend_authority:
                assert retry["retry_generation"] == 2
            usage = command("swarm", "usage", batch["id"], "--attempts", "--member", "2")
            [retired] = [row for row in usage["attempts"] if row.get("start_sequence") == original["sequence"]
                         and (not sent or not pooled or row.get("configured_instance") == "fallback")]
            assert retired.get("phase_state", retired["state"]) == ("unconfirmed" if needs_resend_authority else "not_sent")
            assert retired["usage"] is None
            if needs_resend_authority and guarded:
                assert retired["source"] == "ledger" and retired["unconfirmed_hold"] > 0
                [retried] = [row for row in usage["attempts"] if row.get("start_sequence") == replacement["sequence"]]
                assert retried["state"] == "settled" and retried["id"] != retired["id"]
        preview = command("swarm", "commit", batch["id"], "2", "--json")
        assert preview["state"] == "ready" and preview["sha256"]
        assert not model.failures
        if steer or (pooled and boundary == "model"):
            fixture.git(workspace, "config", "user.name", "Fixture")
            fixture.git(workspace, "config", "user.email", "fixture@invalid")
            committed = command("swarm", "commit", batch["id"], "2", "--apply", preview["sha256"], "--json")
            followed = command("swarm", "follow", writer["agent_id"], "Extend the verified file with a marker",
                               "--engine", "darwin", "--require-edit")
            assert followed["state"] == "completed", followed
            [member] = followed["members"]
            assert member["agent_id"] == writer["agent_id"] and member["source_id"] == writer["id"]
            assert member["engine"] == "darwin" and member["engine_policy"]["reflection_mode"] == "on_failure"
            assert "text" not in member["engine_policy"]["follow_history"]
            assert member["result"]["transcript"]["messages"] > transcript["messages"]
            assert member["result"]["worktree_checkpoint"]["head"] == committed["head"]
            assert (checkout / "assigned.txt").read_text() == "state=done\nmarker=verified\n"
            assert model.follow_phases == 4 and not model.failures
            if pooled:
                assert followed["budget_id"] == budget and member["requested_route"] == writer["requested_route"]


@pytest.mark.parametrize("mode", [
    "inspection-allowance", "narrowed-correction", "current-page", "stale-page", "over-limit", "prescoped-page",
])
def test_required_darwin_edit_reserves_a_tool_position_from_inspections(tmp_path, mode):
    from llmcore.agents.cognitive.hosted_replay import HostedProposalRejection

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot

    narrow = mode != "inspection-allowance"
    prescoped = mode == "prescoped-page"
    expect_page = mode in {"current-page", "prescoped-page"}
    excerpt_chars = 200 if expect_page or mode == "stale-page" else 3 if mode == "over-limit" else 0
    write_phase = 3 if prescoped else 4
    final_phase = write_phase + (1 if narrow else 2)
    if narrow and "allowed_tools" not in HostedProposalRejection.model_fields:
        pytest.skip("requires the hosted correction tool subset")
    if prescoped and not _supports_reserved_edit_scope():
        pytest.skip("requires per-request hosted tool selection")
    entry = Path(sys.executable).with_name("wairu")
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    (origin / "assigned.txt").write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")

    class Writer:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = threading.Lock()

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if phase == 1:
                return "Plan:\n1. Read the assigned file.\n2. Update and verify it.\nReasoning:\nScoped change."
            if phase == 2 and narrow:
                assert "positions available for inspections before the required edit: 1" in text
                return "read", "read_file_lines", {"path": "assigned.txt"}
            if phase == 3 and narrow and not prescoped:
                assert "positions available for inspections before the required edit: 0" in text
                if mode == "stale-page":
                    (checkout / "assigned.txt").write_text("external update\n")
                return "unneeded", "glob", {"pattern": "*"}
            if phase == 2:
                assert "positions available for inspections before the required edit: 2" in text
                return [(f"unneeded-{i}", "glob", {"pattern": "*"}) for i in range(3)]
            if phase == 3 and not prescoped:
                assert "before any call executed" in text
                assert "Only 2 tool positions are available for inspections before the required edit" in text
                return "read", "read_file_lines", {"path": "assigned.txt"}
            if phase == write_phase:
                if narrow:
                    if prescoped:
                        assert "positions available for inspections before the required edit: 0" in text
                        assert "The preceding native tool proposal was rejected" not in text
                    else:
                        assert "Only 0 tool positions are available for inspections before the required edit" in text
                        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                        [batch] = journal.streams(str(origin), "swarm")
                        snapshot = swarm_watch_snapshot(journal, str(origin), batch["id"])
                        [worker] = snapshot["members"]
                        activity = worker["activity"]
                        rejection = activity["previous_tool_rejection"]
                        assert activity["phase"] == "model_request" and rejection["reason"] == "tool_attempt_limit"
                        assert rejection["proposal_at"] < activity["at"] and rejection["repair"]
                        assert "tool attempt limit" in format_swarm_watch(snapshot)
                    assert {tool["function"]["name"] for tool in wire["tools"]} == {"patch_file", "edit_file", "patch_files"}
                    marker = "Verified numbered source for this edit decision."
                    assert (marker in text) is expect_page
                    if expect_page:
                        page = json.loads(text.split(marker, 1)[1].splitlines()[1])
                        assert page["path"] == "assigned.txt"
                        assert page["first_line"] == 1
                        assert page["lines"] == ["1|pending"]
                        assert page["revision"] == byte_revision(b"pending\n")
                    if mode == "stale-page":
                        (checkout / "assigned.txt").write_text("pending\n")
                else:
                    assert "positions available for inspections before the required edit: 1" in text
                return "write", "patch_file", {
                    "path": "assigned.txt", "old_string": "pending", "new_string": "done",
                    "expected_revision": byte_revision(b"pending\n"),
                }
            if phase == 5 and not narrow:
                assert "positions available for inspections before the required edit" not in text
                return "verify", "read_file_lines", {"path": "assigned.txt"}
            assert phase == final_phase and not wire.get("tools")
            return "Final Answer: The verified file contains done. GOAL_COMPLETE"

    model = Writer()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        with profile.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n")
            stream.write(f"\n[wairu.swarm_darwin]\nmax_tool_attempts={2 if narrow else 3}\nreserve_edit_tool_positions=1\n")
            stream.write(f"edit_correction_excerpt_chars={excerpt_chars}\n")
            stream.write("edit_correction_max_paths=0\n")
            stream.write(f"scope_reserved_edit_decisions={json.dumps(prescoped)}\n")
            stream.write("narrow_excess_inspection_corrections=true\n")

        def command(*args):
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], *args], env, origin, 75)
            assert code == 0 and not expired, (out + err).decode(errors="replace")
            return json.loads(out)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt")
        report = command("swarm", "run", "--task", "Update assigned.txt", "--worktree", f"1={assignment['assignment']}",
                         "--member-engine", "1=darwin", "--model", f"deepseek:{fixture.MODEL}", "--require-edit", "1")
        assert report["state"] == "completed", report
        assert report["members"][0]["result"]["worktree_writes"] == 1
        timeline = command("swarm", "timeline", report["batch_id"], "--member", "1")
        usage = command("swarm", "usage", report["batch_id"], "--member", "1")

    assert (checkout / "assigned.txt").read_text() == "done\n"
    assert len(model.requests) == final_phase and not model.failures
    events = timeline["worker_events"]
    assert [event["tool"] for event in events if event["kind"] == "tool.result"] == [
        "read_file_lines", "patch_file", *([] if narrow else ["read_file_lines"]),
    ]
    rejected = [event for event in events if event.get("darwin_proposal_rejection")]
    scopes = [event["darwin_reserved_edit_tools"] for event in events if "darwin_reserved_edit_tools" in event]
    editors = ["edit_file", "patch_file", "patch_files"]
    if prescoped:
        assert not rejected and scopes == [editors]
        assert "tool_proposal_rejections" not in usage
    else:
        [attempt] = rejected
        assert scopes == ([editors] if narrow else [])
        if narrow:
            [correction] = [event for event in events if "darwin_reserved_edit_tools" in event]
            assert correction["darwin_repair_of"] == attempt["step"] + 1
        assert attempt["darwin_proposal_rejection"]["status"] == "tool_attempt_limit"
        assert attempt["darwin_proposal_rejection"].get("allowed_tools", []) == (editors if narrow else [])
        assert attempt["proposed_tools"] == 0
        assert usage["tool_proposal_rejections"] == {
            "count": 1, "inline_repair_admissions": 1, "by_reason": {"tool_attempt_limit": 1},
            "by_tool": [{"tool": "unspecified", "reasons": {"tool_attempt_limit": 1}}],
        }
    packets = [event["darwin_edit_correction_source"] for event in events if "darwin_edit_correction_source" in event]
    if expect_page:
        [packet] = packets
        read = next(event for event in events if event.get("tool") == "read_file_lines")
        assert packet["receipt"] == read["sequence"]
        assert packet["range"] == 0 and packet["rows"] == 1
        assert set(packet) == {"receipt", "range", "rows", "content_sha256"}
    else:
        assert not packets


@pytest.mark.parametrize(
    ("enabled", "read_path", "scoped", "inline"),
    [
        (True, "assigned.txt", True, None),
        (False, "assigned.txt", False, None),
        (True, "reference.txt", False, None),
        (True, "assigned.txt", True, "promise"),
        (True, "assigned.txt", True, "unchanged"),
        (True, "assigned.txt", True, "exhausted"),
        (True, "assigned.txt", True, "escalation"),
    ],
    ids=["resume-editor-correction", "disabled", "read-only-evidence", "inline-promise",
         "inline-unchanged", "inline-exhausted", "inline-escalation"],
)
def test_over_budget_darwin_inspections_narrow_only_after_an_owned_read(tmp_path, enabled, read_path, scoped, inline):
    from llmcore.agents.cognitive.hosted_replay import HostedProposalRejection

    if "allowed_tools" not in HostedProposalRejection.model_fields:
        pytest.skip("requires the hosted correction tool subset")
    entry = Path(sys.executable).with_name("wairu")
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    source = b"state=pending\n"
    (origin / "assigned.txt").write_bytes(source)
    (origin / "reference.txt").write_text("Reference\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    editors = {"edit_file", "patch_file", "patch_files"}
    catalog = editors | {"glob", "grep", "read_file_lines"}
    first_editor_phase = 4 if scoped else 3
    stops = inline in {"exhausted", "escalation"}
    edit_phase = first_editor_phase + int(inline is not None)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            names = {tool["function"]["name"] for tool in wire.get("tools", [])}
            if phase == 1:
                return "first-read", "read_file_lines", {"path": read_path}
            if 2 <= phase < first_editor_phase:
                assert names == catalog
                return [(f"excess-{phase}-{index}", "glob", {"pattern": f"{index}*"}) for index in range(2)]
            if phase == first_editor_phase:
                assert "Only 1 tool positions are available for inspections" in wire["messages"][-1]["content"]
                assert names == (editors if scoped else catalog)
                if inline == "promise":
                    return "I will update the file."
                if inline == "exhausted":
                    return ""
                if inline == "escalation":
                    return "Final Answer: NEEDS_ESCALATION: The target value requires an owner decision."
                if inline == "unchanged":
                    return "unchanged", "patch_file", {
                        "path": "assigned.txt", "old_string": "pending", "new_string": "pending",
                        "expected_revision": byte_revision(source),
                    }
            if phase == edit_phase:
                if inline:
                    assert names == editors
                    assert ("replacement text is identical" if inline == "unchanged" else
                            "The required edit is still pending") in wire["messages"][-1]["content"]
                return "edit", "patch_file", {
                    "path": "assigned.txt", "old_string": "pending", "new_string": "done",
                    "expected_revision": byte_revision(source),
                }
            if phase == edit_phase + 1:
                assert names == catalog
                return "verify", "read_file_lines", {"path": "assigned.txt"}
            assert phase == edit_phase + 2 and not names
            return "Final Answer: I verified the new state. GOAL_COMPLETE"

    cut_status = "required_edit_pending" if inline else "tool_attempt_limit"
    cut = f"CUT_STATUS = {cut_status!r}\n" + """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

save = RecordedWorkerTurn.add
async def commit_then_cut(self, kind, key, **body):
    result = await save(self, kind, key, **body)
    rejection = body.get("darwin_reply", {}).get("proposal_rejection") or {}
    if (kind == "attempt.settled" and rejection.get("status") == CUT_STATUS
        and rejection.get("allowed_tools")):
        os._exit(76)
    return result

RecordedWorkerTurn.add = commit_then_cut
main()
"""
    model = Writer()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        config = profile.read_text() + (
            f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
            "\n[wairu.swarm_darwin]\nplanning_mode=\"on_failure\"\nreflection_mode=\"on_failure\"\n"
            "max_tool_attempts=3\nreserve_edit_tool_positions=1\nrevision_context_paths=2\n"
            f"max_proposal_repairs={3 if inline and not stops else 2}\nfinalize_on_tool_limit=true\n"
            f"narrow_excess_inspection_corrections={json.dumps(enabled)}\n"
            f"correct_inline_edit_proposals={json.dumps(inline is not None)}\n"
        )
        profile.write_text(config)

        def command(*args):
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], *args], env, origin, 65)
            assert not expired and code == 0, (model.failures, out, err)
            return json.loads(out)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt")
        args = ("swarm", "run", "--task", "Update and verify the assigned state", "--worktree",
                f"1={assignment['assignment']}", "--member-engine", "1=darwin",
                "--model", f"deepseek:{fixture.MODEL}", "--require-edit", "1")
        if scoped and not stops:
            code, expired, out, err = fixture.invoke(sys.executable, ["-B", "-c", cut, *flags[:2], *args], env, origin, 65)
            assert not expired and code == 76, (model.failures, out, err)
            assert len(model.requests) == first_editor_phase - int(inline is None)
            assert (checkout / "assigned.txt").read_bytes() == source
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [saved] = journal.streams(str(origin), "swarm")
            profile.write_text(config.replace("narrow_excess_inspection_corrections=true",
                                              "narrow_excess_inspection_corrections=false").replace(
                                                  "correct_inline_edit_proposals=true",
                                                  "correct_inline_edit_proposals=false"))
            batch = command("swarm", "resume", saved["id"], "--generation", "1", "--member", "1")
        else:
            batch = command(*args)
        assert batch["state"] == ("completed" if not stops else "partial"), batch
        events = command("swarm", "timeline", batch["batch_id"], "--member", "1")["worker_events"]

    assert len(model.requests) == (first_editor_phase if stops else edit_phase + 2) and not model.failures
    assert (checkout / "assigned.txt").read_text() == ("state=pending\n" if stops else "state=done\n")
    rejected = [row for row in events if row.get("darwin_proposal_rejection")]
    corrected = inline in {"promise", "unchanged", "exhausted"}
    assert [row["darwin_proposal_rejection"]["status"] for row in rejected] == [
        *(["tool_attempt_limit"] * (2 if scoped else 1)),
        *(["required_edit_pending"] if corrected else []),
    ]
    assert all(row["proposed_tools"] == 0 for row in rejected)
    offered = [set(row["darwin_proposal_rejection"].get("allowed_tools", ())) for row in rejected]
    assert offered == ([set(), editors] if scoped else [set()]) + ([editors] if corrected else [])
    assert [row["tool"] for row in events if row["kind"] == "tool.result"] == [
        "read_file_lines", *([] if stops else ["patch_file", "read_file_lines"]),
    ]


@pytest.mark.parametrize("proposal", ["identical-group", "promise", "explicit-blocker"])
def test_reserved_darwin_edit_corrects_without_spending_the_edit_position(tmp_path, proposal):
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu")
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    source = b"state=pending\n"
    (origin / "assigned.txt").write_bytes(source)
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    revision = byte_revision(source)
    correct = proposal != "explicit-blocker"

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            if phase == 1:
                return "read-first", "read_file_lines", {"path": "assigned.txt"}
            if phase == 4:
                assert not wire.get("tools")
                return "Final Answer: Updated the assigned file. GOAL_COMPLETE"
            assert {tool["function"]["name"] for tool in wire["tools"]} == {"patch_file", "edit_file", "patch_files"}
            if phase == 2:
                if proposal == "explicit-blocker":
                    return "Final Answer: NEEDS_ESCALATION: The new state needs an owner decision."
                if proposal == "promise":
                    return "Final Answer: I will make the edit in a later turn."
                return "unchanged", "patch_files", {"files": [
                    {"path": "assigned.txt", "expected_revision": revision, "edits": [{"old": "pending", "new": "pending"}]},
                ]}
            assert phase == 3 and correct
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            assert "rejected before any call executed" in text
            assert ("replacement text is identical" if proposal == "identical-group" else "The required edit is still pending") in text
            return "edit", "patch_file", {
                "path": "assigned.txt", "old_string": "pending", "new_string": "done", "expected_revision": revision,
            }

    model = Writer()
    launcher = [sys.executable, "-B", "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

save = RecordedWorkerTurn.add
async def cut(self, kind, key, **extra):
    result = await save(self, kind, key, **extra)
    if kind == 'attempt.settled' and extra.get('darwin_reply', {}).get('proposal_rejection', {}).get('status') == 'required_edit_pending':
        os._exit(76)
    return result

RecordedWorkerTurn.add = cut
main()
"""]
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        config = profile.read_text() + (
            f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
            "\n[wairu.swarm_darwin]\nplanning_mode=\"on_failure\"\nreflection_mode=\"on_failure\"\n"
            "max_tool_attempts=2\nreserve_edit_tool_positions=1\nscope_reserved_edit_decisions=true\n"
            "max_proposal_repairs=2\nfinalize_on_tool_limit=true\ncorrect_reserved_edit_proposals=true\n"
        )
        profile.write_text(config)

        def command(*args):
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], *args], env, origin, 65)
            assert not expired and code == 0, (model.failures, out, err)
            return json.loads(out)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt")
        launch = [*flags[:2], "swarm", "run", "--task", "Update the assigned state", "--worktree", f"1={assignment['assignment']}",
                  "--member-engine", "1=darwin", "--model", f"deepseek:{fixture.MODEL}", "--require-edit", "1"]
        code, expired, out, err = fixture.invoke(launcher[0], [*launcher[1:], *launch], env, origin, 65)
        assert not expired and code == (76 if correct else 0), (model.failures, out, err)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(origin), "swarm")
        assert (checkout / "assigned.txt").read_bytes() == source
        assert len(model.requests) == 2
        if correct:
            profile.write_text(config.replace("correct_reserved_edit_proposals=true", "correct_reserved_edit_proposals=false"))
            result = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
            assert result["state"] == "completed", result
            assert len(model.requests) == 4
            assert (checkout / "assigned.txt").read_text() == "state=done\n"
        events = command("swarm", "timeline", batch["id"], "--member", "1")["worker_events"]
    assert not model.failures
    assert [row["tool"] for row in events if row["kind"] == "tool.result"] == [
        "read_file_lines", *(["patch_file"] if correct else []),
    ]
    assert sum(row["kind"] == "turn.opened" for row in events) == 1
    rejected = [row["darwin_proposal_rejection"] for row in events if "darwin_proposal_rejection" in row]
    assert [row["status"] for row in rejected] == (["required_edit_pending"] if correct else [])


@pytest.mark.parametrize(("scenario", "engine"), [
    (scenario, engine)
    for scenario in ("resume", "stale-draft", "blocker", "missing-path", "failed-check")
    for engine in ("darwin", "lite", "darwin-host-finish", "darwin-host-cutoff")
] + [("closed-cutoff", "darwin-host-cutoff"), ("offline-closed-cutoff", "darwin-host-cutoff"),
     ("offline-before-report", "darwin-host-finish"), ("offline-archive-outage", "darwin-host-cutoff"),
     ("offline-archive-report", "darwin")] + [
    (scenario, engine) for scenario in ("offline-report", "offline-marked") for engine in ("darwin", "lite")
])
def test_writer_can_complete_an_unmarked_report_from_its_checked_draft(tmp_path, monkeypatch, engine, scenario):
    from wairu.sessions.journal import SessionJournal

    host_finish = engine == "darwin-host-finish"
    host_cutoff = engine == "darwin-host-cutoff"
    offline = scenario.startswith("offline-")
    archive_outage = scenario.startswith("offline-archive-")
    marked = scenario == "offline-marked"
    clipped_tool = host_cutoff and scenario in {"resume", "offline-closed-cutoff"}
    if host_finish or host_cutoff:
        engine = "darwin"
    if clipped_tool:
        from llmcore import LLMCore

        if not hasattr(LLMCore, "can_recover_guarded_tool_cutoff"):
            pytest.skip("Installed llmcore predates guarded DeepSeek tool cutoff receipts")
    command_timeout = 155 if host_cutoff else 65
    entry = Path(sys.executable).with_name("wairu")
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    source = b"state=pending\n"
    (origin / "assigned.txt").write_bytes(source)
    (origin / "neighbour.txt").write_text("unchanged\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    check = tmp_path / "checks.toml"
    ran = tmp_path / "verifier-runs.txt"
    expected = "state=other\n" if scenario == "failed-check" else "state=done\n"
    script = (f"from pathlib import Path\nwith Path({str(ran)!r}).open('a') as log: print('ran', file=log)\n"
              f"assert Path('assigned.txt').read_text() == {expected!r}\n")
    check.write_text(f'version=1\n[[checks]]\nname="state-check"\ntimeout_seconds={25 if host_cutoff else 10}\nargv='
                     + json.dumps([sys.executable, "-B", "-c", script]) + "\n")
    cut_after_close = ((not host_cutoff and scenario in {"resume", "stale-draft"})
                       or scenario == "closed-cutoff" or (offline and not archive_outage))
    cut_after_check = host_finish and scenario in {"resume", "blocker"}
    cut_after_cutoff = host_cutoff and scenario in {"resume", "stale-draft"}
    report = "I updated the assigned file."
    owner_instruction = "Before reporting, check whether any owner action is still required."
    if host_cutoff:
        complete = fixture.completion

        def clip_report(wire, answer):
            proposal = isinstance(answer, tuple) and answer[0] == "clipped-rewrite"
            mime, payload = complete(wire, answer, fragment_tools=proposal)
            if proposal:
                prefix, tail, terminal = payload.split("\n\n", 2)
                assert mime == "text/event-stream" and '"arguments"' in tail and '"finish_reason": "tool_calls"' in terminal
                return mime, prefix + "\n\n" + terminal.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
            if isinstance(answer, str) and answer.startswith("Final Answer:"):
                assert mime == "text/event-stream" and '"finish_reason": "stop"' in payload
                return mime, payload.replace('"finish_reason": "stop"', '"finish_reason": "length"')
            return mime, payload

        monkeypatch.setattr(fixture, "completion", clip_report)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            if phase == 1:
                return "read-assignment", "read_file_lines", {"path": "assigned.txt"}
            if phase == 2:
                return "edit-assignment", "patch_file", {
                    "path": "assigned.txt", "old_string": "pending", "new_string": "done",
                    "expected_revision": byte_revision(source),
                }
            assert phase == 3 and bool(wire.get("tools")) == clipped_tool
            if clipped_tool:
                return "clipped-rewrite", "patch_file", {
                    "path": "assigned.txt", "old_string": "done", "new_string": "discarded", "expected_revision": byte_revision(b"state=done\n"),
                }
            prefix = "Final Answer: " if engine == "darwin" else ""
            if scenario == "blocker":
                if host_finish:
                    assert owner_instruction in "\n".join(message["content"] or "" for message in wire["messages"])
                return prefix + "The edit passed the check.\n\nNEEDS_ESCALATION: The owner must resolve a remaining requirement."
            return prefix + report + ("\nGOAL_COMPLETE" if marked else "")

    model = Writer()
    launcher = [sys.executable, "-B", "-c", """
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions import swarm_draft_checks
from wairu.sessions.swarm_streams import RecordedWorkerTurn

save = RecordedWorkerTurn.add
async def cut(self, kind, key, **extra):
    result = await save(self, kind, key, **extra)
    if os.environ.get('CUT_AFTER_OUTPUT_LIMIT') and kind == 'attempt.settled' and extra.get('stream_finish_reason') == 'length':
        os._exit(76)
    if (kind == 'turn.closed' and (extra.get('verified_draft_completion') or os.environ.get('CUT_AFTER_MARKED_REPORT'))
            and not os.environ.get('FIXTURE_DARWIN_ARCHIVE_OUTAGE')):
        os._exit(76)
    return result

RecordedWorkerTurn.add = cut
if os.environ.get('FIXTURE_DARWIN_ARCHIVE_OUTAGE') or os.environ.get('FIXTURE_DARWIN_ARCHIVE_REOPEN'):
    from llmcore import LLMCore
    from llmcore.exceptions import StorageUnavailableError

    original_import = LLMCore.import_session

    async def interrupted_import(self, *args, **kwargs):
        metadata = kwargs.get('destination_metadata') or {}
        if metadata.get('schema') == 'wairu.swarm.darwin-transcript.v1':
            if os.environ.get('FIXTURE_DARWIN_ARCHIVE_REOPEN'):
                raise AssertionError('Recovery imported the same Darwin archive again')
            await original_import(self, *args, **kwargs)
            raise StorageUnavailableError('fixture')
        return await original_import(self, *args, **kwargs)

    LLMCore.import_session = interrupted_import

if os.environ.get('FIXTURE_SESSIONS_ONLY'):
    from llmcore import LLMCore

    original = LLMCore.create

    async def sessions_only(cls, *args, **kwargs):
        assert kwargs.get('startup_providers') == ()
        assert kwargs.get('require_default_provider') is False
        return await original(*args, **kwargs)

    LLMCore.create = classmethod(sessions_only)

if path := os.environ.get('FIXTURE_MOVE_CHECKED_DRAFT'):
    from wairu.sessions import swarm_offline_settlement

    publish = swarm_offline_settlement.commit_offline_swarm_settlement

    def drift_before_publish(*args, **kwargs):
        Path(path).write_text('state=changed before publication\\n')
        return publish(*args, **kwargs)

    swarm_offline_settlement.commit_offline_swarm_settlement = drift_before_publish

if os.environ.get('CUT_AFTER_DRAFT_CHECK'):
    check = swarm_draft_checks._check_round
    def cut_after_check(*args, **kwargs):
        outcome = check(*args, **kwargs)
        os._exit(76)
    swarm_draft_checks._check_round = cut_after_check
main()
"""]
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config_file = Path(flags[1])
        config = config_file.read_text() + (
            f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
            "\n[wairu.swarm_darwin]\nplanning_mode=\"on_failure\"\nreflection_mode=\"on_failure\"\n"
            "max_tool_attempts=2\nfinalize_on_tool_limit=true\ncontinue_after_limit=false\n"
            "max_draft_repair_turns=0\ncomplete_verified_draft=true\n"
        )
        if engine == "lite":
            config = config.replace('tool_loop="coding"', 'tool_loop="coding"\ncomplete_verified_lite_draft=true')
        if host_finish:
            config += "finish_after_verified_draft=true\n"
            if scenario in {"resume", "offline-before-report"}:
                config += "max_model_attempts=2\n"
        if host_cutoff:
            config += "finish_after_verified_cutoff=true\n"
            if clipped_tool:
                config = config.replace("max_tool_attempts=2", "max_tool_attempts=3")
        config += "\n[wairu.subagents]\nmax_tool_rounds_per_iteration=2\n"
        if engine == "lite" and scenario == "resume":
            config += 'tool_schema_budget=10000\ntool_schema_eager=["read_file_lines", "patch_file"]\n'
        if scenario in {"missing-path", "failed-check"}:
            config += "max_iterations_per_child=1\n"
        config_file.write_text(config)

        def command(*args, expected=0, sessions_only=False, frontend=entry):
            launch = launcher if sessions_only else [frontend]
            command_env = {**env, "FIXTURE_SESSIONS_ONLY": "1"} if sessions_only else env
            code, expired, out, err = fixture.invoke(launch[0], [*launch[1:], *flags[:2], *args], command_env,
                                                     origin, command_timeout)
            assert not expired and code == expected, (model.failures, out, err)
            return json.loads(out)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt",
                             "--owns", "neighbour.txt", "--verifier-profile", str(check))
        launch = ["swarm", "run", "--task", "Update and verify the assigned state", "--worktree", f"1={assignment['assignment']}",
                  "--member-engine", f"1={engine}", "--model", f"deepseek:{fixture.MODEL}", "--require-edit", "1",
                  "--require-edit-path", "1=assigned.txt", "--draft-check", "1=state-check"]
        if scenario == "missing-path":
            launch.extend(["--require-edit-path", "1=neighbour.txt"])
        if host_cutoff:
            budget = command("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
            launch.extend(["--budget", budget])
        if cut_after_close or cut_after_check or cut_after_cutoff or archive_outage:
            if marked:
                env["CUT_AFTER_MARKED_REPORT"] = "1"
            if cut_after_check:
                env["CUT_AFTER_DRAFT_CHECK"] = "1"
            if cut_after_cutoff:
                env["CUT_AFTER_OUTPUT_LIMIT"] = "1"
            if archive_outage:
                env["FIXTURE_DARWIN_ARCHIVE_OUTAGE"] = "1"
            code, expired, out, err = fixture.invoke(launcher[0], [*launcher[1:], *flags[:2], *launch], env, origin, command_timeout)
            assert not expired and code == (0 if archive_outage else 76), (model.failures, out, err)
            if archive_outage:
                waiting = json.loads(out)
                assert waiting["state"] == "open" and waiting["members"][0]["saved_checked_draft"]
                env.pop("FIXTURE_DARWIN_ARCHIVE_OUTAGE")
                env["FIXTURE_DARWIN_ARCHIVE_REOPEN"] = "1"
            env.pop("CUT_AFTER_DRAFT_CHECK", None)
            env.pop("CUT_AFTER_OUTPUT_LIMIT", None)
            env.pop("CUT_AFTER_MARKED_REPORT", None)
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [saved] = journal.streams(str(origin), "swarm")
            if host_cutoff:
                from wairu.sessions.spending import BudgetLedger

                ledger = BudgetLedger(journal, str(origin))
                attempts = ledger.status(budget, attempts=True)["attempts"]
                assert len(attempts) == 3 and all(row["state"] == "settled" for row in attempts)
                assert (checkout / "assigned.txt").read_text() == "state=done\n"
            setting = ("finish_after_verified_cutoff" if host_cutoff else "finish_after_verified_draft" if host_finish else
                       "complete_verified_lite_draft" if engine == "lite" else "complete_verified_draft")
            config_file.write_text(config.replace(f"{setting}=true", f"{setting}=false"))
            if scenario == "stale-draft":
                (checkout / "assigned.txt").write_text("state=external\n")
            if scenario == "blocker":
                from wairu.sessions.swarm_inbox import submit_message
                from wairu.sessions.swarm_receipts import read_swarm

                active = read_swarm(journal, str(origin), saved["id"])
                submit_message(journal, str(origin), active["session_id"], saved["id"], 1, 1, "owner-steer", owner_instruction)
            if offline:
                config_file.write_text(config_file.read_text().replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
                recovery = command("swarm", "recovery", saved["id"], frontend=entry.with_name("wairu-next"))
                [worker] = recovery["workers"]
                assert worker["action"] == "settle" and not worker["retry_unknown"]
                assert "offline" in worker["reason"]
                resume = ("swarm", "resume", saved["id"], "--generation", "1")
                settle = (*resume, "--settle", "--at", str(recovery["through_seq"]))

                def refuse_settlement(reason, **options):
                    code, expired, out, err = fixture.invoke(
                        launcher[0], [*launcher[1:], *flags[:2], *settle],
                        {**env, "FIXTURE_SESSIONS_ONLY": "1", **options}, origin, command_timeout,
                    )
                    assert not expired and code == 2, (out + err).decode(errors="replace")
                    diagnostic = " ".join(err.decode().replace("│", " ").split())
                    assert "Member 1" in diagnostic and reason in diagnostic
                    status = command("swarm", "status", saved["id"])
                    assert status["through_seq"] == recovery["through_seq"]
                    return status

                if engine == "lite" and marked:
                    [stream] = journal.streams(str(origin), "swarm-turn")
                    [closed] = [event["body"] for event in journal.replay(str(origin), "swarm-turn", stream["id"])
                                if event["kind"] == "turn.closed"]
                    source_session = tmp_path / "sessions" / f"{closed['output_pin']['session_id']}.json"
                    original = source_session.read_bytes()
                    data = json.loads(original)
                    feedback = next(message for message in data["messages"] if message["role"] == "tool")
                    feedback["content"] += "\nUnrelated transcript change."
                    source_session.write_text(json.dumps(data))
                    refuse_settlement("The saved transcript could not be verified.")
                    source_session.write_bytes(original)
                if engine == "darwin" and marked:
                    path = checkout / "assigned.txt"
                    original = path.read_bytes()
                    status = refuse_settlement("Restore the verified revision.", FIXTURE_MOVE_CHECKED_DRAFT=str(path))
                    assert status["members"][0]["retained_completion"] is True
                    assert path.read_text() == "state=changed before publication\n"
                    path.write_bytes(original)
                if archive_outage:
                    from importlib.util import find_spec

                    from tests.unit.test_avui_app import run_terminal_case

                    inspect = f"/swarm recovery {saved['id']}"
                    reason = "The worker finished and its delivery is pending."
                    classic = subprocess.run(
                        [str(entry), *flags[:2]], cwd=origin, env={**env, "COLUMNS": "80"},
                        input=f"{inspect}\n/quit\n", text=True, capture_output=True, timeout=25,
                    )
                    assert classic.returncode == 0 and reason in " ".join(classic.stdout.split()), classic.stderr
                    if find_spec("avui") is not None:
                        terminal_env = {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
                        terminal_env.pop("NO_COLOR", None)
                        run_terminal_case(
                            [str(entry.with_name("wairu-next")), *flags[:2]], terminal_env,
                            [("Enter sends", f"{inspect}\r".encode()), (reason, b"/quit\r")],
                            cwd=origin, dimensions=(24, 80), visible=True, line_input=False,
                        )
                    archives = []
                    for path in (tmp_path / "sessions").glob("*.json"):
                        data = json.loads(path.read_text())
                        if (data.get("metadata") or {}).get("schema") == "wairu.swarm.darwin-transcript.v1":
                            archives.append((path, data))
                    [(archive, data)] = archives
                    original = archive.read_bytes()
                    data["messages"][-1]["content"] = "A different report."
                    archive.write_text(json.dumps(data))
                    refuse_settlement("The saved transcript could not be verified.")
                    archive.write_bytes(original)
                result = command(*(resume if host_cutoff else settle), sessions_only=True)
                assert result["generation"] == 1 and command(*settle, sessions_only=True) == result
                delivery = result["members"][0]["result"]
                assert delivery.get("darwin_verified_draft_stop", False) is (host_finish or host_cutoff)
                session = tmp_path / "sessions" / f"{delivery['session_id']}.json"
                messages = json.loads(session.read_text())["messages"]
                if engine == "darwin":
                    assert [message["role"] for message in messages] == [
                        "system", "user", "assistant", "tool", "assistant", "tool", "assistant",
                    ]
                feedback = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
                assert feedback[0]["lines"] == ["1|state=pending"]
                assert feedback[1]["draft_check"]["state"] == "passed"
                assert messages[-1]["content"].strip() == delivery["summary"] + ("\nGOAL_COMPLETE" if marked else "")
            else:
                result = command("swarm", "resume", saved["id"], "--generation", "1", "--member", "1",
                                 expected=1 if scenario in {"stale-draft", "blocker"} else 0)
            if host_cutoff:
                assert ledger.status(budget, attempts=True)["attempts"] == attempts
        else:
            result = command(*launch)
        timeline = command("swarm", "timeline", result["batch_id"], "--member", "1")
    early_completion = host_finish and scenario in {"resume", "stale-draft", "offline-before-report"}
    complete = scenario in {"resume", "closed-cutoff"} or offline
    local_completion = early_completion or (host_cutoff and complete)
    assert not model.failures and len(model.requests) == (2 if early_completion else 3)
    assert ran.read_text() == "ran\n"
    [member] = result["members"]
    assert (result["state"] == "completed") is complete, result
    assert (origin / "assigned.txt").read_bytes() == source
    proofs = [row["verified_draft_completion"] for row in timeline["worker_events"] if "verified_draft_completion" in row]
    assert any(row.get("darwin_verified_draft_stop") is True for row in timeline["worker_events"]) is local_completion
    assert any(row.get("darwin_verified_draft_cutoff") is True for row in timeline["worker_events"]) is (host_cutoff and local_completion)
    if ((cut_after_close or archive_outage) and not marked) or (host_cutoff and complete):
        [proof] = proofs
        assert proof["state"] == "passed" and proof["check"] == "state-check"
    else:
        assert not proofs
    if complete:
        assert member["result"]["summary"] == (
            "Wairu verified the required file edits. The named draft check `state-check` passed." if local_completion else report
        )
        assert member["result"]["iterations"] == 1
        if proofs:
            assert member["result"]["verified_draft"]["run"] == proof["run"]
        assert member["result"]["verified_draft"]["state"] == "passed"
    if scenario == "stale-draft":
        assert "verified_draft" not in member["result"]
        assert member["result"]["required_edits"]["missing"] == ["assigned.txt"]
        assert (checkout / "assigned.txt").read_text() == "state=external\n"
    if scenario == "blocker":
        assert (member["result"]["output_truncated"] if host_cutoff else member["result"]["error"] == "subagent requested escalation")
    if scenario == "missing-path":
        assert member["result"]["required_edits"]["missing"] == ["neighbour.txt"]
    if scenario == "failed-check":
        assert "failed_draft" in member["result"]


@pytest.mark.parametrize("case", ["phase", "phase-responses", "handoff", "stale", "disabled", "escalated", "exhausted",
                                  "late-opening", "late-after-read", "late-after-edit", "late-lite-opening",
                                  "queued-darwin", "queued-lite", "queued-cut-darwin",
                                  "effect-darwin", "effect-lite", "effect-reopened", "effect-patch",
                                  "snapshot-darwin", "snapshot-lite", "snapshot-target", "snapshot-patch",
                                  "snapshot-feedback", "snapshot-restart", "snapshot-legacy-target", "snapshot-staged",
                                  "snapshot-unowned", "staged-without-install", "repair-check-chain"])
def test_guarded_writer_repairs_a_failed_draft_after_output_cutoff(tmp_path, monkeypatch, case):
    from llmcore import LLMCore

    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_usage import format_swarm_usage

    native_responses = case == "phase-responses"
    clipped_tool = case in {"phase", "phase-responses"}
    late_change = case.startswith("late-")
    queued_change = case.startswith("queued-")
    queued_cut = case == "queued-cut-darwin"
    effect_change = case.startswith("effect-")
    snapshot_change = case.startswith("snapshot-")
    replaced_target = case in {"snapshot-target", "snapshot-feedback", "snapshot-restart", "snapshot-legacy-target"}
    batch_patch = case in {"effect-patch", "snapshot-patch"}
    check_chain = case == "repair-check-chain"
    engine = "lite" if case in {"late-lite-opening", "queued-lite", "effect-lite", "snapshot-lite"} else "darwin"
    drift_step = int(case in {"late-after-read", "late-after-edit"})
    if clipped_tool and not hasattr(LLMCore, "can_recover_guarded_tool_cutoff"):
        pytest.skip("Installed llmcore predates guarded DeepSeek tool cutoff receipts")
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    if effect_change or snapshot_change:
        (origin / "context.txt").write_text("checked context\n")
    if case == "snapshot-patch":
        (origin / "run.sh").write_text("#!/bin/sh\nexit 0\n")
        (origin / "run.sh").chmod(0o755)
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    profile, ran = tmp_path / "checks.toml", tmp_path / "verifier-runs.txt"
    check = ("from pathlib import Path\ntext = Path('source.txt').read_text().strip()\n"
             f"with Path({str(ran)!r}).open('a') as log: print(text, file=log)\n"
             "if text != 'verified':\n    print('source.txt:1: expected verified')\n    raise SystemExit(9)")
    profile.write_text('version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=20\n'
                       'diagnostic_source_bytes=512\nargv=' + json.dumps([sys.executable, "-B", "-c", check]) + "\n")

    clipped_text = "Final Answer: This clipped report is evidence only. GOAL_COMPLETE"
    if case == "escalated":
        clipped_text += "\n\nNEEDS_ESCALATION: The expected answer requires an owner decision."
    original_completion = fixture.completion

    def completion(wire, answer):
        proposal = isinstance(answer, tuple) and answer[0] == "clipped-edit"
        mime, payload = original_completion(wire, answer, fragment_tools=proposal)
        if answer == clipped_text:
            assert mime == "text/event-stream" and '"finish_reason": "stop"' in payload
            payload = payload.replace('"finish_reason": "stop"', '"finish_reason": "length"')
        if proposal:
            first, rest, terminal = payload.split("\n\n", 2)
            assert mime == "text/event-stream" and '"arguments"' in rest and '"finish_reason": "tool_calls"' in terminal
            payload = first + "\n\n" + terminal.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
        return mime, payload

    responses = None
    if native_responses:
        from tests.integration.test_openai_responses_recovery import responses_completion

        def responses(wire, answer):
            assert wire["store"] is False and wire["stream"] is True
            clipped = isinstance(answer, tuple) and answer[0] == "clipped-edit"
            return responses_completion(wire, answer, truncate_tool="patch_file" if clipped else None,
                                        partial_arguments=clipped)
    else:
        monkeypatch.setattr(fixture, "completion", completion)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            if phase == 1:
                return "source", "read_file_lines", {"path": "source.txt"}
            if phase == 2:
                return "draft", "patch_file", {"path": "source.txt", "old_string": "original", "new_string": "incomplete",
                                               "expected_revision": byte_revision(b"original\n")}
            if native_responses:
                assert "messages" not in wire
                input_text = json.dumps(wire["input"], ensure_ascii=False) + wire.get("instructions", "")
            else:
                input_text = "\n".join(row["content"] or "" for row in wire["messages"])
            if phase == 3:
                assert "expected verified" in input_text
                if engine == "darwin":
                    assert bool(wire.get("tools")) is clipped_tool
                if clipped_tool:
                    return "clipped-edit", "patch_file", {"path": "source.txt", "old_string": "incomplete",
                                                          "new_string": "discarded", "expected_revision": byte_revision(b"incomplete\n")}
                return clipped_text
            if queued_change and (checkout / "source.txt").read_text() == "owner change\n":
                return "Final Answer: NEEDS_ESCALATION: A stale queued request was sent."
            if engine == "darwin":
                assert "This clipped report is evidence only" not in input_text and "clipped-edit" not in input_text
            if phase == 4:
                assert "still fails on the latest edited draft" in input_text and "expected verified" in input_text
                assert byte_revision(b"incomplete\n") in input_text and "1|incomplete" in input_text
                if case == "late-after-read":
                    return "inspect-draft", "read_file_lines", {"path": "source.txt"}
                if late_change and not drift_step:
                    return "Final Answer: NEEDS_ESCALATION: The stale request reached the server."
                if batch_patch:
                    files = [
                        {"path": "source.txt", "expected_revision": byte_revision(b"incomplete\n"),
                         "edits": [{"old": "incomplete", "new": "verified"}]},
                        {"path": "notes/repair.txt", "expected_revision": "absent", "content": "Verified draft\n"},
                    ]
                    if snapshot_change:
                        files.append({"path": "run.sh", "expected_revision": byte_revision(b"#!/bin/sh\nexit 0\n"),
                                      "move_to": "deliver.sh"})
                    return "repair", "patch_files", {"files": files}
                if check_chain:
                    return "repair", "patch_file", {"path": "source.txt", "old_string": "incomplete",
                                                    "new_string": "almost", "expected_revision": byte_revision(b"incomplete\n")}
                return "repair", "patch_file", {"path": "source.txt", "old_string": "incomplete",
                                                "new_string": "another failed draft" if case == "exhausted" else "verified",
                                                "expected_revision": byte_revision(b"incomplete\n")}
            if check_chain and phase == 5:
                return "repair-again", "patch_file", {"path": "source.txt", "old_string": "almost",
                                                      "new_string": "verified", "expected_revision": byte_revision(b"almost\n")}
            assert phase == (6 if check_chain else 5)
            if case == "staged-without-install":
                assert "Stale file revision" in input_text
                return "Final Answer: NEEDS_ESCALATION: The approved repair was not installed."
            if late_change:
                return "Final Answer: NEEDS_ESCALATION: The stale feedback reached the server."
            if case == "exhausted":
                return clipped_text
            assert "passed" in input_text
            if case == "snapshot-patch":
                assert "Recorded base check" in input_text and '"exit_code": 0' in input_text
            return "Final Answer: The corrected draft passes the named check. GOAL_COMPLETE"

    script = Writer()
    interrupt = r'''
import asyncio
import os
from wairu.cli.main import main
from wairu.sessions import swarm_draft_checks
from wairu.sessions.file_effect import FileEffectAdmission
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.sessions.swarm_streams import RecordedWorkerTurn

repair_file = None
original = RecordedWorkerTurn.add
async def at_boundary(self, kind, key, **body):
    global repair_file
    boundary = os.environ['CUT_BOUNDARY']
    if (boundary == 'late' and self.iteration == 1 and kind == 'attempt.started'
            and body['step'] == int(os.environ['DRIFT_STEP'])):
        (self.worker.checkout.root / 'source.txt').write_text('owner change\n')
    await original(self, kind, key, **body)
    if boundary.startswith('queued') and self.iteration == 1 and kind == 'attempt.started' and body['step'] == 0:
        repair_file = self.worker.checkout.root / 'source.txt'
    if (boundary == 'phase' and kind == 'attempt.settled' and body.get('stream_finish_reason') == 'length') or (
            boundary == 'handoff' and kind == 'turn.closed' and body.get('output_truncated') and body.get('draft_repair')):
        os._exit(74)
    if boundary == 'approved' and self.iteration == 1 and kind == 'approval.decided' and body.get('approved'):
        os._exit(74)

RecordedWorkerTurn.add = at_boundary

original_start = FileEffectAdmission._start
def start(self):
    if os.environ['CUT_BOUNDARY'] == 'effect' and self.turn.iteration == 1:
        (self.turn.worker.checkout.root / 'context.txt').write_text('owner context change\n')
    original_start(self)

FileEffectAdmission._start = start

original_retain = FileEffectAdmission._retain
def retain(self, images):
    boundary = os.environ['CUT_BOUNDARY']
    if boundary != 'snapshot-legacy-target':
        original_retain(self, images)
    if boundary == 'staged-without-install':
        (self.turn.worker.checkout.root / 'source.txt').write_text('owner interrupted installation\n')

FileEffectAdmission._retain = retain

original_feedback = swarm_draft_checks.with_draft_check
def feedback(self, step, calls, results, **options):
    boundary = os.environ['CUT_BOUNDARY']
    if (boundary in {'snapshot-feedback', 'snapshot-restart'} and self.iteration == 1
            and any(result['tool_name'] == 'patch_file' for result in results) and not options.get('historical')):
        if boundary == 'snapshot-restart':
            os._exit(74)
        (self.worker.checkout.root / 'source.txt').write_text('verified\n\n')
    return original_feedback(self, step, calls, results, **options)

swarm_draft_checks.with_draft_check = feedback

original_check = swarm_draft_checks._check_round
def check(self, step, calls, **options):
    boundary = os.environ['CUT_BOUNDARY']
    if boundary.startswith('snapshot-') and self.iteration == 1 and calls and not options.get('historical'):
        root = self.worker.checkout.root
        if boundary in {'snapshot-target', 'snapshot-legacy-target'}:
            (root / 'source.txt').write_text('verified\n\n')
        elif boundary != 'snapshot-feedback':
            (root / 'context.txt').write_text('owner context change\n')
            if boundary == 'snapshot-staged':
                swarm_draft_checks._git(root, 'add', '--', 'context.txt')
            if boundary == 'snapshot-patch':
                (root / 'deliver.sh').write_text('owner replaced moved file\n')
                (root / 'deliver.sh').chmod(0o644)
    return original_check(self, step, calls, **options)

swarm_draft_checks._check_round = check

original_admit = RouteScheduler.admit
async def admit(self, token, owner, provider, model):
    global repair_file
    if repair_file is None:
        return await original_admit(self, token, owner, provider, model)
    path, repair_file = repair_file, None
    await asyncio.to_thread(self.set_route_limit, provider, model, 1)
    holder = self.bind(owner.batch, owner.generation, owner.member, owner.deadline)
    held = token + '-holder'
    assert await original_admit(self, held, holder, provider, model) == 0
    try:
        delay = await original_admit(self, token, owner, provider, model)
        assert delay > 0
        path.write_text('owner change\n')
    finally:
        await self.settle(held, 'completed', None, share_cooldown=True)
    return delay

RouteScheduler.admit = admit
original_settle = RouteScheduler.settle
async def settle(self, token, state, hint, **options):
    result = await original_settle(self, token, state, hint, **options)
    if os.environ['CUT_BOUNDARY'] == 'queued-cut' and state == 'refused_before_dispatch':
        assert result
        os._exit(74)
    return result

RouteScheduler.settle = settle
main()
'''
    with fixture.serve(script, responses=responses) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        if native_responses:
            config.write_text(config.read_text().replace('[providers.deepseek]\n', '[providers.deepseek]\nresponses_api="always"\n'))
        enabled = 'false' if case == 'disabled' else 'true'
        config.write_text(config.read_text().replace('tool_loop="coding"',
                                                     f'tool_loop="coding"\nrepair_failed_draft_after_cutoff={enabled}')
                          + f'\n[wairu.plugins.files]\nallowed_dirs={json.dumps([str(tmp_path)])}\n'
                          + '\n[wairu.subagents]\nmax_iterations_per_child=2\n'
                          + '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                          + f'max_tool_attempts={3 if clipped_tool else 2}\nmax_draft_repair_turns=1\n'
                          + 'finalize_on_tool_limit=true\nskip_failed_draft_synthesis=false\nturn_history_bytes=6000\n')
        cli = Path(sys.executable).with_name("wairu")

        def run(*command, expected=0):
            code, expired, out, err = fixture.invoke(cli, [*flags[:2], *command], env, origin, 140)
            assert not expired and code == expected and not script.failures, (script.failures, out, err)
            return json.loads(out)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt",
                         *(("--owns", "context.txt") if effect_change or (snapshot_change and case != "snapshot-unowned") else ()),
                         *(("--owns", "notes/repair.txt") if batch_patch else ()),
                         *(("--owns", "run.sh", "--owns", "deliver.sh") if case == "snapshot-patch" else ()),
                         "--verifier-profile", str(profile))["assignment"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(origin))
        budget = None if queued_cut else ledger.create(50_000_000_000, 256)
        launch = ("swarm", "run", "--task", "Deliver the verified source", "--model", f"deepseek:{fixture.MODEL}",
                  "--worktree", f"1={assignment}", "--member-engine", f"1={engine}",
                  *(("--budget", budget) if budget else ()),
                  "--require-edit-path", "1=source.txt", "--draft-check", "1=candidate")
        if case in {"phase", "phase-responses", "handoff", "stale"}:
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", interrupt, *flags[:2], *launch],
                {**env, "CUT_BOUNDARY": "phase" if clipped_tool else "handoff"}, origin, 140,
            )
            assert not expired and code == 74 and not script.failures, (script.failures, out, err)
            assert len(script.requests) == 3 and ran.read_text().splitlines() == ["incomplete"]
            assert (checkout / "source.txt").read_text() == "incomplete\n"
            before = ledger.status(budget, attempts=True)["attempts"]
            assert len(before) == 3 and all(row["state"] == "settled" for row in before)
            [batch] = run("swarm", "list")
            [recovery] = run("swarm", "recovery", batch["id"])["workers"]
            assert recovery["action"] == "resume" and not recovery["retry_unknown"]
            if not clipped_tool:
                assert "next admitted repair iteration" in recovery["reason"]
            config.write_text(config.read_text().replace("repair_failed_draft_after_cutoff=true", "repair_failed_draft_after_cutoff=false"))
            if case == "stale":
                (checkout / "source.txt").write_text("owner change\n")
            report = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1",
                         expected=1 if case == "stale" else 0)
            after = {row["id"]: row for row in ledger.status(budget, attempts=True)["attempts"]}
            assert all(after[row["id"]] == row for row in before)
        elif late_change or queued_change:
            boundary = "queued-cut" if queued_cut else "queued" if queued_change else "late"
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", interrupt, *flags[:2], *launch],
                {**env, "CUT_BOUNDARY": boundary, "DRIFT_STEP": str(drift_step)}, origin, 140,
            )
            assert not expired and code == (74 if queued_cut else 0) and not script.failures, (script.failures, out, err)
            if queued_cut:
                [batch] = run("swarm", "list")
                report = run("swarm", "status", batch["id"])
            else:
                report = json.loads(out)
        elif case == "staged-without-install":
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", interrupt, *flags[:2], *launch],
                {**env, "CUT_BOUNDARY": case}, origin, 140,
            )
            assert code == 0 and not expired and not script.failures, (out, err, script.failures)
            [member] = json.loads(out)["members"]
            assert member["state"] == "failed" and ran.read_text().splitlines() == ["incomplete"]
            assert (checkout / "source.txt").read_text() == "owner interrupted installation\n"
            assert not fixture.git(origin, "for-each-ref", f"refs/wairu/worktrees/{assignment}/repair-candidates").strip()
            with journal.transaction() as db:
                [saved_edit] = db.execute("SELECT data FROM swarm_repair_postimages").fetchall()
                assert saved_edit[0] == b"verified\n"
            return
        elif snapshot_change:
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", interrupt, *flags[:2], *launch],
                {**env, "CUT_BOUNDARY": case}, origin, 140,
            )
            assert code == (74 if case == "snapshot-restart" else 0) and not expired and not script.failures, (out, err, script.failures)
            assert len(script.requests) == 4 and ran.read_text().splitlines() == ["incomplete"]
            if case == "snapshot-restart":
                assert (checkout / "source.txt").read_text() == "verified\n"
                with journal.transaction() as db:
                    [saved_edit] = db.execute("SELECT data FROM swarm_repair_postimages WHERE path=?",
                                             (str(checkout / "source.txt"),)).fetchall()
                    assert saved_edit[0] == b"verified\n"
                [running] = run("swarm", "list")
                (checkout / "source.txt").write_text("verified\n\n")
                report = run("swarm", "resume", running["id"], "--generation", "1", "--member", "1", expected=1)
            else:
                report = json.loads(out)
            [member] = report["members"]
            assert "draft_snapshot_changed" in member["result"]["error"]
            before = ledger.status(budget, attempts=True)["attempts"]
            assert len(before) == 4 and all(row["state"] == "settled" for row in before)
            if replaced_target:
                file, changed, restored = "source.txt", "verified\n\n", "verified\n"
            else:
                file, changed, restored = "context.txt", "owner context change\n", "checked context\n"
            assert (checkout / file).read_text() == changed
            assert (checkout / "source.txt").read_text().strip() == "verified"
            batch = report["batch_id"]
            recovery_report = run("swarm", "recovery", batch)
            [recovery] = recovery_report["workers"]
            assert recovery["action"] == "resume" and not recovery["retry_unknown"]
            assert "resume verification" in recovery["reason"]
            available = [choice for choice in recovery_report["choices"] if choice.get("repair")]
            if case == "snapshot-legacy-target":
                assert not available and "checked_draft" not in recovery
                assert not fixture.git(origin, "for-each-ref", f"refs/wairu/worktrees/{assignment}/repair-candidates").strip()
            else:
                [choice] = available
                assert choice["action"] == "recover_draft" and not choice["retry_unknown"]
                run_id = recovery["checked_draft"]["run"]
                select = ("swarm", "recover-draft", batch, "1", "--repair", "--run", run_id)
                preview = run(*select)
                assert preview["check"]["state"] == "awaiting_verification" and preview["check"]["exit_code"] is None
                assert preview["check"]["draft_commit"] != preview["previous_check"]["draft_commit"]
                assert "context.txt" not in preview["changed_paths"]
                if case != "snapshot-darwin":
                    owner_source = changed if replaced_target else "owner follow-up after refusal\n"
                    if not replaced_target:
                        (checkout / "source.txt").write_text(owner_source)
                    destination = tmp_path / "recovered"
                    recovered = run(*select, "--worktree", str(destination))
                    assert run(*select, "--worktree", str(destination)) == recovered
                    assert (checkout / "source.txt").read_text() == owner_source
                    assert (checkout / file).read_text() == changed
                    assert (destination / "source.txt").read_text() == "verified\n"
                    assert (destination / "context.txt").read_text() == "checked context\n"
                    if batch_patch:
                        assert (destination / "notes" / "repair.txt").read_text() == "Verified draft\n"
                        assert not (destination / "run.sh").exists()
                        assert fixture.git(destination, "ls-tree", "HEAD", "deliver.sh").startswith("100755 blob ")
                        assert (destination / "deliver.sh").read_text() == "#!/bin/sh\nexit 0\n"
                        assert (checkout / "deliver.sh").read_text() == "owner replaced moved file\n"
                    new = recovered["worktree"]
                    assert new["state"] == "ready" and not new["dirty"]
                    assert ran.read_text().splitlines() == ["incomplete"]
                    verified = run("worktree", "verify-profile", new["assignment"], "--base", new["target_head"],
                                   "--head", new["head"])
                    assert verified["state"] == "passed"
                    assert ran.read_text().splitlines() == ["incomplete", "verified"]
                    assert len(script.requests) == 4 and ledger.status(budget, attempts=True)["attempts"] == before
                    assert (checkout / file).read_text() == changed
                    if case == "snapshot-staged":
                        assert fixture.git(checkout, "show", ":context.txt") == changed
                    if batch_patch:
                        from tests.unit.test_avui_app import run_terminal_case

                        inspect = f"/swarm recovery {batch} --member 1"
                        classic = subprocess.run([str(cli), *flags[:2]], cwd=origin, env=env, text=True,
                                                 input=f"{inspect}\n/quit\n", capture_output=True, timeout=30)
                        assert classic.returncode == 0 and "Approved repair awaiting verification" in classic.stdout
                        run_terminal_case(
                            [str(cli.with_name("wairu-next")), *flags[:2]],
                            {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"},
                            [("Enter sends", f"{inspect}\r".encode()),
                             ("Approved repair awaiting verification", b"/quit\r")],
                            cwd=origin, dimensions=(24, 80), visible=True, line_input=False, shutdown_timeout=15,
                        )
                        fresh = run("swarm", "run", "--task", "Confirm the recovered approved repair",
                                    "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={new['assignment']}")
                        assert fresh["state"] == "completed" and len(script.requests) == 5
                        assert ran.read_text().splitlines() == ["incomplete", "verified", "verified"]
                    return
            (checkout / file).write_text(restored)
            saved = run("swarm", "resume", batch, "--generation", "1", "--member", "1")
            assert saved["state"] == "completed" and len(script.requests) == 5
            assert ran.read_text().splitlines() == ["incomplete", "verified"]
            if batch_patch:
                assert not (checkout / "run.sh").exists()
                assert (checkout / "deliver.sh").read_text() == "#!/bin/sh\nexit 0\n"
                if os.name == "posix":
                    assert (checkout / "deliver.sh").stat().st_mode & 0o100
            after = {row["id"]: row for row in ledger.status(budget, attempts=True)["attempts"]}
            assert len(after) == 5 and all(after[row["id"]] == row for row in before)
            return
        elif effect_change:
            reopened = case == "effect-reopened"
            command = launch
            if reopened:
                code, expired, out, err = fixture.invoke(
                    sys.executable, ["-B", "-c", interrupt, *flags[:2], *launch],
                    {**env, "CUT_BOUNDARY": "approved"}, origin, 140,
                )
                assert not expired and code == 74 and not script.failures, (out, err, script.failures)
                [batch] = run("swarm", "list")
                command = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", interrupt, *flags[:2], *command],
                {**env, "CUT_BOUNDARY": "effect"}, origin, 140,
            )
            assert not expired and not script.failures, (out, err, script.failures)
            report = json.loads(out)
            assert (checkout / "source.txt").read_text() == "incomplete\n"
            assert (checkout / "context.txt").read_text() == "owner context change\n"
            assert not (checkout / "notes").exists()
            [member] = report["members"]
            assert code == int(reopened) and member["result"]["error"] == (
                "draft_check_changed: The checked draft changed before the approved repair edit"
            )
            assert len(script.requests) == 4 and ran.read_text().splitlines() == ["incomplete"]
            before = ledger.status(budget, attempts=True)["attempts"]
            assert len(before) == 4 and all(row["state"] == "settled" for row in before)
            with journal.transaction() as db:
                assert db.execute("""SELECT count(*) FROM events WHERE kind='effect.started'
                    AND json_extract(body,'$.call_id')='repair'""").fetchone()[0] == 0
            batch = report["batch_id"]
            [recovery] = run("swarm", "recovery", batch)["workers"]
            assert recovery["action"] == "resume" and not recovery["retry_unknown"]
            assert "before the approved edit" in recovery["reason"]
            generation = 2 if reopened else 1
            if reopened:
                stale = run("swarm", "resume", batch, "--generation", str(generation), "--member", "1", expected=1)
                assert len(script.requests) == 4 and "draft_check_changed" in stale["members"][0]["result"]["error"]
                generation += 1
                [recovery] = run("swarm", "recovery", batch)["workers"]
                assert recovery["action"] == "resume" and not recovery["retry_unknown"]
            (checkout / "context.txt").write_text("checked context\n")
            saved = run("swarm", "resume", batch, "--generation", str(generation), "--member", "1")
            assert saved["state"] == "completed" and len(script.requests) == 5
            assert (checkout / "source.txt").read_text() == "verified\n"
            if batch_patch:
                assert (checkout / "notes/repair.txt").read_text() == "Verified draft\n"
            assert ran.read_text().splitlines() == ["incomplete", "verified"]
            after = {row["id"]: row for row in ledger.status(budget, attempts=True)["attempts"]}
            assert len(after) == 5 and all(after[row["id"]] == row for row in before)
            return
        else:
            report = run(*launch)
        [member] = report["members"]
        result = member.get("result") or {}
        if check_chain:
            assert member["state"] == "completed" and len(script.requests) == 6
            assert result["verified_draft"]["state"] == "passed" and result["worktree_writes"] == 3
            assert ran.read_text().splitlines() == ["incomplete", "almost", "verified"]
            with journal.transaction() as db:
                assert db.execute("SELECT count(*) FROM swarm_repair_postimages").fetchone()[0] == 0
            return
        if queued_change:
            assert len(script.requests) == 3 and (checkout / "source.txt").read_text() == "owner change\n"
            if budget:
                assert "draft_check_changed" in result["error"]
                before = ledger.status(budget, attempts=True)["attempts"]
                assert len(before) == 3 and all(row["state"] == "settled" for row in before)
            batch = report.get("batch_id") or report["id"]
            usage = run("swarm", "usage", batch, "--attempts")
            [refused] = [row for row in usage["attempts"] if row.get("reason") == "draft_check_changed"]
            assert refused["state"] == "not_sent" and refused["usage"] is None
            assert "checked draft could not be confirmed before dispatch" in format_swarm_usage(usage)
            [recovery] = run("swarm", "recovery", batch)["workers"]
            assert recovery["action"] == "resume" and not recovery["retry_unknown"]
            assert "checked draft" in recovery["reason"] and "unsent request" in recovery["reason"]
            (checkout / "source.txt").write_text("incomplete\n")
            resumed = run("swarm", "resume", batch, "--generation", "1", "--member", "1")
            assert resumed["state"] == "completed" and len(script.requests) == 5
            assert ran.read_text().splitlines() == ["incomplete", "verified"]
            if budget:
                after = {row["id"]: row for row in ledger.status(budget, attempts=True)["attempts"]}
                assert len(after) == 5 and all(after[row["id"]] == row for row in before)
            [still_refused] = [row for row in run("swarm", "usage", batch, "--attempts")["attempts"]
                               if row.get("reason") == "draft_check_changed"]
            assert still_refused["state"] == "not_sent" and still_refused["start_sequence"] == refused["start_sequence"]
            return
        repaired = case in {"phase", "phase-responses", "handoff"}
        changed_again = repaired or case == "exhausted"
        assert (member["state"] == "completed") is repaired
        assert len(script.requests) == (5 if changed_again else 3 + drift_step)
        assert ran.read_text().splitlines() == ["incomplete"] + (
            ["verified"] if repaired or case == "late-after-edit"
            else ["another failed draft"] if case == "exhausted" else [])
        assert (checkout / "source.txt").read_text() == (
            "verified\n" if repaired else "another failed draft\n" if changed_again
            else "owner change\n" if case == "stale" or late_change else "incomplete\n")
        charges = ledger.status(budget, attempts=True)["attempts"]
        assert len(charges) == len(script.requests) and all(row["state"] == "settled" for row in charges)
        if case == "stale" or late_change:
            assert "draft_check_changed" in result["error"]
            with journal.transaction() as db:
                [started] = db.execute("SELECT count(*) FROM events WHERE kind='attempt.started'").fetchone()
            assert started == len(charges)
        timeline = run("swarm", "timeline", report["batch_id"])
        handoffs = [row for row in timeline["worker_events"] if row.get("draft_repair")]
        assert len(handoffs) == int(repaired or late_change or case in {"stale", "exhausted"})
        if handoffs:
            assert handoffs[0]["output_truncated"] is True and handoffs[0]["draft_repair"]["state"] == "failed"
        if repaired:
            assert result["verified_draft"]["state"] == "passed" and result["worktree_writes"] == 2


@pytest.mark.parametrize("boundary", ["rejected-reply", "closed-turn", "legacy-stop", "disabled", "exhausted",
                                      "focused-opening", "unproven-source", "focused-promise", "focused-blocker",
                                      "focused-repeat", "focused-no-correction", "focused-steered"])
def test_darwin_recovers_a_terminal_argument_rejection_in_the_original_worktree(tmp_path, boundary):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    task = "Correct the value in the assigned state file."
    pending, done = b"state=pending\n", b"state=approved\n"
    (origin / "state.txt").write_bytes(pending)
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    counter = tmp_path / "checks"
    check = (f"from pathlib import Path; assert Path('state.txt').read_bytes() == {done!r}; "
             f"with_open = Path({str(counter)!r}).open('a'); with_open.write('verified\\n'); with_open.close()")
    verifier = tmp_path / "verifier.toml"
    verifier.write_text('version=1\n[[checks]]\nname="exact"\ntimeout_seconds=10\n'
                        f'argv={json.dumps([sys.executable, "-B", "-c", check])}\n')
    entry = Path(sys.executable).with_name("wairu")
    wrapper = tmp_path / "stop"
    wrapper.write_text(f"#!{sys.executable}\n" + """
import os
import signal
from wairu.cli.main import main
from wairu.sessions import swarm_darwin
from wairu.sessions.swarm_streams import RecordedWorkerTurn

boundary = os.environ['ARGUMENT_STOP']
if boundary == 'legacy-stop':
    swarm_darwin.darwin_argument_stop = lambda _: None
original = RecordedWorkerTurn.add
async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    if (self.iteration == 0 and ((boundary in ('closed-turn', 'exhausted', 'unproven-source') and kind == 'turn.closed'
                                  and body.get('darwin_argument_stop_at'))
            or (boundary == 'rejected-reply' and kind == 'attempt.settled' and body.get('darwin_repair_of')
                and body.get('darwin_proposal_issue')))):
        os.kill(os.getpid(), signal.SIGKILL)
    if (boundary.startswith('focused-') and boundary != 'focused-promise'
            and kind == 'turn.opened' and body.get('darwin_argument_editor')):
        os.kill(os.getpid(), signal.SIGKILL)
    if (boundary == 'focused-promise' and self.iteration == 1 and kind == 'attempt.settled'
            and body.get('darwin_reply', {}).get('proposal_rejection', {}).get('status') == 'required_edit_pending'):
        os.kill(os.getpid(), signal.SIGKILL)
RecordedWorkerTurn.add = add
main()
""")
    wrapper.chmod(0o700)
    focused = boundary.startswith("focused-")
    still_failed = boundary in {"focused-blocker", "focused-repeat", "focused-no-correction", "focused-steered"}
    owner_instruction = "Wait for my confirmation of the new state before making any edit."
    unproven = boundary == "unproven-source"

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            assert task in text
            if phase == 1:
                return "original-read", "read_file_ranges", {"ranges": [{"path": "state.txt", "offset": 1, "limit": 1}]}
            if phase in (2, 3):
                if not unproven:
                    assert "1|state=pending" in text
                if phase == 3:
                    assert "new_string" in text
                return f"bad-{phase}", "patch_file", {"path": "state.txt", "old_string": "DO_NOT_ECHO_REJECTED_VALUE"}
            if focused and phase in (4, 5):
                assert [tool["function"]["name"] for tool in wire["tools"]] == ["patch_file"]
                assert "Required `new_string` (string), `old_string` (string), `path` (string)." in text
                if phase == 4:
                    if boundary == "focused-blocker":
                        return "Final Answer: NEEDS_ESCALATION: The next value requires the owner's decision."
                    if boundary == "focused-steered":
                        assert owner_instruction in text
                        return "Final Answer: I will wait for the owner's confirmation."
                    if boundary in {"focused-promise", "focused-repeat", "focused-no-correction"}:
                        return "Final Answer: I will make the edit later. DO_NOT_ECHO_PROMISED_VALUE"
                    return "switched-editor", "edit_file", {"path": "state.txt", "edits": [{"old": "state", "new": "evil"}]}
                if boundary in {"focused-promise", "focused-repeat"}:
                    assert "The required edit is still pending" in text and "DO_NOT_ECHO_PROMISED_VALUE" not in text
                if boundary == "focused-repeat":
                    return "Final Answer: The file is unchanged."
            if unproven and phase == 4:
                assert "read_file_ranges" in [tool["function"]["name"] for tool in wire["tools"]]
                return "new-read", "read_file_ranges", {"ranges": [{"path": "state.txt", "offset": 1, "limit": 1}]}
            if phase == (5 if focused or unproven else 4):
                if not unproven:
                    assert "new_string" in text and "1|state=pending" in text
                assert "DO_NOT_ECHO_REJECTED_VALUE" not in text
                assert (checkout / "state.txt").read_bytes() == pending and not counter.exists()
                return "corrected", "patch_file", {"path": "state.txt", "old_string": "state=pending",
                                                   "new_string": "state=approved", "expected_revision": byte_revision(pending)}
            assert phase == (6 if focused or unproven else 5) and "draft_check" in text and "passed" in text
            return "Final Answer: The recorded draft check passed. GOAL_COMPLETE"

    with fixture.serve(model := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        iterations = 1 if boundary == "exhausted" else 2
        initial = config.read_text() + (
            f'\n[wairu.plugins.files]\nbatch_reads=true\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
            f'[wairu.subagents]\nmax_iterations_per_child={iterations}\n'
            '[wairu.swarm_darwin]\ncontinue_after_limit=true\nmax_proposal_repairs=1\n'
            'planning_mode="on_failure"\nreflection_mode="on_failure"\n'
            f'scope_limit_continuation={str(focused or unproven).lower()}\n'
            f'correct_argument_continuation={str(boundary != "focused-no-correction").lower()}\n'
        )
        if unproven:
            initial += 'source_live_max_bytes=1\n'
        config.write_text(initial + f"continue_after_argument_rejection={str(boundary != 'disabled').lower()}\n")

        def invoke(*args, expected=0, patched=False):
            code, expired, output, stderr = fixture.invoke(
                wrapper if patched else entry, [*flags[:2], *args], {**env, "ARGUMENT_STOP": boundary}, origin, 75,
            )
            assert not expired and code == expected and not model.failures, (stderr.decode(), model.failures)
            return json.loads(output) if output else None

        assignment = invoke("worktree", "create", str(checkout), "--target", "main", "--owns", "state.txt",
                            "--verifier-profile", str(verifier))["assignment"]
        cut = focused or boundary in {"rejected-reply", "closed-turn", "exhausted", "unproven-source"}
        original = invoke("swarm", "run", "--task", task, "--model", f"deepseek:{fixture.MODEL}",
                          "--worktree", f"1={assignment}", "--member-engine", "1=darwin", "--require-edit", "1",
                          "--draft-check", "1=exact", expected=-signal.SIGKILL if cut else 0, patched=boundary != "disabled")
        assert len(model.requests) == (4 if boundary == "focused-promise" else 3) and not counter.exists()
        if not cut:
            [failed] = original["members"]
            assert failed["result"]["recovery_state"] == "invalid_tool_arguments"
        if boundary == "disabled":
            return
        # An operator change to the profile applies to new assignments only.
        config.write_text(initial.replace("scope_limit_continuation=true", "scope_limit_continuation=false")
                          .replace("correct_argument_continuation=true", "correct_argument_continuation=false")
                          + "continue_after_argument_rejection=false\n")
        [batch] = invoke("swarm", "list")
        if boundary == "focused-steered":
            from wairu.sessions.journal import SessionJournal
            from wairu.sessions.swarm_inbox import submit_message
            from wairu.sessions.swarm_receipts import read_swarm

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            active = read_swarm(journal, str(origin), batch["id"])
            submit_message(journal, str(origin), active["session_id"], batch["id"], 1, 1, "owner-wait", owner_instruction)
        resumed = invoke("swarm", "resume", batch["id"], "--generation", "1", "--member", "1",
                         expected=1 if still_failed or boundary == "exhausted" else 0)
        timeline = invoke("swarm", "timeline", batch["id"], "--member", "1")["worker_events"]
        if still_failed:
            [worker] = resumed["members"]
            assert worker["state"] == "failed" and worker["result"]["worktree_writes"] == 0
            assert not counter.exists() and (checkout / "state.txt").read_bytes() == pending
            assert len(model.requests) == (5 if boundary == "focused-repeat" else 4)
            corrections = [row for row in timeline if (row.get("darwin_proposal_rejection") or {}).get("status")
                           == "required_edit_pending"]
            assert len(corrections) == (1 if boundary == "focused-repeat" else 0)
            if boundary == "focused-blocker":
                assert worker["result"]["error"] == "subagent requested escalation"
                assert "requires the owner's decision" in worker["result"]["summary"]
            if boundary == "focused-steered":
                assert any(row.get("inbox_delivery") for row in timeline)
            return
        if boundary == "exhausted":
            [failed] = resumed["members"]
            assert failed["state"] == "failed" and failed["result"]["error"] == "invalid_tool_proposal"
            assert failed["result"]["worktree_writes"] == 0 and failed["result"]["worktree_checkpoint"]
            assert len(model.requests) == 3 and not counter.exists()
            resumed = invoke("swarm", "follow", failed["agent_id"], task, "--engine", "darwin", "--require-edit",
                             "--draft-check", "exact")
        [worker] = resumed["members"]
        assert worker["state"] == "completed" and worker["result"]["worktree_writes"] == 1
        assert worker["result"]["verified_draft"]["state"] == "passed"
        assert len(model.requests) == (6 if focused or unproven else 5) and counter.read_text() == "verified\n"
        assert (origin / "state.txt").read_bytes() == pending and (checkout / "state.txt").read_bytes() == done
        [stopped] = [row for row in timeline if "darwin_argument_stop_at" in row]
        rejected = [
            row for row in timeline if row.get("darwin_proposal_rejection") and row["turn_id"] == stopped["turn_id"]
        ]
        assert len(rejected) == 2 and stopped["darwin_argument_stop_at"] == rejected[-1]["sequence"]
        if focused:
            [correction] = [row["darwin_argument_editor"] for row in timeline if "darwin_argument_editor" in row]
            assert correction == {"tool": "patch_file", "rejection": rejected[-1]["sequence"], "source_turn": stopped["turn_id"]}
            assert [row["darwin_reserved_edit_tools"] for row in timeline if "darwin_reserved_edit_tools" in row] == [
                ["patch_file"], ["patch_file"],
            ]
        else:
            assert not any("darwin_argument_editor" in row for row in timeline)
        assert "DO_NOT_ECHO_REJECTED_VALUE" not in json.dumps(timeline)
        assert "DO_NOT_ECHO_PROMISED_VALUE" not in json.dumps(timeline)
        expected_tools = ["read_file_ranges"]
        if unproven:
            expected_tools.append("read_file_ranges")
        if boundary != "exhausted":
            expected_tools.append("patch_file")
        assert [row["tool"] for row in timeline if row["kind"] == "tool.result"] == expected_tools



@pytest.mark.parametrize("mode", ["legacy", "scoped", "resume-next-turn"])
def test_darwin_keeps_the_reserve_for_a_second_required_file(tmp_path, mode):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    for name in ("first.txt", "second.txt"):
        (origin / name).write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    enabled = mode != "legacy"
    interrupted = mode == "resume-next-turn"
    pending_revision = byte_revision(b"pending\n")
    editors = {"edit_file", "patch_file", "patch_files"}

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            offered = {tool["function"]["name"] for tool in wire.get("tools", ())}
            if phase == 1:
                if enabled:
                    assert 'Required files without a settled net edit: ["first.txt", "second.txt"]' in text
                return [(f"view-{name}", "read_file_lines", {"path": name, "limit": 1})
                        for name in ("first.txt", "second.txt")]
            if phase == 2:
                return "first", "patch_file", {
                    "path": "first.txt", "expected_revision": pending_revision, "old_string": "pending", "new_string": "done",
                }
            if phase == 3:
                if not enabled:
                    assert "read_file_lines" in offered
                    return "one-last-inspection", "read_file_lines", {"path": "second.txt", "limit": 1}
                assert offered == editors
                assert 'Required files without a settled net edit: ["second.txt"]' in text
                assert "Tool positions available for inspections before the required edit: 0." in text
                if interrupted:
                    return "Final Answer: The first file is done. The second still needs an edit."
            if interrupted and phase == 4:
                assert "read_file_lines" in offered
                assert 'Required files without a settled net edit: ["second.txt"]' in text
                return "second-again", "read_file_lines", {"path": "second.txt", "limit": 1}
            if enabled and phase == (5 if interrupted else 3):
                if interrupted:
                    assert 'Required files without a settled net edit: ["second.txt"]' in text
                return "second", "patch_file", {
                    "path": "second.txt", "expected_revision": pending_revision, "old_string": "pending", "new_string": "done",
                }
            assert phase == (6 if interrupted else 4)
            if enabled:
                assert 'Required files without a settled net edit:' not in text or not offered
                if interrupted:
                    assert "Tool positions available for inspections before the required edit:" not in text
                    assert "read_file_lines" in offered
            return "Final Answer: The edits are recorded. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                         '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                         'max_tool_attempts=4\nreserve_edit_tool_positions=1\nscope_reserved_edit_decisions=true\n'
                         f'reserve_until_required_paths_edited={str(enabled).lower()}\n'
                         f'\n[wairu.subagents]\nrequired_edit_retry_turns={int(interrupted)}\n')
        entry = Path(sys.executable).with_name("wairu")
        launcher = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
original = RecordedWorkerTurn.add

async def add(self, kind, key, **body):
    result = await original(self, kind, key, **body)
    if self.iteration == 1 and kind == "tool.result" and body["result"]["tool_name"] == "read_file_lines":
        os._exit(73)
    return result

RecordedWorkerTurn.add = add
main()
"""

        def command(*args, cut=False):
            prefix = (sys.executable, "-B", "-c", launcher) if cut else (entry,)
            code, expired, stdout, stderr = fixture.invoke(prefix[0], [*prefix[1:], *flags[:2], *args], env, origin, 50)
            assert not writer.failures, writer.failures
            assert not expired and code == (73 if cut else 0), (stdout + stderr).decode(errors="replace")
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main",
                             "--owns", "first.txt", "--owns", "second.txt")["assignment"]
        run = command("swarm", "run", "--task", "Change both required files from pending to done.",
                      "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}", "--member-engine", "1=darwin",
                      "--require-edit-path", "1=first.txt", "--require-edit-path", "1=second.txt", cut=interrupted)
        if interrupted:
            assert len(writer.requests) == 4
            [batch] = command("swarm", "list")
            profile.write_text(profile.read_text().replace("reserve_until_required_paths_edited=true",
                                                           "reserve_until_required_paths_edited=false"))
            run = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        [worker] = run["members"]
        assert worker["state"] == ("completed" if enabled else "failed")
        assert worker["result"]["required_edits"]["missing"] == ([] if enabled else ["second.txt"])
        assert (checkout / "first.txt").read_text() == "done\n"
        assert (checkout / "second.txt").read_text() == ("done\n" if enabled else "pending\n")
        assert not fixture.git(origin, "status", "--porcelain")



@pytest.mark.parametrize("mode", ["legacy", "bounded", "resume", "broker-rejected"])
def test_darwin_preserves_bounded_source_for_two_required_edits(tmp_path, mode):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    sources = {}
    for name in ("first", "second"):
        header = f"{name}=pending\n{name}_verified=yes\n"
        body = "".join(f"{name}_example_{index}={'value ' * 10}\n" for index in range(50))
        sources[f"{name}.txt"] = (header + body).encode()
        (origin / f"{name}.txt").write_bytes(sources[f"{name}.txt"])
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    enabled = mode != "legacy"
    interrupted = mode == "resume"
    rejected = mode == "broker-rejected"
    edit_request = 5 if rejected else 2
    excerpt_chars = 180
    marker = "Verified numbered source for this edit decision."

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            count = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if count == 1:
                return [(f"read-{path}", "read_file_lines", {"path": path, "limit": 52}) for path in sources]
            if rejected and count == 2:
                return "invalid-atomic", "patch_files", {"files": [{
                    "path": "first.txt", "expected_revision": byte_revision(sources["first.txt"]),
                }]}
            if rejected and count == 3:
                assert not wire.get("tools")
                return "Evaluation: The patch lacked an action.\nProgress: 0%\nStep_Completed: no"
            if rejected and count == 4:
                assert not wire.get("tools")
                return "Plan:\n1. Use the saved reads to replace both settings.\nReasoning:\nThe rejected proposal had no effect."
            if count == edit_request:
                assert {tool["function"]["name"] for tool in wire["tools"]} == {"edit_file", "patch_file", "patch_files"}
                if not enabled:
                    assert marker not in text
                    return "Final Answer: NEEDS_ESCALATION: Missing bounded edit source."
                packet = json.loads(text.split(marker, 1)[1].splitlines()[1])
                assert [window["path"] for window in packet] == list(sources)
                assert sum(len("\n".join(window["lines"])) for window in packet) <= excerpt_chars
                files = []
                for window in packet:
                    path = window["path"]
                    name = Path(path).stem
                    assert window["first_line"] == 1
                    assert window["lines"][:2] == [f"1|{name}=pending", f"2|{name}_verified=yes"]
                    assert window["revision"] == byte_revision(sources[path])
                    files.append({"path": path, "expected_revision": window["revision"],
                                  "edits": [{"old": window["lines"][0].split("|", 1)[1], "new": f"{name}=approved"}]})
                return "atomic", "patch_files", {"files": files}
            assert count == edit_request + 1 and not wire.get("tools")
            return "Final Answer: Updated both required settings. GOAL_COMPLETE"

    writer = Writer()
    launcher = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
original = RecordedWorkerTurn.add

async def add(self, kind, key, **body):
    result = await original(self, kind, key, **body)
    if kind == "attempt.started" and body.get("darwin_edit_correction_source"):
        os._exit(73)
    return result

RecordedWorkerTurn.add = add
main()
"""
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                          '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                          f'max_tool_attempts={4 if rejected else 3}\n'
                          'reserve_edit_tool_positions=1\nscope_reserved_edit_decisions=true\n'
                          f'edit_correction_max_paths={2 if enabled else 0}\nedit_correction_excerpt_chars={excerpt_chars}\n'
                          '\n[wairu.subagents]\nrequired_edit_retry_turns=0\n')

        def command(*args, cut=False, raw=False):
            prefix = (sys.executable, "-B", "-c", launcher) if cut else (Path(sys.executable).with_name("wairu"),)
            code, expired, stdout, stderr = fixture.invoke(prefix[0], [*prefix[1:], *flags[:2], *args], env, origin, 75)
            assert not writer.failures, writer.failures
            assert not expired and code == (73 if cut else 0), (stdout + stderr).decode(errors="replace")
            return None if cut else stdout.decode() if raw else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main",
                             "--owns", "first.txt", "--owns", "second.txt")["assignment"]
        run = command("swarm", "run", "--task", "Change both required settings from pending to approved.",
                      "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}", "--member-engine", "1=darwin",
                      "--require-edit-path", "1=first.txt", "--require-edit-path", "1=second.txt", cut=interrupted)
        if interrupted:
            assert len(writer.requests) == 1
            [batch] = command("swarm", "list")
            config.write_text(config.read_text().replace("edit_correction_max_paths=2", "edit_correction_max_paths=0"))
            run = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown")
        [worker] = run["members"]
        assert worker["state"] == ("completed" if enabled else "failed")
        assert worker["result"]["required_edits"]["missing"] == ([] if enabled else list(sources))
        for path, original in sources.items():
            expected = original.replace(b"=pending\n", b"=approved\n", 1) if enabled else original
            assert (checkout / path).read_bytes() == expected
        timeline = command("swarm", "timeline", run["batch_id"])
        phases = [event["darwin_edit_correction_source"] for event in timeline["worker_events"]
                  if "darwin_edit_correction_source" in event]
        assert len(phases) == (2 if interrupted else int(enabled))
        if phases:
            assert len(phases[0]["windows"]) == 2 and all(phase == phases[0] for phase in phases)
        if mode == "bounded":
            assert "Edit source · 2 saved windows" in command("swarm", "timeline", run["batch_id"], "--tree", raw=True)
        if rejected:
            assert [event["outcome"] for event in timeline["worker_events"]
                    if event["kind"] == "tool.result" and event["tool"] == "patch_files"] == ["skipped", "succeeded"]
        assert len(writer.requests) == edit_request + int(enabled)
        assert not fixture.git(origin, "status", "--porcelain")


@pytest.mark.parametrize("ending", ["ordinary", "step-limit", "unmarked-step-limit", "tool-limit", "operator-blocker",
                                     "model-claimed-limit", "inspection-only", "historical-archive", "archive-scope-withdrawn",
                                     "refreshed-iteration", "changed-pinned-phase"])
def test_darwin_continuation_reuses_the_assignment_and_prior_read_across_a_cut(tmp_path, ending):
    continuation_at_limit = ending in {"step-limit", "unmarked-step-limit", "tool-limit"}
    should_escalate = ending in {"operator-blocker", "model-claimed-limit"}
    withdraw_scope = ending == "archive-scope-withdrawn"
    block_changed_retry = ending == "changed-pinned-phase"
    refreshed = ending == "refreshed-iteration" or block_changed_retry
    archive = ending == "historical-archive" or withdraw_scope or refreshed
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    (origin / "source.txt").write_text("state=pending\n")
    if refreshed:
        (origin / "neighbour.txt").write_text("neighbour=unchanged\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    entry = Path(sys.executable).with_name("wairu")
    cut = """
import os
import signal
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def add(self, kind, key, **options):
    settled = await original(self, kind, key, **options)
    if os.environ.get("CUT_AFTER_DARWIN_FIRST_TURN") == "1" and self.iteration == 0 and kind == "turn.closed":
        os.kill(os.getpid(), signal.SIGKILL)
    if (self.iteration == 1 and kind == "attempt.started"
            and os.environ.get("CUT_AFTER_DARWIN_NEXT_START") == str(options["step"])):
        os.kill(os.getpid(), signal.SIGKILL)
    if (self.iteration == 1 and kind == "attempt.settled" and options["step"] == 0
            and (next_source := os.environ.get("DARWIN_TEST_SOURCE_AFTER_PLAN"))):
        (Path(self.worker.checkout.root) / "source.txt").write_text(next_source + "\\n")
    if os.environ.get("CUT_AFTER_DARWIN_ARCHIVE") == "1" and kind == "tool.result":
        result = options["result"]
        if result["tool_name"] == "read_worker_history" and (result.get("result") or {}).get("scope") == "historical worker source":
            os.kill(os.getpid(), signal.SIGKILL)
    if os.environ["CUT_AFTER_DARWIN_LIMIT"] == "1":
        if self.iteration == 0 and kind == "turn.closed":
            assert options["darwin_limit_reason"] in {"tool_attempt_limit", "forced_finalize", "synthesis_fallback"}
            os.kill(os.getpid(), signal.SIGKILL)
    elif (not os.environ.get("CUT_AFTER_DARWIN_NEXT_START") and self.iteration == 1 and kind == "attempt.settled"
            and options["darwin_input"]["operation"] == "cognitive.plan"):
        os.kill(os.getpid(), signal.SIGKILL)
    return settled
RecordedWorkerTurn.add = add
main()
"""
    inspection_only = ending == "inspection-only"
    assignment_text = ("Inspect source.txt and report its state without changing files." if inspection_only else
                       "Change the state in source.txt from pending to approved.")
    original_revision = byte_revision(b"state=pending\n")
    revised_revision = byte_revision(b"state=reviewed\n")
    decision_revision = byte_revision(b"state=revised-again\n") if refreshed else revised_revision
    latest_text = "state=revised-again" if block_changed_retry else "state=checked-after-retry"
    latest_revision = byte_revision(f"{latest_text}\n".encode()) if refreshed else revised_revision

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.history = None
            self.archive_receipt = None

        def answer(self, wire):
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            phase = len(self.requests)
            assert assignment_text in text
            if block_changed_retry:
                assert (checkout / "source.txt").read_text() != "state=checked-after-retry\n", (
                    "An authorized retry reached the provider after a pinned source changed."
                )
            if phase >= 4 and not archive:
                assert "Settled evidence from the preceding Darwin turn:" in text
                if continuation_at_limit:
                    assert "Darwin reached its per-turn limit" in text
                rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"source":')]
                [read] = [row for row in rows if "numbered_ranges" in row]
                [page] = read["numbered_ranges"]
                assert read["result_for"] and page["range"] == 1
                assert page["numbered_read"]["revision"] == original_revision
                assert page["numbered_read"]["lines"] == ["1|state=pending"]
                assert "1|state=pending" in text
                if self.history is not None:
                    assert read == self.history
                self.history = read
            if phase in (1, 4):
                if archive and phase == 4:
                    assert "1|state=pending" not in text, "The settled archive reused the original edit preimage"
                    if refreshed:
                        assert "read_current" in text and revised_revision in text and decision_revision not in text
                        assert "1|neighbour=unchanged" in text
                return "Plan:\n1. Advance the assigned state.\nReasoning:\nUse the recorded source."
            if phase == 2:
                ranges = [{"path": "source.txt", "offset": 1, "limit": 1}]
                if refreshed:
                    ranges.append({"path": "neighbour.txt", "offset": 1, "limit": 1})
                return "read-in-first-turn", "read_file_ranges", {"ranges": ranges}
            if phase == 3:
                if ending != "ordinary" and not archive:
                    if ending != "model-claimed-limit":
                        assert not wire.get("tools") and "reason:" in text
                    if inspection_only:
                        return "Final Answer: The source is available. I still need to report the observed state."
                    if ending == "unmarked-step-limit":
                        return "Final Answer: Inspection completed. The proposed edit is still pending."
                    reason = ("Step budget exhausted before edits could be written. A follow-up should use the saved revision."
                              if ending != "operator-blocker" else
                              "The owner needs to decide which state name is compatible with the public API.")
                    return f"Final Answer: Inspection completed.\n\nNEEDS_ESCALATION: {reason}"
                return "Final Answer: I inspected the state. The edit is still pending."
            if archive:
                if phase == 5:
                    assert "read_worker_history" in {tool["function"]["name"] for tool in wire["tools"]}
                    assert "1|state=pending" not in text
                    if refreshed:
                        seen = (decision_revision in text, latest_revision in text, revised_revision in text)
                        assert seen == (True, block_changed_retry, False), "The decision offered the pinned cursor"
                    return "archive-list", "read_worker_history", {"iteration": 0, "path": "source.txt"}
                if phase == 6:
                    assert original_revision in text and "1|state=pending" not in text
                    return "archived-read", "read_worker_history", {
                        "iteration": 0, "receipt": self.archive_receipt, "batch_index": 1, "line": 1,
                    }
                if phase == 7:
                    assert "historical worker source" in text and "1|state=pending" in text
                    assert original_revision in text and (latest_revision in text) == refreshed
                    return "current-file", "read_file_lines", {"path": "source.txt"}
                if phase == 8:
                    current = latest_text if refreshed else "state=reviewed"
                    assert f"1|{current}" in text and latest_revision in text
                    return "finish-edit", "patch_file", {
                        "path": "source.txt", "old_string": current, "new_string": "state=approved",
                        "expected_revision": latest_revision,
                    }
                assert phase == 9
                return "Final Answer: Updated the current state after comparing the historical page. GOAL_COMPLETE"
            if phase == 5:
                if inspection_only:
                    assert "Darwin reached its per-turn limit" not in text
                    assert "read_file_lines" in {tool["function"]["name"] for tool in wire["tools"]}
                    return "second-read", "read_file_lines", {"path": "source.txt"}
                if continuation_at_limit:
                    assert {tool["function"]["name"] for tool in wire["tools"]} == {
                        "patch_file", "edit_file", "patch_files",
                    }
                return "edit-in-continuation", "patch_file", {
                    "path": "source.txt", "old_string": "state=pending", "new_string": "state=approved",
                    "expected_revision": original_revision,
                }
            assert phase == 6
            if inspection_only:
                return "Final Answer: The initial state is still pending. GOAL_COMPLETE"
            return "Final Answer: Updated the state. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env["CUT_AFTER_DARWIN_LIMIT"] = str(int(continuation_at_limit))
        env["CUT_AFTER_DARWIN_FIRST_TURN"] = str(int(refreshed))
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write("\n[wairu.swarm_darwin]\ncontinue_after_limit=true\nscope_limit_continuation=true\n")
            stream.write(f"retire_stale_tool_sources={str(refreshed).lower()}\n")
            if refreshed and not block_changed_retry:
                stream.write("verify_retry_source_revisions=false\n")
            stream.write(f"turn_history_bytes={0 if archive and not refreshed else 8192}\n")
            if archive:
                stream.write("recall_source_reads=true\n")
            if ending in {"step-limit", "unmarked-step-limit", "inspection-only"}:
                stream.write("max_iterations=2\n")
            if ending in {"tool-limit", "operator-blocker"}:
                stream.write("max_tool_attempts=1\nfinalize_on_tool_limit=true\n")
            stream.write("[wairu.subagents]\nmax_iterations_per_child=2\n"
                         "[wairu.plugins.files]\nbatch_reads=true\n")

        def command(*args, interrupted=False, expected=0):
            launch = (sys.executable, ["-c", cut]) if interrupted else (entry, [])
            code, expired, out, err = fixture.invoke(launch[0], [*launch[1], *flags[:2], *args], env, origin, 60)
            assert not writer.failures, writer.failures
            assert not expired and code == (-signal.SIGKILL if interrupted else expected), (
                (out + err).decode(errors="replace"),
            )
            return None if interrupted else json.loads(out)

        owned = ("--owns", "neighbour.txt") if refreshed else ()
        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt", *owned)
        required = () if inspection_only else ("--require-edit", "1")
        launch = command("swarm", "run", "--task", assignment_text, "--model", f"deepseek:{fixture.MODEL}",
                         "--worktree", f"1={assignment['assignment']}", "--member-engine", "1=darwin", *required,
                         interrupted=not should_escalate)
        at_cut = 4 if not refreshed and (ending == "ordinary" or inspection_only or archive) else 3
        assert len(writer.requests) == at_cut and (checkout / "source.txt").read_text() == "state=pending\n"
        if should_escalate:
            [member] = launch["members"]
            assert member["state"] == "failed" and member["result"]["error"] == "subagent requested escalation"
            assert member["result"]["worktree_writes"] == 0
            return
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(origin), "swarm")
        config.write_text(config.read_text().replace("turn_history_bytes=8192", "turn_history_bytes=0")
                          .replace("recall_source_reads=true", "recall_source_reads=false")
                          .replace("continue_after_limit=true", "continue_after_limit=false"))
        if block_changed_retry:
            config.write_text(config.read_text().replace("[wairu.swarm_darwin]\n", "[wairu.swarm_darwin]\nverify_retry_source_revisions=false\n"))
        if archive:
            (checkout / "source.txt").write_text("state=reviewed\n")
            [original_read] = [event for event in command("swarm", "timeline", batch["id"], "--member", "1")["worker_events"]
                               if event["kind"] == "tool.result"]
            writer.archive_receipt = original_read["sequence"]
        [recovery] = command("swarm", "recovery", batch["id"])["workers"]
        assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
        assert ("turn is settled" if refreshed else "phase is settled") in recovery["reason"]
        assert len(writer.requests) == at_cut
        generation = 1
        if refreshed:
            env["CUT_AFTER_DARWIN_NEXT_START"] = "0"
            command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", interrupted=True)
            assert len(writer.requests) == 3
            if block_changed_retry:
                # The planner now pins its source too. Change the file only after the
                # saved plan settles so this case still isolates the next phase's resend.
                env["DARWIN_TEST_SOURCE_AFTER_PLAN"] = "state=revised-again"
            else:
                (checkout / "source.txt").write_text("state=revised-again\n")
            env["CUT_AFTER_DARWIN_NEXT_START"] = "1"
            command("swarm", "resume", batch["id"], "--generation", "2", "--member", "1", "--retry-unknown", interrupted=True)
            env.pop("CUT_AFTER_DARWIN_NEXT_START")
            env.pop("DARWIN_TEST_SOURCE_AFTER_PLAN", None)
            assert len(writer.requests) == 4
            (checkout / "source.txt").write_text("state=checked-after-retry\n")
            if block_changed_retry:
                blocked = command("swarm", "resume", batch["id"], "--generation", "3", "--member", "1",
                                  "--retry-unknown", expected=1)
                [stopped] = blocked["members"]
                assert stopped["result"]["recovery_state"] == "worker_retry_source_changed"
                assert len(writer.requests) == 4
                [recovery] = command("swarm", "recovery", batch["id"])["workers"]
                assert recovery["action"] == "resume" and not recovery["retry_unknown"]
                assert "source.txt" in recovery["reason"] and "changed" in recovery["reason"]
                assert len(writer.requests) == 4 and (checkout / "source.txt").read_text() == "state=checked-after-retry\n"
                (checkout / "source.txt").write_text(f"{latest_text}\n")
                report = command("swarm", "resume", batch["id"], "--generation", "4", "--member", "1")
            else:
                report = command("swarm", "resume", batch["id"], "--generation", "3", "--member", "1", "--retry-unknown")
            turns = (list(journal.replay(str(origin), "swarm-turn", row["id"]))
                     for row in journal.streams(str(origin), "swarm-turn"))
            [events] = [turn for turn in turns if "darwin_opening_source_revisions" in turn[0]["body"]]
            assert events[0]["body"]["darwin_opening_source_revisions"] == {
                "source.txt": revised_revision, "neighbour.txt": byte_revision(b"neighbour=unchanged\n"),
            }
            for step in (0, 1):
                first, second = [row["body"] for row in events
                                 if row["kind"] == "attempt.started" and row["body"]["step"] == step]
                assert first["darwin_input"] == second["darwin_input"]
                assert first["darwin_live_source_revisions"] == second["darwin_live_source_revisions"]
                if step:
                    assert first["darwin_live_source_revisions"]["source.txt"] == decision_revision
                elif block_changed_retry:
                    assert first["darwin_live_source_revisions"]["source.txt"] == revised_revision
            generation = None
        elif archive:
            env["CUT_AFTER_DARWIN_ARCHIVE"] = "1"
            command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", interrupted=True)
            assert len(writer.requests) == 6
            assert (checkout / "source.txt").read_text() == "state=reviewed\n"
            [recovery] = command("swarm", "recovery", batch["id"])["workers"]
            assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
            generation = 2
        if withdraw_scope:
            outside = tmp_path / "outside.txt"
            outside.write_text("outside the worktree\n")
            (checkout / "source.txt").unlink()
            (checkout / "source.txt").symlink_to(outside)
        if generation is not None:
            report = command("swarm", "resume", batch["id"], "--generation", str(generation), "--member", "1",
                             expected=int(withdraw_scope))
        [member] = report["members"]
        if withdraw_scope:
            assert member["state"] == "failed" and member["result"]["recovery_state"] == "worker_source_changed"
            assert len(writer.requests) == 6 and outside.read_text() == "outside the worktree\n"
            return
        assert member["engine_policy"].get("turn_history_bytes", 0) == (0 if archive and not refreshed else 8192)
        if archive:
            assert member["engine_policy"]["recall_source_reads"] is True
            assert member["engine_policy"]["preserve_original_assignment"] is True
        assert member["engine_policy"]["continue_after_limit"] is True
        assert member["state"] == "completed" and member["result"]["worktree_writes"] == (0 if inspection_only else 1)
        timeline = command("swarm", "timeline", batch["id"], "--member", "1")

    assert len(writer.requests) == (9 if archive else 6)
    assert (checkout / "source.txt").read_text() == ("state=pending\n" if inspection_only else "state=approved\n")
    assert (origin / "source.txt").read_text() == "state=pending\n"
    additional = [(1, "read_worker_history"), (1, "read_worker_history"), (1, "read_file_lines")] if archive else []
    assert [(row["iteration"], row["tool"]) for row in timeline["worker_events"] if row["kind"] == "tool.result"] == [
        (0, "read_file_ranges"), *additional, (1, "read_file_lines" if inspection_only else "patch_file"),
    ]
    reasons = [row["darwin_limit_reason"] for row in timeline["worker_events"] if "darwin_limit_reason" in row]
    expected = {"ordinary": [], "historical-archive": [], "refreshed-iteration": [], "changed-pinned-phase": [], "step-limit": ["forced_finalize"] * 2, "unmarked-step-limit": ["forced_finalize"] * 2,
                "inspection-only": ["forced_finalize"] * 2,
                "tool-limit": ["tool_attempt_limit"] * 2}
    assert reasons == expected[ending]


@pytest.mark.parametrize("history", ["omitted-read", "changed-transcript", "refreshed-brief", "source-budget", "refreshed-phase"])
def test_darwin_follow_recovers_historical_and_current_source(tmp_path, history):
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    historical = "archive-key=historical-2471"
    current = "archive-key=current-5893"
    written = "archive-key=verified-8319"
    neighbour = "neighbour-key=unchanged-3341"
    limited = history == "source-budget"
    recheck_phase = history == "refreshed-phase"
    latest = "archive-key=latest-4793" if recheck_phase else current
    large_brief = history in {"refreshed-brief", "source-budget", "refreshed-phase"}
    alter_transcript = history == "changed-transcript"
    filler = [(f"{index}: unchanged reference material for the shared review. " * 7).strip() for index in range(15)]
    original = "\n".join([*filler[:7], historical, *filler[7:]]) + "\n"
    (origin / "source.txt").write_text(original)
    if large_brief:
        (origin / "neighbour.txt").write_text(neighbour + "\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "original")
    initial_revision = byte_revision(original.encode())
    live_revision = byte_revision(original.replace(historical, current).encode())
    latest_revision = byte_revision(original.replace(historical, latest).encode())
    follow_task = "Recover the old reference from the saved reads, verify the current file, and update the reference."
    entry = Path(sys.executable).with_name("wairu")
    cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def add(self, kind, key, **fields):
    result = await original(self, kind, key, **fields)
    if kind == "tool.result" and fields["result"].get("tool_name") == "read_worker_history":
        page = fields["result"].get("result") or {}
        if page.get("prior") is True and page.get("scope") == "historical worker source":
            os.kill(os.getpid(), signal.SIGKILL)
    return result
RecordedWorkerTurn.add = add
main()
"""

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.following = False
            self.prior_receipt = None

        def answer(self, wire):
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            phase = len(self.requests)
            if phase in (1, 5):
                if phase == 5:
                    assert follow_task in text
                    assert historical not in text, "The opening request reused a superseded source page"
                    if large_brief:
                        if limited:
                            assert "source_revision_superseded" not in text and "read_current" not in text
                            assert "source_state" in text and "unavailable" in text and neighbour not in text
                        else:
                            assert "source_revision_superseded" in text
                            assert "read_current" in text and live_revision in text and neighbour in text
                    if recheck_phase:
                        assert latest_revision not in text
                return "Plan:\n1. Check the source evidence and update the assigned reference."
            if phase == 2:
                ranges = [{"path": "source.txt", "limit": 16}]
                if large_brief:
                    ranges = [{"path": "source.txt", "offset": 8, "limit": 1}, {"path": "neighbour.txt", "limit": 1}]
                return "original-page", "read_file_ranges", {"ranges": ranges}
            if phase == 3:
                assert f"8|{historical}" in text and initial_revision in text
                return "edit-first", "patch_file", {
                    "path": "source.txt", "old_string": historical, "new_string": current,
                    "expected_revision": initial_revision,
                }
            if phase == 4:
                return "Final Answer: Updated the first recorded reference. GOAL_COMPLETE"
            assert self.following
            if recheck_phase:
                if phase == 6:
                    return "check-neighbour", "read_file_ranges", {"ranges": [{"path": "neighbour.txt", "limit": 1}]}
                phase -= 1
            if phase == 6:
                offered = {tool["function"]["name"]: tool["function"]["parameters"] for tool in wire["tools"]}
                assert "prior" in offered["read_worker_history"]["properties"]
                assert historical not in text
                if recheck_phase:
                    assert latest_revision not in text and neighbour in text
                    (checkout / "source.txt").write_text(original.replace(historical, latest))
                return "prior-list", "read_worker_history", {"prior": True, "path": "source.txt"}
            if phase == 7:
                assert initial_revision in text, "The prior read listing lost its revision"
                assert historical not in text, "The archive listing included the raw page"
                if recheck_phase:
                    assert latest_revision in text and neighbour in text, "The decision retained the planning cursor"
                receipts = set(re.findall(r'"receipt"\s*:\s*(\d+)', text.replace(r'\"', '"')))
                assert str(self.prior_receipt) in receipts, "The archived source receipt was absent from the listing"
                return "prior-file", "read_worker_history", {
                    "prior": True, "receipt": self.prior_receipt, "batch_index": 1, "line": 8, "limit": 60,
                }
            if phase == 8:
                assert f"8|{historical}" in text and initial_revision in text
                if not large_brief:
                    assert current not in text
                return "current-file", "read_file_lines", {"path": "source.txt", "offset": 8, "limit": 1}
            if phase == 9:
                assert f"8|{latest}" in text and latest_revision in text
                return "edit-followed", "patch_file", {
                    "path": "source.txt", "old_string": latest, "new_string": written, "expected_revision": latest_revision,
                }
            assert phase == 10
            return "Final Answer: Updated the reference after verifying the archived and live text. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as stream:
            stream.write(f"\n[wairu.swarm_darwin]\nfollow_history_bytes={16384 if large_brief else 1024}\n"
                         "recall_source_reads=true\n")
            if limited:
                stream.write("source_live_max_bytes=1\n")
            stream.write("[wairu.plugins.files]\nbatch_reads=true\n")

        def command(*args, interrupted=False, expected=0):
            runner = (sys.executable, ["-c", cut]) if interrupted else (entry, [])
            code, expired, out, err = fixture.invoke(runner[0], [*runner[1], *flags[:2], *args], env, origin, 80)
            assert not writer.failures, writer.failures
            assert not expired and code == (-signal.SIGKILL if interrupted else expected), (out + err).decode(errors="replace")
            if expected:
                return (out + err).decode(errors="replace")
            return None if interrupted else json.loads(out)

        owned = ("--owns", "neighbour.txt") if large_brief else ()
        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt", *owned)
        initial = command("swarm", "run", "--task", "Inspect and update the assigned archive reference.",
                          "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                          "--member-engine", "1=darwin", "--require-edit", "1")
        assert initial["state"] == "completed" and len(writer.requests) == 4
        [member] = initial["members"]
        transcript = tmp_path / "sessions" / f"{member['result']['transcript']['session_id']}.json"
        messages = [message for message in json.loads(transcript.read_text())["messages"] if message["role"] != "system"]
        [writer.prior_receipt] = [index for index, message in enumerate(messages, 1)
                                  if message["role"] == "tool" and historical in message["content"]]
        writer.following = True
        command("swarm", "follow", member["agent_id"], follow_task, "--engine", "darwin", "--require-edit", interrupted=True)
        assert len(writer.requests) == 7 + recheck_phase and latest in (checkout / "source.txt").read_text()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [successor] = [row for row in journal.streams(str(origin), "swarm") if row["id"] != initial["batch_id"]]
        batch = successor["id"]
        [recovery] = command("swarm", "recovery", batch)["workers"]
        assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
        if alter_transcript:
            saved = transcript.read_text()
            assert historical in saved
            transcript.write_text(saved.replace(historical, "archive-key=forged-0000"))
        profile.write_text(profile.read_text().replace("recall_source_reads=true", "recall_source_reads=false"))
        followed = command("swarm", "resume", batch, "--generation", "1", "--member", "1", expected=2 if alter_transcript else 0)
        if alter_transcript:
            assert "Saved worker conversation differs from the admitted prefix" in followed
            assert len(writer.requests) == 7 and current in (checkout / "source.txt").read_text()
            return
        assert followed["state"] == "completed"
        [worker] = followed["members"]
        assert worker["agent_id"] == member["agent_id"] and worker["source_id"] == member["id"]
        assert worker["engine_policy"]["follow_history"]["recall_source_reads"] is True
        assert worker["result"]["transcript"]["messages"] > member["result"]["transcript"]["messages"]
        timeline = command("swarm", "timeline", batch, "--member", "1")
    assert [row["tool"] for row in timeline["worker_events"] if row["kind"] == "tool.result"] == [
        *(["read_file_ranges"] if recheck_phase else []), "read_worker_history", "read_worker_history", "read_file_lines", "patch_file",
    ]
    assert len(writer.requests) == 10 + recheck_phase and written in (checkout / "source.txt").read_text()
    assert (origin / "source.txt").read_text() == original


@pytest.mark.parametrize("transition", ["follow", "settled-turn"])
def test_darwin_refreshes_an_inherited_grep_of_a_read_only_dependency(tmp_path, transition):
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    old, current, latest = ("RULE-old-dependency", "RULE-current-dependency", "RULE-latest-dependency")
    neighbour = "RULE-stable-sibling"
    (origin / "dependency.txt").write_text(old + "\n")
    (origin / "neighbor.txt").write_text(neighbour + "\n")
    (origin / "remainder.txt").write_text("RULE-third-match\n")
    (origin / "state.txt").write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    cli = Path(sys.executable).with_name("wairu")
    dependency = checkout / "dependency.txt"
    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop(self, kind, key, **body):
    await record(self, kind, key, **body)
    if kind == 'attempt.started' and body['step'] == 0:
        os._exit(74)
RecordedWorkerTurn.add = stop
main()
"""

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if phase == 1:
                return "Plan:\n1. Inspect the dependency rules."
            if phase == 2:
                return "lookup", "grep", {"pattern": "RULE", "include": "*.txt", "max_results": 2, "view": "grouped"}
            if phase == 3:
                assert old in text and neighbour in text and "next_search" in text
                dependency.write_text(current + "\n")
                if transition == "follow":
                    return "Final Answer: Measured the original rule. GOAL_COMPLETE"
                return "Final Answer: Measured the original rule. The edit is still pending."
            if phase >= 4:
                if old in text or neighbour not in text:
                    raise ValueError(f"Phase {phase} kept old dependency={old in text}, sibling={neighbour in text}")
                assert "rerun_search" in text and "next_search" not in text
                expected = current if phase < 8 else latest
                assert byte_revision((expected + "\n").encode()) in text
            if phase == 4:
                return "Plan:\n1. Confirm the dependency.\n2. Record the current rule in the assigned file."
            if phase == 5:
                return "target", "read_file_lines", {"path": "state.txt", "limit": 1}
            if phase == 6:
                return "prepare", "patch_file", {"path": "state.txt", "old_string": "pending", "new_string": "checking",
                                                  "expected_revision": byte_revision(b"pending\n")}
            if phase == 7:
                assert (checkout / "state.txt").read_text() == "checking\n"
                dependency.write_text(latest + "\n")
                return "dependency", "read_file_lines", {"path": "dependency.txt", "limit": 1}
            if phase == 8:
                assert f"1|{latest}" in text and byte_revision((current + "\n").encode()) not in text
                return "record", "patch_file", {"path": "state.txt", "old_string": "checking", "new_string": latest,
                                                 "expected_revision": byte_revision(b"checking\n")}
            assert phase == 9
            return "Final Answer: Recorded the verified dependency rule. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write("\n[wairu.swarm_darwin]\nturn_history_bytes=16384\n"
                         '[wairu.subagents]\nmax_iterations_per_child=2\n')

        def run(*args, cut_before_send=False):
            launch, prefix = (sys.executable, ["-B", "-c", cut]) if cut_before_send else (cli, [])
            code, expired, out, err = fixture.invoke(launch, [*prefix, *flags[:2], *args], env, origin, 65)
            assert (code, expired, writer.failures) == (74 if cut_before_send else 0, False, []), (out, err, writer.failures)
            return None if cut_before_send else json.loads(out)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "state.txt")["assignment"]
        batch = run("swarm", "run", "--task", "Inspect the dependency rule.",
                    "--model", f"deepseek:{fixture.MODEL}", "--member-engine", "1=darwin",
                    "--worktree", f"1={assignment}")
        if transition == "follow":
            assert batch["state"] == "completed" and len(writer.requests) == 3
            [first] = batch["members"]
            run("swarm", "follow", first["agent_id"], "Record the current dependency rule in state.txt.",
                "--engine", "darwin", "--require-edit", cut_before_send=True)
            assert len(writer.requests) == 3
            [follow] = [row for row in run("swarm", "list") if row["id"] != batch["batch_id"]]
            profile.write_text(profile.read_text().replace(
                "turn_history_bytes=16384\n", "turn_history_bytes=16384\nretire_archived_grep_sources=false\n",
            ))
            batch = run("swarm", "resume", follow["id"], "--generation", "1", "--member", "1", "--retry-unknown")
        assert batch["state"] == "completed" and len(writer.requests) == 9, (
            [member.get("result") for member in batch["members"]], len(writer.requests),
        )
        assert batch["members"][0]["engine"] == "darwin"
        assert (checkout / "state.txt").read_text() == latest + "\n"
        assert dependency.read_text() == latest + "\n"
    assert (origin / "dependency.txt").read_text() == old + "\n"
    assert (origin / "state.txt").read_text() == "pending\n"


@pytest.mark.parametrize(
    "boundary", ["completion", "closed-partial", "restart", "revised", "drift", "exhausted", "owner-blocked"],
)
def test_darwin_retries_missing_named_files_from_recorded_edits(tmp_path, boundary):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    required = ["source.txt", "regression test.txt"]
    interrupted = boundary in ("closed-partial", "restart", "revised", "drift")
    for name in (*required, "notes.txt"):
        (origin / name).write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    assignment_text = "Update the source and add the named regression."
    remaining = f"The host has no settled net edit for {json.dumps(required[1:])}"
    cut = f"""
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def add(self, kind, key, **body):
    result = await original(self, kind, key, **body)
    if ({boundary!r} == "restart" and kind == "turn.opened" and {remaining!r} in body["prompt"]
            or {boundary!r} == "closed-partial" and self.iteration == 0 and kind == "turn.closed"
            or {boundary!r} in ("revised", "drift") and self.iteration == 1 and kind == "turn.closed"):
        os.kill(os.getpid(), signal.SIGKILL)
    return result

RecordedWorkerTurn.add = add
main()
"""

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def edit(self, call_id, path, *, before="pending", after="done"):
            return call_id, "patch_file", {
                "path": path, "old_string": before, "new_string": after,
                "expected_revision": byte_revision(f"{before}\n".encode()),
            }

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            assert assignment_text in text
            if phase == 1:
                return "Plan:\n1. Update the source.\n2. Add the named regression.\nReasoning:\nThe change is scoped."
            if phase == 2:
                return self.edit("source", required[0])
            if phase == 3:
                if boundary == "owner-blocked":
                    return "Final Answer: Source updated.\n\nNEEDS_ESCALATION: The owner must confirm the regression behavior."
                if boundary == "restart":
                    return "Final Answer: The source is updated. I will add the regression next."
                return "Final Answer: The source is updated. GOAL_COMPLETE"
            retry = phase >= (7 if boundary == "restart" else 4)
            if retry:
                assert remaining in text
                source = "recent Darwin turns" if boundary == "restart" else "preceding Darwin turn"
                assert f"Settled evidence from the {source}:" in text
            if phase == 4 or (boundary == "restart" and phase == 7):
                return "Plan:\n1. Work on the remaining file.\nReasoning:\nUse the original assignment."
            if boundary == "restart" and phase == 5:
                return self.edit("notes", "notes.txt")
            if boundary == "restart" and phase == 6:
                return "Final Answer: Notes updated. I will add the regression next."
            if phase == (8 if boundary == "restart" else 5):
                if boundary == "exhausted":
                    return "Final Answer: I still intend to add the regression."
                names = {tool["function"]["name"] for tool in wire["tools"]}
                assert {"patch_file", "read_file_lines"} <= names
                if boundary == "revised":
                    return self.edit("revise-source", required[0], before="done", after="revised")
                return self.edit("regression", required[1])
            if boundary == "revised" and phase == 6:
                return self.edit("regression", required[1])
            assert phase == {"restart": 9, "revised": 7}.get(boundary, 6)
            return "Final Answer: Both required files are updated. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as stream:
            stream.write(
                "\n[wairu.swarm_darwin]\nturn_history_bytes=8192\n"
                "[wairu.subagents]\nmax_iterations_per_child=4\nrequired_edit_retry_turns=1\n"
                "required_edit_read_limit_turns=1\nrequired_edit_count_uncapped_turns=true\n"
                "required_edit_focus_read_rounds=0\n"
            )

        def run(*args, stopped=False, expected_code=0):
            launcher = (sys.executable, "-B", "-c", cut) if stopped else (entry,)
            code, expired, out, err = fixture.invoke(launcher[0], [*launcher[1:], *flags[:2], *args], env, origin, 90)
            assert not expired and code == (-signal.SIGKILL if stopped else expected_code), (
                (out + err).decode(errors="replace"), writer.failures,
            )
            assert not writer.failures, writer.failures
            return None if stopped else json.loads(out)

        prepared = run("worktree", "create", str(checkout), "--target", "main", "--owns", required[0],
                       "--owns", required[1], "--owns", "notes.txt")
        outcome = run(
            "swarm", "run", "--task", assignment_text, "--model", f"deepseek:{fixture.MODEL}",
            "--worktree", f"1={prepared['assignment']}", "--member-engine", "1=darwin",
            "--require-edit-path", f"1={required[0]}", "--require-edit-path", f"1={required[1]}",
            stopped=interrupted,
        )
        if interrupted:
            assert len(writer.requests) == {"closed-partial": 3, "restart": 6, "revised": 7, "drift": 6}[boundary]
            if boundary in ("closed-partial", "restart"):
                assert (checkout / required[1]).read_text() == "pending\n"
            else:
                assert (checkout / required[1]).read_text() == "done\n"
            [batch] = run("swarm", "list")
            profile.write_text(profile.read_text().replace("required_edit_retry_turns=1", "required_edit_retry_turns=0")
                               .replace("required_edit_read_limit_turns=1", "required_edit_read_limit_turns=0")
                               .replace("turn_history_bytes=8192", "turn_history_bytes=0"))
            if boundary == "drift":
                (checkout / required[1]).write_text("operator change\n")
            outcome = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1",
                          expected_code=1 if boundary == "drift" else 0)
        [member] = outcome["members"]
        result = member["result"]
        assert len(writer.requests) == {
            "completion": 6, "closed-partial": 6, "restart": 9, "revised": 7, "drift": 6,
            "exhausted": 5, "owner-blocked": 3,
        }[boundary]
        assert (checkout / required[0]).read_text() == ("revised\n" if boundary == "revised" else "done\n")
        completed = boundary in ("completion", "closed-partial", "restart", "revised")
        expected_regression = "done\n" if completed else "operator change\n" if boundary == "drift" else "pending\n"
        assert (checkout / required[1]).read_text() == expected_regression
        assert [edit["path"] for edit in result["required_edits"]["edits"]] == (required if completed else required[:1])
        assert result["iterations"] == {
            "completion": 2, "closed-partial": 2, "restart": 3, "revised": 2, "drift": 2,
            "exhausted": 2, "owner-blocked": 1,
        }[boundary]
        assert member["state"] == ("completed" if completed else "failed")
        if not completed:
            assert result["required_edits"]["missing"] == required[1:]
            assert result["error"] == (
                "subagent requested escalation" if boundary == "owner-blocked"
                else "The writer did not settle every required file edit"
            )


@pytest.mark.parametrize(
    ("history_turns", "boundary"),
    [(1, "saved-plan"), (3, "saved-plan"), (3, "closed-interim"), (3, "closed-terminal"),
     (3, "unknown-plan"), (3, "closed-deadline")],
    ids=["previous-turn-only", "rolling-history", "between-turns", "before-publication", "unconfirmed-phase",
         "deadline-before-publication"],
)
def test_darwin_keeps_a_numbered_read_across_a_report_only_turn(tmp_path, history_turns, boundary):
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    (origin / "source.txt").write_text("state=pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    assignment = "Change the state in source.txt from pending to approved."
    revision = byte_revision(b"state=pending\n")
    entry = Path(sys.executable).with_name("wairu")
    cut = """
import asyncio
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def add(self, kind, key, **options):
    boundary = os.environ["DARWIN_TEST_CUT"]
    plan = (self.iteration == 2 and kind == "attempt.settled"
            and options["darwin_input"]["operation"] == "cognitive.plan")
    if boundary == "unknown-plan" and plan:
        os.kill(os.getpid(), signal.SIGKILL)
    settled = await original(self, kind, key, **options)
    if ((boundary == "saved-plan" and plan)
        or (boundary == "closed-interim" and self.iteration == 1 and kind == "turn.closed")
        or (boundary == "closed-terminal" and self.iteration == 2 and kind == "turn.closed")):
        os.kill(os.getpid(), signal.SIGKILL)
    if boundary == "closed-deadline" and self.iteration == 2 and kind == "turn.closed":
        await asyncio.Event().wait()
    return settled
RecordedWorkerTurn.add = add
main()
"""

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.reads = 0
            self.pages = []

        def answer(self, wire):
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            phase = len(self.requests)
            assert assignment in text
            if phase >= 6:
                rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"source":')]
                pages = [row for row in rows if "numbered_ranges" in row]
                if phase > 6:
                    assert self.pages == pages
                self.pages = pages
                assert "The repair plan is ready" in text
            if phase in (1, 4, 6):
                return "Plan:\n1. Advance the assigned state.\nReasoning:\nUse the recorded source."
            if phase == 2 or (phase == 7 and not self.pages):
                self.reads += 1
                return "read-source", "read_file_ranges", {"ranges": [{"path": "source.txt", "offset": 1, "limit": 1}]}
            if phase == 3:
                return "Final Answer: Inspection completed. The edit is still pending."
            if phase == 5:
                return "Final Answer: The repair plan is ready. The edit is still pending."
            if phase == 7 or (phase == 8 and not self.pages):
                return "write-source", "patch_file", {
                    "path": "source.txt", "old_string": "state=pending", "new_string": "state=approved",
                    "expected_revision": revision,
                }
            return "Final Answer: Updated the state. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["DARWIN_TEST_CUT"] = boundary
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write("\n[wairu.swarm_darwin]\nturn_history_bytes=8192\nretire_stale_tool_sources=false\n")
            if history_turns == 1:
                stream.write("turn_history_turns=1\n")
            stream.write("[wairu.subagents]\nmax_iterations_per_child=3\n[wairu.plugins.files]\nbatch_reads=true\n")

        def command(*args, inject_cut=False, expected=0):
            launch = (sys.executable, ["-c", cut]) if inject_cut else (entry, [])
            killed = inject_cut and boundary != "closed-deadline"
            code, expired, out, err = fixture.invoke(launch[0], [*launch[1], *flags[:2], *args], env, origin, 60)
            assert not expired and code == (-signal.SIGKILL if killed else expected), (
                (out + err).decode(errors="replace"), writer.failures,
            )
            assert not writer.failures, writer.failures
            if killed:
                return None
            if expected:
                return (out + err).decode()
            return json.loads(out)

        prepared = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt")
        options = ("--member-timeout", "20") if boundary == "closed-deadline" else ()
        initial = command(
            "swarm", "run", "--task", assignment, "--model", f"deepseek:{fixture.MODEL}",
            "--worktree", f"1={prepared['assignment']}", "--member-engine", "1=darwin", "--require-edit", "1",
            *options, inject_cut=True,
        )
        if boundary == "closed-deadline":
            [failed] = initial["members"]
            assert failed["state"] == "failed" and failed["result"]["timed_out"] is True
            assert failed["dispatch_state"] == "saved_darwin_turn"
        terminal_cut = boundary in {"closed-terminal", "closed-deadline"}
        requests_at_cut = 8 if terminal_cut else 5 if boundary == "closed-interim" else 6
        assert len(writer.requests) == requests_at_cut
        assert (checkout / "source.txt").read_text() == (
            "state=approved\n" if terminal_cut else "state=pending\n"
        )
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(origin), "swarm")
        if history_turns > 1:
            config.write_text(config.read_text().replace(
                "turn_history_bytes=8192\n", "turn_history_bytes=8192\nturn_history_turns=1\n",
            ))
        [recovery] = command("swarm", "recovery", batch["id"])["workers"]
        resume = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert recovery["action"] == "resume"
        if boundary == "unknown-plan":
            assert recovery["retry_unknown"] is True
            assert "Ineligible swarm members" in command(*resume, expected=2)
            assert len(writer.requests) == requests_at_cut and (checkout / "source.txt").read_text() == "state=pending\n"
            return
        assert recovery["retry_unknown"] is False
        if boundary.startswith("closed-"):
            assert "Darwin turn is settled" in recovery["reason"]
        report = command(*resume)
        [member] = report["members"]
        assert member["state"] == "completed" and member["result"]["worktree_writes"] == 1
        if boundary == "closed-deadline":
            assert member["history"][-1]["result"]["timed_out"] is True

    assert (checkout / "source.txt").read_text() == "state=approved\n"
    assert (origin / "source.txt").read_text() == "state=pending\n"
    assert writer.reads == (2 if history_turns == 1 else 1)
    assert len(writer.requests) == (9 if history_turns == 1 else 8)
    assert member["engine_policy"].get("turn_history_turns", 1) == history_turns
    if history_turns > 1:
        [read] = writer.pages
        [page] = read["numbered_ranges"]
        assert page["numbered_read"]["revision"] == revision
        assert page["numbered_read"]["lines"] == ["1|state=pending"]


async def test_darwin_can_publish_a_longer_transcript_after_interrupted_delivery(monkeypatch):
    from llmcore.exceptions import SessionNotFoundError
    from llmcore.models import Message

    from wairu.sessions import swarm_darwin_archive as archive

    rows = [{"role": "assistant", "content": text, "timestamp": "1970-01-01T00:00:00+00:00"}
            for text in ("Inspected the source.", "Edited and verified both files. GOAL_COMPLETE")]
    turns = [{"id": key, "through_seq": 6} for key in ("inspection", "completion")]
    monkeypatch.setattr(archive, "_public_rows", lambda worker, count, prefix: (rows[:count], turns[:count]))
    sessions = {}

    class Store:
        async def get_session(self, ident):
            if ident not in sessions:
                raise SessionNotFoundError(ident)
            return sessions[ident]

        async def import_session(self, body, *, format, destination_id, destination_metadata, new_name):
            assert destination_id not in sessions and new_name == "worker-session" and format == "dict"
            sessions[destination_id] = SimpleNamespace(
                metadata=destination_metadata, context_items=[],
                messages=[Message.model_validate(row) for row in body["messages"]],
            )

    worker = SimpleNamespace(session="worker-session")
    client = Store()
    partial = await archive.publish_darwin_transcript(client, worker, SimpleNamespace(iterations=1))
    final = await archive.publish_darwin_transcript(client, worker, SimpleNamespace(iterations=2))
    assert partial == archive.darwin_transcript_id(worker.session) and final != partial
    assert sessions[partial].metadata["turns"] == turns[:1]
    assert sessions[final].metadata["turns"] == turns
    assert [message.content for message in sessions[final].messages] == [row["content"] for row in rows]
    assert await archive.publish_darwin_transcript(client, worker, SimpleNamespace(iterations=2)) == final
    assert len(sessions) == 2


_CUT_DRAFT_WRITER = """
import os
import signal
from pathlib import Path

from llmcore.api import LLMCore
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original_append = SessionJournal.append
original_import = LLMCore.import_session
original_add = RecordedWorkerTurn.add

def append(self, **options):
    result = original_append(self, **options)
    boundary = os.environ["DARWIN_DRAFT_CUT"]
    if (boundary == "check" and options["kind"] == "draft_check.settled"
            and len(Path(os.environ["DARWIN_DRAFT_COUNT"]).read_text().splitlines()) == 2):
        os.kill(os.getpid(), signal.SIGKILL)
    if boundary == "recover-passed" and options["kind"] == "worktree.reserved" and "recovered_draft" in options["body"]:
        os.kill(os.getpid(), signal.SIGKILL)
    return result

async def add(self, kind, key, **options):
    await original_add(self, kind, key, **options)
    boundary = os.environ["DARWIN_DRAFT_CUT"]
    if boundary in {"tool-limit-auto-repair", "tool-limit-host-handoff"} and kind == "turn.closed" and "draft_repair" in options:
        os.kill(os.getpid(), signal.SIGKILL)
    expected = {"recover-failed": 2, "recover-passed": 3}.get(boundary)
    if (expected is not None and kind == "attempt.started"
            and len(Path(os.environ["DARWIN_DRAFT_COUNT"]).read_text().splitlines()) == expected):
        os.kill(os.getpid(), signal.SIGKILL)

async def import_session(self, *args, **options):
    result = await original_import(self, *args, **options)
    if (os.environ["DARWIN_DRAFT_CUT"] == "transcript"
            and options.get("destination_metadata", {}).get("schema") == "wairu.swarm.darwin-transcript.v1"):
        os.kill(os.getpid(), signal.SIGKILL)
    return result

SessionJournal.append = append
LLMCore.import_session = import_session
RecordedWorkerTurn.add = add
main()
"""


@pytest.mark.parametrize("mode", ["direct", "observed", "resume-before-report", "inherited-history",
                                  "external-after-delivery", "external-pinned-retry",
                                  "external-grep-grouped", "external-grep-retry", "external-grep-deleted",
                                  "external-owned-path-limit", "external-grep-owned-byte-limit"])
def test_darwin_retires_superseded_native_source_in_the_next_phase(tmp_path, mode):
    import wairu

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    old, new = "pending source value", "verified source value"
    other = "a still current neighbouring source file"
    (origin / "source.txt").write_text(old + "\n")
    (origin / "neighbour.txt").write_text(other + "\n")
    grep = mode.startswith("external-grep-")
    if grep:
        (origin / "tail.txt").write_text("source outside the first match page\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    inherited = mode == "inherited-history"
    external = mode.startswith("external-")
    owned_limit = "-owned-" in mode
    pinned_retry = mode in ("external-pinned-retry", "external-grep-retry", "external-owned-path-limit")
    deleted = mode == "external-grep-deleted"
    latest = "latest external source value"
    repair_phase = 5 if inherited else 3

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if phase == 1 or (inherited and phase == 4):
                return "Plan:\n1. Read both files.\n2. Update the assigned source.\nReasoning:\nRetain the neighbouring file."
            if phase == 2:
                if grep:
                    return "search", "grep", {"pattern": "source", "include": "*.txt", "max_results": 2,
                                               "view": "lines" if pinned_retry else "grouped"}
                return "read", "read_file_ranges", {"ranges": [
                    {"path": "source.txt", "offset": 1, "limit": 1}, {"path": "neighbour.txt", "offset": 1, "limit": 1},
                ]}
            if inherited and phase == 3:
                assert "1|" + old in text and "1|" + other in text
                return "Final Answer: Read both files. The edit is still pending."
            if phase == repair_phase:
                if grep:
                    assert old in text and other in text and "next_search" in text
                else:
                    assert "1|" + old in text and "1|" + other in text
                if external:
                    return "neighbour", "read_file_lines", {"path": "neighbour.txt", "offset": 1, "limit": 1}
                return "repair", "patch_file", {"path": "source.txt", "old_string": old, "new_string": new,
                                               "expected_revision": byte_revision((old + "\n").encode())}
            if pinned_retry and phase == repair_phase + 2:
                assert "1|" + latest in text and "1|" + old not in text
                return "Final Answer: Checked the latest source. GOAL_COMPLETE"
            if phase != repair_phase + 1 or "source_revision_superseded" not in text:
                raise ValueError("Darwin kept old source evidence after the edit")
            assert ("1|" + old) not in text and ("1|" + other) in text
            if grep:
                if old in text or "rerun_search" not in text or "next_search" in text:
                    raise ValueError("Darwin did not replace the obsolete grep page and cursor")
                history = re.search(r'\{\s*"recent_iterations":', text)
                summaries = json.JSONDecoder().raw_decode(text[history.start():])[0]["recent_iterations"]
                [report] = [json.loads(row["tool_result"]["content"]) for row in summaries
                            if "rerun_search" in row.get("tool_result", {}).get("content", "")]
                assert report["count"] == 1
                [match] = report["matches"] if pinned_retry else report["files"]
                assert match["file"] == str(checkout / "neighbour.txt")
                assert other in json.dumps(match)
            if deleted:
                assert "missing" in text and "read_current" not in text
                return "Final Answer: The old search page was invalidated. GOAL_COMPLETE"
            assert byte_revision((new + "\n").encode()) in text
            if external:
                assert "read_current" in text
                if pinned_retry:
                    assert byte_revision((latest + "\n").encode()) not in text
                    return "fresh-read", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
                return "Final Answer: Checked the current source and kept the neighbouring file. GOAL_COMPLETE"
            return "Final Answer: Updated the assigned source and kept the neighbouring file. GOAL_COMPLETE"

    cli = Path(sys.executable).with_name("wairu")
    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["XDG_DATA_HOME"] = str(tmp_path / "data")
        env["PYTHONPATH"] = os.environ.get("PYTHONPATH", str(Path(wairu.__file__).resolve().parents[1]))
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write('\n[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
                         'retire_stale_tool_sources=true\n\n[wairu.plugins.files]\nbatch_reads=true\n')
        if mode == "observed":
            config.write_text(config.read_text().replace("retire_stale_tool_sources=true\n",
                                                         "retire_stale_tool_sources=true\nobserve_source_reads=true\n"))
        if inherited:
            config.write_text(config.read_text().replace("retire_stale_tool_sources=true\n",
                                                         "retire_stale_tool_sources=true\nturn_history_bytes=8192\n")
                              + "\n[wairu.subagents]\nmax_iterations_per_child=2\n")
        if owned_limit:
            limit = "source_live_max_paths=1" if not grep else f"source_live_max_bytes={len(other.encode()) + 3}"
            config.write_text(config.read_text().replace(
                "retire_stale_tool_sources=true\n", f"retire_stale_tool_sources=true\n{limit}\n",
            ))

        def run(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 75)
            assert not expired and code == 0 and not writer.failures, (error.decode(), output.decode(), writer.failures)
            return json.loads(output)

        additional_scope = () if owned_limit else ("--owns", "neighbour.txt")
        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt", *additional_scope)
        launch = ("swarm", "run", "--task", "Replace the assigned source value and retain its neighbour.",
                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                  "--member-engine", "1=darwin")
        if not external:
            launch += ("--require-edit", "1")
        if mode == "resume-before-report" or external:
            cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    if (kind, body.get('step')) == CUT:
        os._exit(74)

RecordedWorkerTurn.add = add
main()
"""
            cutoff = f"CUT = {('tool.result', 2) if external else ('attempt.started', 3)!r}\n" + cutoff
            code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", cutoff, *flags[:2], *launch], env, origin, 75)
            assert code == 74 and not expired and len(writer.requests) == 3, (output.decode(), error.decode(), writer.failures)
            if external:
                assert (checkout / "source.txt").read_text() == old + "\n"
                if deleted:
                    (checkout / "source.txt").unlink()
                else:
                    (checkout / "source.txt").write_text(new + "\n")
            if not deleted:
                assert (checkout / "source.txt").read_text() == new + "\n"
            config.write_text(config.read_text().replace(
                "retire_stale_tool_sources=true", "retire_stale_tool_sources=false\nsource_live_prefer_owned_paths=false",
            ))
            [interrupted] = run("swarm", "list")
            retry = ("swarm", "resume", interrupted["id"], "--generation", "1", "--member", "1", "--retry-unknown")
            if pinned_retry:
                stop_after_pin = "CUT = ('attempt.started', 3)\n" + cutoff.split("\n", 1)[1]
                code, expired, output, error = fixture.invoke(
                    sys.executable, ["-B", "-c", stop_after_pin, *flags[:2], *retry], env, origin, 75,
                )
                assert code == 74 and not expired and len(writer.requests) == 3, (output, error, writer.failures)
                (checkout / "source.txt").write_text(latest + "\n")
                retry = ("swarm", "resume", interrupted["id"], "--generation", "2", "--member", "1", "--retry-unknown")
            batch = run(*retry)
        else:
            batch = run(*launch)
        [member] = batch["members"]
        assert member["state"] == "completed" and len(writer.requests) == repair_phase + 1 + int(pinned_retry)
        if external:
            from wairu.sessions.swarm_timeline import format_swarm_timeline

            timeline = run("swarm", "timeline", batch["batch_id"])
            checks = [row["darwin_live_sources"] for row in timeline["worker_events"]
                      if row.get("step") == 3 and row.get("darwin_live_sources")]
            files_checked = 1 if owned_limit else 2
            assert checks == [{"files": files_checked, "missing": int(deleted), "reused": False}] + (
                [{"files": files_checked, "missing": 0, "reused": True}] if pinned_retry else []
            )
            text = format_swarm_timeline(timeline)
            assert f"Live source check · {files_checked} files · {int(deleted)} missing" in text
            if pinned_retry:
                assert f"Pinned source check reused · {files_checked} files · 0 missing" in text
        if deleted:
            assert not (checkout / "source.txt").exists()
        else:
            assert (checkout / "source.txt").read_text() == (latest if pinned_retry else new) + "\n"
        assert (checkout / "neighbour.txt").read_text() == other + "\n"
        assert (origin / "source.txt").read_text() == old + "\n"


@pytest.mark.parametrize("boundary", ["check", "transcript", "tool-limit", "tool-limit-failed-check",
                                     "recover-failed", "recover-passed", "tool-limit-auto-repair", "tool-limit-host-handoff",
                                     "tool-limit-timeout-handoff", "tool-limit-profile-handoff",
                                     "tool-limit-required-path-handoff", "tool-limit-required-path-only-handoff",
                                     "context-failed", "context-passed"])
def test_checked_darwin_writer_repairs_with_saved_feedback_and_publishes_delivery(tmp_path, boundary):
    timed_out = boundary == "tool-limit-timeout-handoff"
    multiple_checks = boundary == "tool-limit-profile-handoff"
    draft_only = boundary == "tool-limit-required-path-only-handoff"
    named_paths = boundary == "tool-limit-required-path-handoff" or draft_only
    host_handoff = boundary == "tool-limit-host-handoff" or timed_out or multiple_checks or named_paths
    if host_handoff:
        import inspect

        from llmcore.api import LLMCore

        if "allow_host_handoff" not in inspect.signature(LLMCore.describe_hosted_tool_engine).parameters:
            pytest.skip("requires hosted Darwin handoff capability")
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    if named_paths:
        (origin / "second.txt").write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    counter = tmp_path / "verifier-calls"
    verifier = (
        "import time\nfrom pathlib import Path\n"
        "text = Path('source.txt').read_text().strip()\n"
        f"with Path({str(counter)!r}).open('a') as output:\n    output.write(text + '\\n')\n"
        + ("if text == 'incomplete':\n    print('source.txt:1: expected verified', flush=True)\n    time.sleep(30)\n"
           if timed_out else "")
        + ("if Path('second.txt').read_text().strip() == 'ready' and text == 'incomplete':\n"
           "    raise SystemExit(0)\n" if named_paths else "")
        + "if text != 'verified':\n    print('Expected the text verified.')\n"
        + ("    print('source.txt:1: candidate failure')\n" if multiple_checks else "")
        + "    raise SystemExit(9)\n"
    )
    argv = json.dumps([sys.executable, "-B", "-c", verifier])
    profile = tmp_path / "verifier.toml"
    timeout = 3 if timed_out else 10
    profile_text = f'version=1\n[[checks]]\nname="candidate"\ntimeout_seconds={timeout}\nargv={argv}\n'
    second_counter = tmp_path / "acceptance-calls"
    if multiple_checks:
        acceptance = (
            "from pathlib import Path\n"
            "text = Path('source.txt').read_text()\n"
            f"with Path({str(second_counter)!r}).open('a') as output: output.write(text)\n"
            "if text != 'verified\\n':\n"
            "    print('source.txt:1: Acceptance expects the verified line and trailing newline.')\n"
            "    raise SystemExit(2)\n"
        )
        profile_text += '[[checks]]\nname="acceptance"\ntimeout_seconds=10\n'
        profile_text += f"argv={json.dumps([sys.executable, '-B', '-c', acceptance])}\n"
    profile.write_text(profile_text)
    entry = Path(sys.executable).with_name("wairu")
    wrapper = tmp_path / "cut-draft-writer"
    wrapper.write_text(f"#!{sys.executable}\n" + _CUT_DRAFT_WRITER)
    wrapper.chmod(0o700)
    limited = boundary.startswith("tool-limit")
    auto_repair = host_handoff or boundary == "tool-limit-auto-repair"
    failed_check = auto_repair or boundary == "tool-limit-failed-check"
    context_stop = boundary.startswith("context-")
    stop_phase = 4 if boundary == "context-failed" else 5

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            phase = len(self.requests)
            if context_stop and phase >= stop_phase:
                assert phase <= stop_phase + 1
                assert "Deliver the verified source" in text
                assert ("older_iterations_omitted" in text) == (phase > stop_phase)
                return fixture.HttpFailure(400, {"code": "context_length_exceeded", "message": "fixture limit"})
            if host_handoff and phase >= 5:
                phase += 1  # The host used the failed check instead of requesting phase five's synthesis.
            if auto_repair and phase >= 6:
                assert "Deliver the verified source" in text
                if timed_out:
                    assert "The selected verifier timed out" in text and '"timeout_seconds": 3' in text
                    assert '"lines": ["1|incomplete"]' in text
                else:
                    assert "The selected verifier still fails" in text and "Expected the text verified." in text
                if named_paths:
                    assert 'The host has no settled net edit for ["second.txt"]' in text
                    assert "This is a continuation. Reuse the saved source" in text
                if multiple_checks:
                    assert '"additional_diagnostics"' in text and '"name": "acceptance"' in text
                    assert '"name": "acceptance", "source_excerpts":' in text and '1|incomplete' in text
                    assert "Acceptance expects the verified line and trailing newline." in text
                if phase == 6:
                    assert not wire.get("tools")
                    return "Plan:\n1. Read and repair the source.\nReasoning:\nThe saved draft failed its verifier."
                if multiple_checks and phase == 7:
                    diagnostic = next(
                        json.loads(line) for line in text.splitlines()
                        if line.startswith('{"check": "@all", "diagnostics":')
                    )
                    [acceptance] = diagnostic["diagnostics"]["additional_diagnostics"]
                    [source] = acceptance["source_excerpts"]
                    [line] = source["lines"]
                    assert line == "1|incomplete"
                    return "repair-from-check", "patch_file", {
                        "path": source["path"], "old_string": line.partition("|")[2], "new_string": "verified",
                        "expected_revision": source["revision"],
                    }
                if multiple_checks and phase == 8:
                    assert "passed" in text
                    return "Final Answer: The draft passed after repair. GOAL_COMPLETE"
                if phase == 7:
                    return "read-for-repair", "read_file_lines", {"path": "second.txt" if named_paths else "source.txt"}
                if phase == 8:
                    if named_paths:
                        revision = byte_revision(b"pending\n")
                        assert revision in text
                        return "finish-second-file", "patch_file", {
                            "path": "second.txt", "old_string": "pending", "new_string": "ready",
                            "expected_revision": revision,
                        }
                    revision = byte_revision(b"incomplete\n")
                    if revision not in text:
                        raise ValueError("The repair decision is missing the checked-out source revision")
                    return "repair-after-limit", "patch_file", {
                        "path": "source.txt", "old_string": "incomplete", "new_string": "verified",
                        "expected_revision": revision,
                    }
                assert phase == 9 and "passed" in text
                return "Final Answer: The draft passed after repair. GOAL_COMPLETE"
            if '"review_evidence"' in text:
                [user] = [message["content"] for message in wire["messages"] if message["role"] == "user"]
                packet = json.loads(user)["review_evidence"]
                assert packet["recovered_draft"]["state"] == "failed" and packet["recovered_draft"]["exit_code"] == 9
                assert packet["recovered_draft"]["draft_commit"] != packet["head"]
                assert packet["verifications"][0]["state"] == "passed"
                assert "-original" in packet["diff"] and "+verified" in packet["diff"]
                assert "Expected the text verified." not in user and str(tmp_path) not in user
                return json.dumps({"choice": "approve", "rationale": "The patch and named check agree.",
                                   "strongest_objection": "The check covers one file.", "verification": "The check passed."})
            assert "Recorded base check." in text and "Expected the text verified." in text
            if "Repair the recovered source" in text:
                assert '"recovered_from"' in text and '"state": "failed"' in text
                if phase == 4:
                    assert not wire.get("tools")
                    return "Plan:\n1. Read the source and repair it.\nReasoning:\nReuse the saved diagnostic."
                if phase == 5:
                    return "read-recovered", "read_file_lines", {"path": "source.txt"}
                if phase == 6:
                    return "repair-recovered", "patch_file", {
                        "path": "source.txt", "old_string": "incomplete", "new_string": "verified",
                        "expected_revision": byte_revision(b"incomplete\n"),
                    }
                assert phase == 7
                [history] = [json.loads(line) for line in text.splitlines() if line.startswith('{"recent_iterations"')]
                edit = next(iteration["tool_result"] for iteration in reversed(history["recent_iterations"])
                            if iteration["action"]["name"] == "patch_file")
                assert json.loads(edit["content"])["draft_check"]["state"] == "passed"
                return "Final Answer: The repaired draft passed. GOAL_COMPLETE"
            if phase == 1:
                assert not wire.get("tools")
                return "Plan:\n1. Read, patch, and check.\nReasoning:\nPrivate draft plan."
            if phase == 2 or (limited and phase == 3):
                return "read-source", "read_file_lines", {"path": "source.txt"}
            if limited:
                if phase == 4:
                    [briefing] = [line for line in text.splitlines() if line.startswith('{"files":')]
                    duplicate = json.loads(briefing)["repeated_read"]
                    assert duplicate["receipt"] > duplicate["previous_receipt"]
                    assert duplicate["excerpt"] == "1|ori" and duplicate["excerpt_clipped"]
                    assert "repeated an unchanged page" in text
                phase -= 1
            if phase == 3:
                return "incomplete-edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "incomplete",
                    "expected_revision": byte_revision(b"original\n"),
                }
            [history] = [json.loads(line) for line in text.splitlines() if line.startswith('{"recent_iterations"')]
            edit = next(iteration["tool_result"] for iteration in reversed(history["recent_iterations"])
                        if iteration["action"]["name"] == "patch_file")
            checker = json.loads(edit["content"])["draft_check"]
            [revision_line] = [line for line in text.splitlines() if line.startswith('{"draft_check":')]
            revisions = json.loads(revision_line)
            assert revisions["draft_check"]["run"] == checker["run"]
            if phase == 4:
                assert (checker["state"], checker["exit_code"], checker["stdout"]) == (
                    "failed", 9, "Expected the text verified.\n",
                )
                if failed_check:
                    assert not wire.get("tools") and "native tool allowance is exhausted" in text
                    return "Final Answer: The draft passed. GOAL_COMPLETE"
                return "repair", "patch_file", {
                    "path": "source.txt", "old_string": "incomplete", "new_string": "verified",
                    "expected_revision": byte_revision(b"incomplete\n"),
                }
            assert phase == 5 and (checker["state"], checker["exit_code"]) == ("passed", 0)
            if limited:
                assert not wire.get("tools") and "native tool allowance is exhausted" in text
            return "Final Answer: The repaired draft passed. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        cut_point = ("tool-limit-host-handoff" if timed_out or multiple_checks or named_paths else
                     "transcript" if limited and not auto_repair else boundary)
        env.update(DARWIN_DRAFT_CUT=cut_point,
                   DARWIN_DRAFT_COUNT=str(counter))
        env.update(GIT_AUTHOR_NAME="Fixture", GIT_AUTHOR_EMAIL="fixture@invalid",
                   GIT_COMMITTER_NAME="Fixture", GIT_COMMITTER_EMAIL="fixture@invalid")
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n")
            if draft_only:
                stream.write("\n[wairu.subagents]\nrequired_edit_retry_turns=0\n")
            if limited:
                stream.write("\n[wairu.swarm_darwin]\n"
                             f"max_tool_attempts={3 if failed_check else 4}\nrepeated_read_excerpt_chars=5\n"
                             f"max_draft_repair_turns={int(auto_repair)}\n"
                             f"focus_draft_repair_paths={json.dumps(named_paths)}\n"
                             f"skip_failed_draft_synthesis={json.dumps(host_handoff)}\n"
                             "redirect_read_probe_bytes=0\n")
            if context_stop:
                stream.write("\n[wairu.swarm_darwin]\nretry_history_iterations=1\n"
                             "[wairu.swarm_darwin.history_limits]\nretry_excerpt_chars=96\n")

        def command(*args, cut=False, expected_exit=0):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, [*flags[:2], *args], env, origin, 90,
            )
            assert not writer.failures, writer.failures
            assert not expired and code == (-signal.SIGKILL if cut else expected_exit), (
                stdout + stderr
            ).decode(errors="replace")
            return None if cut else json.loads(stdout)

        owned = ("--owns", "second.txt") if named_paths else ()
        required = ("--require-edit-path", "1=source.txt", "--require-edit-path", "1=second.txt") if named_paths else ()
        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt", *owned,
                             "--verifier-profile", str(profile))["assignment"]
        budget_args = ()
        if context_stop:
            from wairu.sessions.spending import BudgetLedger

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            budget_args = ("--budget", BudgetLedger(journal, str(origin)).create(50_000_000_000, 1024))
        launch = command("swarm", "run", "--task", "Deliver the verified source", "--model", f"deepseek:{fixture.MODEL}",
                         "--worktree", f"1={assignment}", "--member-engine", "1=darwin",
                         "--draft-check", "1=@all" if multiple_checks else "1=candidate",
                         "--check-base", *required, *budget_args, cut=not context_stop)
        assert counter.read_text().splitlines() == (
            ["original", "incomplete"] if boundary in ("check", "recover-failed", "context-failed") or failed_check
            else ["original", "incomplete", "verified"]
        )
        [batch] = command("swarm", "list")
        if context_stop:
            [member] = launch["members"]
            assert member["state"] == "failed" and member["result"]["recovery_state"] == "context_recovery_stopped"
            expected_state = boundary.removeprefix("context-")
            expected_content = "verified\n" if expected_state == "passed" else "incomplete\n"
            requests_before, checks_before = len(writer.requests), counter.read_text()
            charges_before = command("budget", "show", budget_args[-1], "--attempts")
            commands = command("swarm", "recovery", batch["id"])
            [worker] = commands["workers"]
            [choice] = commands["choices"]
            assert worker["action"] == choice["action"] == "recover_draft" and not choice["retry_unknown"]
            assert worker["checked_draft"]["state"] == expected_state
            assert choice["members"] == [1]
            args = ("swarm", "recover-draft", batch["id"], "1", "--run", worker["checked_draft"]["run"])
            report = command(*args)
            assert report["member_result"] == "failed" and report["edit_receipt"] == worker["checked_draft"]["edit_receipt"]
            assert "diagnostics" not in report
            assert choice["command"] == " ".join(("wairu", *args, "--worktree", "<path>"))
            assert fixture.git(origin, "show", f"{report['check']['draft_commit']}:source.txt") == expected_content

            ref, head = report["draft_ref"], report["check"]["draft_commit"]
            fixture.git(origin, "update-ref", ref, fixture.git(origin, "rev-parse", "HEAD").strip(), head)
            try:
                invalid = command("swarm", "recovery", batch["id"])
                assert not invalid["choices"] and invalid["workers"][0]["action"] is None
            finally:
                fixture.git(origin, "update-ref", ref, head)

            (checkout / "source.txt").write_text("later local change\n")
            destination = tmp_path / "recovered"
            recovered = command(*args, "--worktree", str(destination))["worktree"]
            assert recovered["base"] == head and (destination / "source.txt").read_text() == expected_content
            assert (checkout / "source.txt").read_text() == "later local change\n"
            assert len(writer.requests) == requests_before == stop_phase + 1 and counter.read_text() == checks_before
            assert command("budget", "show", budget_args[-1], "--attempts") == charges_before
            return
        if boundary.startswith("recover-"):
            state = boundary.removeprefix("recover-")
            candidate = "verified" if state == "passed" else "incomplete"
            before = counter.read_text(), len(writer.requests)
            report = command("swarm", "recover-draft", batch["id"], "1", "--output")
            assert report["member_result"] is None
            assert report["changed_paths"] == ["source.txt"] and report["assignment"] == assignment
            assert report["member"] == report["generation"] == report["stream_origin"] == 1
            assert report["check"]["state"] == state
            assert report["check"]["exit_code"] == (0 if state == "passed" else 9)
            if state == "failed":
                assert report["diagnostics"]["stdout"] == "Expected the text verified.\n"
            head = report["check"]["draft_commit"]
            assert fixture.git(origin, "show", f"{head}:source.txt").strip() == candidate
            receipt = command("swarm", "receipt", batch["id"], report["turn_id"], str(report["edit_receipt"]), "--json")
            assert receipt["worker"]["member"] == 1
            assert (checkout / "source.txt").read_text().strip() == candidate
            (checkout / "source.txt").write_text("later local change\n")
            diagnostics = report.pop("diagnostics")
            assert diagnostics["state"] == state
            assert command("swarm", "recover-draft", batch["id"], "1") == report
            assert (origin / "source.txt").read_text() == "original\n"
            destination = tmp_path / "recovered"
            recover_args = ("swarm", "recover-draft", batch["id"], "1", "--worktree", str(destination))
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            source_lease = JournalWriter(journal, str(origin), "", "swarm", batch["id"])
            with source_lease.claim():
                code, expired, _, stderr = fixture.invoke(entry, [*flags[:2], *recover_args], env, origin, 90)
                assert not expired and code == 2 and b"Another coordinator owns this stream" in stderr
            assert not destination.exists()
            if state == "passed":
                command(*recover_args, cut=True)
                assert not destination.exists()
            recovered = command(*recover_args)["worktree"]
            new_id = recovered["assignment"]
            assert new_id != assignment and recovered["base"] == recovered["head"] == head
            assert recovered["owned_paths"] == ["source.txt"] and recovered["draft_check"] == "candidate"
            assert recovered["target"] == "refs/heads/main" and recovered["review_base"] == recovered["target_head"]
            assert not recovered["dirty"] and (destination / "source.txt").read_text().strip() == candidate
            assert command(*recover_args)["worktree"] == recovered
            assert (checkout / "source.txt").read_text() == "later local change\n"
            assert (counter.read_text(), len(writer.requests)) == before
            if state == "passed":
                timeline = command("swarm", "timeline", batch["id"], "--member", "1")
                [earlier] = [event["draft_check"] for event in timeline["worker_events"]
                             if event.get("draft_check", {}).get("state") == "failed"]
                previous = tmp_path / "earlier"
                select = ("swarm", "recover-draft", batch["id"], "1", "--run", earlier["run"])
                old = command(*select, "--output")
                assert old["check"]["draft_commit"] == earlier["draft_commit"] != head
                assert old["diagnostics"]["stdout"] == "Expected the text verified.\n"
                restored = command(*select, "--worktree", str(previous))["worktree"]
                assert restored["base"] == restored["head"] == earlier["draft_commit"]
                assert restored["review_base"] == recovered["review_base"]
                assert (previous / "source.txt").read_text() == "incomplete\n"
                assert (checkout / "source.txt").read_text() == "later local change\n"
                assert command(*select, "--worktree", str(previous))["worktree"] == restored
                assert command("swarm", "recover-draft", batch["id"], "1") == report
                assert (counter.read_text(), len(writer.requests)) == before
                wrong_run = uuid.uuid4().hex
                not_created = tmp_path / "not-created"
                code, expired, _, stderr = fixture.invoke(
                    entry, [*flags[:2], *select[:-1], wrong_run, "--worktree", str(not_created)], env, origin, 90,
                )
                assert not expired and code == 2 and b"No matching retained checked edit" in stderr
                assert not not_created.exists()
            if state == "failed":
                rerun = command("swarm", "run", "--task", "Repair the recovered source", "--model", f"deepseek:{fixture.MODEL}",
                                "--worktree", f"1={new_id}", "--member-engine", "1=darwin", "--require-edit", "1")
                [member] = rerun["members"]
                assert member["result"]["verified_draft"]["state"] == "passed" and member["result"]["worktree_writes"] == 1
                assert member["draft_check"]["check_base"] is True
                assert counter.read_text() == before[0] + "verified\n" and len(writer.requests) == before[1] + 4
                assert (destination / "source.txt").read_text() == "verified\n"
                timeline = command("swarm", "timeline", rerun["batch_id"])
                [check] = [event["recovered_base_check"] for event in timeline["worker_events"]
                           if "recovered_base_check" in event]
                assert check["batch_id"] == batch["id"] and check["edit_receipt"] == report["edit_receipt"]
                assert check["draft_commit"] == head and check["state"] == "failed"
                commit_args = ("swarm", "commit", rerun["batch_id"], "1", "--json")
                preview = command(*commit_args)
                repaired = command(*commit_args, "--apply", preview["sha256"])["head"]
                revision = ("--base", recovered["review_base"], "--head", repaired)
                verified = command("worktree", "verify-profile", new_id, *revision)
                receipts = ("--verification", str(verified["checks"][0]["seq"]))
                council_args = ("council", "run", "--worktree", new_id, *revision, *receipts,
                                "--seat", f"reviewer=deepseek:{fixture.MODEL}",
                                "--seat", f"tester=deepseek:{fixture.MODEL}", "--min-votes", "2",
                                "--max-rounds", "1", "--prompt-ballots")
                preview = command(*council_args, "--preview-roster")
                report = command(*council_args, "--expect-evidence", preview["evidence_preview"]["sha256"])
                assert report["review_evidence"]["recovered_draft"] == preview["evidence_preview"]["worktree"]["recovered_draft"]
                approved = command("worktree", "review", new_id, *revision, *receipts, "--reviewer", "fixture",
                                   "--decision", "approve", "--council", report["council_id"], "--council-seat", "reviewer")
                assert approved["council"]["evidence_sha256"] == report["review_evidence"]["sha256"]
            else:
                committed = command("worktree", "verify-profile", new_id, "--base", recovered["review_base"], "--head", head)
                assert committed["state"] == "passed" and len(writer.requests) == before[1]
            return
        if limited:
            config.write_text(config.read_text().replace(
                "repeated_read_excerpt_chars=5", "repeated_read_excerpt_chars=0\nfinalize_on_tool_limit=false",
            ).replace("max_draft_repair_turns=1", "max_draft_repair_turns=0")
                .replace("skip_failed_draft_synthesis=true", "skip_failed_draft_synthesis=false")
                .replace("focus_draft_repair_paths=true", "focus_draft_repair_paths=false"))
        roster = command("swarm", "resume", batch["id"], "--generation", "1", "--retry-unknown", "--member", "1",
                         expected_exit=1 if failed_check and not auto_repair else 0)
        [member] = roster["members"]
        result = member["result"]
        if auto_repair:
            assert member["state"] == "completed" and result["iterations"] == 2
            assert member["engine_policy"]["max_draft_repair_turns"] == 1
            assert result["worktree_writes"] == 2 and result["verified_draft"]["state"] == "passed"
            assert counter.read_text().splitlines() == ["original", "incomplete", "incomplete" if named_paths else "verified"]
            assert len(writer.requests) == (7 if multiple_checks else 8 if host_handoff else 9)
            assert (checkout / "source.txt").read_text() == ("incomplete\n" if named_paths else "verified\n")
            if named_paths:
                assert (checkout / "second.txt").read_text() == "ready\n"
                assert result["required_edits"]["status"] == "passed"
            timeline = command("swarm", "timeline", batch["id"], "--member", "1")
            [handoff] = [event for event in timeline["worker_events"] if "draft_repair" in event]
            repair = handoff["draft_repair"]
            [failed, passed] = [event["draft_check"] for event in timeline["worker_events"] if "draft_check" in event]
            assert repair["run"] == failed["run"] and repair["state"] == ("timed_out" if timed_out else "failed")
            assert handoff.get("darwin_host_handoff", False) is host_handoff
            assert any(event.get("darwin_tool_limit") for event in timeline["worker_events"]) is not host_handoff
            delivery = result["verified_draft"]
            assert passed == {key: value for key, value in delivery.items() if key != "checks"}
            if multiple_checks:
                assert [(check["name"], check["state"]) for check in delivery["checks"]] == [
                    ("candidate", "passed"), ("acceptance", "passed"),
                ]
                assert second_counter.read_text().splitlines() == ["original", "incomplete", "verified"]
            assert (origin / "source.txt").read_text() == "original\n"
            return
        if failed_check:
            assert member["state"] == "failed", member
            assert result["worktree_writes"] == 1 and "verified_draft" not in result
            assert result["failed_draft"]["failure"]["state"] == "failed"
            assert result["transcript"]["messages"] == 8
            assert (checkout / "source.txt").read_text() == "incomplete\n"
            assert counter.read_text().splitlines() == ["original", "incomplete"] and len(writer.requests) == 5
            timeline = command("swarm", "timeline", batch["id"], "--member", "1")
            [final] = [event for event in timeline["worker_events"] if event.get("darwin_tool_limit")]
            assert final["darwin_context"]["tool_count"] == 0
            assert (origin / "source.txt").read_text() == "original\n"
            return
        assert member["state"] == "completed", member
        assert result["worktree_writes"] == 2 and result["verified_draft"]["state"] == "passed"
        assert result["transcript"]["session_id"] == result["session_id"]
        assert result["transcript"]["messages"] == (10 if limited else 8)
        assert counter.read_text().splitlines() == ["original", "incomplete", "verified"]
        assert len(writer.requests) == (6 if limited else 5) and (checkout / "source.txt").read_text() == "verified\n"
        assert (origin / "source.txt").read_text() == "original\n"
        timeline = command("swarm", "timeline", batch["id"], "--member", "1")
        checks = [event["draft_check"] for event in timeline["worker_events"] if "draft_check" in event]
        assert [check["state"] for check in checks] == ["failed", "passed"]
        assert checks[-1] == result["verified_draft"]
        if limited:
            [final] = [event for event in timeline["worker_events"] if event.get("darwin_tool_limit")]
            assert final["darwin_phase"] == "cognitive.finalize" and final["darwin_context"]["tool_count"] == 0
            [repeated] = [event["darwin_revision_context"]["repeated_read"] for event in timeline["worker_events"]
                          if "repeated_read" in event.get("darwin_revision_context", {})]
            assert repeated["excerpt_chars"] == 5 and "excerpt" not in repeated


_CUT_NATIVE_BATCH = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def cut(self, kind, key, **options):
    boundary = os.environ["DARWIN_BATCH_CUT"]
    if kind == "approval.decided" and options["approved"]:
        approved_position = {"approved-first": "2", "approved-second": "3", "approved-second-drift": "3"}.get(boundary)
        if approved_position and options["call_id"].endswith(f"/tool/2/{approved_position}"):
            await original(self, kind, key, **options)
            os.kill(os.getpid(), signal.SIGKILL)
    if boundary == "repair-cut" and kind == "attempt.settled" and options["darwin_reply"].get("proposal_rejection"):
        await original(self, kind, key, **options)
        os.kill(os.getpid(), signal.SIGKILL)
    if kind == "tool.result" and options["result"]["success"]:
        call = options["result"]["call_id"]
        if boundary in {"after-first", "after-first-drift"} and call.endswith("/tool/2/2"):
            await original(self, kind, key, **options)
            os.kill(os.getpid(), signal.SIGKILL)
        if boundary == "second-post-image" and call.endswith("/tool/2/3"):
            os.kill(os.getpid(), signal.SIGKILL)
        if boundary in {"all-results", "all-results-drift"} and call.endswith("/tool/2/4"):
            await original(self, kind, key, **options)
            os.kill(os.getpid(), signal.SIGKILL)
    return await original(self, kind, key, **options)

RecordedWorkerTurn.add = cut
main()
"""


@pytest.mark.parametrize("refresh_in_correction", [False, True])
def test_unchanged_numbered_group_reuses_saved_pages_before_a_new_native_read(tmp_path, refresh_in_correction):
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    names = ("first.txt", "second.txt")
    for name in names:
        (origin / name).write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    entry = Path(sys.executable).with_name("wairu")
    wrapper = tmp_path / "cut-read-redirect"
    wrapper.write_text(f"#!{sys.executable}\n" + _CUT_NATIVE_BATCH)
    wrapper.chmod(0o700)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            read = f"read-{phase}", "read_file_ranges", {"ranges": [{"path": name, "limit": 1} for name in names]}
            if phase == 2:
                return [(f"repeat-{index}", "read_file_lines", {"path": name, "offset": 1, "limit": 1})
                        for index, name in enumerate(names, 1)]
            if phase == 3:
                assert "All proposed numbered reads match saved pages" in text
                [line] = [line for line in text.splitlines() if line.startswith('[{"column_offset":')]
                recovered = json.loads(line)
                assert [page["path"] for page in recovered] == list(names)
                assert all(page["excerpt"] == "1|pending" for page in recovered)
                assert all((checkout / name).read_text() == "pending\n" for name in names)
                if refresh_in_correction:
                    return read
            logical_phase = phase - int(refresh_in_correction and phase > 3)
            if logical_phase in (1, 4):
                return read
            if logical_phase == 3:
                assert "1|pending" in text and byte_revision(b"pending\n") in text
                return [(f"edit-{i}", "patch_file", {
                    "path": name, "old_string": "pending", "new_string": "done",
                    "expected_revision": byte_revision(b"pending\n"),
                }) for i, name in enumerate(names, 1)]
            assert logical_phase == 5 and "1|done" in text
            assert "Saved numbered excerpts for this correction" not in text
            return "Final Answer: Edited and reread both files. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["DARWIN_BATCH_CUT"] = "repair-cut"
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\nbatch_reads=true\n")
            stream.write('\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\n'
                         'redirect_read_probe_bytes=262144\n'
                         '\n[wairu.swarm_darwin.history_limits]\niterations=1\n')

        def command(*args, cut=False):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, [*flags[:2], *args], env, origin, 90,
            )
            assert not expired and code == (-signal.SIGKILL if cut else 0), (stdout + stderr).decode(errors="replace")
            assert not writer.failures, writer.failures
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main",
                             "--owns", "first.txt", "--owns", "second.txt")["assignment"]
        command("swarm", "run", "--task", "Change both assigned files from pending to done",
                "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}",
                "--member-engine", "1=darwin", "--require-edit", "1", cut=True)
        assert len(writer.requests) == 2
        [batch] = command("swarm", "list")
        config.write_text(config.read_text().replace("redirect_read_probe_bytes=262144", "redirect_read_probe_bytes=0"))
        result = command("swarm", "resume", batch["id"], "--generation", "1", "--retry-unknown", "--member", "1")
        [member] = result["members"]
        assert member["state"] == "completed" and len(writer.requests) == (6 if refresh_in_correction else 5)
        assert member["result"]["worktree_writes"] == 2
        assert all((checkout / name).read_text() == "done\n" and (origin / name).read_text() == "pending\n" for name in names)
        timeline = command("swarm", "timeline", batch["id"], "--member", "1")
        events = timeline["worker_events"]
        [redirect] = [event for event in events if event.get("darwin_read_redirect")]
        assert redirect["darwin_proposal_rejection"]["status"] == "redundant_read" and redirect["proposed_tools"] == 0
        [correction] = [event for event in events if event.get("darwin_redirect_context")]
        assert correction["darwin_repair_of"] == 2 and correction["darwin_redirect_context"]["pages"] == 2
        writes_at = 3 if refresh_in_correction else 2
        assert [(event["step"], event["tool"]) for event in events if event["kind"] == "tool.result"] == [
            (0, "read_file_ranges"), *([(2, "read_file_ranges")] if refresh_in_correction else []),
            (writes_at, "patch_file"), (writes_at, "patch_file"), (writes_at + 1, "read_file_ranges"),
        ]


@pytest.mark.parametrize("boundary", ["settled-reuse", "stale-before-reuse", "stale-after-reuse"])
def test_darwin_mixed_numbered_reads_reuse_covered_page_and_keep_fresh_position(tmp_path, boundary):
    from llmcore.agents.cognitive.hosted_replay import HostedReplay

    if not hasattr(HostedReplay, "reuse_effect"):
        pytest.skip("requires hosted native result reuse")
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    original = b"one\nstate=pending\nthree\n"
    (origin / "state.txt").write_bytes(original)
    (origin / "reference.txt").write_text("fresh reference\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    stale = boundary.startswith("stale")
    stale_before = boundary == "stale-before-reuse"
    launcher = """
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original_add = RecordedWorkerTurn.add
async def add(self, kind, key, **body):
    await original_add(self, kind, key, **body)
    if STALE_BEFORE_REUSE and kind == "attempt.settled" and body.get("darwin_reused_reads"):
        path = Path(os.environ["TEST_STALE_SOURCE"])
        path.write_bytes(path.read_bytes().replace(b"pending", b"changed"))
    if not STALE_BEFORE_REUSE and kind == "tool.result" and body.get("darwin_reused_read"):
        os._exit(73)
RecordedWorkerTurn.add = add
main()
"""
    launcher = f"STALE_BEFORE_REUSE = {stale_before!r}\n" + launcher

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if phase == 1:
                return "initial", "read_file_lines", {"path": "state.txt", "limit": 3}
            if phase == 2:
                assert "Tool positions available for inspections before the required edit: 1" in text
                return [
                    ("reuse", "read_file_lines", {"path": "state.txt", "offset": 2, "limit": 1}),
                    ("fresh", "read_file_lines", {"path": "reference.txt", "limit": 1}),
                ]
            if stale:
                pytest.fail("The changed checkout must stop the batch before another model request")
            if phase == 3:
                assert "state=pending" in text and "fresh reference" in text
                return "edit", "patch_file", {
                    "path": "state.txt", "old_string": "state=pending", "new_string": "state=done",
                    "expected_revision": byte_revision(original),
                }
            assert phase == 4
            return "Final Answer: The assigned file changed. GOAL_COMPLETE"

    writer = Writer()
    entry = Path(sys.executable).with_name("wairu")
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["TEST_STALE_SOURCE"] = str(checkout / "state.txt")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n")
            stream.write('\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                         'max_tool_attempts=3\nreserve_edit_tool_positions=1\nreuse_numbered_read_probe_bytes=4096\n')

        def command(*args, wrapped=False, expected=0):
            prefix = (sys.executable, "-B", "-c", launcher) if wrapped else (entry,)
            code, expired, stdout, stderr = fixture.invoke(prefix[0], [*prefix[1:], *flags[:2], *args], env, origin, 90)
            assert not writer.failures, writer.failures
            assert not expired and code == expected, (stdout + stderr).decode(errors="replace")
            if expected == 2:
                return stderr.decode(errors="replace")
            return None if expected == 73 else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "state.txt")["assignment"]
        report = command("swarm", "run", "--task", "Read the source and reference and mark the state done",
                         "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}", "--member-engine", "1=darwin",
                         "--require-edit-path", "1=state.txt", wrapped=True, expected=0 if stale_before else 73)
        if not stale_before:
            assert len(writer.requests) == 2
            [batch] = command("swarm", "list")
            profile.write_text(profile.read_text().replace("reuse_numbered_read_probe_bytes=4096", "reuse_numbered_read_probe_bytes=0"))
            [recovery] = command("swarm", "recovery", batch["id"])["workers"]
            assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
            resume = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
            if stale:
                (checkout / "state.txt").write_bytes(original.replace(b"pending", b"changed"))
                assert "checkout changed after admission" in command(*resume, expected=2)
            else:
                report = command(*resume)
        assert len(writer.requests) == (2 if stale else 4)
        if report is not None:
            [member] = report["members"]
            assert member["state"] == ("failed" if stale_before else "completed")
            if stale_before:
                assert member["result"]["recovery_state"] == "worker_source_changed"
        batch_id = report["batch_id"] if report is not None else batch["id"]
        timeline = command("swarm", "timeline", batch_id, "--member", "1")
        if report is None:
            assert {event["generation"] for event in timeline["batch_events"]} == {1}
        events = [event for event in timeline["worker_events"] if event["kind"] == "tool.result"]
        expected_results = [("read_file_lines", "succeeded")]
        if not stale_before:
            expected_results.append(("read_file_lines", "reused"))
            assert events[1]["darwin_reused_read"] == [{"receipt": events[0]["sequence"], "range": 0}]
        if not stale:
            expected_results.extend([("read_file_lines", "succeeded"), ("patch_file", "succeeded")])
            usage = command("swarm", "usage", batch_id, "--member", "1")
            assert usage["tool_results"]["outcomes"] == {"succeeded": 3, "reused": 1}
        assert [(event["tool"], event["outcome"]) for event in events] == expected_results
        assert (origin / "state.txt").read_bytes() == original
        assert (checkout / "state.txt").read_bytes() == original.replace(b"pending", b"changed" if stale else b"done")


@pytest.mark.parametrize("mode", ["legacy", "covered", "reopen", "limited", "extended"])
def test_darwin_reuses_a_fully_covered_read_batch_with_a_bounded_allowance(tmp_path, mode):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    paths = ("first.txt", "second.txt")
    before = b"header\nstate=pending\nfooter\n"
    revision = byte_revision(before)
    for path in paths:
        (origin / path).write_bytes(before)
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    enabled = mode != "legacy"
    interrupted = mode == "reopen"
    limited = mode == "limited"
    extended = mode == "extended"
    edit_at = 4 if limited or extended else 3
    reuse_limit = 2 if extended else int(enabled)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            count = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if count == 1:
                return [(f"open-{i}", "read_file_lines", {"path": path, "limit": 3})
                        for i, path in enumerate(paths)]
            if count == 2 or ((limited or extended) and count == 3):
                if count == 3:
                    assert "The preceding read batch returned previously saved numbered rows" in text
                return [(f"subset-{i}", "read_file_lines", {"path": path, "offset": 2, "limit": 1})
                        for i, path in enumerate(paths)]
            if enabled and count == edit_at:
                if limited:
                    assert "Only 0 tool positions" in text
                else:
                    assert "The preceding read batch returned previously saved numbered rows" in text
                    history = re.search(r'\{\s*"recent_iterations":', text)
                    assert history is not None
                    packet, _ = json.JSONDecoder().raw_decode(text[history.start():])
                    calls = packet["recent_iterations"][-1]["tool_result"]["calls"]
                    assert [call["provider_call_id"] for call in calls] == ["subset-0", "subset-1"]
                    assert all("2|state=pending" in call["content"] and "1|header" not in call["content"] for call in calls)
                return "edit-both", "patch_files", {"files": [
                    {"path": path, "expected_revision": revision, "edits": [{"old": "state=pending", "new": "state=done"}]}
                    for path in paths
                ]}
            assert count == (edit_at + 1 if enabled else 3)
            if not enabled:
                assert not wire.get("tools")
            return "Final Answer: The worktree state is recorded. GOAL_COMPLETE"

    launcher = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
original = RecordedWorkerTurn.add

async def add(self, kind, key, **body):
    result = await original(self, kind, key, **body)
    if kind == "tool.result" and body.get("darwin_reused_read"):
        os._exit(73)
    return result

RecordedWorkerTurn.add = add
main()
"""
    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                         '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                         f'max_tool_attempts={3 if limited or extended else 4}\n'
                         f'reserve_edit_tool_positions={int(limited or extended)}\n'
                         f'max_fully_reused_read_batches={reuse_limit}\nreuse_numbered_read_probe_bytes=4096\n'
                         f'retain_numbered_reads_after_edit={str(not extended).lower()}\n'
                         '\n[wairu.subagents]\nrequired_edit_retry_turns=0\n')

        def command(*args, cut=False):
            entry = Path(sys.executable).with_name("wairu")
            prefix = (sys.executable, "-B", "-c", launcher) if cut else (entry,)
            code, expired, stdout, stderr = fixture.invoke(prefix[0], [*prefix[1:], *flags[:2], *args], env, origin, 75)
            assert not expired and code == (73 if cut else 0), (stdout + stderr).decode(errors="replace")
            assert not writer.failures, writer.failures
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", paths[0],
                             "--owns", paths[1])["assignment"]
        run = command("swarm", "run", "--task", "Set both assigned state lines to done.", "--model",
                      f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}", "--member-engine", "1=darwin",
                      "--require-edit-path", f"1={paths[0]}", "--require-edit-path", f"1={paths[1]}", cut=interrupted)
        if interrupted:
            assert len(writer.requests) == 2
            [batch] = command("swarm", "list")
            [recovery] = command("swarm", "recovery", batch["id"])["workers"]
            assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
            profile.write_text(profile.read_text().replace("max_fully_reused_read_batches=1", "max_fully_reused_read_batches=0"))
            run = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        [member] = run["members"]
        assert member["state"] == ("completed" if enabled else "failed")
        expected = before.replace(b"state=pending", b"state=done") if enabled else before
        assert all((checkout / path).read_bytes() == expected for path in paths)
        assert not fixture.git(origin, "status", "--porcelain")
        timeline = command("swarm", "timeline", run["batch_id"])
        events = timeline["worker_events"]
        read_counts = [event["outcome"] for event in events
                       if event["kind"] == "tool.result" and event["tool"] == "read_file_lines"]
        assert read_counts == ["succeeded"] * (2 if enabled else 4) + ["reused"] * (2 * reuse_limit)
        assert [event["darwin_reused_calls"] for event in events if "darwin_reused_calls" in event] == [2] * reuse_limit
        if limited:
            [refusal] = [event["darwin_proposal_rejection"] for event in events if "darwin_proposal_rejection" in event]
            assert refusal["status"] == "tool_attempt_limit"


def test_darwin_keeps_an_unmodified_sibling_read_after_a_patch(tmp_path):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    for name in ("first.txt", "second.txt"):
        (origin / name).write_text("state=pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    expected = byte_revision(b"state=pending\n")

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if phase in (1, 3):
                files = ("first.txt", "second.txt") if phase == 1 else ("second.txt", "first.txt")
                return [(f"inspect-{phase}-{index}", "read_file_lines", {"path": name, "limit": 1})
                        for index, name in enumerate(files)]
            if phase == 2:
                return "edit-first", "patch_files", {"files": [{
                    "path": "first.txt", "expected_revision": expected,
                    "edits": [{"old": "state=pending", "new": "state=done"}],
                }]}
            if phase == 4:
                history = re.search(r'\{\s*"recent_iterations":', text)
                assert history
                observations, _ = json.JSONDecoder().raw_decode(text[history.start():])
                calls = observations["recent_iterations"][-1]["tool_result"]["calls"]
                assert [call["provider_call_id"] for call in calls] == ["inspect-3-0", "inspect-3-1"]
                assert "1|state=pending" in calls[0]["content"] and "1|state=done" in calls[1]["content"]
                assert "patch_file" in {tool["function"]["name"] for tool in wire["tools"]}
                return "edit-second", "patch_file", {
                    "path": "second.txt", "expected_revision": expected,
                    "old_string": "state=pending", "new_string": "state=done",
                }
            assert phase == 5
            return "Final Answer: Both assigned files are done. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        with Path(flags[1]).open("a") as profile:
            profile.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                          '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                          'max_tool_attempts=5\nreuse_numbered_read_probe_bytes=4096\n')

        def command(*args):
            code, expired, stdout, stderr = fixture.invoke(
                Path(sys.executable).with_name("wairu"), [*flags[:2], *args], env, origin, 45,
            )
            assert not writer.failures, writer.failures
            assert not expired and code == 0, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main",
                             "--owns", "first.txt", "--owns", "second.txt")["assignment"]
        report = command("swarm", "run", "--task", "Read and update both assigned files.",
                         "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}",
                         "--member-engine", "1=darwin", "--require-edit-path", "1=first.txt",
                         "--require-edit-path", "1=second.txt")
        [worker] = report["members"]
        assert worker["state"] == "completed" and len(writer.requests) == 5
        assert worker["engine_policy"]["retain_numbered_reads_after_edit"] is True
        timeline = command("swarm", "timeline", report["batch_id"])
        results = [event for event in timeline["worker_events"] if event["kind"] == "tool.result"]
        assert [(event["tool"], event["outcome"]) for event in results] == [
            ("read_file_lines", "succeeded"), ("read_file_lines", "succeeded"), ("patch_files", "succeeded"),
            ("read_file_lines", "reused"), ("read_file_lines", "succeeded"), ("patch_file", "succeeded"),
        ]
        assert results[3]["darwin_reused_read"] == [{"receipt": results[1]["sequence"], "range": 0}]
        assert all((checkout / name).read_text() == "state=done\n" for name in ("first.txt", "second.txt"))
        assert not fixture.git(origin, "status", "--porcelain")


@pytest.mark.parametrize("boundary", [
    "after-first", "after-first-drift", "second-post-image", "all-results", "all-results-drift",
    "failed-read", "invalid-args", "reverted", "repair-cut", "repair-unknown",
    "unconfirmed-stream", "approved-first", "approved-second", "approved-second-drift",
])
def test_darwin_native_batch_keeps_order_and_recovers_both_writes(tmp_path, boundary, monkeypatch):
    from llmcore.agents.cognitive.hosted_replay import HostedReplay

    if not hasattr(HostedReplay, "record_skipped"):
        pytest.skip("requires the hosted native batch contract")
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    for name in ("first.txt", "second.txt"):
        (origin / name).write_text("pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    entry = Path(sys.executable).with_name("wairu")
    wrapper = tmp_path / "cut-native-batch"
    wrapper.write_text(f"#!{sys.executable}\n" + _CUT_NATIVE_BATCH)
    wrapper.chmod(0o700)
    failure = boundary == "failed-read"
    invalid = boundary == "invalid-args"
    reverted = boundary == "reverted"
    repair = boundary in {"repair-cut", "repair-unknown"}
    approved = boundary.startswith("approved-")
    drift = boundary.endswith("-drift")
    intermediate = boundary.startswith(("after-first", "approved-second"))
    local_recovery = approved or boundary.startswith(("after-first", "all-results")) or boundary == "second-post-image"
    interrupted = local_recovery or boundary == "repair-cut"
    unconfirmed = boundary == "unconfirmed-stream"
    if unconfirmed:
        complete = fixture.completion

        def wrong_tool_stop(body, answer):
            media, payload = complete(body, answer)
            if not isinstance(answer, str):
                assert media == "text/event-stream"
                payload = payload.replace('"finish_reason": "tool_calls"', '"finish_reason": "stop"')
            return media, payload

        monkeypatch.setattr(fixture, "completion", wrong_tool_stop)
    expected = byte_revision(b"pending\n")
    counter = tmp_path / "verifier-calls"
    profile = tmp_path / "verifier.toml"
    verifier = (
        "from pathlib import Path\n"
        f"with Path({str(counter)!r}).open('a') as log:\n    log.write('checked\\n')\n"
        "assert Path('first.txt').read_text() == Path('second.txt').read_text() == 'done\\n'\n"
    )
    profile.write_text(
        'version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=10\nargv='
        + json.dumps([sys.executable, "-B", "-c", verifier]) + "\n"
    )

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            phase = len(self.requests)
            text = "\n".join(message["content"] or "" for message in wire["messages"])
            if phase == 1:
                return "Plan:\n1. Read, edit, and verify the two files.\nReasoning:\nPrivate plan."
            if phase == 2 or (repair and phase == 3):
                assert {entry["function"]["name"] for entry in wire["tools"]} >= {"read_file_lines", "patch_files", "patch_file"}
                if repair and phase == 3:
                    assert "rejected before any call executed" in text
                    if boundary == "repair-cut":
                        assert "Call 3 used `patch_file` with invalid arguments." in text
                        assert "`new_string` is required." in text
                    else:
                        assert "Use the declared fields for `grep`" in text and "max_results" in text
                    assert "PRIVATE_ARGUMENT_SAMPLE" not in text
                    assert (checkout / "first.txt").read_text() == (checkout / "second.txt").read_text() == "pending\n"
                edits = [{"path": "first.txt", "expected_revision": expected,
                          "edits": [{"old": "pending", "new": "done"}]}]
                middle = "pending"
                if intermediate:
                    middle = "intermediate"
                    edits.append({"path": "second.txt", "expected_revision": expected,
                                  "edits": [{"old": "pending", "new": middle}]})
                second = {"path": "second.txt", "expected_revision": byte_revision(f"{middle}\n".encode()),
                          "old_string": middle, "new_string": "done"}
                if reverted:
                    second.update(path="first.txt", expected_revision=byte_revision(b"done\n"),
                                  old_string="done", new_string="pending")
                if invalid or (boundary == "repair-cut" and phase == 2):
                    second.pop("new_string")
                    second["old_string"] = "PRIVATE_ARGUMENT_SAMPLE"
                patch_second = ("patch-second", "patch_file", second)
                if boundary == "repair-unknown" and phase == 2:
                    patch_second = ("unadmitted-args", "grep", {
                        "path": "first.txt", "pattern": "pending", "limit": "PRIVATE_ARGUMENT_SAMPLE",
                    })
                return [
                    ("read-first", "read_file_lines", {"path": "missing.txt" if failure else "first.txt"}),
                    ("patch-first", "patch_files", {"files": edits}),
                    patch_second,
                    ("read-second", "read_file_lines", {"path": "second.txt"}),
                ]
            if phase == 3 and failure:
                return "Evaluation: The source read failed.\nProgress: 10%\nStep_Completed: no"
            if failure and phase == 5:
                assert "Complete the requested first file edit" in text
                return ("follow-patch", "patch_file", {
                    "path": "first.txt", "old_string": "pending", "new_string": "done", "expected_revision": expected,
                })
            if failure and phase == 6:
                return "Verified the first file edit. GOAL_COMPLETE"
            [history] = [json.loads(line) for line in text.splitlines() if line.startswith('{"recent_iterations"')]
            if intermediate:
                [revision_line] = [line for line in text.splitlines() if line.startswith('{"draft_check":')]
                revisions = json.loads(revision_line)
                observed = {row["path"]: row for row in revisions["files"]}
                expected_revision = byte_revision(b"done\n")
                assert observed["first.txt"]["revision"] == observed["second.txt"]["revision"] == expected_revision
                assert not observed["first.txt"]["reads"]
                assert observed["second.txt"]["reads"][0]["first_line"] == 1
                assert revisions["draft_check"]["state"] == "passed"
            calls = history["recent_iterations"][-1]["tool_result"]["calls"]
            assert [item["provider_call_id"] for item in calls] == [
                "read-first", "patch-first", "patch-second", "read-second",
            ]
            assert [item["status"] for item in calls] == (
                ["failed", "not_dispatched", "not_dispatched", "not_dispatched"] if failure else ["succeeded"] * 4
            )
            if not failure:
                assert ("1|pending" if reverted else "1|done") in calls[3]["content"]
                if intermediate:
                    assert '"draft_check"' in calls[2]["content"] and '"passed"' in calls[2]["content"]
            return "Final Answer: The observed batch outcomes are recorded. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env["DARWIN_BATCH_CUT"] = boundary
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n")
            if intermediate:
                stream.write("\n[wairu.swarm_darwin.history_limits]\niterations=2\n")
            if invalid:
                stream.write("\n[wairu.swarm_darwin]\nmax_proposal_repairs=0\n")

        def command(*args, cut=False, expected=0):
            code, expired, stdout, stderr = fixture.invoke(
                wrapper if cut else entry, [*flags[:2], *args], env, origin, 90,
            )
            assert not expired and code == (-signal.SIGKILL if cut else expected), (stdout + stderr).decode(errors="replace")
            assert not writer.failures, writer.failures
            return None if cut else json.loads(stdout)

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "first.txt",
                             "--owns", "second.txt", "--verifier-profile", str(profile))["assignment"]
        checked = ("--draft-check", "1=candidate") if intermediate else ()
        result = command("swarm", "run", "--task", "Exercise the ordered assigned files",
                         "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}",
                         "--member-engine", "1=darwin", "--require-edit", "1", *checked, cut=interrupted)
        if interrupted:
            assert len(writer.requests) == 2 and not counter.exists()
            before_first_write = repair or boundary == "approved-first"
            assert (checkout / "first.txt").read_text() == ("pending\n" if before_first_write else "done\n")
            assert (checkout / "second.txt").read_text() == (
                "pending\n" if before_first_write else "intermediate\n" if intermediate else "done\n"
            )
            [prior] = command("swarm", "list")
            # A new profile policy cannot shrink an already admitted batch.
            if intermediate:
                config.write_text(config.read_text().replace("iterations=2", "iterations=1"))
            with config.open("a") as stream:
                stream.write("\n[wairu.swarm_darwin]\nmax_calls_per_reply=1\nmax_proposal_repairs=0\n"
                             "revision_context_paths=0\ncompact_observation_actions=false\n")
            if local_recovery:
                [recovery] = command("swarm", "recovery", prior["id"])["workers"]
                assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
            if drift:
                (checkout / "first.txt").write_text("operator edit\n")
            result = command("swarm", "resume", prior["id"], "--generation", "1", "--member", "1",
                             *(() if local_recovery else ("--retry-unknown",)), expected=int(drift))
        [member] = result["members"]
        if drift:
            assert member["state"] == "failed" and member["result"]["recovery_state"] == "worker_source_changed"
            assert len(writer.requests) == 2 and not counter.exists()
            assert (checkout / "first.txt").read_text() == "operator edit\n"
            assert (checkout / "second.txt").read_text() == ("intermediate\n" if intermediate else "done\n")
            if boundary != "all-results-drift":
                return
            stopped = command("swarm", "resume", prior["id"], "--generation", str(result["generation"]),
                              "--member", "1", "--retry-unknown", expected=1)
            [worker] = stopped["members"]
            assert worker["result"]["recovery_state"] == "worker_source_changed"
            assert len(writer.requests) == 2
            (checkout / "first.txt").write_text("done\n")
            result = command("swarm", "resume", prior["id"], "--generation", str(stopped["generation"]), "--member", "1")
            [member] = result["members"]
        if invalid or unconfirmed:
            state = "provider_outcome_unknown" if unconfirmed else "invalid_tool_arguments"
            assert member["state"] == "failed" and member["result"]["recovery_state"] == state
            assert len(writer.requests) == 2 and not counter.exists()
            assert member["result"]["worktree_writes"] == 0
            assert (checkout / "first.txt").read_text() == (checkout / "second.txt").read_text() == "pending\n"
            if unconfirmed:
                timeline = command("swarm", "timeline", result["batch_id"], "--member", "1")
                terminal = next(e for e in timeline["worker_events"] if e["kind"] == "recovery.blocked")
                assert terminal["recovery_state"] == state
                assert not any(e["kind"] == "tool.result" for e in timeline["worker_events"])
            return
        assert member["state"] == ("failed" if failure or reverted else "completed"), member
        assert member["required_edit"] is True
        if failure or reverted:
            assert "The assignment required an edit" in member["result"]["error"]
            assert member["result"]["transcript"] and member["result"]["worktree_checkpoint"]
        assert member["engine_policy"]["max_calls_per_reply"] == 4
        assert member["result"]["worktree_writes"] == (0 if failure else 2)
        assert len(writer.requests) == (4 if failure or repair else 3)
        for name in ("first.txt", "second.txt"):
            assert (checkout / name).read_text() == ("pending\n" if failure or reverted else "done\n")
            assert (origin / name).read_text() == "pending\n"
        if checked:
            assert member["engine_policy"]["history_limits"] == {"iterations": 2}
            assert member["engine_policy"]["revision_context_paths"] == 6
            assert member["engine_policy"]["compact_observation_actions"] is True
            assert counter.read_text().splitlines() == ["checked"]
            assert member["result"]["verified_draft"]["state"] == "passed"
            code, expired, patch, stderr = fixture.invoke(
                entry, [*flags[:2], "swarm", "diff", result["batch_id"], "1", "--patch"], env, origin, 40,
            )
            assert not expired and code == 0, stderr.decode()
            assert b"intermediate" not in patch
            export = tmp_path / "batch.patch"
            export.write_bytes(patch)
            adopter = tmp_path / "adopter"
            fixture.git(origin, "worktree", "add", "--detach", str(adopter), "HEAD")
            fixture.git(adopter, "apply", str(export))
            assert (adopter / "first.txt").read_bytes() == (adopter / "second.txt").read_bytes() == b"done\n"
        timeline = command("swarm", "timeline", result["batch_id"], "--member", "1")
        calls = [event for event in timeline["worker_events"] if event["kind"] == "tool.result"]
        assert [event["tool"] for event in calls] == ["read_file_lines", "patch_files", "patch_file", "read_file_lines"]
        assert [event["darwin_native_calls"] for event in timeline["worker_events"] if "darwin_native_calls" in event] == [4]
        starts = [event for event in timeline["worker_events"] if event["kind"] == "attempt.started"]
        if checked:
            assert starts[-1]["darwin_revision_context"]["draft_check"]["state"] == "passed"
        settlements = [event for event in timeline["worker_events"] if event["kind"] == "attempt.settled"]
        if repair:
            assert member["engine_policy"]["max_proposal_repairs"] == 3
            rejected = settlements[1]["darwin_proposal_rejection"]
            assert rejected["status"] == "invalid_tool_arguments"
            if boundary == "repair-cut":
                assert rejected["issue"]["call"] == 3
            assert settlements[1]["proposed_tools"] == 0 and starts[2]["darwin_repair_of"] == 2
            assert "PRIVATE_ARGUMENT_SAMPLE" not in json.dumps(timeline)
            assert {event["step"] for event in calls} == {2}
        for request, start, settled in zip(writer.requests, starts, settlements, strict=True):
            wire = request["body"]
            summary = start["darwin_context"]
            assert summary["tool_count"] == len(wire.get("tools") or ())
            assert bool(summary["tool_schema_bytes"]) == bool(summary["tool_count"])
            assert summary["user_bytes"] == len(wire["messages"][-1]["content"].encode())
            assert summary["system_bytes"] == len(next(m["content"] for m in wire["messages"] if m["role"] == "system").encode())
            assert summary["prior_messages"] == summary["prior_message_bytes"] == 0
            assert settled["original_attempt_sequence"] == start["sequence"]
            assert settled["darwin_usage"]["source"] == "provider-reported"
            assert settled["darwin_usage"]["prompt_tokens"] == 20
            assert settled["darwin_usage"]["completion_tokens"] == 5
        if failure:
            assert [event["outcome"] for event in calls] == ["failed", "not_dispatched", "not_dispatched", "not_dispatched"]
            assert all(event["darwin_blocked_by"].endswith("/tool/2/1") for event in calls[1:])
            repaired = command("swarm", "follow", member["agent_id"], "Complete the requested first file edit",
                               "--require-edit")
            [successor] = repaired["members"]
            assert successor["state"] == "completed" and successor["agent_id"] == member["agent_id"]
            assert successor["result"]["worktree_writes"] == 1
            assert (checkout / "first.txt").read_text() == "done\n"
        assert not writer.failures
