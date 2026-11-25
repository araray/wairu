"""Exercise approval and independent reviewer execution in the installed terminal."""

import json
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs
from wairu.sessions.swarm_submissions import operator_manifest
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_links import inspect_effect_link


@pytest.mark.parametrize("decision", ["allow", "allow-budget", "deny", "change-profile"])
def test_avui_native_review_proposal_is_approved_and_runs_independently(tmp_path, monkeypatch, decision):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    parent_prompt = "Ask for independent review of two files while I keep working."
    finding = "Reviewer one checked the fixture."
    settled_parent = "The parent received the first review."
    held, release = threading.Event(), threading.Event()
    launches = []
    allowed = decision in {"allow", "allow-budget"}

    class ReviewScript(Script):
        def answer(self, body):
            messages = body["messages"]
            request = messages[-1]["content"]
            names = {row["function"]["name"] for row in body.get("tools", ())}
            if request == parent_prompt:
                assert {"start_swarm_review", "wait_swarm"} <= names
                return "launch-reviews", "start_swarm_review", {
                    "description": "Review two fixtures", "items": ["fast.txt", "slow.txt"],
                    "prompt_template": "Inspect {{item}} independently.",
                }
            if len(done := replacement.native_feedback(messages, "review-found")) == 2:
                report = json.loads(done[1][1])
                assert report["batch_state"] == "open" and not report["timed_out"]
                assert report["members"][0]["summary"].startswith(finding)
                assert report["members"][1]["state"] == "started"
                return settled_parent
            if len(admission := replacement.native_feedback(messages, "launch-reviews")) == 2:
                if decision == "deny":
                    assert "denied" in admission[1][1].lower()
                    return "The parent respected the denied review."
                launch = json.loads(admission[1][1])
                launches.append(launch)
                if decision == "change-profile":
                    return "The parent received the job handle."

                def next_call():
                    if not held.wait(25):
                        raise ValueError("The slow reviewer never reached the provider")
                    return "review-found", "wait_swarm", {"job_id": launch["job_id"], "members": [1, 2]}

                return next_call
            assert allowed
            assert not any(parent_prompt in (message.get("content") or "") for message in messages)
            assert names == {"list_dir", "read_file_lines"}
            if "slow.txt" in request:
                def finish():
                    held.set()
                    if not release.wait(45):
                        raise ValueError("The test never released the second reviewer")
                    return "Reviewer two checked the fixture. GOAL_COMPLETE"

                return finish
            assert "fast.txt" in request
            return finding + " GOAL_COMPLETE"

    with replacement.serve(script := ReviewScript()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as settings:
            settings.write('\n[wairu.plugins.jobs]\nenabled=true\n'
                           '[wairu.subagents]\nallow_tools=["list_dir","read_file_lines"]\n')
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        workspace = str(tmp_path.resolve())
        jobs = ProcessJobs(journal, workspace, "owner")
        captures = tmp_path / "captures"
        captures.mkdir()
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner",
                   "--record-turns", "--tui-backend", "avui", "--trace-dir", str(captures)]
        budget = None
        if decision == "allow-budget":
            code, expired, output, stderr = replacement.invoke(
                entry, ["--config", str(profile), "budget", "create", "--usd", "1", "--max-output-tokens", "512"],
                env, tmp_path, 30,
            )
            assert code == 0 and not expired, stderr.decode()
            budget = json.loads(output)["budget_id"]
            command.extend(("--budget", budget))
        with Peer(command, env, tmp_path, 90, tmp_path / "terminal.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send((parent_prompt + "\r").encode())
                error = b"Agent error"
                assert peer.terminal(b"/allow 1", b"The request to the model failed", error) == b"/allow 1", script.failures
                [turn] = journal.streams(workspace, "coding")
                [approval] = [event["body"] for event in journal.replay(workspace, "coding", turn["id"])
                              if event["kind"] == "approval.requested"]
                reviewed = approval["swarm_job"]["arguments"]
                assert reviewed["budget"] == budget
                assert reviewed["manifest"]["model"] == f"deepseek/{replacement.MODEL}"
                assert reviewed["reader_roots"] == {name: [workspace] for name in ("list_dir", "read_file_lines")}
                assert not jobs.list() and len(script.requests) == 1
                if decision == "change-profile":
                    with profile.open("a") as settings:
                        settings.write("\n# The reviewed file changed before worker startup.\n")
                peer.send(b"/deny 1\r" if decision == "deny" else b"/allow 1\r")
                expected = {
                    "allow": settled_parent, "allow-budget": settled_parent,
                    "deny": "The parent respected the denied review.",
                    "change-profile": "The parent received the job handle.",
                }[decision].encode()
                if allowed:
                    ready = b"Reviewer 1 completed"
                    first = peer.terminal(expected, ready, b"The request to the model failed", error)
                    assert first in (expected, ready), script.failures
                    if first == expected:
                        # The status line may arrive before the async notice.
                        peer.terminal(ready)
                    else:
                        peer.terminal(expected)
                else:
                    assert peer.terminal(expected, b"The request to the model failed", error) == expected, script.failures
                peer.terminal(b"turn 1")
                if allowed:
                    [launch] = launches
                    assert jobs.inspect(launch["job_id"])["state"] == "running"
                    opening = operator_manifest(journal, workspace, launch["batch_id"])
                    assert opening["policy"]["readers"] == reviewed["reader_roots"]
                    assert opening.get("budget_id") == budget
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            finally:
                release.set()
        if decision == "deny":
            assert not jobs.list() and not launches and len(script.requests) == 2
        else:
            [launch] = launches
            limit = time.monotonic() + 20
            while (job := jobs.inspect(launch["job_id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < limit
                time.sleep(.05)
            assert job["state"] == "exited"
            if decision == "change-profile":
                assert job["returncode"] != 0 and len(script.requests) == 2
                assert operator_manifest(journal, workspace, launch["batch_id"]) is None
                _, error = jobs.read(launch["job_id"], "stderr", 0, 2048)
                assert b"profile changed after approval" in error
            else:
                assert job["returncode"] == 0 and len(script.requests) == 5
                [capture] = captures.glob("*.jsonl")
                report = inspect_trace(capture)
                results = [inspect_effect_link(journal, workspace, report["turn_id"], link)
                           for link in report["effect_links"] if link["kind"] == "effect.succeeded"]
                [proof] = [link for link in results if link["disposition"] == "Swarm review admitted"]
                assert proof["job_id"] == launch["job_id"] and proof["batch_id"] == launch["batch_id"]
    assert not script.failures
