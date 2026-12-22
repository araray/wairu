"""The owner terminal can delegate exact reviews and continue independently."""

import asyncio
import json
import os
import select
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import replace
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_operator_swarm import ROLE, DirectReviews
from tests.integration.test_repl_route_picker import Script
from wairu import credentials
from wairu.repl.swarm_launch import (
    follow_operator_swarm,
    launch_operator_swarm,
    operator_swarm_command,
    retry_operator_swarm,
)
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import (
    ACTIVE_JOB_STATES, MAX_JOB_WAIT_SECONDS, START_GRACE, JobError, ProcessJobs, wait_for_jobs,
)
from wairu.sessions.swarm_job_results import read_job_swarm_result, wait_for_swarm
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    operator_manifest,
    operator_parent,
    read_submission,
)
from wairu.sessions.tasks import ConversationTasks


async def _wait_for_fixture_job(jobs: ProcessJobs, job_id: str, *, waits=4) -> dict:
    # The receipt is the test boundary. Allow several ordinary waits for cold startup.
    for _ in range(waits):
        result = await wait_for_jobs(jobs, [job_id], MAX_JOB_WAIT_SECONDS)
        if not result["timed_out"]:
            break
    return result


@pytest.mark.parametrize(("native", "incomplete"), [(False, False), (True, False), (True, True)],
                         ids=["buffered", "native", "native-incomplete"])
def test_avui_watches_a_launch_and_quotes_the_assignment_with_its_finding(tmp_path, monkeypatch, native, incomplete):
    from wairu.sessions.swarm_live import read_swarm_live
    from wairu.sessions.swarm_streams import OPERATOR_WORKER_STREAM

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    held, release = threading.Event(), threading.Event()
    finding = "The parser needs a boundary test."
    parent_reply = "Chat is available while the second reviewer runs."

    class WatchedReviews(Script):
        def answer(self, body):
            prompt = body["messages"][-1]["content"]
            if prompt == "Task: Check parser boundaries.":
                assert body["stream"] is native
                return finding + " GOAL_COMPLETE"
            if prompt.endswith("Check formatter boundaries."):
                assert body["stream"] is native
                def finish():
                    held.set()
                    if not release.wait(60):
                        raise ValueError("The sibling was never released")
                    if incomplete:
                        return "The formatter reference is missing. NEEDS_ESCALATION"
                    return "The formatter needs a snapshot test. GOAL_COMPLETE"

                return finish
            assert "Saved swarm assignment" in prompt and "> Check parser boundaries." in prompt
            assert "Saved swarm finding" in prompt and f"> {finding}" in prompt
            assert "Check formatter boundaries." not in prompt
            return parent_reply

    with replacement.serve(script := WatchedReviews()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, tmp_path, "owner")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner",
                   "--tui-backend", "avui"]
        with Peer(command, env, tmp_path, 60, tmp_path / "watch.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                stream = b"--stream " if native else b""
                peer.send(b'/swarm launch --watch ' + stream + b'--member-timeout 60 --template "Check {{item}} boundaries." '
                          b'--item parser --item formatter\r')
                peer.terminal(b"Background swarm")
                assert held.wait(12)
                peer.terminal(b"o result")
                peer.send(b"\x1b[Bo")
                peer.terminal(b"Result #")
                peer.terminal(finding.encode())
                [job] = jobs.list()
                roster = read_swarm(journal, str(tmp_path), job["swarm_batch"])
                assert roster["member_timeout_seconds"] == 60
                assert roster.get("worker_stream") == (OPERATOR_WORKER_STREAM if native else None)
                [first, second] = roster["members"]
                assert first["state"] == "completed" and second["state"] == "started"
                if native:
                    preview = read_swarm_live(journal, str(tmp_path), job["swarm_batch"], 2)
                    assert preview["state"] == "streaming" and preview["text"] == ""
                peer.send(b"x")
                peer.terminal(b"recorded assignment")
                peer.terminal(b"a draft both")
                peer.send(b"a")
                peer.terminal(b"Swarm evidence added to draft")
                assert len(script.requests) == 2
                peer.send(b"\r")
                peer.terminal(parent_reply.encode())
                assert jobs.inspect(job["id"])["state"] == "running"
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=8) == 0
            finally:
                release.set()
        deadline = time.monotonic() + 12
        while (state := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
            assert time.monotonic() < deadline
            time.sleep(.025)
        assert state["state"] == "exited" and state["returncode"] == int(incomplete)
        roster = read_swarm(journal, str(tmp_path), job["swarm_batch"])
        assert roster["state"] == ("partial" if incomplete else "completed")
        assert [row["state"] for row in roster["members"]] == ["completed", "failed" if incomplete else "completed"]
    assert len(script.requests) == 3 and not script.failures


@pytest.mark.parametrize("scope", ["workspace", "commit"])
def test_avui_launches_checked_findings_and_retries_the_original_reviewer(tmp_path, monkeypatch, scope):
    import re

    from wairu.sessions.findings_source_guidance import DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES
    from wairu.sessions.swarm_findings import FINDING_PROMPT_VERSION
    from wairu.sessions.swarm_reads import read_receipts

    pytest.importorskip("avui")
    pytest.importorskip("semantiscan.indexing.passages")
    entry = Path(sys.executable).with_name("wairu")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    source = tmp_path / "limits.txt"
    text = "default = 100"
    if scope == "commit":
        source.write_text("default = 95\n")
        replacement.git(tmp_path, "init", "-q")
        replacement.git(tmp_path, "add", "limits.txt")
        replacement.git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qm", "base")
    source.write_text(text + "\n")
    if scope == "commit":
        replacement.git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qam", "head")
    contract = tmp_path / "checked findings.json"
    question = "What is the default plus eight?"
    check = {"id": "computed", "question": question, "ranges": [1], "expected_value": 108}
    policy = {"correction_excerpt_bytes": 1024, "checks": [check]}
    contract.write_text(json.dumps(policy))

    class CheckedReviewer(DirectReviews):
        def answer(self, body):
            messages = body["messages"]
            prompt = messages[-1]["content"]
            step = len(self.requests)
            if step == 1:
                assert question in prompt and "Required findings for this assignment" in prompt
                assert "limits.txt:1-1" in prompt
                assert "expected_value" not in prompt and not re.search(r"\b108\b", prompt)
                if scope == "commit":
                    return "read-source", "read_review_file", {"path": "limits.txt", "side": "head"}
                return "read-source", "read_file_lines", {"path": "limits.txt", "offset": 1, "limit": 1}
            if step == 2:
                assert text in replacement.native_feedback(messages, "read-source")[-1][1]
            else:
                assert step == 3 and "Correct the failed findings" in prompt
                assert "expected_value_mismatch" in prompt and text in prompt
                assert "new value" not in prompt and not re.search(r"\b108\b", prompt)
            value = 50 if step == 2 else 108
            return json.dumps({"findings": [{"id": "computed", "claim": "Computed the requested value", "value": value,
                                            "citation": {"range": 1, "line": 1, "quote": text}}]}) + "\nGOAL_COMPLETE"

    def finished(jobs, job):
        deadline = time.monotonic() + 40
        while (result := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
            assert time.monotonic() < deadline
            time.sleep(0.025)
        return result

    with replacement.serve(script := CheckedReviewer(False)) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write("\n[wairu.subagents]\nmax_iterations_per_child=1\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        jobs = ProcessJobs(journal, tmp_path, "owner")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner",
                   "--tui-backend", "avui"]
        with Peer(command, env, tmp_path, 110, tmp_path / "checked-findings.log") as peer:
            peer.terminal(b"Enter sends")
            selectors = ("--changes HEAD~1..HEAD --together --require-read head:limits.txt:1-1" if scope == "commit"
                         else "--draft --require-workspace-read limits.txt:1-1")
            peer.send(f'/swarm launch {selectors} --model deepseek:{replacement.MODEL} --findings "{contract.name}" '
                      '--evidence-retry-turns 0\r'.encode())
            peer.terminal(b"Launch review swarm")
            if scope == "workspace":
                peer.send(b"Check the configured limit")
            peer.send(b"\x1bOQ")  # F2
            peer.terminal(b"F8 patch" if scope == "commit" else b"F8 required evidence")
            peer.send(b"\x1b[19~")  # F8
            peer.terminal(b"Required committed reads" if scope == "commit" else b"Required workspace reads")
            peer.terminal(b"limits.txt:1-1")
            peer.terminal(b"Required findings")
            peer.terminal(question.encode())
            assert not jobs.list() and not script.requests
            contract.write_text(json.dumps({**policy, "checks": [{**check, "expected_value": 900}]}))
            peer.send(b"\x1b")
            peer.terminal(b"Review swarm workers")
            peer.send(b"\x1b")
            peer.terminal(b"Launch review swarm")
            peer.send(b"\r")
            peer.terminal(b"Background swarm")
            [launch] = jobs.list()
            batch = launch["swarm_batch"]
            assert finished(jobs, launch)["state"] == "exited"
            opening = operator_manifest(journal, jobs.workspace, batch)
            assert "required_evidence_retry_turns" not in opening
            assert opening["member_required_findings"] == [{
                **policy, "expand_literal_citations": True, "synthesis_excerpt_bytes": DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES,
                "require_opening_read": True,
                "prompt_version": FINDING_PROMPT_VERSION,
            }]
            [first] = read_swarm(journal, jobs.workspace, batch)["members"]
            assert first["state"] == "failed" and first["result"]["error"] == "required_findings_failed"
            assert len(script.requests) == 2
            source.write_text("new value = 900\n")
            contract.unlink()
            peer.send(f"/swarm watch {batch}\r".encode())
            peer.terminal(b"r Retry workers")
            peer.send(b"\x1b[Br")
            peer.terminal(b"Background retry queued")
            [retry] = [job for job in jobs.list() if job["id"] != launch["id"]]
            result = finished(jobs, retry)
            assert result["returncode"] == 0, jobs.read(retry["id"], "stderr", 0, 4096)
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=8) == 0
        [corrected] = read_swarm(journal, jobs.workspace, batch)["members"]
        assert corrected["agent_id"] == first["agent_id"] and corrected["generation"] == 2
        assert corrected["result"]["session_id"] == first["result"]["session_id"]
        [finding] = corrected["result"]["finding_evidence"]["findings"]
        assert corrected["state"] == "completed" and finding["checked_value"] == 108
        [read] = read_receipts(journal, jobs.workspace, batch, member=1)
        assert read["confirmation"] and len(script.requests) == 3 and not script.failures


def test_avui_reuses_a_settled_swarm_with_fresh_workers(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    class ReusableReview(Script):
        def answer(self, body):
            return "Reviewed the fresh assignment. GOAL_COMPLETE"

    with replacement.serve(script := ReusableReview()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        profile, manifest = tmp_path / "wairu.toml", tmp_path / "review.json"
        items = ["Check parser boundaries.\n\nInclude an empty input case.", "Check formatter boundaries."]
        routes = [f"deepseek:{replacement.MODEL}"] * len(items)
        arguments = {
            "description": "Reusable parser and formatter review", "prompt_template": "Review {{item}}",
            "items": items, "member_models": routes, "member_roles": [ROLE, None],
        }
        manifest.write_text(json.dumps(arguments))
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, tmp_path, "owner")
        workspace = str(tmp_path.resolve())
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner",
                   "--provider", "deepseek", "--model", replacement.MODEL, "--tui-backend", "avui"]

        def finished(job):
            deadline = time.monotonic() + 20
            while (state := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < deadline, state["state"]
                time.sleep(.025)
            assert state["state"] == "exited" and state["returncode"] == 0
            return journal.events(workspace, "swarm", job["swarm_batch"], limit=1)[0]["body"]

        with Peer(command, env, tmp_path, 65, tmp_path / "reuse.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/swarm launch --manifest review.json\r")
            peer.terminal(b"Background swarm")
            [original] = jobs.list()
            first = finished(original)
            batch = original["swarm_batch"]
            reuse = f"/swarm launch --reuse {batch}\r".encode()
            peer.send(reuse)
            peer.terminal(b"Separate assignments with")
            peer.terminal(b"Include an empty input case.")
            peer.send(b"\x1bOQ")  # F2
            peer.terminal(b"Review swarm workers")
            peer.terminal(ROLE.encode())
            assert [job["id"] for job in jobs.list()] == [original["id"]]
            assert len(script.requests) == 2
            peer.send(b"\x1b")
            peer.terminal(b"Separate assignments with")
            configured = profile.read_text()
            profile.write_text(configured.replace(f"{base}/v1", f"{base}/other/v1"))
            peer.send(b"\r")
            peer.terminal(b"A saved worker destination changed")
            assert [job["id"] for job in jobs.list()] == [original["id"]]
            from wairu.sessions.swarm_routes import manifest_routes

            expected = {route.grant: route.destination_bindings() for route in manifest_routes(first)}
            retry = tmp_path / "pinned review.json"
            retry.write_text(json.dumps({**arguments, "expected_destinations": expected}))
            rejected = subprocess.run(
                [str(entry), "--config", str(profile), "swarm", "run", "--manifest", str(retry)],
                env=env, cwd=tmp_path, capture_output=True, text=True, timeout=20,
            )
            assert rejected.returncode and "saved worker destination changed" in rejected.stderr
            assert len(script.requests) == 2
            profile.write_text(configured)
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(f"/swarm watch {batch}\r".encode())
            peer.terminal(b"R Reuse assignments")
            peer.send(b"R")
            peer.terminal(b"Separate assignments with")
            peer.send(b"\r")
            peer.terminal(b"Background swarm")
            [fresh] = [job for job in jobs.list() if job["id"] != original["id"]]
            second = finished(fresh)
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=8) == 0

    assert fresh["swarm_batch"] != batch
    assert second["items"] == [f"Review {item}" for item in items] and second["prompt_template"] == "{{item}}"
    assert [route["grant"] for route in second["member_routes"]] == [route["grant"] for route in first["member_routes"]]
    assert second["member_roles"] == first["member_roles"]
    assert "continuations" not in second and "fork" not in second
    assert len(script.requests) == 4 and not script.failures


@pytest.mark.parametrize("members", [1, 2])
def test_installed_swarm_dashboard_launches_and_reopens_worker_results(tmp_path, monkeypatch, members):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.swarm_scheduling import RouteScheduler

    entered = [threading.Event() for _ in range(members)]
    release = threading.Event()
    assignments = ("Review the parser boundaries", "Review the formatter boundaries")[:members]
    instruction = "Compare these findings and suggest the next check."
    expected_quotes = []

    class DashboardReviews(Script):
        def answer(self, body):
            prompt = body["messages"][-1]["content"]
            if instruction in prompt:
                assert prompt.count(instruction) == 1
                assert len(expected_quotes) == members
                for header, content in expected_quotes:
                    assert prompt.count(header) == 1 and prompt.count(f"> {content}") == 1
                return "The saved findings reached the parent."
            for index, assignment in enumerate(assignments):
                if prompt == f"Task: {assignment}":
                    assert body["stream"] is (members == 1)
                    def finish():
                        entered[index].set()
                        if not release.wait(30):
                            raise ValueError("Owner did not return to chat while the review ran")
                        return f"Dashboard worker {index + 1} checked its assignment. GOAL_COMPLETE"

                    return finish
            return "Owner can still chat."

    with replacement.serve(script := DashboardReviews()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1", FIXTURE_SWARM_TOKEN=replacement.KEY)
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(
            f'api_key="{replacement.KEY}"', 'api_key_env_var="FIXTURE_SWARM_TOKEN"',
        ))
        journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
        if members == 2:
            RouteScheduler(journal, str(tmp_path)).set_capacity("review", 1, ["deepseek"])
        with Peer([str(entry), "--config", str(profile)], env, tmp_path, 60,
                  tmp_path / "swarm-dashboard.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send(b"/secondary-model deepseek:deepseek-v4-pro --effort high\r")
                peer.terminal(b"Default worker route")
                peer.send(b"/swarm\r")
                peer.terminal(b"Enter launches")
                peer.send(b"\r")
                peer.terminal(b"Launch review swarm")
                peer.terminal(b"deepseek:deepseek-v4-pro?effort=high")
                peer.send(b"\x1b")
                peer.terminal(b"new swarm")
                peer.send(b"\x1bOQ")
                peer.terminal(b"Launch review swarm")
                draft = "\n\n".join(assignments).encode()
                peer.send(b"\x1b[200~" + draft + b"\x1b[201~")
                if members == 1:
                    peer.send(b"\x1bOQ")  # F2
                    peer.terminal(b"Review swarm workers")
                    peer.terminal(b"deepseek:deepseek-v4-pro?effort=high")
                    peer.send(b"\x1b")
                    peer.terminal(b"Launch review swarm")
                    peer.terminal(b"F9 streams")
                    peer.send(b"\x1b[20~")
                    peer.terminal(b"Native streaming")
                peer.send(b"\r")
                peer.terminal(b"new swarm")
                if members == 2:
                    while True:
                        assert time.monotonic() < peer.deadline
                        if batches := journal.streams(str(tmp_path), "swarm"):
                            [batch] = batches
                            snapshot = read_swarm(journal, str(tmp_path), batch["id"])
                            if sum(route["queued"] for route in snapshot.get("routes", ())) == 1:
                                break
                        time.sleep(0.03)
                else:
                    assert entered[0].wait(max(0, peer.deadline - time.monotonic()))
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
                if members == 2:
                    batch_id = batch["id"]
                    peer.send(f"/swarm watch {batch_id}\r".encode())
                    peer.terminal(b"P Pause dispatch")
                    peer.send(b"P")
                    peer.terminal(b"Admitted model requests can finish.")
                    assert sum(event.is_set() for event in entered) == 1
                    release.set()
                    peer.send(b"\x1b")
                    peer.terminal(b"Enter sends")
                peer.send(b"Check the foreground route.\r")
                peer.terminal(b"Owner can still chat.")
                if members == 2:
                    paused = read_swarm(journal, str(tmp_path), batch_id)
                    assert "dispatch_paused_at" in paused and sum(route["held"] for route in paused["routes"]) == 1
                    assert sum(event.is_set() for event in entered) == 1
                    continued = subprocess.check_output(
                        [str(entry), "swarm", "continue", batch_id, "--generation", "1"],
                        cwd=tmp_path, env=env, timeout=10,
                    )
                    assert json.loads(continued)["paused_at"] is None
                else:
                    release.set()
                    peer.terminal(b"Reviewer 1 completed")
                while True:
                    [batch] = journal.streams(str(tmp_path), "swarm")
                    roster = read_swarm(journal, str(tmp_path), batch["id"], include_result_sequences=True)
                    if all(row["state"] == "completed" for row in roster["members"]):
                        break
                    assert peer.process.poll() is None and time.monotonic() < peer.deadline
                    time.sleep(0.02)
                assert roster["generation"] == 1 and "dispatch_paused_at" not in roster
                for member, row in enumerate(roster["members"], 1):
                    coordinates = (f"batch {batch['id']} · member {member} · generation 1 "
                                   f"· receipt {row['result_sequence']} · page 1/1")
                    expected_quotes.append((coordinates, row["result"]["summary"]))
                request_count = len(script.requests)
                peer.send(instruction.encode())
                peer.send(b"\x1b[18~")
                peer.terminal(b"Enter opens")
                peer.send(b"\r")
                peer.terminal(b"o result")
                peer.send(b"\x1b[Bo")
                peer.terminal(b"Dashboard worker 1 checked its assignment.")
                peer.terminal(b"t timeline")
                peer.send(b"t")
                peer.terminal(b"Swarm timeline")
                peer.terminal(b"Member start")
                peer.send(b"\x1b")
                peer.terminal(b"Dashboard worker 1 checked its assignment.")
                peer.terminal(b"a draft")
                peer.send(b"a")
                peer.terminal(b"> Dashboard worker 1 checked its assignment.")
                assert len(script.requests) == request_count
                if members == 2:
                    peer.send(b"\x1b[18~")
                    peer.terminal(b"Enter opens")
                    peer.send(b"\r")
                    peer.terminal(b"o result")
                    peer.send(b"\x1b[Bd")
                    peer.terminal(b"press d on another saved result")
                    peer.send(b"\x1b[Bd")
                    peer.terminal(b"a draft both")
                    peer.send(b"a")
                    peer.terminal(b"> Dashboard worker 2 checked its assignment.")
                assert len(script.requests) == request_count
                peer.send(b"\r")
                peer.terminal(b"The saved findings reached the parent.")
            finally:
                release.set()

    worker_models = {row["body"]["model"] for row in script.requests
                     if row["body"]["messages"][-1]["content"].startswith("Task: ")}
    worker_efforts = {row["body"].get("reasoning_effort") for row in script.requests
                      if row["body"]["messages"][-1]["content"].startswith("Task: ")}
    [parent] = [row["body"]["model"] for row in script.requests
                if row["body"]["messages"][-1]["content"] == "Check the foreground route."]
    assert worker_models == {"deepseek-v4-pro"} and worker_efforts == {"high"}
    assert len([row for row in script.requests if row["body"]["messages"][-1]["content"].startswith("Task: ")]) == members
    assert parent == replacement.MODEL and not script.failures
    assert len(script.requests) == members + 2


@pytest.mark.parametrize("review_scope", ["typed-assignment", "whole-git-change", "staged-git-change", "committed-git-change"])
def test_avui_compares_models_on_the_same_guided_assignment(tmp_path, monkeypatch, review_scope):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    assignment = "Check the parser boundary.\n\nCite one regression test."
    findings = ("The parser skips an empty token.", "The parser keeps its final separator.")
    git_review, staged = review_scope != "typed-assignment", review_scope == "staged-git-change"
    committed = review_scope == "committed-git-change"
    comparison = "HEAD"
    commits = None
    if git_review:
        from wairu.sessions.swarm_changes import capture_git_assignments

        first, second = tmp_path / "parser.py", tmp_path / "consumer.py"
        first.write_text("old parser\n")
        second.write_text("old consumer\n")
        replacement.git(tmp_path, "init", "-q")
        replacement.git(tmp_path, "add", "parser.py", "consumer.py")
        replacement.git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qm", "base")
        first.write_text("new parser\n")
        second.write_text("new consumer\n")
        if committed:
            initial = replacement.git(tmp_path, "rev-parse", "HEAD").strip()
            replacement.git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                            "commit", "-qam", "head")
            commits = {"base": initial, "head": replacement.git(tmp_path, "rev-parse", "HEAD").strip()}
            comparison = f"{initial}..HEAD"
        elif staged:
            replacement.git(tmp_path, "add", "parser.py", "consumer.py")
            first.write_text("unstaged parser change\n")
        [assignment] = asyncio.run(capture_git_assignments(tmp_path, comparison, together=True, staged=staged)).values()
        assert "+new parser" in assignment and "+new consumer" in assignment
        assert "unstaged parser change" not in assignment

    class Review(Script):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def answer(self, body):
            messages = body["messages"]
            prompt = messages[-1]["content"]
            if prompt == f"Task: {assignment}" or committed and prompt.startswith(f"Task: {assignment}\n\nRequired evidence"):
                assert "Trace the changed behavior" in messages[0]["content"]
                assert ("read_review_file" in {tool["function"]["name"] for tool in body.get("tools", [])}) is committed
                if committed:
                    assert "parser.py:1-1 (side head" in prompt
                    return "commit-read", "read_review_file", {"path": "parser.py", "side": "head"}
                return findings[self.index] + " GOAL_COMPLETE"
            if committed and (pair := replacement.native_feedback(messages, "commit-read")):
                page = json.loads(pair[-1][1])
                assert page["commit"] == commits["head"] and page["lines"] == ["1|new parser"]
                return findings[self.index] + " GOAL_COMPLETE"
            assert self.index == 0
            if git_review:
                assert all(prompt.count(f"> {finding}") == 1 for finding in findings)
            else:
                assert findings[0] not in prompt and prompt.count(f"> {findings[1]}") == 1
                assert f"Member 2 · generation 1 · completed · receipt #{read['members'][1]['result_sequence']}" in prompt
            if staged:
                assert "Focus · Which regression should block release?" in prompt
            return "The reviewed findings reached chat."

    primary, alternative = Review(0), Review(1)
    with replacement.serve(primary) as base, replacement.serve(alternative) as alternate_base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as settings:
            settings.write(
                '\n[providers.review-backend]\ntype="deepseek"\n'
                f'base_url="{alternate_base}/v1"\napi_key="{replacement.KEY}"\n'
                'default_model="deepseek-v4-pro"\nthinking="disabled"\n'
            )
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, tmp_path, "owner")
        command = [str(entry), "--config", str(profile), "run", "--session", "owner"]
        with Peer(command, env, tmp_path, 65, tmp_path / "compare-models.log") as peer:
            peer.terminal(b"Enter sends")
            verb = "/review --staged" if staged else f"/review {comparison}" if git_review else "/swarm launch"
            coverage = " --require-read head:parser.py:1-1" if committed else ""
            peer.send((f"{verb} --compare-models --model deepseek:{replacement.MODEL} --role {ROLE}{coverage}\r").encode())
            peer.terminal(b"F3 add model")
            if committed:
                peer.send(b"\x1bOQ")  # F2
                peer.terminal(b"F8 patch")
                peer.send(b"\x1b[19~")  # F8
                peer.terminal(b"head:parser.py:1-1")
                peer.send(b"\x1b")
                peer.terminal(b"Review swarm workers")
                peer.send(b"\x1b")
                peer.terminal(b"F3 add model")
            if git_review:
                first.write_text("later working copy\n")
                if committed:
                    replacement.git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                                    "commit", "-qam", "advance HEAD")
                elif staged:
                    replacement.git(tmp_path, "add", "parser.py")
            else:
                peer.send(b"\x1b[200~" + assignment.encode() + b"\x1b[201~")
            peer.send(b"\r")
            peer.terminal(b"Choose 2 to 128 model routes")
            peer.send(b"\x1bOR")  # F3
            peer.terminal(b"Choose a worker provider")
            peer.send(b"review-backend")
            peer.terminal(b"1 matching provider")
            peer.send(b"\r")
            peer.terminal(b"model on review-backend")
            peer.send(b"\r")
            chosen = f"deepseek:{replacement.MODEL}, review-backend:deepseek-v4-pro".encode()
            if peer.terminal(b"Choose effort", chosen) == b"Choose effort":
                peer.send(b"\r")
                peer.terminal(chosen)
            assert not primary.requests and not alternative.requests and not jobs.list()
            peer.send(b"\r")
            peer.terminal(b"Background swarm")
            [job] = jobs.list()
            deadline = time.monotonic() + 25
            while (finished := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < deadline
                time.sleep(.025)
            assert finished["returncode"] == 0, jobs.read(job["id"], "stderr", 0, 4096)
            batch = job["swarm_batch"]
            read = read_swarm(journal, jobs.workspace, batch, include_result_sequences=True)
            assert read["model_comparison"] and [member["item"] for member in read["members"]] == [assignment] * 2
            assert read.get("review_commits") == commits
            assert [member["requested_route"]["instance"] for member in read["members"]] == ["deepseek", "review-backend"]
            if committed:
                for member in read["members"]:
                    [required] = member["required_reads"]
                    assert required["committed_source"]["commit"] == commits["head"]
                    assert member["result"]["read_evidence"]["verified"]
            if staged:
                peer.send((f'/swarm brief {batch} --member 1@1 --member 2 --focus '
                           '"Which regression should block release?"\r').encode())
            elif git_review:
                peer.send(f"/swarm compare {batch} 1 2\r".encode())
                peer.terminal(b"a draft both")
            else:
                peer.send(f"/swarm watch {batch}\r".encode())
                peer.terminal(b"a Brief to chat")
                # Mark the second worker, then focus the first before staging.
                peer.send(b"\x1b[B\x1b[B \x1b[A")
                peer.read("the marked reviewer")
            if not staged:
                peer.send(b"a")
            peer.terminal(f"> {findings[-1]}".encode())
            assert len(primary.requests) == len(alternative.requests) == (2 if committed else 1)
            peer.send(b"\r")
            peer.terminal(b"The reviewed findings reached chat.")
            if committed:
                peer.send(f"/swarm watch {batch}\r".encode())
                peer.terminal(b"l Reads/Wakes")
                peer.send(b"\x1b[B")
                peer.send(b"l")
                peer.terminal(f"head {commits['head'][:12]}".encode())
                peer.send(b"\r")
                peer.terminal(f"Git head commit {commits['head']}".encode())
                peer.terminal(b"1|new parser")
            else:
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
    assert len(primary.requests) == (3 if committed else 2) and len(alternative.requests) == (2 if committed else 1)
    assert not primary.failures and not alternative.failures


def _session_only_reviewer(monkeypatch, profile, journal, base, *, instance="deepseek", endpoint="/v1"):
    settings = {"type": "deepseek", "base_url": f"{base}{endpoint}"}
    monkeypatch.setattr(credentials, "_provider_settings", lambda _session: {instance: settings})
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    keys = credentials.SessionProviderKeys()
    keys.put(credentials._binding(instance, "deepseek", settings), "fixture-session-reviewer")
    return SimpleNamespace(session_id="owner", config_path=profile, _session_provider_keys=keys,
                           _swarm=SimpleNamespace(journal=journal))


@pytest.mark.parametrize("create_in_picker", [True, False], ids=["new", "existing"])
def test_avui_launch_assigns_a_managed_worktree_and_keeps_a_changed_draft(tmp_path, monkeypatch, create_in_picker):
    from tempfile import TemporaryDirectory

    from wairu.sessions.swarm_job_notices import review_notice_guidance, select_review_notices
    from wairu.sessions.swarm_usage import read_conversation_swarm_usage, read_swarm_usage
    from wairu.sessions.worktrees import Worktrees

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next" if create_in_picker else "wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    origin, checkout = tmp_path / "origin", tmp_path / "writer-checkout"
    coder = "wairu/subagents/roles/worktree-coder"
    origin.mkdir()
    (origin / "source.txt").write_text("before\n")
    replacement.git(origin, "init", "-q", "-b", "main")
    replacement.git(origin, "config", "user.name", "fixture")
    replacement.git(origin, "config", "user.email", "fixture@example.invalid")
    replacement.git(origin, "add", ".")
    replacement.git(origin, "commit", "-qm", "base")
    parent = replacement.git(origin, "rev-parse", "HEAD")

    class GuidedWorktree(Script):
        def answer(self, body):
            messages = body["messages"]
            wire = messages[-1]["content"]
            if isinstance(wire, str) and wire.startswith("{"):
                packet = json.loads(wire).get("review_evidence", {})
                if packet.get("schema") == "wairu.worktree.review.v1":
                    assert packet["paths"] == ["source.txt"] and "+after" in packet["diff"]
                    assert [receipt["state"] for receipt in packet["verifications"]] == ["passed"]
                    return json.dumps({"choice": "approve", "rationale": "The committed edit passed its check.",
                                       "strongest_objection": "Other files were outside scope.", "verification": "Passed."})
            if isinstance(wire, str) and "Should we keep this recorded edit?" in wire:
                assert "recorded worker edit" in wire and "+after" in wire
                assert "later owner edit" not in wire and "writer-checkout" not in wire
                return json.dumps({"choice": "approve", "rationale": "The recorded edit is clear.",
                                   "strongest_objection": "A wider check may be needed.", "verification": "Run tests."})
            tools = {row["function"]["name"] for row in body["tools"]}
            if any("Inspect the origin" in row["content"] for row in messages if row["role"] == "user"):
                assert "patch_file" not in tools
                return "Verified read-only scope. GOAL_COMPLETE"
            assert "patch_file" in tools
            assert "Read the assigned source before editing" in messages[0]["content"]
            if replacement.native_feedback(messages, "apply"):
                return "Edited my checkout. GOAL_COMPLETE"
            if pair := replacement.native_feedback(messages, "read"):
                return "apply", "patch_file", {
                    "path": "source.txt", "old_string": "before", "new_string": "after",
                    "expected_revision": json.loads(pair[-1][1])["revision"],
                }
            return "read", "read_file_lines", {"path": "source.txt"}

    script = GuidedWorktree()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as settings:
            settings.write(f'\n[wairu.council.presets.edit-review]\nrevision=1\n'
                           f'seats=["reviewer=deepseek/{replacement.MODEL}","maintainer=deepseek/deepseek-chat"]\n')
        command = [str(entry), "--config", str(profile)]
        if not create_in_picker:
            subprocess.run(
                [*command, "worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt"],
                capture_output=True, check=True, cwd=origin, env=env, timeout=20,
            )
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        jobs = ProcessJobs(journal, origin, "owner")
        command += ["run", "--engine", "lite", "--session", "owner", "--tui-backend", "avui",
                    "--provider", "deepseek", "--model", replacement.MODEL]
        with Peer(command, env, origin, 240, tmp_path / "worktree-draft.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/swarm launch --require-edit-path 1=source.txt\r")
            peer.terminal(b"Launch review swarm")
            peer.send(b"\x1b[200~Edit your assigned source\n\nInspect the origin\x1b[201~")
            peer.terminal(b"Inspect the origin")
            peer.send(b"\x1bOQ")  # F2
            peer.terminal(b"Review swarm workers")
            peer.send(b"\x1bOS")  # F4
            peer.terminal(b"Choose worktree for worker 1")
            if create_in_picker:
                peer.terminal(b"Create checkout")
                peer.send(b"\x1b[B\r")
                peer.terminal(b"target defaults to the current branch")
                peer.send(b"../writer-checkout\r")
                peer.terminal(b"Use DIRECTORY OWNED_PATH")
                assert not checkout.exists() and not script.requests
                peer.send(b"\x1b")
                peer.terminal(b"Esc worker list")
                peer.send(b"\r")
                peer.terminal(b"target defaults to the current branch")
                peer.send(b'"../writer-checkout" source.txt\r')
            else:
                peer.terminal(b"writer-checkout")
                peer.send(b"\x1b[B\r")
            peer.terminal(b"Writer \xc2\xb7 writer-checkout")
            peer.send(b"\x1b[19~")  # F8
            peer.terminal(b"Required file edits")
            peer.terminal(b"source.txt")
            assert not jobs.list() and not script.requests
            peer.send(b"\x1b")
            peer.terminal(b"Review swarm workers")
            [created] = Worktrees(journal, origin).list()
            assignment = created["assignment"]
            assert (created["target"], created["base"], created["owned_paths"]) == (
                "refs/heads/main", parent.strip(), ["source.txt"],
            )
            assert not jobs.list() and not script.requests
            peer.send(b"\x1bOR")  # F3
            peer.terminal(coder.encode())
            peer.send(b"\x1b[B\r")
            peer.terminal(b"Writer \xc2\xb7 writer-checkout")
            peer.send(b"\x1b")
            peer.terminal(b"1 with worker choices")

            (checkout / "source.txt").write_text("changed externally\n")
            peer.send(b"\r")
            peer.terminal(b"The selected worktree changed")
            assert not jobs.list() and not script.requests
            (checkout / "source.txt").write_text("before\n")
            peer.send(b"\r")
            peer.terminal(b"Background swarm")
            [job] = jobs.list()
            deadline = time.monotonic() + 120
            while (finished := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
                if time.monotonic() >= deadline:
                    jobs.stop(job["id"])
                    pytest.fail("The managed writer did not settle before the fixture deadline")
                if select.select([peer.output], [], [], 0.1)[0]:
                    peer.read("the managed writer to settle")
            assert finished["returncode"] == 0, jobs.read(job["id"], "stderr", 0, 4096)
            writer, reviewer = read_swarm(journal, jobs.workspace, job["swarm_batch"])["members"]
            assert writer["worktree"]["assignment"] == assignment and writer["state"] == "completed"
            assert writer["role"]["id"] == coder
            assert writer["result"]["required_edits"]["status"] == "passed"
            assert [edit["path"] for edit in writer["result"]["required_edits"]["edits"]] == ["source.txt"]
            assert "worktree" not in reviewer and reviewer["state"] == "completed"
            assert (checkout / "source.txt").read_text() == "after\n"

            first = jobs.review_completions(0, limit=1)
            assert first["has_more"]
            second = jobs.review_completions(first["next_after"], limit=1)
            rows = [*first["records"], *second["records"]]
            assert not second["has_more"]
            assert [(row["job_id"], row["batch_id"], row["member"], row["generation"], row["state"])
                    for row in sorted(rows, key=lambda row: row["member"])] == [
                (job["id"], job["swarm_batch"], 1, 1, "completed"),
                (job["id"], job["swarm_batch"], 2, 1, "completed"),
            ]
            history = jobs.review_history(limit=1)
            [latest] = history["records"]
            assert latest["sequence"] == second["next_after"]
            [earlier] = jobs.review_history(history["next_before"], limit=1)["records"]
            assert earlier["sequence"] == first["next_after"]
            assert earlier["receipt"] < latest["receipt"]
            for row in (earlier, latest):
                result = read_job_swarm_result(
                    journal, jobs, job["id"], row["member"], row["generation"], receipt=row["receipt"],
                )
                assert result["receipt"] == row["receipt"]
            notices = select_review_notices(
                SimpleNamespace(journal=journal, workspace=jobs.workspace, review_notice_cursor=0), jobs,
            )
            assert notices == {"after": 0, "records": rows}
            guidance = review_notice_guidance(rows, result_reader=True)
            assert "member 1, generation 1: completed" in guidance
            assert "Edited my checkout" not in guidance
            usage = read_conversation_swarm_usage(journal, jobs.workspace, "owner")
            batch_usage = read_swarm_usage(journal, jobs.workspace, job["swarm_batch"])
            assert usage["background_batches"] == usage["batches"] == 1
            for key in ("states", "usage_entries", "usage_samples", "input_tokens", "output_tokens"):
                assert usage[key] == batch_usage[key]
            assert usage["usage_entries"] == 4
            other = ProcessJobs(journal, origin, "other-conversation")
            assert other.review_completions(0)["records"] == [] and other.review_history()["records"] == []
            assert read_conversation_swarm_usage(journal, jobs.workspace, other.owner) is None

            (checkout / "source.txt").write_text("later owner edit\n")
            peer.send(b"/tasks\r")
            peer.terminal(b"Esc chat")
            peer.send(b"\r")
            peer.terminal(b"p edits")
            peer.send(b"\x1b[Bp")
            peer.terminal(b"Recorded file edits")
            peer.terminal(b"+after")
            requests = len(script.requests)
            peer.send(b"c")
            peer.terminal(b"differs from the settled worker")
            (checkout / "source.txt").write_text("after\n")
            peer.send(b"c")
            peer.terminal(b"a commits the listed files")
            assert replacement.git(checkout, "rev-parse", "HEAD") == parent
            (checkout / "source.txt").write_text("later owner edit\n")
            peer.send(b"a")
            peer.terminal(b"differs from the settled worker")
            assert replacement.git(checkout, "rev-parse", "HEAD") == parent
            (checkout / "source.txt").write_text("after\n")
            peer.send(b"a")
            peer.terminal(b"Committed ")
            head = replacement.git(checkout, "rev-parse", "HEAD")
            assert head != parent and replacement.git(checkout, "show", "HEAD:source.txt") == "after\n"
            assert replacement.git(origin, "rev-parse", "HEAD") == parent
            assert len(script.requests) == requests
            (checkout / "source.txt").write_text("later owner edit\n")
            peer.send(b"\x1b")
            peer.terminal(b"+after")
            peer.send(b"v")
            peer.terminal(b"Preset")
            peer.terminal(b"edit-review")
            peer.send(b"\r")
            peer.terminal(b"Recorded worker edit")
            sent = len(script.requests)
            peer.send(b"\x1b[B" * 5 + b"\r")
            peer.terminal(b"Start recorded vote")
            assert len(script.requests) == sent
            peer.send(b"\x1b[B\r")
            peer.terminal(b"Recommendation")
            peer.send(f'/swarm commit {job["swarm_batch"]} 1\r'.encode())
            peer.terminal("Commit all settled worker changes · committed".encode())
            if create_in_picker:
                provider_requests = len(script.requests)
                (checkout / "source.txt").write_text("after\n")
                peer.send(f"/worktree show {assignment}\r".encode())
                peer.terminal(b"Owned paths source.txt")
                peer.send(f"/worktree diff {assignment}\r".encode())
                peer.terminal(b"Worktree candidate")
                peer.terminal(b"+after")
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
                revisions = f"{assignment} {parent.strip()} {head.strip()}"
                check = shlex.join([sys.executable, "-c",
                                    "from pathlib import Path; assert Path('source.txt').read_text() == 'after\\n'"])
                peer.send(f"/worktree verify {revisions} -- {check}\r".encode())
                peer.terminal(b"Output")
                manager = Worktrees(journal, origin)
                [verification] = manager.show(assignment)["verifications"]
                assert verification["state"] == "passed" and verification["head"] == head.strip()
                peer.send(f"/worktree diff {assignment}\r".encode())
                peer.terminal(b"+after")
                peer.send(b"v")
                peer.terminal(b"edit-review")
                peer.send(b"\r")
                peer.terminal(b"Committed worktree diff and checks")
                peer.send(b"\x1b[B\x1b[B\r")
                peer.terminal(b"Start recorded vote")
                assert len(script.requests) == provider_requests
                refs = f"refs/wairu/worktrees/{assignment}/advice"
                assert not replacement.git(origin, "for-each-ref", "--format=%(refname)", refs)
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Recommendation")
                [worktree_council] = [row["id"] for row in journal.streams(jobs.workspace, "council")
                                      if any(event["kind"] == "council.opened"
                                             and event["body"].get("review_evidence", {}).get("assignment") == assignment
                                             for event in journal.replay(jobs.workspace, "council", row["id"]))]
                peer.send(f"/worktree review {revisions} approve --verification {verification['seq']} "
                          f"--council {worktree_council}\r".encode())
                peer.terminal("Prepare · /worktree prepare".encode())
                [review] = manager.show(assignment)["reviews"]
                peer.send(f"/worktree prepare {assignment} {review['seq']}\r".encode())
                peer.terminal(b"Prepared review #")
                [publication] = manager.show(assignment)["prepared"]
                assert publication["verifications"] == [verification["seq"]]
                assert publication["council"]["id"] == worktree_council
                assert replacement.git(origin, "rev-parse", publication["branch"]) == head
                assert replacement.git(origin, "rev-parse", "HEAD") == parent
                (origin / "baseline.txt").write_text("new target content\n")
                replacement.git(origin, "add", "baseline.txt")
                replacement.git(origin, "commit", "-qm", "advance target independently")
                onto = replacement.git(origin, "rev-parse", "HEAD").strip()
                peer.send(f"/worktree land {assignment} {review['seq']}\r".encode())
                peer.terminal(b"Target advanced")
                preview = subprocess.run([str(entry), "worktree", "rebase", assignment], cwd=origin, env=env,
                                         capture_output=True, check=True, timeout=20)
                offer = json.loads(preview.stdout)
                assert offer["state"] == "preview" and offer["proposal"]["onto"] == onto
                assert offer["proposal"]["writer"] == {"batch": job["swarm_batch"], "member": 1, "generation": 1}
                digest = offer["digest"]
                peer.send(f"/worktree rebase {assignment}\r".encode())
                peer.terminal(digest.encode())
                peer.send(f"/worktree rebase {assignment} --apply {digest}\r".encode())
                peer.terminal(b"Rebased assignment to")
                rebased = replacement.git(checkout, "rev-parse", "HEAD").strip()
                assert replacement.git(checkout, "rev-parse", "HEAD^").strip() == onto
                assert (checkout / "baseline.txt").read_text() == "new target content\n"
                peer.send(f"/worktree review {assignment} {onto} {rebased} approve "
                          f"--verification {verification['seq']}\r".encode())
                peer.terminal(b"Verification is stale")
                assert len(script.requests) == provider_requests + 2
                (checkout / "source.txt").write_text("later owner edit\n")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        diff = subprocess.run([str(entry), "--config", str(profile), "swarm", "diff", job["swarm_batch"], "1", "--json"],
                              capture_output=True, check=True, cwd=origin, env=env, timeout=20)
        selected = json.loads(diff.stdout)["selected"]
        assert selected["state"] == "applied" and "+after" in selected["reviewed_diff"]
        assert "later owner edit" not in selected["reviewed_diff"]
        receipt = json.loads(diff.stdout)["receipt"]
        committed = subprocess.run(
            [str(entry), "--config", str(profile), "swarm", "commit", job["swarm_batch"], "1", "--generation", "1",
             "--receipt", str(receipt), "--json"], capture_output=True, check=True, cwd=origin, env=env, timeout=20,
        )
        result = json.loads(committed.stdout)
        assert (result["state"], result["head"], result["source"]["receipt"]) == ("committed", head.strip(), receipt)
        from wairu.sessions.council_memo import read_council_memo

        memos = {row["id"]: read_council_memo(journal, jobs.workspace, row["id"])
                 for row in journal.streams(jobs.workspace, "council")}
        [recorded] = [identifier for identifier, value in memos.items() if "recorded_edit" in value]
        memo = memos[recorded]
        assert memo["recorded_edit"]["receipt"] == json.loads(diff.stdout)["receipt"]
        assert memo["recorded_edit"]["result_sequence"] == selected["result_sequence"]
        assert "recorded_edit" not in read_council_memo(journal, jobs.workspace, recorded, shareable=True)
        assert sum("Should we keep this recorded edit?" in str(row["body"]["messages"]) for row in script.requests) == 2

        if sys.platform.startswith("linux"):
            from tests.integration.test_companion_socket import local_host, ready_socket
            from tests.unit.test_avui_app import run_terminal_case
            from wairu.host.protocol import HostError
            from wairu.sessions.swarm_diff import SWARM_DIFF_READ

            observer = tmp_path / "observer-home"
            observer.mkdir()
            batch = job["swarm_batch"]

            async def verify_host(process, endpoint):
                async with ready_socket(process, endpoint, origin, request_timeout=10) as client:
                    assert SWARM_DIFF_READ in client.hello["capabilities"]
                    assert "swarm.stop" not in client.hello["capabilities"]
                    report = await client.read_swarm_diff(batch, 1, 1, receipt)
                    assert report["selected"] == selected
                    saved = await client.read_swarm_tool_receipt(
                        batch, selected["turn_id"], selected["result_sequence"], output=True,
                    )
                    assert saved["tool"] == "patch_file" and saved["state"] == "succeeded"
                    assert "later owner edit" not in saved["output"]["text"]
                    with pytest.raises(HostError, match="refused the requested operation"):
                        await client.read_swarm_diff(batch, 1, 1, receipt + 1)

            with TemporaryDirectory(prefix="wairu-sock-") as directory:
                endpoint = Path(directory) / "host.sock"
                with local_host(origin, Path(env["HOME"]), endpoint, "--read-only") as host:
                    asyncio.run(verify_host(host, endpoint))
                    command = [str(entry), "swarm", "attach", batch, "--socket", str(endpoint)]
                    run_terminal_case(command, {**env, "HOME": str(observer)}, [
                        (b"roster verified", b"\x1bOBo"),
                        (b"Edited my checkout.", b"p"),
                        (b"+after", b"\x1b"),
                        (b"Edited my checkout.", b"\x1b"),
                        (b"Ctrl+Q", b"p"),
                        (b"+after", b"\x1b"),
                        (b"Ctrl+Q", b"\x11"),
                    ], cwd=origin, dimensions=(24, 106), line_input=False)
            assert not (observer / ".local/share/wairu/journal").exists()

    assert (checkout / "source.txt").read_text() == "later owner edit\n"
    assert (origin / "source.txt").read_text() == "before\n" and not script.failures


@pytest.mark.parametrize("stalled", [False, True], ids=["completed", "stalled"])
def test_avui_launch_mixes_fresh_and_saved_reviewers_and_fences_stale_drafts(tmp_path, monkeypatch, stalled):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer
    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions.swarm_follow_up import saved_reviewer_page

    old_prompt, sibling_prompt = "Inspect original evidence", "Review the other path"
    new_prompt, follow_prompt = "Review the fresh file", "Recheck your saved finding"
    evidence, earlier = "ORIGINAL-EVIDENCE-51", "The saved reviewer found the evidence."
    detail = "The first read identified a durable owner receipt. " * 3
    conclusion = "Keep the existing replay guard."
    finding = f"{earlier}\n{detail}\n{conclusion}"
    (tmp_path / "evidence.txt").write_text(evidence + "\n")

    class MixedReview(Script):
        def answer(self, body):
            messages = body["messages"]
            prompt = messages[-1]["content"] or ""
            history = json.dumps(messages)
            if prompt.endswith(old_prompt):
                return "old-read", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}
            if prompt.endswith(sibling_prompt):
                return "Only the unrelated review. GOAL_COMPLETE"
            if prompt.endswith(new_prompt):
                assert evidence not in history and earlier not in history
                return "Fresh reviewer completed. GOAL_COMPLETE"
            if prompt.endswith(follow_prompt):
                assert any(finding in (row["content"] or "") for row in messages) and "Only the unrelated review" not in history
                feedback = replacement.native_feedback(messages, "old-read")
                assert len(feedback) == 2 and evidence in feedback[1][1]
                return "Continued reviewer completed. GOAL_COMPLETE"
            feedback = replacement.native_feedback(messages, "old-read")
            assert len(feedback) == 2 and evidence in feedback[1][1]
            if stalled:
                read_count = sum(row["role"] == "tool" for row in messages)
                if read_count < 3:
                    return f"repeat-{read_count}", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}
                assert read_count == 3 and not body.get("tools")
                assert prompt.startswith("Three consecutive tool rounds returned the same local evidence")
                return finding
            return finding + " GOAL_COMPLETE"

    script = MixedReview()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        prefix = ["--config", str(profile)]
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        command = [str(entry), *prefix, "run", "--engine", "lite", "--session", "owner", "--record-turns",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", replacement.MODEL]

        def settled(job):
            deadline = time.monotonic() + 30
            while asyncio.run(wait_for_swarm(journal, jobs, job["id"], [1, 2], 10, mode="all"))["timed_out"]:
                assert time.monotonic() < deadline, script.failures
            return read_swarm(journal, workspace, job["swarm_batch"])

        with Peer(command, env, tmp_path, 90, tmp_path / "mixed-review.log") as peer:
            peer.terminal(b"Enter sends")
            first = shlex.join(["--task", old_prompt, "--task", sibling_prompt])
            peer.send(f"/swarm launch {first}\r".encode())
            peer.terminal(b"Background swarm")
            [original] = jobs.list()
            reviewer = settled(original)["members"][0]
            assert reviewer["state"] == ("failed" if stalled else "completed")
            if stalled:
                assert reviewer["result"]["error"] == "repeated_unchanged_reads"
            source = reviewer["agent_id"]
            continuation = shlex.join(["--continue-worker", source, follow_prompt])
            unrelated_jobs = [uuid4().hex for _ in range(52)]
            with jobs._db(write=True) as db:
                db.executemany("""
                    INSERT INTO local_jobs(id,workspace,owner,argv,cwd,label,seconds,state,created)
                    VALUES (?,?,?,'[]',?,'Unrelated job',1,'exited',?)
                """, [(job, workspace, "owner", workspace, time.time()) for job in unrelated_jobs])
            assert {row["id"] for row in jobs.list()} <= set(unrelated_jobs)
            latest_page = saved_reviewer_page(jobs, limit=1)
            older_page = saved_reviewer_page(jobs, before=latest_page["next_before"], limit=1)
            assert latest_page["next_before"] is not None and older_page["next_before"] is None
            assert {row.pin["agent_id"] for row in latest_page["reviewers"] + older_page["reviewers"]} == {
                source, f"{original['swarm_batch']}/2",
            }
            with monkeypatch.context() as scope:
                scope.chdir(tmp_path)
                scope.setattr("wairu.sessions.journal.default_journal", lambda: journal)
                complete = REPLCommandHandler(SimpleNamespace(session_id="owner")).registry.complete
                [choice] = complete(f"/swarm follow {source}")
                assert choice[0] == f"/swarm follow {source}"
                assert old_prompt in choice[1] and evidence not in choice[1]
                launch_prefix = "/swarm launch --continue-worker "
                assert complete(launch_prefix + source + " ") == []
                second_prefix = f'{launch_prefix}{source} "Follow up" --continue-worker '
                assert [value for value, _ in complete(second_prefix + source[:-1])] == [second_prefix + source[:-1] + "2"]
                foreign = REPLCommandHandler(SimpleNamespace(session_id="another-conversation")).registry.complete
                assert not foreign(f"/swarm follow {source}")
            peer.send(b"/swarm follow\r")
            peer.terminal(b"Saved reviewers")
            peer.terminal(source.encode())

            peer.send(f"/swarm watch {original['swarm_batch']}\r".encode())
            peer.terminal(b"o Result")
            peer.send(b"\x1b[Bo")
            peer.terminal(earlier.encode())
            peer.terminal(b"f Follow up")
            peer.send(b"f")
            peer.terminal(b"Enter adds to batch")
            peer.send(b"\x1b")
            peer.terminal(b"f Follow up")
            peer.send(b"f")
            peer.terminal(b"Enter adds to batch")
            peer.send(f"{follow_prompt}\r".encode())
            peer.terminal(b"Continuing 1 saved")
            with jobs._db(write=True) as db:
                db.executemany("DELETE FROM local_jobs WHERE id=?", [(job,) for job in unrelated_jobs])
            peer.send(f"{new_prompt}\r".encode())
            peer.terminal(b"Follow-up queued")
            job = next(row for row in jobs.list() if row["id"] != original["id"])
            roster = settled(job)
            continued, fresh = roster["members"]
            assert continued["agent_id"] == source and fresh["agent_id"] != source
            assert "Continued reviewer completed" in continued["result"]["summary"]
            assert "Fresh reviewer completed" in fresh["result"]["summary"]
            [current] = saved_reviewer_page(jobs, limit=1, worker_prefix=source)["reviewers"]
            assert current.pin["agent_id"] == source and current.pin["source_id"] == continued["id"]
            [pin] = operator_manifest(journal, workspace, job["swarm_batch"])["operator_submission"]["source_pins"]
            assert pin["source_id"] == source
            with jobs.journal.transaction() as db:
                argv = json.loads(db.execute("SELECT argv FROM local_jobs WHERE id=?", (job["id"],)).fetchone()[0])
            request = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--request-id="))
            peer.send(b"f")
            peer.terminal(b"This result is no longer available for follow-up")
            peer.send(b"\x1b")
            peer.terminal(b"Esc chat")
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            inline = shlex.join(["--task", new_prompt, "--request-id", request])
            peer.send(f"/swarm launch {continuation} {inline}\r".encode())
            peer.terminal(b"is already admitted")

            peer.send(f"/swarm launch --draft {continuation}\r".encode())
            peer.terminal(b"Continuing 1 saved")
            args = [*prefix, "swarm", "follow", source, follow_prompt]
            code, expired, _, error = replacement.invoke(entry, args, env, tmp_path, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            peer.send(f"{new_prompt}\r".encode())
            peer.terminal(b"A reviewer advanced")
            assert {row["id"] for row in jobs.list()} == {job["id"], original["id"]}
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert not script.failures and len(script.requests) == 6 + 2 * stalled


@pytest.mark.parametrize("mode", ["manifest", "inline", "guided"])
def test_avui_background_swarm_transfers_no_parent_context_and_survives_quit(tmp_path, monkeypatch, mode):
    from wairu.plugins.builtin.jobs import ProcessJobsPlugin, job_wait_steering
    from wairu.sessions.tool_dispatch import execute_tool
    from wairu.sessions.turn_pausing import HeadlessPauseQueued

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    held, release = threading.Event(), threading.Event()
    parent_context = "Save this parent-only context for the next chat."
    operator_prompt = "Keep working independently in this conversation."
    fast_result = "Fast reviewer completed its assigned check."
    slow_result = "Slow reviewer completed its assigned check."
    follow_instruction = "Explain your earlier finding."
    follow_result = "Fast reviewer retained its earlier finding."
    independent_line = "The parent inspected this file while the slow reviewer was active."
    parent_wait = {}
    inline = mode != "manifest"

    class ParallelReviews(Script):
        def answer(self, body):
            messages = body["messages"]
            request = messages[-1]["content"]
            if request == parent_context:
                return "The parent context is saved."
            if isinstance(request, str) and request.endswith(operator_prompt):
                if not any(message["content"] == parent_context for message in messages):
                    raise ValueError("The parent lost its earlier chat context")
                assert f"Job {parent_wait['job']}, member 1, generation 1: completed" in request
                assert fast_result not in request
                return "own-work", "read_file_lines", {"path": "independent.txt", "offset": 1, "limit": 1}
            if len(feedback := replacement.native_feedback(messages, "review-ready")) == 2:
                report = json.loads(feedback[1][1])
                assert report["batch_id"] == parent_wait["batch"] and report["generation"] == 1
                assert report["job_state"] == "running" and report["batch_state"] == "open" and not report["timed_out"]
                slow, fast = report["members"]
                assert (slow["ordinal"], slow["state"]) == (2, "started") and "summary" not in slow
                assert (fast["ordinal"], fast["state"]) == (1, "completed") and fast_result in fast["summary"]
                assert slow_result not in feedback[1][1] and "transcript" not in feedback[1][1]
                return "The parent conversation is still responsive."
            if len(feedback := replacement.native_feedback(messages, "own-work")) == 2:
                assert independent_line in feedback[1][1]
                assert "wait_swarm" in {schema["function"]["name"] for schema in body["tools"]}
                return "review-ready", "wait_swarm", {"job_id": parent_wait["job"], "members": [2, 1]}
            if any(parent_context in (message["content"] or "") for message in messages):
                raise ValueError("A detached worker received the parent prompt")
            names = {schema["function"]["name"] for schema in body.get("tools", [])}
            if not names or names - {"list_dir", "grep", "glob", "read_file", "read_file_lines"}:
                raise ValueError("Detached workers require the scoped reader catalog")
            if isinstance(request, str) and request.endswith(follow_instruction):
                assert fast_result in json.dumps(messages) and slow_result not in json.dumps(messages)
                return follow_result + " GOAL_COMPLETE"
            if "slow-check" in request:
                def hold():
                    held.set()
                    if not release.wait(100):
                        raise ValueError("Slow fixture was never released")
                    return slow_result + " GOAL_COMPLETE"

                return hold
            assert "fast-check" in request
            return fast_result + " GOAL_COMPLETE"

    script = ParallelReviews()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as settings:
            settings.write("\n[wairu.plugins.jobs]\nenabled=true\n")
        (tmp_path / "independent.txt").write_text(independent_line + "\n")
        spec = {"description": "Independent fixture reviews", "prompt_template": "Inspect {{item}}.",
                "items": ["fast-check", "slow-check"], "model": f"deepseek:{replacement.MODEL}"}
        if inline:
            assignments = ("Inspect fast-check's parser.", "Inspect slow-check.")
            arguments = shlex.join(["--task", assignments[0], "--task", assignments[1]])
        else:
            manifest = tmp_path / "review items.json"
            manifest.write_text(json.dumps(spec))
            arguments = f"--manifest {shlex.quote(manifest.name)}"
        request = uuid4().hex
        workspace = str(tmp_path.resolve())
        batch = OperatorSubmission.bind(workspace, request, spec, None).batch
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner", "--record-turns"]
        launch = f"/swarm launch {arguments} --request-id {request}\r".encode()
        with Peer([*command, "--tui-backend", "avui"], env, tmp_path, 105, tmp_path / "launch.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send((parent_context + "\r").encode())
                peer.terminal(b"The parent context is saved.")
                peer.terminal(b"turn 1")
                if mode == "guided":
                    guided = f"/swarm launch --request-id {request}\r".encode()
                    peer.send(guided)
                    peer.terminal(b"Launch review swarm")
                    peer.send(b"\x1b[200~Repeated assignment.\n\nRepeated assignment.\x1b[201~\r")
                    peer.terminal(b"expanded worker prompts must be distinct")
                    peer.send(b"\x1b")
                    peer.terminal(b"The parent context is saved.")
                    assert jobs.list() == [] and len(script.requests) == 1
                    peer.send(guided)
                    peer.terminal(b"Launch review swarm")
                    peer.send(b"\x1b[200~" + "\n\n".join(assignments).encode() + b"\x1b[201~")
                    peer.terminal(assignments[1].encode())
                    peer.send(b"\r")
                else:
                    peer.send(launch)
                peer.terminal(f"Background swarm {batch}".encode())
                assert held.wait(15)
                deadline = time.monotonic() + 10
                while read_swarm(journal, workspace, batch)["members"][0]["state"] != "completed":
                    assert time.monotonic() < deadline
                    time.sleep(.025)
                peer.send(f"/swarm status {batch}\r".encode())
                peer.terminal(b"Member 1 \xc2\xb7 completed")
                peer.terminal(b"Member 2 \xc2\xb7 started")
                peer.send(f"/swarm result {batch} 1\r".encode())
                peer.terminal(fast_result.encode())
                peer.send(launch)
                peer.terminal(b"is already admitted")
                [job] = jobs.list()
                assert job["state"] == "running" and job["swarm_batch"] == batch
                parent_wait.update(job=job["id"], batch=batch)
                with pytest.raises(JobError, match="in this scope"):
                    asyncio.run(wait_for_swarm(journal, ProcessJobs(journal, workspace, "other"), job["id"], [1], 0))

                timed = asyncio.run(wait_for_swarm(journal, jobs, job["id"], [2, 1], 0, mode="all"))
                assert timed["timed_out"] and [member["state"] for member in timed["members"]] == ["started", "completed"]
                interrupted = asyncio.run(wait_for_swarm(
                    journal, jobs, job["id"], [2], 8, steering_pending=lambda: True,
                ))
                assert interrupted["interrupted"] == "steering" and not interrupted["timed_out"]

                def pause_checkpoint():
                    raise HeadlessPauseQueued("Pause requested for this wait")

                async def pause_swarm_wait():
                    plugin = ProcessJobsPlugin({"enabled": True})
                    await plugin.initialize()
                    plugin.journal, plugin.jobs = journal, jobs
                    wait_tool = next(tool for tool in plugin.get_tools() if tool.name == "wait_swarm")
                    token = job_wait_steering.set(pause_checkpoint)
                    try:
                        await execute_tool(wait_tool, {"job_id": job["id"], "members": [2]})
                    finally:
                        job_wait_steering.reset(token)

                with pytest.raises(HeadlessPauseQueued, match="Pause requested"):
                    asyncio.run(pause_swarm_wait())
                assert jobs.inspect(job["id"])["state"] == "running"
                stale = asyncio.run(wait_for_swarm(journal, jobs, job["id"], [1], 0, generation=2))
                assert stale["batch_state"] == "generation_changed" and stale["generation"] == 1 and not stale["members"]

                peer.send((operator_prompt + "\r").encode())
                answer = b"The parent conversation is still responsive."
                assert peer.terminal(answer, b"The request to the model failed") == answer, script.failures
                peer.terminal(b"turn 2")
                turn = journal.streams(workspace, "coding")[0]
                assert turn["parent"] == "owner"
                events = list(journal.replay(workspace, "coding", turn["id"]))
                [wait] = [event for event in events if event["kind"] == "effect.started"
                          and event["body"]["call_id"] == "review-ready"]
                assert isinstance(wait["body"]["proof"]["job_wait_until"], float)
                if inline:
                    worker = f"{batch}/1"
                    stale = {}
                    tasks = ConversationTasks(journal, tmp_path, "owner", "provider-session", config_path=profile)
                    [task] = tasks.rows()
                    assert (task["kind"], task["id"], task["job_id"]) == ("swarm", batch, job["id"])
                    address = tasks.swarm(batch)["follow_targets"][worker]
                    stranger = ConversationTasks(journal, tmp_path, "other", operator_parent(workspace))
                    assert not stranger.rows()
                    with pytest.raises(ValueError, match="this conversation"):
                        stranger.swarm(batch)

                    def capture_job(store, argv, **options):
                        stale.update(argv=argv, options=options)
                        return {"job_id": options["job_id"]}

                    with monkeypatch.context() as mock:
                        mock.chdir(tmp_path)
                        mock.setenv("HOME", env["HOME"])
                        credential_session = _session_only_reviewer(mock, profile, journal, base)
                        guarded_tasks = ConversationTasks.for_session(credential_session)
                        with pytest.raises(ValueError, match="/auth save deepseek"):
                            guarded_tasks.follow_worker(address, uuid4().hex, follow_instruction)
                        with pytest.raises(ValueError, match="/auth save deepseek"):
                            asyncio.run(operator_swarm_command(credential_session, "follow", f"{worker} 'Follow up'"))
                        assert len(jobs.list()) == 1
                        mock.setattr(ProcessJobs, "start", capture_job)
                        follow_operator_swarm(f"{worker} 'Obsolete follow-up'", owner="owner", config_path=profile)

                    peer.send(b"/tasks\r")
                    peer.terminal(b"Esc chat")
                    peer.send(b"\r")
                    peer.terminal(b"f follow up")
                    peer.send(b"\x1b[Bf")
                    peer.terminal(b"Follow up with reviewer")
                    peer.terminal(fast_result.encode())
                    peer.send((follow_instruction + "\r").encode())
                    peer.terminal(b"Follow-up queued")
                    follow_job = next(row for row in jobs.list() if row["id"] != job["id"])
                    follow_batch = follow_job["swarm_batch"]
                    deadline = time.monotonic() + 15
                    while jobs.inspect(follow_job["id"])["state"] in {"queued", "running"}:
                        assert time.monotonic() < deadline, script.failures
                        time.sleep(.025)
                    saved = read_swarm(journal, workspace, follow_batch)["members"][0]
                    assert saved["agent_id"] == worker and saved["result"]["summary"] == follow_result
                    opening = operator_manifest(journal, workspace, follow_batch)
                    [pin] = opening["operator_submission"]["source_pins"]
                    assert pin["source_id"] == worker and pin["generation"] == 1
                    with pytest.raises(ValueError, match="reviewer advanced"):
                        tasks.follow_worker(address, uuid4().hex, "Stale selection")

                    peer.send(b"\x1b")
                    peer.terminal(b"Esc chat")
                    peer.send(b"\x1b")
                    peer.terminal(b"turn 2")
                    with jobs.journal.transaction() as db:
                        argv = json.loads(db.execute("SELECT argv FROM local_jobs WHERE id=?", (follow_job["id"],)).fetchone()[0])
                    follow_request = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--request-id="))
                    with monkeypatch.context() as mock:
                        mock.chdir(tmp_path)
                        mock.setenv("HOME", env["HOME"])
                        credential_session = _session_only_reviewer(mock, profile, journal, base)
                        report = asyncio.run(operator_swarm_command(
                            credential_session, "follow", f"{worker} {shlex.quote(follow_instruction)} --request-id {follow_request}",
                        ))
                        assert "is already admitted" in report and len(jobs.list()) == 2
                    command_text = f'/swarm follow {worker} "{follow_instruction}" --request-id {follow_request}\r'
                    peer.send(command_text.encode())
                    peer.terminal(b"is already admitted")

                    with monkeypatch.context() as mock:
                        mock.setattr("wairu.sessions.process_jobs.subprocess.Popen",
                                     lambda *_a, **_kw: SimpleNamespace(wait=lambda: None))
                        jobs.start(stale["argv"], **stale["options"])
                    old_job = stale["options"]["job_id"]
                    assert jobs.begin(old_job) is not None
                    result = subprocess.run(stale["argv"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
                    assert result.returncode == 2 and "differ from the original launch" in " ".join(result.stderr.split())
                    jobs.finish(old_job, "exited", returncode=result.returncode)
                    assert operator_manifest(journal, workspace, stale["options"]["swarm_review"]["batch"]) is None
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                assert jobs.inspect(job["id"])["state"] == "running"
            finally:
                release.set()

        deadline = time.monotonic() + 20
        while (finished := jobs.inspect(job["id"]))["state"] in {"queued", "running"}:
            assert time.monotonic() < deadline
            time.sleep(.025)
        assert finished["state"] == "exited" and finished["returncode"] == 0
        result = asyncio.run(wait_for_swarm(journal, jobs, job["id"], [1, 2], 0, mode="all"))
        assert not result["timed_out"] and slow_result in result["members"][1]["summary"]

        with Peer([*command, "--no-tui"], env, tmp_path, 30, tmp_path / "reopen.log") as peer:
            peer.terminal(b"wairu [")
            peer.send(b"/status\r")
            peer.terminal(b"Last recorded provider attempt")
            peer.terminal(f"deepseek:{replacement.MODEL} \u00b7 returned".encode())
            peer.terminal(b"wairu [")
            peer.send(b"/usage session\r")
            peer.terminal((b"2 batches (2 background)" if inline else b"1 batch (1 background)"))
            peer.terminal(b"60 in / 15 out" if inline else b"40 in / 10 out")
            peer.terminal(b"3 provider-reported" if inline else b"2 provider-reported")
            peer.terminal(b"wairu [")
            peer.send(b"/usage last\r")
            peer.terminal(b"Last recorded turn")
            peer.terminal(turn["id"].encode())
            peer.terminal(b"3 records")
            peer.terminal(b"60 / 15 tokens")
            peer.terminal(b"wairu [")
            peer.send(f"/swarm result {batch} 2 --generation 1\r".encode())
            peer.terminal(slow_result.encode())
            peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == (7 if inline else 6) and not script.failures


@pytest.mark.parametrize("mode", ["explicit", "saved", "preset"])
def test_avui_guided_swarm_picks_each_workers_route_and_role_in_the_draft(tmp_path, monkeypatch, mode):
    from wairu.sessions.swarm_roles import WORKTREE_ROLE, worker_catalog

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    roles = [role["id"] for role in worker_catalog(None) if role["output"] != WORKTREE_ROLE]
    role_position = roles.index(ROLE) + 2  # The picker starts with Use launch role and No role.

    class Review(Script):
        def __init__(self, assignment):
            super().__init__()
            self.assignment = assignment

        def answer(self, body):
            assert self.assignment in body["messages"][-1]["content"]
            return "Verified the assigned source. GOAL_COMPLETE"

    primary, alternative = Review("Check the parser"), Review("Check the serializer")
    with replacement.serve(primary) as base, replacement.serve(alternative) as alternate_base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as settings:
            settings.write(
                '\n[providers.review-backend]\ntype="deepseek"\n'
                f'base_url="{alternate_base}/v1"\napi_key="{replacement.KEY}"\n'
                f'default_model="{replacement.MODEL}"\nthinking="disabled"\n'
            )
            if mode == "preset":
                settings.write(
                    '\n[wairu.swarm.presets.audit]\ndefault="plain"\n'
                    '[wairu.swarm.presets.audit.workers.plain]\n'
                    f'route="review-backend/{replacement.MODEL}"\n'
                    '[wairu.swarm.presets.audit.workers.regression]\n'
                    f'route="deepseek/{replacement.MODEL}"\nrole="{ROLE}"\n'
                )
        if mode == "saved":
            pytest.importorskip("semantiscan.indexing.passages")
            source = tmp_path / "indexed"
            source.mkdir()
            sample = source / "parser.py"
            build = [str(entry), "--config", str(profile), "index", "build", "indexed",
                     "--keyword-only", "--foreground", "--collection", "review"]
            sample.write_text("def parse(source): return source\n")
            old = subprocess.run(build, env=env, cwd=tmp_path, capture_output=True, timeout=25, check=True)
            retained = json.loads(old.stdout)["generation"]
            sample.write_text(sample.read_text() + "\nVALUE = 1\n")
            current = subprocess.run(build, env=env, cwd=tmp_path, capture_output=True, timeout=25, check=True)
            assert json.loads(current.stdout)["generation"] != retained
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, tmp_path, "owner")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner",
                   "--provider", "deepseek", "--model", replacement.MODEL, "--tui-backend", "avui"]
        with Peer(command, env, tmp_path, 100, tmp_path / "guided-workers.log") as peer:
            peer.terminal(b"Enter sends")
            if mode == "saved":
                for name, provider, effort in (("parser", "deepseek", "max"), ("shared", "review-backend", "high")):
                    peer.send(f"/model {provider}:deepseek-v4-flash --effort {effort}\r".encode())
                    peer.terminal(b"Route selected")
                    peer.send(f"/model save {name}\r".encode())
                    peer.terminal(f"Saved route {name}".encode())
                peer.send(f"/model deepseek:{replacement.MODEL} --effort default\r".encode())
                peer.terminal(b"Route selected")
            options = f" --model review-backend:{replacement.MODEL}" if mode == "preset" else ""
            peer.send(f"/swarm launch{options}\r".encode())
            peer.terminal(b"Launch review swarm")
            peer.send(b"\x1b[200~Check the parser\n\nCheck the serializer\x1b[201~")
            peer.terminal(b"Check the serializer")
            if mode == "explicit":
                peer.send(b"\x1bOR")  # F3
                peer.terminal(b"Choose a worker provider")
                peer.send(b"review-backend")
                peer.terminal(b"1 matching provider")
                peer.send(b"\r")
                peer.terminal(b"model on review-backend")
                peer.send(b"\r")
                chosen = f"Models \u00b7 review-backend:{replacement.MODEL}".encode()
                if peer.terminal(b"Choose effort", chosen) == b"Choose effort":
                    peer.send(b"\r")
                    peer.terminal(chosen)
            if mode == "saved":
                peer.send(b"\x1b[23~")  # F11
                peer.terminal(b"Choose a keyword index for this swarm")
                peer.terminal(f"review@{retained[:12]} · retained · indexed".encode())
                peer.send(b"\x1b[B\x1b[B\r")
                peer.terminal(f"Index review@{retained}".encode())
                peer.send(b"\x1bOR")
                peer.terminal(b"Saved routes")
                peer.send(b"saved")
                peer.terminal(b"1 matching route")
                peer.send(b"\r")
                peer.terminal(b"shared")
                peer.send(b"\x1b[B\r")
                peer.terminal(b"review-backend:deepseek-v4-flash?effort=high")
            if mode == "preset":
                peer.send(b"\x1b[17~")  # F6
                peer.terminal(b"Choose a worker preset")
                peer.terminal(b"audit")
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Worker preset audit")
                peer.send(b"\x1b[17~")
                peer.terminal(b"Choose a worker preset")
                peer.send(b"\x1b[A\r")
                peer.terminal(f"Models \u00b7 review-backend:{replacement.MODEL}".encode())
                peer.send(b"\x1b[17~")
                peer.terminal(b"Choose a worker preset")
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Worker preset audit")
            peer.send(b"\x1bOQ")  # F2
            peer.terminal(b"Review swarm workers")
            peer.send(b"\r")
            if mode == "preset":
                peer.terminal(b"Choose profile for worker 1")
                peer.send(b"\x1b[B\r")
            else:
                peer.terminal(b"Choose a worker provider")
                if mode == "saved":
                    peer.send(b"saved")
                    peer.terminal(b"1 matching route")
                    peer.send(b"\r")
                    peer.terminal(b"parser")
                    peer.send(b"\r")
                    peer.terminal(b"deepseek:deepseek-v4-flash?effort=max")
                else:
                    peer.send(b"\r")
                    peer.terminal(b"model on deepseek")
                    peer.send(b"\r")
                    chosen = f"1 \u00b7 deepseek:{replacement.MODEL}".encode()
                    if peer.terminal(b"Choose effort", chosen) == b"Choose effort":
                        peer.send(b"\r")
                        peer.terminal(chosen)
                peer.send(b"\x1bOR")  # F3
                peer.terminal(b"Choose role for worker 1")
                peer.send(b"\x1b[B" * role_position + b"\r")
            peer.terminal(b"Review swarm workers")
            peer.send(b"\x1b")
            peer.terminal(b"1 with worker choices")
            assert not jobs.list() and not primary.requests and not alternative.requests
            if mode == "saved":
                original = profile.read_text()
                profile.write_text(original.replace(f"{alternate_base}/v1", f"{alternate_base}/changed/v1"))
                peer.send(b"\r")
                peer.terminal(b"Saved route for review-backend has a different provider configuration")
                assert not jobs.list() and not primary.requests and not alternative.requests
                profile.write_text(original)
            if mode == "preset":
                updated_role = "wairu/subagents/roles/recovery"
                profile.write_text(profile.read_text().replace(f'role="{ROLE}"', f'role="{updated_role}"'))
                peer.send(b"\r")
                peer.terminal(b"Swarm preset changed since inspection")
                assert not jobs.list() and not primary.requests and not alternative.requests
                peer.send(b"\x1b[15~")  # F5
                peer.terminal(b"Preset reloaded")
                peer.send(b"\x1bOQ")  # F2
                peer.terminal(updated_role.encode())
                peer.send(b"\x1b")
                peer.terminal(b"Launch review swarm")
            peer.send(b"\r")
            peer.terminal(b"Background swarm")
            [job] = jobs.list()
            deadline = time.monotonic() + 30
            while (finished := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < deadline
                time.sleep(.025)
            assert finished["returncode"] == 0, jobs.read(job["id"], "stderr", 0, 4096)
            roster = read_swarm(journal, jobs.workspace, job["swarm_batch"])
            first, second = roster["members"]
            assert first["requested_route"]["instance"] == "deepseek"
            assert second["requested_route"]["instance"] == "review-backend"
            assert first["role"]["id"] == ("wairu/subagents/roles/recovery" if mode == "preset" else ROLE)
            assert len(first["role"]["sha256"]) == 64 and "role" not in second
            assert all(member["state"] == "completed" for member in roster["members"])
            if mode == "saved":
                assert roster["code_index_grant"] == {"collection": "review", "generation": retained,
                                                       "source_root": "indexed"}
                for fixture, effort in ((primary, "max"), (alternative, "high")):
                    [request] = fixture.requests
                    assert request["body"]["model"] == "deepseek-v4-flash"
                    assert request["body"]["reasoning_effort"] == effort
                    assert "search_review_index" in {tool["function"]["name"] for tool in request["body"]["tools"]}
                peer.send(b"/model show\r")
                peer.terminal(b"Current route")
                peer.terminal(f"deepseek:{replacement.MODEL}".encode())
                follow = f'/swarm launch --draft --continue-worker {first["agent_id"]} "Recheck the parser"'
                peer.send(follow.encode() + b"\r")
                peer.terminal(f"Index review@{retained} · inherited".encode())
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
            if mode == "preset":
                assert first["role"]["id"] == updated_role
                opening = operator_manifest(journal, jobs.workspace, job["swarm_batch"])
                assert opening["member_profiles"] == ["regression", "plain"]
                preset = opening["worker_preset"]
                with jobs.journal.transaction() as db:
                    (encoded,) = db.execute("SELECT swarm_input FROM local_jobs WHERE id=?", (job["id"],)).fetchone()
                submitted = json.loads(encoded)
                assert submitted["preset"] == f"audit@{preset['sha256']}"
                assert submitted["member_workers"] == ["regression", "plain"]
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(primary.requests) == len(alternative.requests) == 1
    assert not primary.failures and not alternative.failures


@pytest.mark.parametrize("backend", ["avui", "classic"])
def test_background_launch_inherits_the_active_swarm_budget_before_dispatch(tmp_path, monkeypatch, backend):
    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.spending import BudgetLedger

    class Reviews(Script):
        def answer(self, body):
            assert body.get("max_tokens") == 25
            assert "Funded review" in body["messages"][-1]["content"]
            return "Reviewed the funded assignment. GOAL_COMPLETE"

    with replacement.serve(script := Reviews()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        with (tmp_path / "wairu.toml").open("a") as profile:
            profile.write(f'\n[routing.pools.review]\ntargets=["deepseek:{replacement.MODEL}"]\nstrategy="priority"\n')
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        ledger = BudgetLedger(journal, workspace)
        limited, funded = ledger.create(1, 25), ledger.create(10_000_000_000, 25)
        other = BudgetLedger(journal, str(tmp_path.parent)).create(500, 25)
        listing = subprocess.check_output([str(entry), "budget", "list"], cwd=workspace, env=env, timeout=20)
        assert [row["budget_id"] for row in json.loads(listing)] == [funded, limited]
        assert other.encode() not in listing
        jobs = ProcessJobs(journal, workspace, "owner")
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--session", "owner"]
        command.extend(["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"])
        ready = b"Enter sends" if backend == "avui" else b"wairu ["

        def result(request, *, exit_code=0):
            batch = OperatorSubmission.bind(workspace, request, {}, None).batch
            deadline = time.monotonic() + 35
            while True:
                job = next((row for row in jobs.list() if row.get("swarm_batch") == batch), None)
                if job and job["state"] not in ACTIVE_JOB_STATES:
                    assert job["returncode"] == exit_code, jobs.read(job["id"], "stderr", 0, 4096)
                    return read_swarm(journal, workspace, batch)
                assert time.monotonic() < deadline, job
                time.sleep(0.025)

        with Peer(command, env, tmp_path, 120, tmp_path / "budget-terminal.log", screen=backend == "avui") as peer:
            peer.terminal(ready)
            peer.send(f"/swarm on --budget {limited}\r".encode())
            peer.terminal(b"Worker spending is charged to budget")
            if backend == "classic":
                peer.terminal(ready)
            peer.send(b"/status\r")
            peer.terminal(b"Background swarm budget")
            if backend == "classic":
                peer.terminal(ready)

            request = uuid4().hex
            if backend == "avui":
                peer.send(f"/swarm launch --request-id {request}\r".encode())
                peer.visible("Launch review swarm", f"Workspace budget {limited}")
                peer.send(b"\x1b[200~Unfunded review A\n\nUnfunded review B\x1b[201~\r")
                batch = OperatorSubmission.bind(workspace, request, {}, None).batch
                peer.visible("Background swarm ", batch)
            else:
                peer.send(f'/swarm launch --task "Unfunded review A" --task "Unfunded review B" --request-id {request}\r'.encode())
                peer.terminal(b"Background swarm ")
            denied = result(request, exit_code=1)
            assert denied["budget_id"] == limited and denied["state"] == "partial"
            assert [row["state"] for row in denied["members"]] == ["failed", "failed"]
            assert all(row["result"]["error"].startswith("budget_denied:") for row in denied["members"])
            assert not script.requests and ledger.status(limited)["available"] == 1
            if backend == "classic":
                peer.terminal(ready)

            request = uuid4().hex
            if backend == "avui":
                peer.send(f"/swarm launch --request-id {request}\r".encode())
                peer.visible("Launch review swarm", f"Workspace budget {limited}", "0 assignments")
                peer.send(b"\x1b[200~Funded review A\n\nFunded review B\x1b[201~")
                peer.visible("Funded review B")
                peer.send(b"\x1b[18~")  # F7
                peer.visible("Choose a workspace budget", f"{funded} · $10 available of $10")
                peer.send(b"\x1b[B\r")
                peer.visible(f"Workspace budget {funded}")
                peer.send(b"\x1bOR")  # F3
                peer.visible("Choose a worker provider")
                peer.send(b"pool:review")
                peer.visible("pool:review · guarded provider pool")
                peer.send(b"\r")
                peer.visible("$10 available", "Use pool:review")
                assert not script.requests
                peer.send(b"\r")
                peer.visible("Models · pool:review")
                peer.send(b"\r")
            else:
                peer.send((f'/swarm launch --task "Funded review A" --task "Funded review B" '
                           f'--budget {funded} --request-id {request}\r').encode())
            completed = result(request)
            assert completed["budget_id"] == funded and completed["state"] == "completed"
            if backend == "avui":
                assert all(member["requested_route"]["grant"] == "pool:review" for member in completed["members"])
            assert len(script.requests) == 2 and not script.failures
            assert ledger.status(funded)["settled"] > 0 and ledger.status(funded)["held"] == 0
            assert ledger.status(limited)["available"] == 1
            if backend == "classic":
                peer.terminal(ready)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0


@pytest.mark.parametrize("drift", [None, "destination", "order", "policy", "tariff"],
                         ids=["completed", "destination-changed", "fallback-reordered", "policy-changed", "tariff-changed"])
def test_avui_launches_a_reviewed_pool_without_a_chat_model(tmp_path, monkeypatch, drift):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.spending import BudgetLedger

    class Review(Script):
        def answer(self, body):
            assert "Review the parser" in body["messages"][-1]["content"]
            return "Reviewed the parser. GOAL_COMPLETE"

    with replacement.serve(script := Review()) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env["TERM"] = "xterm-256color"
        profile = tmp_path / "wairu.toml"
        cards = tmp_path / "cards"
        cards.mkdir()
        card = cards / "deepseek.json"

        def write_tariff(output_price):
            card.write_text(json.dumps({
                "provider": "deepseek", "model_id": replacement.MODEL, "model_type": "chat",
                "context": {"max_input_tokens": 16384, "max_output_tokens": 2048},
                "pricing": {"per_million_tokens": {"input": 1, "output": output_price}},
            }))

        write_tariff(1)
        targets = [f"deepseek:{replacement.MODEL}", f"deepseek:{replacement.MODEL}#second"]
        baseline = profile.read_text().replace('default_provider="deepseek"', 'default_provider="offline-startup"')
        profile.write_text(baseline + (
            f'\n[providers.second]\ntype="deepseek"\napi_key="{replacement.KEY}"\nbase_url="{endpoint}/second/v1"\n'
            f'default_model="{replacement.MODEL}"\nthinking="disabled"\n'
            f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
            f'[routing.pools.review]\nstrategy="priority"\ntargets={json.dumps(targets)}\n'
        ))
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, workspace)
        budget = ledger.create(1_000_000_000, 200)
        jobs = ProcessJobs(journal, workspace, "owner")
        request = uuid4().hex
        batch = OperatorSubmission.bind(workspace, request, {}, None).batch
        command = [sys.executable, "-B", "-c", "from wairu.cli.main import main; main()", "--config", str(profile),
                   "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"]

        with Peer(command, env, tmp_path, 105, tmp_path / "pool-launch-terminal.log", screen=True) as peer:
            peer.visible("No active model.")
            peer.send(f"/swarm launch --draft --budget {budget} --request-id {request}\r".encode())
            peer.visible("Launch review swarm", f"Workspace budget {budget}")
            peer.send(b"Review the parser.")
            if drift == "policy":
                peer.send(b"\x1bOQ")  # F2
                peer.visible("Review swarm workers", "Choose model")
                peer.send(b"\r")
            else:
                peer.send(b"\x1bOR")  # F3
            peer.visible("Choose a worker provider")
            peer.send(b"pool:review")
            assert peer.terminal(b"pool:review \xc2\xb7 guarded provider pool", b"0 matching providers").startswith(b"pool:review")
            peer.send(b"\r")
            peer.visible("Use pool:review", "$1 available")
            assert not script.requests and not jobs.list() and not ledger.status(budget, attempts=True)["attempts"]
            peer.send(b"\r")
            if drift == "policy":
                peer.visible("Review swarm workers", "pool:review · Read-only")
                peer.send(b"\x1b")
                peer.visible("Launch review swarm")
            else:
                peer.visible("Models · pool:review")
            if drift == "destination":
                profile.write_text(profile.read_text().replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
            elif drift == "order":
                profile.write_text(profile.read_text().replace(json.dumps(targets), json.dumps(targets[::-1])))
            elif drift == "policy":
                profile.write_text(profile.read_text() + "max_attempts=1\n")
            elif drift == "tariff":
                write_tariff(2)
            peer.send(b"\r")
            peer.visible("Background swarm", batch)
            deadline = time.monotonic() + 65
            while True:
                job = next((row for row in jobs.list() if row.get("swarm_batch") == batch), None)
                if job and job["state"] not in ACTIVE_JOB_STATES:
                    break
                assert time.monotonic() < deadline, job
                time.sleep(.1)
            peer.send(f"/swarm status {batch}\r".encode())
            if drift:
                peer.visible("Swarm launch stopped", "exit 2", f"/jobs read {job['id']} stderr")
                if drift == "policy":
                    peer.send(f"/jobs read {job['id']} stderr\r".encode())
                    peer.visible("stderr bytes", "A reviewed pool changed")
            else:
                peer.visible("Member 1 · completed · pool:review")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        balance = ledger.status(budget, attempts=True)
        if drift:
            assert job["returncode"] != 0
            _, stderr = jobs.read(job["id"], "stderr", 0, 4096)
            expected = b"saved worker destination changed" if drift == "destination" else b"reviewed pool changed"
            assert expected in stderr
            assert not script.requests and not balance["attempts"]
            assert not journal.streams(workspace, "swarm")
        else:
            assert job["returncode"] == 0, jobs.read(job["id"], "stderr", 0, 4096)
            [member] = read_swarm(journal, workspace, batch)["members"]
            assert member["state"] == "completed" and member["requested_route"]["grant"] == "pool:review"
            assert len(script.requests) == 1 and not script.failures
            [settled] = balance["attempts"]
            assert settled["state"] == "settled" and settled["quote"]["configured_instance"] == "deepseek"
            assert balance["held"] == 0


@pytest.mark.parametrize("changed", [False, True], ids=["original-manifest", "changed-manifest"])
def test_avui_relaunches_an_unstarted_background_swarm_after_host_exit(tmp_path, monkeypatch, changed):
    pytest.importorskip("avui")
    wairu = Path(sys.executable).with_name("wairu")
    if not wairu.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.spending import BudgetLedger

    class Review(Script):
        def answer(self, body):
            assert "Review the parser" in body["messages"][-1]["content"]
            return "Parser reviewed. GOAL_COMPLETE"

    with replacement.serve(script := Review()) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env["TERM"] = "xterm-256color"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace('default_provider="deepseek"', 'default_provider="offline-startup"'))
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, workspace)
        budget = ledger.create(1_000_000_000, 200)
        jobs = ProcessJobs(journal, workspace, "owner")
        manifest = tmp_path / "review.json"
        spec = {"description": "Saved review", "prompt_template": "{{item}}", "items": ["Review the parser."],
                "model": f"deepseek/{replacement.MODEL}"}
        manifest.write_text(json.dumps(spec))
        request = uuid4().hex
        batch = OperatorSubmission.bind(workspace, request, spec, budget).batch

        # Cut the submitting process after its job commit and before supervisor spawn.
        interrupted = """
import os
import sys
from pathlib import Path
from wairu.repl.swarm_launch import launch_operator_swarm
from wairu.sessions.process_jobs import ProcessJobs
ProcessJobs._launch_supervisor = lambda *args, **kwargs: os._exit(91)
launch_operator_swarm(sys.argv[2], owner="owner", config_path=Path(sys.argv[1]), inherited_budget=None)
"""
        launch_args = f"--manifest review.json --request-id {request} --budget {budget}"
        cut = subprocess.run([sys.executable, "-B", "-c", interrupted, str(profile), launch_args],
                             cwd=tmp_path, env=env, capture_output=True, timeout=45)
        assert cut.returncode == 91, cut.stderr.decode()
        [original] = jobs.list()
        assert original["swarm_batch"] == batch and original["started"] is None
        assert not script.requests and not journal.streams(workspace, "swarm")
        with jobs.journal.transaction(write=True) as db:
            db.execute("UPDATE local_jobs SET launch_retry_at=launch_retry_at-? WHERE id=?", (2 * START_GRACE, original["id"]))
        if changed:
            manifest.write_text(json.dumps({**spec, "items": ["Review the network client."]}))

        command = [str(wairu), "--config", str(profile), "run", "--engine", "lite",
                   "--tui-backend", "avui", "--session", "owner"]
        with Peer(command, env, tmp_path, 90, tmp_path / "relaunch-terminal.log", screen=True) as peer:
            peer.visible("No active model.")
            peer.send(f"/swarm status {batch}\r".encode())
            peer.visible("Swarm launch never started", f"/swarm relaunch {batch}")
            peer.send(f"/swarm relaunch {batch}\r".encode())
            peer.visible("Relaunched background swarm", original["id"])
            deadline = time.monotonic() + 45
            while (job := jobs.inspect(original["id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < deadline, job
                time.sleep(.1)
            peer.send(f"/swarm status {batch}\r".encode())
            if changed:
                peer.visible("Swarm launch stopped", "exit 2")
            else:
                peer.visible("Member 1 · completed")
                peer.send(f"/swarm relaunch {batch}\r".encode())
                peer.visible("already has a roster")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert len(jobs.list()) == 1
        balance = ledger.status(budget, attempts=True)
        if changed:
            assert job["returncode"] == 2
            assert b"manifest changed after launch" in jobs.read(job["id"], "stderr", 0, 4096)[1]
            assert not journal.streams(workspace, "swarm") and not balance["attempts"] and not script.requests
        else:
            assert job["returncode"] == 0
            roster = read_swarm(journal, workspace, batch)
            assert roster["budget_id"] == budget and roster["state"] == "completed"
            assert len(script.requests) == 1 and not script.failures
            [settled] = balance["attempts"]
            assert settled["state"] == "settled" and balance["held"] == 0


@pytest.mark.parametrize(("backend", "retry_fails"),
                         [("avui", False), ("classic", False), ("avui", True), ("roster", False)],
                         ids=["avui", "classic", "avui-rejected", "avui-roster"])
def test_only_the_reviewed_background_worker_retries_after_an_interruption(tmp_path, monkeypatch, backend, retry_fails):
    use_avui = backend != "classic"
    if use_avui:
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = str(tmp_path.resolve())
    (tmp_path / "alpha.txt").write_text("Alpha source\n")
    (tmp_path / "beta.txt").write_text("Beta source\n")
    manifest = tmp_path / "reviews.json"
    manifest.write_text(json.dumps({
        "description": "Background recovery", "prompt_template": "Inspect {{item}} for review.",
        "items": ["alpha.txt", "beta.txt", "gamma.txt"],
        "member_models": [f"deepseek/{replacement.MODEL}", f"review-plain/{replacement.MODEL}", f"deepseek/{replacement.MODEL}"],
        "member_roles": [ROLE, None, None],
    }))
    retry_started, release_retry = threading.Event(), threading.Event()

    class BackgroundReviews(DirectReviews):
        def answer(self, body):
            assignment = next(row["content"] for row in body["messages"] if row["role"] == "user")
            refusal = replacement.HttpFailure(400, {"message": "Fixture review rejected", "type": "invalid_request_error"})
            if "Inspect gamma.txt for review." in assignment:
                return refusal
            answer = super().answer(body)
            if answer != "Verified beta.txt. GOAL_COMPLETE":
                return answer

            def hold_retry():
                retry_started.set()
                if not release_retry.wait(40):
                    raise ValueError("The fixture retry did not outlive the terminal")
                return refusal if retry_fails else answer

            return hold_retry

    script = BackgroundReviews(named=True)

    def wait_until(read, seconds=25):
        deadline = time.monotonic() + seconds
        while not (result := read()):
            assert time.monotonic() < deadline, script.failures
            time.sleep(.025)
        return result

    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write(f'\n[providers.review-plain]\ntype="deepseek"\napi_key="{replacement.KEY}"\n'
                         f'base_url="{base}/plain/v1"\ndefault_model="{replacement.MODEL}"\nthinking="disabled"\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        owner, other = (ConversationTasks(journal, tmp_path, name, name, config_path=profile)
                        for name in ("owner", "other"))
        jobs = owner.jobs
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner", "--record-turns"]
        command.extend(["--tui-backend", "avui"] if use_avui else ["--no-tui"])
        ready = b"Enter sends" if use_avui else b"wairu ["
        with Peer(command, env, tmp_path, 90, tmp_path / "retry.log") as peer:
            try:
                peer.terminal(ready)
                peer.send(b"/swarm launch --manifest reviews.json\r")
                peer.terminal(b"Background swarm")
                assert script.held.wait(20), script.failures
                [launch] = jobs.list()
                batch = launch["swarm_batch"]
                wait_until(lambda: read_swarm(journal, workspace, batch)["members"][0]["state"] == "completed")
                wait_until(lambda: read_swarm(journal, workspace, batch)["members"][2]["state"] == "failed")
                jobs.stop(launch["id"])
                wait_until(lambda: jobs.inspect(launch["id"])["state"] == "cancelled")
            finally:
                script.release.set()

            original = read_swarm(journal, workspace, batch)
            alpha, beta, gamma = original["members"]
            assert (alpha["state"], beta["state"]) == ("completed", "started")
            target = owner.swarm(batch)["retry_targets"][beta["id"]]
            assert target.unknown and (target.generation, target.ordinal) == (1, 2)
            with pytest.raises(ValueError, match="Stale swarm cursor"):
                owner.retry_worker(replace(target, cursor=target.cursor - 1), uuid4().hex)
            with pytest.raises(ValueError, match="Ineligible swarm members"):
                owner.retry_worker(replace(target, unknown=False), uuid4().hex)
            with monkeypatch.context() as env_mock:
                env_mock.chdir(tmp_path)
                env_mock.setenv("HOME", env["HOME"])
                env_mock.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                with pytest.raises(ValueError, match="No matching background swarm"):
                    retry_operator_swarm(f"{batch} --generation 1 --member 2 --retry-unknown", owner=other.conversation,
                                         config_path=profile)
                credential_session = _session_only_reviewer(
                    env_mock, profile, journal, base, instance="review-plain", endpoint="/plain/v1",
                )
                guarded_tasks = ConversationTasks.for_session(credential_session)
                with pytest.raises(ValueError, match="/auth save review-plain"):
                    guarded_tasks.retry_worker(target, uuid4().hex)
                with pytest.raises(ValueError, match="/auth save review-plain"):
                    asyncio.run(operator_swarm_command(
                        credential_session, "retry", f"{batch} --generation 1 --member 2 --retry-unknown",
                    ))
                sibling_session = _session_only_reviewer(env_mock, profile, journal, base)
                sibling_tasks = ConversationTasks.for_session(sibling_session)
                env_mock.setattr(sibling_tasks.jobs, "start", lambda _argv, *, job_id, **_opts: {"job_id": job_id})
                assert sibling_tasks.retry_worker(target, uuid4().hex)["state"] == "queued"
            assert len(jobs.list()) == 1 and len(script.requests) == 5
            profile.write_text(profile.read_text().replace(
                f'[providers.deepseek]\napi_key="{replacement.KEY}"',
                '[providers.deepseek]\napi_key_env_var="OFFLINE_SWARM_SETTLED_KEY"',
            ))

            if backend == "avui":
                peer.send(b"/tasks\r")
                peer.terminal(b"Esc chat")
                peer.send(b"\r")
                peer.terminal(b"t retry")
                peer.send(b"\x1b[B\x1b[B ")
                peer.terminal(b"1 marked")
                peer.send(b"t")
                peer.terminal(b"Retry unconfirmed worker")
                peer.send(b"\x1b")
                peer.terminal(b"1 marked")
                assert len(script.requests) == 5 and len(jobs.list()) == 1
                peer.send(b"t")
                peer.terminal(b"Retry unconfirmed worker")
            elif backend == "roster":
                peer.send(f"/swarm watch {batch}\r".encode())
                peer.terminal(b"r Retry workers")
                peer.send(b"\x1b[B\x1b[B r")
                peer.terminal(b"Enter authorizes retry", f"/retry 1 {target.cursor} 2 --retry-unknown".encode())
                assert len(script.requests) == 5 and len(jobs.list()) == 1
            else:
                peer.terminal(ready)
                peer.send(b"/tasks reviews\r")
                peer.terminal(f"/swarm result {batch}".encode())
                peer.terminal(b"--receipt")
                peer.terminal(ready)
                retry_command = f"/swarm retry {batch} --generation 1 --at {target.cursor} --member 2"
                peer.send(f"/swarm recovery {batch} --member 2\r".encode())
                expected = (retry_command + " --retry-unknown").encode()
                assert peer.terminal(expected, b"wairu swarm resume") == expected
                peer.terminal(ready)
                stale = retry_command.replace(f"--at {target.cursor}", f"--at {target.cursor - 1}")
                peer.send((stale + " --retry-unknown\r").encode())
                peer.terminal(b"Stale swarm cursor")
                peer.terminal(ready)
                peer.send((retry_command + "\r").encode())
                peer.terminal(b"Ineligible swarm members")
                peer.terminal(ready)
                assert len(script.requests) == 5 and len(jobs.list()) == 1
            try:
                peer.send(b"\r" if use_avui else (retry_command + " --retry-unknown\r").encode())
                peer.terminal(b"Background retry queued")
                assert retry_started.wait(20), script.failures
                if retry_fails:
                    release_retry.set()
                    peer.terminal(b"Background retry did not complete")
                    peer.terminal(b"s retry stderr")
                    peer.send(b"s")
                    peer.terminal(b"Swarm retry generation 2 did not complete")
                    peer.terminal("Worker 2 · failed".encode())
                    peer.send(b"\x1b")
                    peer.terminal("tasks · Enter details".encode())
                if backend == "avui":
                    peer.send(b"\x1b")
                    peer.terminal(b"Esc chat")
                    peer.send(b"\x1b")
                elif backend == "roster":
                    peer.send(b"\x1b")
                peer.terminal(ready)
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                [job] = [row for row in jobs.list() if row["id"] != launch["id"]]
                assert job["state"] == ("exited" if retry_fails else "running")
            finally:
                release_retry.set()

        retry = wait_until(lambda: next((row for row in jobs.list() if row["id"] != launch["id"]
                                         and row["state"] not in ACTIVE_JOB_STATES), None))
        assert (retry["state"], retry["returncode"]) == ("exited", int(retry_fails)), jobs.read(retry["id"], "stderr", 0, 4096)
        recovered = read_swarm(journal, workspace, batch)
        assert recovered["generation"] == 2 and recovered["members"][0] == alpha
        assert recovered["state"] == "partial" and recovered["members"][2] == gamma
        _, stdout = jobs.read(retry["id"], "stdout", 0, 16_384)
        assert json.loads(stdout) == recovered
        resumed = recovered["members"][1]
        assert resumed["agent_id"] == beta["agent_id"] and resumed["generation"] == 2
        assert resumed["state"] == ("failed" if retry_fails else "completed")
        if not retry_fails:
            assert resumed["result"]["summary"] == "Verified beta.txt."
        history = jobs.review_history(limit=1)
        [newest] = history["records"]
        assert (newest["batch_id"], newest["generation"], newest["member"]) == (batch, 2, 2)
        assert newest["state"] == resumed["state"] and newest["assignment"] == "beta.txt"
        assert history["next_before"] == newest["sequence"]
        older = jobs.review_history(history["next_before"])
        assert {(row["member"], row["generation"]) for row in older["records"]} == {(1, 1), (3, 1)}
        assert older["next_before"] is None and other.jobs.review_history()["records"] == []
        recorded = read_swarm(journal, workspace, batch, include_result_sequences=True)
        assert all(row["receipt"] == recorded["members"][row["member"] - 1]["result_sequence"]
                   for row in [newest, *older["records"]])
        finding = next(row for row in older["records"] if row["member"] == 1)
        saved = read_job_swarm_result(journal, jobs, finding["job_id"], 1, 1, receipt=finding["receipt"])
        assert (saved["text"], saved["generation"], saved["next_page"]) == ("Verified alpha.txt.", 1, None)
        with pytest.raises(JobError, match="does not match"):
            read_job_swarm_result(journal, jobs, finding["job_id"], 1, 1, receipt=newest["receipt"])
        with pytest.raises(JobError, match="scope"):
            read_job_swarm_result(journal, other.jobs, finding["job_id"], 1, 1)
        with pytest.raises(JobError, match="no completed finding"):
            read_job_swarm_result(journal, jobs, finding["job_id"], 3, 1)

        if backend == "avui" and not retry_fails:
            result = subprocess.run([str(entry), "--config", str(profile), "jobs", "reviews", "--session", "owner",
                                     "--limit", "1"], cwd=tmp_path, env=env, capture_output=True, check=True, timeout=20)
            assert json.loads(result.stdout) == history
            with Peer(command, env, tmp_path, 45, tmp_path / "saved-reviews.log") as reopened:
                reopened.terminal(ready)
                reopened.send(b"/tasks reviews\r")
                reopened.terminal(b"Saved background reviews")
                reopened.terminal(b"worker 2 \xc2\xb7 gen 2 \xc2\xb7 beta.txt")
                reopened.send(b"\r")
                reopened.terminal(b"Worker 2 \xc2\xb7 generation 2")
                reopened.terminal(b"Verified beta.txt.")
                reopened.send(b"\x1b")
                reopened.terminal(b"Esc reviews")
                reopened.send(b"\x1b")
                reopened.terminal(b"opens result")
                reopened.send(b"\x1b")
                reopened.terminal(ready)
                reopened.send(f"/tasks reviews --before {history['next_before']}\r".encode())
                reopened.terminal(b"Saved background reviews")
                earlier = older["records"][0]
                reopened.terminal(f"worker {earlier['member']} \u00b7 gen 1 \u00b7 {earlier['assignment']}".encode())
                reopened.send(b"\r")
                reopened.terminal(f"Worker {earlier['member']} \u00b7 generation 1".encode())
                reopened.send(b"\x1b")
                reopened.terminal(b"Esc reviews")
                reopened.send(b"\x1b")
                reopened.terminal(b"opens result")
                reopened.send(b"\x1b")
                reopened.terminal(ready)
                reopened.send(b"/quit\r")
                assert reopened.process.wait(timeout=10) == 0
        assert len(script.beta_deliveries) == 2 and script.beta_deliveries[0] == script.beta_deliveries[1]
        assert len(script.requests) == 6 and not script.failures


@pytest.mark.parametrize("inline", [False, True], ids=["manifest", "inline"])
@pytest.mark.parametrize("change_transport", [False, True], ids=["assignments", "transport"])
def test_supervised_swarm_refuses_changed_assignments_before_admission(tmp_path, monkeypatch, inline, change_transport):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    with replacement.serve(script := Script()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        request = uuid4().hex
        spec = {"description": "Review", "prompt_template": "Inspect {{item}}.", "items": ["one", "two"]}
        if change_transport:
            changed = spec.copy()
            spec["stream"] = True
        else:
            changed = {**spec, "items": ["one", "replacement"]}
        submission = OperatorSubmission.bind(workspace, request, spec, None)
        if inline:
            jobs = ProcessJobs(journal, workspace, "owner")
            binding = {"batch": submission.batch, "sha256": submission.sha256}
            job_id = uuid4().hex
            with monkeypatch.context() as mock:
                mock.setattr("wairu.sessions.process_jobs.subprocess.Popen",
                             lambda *_a, **_kw: SimpleNamespace(wait=lambda: None))
                jobs.start(["/bin/true"], job_id=job_id, swarm_review=binding, swarm_input=spec)
            with pytest.raises(JobError, match="running job"):
                jobs.swarm_input(job_id, binding=binding)
            assert jobs.begin(job_id) is not None
            assert jobs.swarm_input(job_id, binding=binding) == spec
            with pytest.raises(JobError, match="in this scope"):
                ProcessJobs(journal, workspace, "other").swarm_input(job_id, binding=binding)
            with jobs.journal.transaction(write=True) as db:
                db.execute("UPDATE local_jobs SET swarm_input=? WHERE id=?", (json.dumps(changed), job_id))
            arguments = ["--local-job", job_id, "--local-owner", "owner"]
            error = "inline swarm assignments differ"
        else:
            manifest = tmp_path / "review.json"
            manifest.write_text(json.dumps(changed))
            arguments = ["--manifest", str(manifest)]
            error = "manifest changed after launch"
        result = subprocess.run(
            [str(entry), "--config", str(tmp_path / "wairu.toml"), "swarm", "run", *arguments,
             "--request-id", request, "--expected-submission", submission.sha256],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=25,
        )
        assert result.returncode == 2 and error in " ".join(result.stderr.split())
        assert not journal.path.exists() and not script.requests


def test_account_capacity_holds_across_real_workspaces_and_survives_host_death(tmp_path):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    from llmcore.api import LLMCore

    from wairu.sessions.swarm_view import format_route_capacity

    if "request_schedule" not in signature(LLMCore.chat).parameters:
        pytest.skip("Requires llmcore route scheduling")
    held, release = threading.Event(), threading.Event()

    class AccountReviews(Script):
        def answer(self, body):
            text = body["messages"][-1]["content"]
            if "first-checkout" in text:
                def hold():
                    held.set()
                    if not release.wait(85):
                        raise ValueError("The first fixture request was never released")
                    return "First review finished. GOAL_COMPLETE"

                return hold
            if "second-checkout" in text:
                return "Second review finished. GOAL_COMPLETE"
            raise ValueError("Unexpected request to the account fixture")

    with replacement.serve(script := AccountReviews()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write(f'\n[providers.deepseek-secondary]\ntype="deepseek"\napi_key="{replacement.KEY}"\n'
                         f'base_url="{base}/secondary/v1"\ndefault_model="{replacement.MODEL}"\nthinking="disabled"\n')
        first, second = (tmp_path / name for name in ("first-checkout", "second-checkout"))
        for checkout, instance in ((first, "deepseek"), (second, "deepseek-secondary")):
            checkout.mkdir()
            (checkout / "review.json").write_text(json.dumps({
                "description": "Compare a shared quota", "prompt_template": "Inspect {{item}}.",
                "items": [checkout.name + "-a", checkout.name + "-b"], "model": f"{instance}:{replacement.MODEL}",
            }))
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        command = [str(entry), "--config", str(profile), "swarm"]

        def capacity(checkout, *args):
            result = subprocess.run([*command, "capacity", *args], cwd=checkout, env=env, capture_output=True,
                                    text=True, timeout=25, check=True)
            return json.loads(result.stdout)

        def launch(checkout):
            return subprocess.Popen([*command, "run", "--manifest", "review.json"], cwd=checkout, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        group = capacity(first, "set", "shared", "--account", "--limit", "1", "deepseek", "deepseek-secondary")
        assert capacity(second, "list", "--account") == [group]
        processes = [launch(first)]
        try:
            deadline = time.monotonic() + 25
            while not held.wait(.05):
                if processes[0].poll() is not None:
                    stdout, stderr = processes[0].communicate(timeout=1)
                    detail = stderr.strip() or stdout.strip()
                    pytest.fail(f"The first swarm exited with code {processes[0].returncode} before reaching the provider. {detail}")
                assert time.monotonic() < deadline, "The first swarm did not reach the provider"
            processes.append(launch(second))
            deadline = time.monotonic() + 25
            with journal.transaction() as db:
                while not db.execute(
                    "SELECT 1 FROM swarm_slots WHERE workspace=? AND state='queued'", (str(second),),
                ).fetchone():
                    assert processes[1].poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
            [first_batch] = journal.streams(str(first), "swarm")
            [second_batch] = journal.streams(str(second), "swarm")
            [route] = read_swarm(journal, str(second), second_batch["id"])["routes"]
            assert route["active"] == 0 and route["account_capacity"]["active"] == 1
            assert "shared account 1/1 active" in format_route_capacity(route)
            assert len(script.requests) == 1
            processes[0].kill()
            processes[0].communicate(timeout=10)
            assert processes[0].returncode < 0
            release.set()
            stdout, stderr = processes[1].communicate(timeout=35)
            assert processes[1].returncode == 0, stderr
            report = json.loads(stdout)
            assert all(member["state"] == "completed" for member in report["members"])
            [abandoned] = read_swarm(journal, str(first), first_batch["id"])["routes"]
            assert abandoned["abandoned"] >= 1 and abandoned["active"] == abandoned["queued"] == 0
        finally:
            release.set()
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=10)
        assert capacity(second, "list", "--account") == [group]
        assert capacity(second, "remove", "shared", "--account") == {"removed": "shared", "scope": "account"}
    assert [row["path"] for row in script.requests] == ["/v1/chat/completions"] + ["/secondary/v1/chat/completions"] * 2
    assert not script.failures


def test_background_launch_rejects_a_pool_without_a_budget_before_creating_a_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError, match="A provider pool requires a workspace budget"):
        launch_operator_swarm('--model pool:review --task "First review" --task "Second review"',
                              owner="owner", config_path=None, inherited_budget=None)
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    assert ProcessJobs(journal, tmp_path, "owner").list() == []


def test_background_owner_and_coordinator_refuse_a_malformed_profile_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with replacement.serve(script := Script()) as base:
        env, flags = replacement.configure("wairu", tmp_path, base)
        monkeypatch.setenv("HOME", env["HOME"])
        profile = Path(flags[1])
        profile.write_text('[providers.openrouter]\napi_key_env_var="FIRST"\napi_key_env_var="SECOND"\n')
        arguments = '--stream --task "Read the test file" --model openrouter:z-ai/glm-5.3-flash'
        with pytest.raises(ValueError, match=r"selected swarm profile as TOML \(at line 3"):
            launch_operator_swarm(arguments, owner="owner", config_path=profile, inherited_budget=None)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        assert ProcessJobs(journal, tmp_path, "owner").list() == []
        entry = Path(sys.executable).with_name("wairu")
        code, expired, _, stderr = replacement.invoke(
            entry, [*flags[:2], "swarm", "run", *shlex.split(arguments)], env, tmp_path, 15,
        )
        assert code == 2 and not expired and b"selected swarm profile as TOML" in stderr
        assert not script.requests and not journal.path.exists()


@pytest.mark.parametrize("override", [None, "explicit-budget"])
def test_launch_carries_the_effective_budget_and_pins_a_namespaced_model(tmp_path, monkeypatch, override):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    manifest = tmp_path / "review.json"
    spec = {"description": "Review", "prompt_template": "Inspect {{item}}.", "items": ["one", "two"],
            "member_models": ["openrouter:thinkingmachines/inkling-2-mini", "deepseek/deepseek-chat"]}
    manifest.write_text(json.dumps(spec))
    effective = override or "conversation-budget"
    request = uuid4().hex
    args = f"--manifest review.json --request-id {request} --member-timeout 30"
    if override:
        args += f" --budget {override}"
    calls = []

    def start(store, argv, **options):
        calls.append((store.owner, argv, options))
        return {"job_id": options["job_id"]}

    monkeypatch.setattr(ProcessJobs, "start", start)
    for _ in range(2):
        launch_operator_swarm(args, owner="conversation", config_path=None, inherited_budget="conversation-budget")
    assert calls[0] == calls[1]
    owner, argv, options = calls[0]
    assert owner == "conversation" and f"--budget={effective}" in argv
    assert "--member-timeout=30" in argv
    canonical = read_submission(manifest, member_timeout=30)
    assert canonical["member_models"] == ["openrouter/thinkingmachines/inkling-2-mini", "deepseek/deepseek-chat"]
    submission = OperatorSubmission.bind(str(tmp_path.resolve()), request, canonical, effective)
    assert f"--expected-submission={submission.sha256}" in argv
    assert options["swarm_review"] == {"batch": submission.batch, "sha256": submission.sha256}


@pytest.mark.parametrize("writer", [False, True], ids=["reviewers", "writer"])
def test_inline_launch_uses_exact_tasks_and_does_not_put_them_in_process_arguments(tmp_path, monkeypatch, writer):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []

    def start(store, argv, **options):
        calls.append((argv, options))
        return {"job_id": options["job_id"]}

    monkeypatch.setattr(ProcessJobs, "start", start)
    request = uuid4().hex
    assignment = uuid4().hex
    recovery_role = "wairu/subagents/roles/recovery"
    args = (f"--request-id {request} --task 'Inspect 実装' --task 'Check 検証' "
            "--model openrouter:thinkingmachines/inkling-2-mini --model deepseek:deepseek-chat "
            f"--member-role 1={recovery_role}")
    if writer:
        args += f" --worktree 2={assignment}"
    for _ in range(2):
        launch_operator_swarm(args, owner="owner", config_path=None, inherited_budget="review-budget")
    assert calls[0] == calls[1]
    argv, options = calls[0]
    assert all("Inspect" not in part and "Check" not in part for part in argv)
    assert options["swarm_input"] == {
        "description": "Operator review", "prompt_template": "{{item}}", "items": ["Inspect 実装", "Check 検証"],
        "member_models": ["openrouter/thinkingmachines/inkling-2-mini", "deepseek/deepseek-chat"],
        "member_roles": [recovery_role, None],
        **({"member_worktrees": [None, assignment]} if writer else {}),
    }
    assert f"--local-job={options['job_id']}" in argv and "--budget=review-budget" in argv
    with pytest.raises(ValueError, match="per fresh item"):
        launch_operator_swarm(f"{args} --model deepseek:deepseek-chat", owner="owner", config_path=None,
                              inherited_budget=None)
    for extra, error in (
        (f"--worktree 3={assignment}", "outside the 2 fresh assignments"),
        ("--worktree 1=prefix", "full managed worktree ID"),
        (f"--worktree 1={assignment} --worktree 1={uuid4().hex}", "Choose one worktree"),
        (f"--worktree 1={assignment} --compare-models", "with fresh --task assignments"),
        (f"--member-role 1={recovery_role}", "Choose one role"),
        (f"--member-role 3={recovery_role}", "outside the 2 fresh assignments"),
        (f"--role {recovery_role}", "individual roles"),
        ((f"--member-role 2={recovery_role}" if writer else f"--worktree 1={assignment}"), "read-only positions"),
    ):
        with pytest.raises(ValueError, match=error):
            launch_operator_swarm(f"{args} {extra}", owner="owner", config_path=None, inherited_budget=None)
    assert len(calls) == 2


def test_classic_swarm_follow_rejects_a_completion_without_named_edits(tmp_path):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("before\n")
    replacement.git(origin, "init", "-q", "-b", "main")
    replacement.git(origin, "add", ".")
    replacement.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")

    class NamedWriter(Script):
        def answer(self, body):
            messages = body["messages"]
            if any("Add a regression and revise the source" in json.dumps(row["content"])
                   for row in messages if row["role"] == "user"):
                return "Both files are ready. GOAL_COMPLETE"
            if replacement.native_feedback(messages, "edit"):
                return "Changed the source. GOAL_COMPLETE"
            if page := replacement.native_feedback(messages, "read"):
                return "edit", "patch_file", {
                    "path": "source.txt", "old_string": "before", "new_string": "after",
                    "expected_revision": json.loads(page[-1][1])["revision"],
                }
            return "read", "read_file_lines", {"path": "source.txt"}

    with replacement.serve(script := NamedWriter()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        text = profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
        profile.write_text(text.replace('thinking="disabled"\n', "") + "\n[wairu.subagents]\nmax_iterations_per_child=1\n")
        command = [str(Path(sys.executable).with_name("wairu")), *flags[:2]]
        result = subprocess.run(
            [*command, "worktree", "create", str(checkout), "--target", "main",
             "--owns", "source.txt", "--owns", "regression check.txt"],
            cwd=origin, env=env, capture_output=True, check=True, timeout=45,
        )
        assignment = json.loads(result.stdout)["assignment"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        jobs = ProcessJobs(journal, origin, "owner")

        def submit(draft, expected):
            previous = {row["id"] for row in jobs.list()}
            result = subprocess.run(
                [*command, "run", "--engine", "lite", "--session", "owner", "--no-tui",
                 "--provider", "deepseek", "--model", replacement.MODEL],
                cwd=origin, env=env, text=True, input=f"{draft}\n/quit\n", capture_output=True, timeout=60,
            )
            assert result.returncode == 0 and "Background swarm" in result.stdout, (result.stdout, result.stderr)
            [job] = [row for row in jobs.list() if row["id"] not in previous]
            waited = asyncio.run(_wait_for_fixture_job(jobs, job["id"], waits=12))
            if waited["timed_out"]:
                jobs.stop(job["id"])
            assert not waited["timed_out"], jobs.inspect(job["id"])
            assert jobs.inspect(job["id"])["returncode"] == expected, jobs.read(job["id"], "stderr", 0, 4096)
            return job["swarm_batch"], read_swarm(journal, jobs.workspace, job["swarm_batch"])["members"][0]

        fresh = shlex.join([
            "/swarm", "launch", "--task", "Change source.txt from before to after.", "--worktree", f"1={assignment}",
            "--require-edit-path", "1=source.txt",
        ])
        _, initial = submit(fresh, 0)
        assert initial["result"]["required_edits"]["status"] == "passed"
        follow = shlex.join([
            "/swarm", "follow", initial["agent_id"], "Add a regression and revise the source",
            "--require-edit-path", "regression check.txt", "--require-edit-path=source.txt",
        ])
        batch, member = submit(follow, 1)
        assert member["state"] == "failed" and member["result"]["worktree_writes"] == 0
        paths = ["regression check.txt", "source.txt"]
        assert member["result"]["required_edits"]["missing"] == paths
        assert operator_manifest(journal, jobs.workspace, batch)["operator_submission"]["member_required_edit_paths"] == {"1": paths}
        assert (checkout / "source.txt").read_text() == "after\n" and not (checkout / paths[0]).exists()
        assert (origin / "source.txt").read_text() == "before\n" and not script.failures


def test_background_retry_resumes_and_restarts_selected_members_at_one_cursor(tmp_path, monkeypatch):
    from wairu.sessions.swarm_recovery_view import read_swarm_recovery

    class Reviews(Script):
        def answer(self, body):
            messages = body["messages"]
            if any("Review parser" in (row["content"] or "") for row in messages if row["role"] == "user"):
                evidence = [row["content"] for row in messages if row["role"] == "tool"]
                if not evidence:
                    return "read-parser", "read_file_lines", {"path": "parser.txt", "offset": 1, "limit": 1}
                assert len(evidence) == 1 and "Parser evidence" in evidence[0]
            return "Review complete. GOAL_COMPLETE"

    cut_after_read = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def add(self, kind, *args, **body):
    result = await original(self, kind, *args, **body)
    if kind == "tool.result":
        os._exit(74)
    return result

RecordedWorkerTurn.add = add
main()
"""
    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.chdir(tmp_path)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write("\n[wairu.subagents]\nmax_parallel=1\n")
        (tmp_path / "parser.txt").write_text("Parser evidence\n")
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        manifest = tmp_path / "reviews.json"
        manifest.write_text(json.dumps({
            "description": "Mixed recovery", "prompt_template": "Review {{item}}",
            "items": ["parser", "formatter"], "model": f"deepseek:{replacement.MODEL}",
        }))
        request = uuid4().hex
        submission = OperatorSubmission.bind(workspace, request, read_submission(manifest), None)
        batch = submission.batch
        original = jobs.start([
            sys.executable, "-P", "-c", cut_after_read, *flags[:2], "swarm", "run",
            "--manifest", str(manifest), "--request-id", request, "--expected-submission", submission.sha256,
        ], swarm_review={"batch": batch, "sha256": submission.sha256})["job_id"]
        assert not asyncio.run(_wait_for_fixture_job(jobs, original))["timed_out"]
        assert jobs.inspect(original)["returncode"] == 74 and len(script.requests) == 1
        before = read_swarm(journal, workspace, batch)
        assert [member["state"] for member in before["members"]] == ["started", "queued"]
        for conversation, prefix in (("owner", "/swarm retry"), ("other", "wairu swarm resume")):
            report = read_swarm_recovery(journal, workspace, batch, conversation=conversation)
            [choice] = report["choices"]
            assert choice["command"] == f"{prefix} {batch} --generation 1 --at {before['through_seq']} --member 1 --member 2"

        message = retry_operator_swarm(
            f"{batch} --generation 1 --at {before['through_seq']} --member 1 --member 2 --restart-member 2",
            owner="owner", config_path=profile,
        )
        [retry] = [row["id"] for row in jobs.list() if row["id"] != original]
        assert retry in message
        assert not asyncio.run(_wait_for_fixture_job(jobs, retry))["timed_out"]
        assert jobs.inspect(retry)["returncode"] == 0, jobs.read(retry, "stderr", 0, 4096)
        final = read_swarm(journal, workspace, batch)
        assert final["state"] == "completed" and final["generation"] == 2
        assert [member["stream_origin"] for member in final["members"]] == [1, 2]
        [admission] = [event["body"] for event in journal.replay(workspace, "swarm", batch)
                       if event["kind"] == "batch.resumed"]
        assert admission["ordinals"] == [1, 2] and admission["restart_members"] == [2]
        assert len(script.requests) == 3 and not script.failures


@pytest.mark.parametrize("surface", ["tasks", "roster", "classic"])
def test_background_mixed_retry_keeps_resend_permission_on_one_worker(tmp_path, monkeypatch, surface):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer
    from wairu.sessions.swarm_recovery_view import read_swarm_recovery

    if surface != "classic":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")

    class Reviews(Script):
        def answer(self, body):
            return "Saved review. GOAL_COMPLETE"

    host = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

saved = RecordedWorkerTurn.add
async def cut(self, kind, key, **body):
    await saved(self, kind, key, **body)
    if self.worker.member == 1 and kind == 'turn.closed':
        Path('saved-worker').touch()
        await asyncio.Event().wait()
    if self.worker.member == 2 and kind == 'attempt.started':
        while not Path('saved-worker').exists():
            await asyncio.sleep(.05)
        os._exit(76)

RecordedWorkerTurn.add = cut
main()
"""
    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.chdir(tmp_path)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write("\n[wairu.subagents]\nmax_parallel=2\n")
        workspace = str(tmp_path.resolve())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        manifest = tmp_path / "mixed.json"
        manifest.write_text(json.dumps({
            "description": "Mixed retry", "prompt_template": "Review {{item}}",
            "items": ["saved worker", "interrupted worker"], "model": f"deepseek:{replacement.MODEL}",
        }))
        request = uuid4().hex
        submission = OperatorSubmission.bind(workspace, request, read_submission(manifest), None)
        batch = submission.batch
        initial = jobs.start([
            sys.executable, "-P", "-c", host, *flags[:2], "swarm", "run", "--manifest", str(manifest),
            "--request-id", request, "--expected-submission", submission.sha256,
        ], swarm_review={"batch": batch, "sha256": submission.sha256})["job_id"]
        assert not asyncio.run(_wait_for_fixture_job(jobs, initial))["timed_out"]
        assert jobs.inspect(initial)["returncode"] == 76 and len(script.requests) == 1
        before = read_swarm(journal, workspace, batch)
        recovery = read_swarm_recovery(journal, workspace, batch, conversation="owner")
        [mixed] = [choice for choice in recovery["choices"] if choice.get("retry_unknown_members")]
        assert mixed["command"].startswith("/swarm retry ")
        assert mixed["members"] == [1, 2] and mixed["retry_unknown_members"] == [2]
        with pytest.raises(ValueError, match="Ineligible swarm members"):
            retry_operator_swarm(mixed["command"].split(maxsplit=2)[2].replace("--retry-unknown-member 2", "--retry-unknown-member 1"),
                                 owner="owner", config_path=profile)
        assert len(jobs.list()) == len(script.requests) == 1

        if surface == "classic":
            retry_operator_swarm(mixed["command"].split(maxsplit=2)[2], owner="owner", config_path=profile)
        else:
            command = [str(entry), *flags[:2], "run", "--engine", "lite", "--session", "owner",
                       "--record-turns", "--tui-backend", "avui"]
            with Peer(command, env, tmp_path, 65, tmp_path / "scoped-retry.log") as peer:
                peer.terminal(b"Enter sends")
                if surface == "tasks":
                    peer.send(b"/tasks\r")
                    peer.terminal(b"Esc chat")
                    peer.send(b"\r")
                    peer.terminal(b"t retry")
                else:
                    peer.send(f"/swarm watch {batch}\r".encode())
                    peer.terminal(b"r Retry workers")
                peer.send(b"\x1b[B \x1b[B " + (b"t" if surface == "tasks" else b"r"))
                peer.terminal("Unconfirmed requests · workers 2".encode() if surface == "tasks" else b"--retry-unknown-member 2")
                assert len(script.requests) == len(jobs.list()) == 1
                peer.send(b"\r")
                peer.terminal(b"Background retry queued")

        [retry] = [row["id"] for row in jobs.list() if row["id"] != initial]
        assert not asyncio.run(_wait_for_fixture_job(jobs, retry))["timed_out"]
        assert jobs.inspect(retry)["returncode"] == 0, jobs.read(retry, "stderr", 0, 4096)
        final = read_swarm(journal, workspace, batch)
        assert final["state"] == "completed" and final["generation"] == 2
        assert [member["agent_id"] for member in final["members"]] == [member["agent_id"] for member in before["members"]]
        [admission] = [row["body"] for row in journal.replay(workspace, "swarm", batch) if row["kind"] == "batch.resumed"]
        assert admission["ordinals"] == [1, 2]
        assert admission["retry_unknown"] is False and admission["retry_unknown_members"] == [2]
        assert len(script.requests) == 2 and not script.failures
        assert "interrupted worker" in script.requests[-1]["body"]["messages"][-1]["content"]


@pytest.mark.parametrize(
    "backend", ["classic", "avui", "avui-publication", "native-tool", "native-cut-before-commit", "native-cut"],
)
def test_background_swarm_closes_saved_results_from_owning_chat(tmp_path, monkeypatch, backend):
    publication_failure = backend == "avui-publication"
    use_avui = backend in {"avui", "avui-publication"}
    if use_avui:
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    host = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions import swarm_offline_settlement
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts

def stop():
    os.kill(os.getpid(), signal.SIGKILL)

boundary = os.environ.get("FIXTURE_SWARM_CLOSE")
if boundary == "before-commit":
    original_append = SessionJournal.append_in_transaction

    def cut_before_commit(self, db, **event):
        sequence = original_append(self, db, **event)
        if event["kind"] == "batch.closed":
            stop()
        return sequence

    SessionJournal.append_in_transaction = cut_before_commit
elif boundary == "after-commit":
    original_close = swarm_offline_settlement.commit_offline_swarm_settlement

    def cut_after_commit(*args):
        original_close(*args)
        stop()

    swarm_offline_settlement.commit_offline_swarm_settlement = cut_after_commit
else:
    original_record = SwarmReceipts.record

    async def cut_before_online_close(self, command, kind, body, **kwargs):
        if boundary == "publication-failed" and kind == "member.result" and body["ordinal"] == 1:
            raise ValueError("fixture result sink unavailable")
        if boundary != "publication-failed" and kind == "batch.closed":
            stop()
        return await original_record(self, command, kind, body, **kwargs)

    SwarmReceipts.record = cut_before_online_close
main()
"""

    class Reviews(Script):
        def answer(self, body):
            return "Review complete. GOAL_COMPLETE"

    workspace = tmp_path / "work"
    workspace.mkdir()
    manifest = workspace / "reviews.json"
    manifest.write_text(json.dumps({
        "description": "Recover the saved background review", "prompt_template": "Inspect {{item}}",
        "items": ["first fixture", "second fixture"], "model": f"deepseek:{replacement.MODEL}",
    }))
    request = uuid4().hex
    submission = OperatorSubmission.bind(str(workspace), request, read_submission(manifest), None)
    batch = submission.batch
    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        for key in ("PYTHONPATH", "TIKTOKEN_CACHE_DIR"):
            if value := os.environ.get(key):
                env[key] = value
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        job_env = {**env, "FIXTURE_SWARM_CLOSE": "publication-failed"} if publication_failure else env
        job_id = jobs.start([
            sys.executable, "-P", "-c", host, *flags[:2], "swarm", "run", "--manifest", str(manifest),
            "--request-id", request, "--expected-submission", submission.sha256,
        ], label="Swarm review", swarm_review={"batch": batch, "sha256": submission.sha256}, env=job_env)["job_id"]
        result = asyncio.run(_wait_for_fixture_job(jobs, job_id))
        assert not result["timed_out"] and len(script.requests) == 2 and not script.failures
    job = jobs.inspect(job_id)
    assert job["returncode"] == (1 if publication_failure else -9)
    profile = Path(flags[1])
    profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"', 'api_key=""'))
    before = read_swarm(journal, str(workspace), batch)
    assert before["state"] == "open"
    report = asyncio.run(wait_for_swarm(journal, jobs, job_id, [1, 2], 0, mode="all"))
    assert report["batch_state"] == "ready_to_settle" and report["job_state"] == job["state"]
    expected_offer = {"generation": 1, "through_seq": before["through_seq"], "state": "completed"}
    if publication_failure:
        expected_offer["recover_members"] = [1]
        assert report["members"][0]["state"] == "started" and "receipt" not in report["members"][0]
        assert before["members"][0]["retained_completion"]
        assert report["members"][1]["state"] == "completed" and report["members"][1]["receipt"]
    else:
        assert all(member["state"] == "completed" and member["receipt"] for member in report["members"])
    assert report["settlement"] == expected_offer
    outsider = ConversationTasks(journal, workspace, "other", "other")
    with pytest.raises(ValueError, match="this conversation"):
        asyncio.run(outsider.settle_background_swarm(batch, 1, before["through_seq"]))

    entry = str(Path(sys.executable).with_name("wairu"))
    command = [entry, *flags[:2], "run", "--engine", "lite", "--session", "owner"]
    interrupted_close = backend in {"native-cut-before-commit", "native-cut"}
    if backend == "native-tool" or interrupted_close:
        unexpected_feedback = []
        if interrupted_close:
            with pytest.raises(JobError, match="in this scope"):
                asyncio.run(wait_for_swarm(journal, outsider.jobs, job_id, [2], 0, settle_ready=True))
            interrupted = asyncio.run(wait_for_swarm(
                journal, jobs, job_id, [2], 0, settle_ready=True, steering_pending=lambda: True,
            ))
            assert interrupted["interrupted"] == "steering" and interrupted["batch_state"] == "ready_to_settle"
            assert read_swarm(journal, str(workspace), batch) == before

        class Parent(Script):
            def answer(self, body):
                args = {"job_id": job_id, "members": [2], "wait_seconds": 0, "settle_ready": True}
                messages = body["messages"]
                for call_id in ("settle-review", "repeat-review"):
                    feedback = replacement.native_feedback(messages, call_id)
                    if len(feedback) < 2:
                        return call_id, "wait_swarm", args
                    confirmed = json.loads(feedback[1][1])
                    if confirmed.get("batch_state") != "completed":
                        unexpected_feedback.append(confirmed)
                        return "The saved review remains open."
                    assert confirmed["batch_id"] == batch and confirmed["batch_state"] == "completed", confirmed
                    assert confirmed["job_state"] == job["state"] and confirmed["generation"] == 1
                    assert [worker["ordinal"] for worker in confirmed["members"]] == [2]
                    assert confirmed["members"][0]["receipt"] == report["members"][1]["receipt"]
                return "The saved review is complete."

        with replacement.serve(parent := Parent()) as chat_endpoint:
            with profile.open("a") as config:
                config.write('\n[wairu.plugins.jobs]\nenabled=true\n'
                             '\n[providers.parent]\ntype="deepseek"\n'
                             f'api_key="{replacement.KEY}"\nbase_url="{chat_endpoint}/v1"\n'
                             f'default_model="{replacement.MODEL}"\n')
            command.extend(["--no-tui", "--record-turns", "--provider", "parent", "--model", replacement.MODEL])
            prompt = b"Recover the saved review results.\r"
            if interrupted_close:
                cut_command = [sys.executable, "-P", "-c", host, *command[1:]]
                boundary = "after-commit" if backend == "native-cut" else "before-commit"
                cut_env = {**env, "FIXTURE_SWARM_CLOSE": boundary}
                with Peer(cut_command, cut_env, workspace, 75, tmp_path / "settlement-cut.log") as peer:
                    peer.terminal(b"wairu [")
                    peer.send(prompt)
                    assert peer.process.wait(timeout=30) == -9, (unexpected_feedback, parent.failures)
                [turn] = journal.streams(str(workspace), "coding")
                events = list(journal.replay(str(workspace), "coding", turn["id"]))
                [effect] = [event for event in events if event["kind"] == "effect.started"]
                assert effect["body"]["call_id"] == "settle-review" and "job_wait_until" in effect["body"]["proof"]
                assert not any(event["kind"] == "tool.result" for event in events)
                after_cut = read_swarm(journal, str(workspace), batch)
                if boundary == "after-commit":
                    assert after_cut["state"] == "completed" and after_cut["through_seq"] == before["through_seq"] + 1
                else:
                    assert after_cut == before
                assert len(parent.requests) == 1
                command.extend(("--resume-turn", turn["id"]))
            with Peer(command, env, workspace, 75, tmp_path / "settlement-native.log") as peer:
                if backend == "native-tool":
                    peer.terminal(b"wairu [")
                    peer.send(prompt)
                expected = b"The saved review is complete."
                displayed = peer.terminal(
                    expected, b"The saved review remains open.", b"The request to the model failed", b"invalid native proposal.",
                )
                assert displayed == expected, (displayed, unexpected_feedback, parent.failures)
                peer.terminal(b"wairu [")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert len(parent.requests) == 3 and not parent.failures
    else:
        command.extend(["--tui-backend", "avui"] if use_avui else ["--no-tui"])
        ready = b"Enter sends" if use_avui else b"wairu ["
        with Peer(command, env, workspace, 75, tmp_path / "settlement-terminal.log") as peer:
            peer.terminal(ready)
            settle = f"/swarm settle {batch} --generation 1 --at {before['through_seq']}"
            peer.send(f"/swarm status {batch}\r".encode())
            expected = b"Swarm ready to settle"
            assert peer.terminal(expected, b"Coordinator unavailable.") == expected
            peer.terminal(settle.encode())
            if backend == "classic":
                peer.terminal(ready)
            peer.send(b"/tasks\r")
            peer.terminal(b"ready to settle")
            if use_avui:
                peer.send(b"\r")
                peer.terminal(b"S settle")
                peer.send(b"S")
                peer.terminal(b"Swarm settled")
                peer.send(b"\x1b\x1b")
            else:
                peer.send((settle + "\r").encode())
                peer.terminal(b"Swarm settled")
            peer.terminal(ready)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    after = read_swarm(journal, str(workspace), batch)
    assert after["state"] == "completed" and after["generation"] == 1
    if publication_failure:
        assert after["through_seq"] == before["through_seq"] + 2
        assert after["members"][0]["result"]["summary"] == "Review complete."
        assert after["members"][1] == before["members"][1]
    else:
        assert after["through_seq"] == before["through_seq"] + 1 and after["members"] == before["members"]
    assert jobs.inspect(job_id) == job and len(jobs.list()) == 1
    settled = asyncio.run(wait_for_swarm(journal, jobs, job_id, [1, 2], 0, mode="all"))
    assert settled["batch_state"] == "completed" and "settlement" not in settled


async def test_local_job_label_does_not_authorize_swarm_results(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owner")
    raised = OSError("fixture launch failure")

    def fail_launch(*args, **kwargs):
        raise raised

    monkeypatch.setattr("wairu.sessions.process_jobs.subprocess.Popen", fail_launch)
    batch = uuid4().hex
    ordinary = jobs.start(["/bin/true"], label=f"Swarm review {batch}")
    with pytest.raises(JobError, match="owned by this conversation"):
        await wait_for_swarm(journal, jobs, ordinary["job_id"], [1], 0)
    with pytest.raises(JobError, match="owned by this conversation"):
        read_job_swarm_result(journal, jobs, ordinary["job_id"], 1, 1)
    assert "swarm_batch" not in jobs.inspect(ordinary["job_id"])

    typed = jobs.start(["/bin/true"], swarm_review={"batch": batch, "sha256": "0" * 64})
    report = await wait_for_swarm(journal, jobs, typed["job_id"], [1], 8)
    assert report["batch_state"] == "not_admitted" and not report["timed_out"]
