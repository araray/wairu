"""The owner terminal can delegate exact reviews and continue independently."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from inspect import signature
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.repl.swarm_launch import launch_operator_swarm
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import JobError, ProcessJobs
from wairu.sessions.swarm_job_results import wait_for_swarm
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_submissions import OperatorSubmission, read_submission


def test_avui_background_manifest_transfers_no_parent_context_and_survives_quit(tmp_path, monkeypatch):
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
    independent_line = "The parent inspected this file while the slow reviewer was active."
    parent_wait = {}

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
            if "slow-check" in request:
                def hold():
                    held.set()
                    if not release.wait(45):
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
        manifest = tmp_path / "review items.json"
        manifest.write_text(json.dumps(spec))
        request = uuid4().hex
        workspace = str(tmp_path.resolve())
        batch = OperatorSubmission.bind(workspace, request, spec, None).batch
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner", "--record-turns"]
        launch = f'/swarm launch --manifest "{manifest.name}" --request-id {request}\r'.encode()
        with Peer([*command, "--tui-backend", "avui"], env, tmp_path, 70, tmp_path / "launch.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send((parent_context + "\r").encode())
                peer.terminal(b"The parent context is saved.")
                peer.terminal(b"turn 1")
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
            peer.send(f"/swarm result {batch} 2 --generation 1\r".encode())
            peer.terminal(slow_result.encode())
            peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == 6 and not script.failures


def test_supervised_swarm_refuses_changed_manifest_before_admission(tmp_path):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    with replacement.serve(script := Script()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        manifest = tmp_path / "review.json"
        workspace = str(tmp_path.resolve())
        spec = {"description": "Review", "prompt_template": "Inspect {{item}}.", "items": ["one", "two"]}
        request = uuid4().hex
        admission = OperatorSubmission.bind(workspace, request, spec, None)
        manifest.write_text(json.dumps({**spec, "items": ["one", "replacement"]}))
        result = subprocess.run(
            [str(entry), "--config", str(tmp_path / "wairu.toml"), "swarm", "run", "--manifest", str(manifest),
             "--request-id", request, "--expected-submission", admission.sha256],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=25,
        )
        assert result.returncode == 2 and "manifest changed after launch" in " ".join(result.stderr.split())
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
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
            assert held.wait(25)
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
    args = f"--manifest review.json --request-id {request}"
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
    canonical = read_submission(manifest)
    assert canonical["member_models"] == ["openrouter/thinkingmachines/inkling-2-mini", "deepseek/deepseek-chat"]
    submission = OperatorSubmission.bind(str(tmp_path.resolve()), request, canonical, effective)
    assert f"--expected-submission={submission.sha256}" in argv
    assert options["swarm_review"] == {"batch": submission.batch, "sha256": submission.sha256}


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
    assert "swarm_batch" not in jobs.inspect(ordinary["job_id"])

    typed = jobs.start(["/bin/true"], swarm_review={"batch": batch, "sha256": "0" * 64})
    report = await wait_for_swarm(journal, jobs, typed["job_id"], [1], 8)
    assert report["batch_state"] == "not_admitted" and not report["timed_out"]
