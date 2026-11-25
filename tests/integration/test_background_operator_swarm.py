"""The owner terminal can delegate exact reviews and continue independently."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.repl.swarm_launch import launch_operator_swarm
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ProcessJobs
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

    class ParallelReviews(Script):
        def answer(self, body):
            messages = body["messages"]
            request = messages[-1]["content"]
            if request == parent_context:
                return "The parent context is saved."
            if request == operator_prompt:
                if not any(message["content"] == parent_context for message in messages):
                    raise ValueError("The parent lost its earlier chat context")
                return "The parent conversation is still responsive."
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
        spec = {"description": "Independent fixture reviews", "prompt_template": "Inspect {{item}}.",
                "items": ["fast-check", "slow-check"], "model": f"deepseek:{replacement.MODEL}"}
        manifest = tmp_path / "review items.json"
        manifest.write_text(json.dumps(spec))
        request = uuid4().hex
        workspace = str(tmp_path.resolve())
        batch = OperatorSubmission.bind(workspace, request, spec, None).batch
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        jobs = ProcessJobs(journal, workspace, "owner")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner"]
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
                assert job["state"] == "running"

                peer.send((operator_prompt + "\r").encode())
                peer.terminal(b"The parent conversation is still responsive.")
                peer.terminal(b"turn 2")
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

        with Peer([*command, "--no-tui"], env, tmp_path, 30, tmp_path / "reopen.log") as peer:
            peer.terminal(b"wairu [")
            peer.send(f"/swarm result {batch} 2 --generation 1\r".encode())
            peer.terminal(slow_result.encode())
            peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == 4 and not script.failures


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
    owner, argv, _ = calls[0]
    assert owner == "conversation" and f"--budget={effective}" in argv
    canonical = read_submission(manifest)
    assert canonical["member_models"] == ["openrouter/thinkingmachines/inkling-2-mini", "deepseek/deepseek-chat"]
    digest = OperatorSubmission.bind(str(tmp_path.resolve()), request, canonical, effective).sha256
    assert f"--expected-submission={digest}" in argv
