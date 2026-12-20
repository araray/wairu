"""Exercise cooperative pause and continuation through the installed host."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4

import pytest
from aiohttp import ClientSession

from benchmarks import replacement
from benchmarks.chess_observations import report_trial
from tests.integration.test_browser_companion import browser_bridge, request
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_openrouter_stream_recovery import MODEL, configure, stream_response
from tests.unit.test_grimoire_runtime import _scaffold_user_repo, _write_spell
from wairu.sessions.headless_prompt import BASE_SPELL, CONTINUATION_SPELL, HEADLESS_PROMPT_EVENT
from wairu.sessions.journal import SessionJournal, UninitializedJournal, journal_elapsed_us
from wairu.sessions.turn_pausing import EXIT_HEADLESS_PAUSED, pause_receipt_in


_DROP_PAUSE_REPLY = """
import json
import os
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

original = HostConnection.reply
def lose_pause_reply(self, frame):
    response = original(self, frame)
    if json.loads(frame).get('method') == 'turn.pause' and 'result' in json.loads(response):
        os._exit(43)
    return response

HostConnection.reply = lose_pause_reply
main()
"""


@pytest.mark.parametrize("surface", ["cli", "browser"])
def test_installed_headless_pause_parks_a_native_job_wait(tmp_path, monkeypatch, surface):
    from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs

    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    wait_seconds = 10
    release = workspace / "release-background"
    (workspace / "background.py").write_text(
        "from pathlib import Path\nfrom time import monotonic, sleep\n"
        "Path('background-started').touch()\n"
        "deadline = monotonic() + 45\n"
        "while not Path('release-background').exists():\n"
        "    if monotonic() >= deadline: raise TimeoutError('fixture release')\n"
        "    sleep(.02)\n"
        "Path('background-finished').touch()\n"
    )

    class Script:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []
            self.job = None

        def answer(self, body):
            if len(self.requests) == 1:
                return "background", "start_job", {
                    "argv": [sys.executable, "-B", "background.py"], "label": "Pause fixture", "timeout_seconds": 50,
                }
            if len(self.requests) == 2:
                exchange = replacement.native_feedback(body["messages"], "background")
                self.job = json.loads(exchange[1][1])["job_id"]
                return "wait", "wait_jobs", {"job_ids": [self.job], "wait_seconds": wait_seconds}
            if len(self.requests) == 3:
                exchange = replacement.native_feedback(body["messages"], "wait")
                if len(exchange) != 2:
                    raise ValueError("The original native wait result did not reach the model")
                report = json.loads(exchange[1][1])
                if not report["timed_out"] or [row["id"] for row in report["jobs"]] != [self.job]:
                    raise ValueError("The resumed wait lost its original deadline or job")
                if report["jobs"][0]["state"] not in ACTIVE_JOB_STATES:
                    raise ValueError("Pausing the wait changed the background job")
                return "The background job is still running."
            raise ValueError("Unexpected model request")

    script = Script()
    with replacement.serve(script) as endpoint, ExitStack() as clients:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        with profile.open("a") as config:
            config.write("\n[wairu.plugins.jobs]\nenabled=true\n")
        base = [str(entry), "--config", str(profile)]
        options = ["--engine", "lite", "--provider", "openrouter", "--model", MODEL,
                   "--allowed-tools", "start_job,wait_jobs", "--output-format", "jsonl"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        parent = [*base, *options, "--record-turn", "-p", "Start a job and wait for it."]
        turn_id = None
        browser_command = uuid4().hex
        if surface == "browser":
            directory = clients.enter_context(TemporaryDirectory(prefix="wairu-pause-"))
            endpoint_path = Path(directory) / "host.sock"
            host = clients.enter_context(local_host(workspace, env["HOME"], endpoint_path, env=env))

            async def wait_for_host():
                async with ready_socket(host, endpoint_path, workspace):
                    pass

            asyncio.run(wait_for_host())
            browser = clients.enter_context(browser_bridge(workspace, endpoint_path, "--control"))

        async def pause_in_browser(at=None):
            path = f"api/turns/{turn_id}"
            async with ready_socket(host, endpoint_path, workspace), ClientSession() as client:
                if at is None:
                    return await request(client, browser, path + f"/pause/{browser_command}")
                page = await request(client, browser, path)
                assert page["engine"] == "lite" and page["pause"]["review"]["at"] == at
                return await request(client, browser, path + "/pause", method="POST",
                                     data={**page["pause"]["review"], "command_id": browser_command},
                                     headers={"Origin": browser.url.rstrip("/")})

        with subprocess.Popen(parent, cwd=workspace, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as owner:
            try:
                deadline = time.monotonic() + 20
                wait = None
                while not wait or not (workspace / "background-started").exists():
                    assert owner.poll() is None and time.monotonic() < deadline, script.failures
                    with suppress(FileNotFoundError, UninitializedJournal):
                        turns = journal.streams(str(workspace), "coding", limit=1)
                        if turns:
                            turn_id = turns[0]["id"]
                            wait = next((row for row in journal.replay(str(workspace), "coding", turn_id)
                                         if row["kind"] == "effect.started" and row["body"]["call_id"] == "wait"), None)
                    time.sleep(.02)
                job_deadline = wait["body"]["proof"]["job_wait_until"]
                jobs = ProcessJobs(journal, workspace, f"headless-{turn_id}")
                assert jobs.inspect(script.job)["state"] == "running"
                if surface == "browser":
                    pause = asyncio.run(pause_in_browser(wait["seq"]))
                    assert pause["state"] in ("queued", "paused") and pause["turn_id"] == turn_id
                else:
                    pause = subprocess.run([*base, "turn", "pause", turn_id, "--at", str(wait["seq"])], cwd=workspace,
                                           env=env, capture_output=True, text=True, timeout=5)
                    assert pause.returncode == 0, pause.stderr
                output, error = owner.communicate(timeout=4)
                assert owner.returncode == EXIT_HEADLESS_PAUSED, error
                assert json.loads(output.splitlines()[-1])["status"] == "paused"
                assert time.time() < job_deadline and len(script.requests) == 2
                paused = list(journal.replay(str(workspace), "coding", turn_id))
                assert paused[-1]["kind"] == "turn.paused"
                assert not any(row["kind"] == "tool.result" and row["body"]["result"]["call_id"] == "wait"
                               for row in paused)
                assert jobs.inspect(script.job)["state"] == "running"

                time.sleep(max(0, job_deadline - time.time()) + .05)
                resumed = subprocess.run([*base, *options, "--resume-turn", turn_id], cwd=workspace, env=env,
                                         capture_output=True, text=True, timeout=20)
                assert resumed.returncode == 0, (resumed.stderr, script.failures)
                final = json.loads(resumed.stdout.splitlines()[-1])
                assert final["result"]["response"] == "The background job is still running."
                history = list(journal.replay(str(workspace), "coding", turn_id))
                assert [row for row in history if row["kind"] == "effect.started" and row["body"]["call_id"] == "wait"] == [wait]
                [admitted] = [row for row in history if row["kind"] == "turn.resumed"]
                [settled] = [row for row in history if row["kind"] == "tool.result" and row["body"]["result"]["call_id"] == "wait"]
                if surface == "browser":
                    resume = asyncio.run(pause_in_browser())
                    assert resume["state"] == "resumed" and resume["resume_seq"] == admitted["seq"]
                resumed_wait = journal_elapsed_us(admitted["at"], settled["at"])
                assert resumed_wait is not None and resumed_wait < wait_seconds * 1_000_000
                assert len(jobs.list()) == 1 and len(script.requests) == 3 and not script.failures
            finally:
                release.touch()
                if owner.poll() is None:
                    owner.kill()
                    owner.wait(timeout=5)
                if script.job and turn_id:
                    jobs = ProcessJobs(journal, workspace, f"headless-{turn_id}")
                    deadline = time.monotonic() + 6
                    while jobs.inspect(script.job)["state"] in ACTIVE_JOB_STATES and time.monotonic() < deadline:
                        time.sleep(.02)
        assert (workspace / "background-finished").exists()


@pytest.mark.parametrize("boundary", ["model-proposal", "shell-result"])
def test_installed_headless_pause_resumes_the_original_step(tmp_path, monkeypatch, boundary):
    from llmcore.routing.context_manifest import AttemptContextPolicy

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires installed Wairu")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    provider_entered, provider_release = Event(), Event()
    followup_entered, followup_release = Event(), Event()
    shell_started, shell_release = workspace / "started", workspace / "release"
    calls = workspace / "calls"
    correction = "Include evidence from the preserved shell step."
    inherited_system = "Original private system fixture."
    inherited_continuation = "Original private continuation fixture."
    updated_system = "Updated private system fixture."
    updated_continuation = "Updated private continuation fixture."
    overlay = None
    if boundary == "shell-result":
        overlay = _scaffold_user_repo(tmp_path)
        _write_spell(overlay, BASE_SPELL, inherited_system, role="SYSTEM")
        _write_spell(overlay, CONTINUATION_SPELL, inherited_continuation)
    (workspace / "stage.py").write_text(
        "from pathlib import Path\nimport time\n"
        "with Path('calls').open('a') as out: out.write('once\\n')\n"
        "Path('started').touch()\n"
        "deadline = time.monotonic() + 60\n"
        "while not Path('release').exists():\n"
        "    if time.monotonic() >= deadline: raise TimeoutError('shell fixture')\n"
        "    time.sleep(.02)\n"
        "print('verified shell receipt')\n"
    )

    class Script:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []

        def answer(self, body):
            if overlay:
                serialized = json.dumps(body["messages"])
                assert inherited_system in serialized
                assert updated_system not in serialized and updated_continuation not in serialized
            if len(self.requests) == 1:
                def first():
                    provider_entered.set()
                    assert provider_release.wait(25)
                    return "shell-call", "run_command", {"command": f"exec {shlex.quote(sys.executable)} -B stage.py"}

                return first
            if len(self.requests) == 2:
                if overlay:
                    assert inherited_continuation in serialized
                exchange = replacement.native_feedback(body["messages"], "shell-call")
                if len(exchange) != 2 or "verified shell receipt" not in json.dumps(exchange):
                    raise ValueError("Original native result is missing")
                if correction not in json.dumps(body["messages"]):
                    raise ValueError("Paused steering was not delivered with the native result")

                def followup():
                    followup_entered.set()
                    assert followup_release.wait(20)
                    return "Verifier completed."

                return followup
            raise ValueError("Unexpected model request")

    script = Script()
    command_id = "a" * 32
    capture = tmp_path / "native" / "trace.jsonl"
    resume_capture = tmp_path / "resume-01" / "native" / "trace.jsonl"
    for path in (capture, resume_capture):
        path.parent.mkdir(parents=True)
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        if overlay:
            with profile.open("a") as handle:
                handle.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n')
        route_flags = ["--provider", "openrouter", "--model", MODEL]
        if boundary == "model-proposal":
            profile.write_text(profile.read_text().replace(
                "[wairu.protocol]\n", "[wairu.protocol]\nmax_output_tokens=8192\n",
            ).replace('default_provider="offline-startup"', 'default_provider="openrouter"'))
            route_flags = []
        base = [str(entry), "--config", str(profile)]
        options = ["--engine", "lite", *route_flags,
                   "--allowed-tools", "run_command", "--output-format", "jsonl",
                   "--trace-context", "--trace-http-bodies", "10"]

        def cli(*args, code=0, jsonl=False):
            result = subprocess.run([*base, *args], cwd=workspace, env=env, capture_output=True, text=True, timeout=25)
            assert result.returncode == code, result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()] if jsonl else json.loads(result.stdout)

        if boundary == "shell-result":
            provider_release.set()
        tracking = ["--trace-draft"] if boundary == "model-proposal" else []
        argv = [*base, *options, *tracking, "-p", "Run the verifier.", "--allow-steering", "--trace-file", str(capture)]
        with (
            subprocess.Popen(argv, cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner,
            ExitStack() as clients,
        ):
            try:
                assert provider_entered.wait(20) and owner.poll() is None
                if boundary == "shell-result":
                    deadline = time.monotonic() + 15
                    while not shell_started.exists():
                        assert owner.poll() is None and time.monotonic() < deadline
                        time.sleep(.02)
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                [turn] = journal.streams(str(workspace), "coding")
                identifier, cursor = turn["id"], turn["tail"]
                viewer = None
                if boundary == "shell-result":
                    sock = Path(clients.enter_context(TemporaryDirectory(prefix="wh-"))) / "host.sock"
                    dropping = [sys.executable, "-c", _DROP_PAUSE_REPLY, *base[1:], "host"]
                    first_listener = clients.enter_context(local_host(workspace, env["HOME"], sock, command=dropping))
                    viewer = clients.enter_context(Peer([*base, "turn", "attach", identifier, "--socket", str(sock)],
                                                        env, workspace, 75, tmp_path / "observer.log"))
                    viewer.terminal(b"turn open")
                    viewer.send(b"/pause\r")
                    assert first_listener.wait(timeout=10) == 43
                    viewer.terminal(b"Pause reply unavailable")
                    with journal.transaction() as db:
                        request = pause_receipt_in(db, str(workspace), identifier, pending=True)
                    assert request["at"] == cursor
                    command_id = request["command_id"]
                    clients.enter_context(local_host(workspace, env["HOME"], sock, command=[*base, "host"]))
                    viewer.terminal(b"turn open")
                    viewer.send(b"\r")  # Resubmit the draft retained after losing the reply.
                    viewer.terminal(b"Pause queued")
                    with journal.transaction() as db:
                        assert pause_receipt_in(db, str(workspace), identifier, pending=True) == request
                pause = ("turn", "pause", identifier, "--at", str(cursor), "--command-id", command_id)
                queued = cli(*pause)
                assert queued["state"] == "queued"
                watched = cli("turn", "watch", identifier, "--once", "--json", jsonl=True)
                assert watched[-1]["state"] == "pausing"
                provider_release.set()
                shell_release.touch()
                output, error = owner.communicate(timeout=20)
                assert owner.returncode == EXIT_HEADLESS_PAUSED, error
                frames = [json.loads(line) for line in output.splitlines()]
                assert frames[-1]["status"] == "paused"
                assert frames[-1]["pause"] == cli(*pause)
                if boundary == "model-proposal":
                    assert not calls.exists()
                else:
                    assert calls.read_text() == "once\n"
                assert len(script.requests) == 1
                snapshot = cli("turn", "recovery", identifier, "--json")
                assert snapshot["phase"] == "paused" and snapshot["pause"]["at"] == cursor
                if boundary == "model-proposal":
                    steering = cli("turn", "steer", identifier, correction, "--at", str(snapshot["through_seq"]))
                    assert steering["state"] == "queued"
                else:
                    viewer.terminal(b"Headless turn paused")
                    viewer.send(f"/steer {correction}\r".encode())
                    viewer.terminal(b"queued for the next model step")
                if overlay:
                    _write_spell(overlay, BASE_SPELL, updated_system, role="SYSTEM")
                    _write_spell(overlay, CONTINUATION_SPELL, updated_continuation)
                watch_output = tmp_path / "watched.jsonl"
                watch_command = [*base, "turn", "watch", identifier, "--json", "--recorded-captures",
                                 "--capture", str(capture)]
                with watch_output.open("w") as output, subprocess.Popen(
                    watch_command, cwd=workspace, env=env, stdout=output, stderr=subprocess.PIPE, text=True,
                ) as watcher:
                    try:
                        deadline = time.monotonic() + 10
                        while '"type": "watch.trace"' not in watch_output.read_text():
                            assert watcher.poll() is None and time.monotonic() < deadline
                            time.sleep(.02)
                        assert not resume_capture.exists()
                        if boundary == "model-proposal":
                            content = profile.read_text()
                            profile.write_text(content.replace("max_output_tokens=8192", "max_output_tokens=4096"))
                        resume_output = tmp_path / "resumed-events.jsonl"
                        with resume_output.open("wb") as events, subprocess.Popen(
                            [*base, *options, "--resume-turn", identifier, "--trace-file", str(resume_capture)],
                            cwd=workspace, env=env, stdout=events, stderr=subprocess.PIPE,
                        ) as successor:
                            try:
                                assert followup_entered.wait(15) and successor.poll() is None
                                deadline = time.monotonic() + 10
                                while (b'"context_change"' not in resume_output.read_bytes()
                                       or '"context_change"' not in watch_output.read_text()):
                                    assert successor.poll() is None and watcher.poll() is None and time.monotonic() < deadline
                                    time.sleep(.02)
                                followup_release.set()
                                _, error = successor.communicate(timeout=15)
                                assert successor.returncode == 0, error
                            finally:
                                followup_release.set()
                                if successor.poll() is None:
                                    successor.kill()
                                    successor.communicate(timeout=10)
                        resumed = [json.loads(line) for line in resume_output.read_text().splitlines()]
                        _, error = watcher.communicate(timeout=10)
                        assert watcher.returncode == 0, error
                    finally:
                        if watcher.poll() is None:
                            watcher.kill()
                            watcher.communicate(timeout=10)
                watched = [json.loads(line) for line in watch_output.read_text().splitlines()]
                started = [row for row in watched if row.get("trace", {}).get("phase") == "adapter_entered"]
                assert [row["capture"] for row in started] == [1, 2]
                assert all(row["link"] == "verified" for row in started)
                assert started[0]["attempt_at"] < started[1]["attempt_at"]
                comparisons = [row for row in resumed if row["type"] == "model.progress" and "context_change" in row]
                assert comparisons and comparisons[-1]["attempt_at"] == started[1]["attempt_at"]
                change = comparisons[-1]["context_change"]
                assert change["from_request"] == started[0]["attempt_at"] and change["state"] == "compared"
                assert change["count_delta"]["messages"] > 0 and change["count_delta"]["tools"] == 0
                assert change["source_count_delta"]["tool_exchange"] == 2
                assert any(row["type"] == "watch.model" and row.get("context_change") == change for row in watched)
                history = cli("turn", "usage", identifier, "--attempts", "--limit", "1", "--json")
                [last] = history["requests"]
                assert last["context_change"] == change and history["next_before"] == last["request_sequence"]
                prepared = [row["trace"] for row in watched if row.get("trace", {}).get("type") == "attempt.started"]
                assert len(prepared) == 2 and prepared[1]["feedback"] == 2
                [native] = [row for row in watched if row.get("trace", {}).get("type") == "effect.succeeded"]
                invocation = native["trace"]
                assert invocation["tool"] == "run_command" and invocation["invocation_ns"] >= 0
                assert native["attempt_at"] == started[0]["attempt_at"] and native["link"] == "verified"
                [sent] = [row for row in watched if row.get("capture") == 2 and
                          "request_text_candidate" in row.get("trace", {})]
                prompt = sent["trace"]["request_text_candidate"]
                assert sent["attempt_at"] == started[1]["attempt_at"]
                retained = cli("trace", "prompt", str(resume_capture), prompt["attempt"], str(prompt["exchange"]))
                assert retained["state"] == "readable" and "verified shell receipt" in json.dumps(retained)
                assert "verified shell receipt" not in json.dumps(watched)
                assert resumed[-1]["status"] == "ok" and resumed[-1]["result"]["response"] == "Verifier completed."
                if viewer:
                    viewer.terminal(b"Headless turn resumed")
                    viewer.terminal(b"Verifier completed.")
                assert cli(*pause)["state"] == "resumed"
            finally:
                provider_release.set()
                shell_release.touch()
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=10)

        timeline = cli("trace", "timeline", str(capture), str(resume_capture))
        [prompt_entry] = [row for row in timeline["events"] if row["kind"] == HEADLESS_PROMPT_EVENT]
        observed_starts = [observation for row in timeline["events"] if row["kind"] == "attempt.started"
                           for observation in row.get("observed_in", ())]
        assert len(observed_starts) == 2
        for observation in observed_starts:
            assert observation["headless_prompt_sequence"] == prompt_entry["sequence"]
            [system_route] = observation["routes"]
            if hasattr(AttemptContextPolicy, "text_probe"):
                assert system_route["prepared_system"] == {"status": "matched", "position": 1}
            else:
                assert system_route["prepared_system"] == {"status": "unavailable"}
        assert all(marker not in json.dumps(timeline) for marker in (inherited_system, inherited_continuation))
        if overlay:
            from wairu.integrations.grimoire_runtime import build_grimoire_runtime

            runtime = build_grimoire_runtime({"user_repo_path": str(overlay)})
            [frozen] = [row["body"] for row in journal.replay(str(workspace), "coding", identifier)
                        if row["kind"] == HEADLESS_PROMPT_EVENT]
            assert frozen["spells"]["base"]["text"] == inherited_system
            assert frozen["spells"]["continuation"]["text"] == inherited_continuation
            replacement_system = runtime.capture_spell(BASE_SPELL, system=True)
            assert replacement_system["text"] == updated_system
            assert frozen["spells"]["base"]["source_revision"] != replacement_system["source_revision"]
        for boundary_kind in ("turn.paused", "turn.resumed"):
            [receipt] = [row for row in timeline["events"] if row["kind"] == boundary_kind]
            assert receipt["observed_in"][0]["kind"] == boundary_kind
        [shell_result] = [row for row in timeline["events"] if row["kind"] == "tool.result"]
        usage_report = cli("turn", "usage", identifier, "--json")
        usage_timing = usage_report["request_transitions"]
        latency = usage_report["provider_latency"]
        assert latency["coverage"]["requests_with_routes"] == latency["coverage"]["observed_http_exchanges"] == 2
        unused_admission_stages = {"route_queue_to_admission", "route_queue_to_exit", "budget_admission"}
        for name, stage in latency["stages"].items():
            if name in unused_admission_stages:
                assert stage == {"measured": 0, "possible": 2, "p50_ns": None, "p95_ns": None, "longest": None}
                continue
            assert stage["measured"] == stage["possible"] == 2
            assert 0 <= stage["p50_ns"] <= stage["p95_ns"] == stage["longest"]["elapsed_ns"]
        headers = latency["stages"]["http_to_headers"]["longest"]
        assert headers["request_sequence"] in {item["attempt_at"] for item in started}
        assert headers["route_position"] == headers["exchange"] == 1 and headers["status_code"] == 200
        assert any(row["metric"] == "HTTP request to headers" for row in usage_report["rows"])
        pause_timing = usage_timing["pauses"]
        assert pause_timing["open"] == 0 and pause_timing["measured"] == pause_timing["boundaries"] == 1
        assert pause_timing["sum_us"] > 0
        stages = usage_timing["stages"]
        parked = "model_to_tool" if boundary == "model-proposal" else "tool_to_request"
        assert stages[parked]["paused_us"] == pause_timing["sum_us"]
        assert stages["tool_to_request"]["longest"]["from_sequence"] == shell_result["sequence"]
        [followup] = [obs for row in timeline["events"] if row["kind"] == "attempt.started" and row["step"] == 1
                      for obs in row.get("observed_in", ())]
        assert followup["feedback_basis"]["selection"] == [{"result_sequence": shell_result["sequence"], "tool": "run_command"}]
        [route] = followup["routes"]
        if hasattr(AttemptContextPolicy, "feedback_probes"):
            [prepared] = route["prepared_feedback"]["selection"]
            assert prepared["status"] == "matched" and prepared["request_position"] < prepared["position"]
        else:
            assert route["prepared_feedback"] == {"status": "producer_evidence_unavailable"}
        assert "verified shell receipt" not in json.dumps(timeline)
        if boundary == "model-proposal":
            assert [request["body"]["max_tokens"] for request in script.requests] == [8192, 8192]
            forged = tmp_path / "wrong-feedback.jsonl"
            rows = [json.loads(line) for line in resume_capture.read_text().splitlines()]
            [request_row] = [row for row in rows if "feedback_basis" in row]
            request_row["feedback_basis"]["selection"][0]["result_sequence"] = 1  # Turn opening is never tool feedback.
            forged.write_text("".join(json.dumps(row) + "\n" for row in rows))
            wrong = cli("trace", "timeline", str(forged))
            [unavailable] = [obs for row in wrong["events"] for obs in row.get("observed_in", ()) if "feedback_basis" in obs]
            assert unavailable["feedback_basis"] == {"status": "unavailable"}
            assert all("prepared_feedback" not in item for item in unavailable["routes"])
            exported = tmp_path / "shareable-feedback.jsonl"
            cli("trace", "export", str(resume_capture), "--profile", "shareable", "--output", str(exported))
            assert all(field not in exported.read_text() for field in (
                "feedback_basis", "feedback_matches", "headless_prompt_sequence", "headless_system", "verified shell receipt",
            ))
            offline = tmp_path / "resume-02" / "native" / "trace.jsonl"
            offline.parent.mkdir(parents=True)
            replay = cli(*options, "--resume-turn", identifier, "--trace-file", str(offline), jsonl=True)
            assert replay[-1]["status"] == "ok" and replay[-1]["replayed"]
            (tmp_path / "resume-03").mkdir()
            duplicate = tmp_path / "resume-04" / "native" / "trace.jsonl"
            duplicate.parent.mkdir(parents=True)
            shutil.copy2(resume_capture, duplicate)
            for grade, schema, passed in (
                ("engine", "wairu.chess.perft.v1", True), ("api", "wairu.chess.api.v1", True),
                ("cli", "wairu.chess.cli.v1", True), ("browser", "wairu.chess.browser.v2", False),
            ):
                (tmp_path / f"{grade}-grade.json").write_text(json.dumps({
                    "schema": schema, "status": "passed" if passed else "failed",
                    "cases": [{"passed": passed, "detail": "private grader details"}],
                }))
            trial = report_trial(tmp_path, workspace)
            assert trial["usage"]["model_requests"] == {"settled": 2}
            assert trial["usage"]["max_output_tokens"] == 8192
            assert trial["observed_provider_outcomes"] == {"returned": 2}
            assert [source["state"] for source in trial["captures"]] == ["read", "read", "read", "missing", "duplicate"]
            grade = trial["captures"][0]["workspace_grade"]
            assert grade["state"] == "failed"
            assert grade["graders"]["browser"] == {"state": "failed", "cases": 1, "passed": 0}
            assert all(source["workspace_grade"]["state"] == "not_run" for source in trial["captures"][1:])
            assert "private grader details" not in json.dumps(trial)
            assert trial["tool_outcomes"] == {"succeeded": 1}
            [call] = trial["tool_calls"]
            assert call["call_id"] == "shell-call" and "resource_usage" in call
            assert call["events"][-1]["effect_to_result_us"] >= 0
            first, second = trial["model_requests"]
            assert "context_change" not in first and second["context_change"] == change
            assert "first_visible_text" not in first
            visible = second["first_visible_text"]
            assert visible["source"] == "journal_dispatch"
            assert visible["elapsed_ns"] == second["receipt"]["first_stream_text_ns"] > 0
            [before], [after] = first["provider_attempts"], second["provider_attempts"]
            assert before["capture"] == tmp_path.name and after["capture"] == "resume-01"
            assert before["draft_context"]["status"] == "compared" and "draft_context" not in after
            if hasattr(AttemptContextPolicy, "stream_activity_observer"):
                opening = first["provider_checkpoint"]["routes"][0]["stream_activity"]
                closing = second["provider_checkpoint"]["routes"][0]["stream_activity"]
                assert opening["tool_call_chunks"] == 2 and opening["reasoning_chunks"] == 1
                assert closing["text_chunks"] == 2 and closing["tool_call_chunks"] == 0
                assert opening["usage_chunks"] == closing["usage_chunks"] == 1
            for request in (first, second):
                usage = request["receipt"]["usage"]
                assert usage["source"] == "provider-reported" and usage["fields"]["prompt_tokens"] == 20
                route = request["provider_checkpoint"]["routes"][0]
                assert route["prepared_context"]["messages"] >= 2 and route["prepared_context"]["tools"] > 0
                timing = route["dispatch_timing"]
                assert 0 <= timing["resolved_ns"] <= timing["adapter_entered_ns"]
                packing = route["context_packing"]
                assert packing["estimated_budget"]["tool_schema_tokens"] > 0
                assert sum(packing["preparation"]["source_counts"].values()) == route["prepared_context"]["messages"]
                [transfer] = route["http_transfers"]
                assert transfer["request_bytes"] > 0 and transfer["response_bytes"] > 0
                assert transfer["response_fragments"] > 0 and transfer["body_sample_after_request_ns"] >= 0
            retained_transfer = first["provider_checkpoint"]
            assert after["cross_capture_context"]["from_capture"] == before["capture"]
            assert after["cross_capture_context"]["comparison"] == "cross_capture_structure"
            assert after["request_text_candidates"][0]["retention_state"] == "complete"
            wire = after["request_text_candidates"][0]["wire_summary"]
            assert wire["state"] == "measured" and wire["text_by_role"]["tool"]["text_messages"] == 1
            assert wire["tool_history"]["counts"] == {"paired": 1}
            assert "tool" not in before["request_text_candidates"][0]["wire_summary"]["text_by_role"]
            declarations = before["normalized_tool_catalog"]["catalog"]["declarations"]
            assert any(row["label"] == "run_command" for row in declarations)
            assert all(text not in json.dumps(trial) for text in ("Run the verifier.", correction, "verified shell receipt"))
            summary = report_trial(tmp_path, workspace, summary=True)
            assert summary["through_seq"] == trial["through_seq"]
            assert summary["model_requests"] == {"settled": 2}
            assert summary["draft_comparisons"] == {
                "states": {"compared": 1},
                "attempts": [{"capture": tmp_path.name, "attempt": before["number"], "step": 0,
                              "request_sequence": first["receipt"]["request_sequence"], "instance": "openrouter",
                              "model": MODEL, **before["draft_context"]}],
            }
            assert summary["metrics"]["provider_input_tokens"] == {"value": 40, "measured": 2, "possible": 2}
            assert summary["first_visible_text"]["unmeasured"] == 1
            visible_sources = summary["first_visible_text"]["by_source"]
            assert visible_sources["journal_dispatch"]["measured"] == 1
            assert visible_sources["trace_host_attempt"] == {"measured": 0, "longest": None}
            assert summary["request_transitions"] == trial["usage"]["request_transitions"] == usage_timing
            assert summary["provider_latency"] == trial["usage"]["provider_latency"] == latency
            assert summary["coverage"] == {
                "linked_requests": 2, "linked_attempts": 2, "prepared_attempts": 2, "prepared_estimates": 2,
                "wire_request_sizes": 2, "matching_retained_requests": 2, "measured_wire_summaries": 2,
            }
            assert summary["wire_request_retention"] == {"states": {"complete": 2}, "gaps": {}}
            assert summary["captures"][0]["workspace_grade"] == grade
            assert summary["tools"] == {"run_command": {"succeeded": 1}}
            assert summary["slowest_tool_effect"]["call_id"] == "shell-call"
            assert summary["slowest_tool_effect"]["result_sequence"] == call["events"][-1]["at"]
            assert summary["slowest_model_request"]["elapsed_us"] == max(
                request["receipt"]["receipt_elapsed_us"] for request in (first, second)
            )
            assert summary["prepared_context"]["first"]["capture"] == tmp_path.name
            assert summary["prepared_context"]["last"]["capture"] == f"{tmp_path.name}/resume-01"
            assert summary["prepared_context"]["comparison_states"] == {"compared": 1}
            assert summary["prepared_context"]["largest_increase"]["from_request"] == change["from_request"]
            body = summary["largest_wire_request"]
            measured = summary["largest_measured_wire_request"]
            assert measured["bytes"] == body["bytes"] == measured["wire_size"]["total_bytes"]
            assert measured["wire_size"]["history_bytes"]["tool_results"] > 0
            assert (body["capture"], body["attempt"], body["exchange"]) == (f"{tmp_path.name}/resume-01", 1, 1)
            assert body["bytes"] == after["http"]["requests"][0]["byte_count"]
            assert body["retention_state"] == "complete"
            assert all(text not in json.dumps(summary) for text in (
                "Run the verifier.", correction, "verified shell receipt", "private grader details",
            ))
            capture.rename(capture.with_suffix(".saved"))
            gap = report_trial(tmp_path, workspace)
            first, second = gap["model_requests"]
            assert gap["captures"][0]["state"] == "missing" and not first["provider_attempts"]
            assert gap["captures"][0]["workspace_grade"] == grade
            assert first["provider_checkpoint"] == retained_transfer
            assert first["receipt"]["state"] == "settled" and gap["tool_outcomes"] == {"succeeded": 1}
            assert "cross_capture_context" not in second["provider_attempts"][0]
            assert second["context_change"] == change
            gap_summary = report_trial(tmp_path, workspace, summary=True)
            assert "draft_comparisons" not in gap_summary
            assert gap_summary["request_transitions"] == usage_timing
            assert gap_summary["provider_latency"] == latency
            assert gap_summary["metrics"] == summary["metrics"] and gap_summary["tools"] == summary["tools"]
            assert gap_summary["first_visible_text"] == summary["first_visible_text"]
            assert gap_summary["coverage"]["linked_requests"] == 1
            assert gap_summary["coverage"]["matching_retained_requests"] == 1
            assert gap_summary["prepared_context"]["first"] == gap_summary["prepared_context"]["last"]
            with journal.transaction(write=True) as db:
                db.execute("DELETE FROM provider_first_stream_text WHERE stream=? AND attempt_seq=?",
                           (identifier, second["receipt"]["request_sequence"]))
            recovered_trial = report_trial(tmp_path, workspace)
            [opening, final] = recovered_trial["model_requests"]
            assert "first_visible_text" not in opening and final["receipt"]["first_stream_text_ns"] is None
            observed = final["first_visible_text"]
            assert observed["source"] == "trace_host_attempt" and observed["capture"] == "resume-01"
            assert observed["elapsed_ns"] > 0 and observed["host_attempt"] == 1
            recovered_summary = report_trial(tmp_path, workspace, summary=True)
            recover_sources = recovered_summary["first_visible_text"]["by_source"]
            assert recover_sources["journal_dispatch"] == {"measured": 0, "longest": None}
            assert recover_sources["trace_host_attempt"]["longest"] == {
                **observed, "request_sequence": final["start"]["at"], "step": final["start"]["step"],
            }
            assert recovered_summary["metrics"]["first_text_p50_ns"]["value"] is None
            resume_capture.rename(resume_capture.with_suffix(".saved"))
            duplicate.unlink()
            assert report_trial(tmp_path, workspace, summary=True)["first_visible_text"]["unmeasured"] == 2
    assert len(script.requests) == 2 and not script.failures and calls.read_text() == "once\n"
    events = list(journal.replay(str(workspace), "coding", identifier))
    assert sum(event["kind"] == "effect.started" for event in events) == 1
