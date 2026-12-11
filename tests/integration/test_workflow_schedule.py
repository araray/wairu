"""Qualify the installed worker, daemon, journal and model transport together."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import wairu
from tests.integration.test_workflow_model import RITUAL
from wairu.daemon.client import DaemonClient
from wairu.sessions.schedule_rules import format_due

HOST = """\
import os
import signal
from types import SimpleNamespace

from wairu.cli.main import main
from wairu.sessions import workflow_schedules
from wairu.sessions.journal import JournalWriter, SessionJournal

if "SCHEDULE_CREATE_TIME" in os.environ:
    workflow_schedules.time = SimpleNamespace(time=lambda: int(os.environ["SCHEDULE_CREATE_TIME"]))

record = JournalWriter.record
async def cut_reply(self, command, kind, body, **kwargs):
    if os.getenv("SCHEDULE_CUT") == "model_saved" and kind == "step.finished" and body.get("step") == "ask":
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

append = SessionJournal.append_in_transaction
def cut_delivery(self, db, **kwargs):
    if os.getenv("SCHEDULE_CUT") == "before_cursor" and kwargs["kind"] == "schedule.delivered":
        os.killpg(os.getpid(), signal.SIGKILL)
    return append(self, db, **kwargs)

JournalWriter.record = cut_reply
SessionJournal.append_in_transaction = cut_delivery
main()
"""


def test_workflow_webhook_survives_worker_restart_and_destination_change(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from tests.integration.test_ritual_workflow import RITUAL as PATCH_RITUAL
    from wairu.cli.main import app
    from wairu.sessions import workflow_notifications

    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(tmp_path))
    (root / "source.txt").write_text("Private report text.\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "check.ritual.yaml").write_text("""\
id: team/check
steps:
  - id: check
    wairu:
      tool: files.read_file_lines
      arguments: {path: source.txt}
      exports: [text]
""")
    (overlay / "rituals" / "update-note.ritual.yaml").write_text(PATCH_RITUAL)
    (root / "note.txt").write_text("original\n")
    (root / "status.txt").write_text("READY\n")
    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"replacement":"approved change"}')
    config = tmp_path / "wairu.toml"
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    clock = [1800000000]
    monkeypatch.setattr(workflow_notifications, "time", SimpleNamespace(time=lambda: clock[0]))
    requests = []
    replies = [503, 204]

    class Receiver(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Idempotency-Key"), body))
            self.send_response(replies.pop(0) if replies else 204)
            self.end_headers()

    runner = CliRunner()

    def workflow(*args):
        result = runner.invoke(app, ["--config", str(config), "workflow", *args])
        assert result.exit_code == 0, (result.output, result.exception)
        assert "private-fixture-hook" not in result.output
        return json.loads(result.stdout) if result.stdout else None

    def cli(*args):
        return workflow("schedule", *args)

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            url = f"{base}/private-fixture-hook"
            monkeypatch.setenv("WAIRU_FIXTURE_HOOK", url)
            first = cli("create", "team/check", "--at", "2020-01-01T00:00:00Z", "--webhook-env", "WAIRU_FIXTURE_HOOK")
            schedule = first["id"]
            assert cli("notifications", schedule) == [] and requests == []
            run = cli("worker", "--once")
            assert run["state"] == "completed"
            pending, = cli("notifications", schedule)
            assert pending["state"] == "retrying" and pending["http_status"] == 503 and pending["attempts"] == 1

            clock[0] = pending["next_retry_utc"]
            monkeypatch.setenv("WAIRU_FIXTURE_HOOK", f"{base}/changed")
            assert cli("worker", "--once") is None
            waiting, = cli("notifications", schedule)
            assert waiting["state"] == "waiting_for_destination" and len(requests) == 1

            clock[0] = waiting["next_retry_utc"]
            monkeypatch.setenv("WAIRU_FIXTURE_HOOK", url)
            assert cli("worker", "--once") is None
            delivered, = cli("notifications", schedule)
            assert delivered["state"] == "delivered" and delivered["attempts"] == 2
            assert cli("worker", "--once") is None
            assert requests == [("/private-fixture-hook", run["id"], {
                "schema": "wairu.workflow.notification.v1", "run_id": run["id"], "schedule_id": schedule,
                "outcome": "completed", "due_utc": first["next_due_utc"],
            })] * 2

            next_schedule = cli("create", "team/check", "--at", "2020-01-01T00:00:01Z",
                                "--webhook-env", "WAIRU_FIXTURE_HOOK")
            monkeypatch.delenv("WAIRU_FIXTURE_HOOK")
            assert cli("worker", "--once")["state"] == "completed"
            cleared = cli("notify", next_schedule["id"], "--revision", str(next_schedule["revision"]), "--clear")
            assert "webhook" not in cleared
            revoked, = cli("notifications", next_schedule["id"])
            assert revoked["state"] == "revoked" and revoked["attempts"] == 0
            assert len(requests) == 2

            monkeypatch.setenv("WAIRU_FIXTURE_HOOK", url)
            clock[0] = int(time.time())
            replies.append(503)
            scheduled_patch = cli(
                "create", "team/update-note", "--at", "2020-01-01T00:00:02Z", "--inputs", str(inputs),
                "--webhook-env", "WAIRU_FIXTURE_HOOK", "--notify-approvals",
            )
            run = cli("worker", "--once")
            assert run["state"] == "awaiting_approval"
            offer = run["steps"]["patch"]
            terminal, alert = cli("notifications", scheduled_patch["id"])
            assert terminal["state"] == "pending" and alert["state"] == "retrying"
            assert alert["run_id"] == run["id"] and alert["notification_id"] != run["id"]
            assert requests[-1] == ("/private-fixture-hook", alert["notification_id"], {
                "schema": "wairu.workflow.approval_notification.v1", "run_id": run["id"],
                "schedule_id": scheduled_patch["id"], "outcome": "awaiting_approval",
                "due_utc": scheduled_patch["next_due_utc"], "approval_expires_utc": offer["approval_expires_at"],
            })
            workflow("decide", run["id"], offer["approval"], "approve")
            clock[0] = alert["next_retry_utc"]
            assert cli("worker", "--once")["state"] == "completed"
            terminal, alert = cli("notifications", scheduled_patch["id"])
            assert terminal["state"] == "delivered"
            assert alert["state"] == "skipped" and alert["last_result"] == "approval_resolved"
            assert [request[1] for request in requests[2:]] == [alert["notification_id"], run["id"]]
            assert (root / "note.txt").read_text() == "approved change\n"
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.skipif(os.name != "posix", reason="exercises the daemon and cold process recovery")
@pytest.mark.parametrize("recurrence", ["once", "cron", "rrule"])
def test_scheduled_ritual_recovers_between_daemon_and_standalone_worker(tmp_path, monkeypatch, recurrence):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            packet = next(m["content"] for m in body["messages"] if m["role"] == "user")
            assert '"evidence":"Scheduled evidence."' in packet and body.get("stream")
            assert not body.get("tools") and body["model"] == fixture.MODEL
            return "Checked by the scheduled reviewer."

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "evidence.txt").write_text("Scheduled evidence.\n")
    note = root / "note.txt"
    note.write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = overlay / "rituals" / "summarize.ritual.yaml"
    ritual.write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + HOST)
    harness.chmod(0o700)
    trace_dir = tmp_path / "private scheduled traces"
    trace_dir.mkdir()
    tracing = ("--model-trace-dir", str(trace_dir), "--trace-model-http-bodies", "10")

    script = Script()
    with (
        fixture.serve(script) as endpoint,
        tempfile.TemporaryDirectory(prefix="wairu-ritual-") as ipc,
    ):
        socket_path = Path(ipc) / "wairu.sock"
        pid_file = Path(ipc) / "wairu.pid"
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(
                f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
                f"\n[wairu.daemon]\nsocket_path={json.dumps(str(socket_path))}\n"
                f"pid_file={json.dumps(str(pid_file))}\nworkflow_poll_seconds=1\n"
            )
        flags = ["--config", str(config)]
        schedule = ("workflow", "schedule")

        def cli(*args, status=0, cut=None, creation_time=None):
            child_env = {**env, **({"SCHEDULE_CUT": cut} if cut else {})}
            if creation_time is not None:
                child_env["SCHEDULE_CREATE_TIME"] = str(creation_time)
            code, expired, stdout, stderr = fixture.invoke(
                harness, [*flags, *args], child_env, root, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "80")["budget_id"]
        authority = (
            "team/summarize",
            "--model-route",
            f"deepseek/{fixture.MODEL}",
            "--budget",
            budget,
        )
        plan = cli("workflow", "plan", *authority)
        due = int(time.time()) - 1
        if recurrence == "cron":
            due = due // 60 * 60
            moment = datetime.fromtimestamp(due, timezone.utc)
            timing = ("--cron", f"{moment.minute} {moment.hour} {moment.day} {moment.month} *", "--timezone", "UTC")
        elif recurrence == "rrule":
            moment = datetime.fromtimestamp(due, timezone.utc)
            timing = ("--rrule", f"DTSTART:{moment:%Y%m%dT%H%M%SZ}\nRRULE:FREQ=MONTHLY;COUNT=1")
        else:
            timing = ("--at", format_due(due))
        preview = cli(*schedule, "preview", *timing, "--from", format_due(due - 1))
        assert preview[0] == format_due(due)
        created = cli(
            *schedule, "create", *authority, *timing, "--expect", plan["sha256"], creation_time=due - 1,
        )
        sid = created["id"]
        assert created["version"] == (1 if recurrence == "once" else 2)
        assert created["last_run"] is None and not script.requests
        cli(*schedule, "worker", "--once", cut="before_cursor", status=-signal.SIGKILL)
        assert cli(*schedule, "show", sid)["last_run"] is None and cli("workflow", "list") == []
        ritual.unlink()

        client = DaemonClient(str(socket_path), timeout=1)

        async def observed(process):
            async with asyncio.timeout(30):
                while process.poll() is None:
                    try:
                        status = await client.status()
                        last = status["workflow_schedules"]["last"]
                        if last and last["schedule_id"] == sid:
                            return status
                    except (ConnectionError, TimeoutError):
                        pass
                    await asyncio.sleep(0.1)
            raise AssertionError("Daemon exited before offering the scheduled workflow")

        argv = [str(harness), *flags, "daemon", "start", "--workflow-schedules", *tracing]
        with subprocess.Popen(
            argv,
            cwd=root,
            env={**env, "SCHEDULE_CUT": "model_saved"},
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            try:
                status = asyncio.run(observed(process))
                last = status["workflow_schedules"]["last"]
                assert (
                    status["running"]
                    and not status["goal_active"]
                    and not status["heartbeat_running"]
                )
                assert (
                    last["state"] == "awaiting_approval"
                    and socket_path.stat().st_mode & 0o777 == 0o600
                )
                run = last["id"]
                pending = cli("workflow", "show", run)
                assert (
                    pending["schedule"]["due_utc"] == due
                    and pending["plan"] == plan
                    and pending["claimed"]
                )
                assert not script.requests and note.read_text() == "Pending\n"
                assert not list(trace_dir.iterdir())
                assert asyncio.run(client.pause())
                approved = cli(
                    "workflow", "decide", run, pending["steps"]["ask"]["approval"], "approve"
                )
                assert approved["steps"]["ask"]["state"] == "approved"
                assert not script.requests and asyncio.run(client.status())["paused"]
                assert asyncio.run(client.resume())
                stdout, stderr = process.communicate(timeout=45)
                assert process.returncode == -signal.SIGKILL, (stdout + stderr).decode(
                    errors="replace"
                )
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)

        assert len(script.requests) == 1 and not script.failures
        captured = cli("workflow", "traces", run, "ask")
        [available] = captured["captures"]
        assert available["state"] == "available" and Path(available["path"]).parent == trace_dir
        prompt = cli("trace", "prompt", available["path"], "1", "1")
        assert prompt["state"] == "readable" and "Scheduled evidence." in json.dumps(prompt)
        recovered = cli(*schedule, "worker", "--once", *tracing)
        assert recovered["id"] == run and recovered["steps"]["ask"]["state"] == "succeeded"
        patch = recovered["steps"]["write"]
        assert patch["state"] == "awaiting_approval" and note.read_text() == "Pending\n"
        assert cli(*schedule, "worker", "--once") is None
        cli("workflow", "decide", run, patch["approval"], "approve")
        assert cli(*schedule, "worker", "--once")["state"] == "completed"
        assert note.read_text() == "Checked by the scheduled reviewer.\n"
        assert len(script.requests) == 1 and not script.failures
        assert cli("workflow", "traces", run, "ask") == captured
        (attempt,) = cli("budget", "show", budget, "--attempts")["attempts"]
        assert attempt["state"] == "settled"
        assert [event["kind"] for event in cli(*schedule, "history", sid)] == [
            "schedule.opened",
            "schedule.delivered",
        ]
