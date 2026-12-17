"""Qualify typed model steps through the installed CLI, ledger and native SDK."""

import importlib.util
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/summarize
steps:
  - id: read
    wairu:
      tool: files.read_file_lines
      arguments: {path: evidence.txt}
      exports: [text]
  - id: ask
    wairu:
      tool: model.ask
      arguments:
        instruction: Summarize the supplied evidence in one sentence.
        evidence: {step: read, output: text}
      exports: [text, model, completion_tokens]
  - id: write
    wairu:
      tool: files.patch_file
      arguments:
        path: note.txt
        old_string: Pending
        new_string: {step: ask, output: text}
"""

CLI = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.spending import BudgetGuard
from wairu.sessions.swarm_scheduling import RouteScheduler
from pathlib import Path

if startup := os.getenv("WORKFLOW_MODEL_STARTUP_LOG"):
    from llmcore.providers.manager import ProviderManager

    initialize = ProviderManager._initialize_configured_provider
    def record_provider(self, name, *args, **kwargs):
        with open(startup, "a", encoding="utf-8") as log:
            log.write(name + "\\n")
        return initialize(self, name, *args, **kwargs)
    ProviderManager._initialize_configured_provider = record_provider

record = JournalWriter.record
async def cut_reply(self, command, kind, body, **kwargs):
    cut = os.getenv("MODEL_CUT")
    if cut == "after_reply" and kind == "step.finished" and body.get("step") == "ask":
        os.killpg(os.getpid(), signal.SIGKILL)
    sequence = await record(self, command, kind, body, **kwargs)
    if cut == "after_retry" and kind == "step.model_retry_authorized":
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "after_resend_denial" and kind == "step.recovery_pending" and body.get("step") == "ask":
        service = body["service"]
        if service["attempt_number"] == 2 and "budget_denial" in service:
            os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

poll = RouteScheduler.poll
def cut_while_queued(self, token, owner, provider, model):
    delay = poll(self, token, owner, provider, model)
    if os.getenv("MODEL_CUT") == "while_queued" and delay and delay > 0:
        os.killpg(os.getpid(), signal.SIGKILL)
    return delay

admit = BudgetGuard.admit
async def cut_after_admission(self, attempt, quote):
    await admit(self, attempt, quote)
    if os.getenv("MODEL_CUT") == "after_admission":
        os.killpg(os.getpid(), signal.SIGKILL)

JournalWriter.record = cut_reply
RouteScheduler.poll = cut_while_queued
BudgetGuard.admit = cut_after_admission
if marker := os.getenv("MODEL_WIRE_PID"):
    Path(marker).write_text(str(os.getpid()))
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery across process cuts")
@pytest.mark.parametrize(("funded_cut", "route_drift"), [
    pytest.param(None, False, id="manual"),
    pytest.param("after_reply", False, id="budget-saved-reply"),
    pytest.param("after_admission", False, id="budget-unconfirmed"),
    pytest.param("after_reply", True, id="budget-resend-route"),
])
def test_workflow_model_recovers_a_selected_resend_without_replacing_the_original_charge(tmp_path, funded_cut, route_drift):
    from benchmarks import replacement as fixture
    from llmcore.routing.reservations import SpendQuote
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.schedule_rules import format_due
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows

    workspace, grimoire = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    evidence = workspace / "evidence.txt"
    evidence.write_text("The gate passed.\n")
    note = workspace / "note.txt"
    note.write_text("Pending\n")
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "summarize.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    pid = tmp_path / "provider-workflow.pid"
    trace_dir = tmp_path / "model traces"
    trace_dir.mkdir()
    tracing = ("--model-trace-dir", str(trace_dir), "--trace-http", "--trace-context")

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures, self.bodies = [], [], []

        def answer(self, body):
            assert body["stream"] and not body.get("tools") and body["max_tokens"] == 80
            assert any('"evidence":"The gate passed."' in (row.get("content") or "") for row in body["messages"])
            self.bodies.append(body)
            if len(self.bodies) == 1:
                os.killpg(int(pid.read_text()), signal.SIGKILL)
                return None
            assert self.bodies == [body, body]
            return "Verified gate."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        config.write_text(config.read_text() + f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n")

        def cli(*args, status=0, cut=None, wire=False, raw=False):
            child = {**env}
            if cut:
                child["MODEL_CUT"] = cut
            if wire:
                child["MODEL_WIRE_PID"] = str(pid)
            code, expired, out, err = fixture.invoke(harness, [*flags[:2], *args], child, workspace, 120)
            assert not expired and code == status and not script.failures, (out, err, code, script.failures)
            return out.decode() if raw else json.loads(out) if out and status in {0, 1} else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "80")["budget_id"]
        choices = ("team/summarize", "--budget", budget, "--model-route", f"deepseek:{fixture.MODEL}?effort=high")
        worker = ("workflow", "schedule", "worker", "--once")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        schedules = WorkflowSchedules(Workflows(journal, workspace))
        if funded_cut:
            cli("workflow", "schedule", "create", *choices, "--at", format_due(int(time.time()) - 1))
            opened = cli(*worker)
            run, offer = opened["id"], opened["steps"]["ask"]
        else:
            run = cli("workflow", "open", *choices)["id"]
            offer = cli("workflow", "run", run)["steps"]["ask"]
        cli("workflow", "decide", run, offer["approval"], "approve")
        cli("workflow", "run", run, *tracing, wire=True, status=-signal.SIGKILL)
        parked = cli("workflow", "run", run, status=1)
        assert parked["state"] == "recovery_pending"
        assert parked["steps"]["write"]["state"] == "pending"
        original = parked["steps"]["ask"]["service"]
        assert original["attempt"] == offer["call_id"]
        assert original["retry_number"] == 1 and original["spend_state"] == "started"
        snapshot = cli("workflow", "watch", run, "--step", "ask", "--once", "--json")["steps"][0]
        assert snapshot["model_recovery"] == original
        if not funded_cut and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [str(harness), *flags[:2], "workflow", "attach", run],
                {**env, "TERM": "xterm-256color"},
                [(b"Recovery pending", b"\x1b[B"), (b"--retry-model ask:1", b"\x11")],
                cwd=workspace, dimensions=(28, 104), line_input=False, visible=True,
            )
        [held] = cli("budget", "show", budget, "--attempts")["attempts"]
        assert held["state"] == "started" and len(script.requests) == 1
        cli("workflow", "run", run, "--retry-model", "ask:2", status=2)
        retry = ("--retry-model", "ask:1")
        cli("workflow", "run", run, *retry, *tracing, cut="after_retry", status=-signal.SIGKILL)
        authorized = cli("workflow", "run", run, status=1)["steps"]["ask"]["service"]
        assert authorized["attempt_number"] == 2 and authorized["retry_number"] == 1
        assert authorized["spend_state"] is None and len(script.requests) == 1

        if funded_cut:
            held_by_peer = ledger.status(budget)["available"] - 1_000
            ledger.reserve(budget, "background", "hold",
                           SpendQuote("fixture", "background", "fixture", held_by_peer, 1, 1, 0))
            assert schedules.due(int(time.time())) == []
            cli("workflow", "run", run, *retry, cut="after_resend_denial", status=-signal.SIGKILL)
            assert len(schedules.due(int(time.time()))) == 1
            waiting = cli(*worker)
            waiting_step = waiting["steps"]["ask"]
            denial = waiting_step["service"]["budget_denial"]
            assert waiting["yielded"].get("waiting_budget_funds") == {budget: denial["required_nusd"]}
            assert waiting_step["reason"] == "model_budget_wait" and denial["available_nusd"] == 1_000
            assert waiting_step["service"] == {**authorized, "budget_denial": denial}
            assert schedules.due(int(time.time())) == [] and len(script.requests) == 1
            assert "Resend authorized for attempt 1" in cli(
                "workflow", "watch", run, "--step", "ask", "--once", raw=True,
            )
            if funded_cut == "after_reply" and importlib.util.find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(harness), *flags[:2], "workflow", "attach", run], {**env, "TERM": "xterm-256color"},
                    [(b"Recovery pending", b"\x1b[B"),
                     ((b"Resend authorized for attempt 1", b"Available $0.000001"), b"\x11")],
                    cwd=workspace, dimensions=(31, 114), line_input=False, visible=True,
                )
            ledger.extend(budget, 10**9 + 1_000)
            rechecked = cli(*worker)["steps"]["ask"]["service"]
            assert rechecked["attempt"] == authorized["attempt"] and rechecked["budget_denial"]["available_nusd"] == 2_000
            assert schedules.due(int(time.time())) == [] and len(script.requests) == 1
            assert len(ledger.status(budget, attempts=True)["attempts"]) == 2
            evidence.write_text("Workspace text changed after approval.\n")
            ledger.transition_reserved(budget, "background", "hold", release=True)
            assert len(schedules.due(int(time.time()))) == 1
            if route_drift:
                pinned = config.read_text()
                config.write_text(pinned.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
                blocked = cli(*worker)
                stopped = blocked["steps"]["ask"]
                assert stopped["reason"] == "model_destination_changed" and stopped["recovery_pending"]
                assert stopped["service"] == rechecked and stopped["approval"] == offer["approval"]
                assert schedules.due(int(time.time())) == [] and cli(*worker) is None and len(script.requests) == 1
                config.write_text(pinned)
                cli("workflow", "run", run, *tracing, cut=funded_cut, status=-signal.SIGKILL)
            else:
                cli(*worker, *tracing, cut=funded_cut, status=-signal.SIGKILL)
            assert len(schedules.due(int(time.time()))) == 1
            assert len(script.requests) == (1 if funded_cut == "after_admission" else 2)
        else:
            enrolled = config.read_text()
            config.write_text(enrolled.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
            refused = cli("workflow", "run", run, *retry, status=1)["steps"]["ask"]
            assert refused["reason"] == "model_destination_changed"
            assert len(script.requests) == 1
            config.write_text(enrolled)
            evidence.write_text("Workspace text changed after approval.\n")
            cli("workflow", "run", run, *retry, *tracing, cut="after_reply", status=-signal.SIGKILL)
            assert len(script.requests) == 2

    finished = cli(*worker) if funded_cut else cli("workflow", "run", run)
    result = finished["steps"]["ask"]
    attempts = [row for row in cli("budget", "show", budget, "--attempts")["attempts"] if row["id"] != "hold"]
    assert attempts[0] == held and len(attempts) == 2 and attempts[1]["owner"] == held["owner"]
    events = list(journal.replay(str(workspace), "workflow", run))
    [authorization] = [row for row in events if row["kind"] == "step.model_retry_authorized"]
    assert result["model_attempt"]["sequence"] == authorization["seq"]
    assert schedules.due(int(time.time())) == []
    if funded_cut == "after_admission":
        assert result["state"] == "running" and result["reason"] == "model_reply_missing"
        assert result["service"] == {
            **authorized, "spend_state": "started", "retry_number": 2,
        }
        assert attempts[1]["state"] == "started" and len(script.requests) == 1
        assert finished["steps"]["write"]["state"] == "pending" and note.read_text() == "Pending\n"
        return

    assert result["state"] == "succeeded" and result["recovery"] == "saved_completion"
    assert result["service"]["attempt"] == authorized["attempt"]
    assert result["outputs"]["text"] == "Verified gate."
    assert finished["steps"]["write"]["state"] == "awaiting_approval" and note.read_text() == "Pending\n"
    assert attempts[1]["state"] == "settled"
    [start] = [row for row in events if row["kind"] == "step.started" and row["body"]["step"] == "ask"]
    traces = cli("workflow", "traces", run, "ask")["captures"]
    assert len(traces) == 2 and all(entry["state"] == "available" for entry in traces)
    assert [entry["start_sequence"] for entry in traces] == [
        authorization["seq"], start["seq"],
    ]
    assert len(script.requests) == 2


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("runtime_block", [None, "route", "credentials"], ids=["budget", "route", "credentials"])
def test_scheduled_model_waits_for_its_shared_budget_extension(tmp_path, runtime_block):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.schedule_rules import format_due
    from wairu.sessions.spending import BudgetLedger, format_usd
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows

    workspace, overlay = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("The gate passed.\n")
    (workspace / "note.txt").write_text("Pending\n")
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "summarize.ritual.yaml").write_text(RITUAL)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"] and body["max_tokens"] == 80
            assert any('"evidence":"The gate passed."' in (row.get("content") or "") for row in body["messages"])
            return "Verified gate."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        config.write_text(config.read_text() + f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
        command = [sys.executable, "-B", "-m", "wairu.cli.main", *flags[:2]]

        def cli(*args, status=0, raw=False):
            code, expired, out, err = fixture.invoke(
                command[0], [*command[1:], *args], env, workspace, 120,
            )
            assert not expired and code == status and not script.failures, (out, err, code, script.failures)
            return out.decode() if raw else json.loads(out) if out else None

        budget = cli("budget", "create", "--usd", "0.000001", "--max-output-tokens", "80")["budget_id"]
        cli("workflow", "schedule", "create", "team/summarize", "--budget", budget,
            "--at", format_due(int(time.time()) - 1), "--model-route", f"deepseek:{fixture.MODEL}")
        worker = ("workflow", "schedule", "worker", "--once")
        offered = cli(*worker)
        run = offered["id"]
        step = offered["steps"]["ask"]
        cli("workflow", "decide", run, step["approval"], "approve")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        schedules = WorkflowSchedules(Workflows(journal, workspace))
        if runtime_block == "credentials":
            working_profile = config.read_text()
            config.write_text(working_profile.replace(f'api_key="{fixture.KEY}"\n', ""))
            blocked = cli(*worker)
            pending = blocked["steps"]["ask"]
            assert blocked["state"] == "recovery_pending" and pending["reason"] == "model_client_unavailable"
            assert pending["approval"] == step["approval"]
            assert pending["service"] == {"call_id": step["call_id"], "attempt": step["call_id"],
                                          "attempt_number": 1, "spend_state": None}
            assert blocked["steps"]["write"]["state"] == "pending"
            assert schedules.due(int(time.time())) == [] and not script.requests
            assert ledger.status(budget, attempts=True)["attempts"] == []
            config.write_text(working_profile)
            parked = cli("workflow", "run", run, status=1)
        else:
            parked = cli(*worker)
        assert parked["state"] == "recovery_pending" and parked["steps"]["write"]["state"] == "pending"
        waiting = parked["steps"]["ask"]
        assert waiting["reason"] == "model_budget_wait"
        assert parked["yielded"]["waiting_budget_extensions"] == {budget: 1_000}
        denial = waiting["service"]["budget_denial"]
        assert denial == {
            "scope": "workspace", "limit_nusd": 1_000, "available_nusd": 1_000,
            "required_nusd": denial["required_nusd"], "held_nusd": 0, "settled_nusd": 0,
        }
        assert denial["required_nusd"] > 1_000 and "retry_number" not in waiting["service"]
        watch = ("workflow", "watch", run, "--step", "ask", "--once")
        assert cli(*watch, "--json")["steps"][0]["budget_denial"] == denial
        report = cli(*watch, raw=True)
        assert f"needs {format_usd(denial['required_nusd'])} reserved" in report
        assert "$0.000001 available" in report
        if importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [*command, "workflow", "attach", run], {**env, "TERM": "xterm-256color"},
                [(b"Recovery pending", b"\x1b[B"), ((b"Shared budget", b"Available $0.000001"), b"\x11")],
                cwd=workspace, dimensions=(30, 110), line_input=False, visible=True,
            )
        assert schedules.due(int(time.time())) == [] and not script.requests
        decoy = ledger.create(1_000, 80)
        ledger.extend(decoy, 10**9)
        ledger.extend(budget, council_output_limit=100)
        assert schedules.due(int(time.time())) == []
        cli("budget", "extend", budget, "--usd", "0.000002")
        again = cli(*worker)
        assert again["id"] == run and again["yielded"]["waiting_budget_extensions"] == {budget: 2_000}
        assert schedules.due(int(time.time())) == []
        assert ledger.status(budget, attempts=True)["attempts"] == [] and not script.requests
        cli("budget", "extend", budget, "--usd", format_usd(denial["required_nusd"]).removeprefix("$"))
        if runtime_block == "route":
            pinned = config.read_text()
            config.write_text(pinned.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
            blocked = cli(*worker)
            stopped = blocked["steps"]["ask"]
            assert stopped["reason"] == "model_destination_changed" and stopped["recovery_pending"]
            assert stopped["service"] == again["steps"]["ask"]["service"]
            assert "waiting_budget_funds" not in blocked["yielded"]
            assert schedules.due(int(time.time())) == [] and cli(*worker) is None
            assert ledger.status(budget, attempts=True)["attempts"] == [] and not script.requests
            assert "Approved model destination changed" in cli(*watch, raw=True)
            config.write_text(pinned)
            finished = cli("workflow", "run", run)
        else:
            finished = cli(*worker)
        recovered = finished["steps"]["ask"]
        assert finished["id"] == run and recovered["state"] == "succeeded"
        assert recovered["approval"] == step["approval"] and recovered["service"]["attempt"] == step["call_id"]
        assert recovered["recovery"] == "unadmitted_request_dispatched"
        assert finished["steps"]["write"]["state"] == "awaiting_approval"
        assert (workspace / "note.txt").read_text() == "Pending\n"
        attempts = ledger.status(budget, attempts=True)["attempts"]
        assert len(attempts) == len(script.requests) == 1 and attempts[0]["state"] == "settled"
        assert schedules.due(int(time.time())) == []


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_model_binds_spend_saved_response_destination_and_patch_approval(
    tmp_path, monkeypatch
):
    pytest.importorskip("openai")
    from llmcore.api import LLMCore

    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.workflow_model_observation import format_workflow_model_activity
    from wairu.sessions.workflow_views import workflow_graph
    from wairu.sessions.workflows import Workflows

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.entered = threading.Event()
            self.release = threading.Event()

        def answer(self, body):
            user = next(
                message["content"] for message in body["messages"] if message["role"] == "user"
            )
            if (
                not body.get("stream")
                or not body.get("stream_options", {}).get("include_usage")
                or body.get("tools")
                or body.get("model") != fixture.MODEL
                or body.get("thinking") != {"type": "enabled"}
                or body.get("reasoning_effort") != "high"
                or body.get("max_tokens") != 80
                or '"evidence":"The gate passed."' not in user
                or '"instruction":' not in user
            ):
                raise ValueError("The workflow did not send the approved bounded text request")
            if not self.entered.is_set():
                def wait_for_watch():
                    self.entered.set()
                    if not self.release.wait(25):
                        raise ValueError("Timed out waiting for workflow observation")
                    return "Verified gate."

                return wait_for_watch
            return "Verified gate."

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "evidence.txt").write_text("The gate passed.\n")
    note = root / "note.txt"
    note.write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "summarize.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    trace_dir = tmp_path / "private model traces"
    trace_dir.mkdir()
    tracing = ("--model-trace-dir", str(trace_dir), "--trace-context", "--trace-model-http-bodies", "10")

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
            stream.write(f'\n[providers.unrelated]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                         f'base_url="{endpoint}/unrelated/v1"\ndefault_model="{fixture.MODEL}"\n')
        enrolled_config = config.read_text()
        scoped = getattr(LLMCore, "supports_scoped_provider_startup", False)
        offline = scoped and getattr(LLMCore, "supports_optional_default_provider", False)
        dispatch_startup = tmp_path / "model-dispatch-startup.out"
        recovery_startup = tmp_path / "model-recovery-startup.out"

        def cli(*args, status=0, cut=None, cwd=root, json_lines=False, startup=None):
            child = {**env, **({"MODEL_CUT": cut} if cut else {})}
            if startup is not None:
                child["WORKFLOW_MODEL_STARTUP_LOG"] = str(startup)
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, cwd, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            if json_lines:
                return [json.loads(line) for line in stdout.splitlines()]
            return json.loads(stdout) if stdout else None

        def open_model(budget, **kwargs):
            return cli(
                "workflow",
                "open",
                "team/summarize",
                "--model-route",
                f"deepseek:{fixture.MODEL}?effort=high",
                "--budget",
                budget,
                **kwargs,
            )

        def approve_model(budget):
            run = open_model(budget)["id"]
            pending = cli("workflow", "run", run, *tracing)
            record = pending["steps"]["ask"]
            assert (
                record["state"] == "awaiting_approval"
                and pending["steps"]["write"]["state"] == "pending"
            )
            assert record["request"]["arguments"]["evidence"] == "The gate passed."
            assert record["request"]["model"]["budget"] == budget
            assert record["request"]["model"]["target"] == f"deepseek:{fixture.MODEL}#deepseek?effort=high"
            cli("workflow", "decide", run, record["approval"], "approve")
            return run, record

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "80")["budget_id"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        store = Workflows(journal, root)
        cli("workflow", "plan", "team/summarize", status=2)
        run, record = approve_model(budget)
        assert not script.requests and note.read_text() == "Pending\n" and not list(trace_dir.iterdir())

        def watch(workflow):
            report = cli("workflow", "watch", workflow, "--step", "ask", "--once", "--json")
            assert all(text not in json.dumps(report) for text in ("The gate passed.", "Verified gate.", "instruction"))
            return report, report["steps"][0]

        with ThreadPoolExecutor(max_workers=1) as executor:
            host = executor.submit(cli, "workflow", "run", run, *tracing, cut="after_reply",
                                   status=-signal.SIGKILL, startup=dispatch_startup)
            try:
                assert script.entered.wait(15)
                live, ask = watch(run)
                assert live["coordinator_active"] and ask["state"] == "running"
                activity = ask["model_activity"]
                provider = activity["provider"]
                assert activity["call_id"] == record["call_id"]
                assert activity["approval_sequence"] < activity["start_sequence"] <= live["through_seq"]
                assert "settled_usage" not in activity
                [route] = provider["routes"]
                assert route["outcome"] == "unconfirmed" and route["model"] == fixture.MODEL
                assert route["http"]["exchanges"] == [{"exchange": 1, "outcome": "unconfirmed"}]
                prepared = route["prepared_context"]
                assert prepared["messages"] > 0 and prepared["tools"] == 0
                assert 0 < prepared["estimated_input_tokens"] < prepared["context_capacity_tokens"]
                budget_fields = route["context_packing"]["estimated_budget"]
                assert budget_fields["final_token_count"] == prepared["estimated_input_tokens"]
                assert any("Estimated context tokens" in line for line in format_workflow_model_activity(activity))
                graph = workflow_graph(store, run, shared=True)
                assert graph["steps"]["ask"]["model_activity"] == activity
                assert "model_trace_available" not in graph["steps"]["ask"]
                [_, *frames] = cli("workflow", "watch", run, "--step", "ask", "--recorded-captures",
                                   "--once", "--json", json_lines=True)
                assert "The gate passed." not in json.dumps(frames)
                [observed] = [row for row in frames if row["type"] == "watch.trace_state"]
                assert observed["state"] == "following"
                assert all(row["call_id"] == record["call_id"] and row["link"] == "verified"
                           and row["attempt_at"] == activity["start_sequence"] for row in frames)
                [selector] = [row["trace"]["request_text_candidate"] for row in frames
                              if "request_text_candidate" in row.get("trace", {})]
                path = Path(observed["path"])
                assert path.parent == trace_dir and path.stat().st_mode & 0o777 == 0o600
                catalog = cli("workflow", "traces", run, "ask")
                [entry] = catalog["captures"]
                assert entry["path"] == str(path) and entry["run_id"] == observed["run_id"]
                assert catalog["call_id"] == record["call_id"] and catalog["approval_sequence"] == activity["approval_sequence"]
            finally:
                script.release.set()
            host.result()
        interrupted, ask = watch(run)
        assert not interrupted["coordinator_active"] and ask["state"] == "running"
        saved_provider = ask["model_activity"]["provider"]
        [finished_route] = saved_provider["routes"]
        assert finished_route["outcome"] == "returned" and finished_route["http"]["exchanges"][0]["status_code"] == 200
        assert finished_route["context_packing"] == route["context_packing"]
        body = cli("trace", "prompt", str(path), selector["attempt"], str(selector["exchange"]))
        assert body["state"] == "readable" and "The gate passed." in json.dumps(body)
        wire = tmp_path / "captured-request.json"
        receipt = cli("trace", "body", str(path), selector["attempt"], str(selector["exchange"]),
                      "--direction", "request", "--output", str(wire))
        assert receipt["state"] == "complete" and json.loads(wire.read_bytes()) == script.requests[0]["body"]
        assert all(secret not in path.read_text() for secret in ("The gate passed.", fixture.KEY))
        shared = tmp_path / "shared-model-trace.jsonl"
        cli("trace", "export", str(path), "--output", str(shared))
        assert all(private not in shared.read_text() for private in (
            run, record["call_id"], str(path), "The gate passed.", fixture.KEY,
        ))
        cli("workflow", "traces", run, "ask", status=2, cwd=tmp_path)
        other_workspace = cli("trace", "prompt", str(path), selector["attempt"], str(selector["exchange"]), cwd=tmp_path)
        assert other_workspace["state"] == "capture_unavailable"
        [attempt] = cli("budget", "show", budget, "--attempts")["attempts"]
        assert (
            attempt["id"] == record["call_id"]
            and attempt["state"] == "settled"
            and len(script.requests) == 1
        )
        assert attempt["owner"] == f"workflow/{run}/{record['call_id']}"

        # A shifted endpoint prevents new sends but cannot erase already proved bytes.
        drift_run, _ = approve_model(budget)
        moved_config = enrolled_config.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1")
        config.write_text(moved_config.replace(f'api_key="{fixture.KEY}"\n', "", 1) if offline else moved_config)
        recovered = cli("workflow", "run", run, *tracing, startup=recovery_startup)
        if scoped:
            assert dispatch_startup.read_text(encoding="utf-8").splitlines() == ["deepseek"]
        if offline:
            assert not recovery_startup.exists()
        config.write_text(moved_config)
        model = recovered["steps"]["ask"]
        assert (
            model["recovery"] == "saved_completion" and model["outputs"]["text"] == "Verified gate."
        )
        assert (
            model["service"]["destination_revision"]
            == record["request"]["model"]["destination_revision"]
        )
        assert (
            model["outputs"]["completion_tokens"] == 5
            and model["service"]["attempt"] == attempt["id"]
        )
        assert len(script.requests) == 1 and cli("budget", "show", budget, "--attempts")[
            "attempts"
        ] == [attempt]
        _, ask = watch(run)
        assert ask["state"] == "succeeded" and ask["model_activity"]["provider"] == saved_provider
        assert ask["model_activity"]["settled_usage"]["completion_tokens"] == 5
        assert list(trace_dir.iterdir()) == [path]
        if importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [str(harness), "--config", str(config), "workflow", "attach", run],
                {**env, "TERM": "xterm-256color"},
                [(b"Awaiting approval", b"\x1b[Bl"), (b"F9 request text", b"\x1b[20~"),
                 (b"The gate passed.", b"\x1b"), ((b"request text", b"buffered"), b"\x1b"),
                 (b"Prepared input", b"\x11")],
                cwd=root, dimensions=(32, 106), line_input=False,
            )
        original = path.rename(path.with_suffix(".original"))
        try:
            path.write_bytes(original.read_bytes())
            path.chmod(0o600)
            [replaced] = cli("workflow", "traces", run, "ask")["captures"]
            assert replaced["run_id"] == entry["run_id"] and replaced["state"] == "unavailable"
        finally:
            original.replace(path)
        drift = cli("workflow", "run", drift_run, status=1)
        assert (
            drift["steps"]["ask"]["reason"] == "model_destination_changed"
            and len(script.requests) == 1
        )

        config.write_text(enrolled_config)
        patch = recovered["steps"]["write"]
        assert (
            patch["state"] == "awaiting_approval" and "+Verified gate." in patch["request"]["diff"]
        )
        assert note.read_text() == "Pending\n"
        cli("workflow", "decide", run, patch["approval"], "approve")
        completed = cli("workflow", "run", run)
        assert completed["state"] == "completed" and note.read_text() == "Verified gate.\n"

        note.write_text("Pending\n")
        fresh, fresh_offer = approve_model(budget)
        workspace = str(root)
        scheduler = RouteScheduler(journal, workspace)
        peer = JournalWriter(journal, workspace, "peer", "swarm")
        cli("swarm", "capacity", "set", "team", "--limit", "1", "deepseek", "review-alias")

        def tickets(run_id):
            with journal.transaction() as db:
                rows = db.execute("SELECT state FROM swarm_slots WHERE batch=? ORDER BY seq", (run_id,))
                return [row["state"] for row in rows]

        with peer.claim():
            scheduler.start_generation(peer.id, 1)
            holder = scheduler.bind(peer.id, 1, 1, float("inf"))
            assert scheduler.poll("active-swarm", holder, "review-alias", "other-model") == 0
            for expected in (["queued"], ["abandoned", "queued"], ["abandoned", "abandoned", "queued"]):
                cli("workflow", "run", fresh, cut="while_queued", status=-signal.SIGKILL)
                assert tickets(fresh) == expected
                assert len(script.requests) == 1
                assert cli("budget", "show", budget, "--attempts")["attempts"] == [attempt]
            [group] = scheduler.capacities()
            assert (group["active"], group["queued"]) == (1, 1)
            scheduler.finish("active-swarm", "completed")

        resumed = cli("workflow", "run", fresh)
        assert resumed["steps"]["ask"]["recovery"] == "unadmitted_request_dispatched"
        assert tickets(fresh) == ["abandoned", "abandoned", "abandoned", "completed"]
        assert all(event["kind"] != "workflow.dispatched" for event in journal.replay(workspace, "workflow", fresh))
        assert (
            resumed["steps"]["ask"]["service"]["attempt"] == fresh_offer["call_id"]
            and len(script.requests) == 2
        )

        held, held_offer = approve_model(budget)
        cli("workflow", "run", held, cut="after_admission", status=-signal.SIGKILL)
        assert tickets(held) == ["active"]
        cli("swarm", "capacity", "remove", "team")
        blocked = cli("workflow", "run", held, status=1)
        assert tickets(held) == ["abandoned"]
        assert blocked["state"] == "recovery_pending"
        assert blocked["steps"]["ask"]["service"]["spend_state"] == "started"
        assert blocked["steps"]["write"]["state"] == "pending"
        _, ask = watch(held)
        assert "settled_usage" not in ask.get("model_activity", {})
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert [row["state"] for row in attempts] == ["settled", "settled", "started"]
        assert attempts[-1]["id"] == held_offer["call_id"] and len(script.requests) == 2
        assert not script.failures and note.read_text() == "Pending\n"
