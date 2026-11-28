"""Qualify typed model steps through the installed CLI, ledger and native SDK."""

import json
import os
import signal
import sys
import threading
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

record = JournalWriter.record
async def cut_reply(self, command, kind, body, **kwargs):
    if os.getenv("MODEL_CUT") == "after_reply" and kind == "step.finished" and body.get("step") == "ask":
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)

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
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_model_binds_spend_saved_response_destination_and_patch_approval(
    tmp_path, monkeypatch
):
    pytest.importorskip("openai")
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler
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

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
        enrolled_config = config.read_text()

        def cli(*args, status=0, cut=None):
            child = {**env, **({"MODEL_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, root, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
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
            pending = cli("workflow", "run", run)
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
        assert not script.requests and note.read_text() == "Pending\n"

        def watch(workflow):
            report = cli("workflow", "watch", workflow, "--step", "ask", "--once", "--json")
            assert all(text not in json.dumps(report) for text in ("The gate passed.", "Verified gate.", "instruction"))
            return report, report["steps"][0]

        with ThreadPoolExecutor(max_workers=1) as executor:
            host = executor.submit(cli, "workflow", "run", run, cut="after_reply", status=-signal.SIGKILL)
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
                graph = workflow_graph(store, run, shared=True)
                assert graph["steps"]["ask"]["model_activity"] == activity
            finally:
                script.release.set()
            host.result()
        interrupted, ask = watch(run)
        assert not interrupted["coordinator_active"] and ask["state"] == "running"
        saved_provider = ask["model_activity"]["provider"]
        [finished_route] = saved_provider["routes"]
        assert finished_route["outcome"] == "returned" and finished_route["http"]["exchanges"][0]["status_code"] == 200
        [attempt] = cli("budget", "show", budget, "--attempts")["attempts"]
        assert (
            attempt["id"] == record["call_id"]
            and attempt["state"] == "settled"
            and len(script.requests) == 1
        )
        assert attempt["owner"] == f"workflow/{run}/{record['call_id']}"

        # A shifted endpoint prevents new sends but cannot erase already proved bytes.
        drift_run, _ = approve_model(budget)
        config.write_text(enrolled_config.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
        recovered = cli("workflow", "run", run)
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
        assert blocked["steps"]["ask"]["state"] == "unconfirmed"
        assert blocked["steps"]["write"]["reason"] == "dependency_unsatisfied"
        _, ask = watch(held)
        assert "settled_usage" not in ask.get("model_activity", {})
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert [row["state"] for row in attempts] == ["settled", "settled", "started"]
        assert attempts[-1]["id"] == held_offer["call_id"] and len(script.requests) == 2
        assert not script.failures and note.read_text() == "Pending\n"
