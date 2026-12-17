"""Verify a workflow-owned council through the installed CLI and a native SDK."""

import importlib.util
import json
import os
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/decide
steps:
  - id: inspect
    wairu:
      tool: files.read_file_lines
      arguments: {path: evidence.txt}
      exports: [text]
  - id: vote
    wairu:
      tool: council.review
      arguments:
        question: Is the recorded procedure ready?
        options: [accept, reject]
        evidence: {step: inspect, output: text}
      exports: [council, status, rounds, recommendation, text]
  - id: record
    wairu:
      tool: files.patch_file
      arguments: {path: decision.txt, old_string: Pending, new_string: {step: vote, output: recommendation}}
      when: {value: {step: vote, output: status}, equals: advisory}
"""

CLI = """\
import json
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    cut = os.getenv("COUNCIL_CUT")
    if (batch_size := os.getenv("COUNCIL_EXPECT_CHECKPOINT_BATCH")) and kind == "seat.returned":
        from wairu.sessions.recorded_provider import _checkpoint_batch

        assert _checkpoint_batch.get().limit == int(batch_size)
    if (
        (cut == "before_seal" and kind == "round.sealed" and body["round"] == 2)
        or (cut == "before_memo" and kind == "council.closed")
        or (cut == "after_memo" and kind == "step.finished" and body.get("step") == "vote")
        or (cut == "seat_unknown" and kind == "seat.returned")
        or (cut == "pool_winner" and kind == "seat.returned" and body["record"]["seat"] == "review")
    ):
        os.killpg(os.getpid(), signal.SIGKILL)
    sequence = await record(self, command, kind, body, **kwargs)
    if cut == "after_retry_authorized" and kind in {"owner.retry_authorized", "owner.phase_retry_authorized"}:
        os.killpg(os.getpid(), signal.SIGKILL)
    if (cut == "after_retry_started" and kind in {"seat.started", "facilitator.started"}
        and body.get("attempt") == 2) or (cut == "after_retry_started" and kind == "seat.phase_started"
        and body.get("phase_attempt") == 2):
        os.killpg(os.getpid(), signal.SIGKILL)
    if ((cut == "after_first_ballot" and kind == "seat.returned")
        or (cut == "after_first_round" and kind == "round.sealed")
        or (cut == "after_darwin_plan" and kind == "seat.phase_returned" and body["phase"] == "cognitive.plan")
        or (cut == "after_budget_queue_recovery" and kind == "owner.queue_recovered")
        or (cut == "after_budget_wait" and kind == "request.awaiting_budget")):
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

JournalWriter.record = interrupt
if path := os.getenv("COUNCIL_INITIALIZED_PROVIDERS"):
    from llmcore.providers.manager import ProviderManager

    initialize = ProviderManager._initialize_configured_provider

    def observe(self, name, *args, **kwargs):
        with open(path, "a", encoding="utf-8") as output:
            output.write(name + "\\n")
        return initialize(self, name, *args, **kwargs)

    ProviderManager._initialize_configured_provider = observe
if os.getenv("COUNCIL_MODEL_CATALOG"):
    from wairu.sessions import council

    async def catalog(*args, **kwargs):
        return json.loads(os.environ["COUNCIL_MODEL_CATALOG"])

    council.vllm_council_catalogs = catalog
if os.getenv("COUNCIL_CUT") == "seat_unknown":
    from wairu.sessions import council_text_recovery

    # Simulate a transport that settled usage without retaining verified text.
    council_text_recovery.retain_council_reply = lambda *args, **kwargs: None
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize(("participant", "route_drift"), [
    ("seat", False), ("facilitator", False), ("seat", True), ("facilitator", True), ("darwin", False),
], ids=("seat", "facilitator", "seat-route", "facilitator-route", "darwin-phase"))
def test_scheduled_council_waits_for_shared_budget(tmp_path, participant, route_drift):
    from benchmarks import replacement as fixture
    from llmcore.routing.reservations import SpendQuote
    from wairu.sessions.council_watch import council_watch_snapshot
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.schedule_rules import format_due
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows

    darwin = participant == "darwin"

    class Provider:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"] and not body.get("tools")
            prompt = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if darwin and not prompt.startswith("{"):
                assert "Recorded check passed." in prompt
                if "This hosted run has no tools" in body["messages"][0]["content"]:
                    return "Final Answer: Confirm the recorded check."
                return "Plan:\n1. Confirm the recorded check."
            brief = json.loads(prompt)
            if "source_round" in brief:
                assert participant == "facilitator" and brief["source_round"] == 1
                return '{"challenges":[]}'
            return json.dumps({"choice": "accept", "rationale": "The check passed.",
                               "strongest_objection": "Verify the boundary.", "verification": "Repeat the check."})

    script = Provider()
    workspace, grimoire = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    rounds = 2 if participant == "facilitator" else 1
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        first = f"first=deepseek:{fixture.MODEL}" + ("?engine=darwin" if darwin else "")
        with config.open("a") as profile:
            profile.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n'
                          '[wairu.council]\ndarwin_planning_mode="first"\ndarwin_max_model_attempts=2\n'
                          '[wairu.council.presets.release]\nrevision=1\norder="fixed"\n'
                          f'max_rounds={rounds}\nseats=[{json.dumps(first)}, "second=deepseek:{fixture.MODEL}"]\n')
            if participant == "facilitator":
                profile.write(f'facilitator="deepseek:{fixture.MODEL}"\n')
            profile.write('[wairu.council.presets.release.quorum]\nminimum_serving_routes=1\nminimum_model_identities=1\n')

        def cli(*args, status=0, cut=None, raw=False):
            child = {**env, **({"COUNCIL_CUT": cut} if cut else {})}
            code, expired, out, err = fixture.invoke(harness, [*flags[:2], *args], child, workspace, 120)
            assert not expired and code == status and not script.failures, (out, err, code, script.failures)
            return out.decode() if raw else json.loads(out) if out else None

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(10**9, 200)
        schedules = WorkflowSchedules(Workflows(journal, workspace))
        cli("workflow", "schedule", "create", "team/decide", "--budget", budget, "--council-preset", "release",
            "--at", format_due(int(time.time()) - 1))
        worker = ("workflow", "schedule", "worker", "--once")
        offered = cli(*worker)
        run = offered["id"]
        offer = offered["steps"]["vote"]
        child = offer["call_id"]
        cli("workflow", "decide", run, offer["approval"], "approve")
        cut = {"seat": "after_first_ballot", "facilitator": "after_first_round", "darwin": "after_darwin_plan"}[participant]
        cli(*worker, status=-signal.SIGKILL, cut=cut)
        before = len(script.requests)
        assert before == rounds

        council_ballots = [event for event in journal.replay(str(workspace), "council", child)
                           if event["kind"] == "seat.returned"]
        assert len(council_ballots) == (0 if darwin else before)
        held = ledger.status(budget)["available"] - 1_000
        unrelated = SpendQuote("fixture", "other-work", "fixture", held, 1, 1, 0)
        ledger.reserve(budget, "other-work", "hold", unrelated)
        spending_before = ledger.status(budget, attempts=True)["attempts"]

        cli(*worker, status=-signal.SIGKILL, cut="after_budget_wait")
        parked = cli(*worker)
        waiting = parked["steps"]["vote"]
        (request,) = waiting["service"]["budget_waiting"]
        denial = request["denial"]
        assert parked["state"] == "recovery_pending" and waiting["reason"] == "council_budget_wait"
        assert request["role"] == ("seat" if darwin else participant)
        assert request["seat"] == {"seat": "second", "facilitator": None, "darwin": "first"}[participant]
        assert waiting["approval"] == offer["approval"] and waiting["service"]["unconfirmed"] == []
        assert denial["scope"] == "workspace" and denial["available_nusd"] == 1_000 and denial["held_nusd"] == held
        assert parked["yielded"]["waiting_budget_extensions"] == {budget: 10**9}
        assert ledger.status(budget, attempts=True)["attempts"] == spending_before and len(script.requests) == before
        assert parked["steps"]["record"]["state"] == "pending"
        assert schedules.due(int(time.time())) == []
        native = council_watch_snapshot(journal, str(workspace), child)
        blocked = native["facilitator"] if participant == "facilitator" else native["seats"][0 if darwin else 1]
        assert blocked["state"] == "waiting_for_budget" and blocked["budget_denial"] == denial
        watch = ("workflow", "watch", run, "--step", "vote", "--once")
        assert cli(*watch, "--json")["steps"][0]["budget_waiting"] == [request]
        detail = cli(*watch, raw=True)
        assert "waiting for shared budget funds" in detail and "$0.000001 available" in detail
        if participant == "seat" and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [str(harness), *flags[:2], "workflow", "attach", run], {**env, "TERM": "xterm-256color"},
                [(b"Recovery pending", b"\x1b[B"), ((b"Waiting for shared budget funds", b"Available $0.000001"), b"\x11")],
                cwd=workspace, dimensions=(31, 116), line_input=False, visible=True,
            )
        ledger.extend(ledger.create(1_000, 200), 10**9)
        ledger.extend(budget, council_output_limit=201)
        assert schedules.due(int(time.time())) == []
        ledger.extend(budget, 10**9 + 1_000)
        reparked = cli(*worker)
        (latest,) = reparked["steps"]["vote"]["service"]["budget_waiting"]
        if darwin:
            assert latest["attempt"] == request["attempt"] and latest["started_seq"] == request["started_seq"]
        else:
            assert latest["attempt"] == request["attempt"] + 1 and latest["started_seq"] != request["started_seq"]
        assert latest["denial"]["available_nusd"] == 2_000 and len(script.requests) == before
        assert reparked["yielded"]["waiting_budget_extensions"] == {budget: 1_000_001_000}
        assert schedules.due(int(time.time())) == []
        ledger.extend(budget, 2 * 10**9)
        if route_drift:
            pinned = config.read_text()
            config.write_text(pinned.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
            blocked = cli(*worker)
            step = blocked["steps"]["vote"]
            assert step["reason"] == "council_roster_changed" and step["recovery_pending"]
            assert step["service"]["budget_waiting"] == [latest] and step["approval"] == offer["approval"]
            assert step["service"]["unconfirmed"] == []
            assert "waiting_budget_funds" not in blocked["yielded"] and schedules.due(int(time.time())) == []
            assert cli(*worker) is None and len(script.requests) == before
            again = cli("workflow", "run", run, status=1)["steps"]["vote"]
            assert again["reason"] == "council_roster_changed" and again["service"] == step["service"]
            assert ledger.status(budget, attempts=True)["attempts"] == spending_before
            assert "Approved Council roster changed" in cli(*watch, raw=True)
            config.write_text(pinned)
            recovered = cli("workflow", "run", run)
        else:
            recovered = cli(*worker)
        result = recovered["steps"]["vote"]
        assert recovered["id"] == run and result["state"] == "succeeded"
        assert result["approval"] == offer["approval"] and result["call_id"] == child
        assert result["outputs"]["rounds"] == rounds and result["outputs"]["recommendation"] == "accept"
        assert len(script.requests) == 2 * rounds + int(participant == "facilitator") + (2 if darwin else 0)
        ballots = [event for event in journal.replay(str(workspace), "council", child) if event["kind"] == "seat.returned"]
        assert ballots[:len(council_ballots)] == council_ballots
        if darwin:
            record = ballots[0]["body"]["record"]
            assert record["seat"] == "first" and record["status"] == "voted"
            assert [phase["phase"] for phase in record["engine_phases"] if phase.get("completion_recovered")] == [
                "cognitive.plan",
            ]
        attempts = ledger.status(budget, attempts=True)["attempts"]
        assert len(attempts) == 1 + len(script.requests) and sum(row["state"] == "settled" for row in attempts) == len(script.requests)
        assert recovered["steps"]["record"]["state"] == "awaiting_approval" and decision.read_text() == "Pending\n"


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a process kill")
@pytest.mark.parametrize("same_catalog_model", [False, True], ids=["pool-charge", "catalog-alias"])
def test_workflow_council_recovers_the_winning_pool_ballot_offline(tmp_path, same_catalog_model):
    from benchmarks import replacement as fixture

    ballot = json.dumps({"choice": "accept", "rationale": "The check passed.",
                         "strongest_objection": "Verify the boundary.", "verification": "Repeat the check."})

    class Provider:
        def __init__(self, *, primary=False):
            self.primary = primary
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"]
            if self.primary and body["model"] == fixture.MODEL:
                return fixture.HttpFailure(429, {"error": {"message": "Fixture rate limit", "type": "rate_limit_error"}},
                                           headers={"Retry-After": "0"})
            return ballot

    workspace, grimoire = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "cut"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    primary, fallback = Provider(primary=True), Provider()

    with fixture.serve(primary) as first, fixture.serve(fallback) as second:
        env, flags = fixture.configure("wairu", tmp_path, first)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        identity = "4" * 64
        if same_catalog_model:
            env["COUNCIL_MODEL_CATALOG"] = json.dumps({
                "deepseek": {"deepseek-chat": identity, fixture.MODEL: identity},
                "fallback": {fixture.MODEL: identity},
            })
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f'\n[providers.fallback]\ntype="deepseek"\napi_key="{fixture.KEY}"\nbase_url="{second}/v1"\n'
                          f'default_model="{fixture.MODEL}"\nthinking="disabled"\n'
                          '[routing.pools.review]\nstrategy="priority"\n'
                          f'targets=["deepseek:{fixture.MODEL}", "fallback:{fixture.MODEL}"]\n'
                          f'[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n'
                          '[wairu.council.presets.release]\nrevision=1\norder="fixed"\n'
                          'seats=["check=deepseek:deepseek-chat", "review=pool:review"]\n')

        def cli(*args, launch="wairu", status=0):
            cut = launch == "cut"
            entry = harness if cut else Path(sys.executable).with_name(launch)
            child_env = {**env, **({"COUNCIL_CUT": "pool_winner"} if cut else {})}
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], *args], child_env, workspace, 60)
            assert not expired and code == status, (code, out, err, primary.failures, fallback.failures)
            return json.loads(out) if out and code == 0 else None

        budget = cli("budget", "create", "--usd", "2", "--max-output-tokens", "18000")["budget_id"]
        options = ("team/decide", "--budget", budget, "--council-preset", "release", "--council-tokens", "6000")
        plan = cli("workflow", "plan", *options)
        run = cli("workflow", "open", *options, "--expect", plan["sha256"])["id"]
        offer = cli("workflow", "run", run)["steps"]["vote"]
        cli("workflow", "decide", run, offer["approval"], "approve")
        cli("workflow", "run", run, launch="cut", status=-signal.SIGKILL)
        assert [row["body"]["model"] for row in primary.requests] == ["deepseek-chat", fixture.MODEL]
        assert [row["body"]["model"] for row in fallback.requests] == [fixture.MODEL]
        assert not primary.failures and not fallback.failures
        captured = cli("budget", "show", budget, "--attempts")["attempts"]
        original, rejected, winner = captured
        assert (original["state"], rejected["state"], winner["state"]) == ("settled", "unknown", "settled")
        assert (rejected["quote"]["configured_instance"], winner["quote"]["configured_instance"]) == ("deepseek", "fallback")
        config.write_text(config.read_text().replace(f"{second}/v1", f"{second}/moved/v1"))

    result = cli("workflow", "run", run, launch="wairu-next")
    assert result["steps"]["vote"]["outputs"]["recommendation"] == ("" if same_catalog_model else "accept")
    assert result["steps"]["record"]["state"] == ("skipped" if same_catalog_model else "awaiting_approval")
    assert decision.read_text() == "Pending\n"
    memo = cli("council", "show", offer["call_id"])
    [row] = [seat for seat in memo["seats"] if seat["seat"] == "review"]
    [pinned] = [candidate for seat in plan["council"]["roster"]["seats"] if seat["name"] == "review"
                for candidate in seat["pool"]["offers"] if candidate["instance"] == "fallback"]
    assert winner["completion_saved"] and memo["votes"] == {"accept": 2, "reject": 0}
    assert row["configured_instance"] == "fallback" and row["destination_revision"] == pinned["destination_revision"]
    assert row["pool_spend"] == {"attempt": winner["id"], "price_revision": pinned["quote"]["price_revision"]}
    assert row["completion_recovered"] is True
    if same_catalog_model:
        assert memo["support"]["accept"]["distinct_model_identities"] == 1
        assert {item["vllm_model_identity_sha256"] for item in memo["seats"]} == {identity}
    attempts = cli("budget", "show", budget, "--attempts")["attempts"]
    assert attempts == [{key: value for key, value in record.items() if key != "completion_saved"} for record in captured]
    events = cli("workflow", "timeline", run, "vote")["report"]["events"]
    assert sum(event.get("completion_recovered") is True for event in events) == 1
    assert not any(event["kind"] == "owner.queue_recovered" for event in events)


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a process kill")
@pytest.mark.parametrize("keep_reply", [True, False], ids=["saved-reply", "charged-without-reply"])
def test_workflow_council_recovers_a_saved_vote_and_an_unsent_budget_waiter(tmp_path, keep_reply):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"] and body["model"] == fixture.MODEL
            if len(self.requests) == 1:
                waiting.with_suffix(".wire").touch()
                return self.after_peer_waits
            return ballot

        def after_peer_waits(self):
            deadline = time.monotonic() + 20
            while not waiting.exists():
                if time.monotonic() >= deadline:
                    raise ValueError("The sibling never entered the budget wait")
                time.sleep(0.02)
            return ballot

    waiting = tmp_path / "peer-waiting"
    ballot = json.dumps({"choice": "accept", "rationale": "The check passed.",
                         "strongest_objection": "Verify the boundary.", "verification": "Repeat the check."})
    workspace, grimoire = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    (workspace / "decision.txt").write_text("Pending\n")
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "cut"
    harness.write_text(f"#!{sys.executable}\n" + '''\
import asyncio
import os
import signal
from pathlib import Path
from wairu.sessions.spending import BudgetGuard
from wairu.cli.main import main

original_admit = BudgetGuard._admit_with_peers
original_finish = BudgetGuard.finish

async def observe_wait(self, *args):
    marker = Path(os.environ["BUDGET_WAIT_MARKER"])
    if self.owner.endswith("/seat/review"):
        while not marker.with_suffix(".wire").exists():
            await asyncio.sleep(0.01)
    admission = asyncio.create_task(original_admit(self, *args))
    try:
        while not admission.done() and self.reservation_waits == 0:
            await asyncio.sleep(0.01)
        if self.reservation_waits:
            marker.touch()
        return await admission
    finally:
        if not admission.done():
            admission.cancel()
            await asyncio.gather(admission, return_exceptions=True)

async def stop_after_settlement(self, *args, **kwargs):
    await original_finish(self, *args, **kwargs)
    if kwargs.get("usage") is not None:
        os.killpg(os.getpid(), signal.SIGKILL)

BudgetGuard._admit_with_peers = observe_wait
BudgetGuard.finish = stop_after_settlement
main()
''')
    harness.chmod(0o700)
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env["BUDGET_WAIT_MARKER"] = str(waiting)
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n')
            if not keep_reply:
                profile.write('[wairu.council]\nverified_reply_max_bytes=0\n')
            profile.write('[wairu.council.presets.release]\nrevision=1\n'
                          f'seats=["review=deepseek:{fixture.MODEL}", "review-more=deepseek:{fixture.MODEL}"]\n'
                          '[wairu.council.presets.release.quorum]\nminimum_serving_routes=1\nminimum_model_identities=1\n')

        def cli(*args, entry="wairu", status=0):
            binary = harness if entry == "cut" else Path(sys.executable).with_name(entry)
            code, expired, out, err = fixture.invoke(binary, [*flags[:2], *args], env, workspace, 60)
            assert not expired and code == status, (out, err, code, script.failures)
            return json.loads(out) if out and code in (0, 1) else None

        budget = cli("budget", "create", "--usd", "0.4", "--max-output-tokens", "18000")["budget_id"]
        options = ("team/decide", "--budget", budget, "--council-preset", "release", "--council-tokens", "6000")
        plan = cli("workflow", "plan", *options)
        run = cli("workflow", "open", *options, "--expect", plan["sha256"])["id"]
        offered = cli("workflow", "run", run)["steps"]["vote"]
        child = offered["call_id"]
        cli("workflow", "decide", run, offered["approval"], "approve")
        cli("workflow", "run", run, entry="cut", status=-signal.SIGKILL)
        assert waiting.exists() and len(script.requests) == 1 and not script.failures
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        events = list(journal.replay(str(workspace), "council", child))
        starts = {event["body"]["budget_owner"]: event for event in events if event["kind"] == "seat.started"}
        assert len(starts) == 2 and not any(event["kind"] == "seat.returned" for event in events)
        [settled] = cli("budget", "show", budget, "--attempts")["attempts"]
        assert settled["state"] == "settled" and bool(settled.get("completion_saved")) is keep_reply
        paid = starts.pop(settled["owner"])
        [unsent] = starts.values()
        assert (paid["body"]["seat"], unsent["body"]["seat"]) == ("review-more", "review")
        resumed = cli("workflow", "run", run, status=int(not keep_reply))
        vote = resumed["steps"]["vote"]
        if keep_reply:
            assert vote["outputs"]["recommendation"] == "accept"
            assert resumed["steps"]["record"]["state"] == "awaiting_approval"
        else:
            assert vote["reason"] == "council_request_unconfirmed"
            assert [item["started_seq"] for item in vote["service"]["unconfirmed"]] == [paid["seq"]]
            assert resumed["state"] == "recovery_pending"
            assert resumed["steps"]["record"]["state"] == "pending"
        assert len(script.requests) == 1 + int(keep_reply) and not script.failures

    assert cli("workflow", "run", run, entry="wairu-next", status=int(not keep_reply)) == resumed
    events = list(journal.replay(str(workspace), "council", child))
    [recovery] = [event for event in events if event["kind"] == "owner.queue_recovered"]
    assert [item["started_seq"] for item in recovery["body"]["requests"]] == [unsent["seq"]]
    attempts = cli("budget", "show", budget, "--attempts")["attempts"]
    if not keep_reply:
        assert attempts == [settled]
        return
    memo = cli("council", "show", child)
    assert memo["votes"] == {"accept": 2, "reject": 0}
    records = {seat["seat"]: seat for seat in memo["seats"]}
    assert records[paid["body"]["seat"]]["completion_recovered"] is True
    assert records[unsent["body"]["seat"]]["attempt"] == 2
    [replayed] = [event for event in events if event["kind"] == "seat.started" and event["body"]["attempt"] == 2]
    assert replayed["body"]["brief_sha256"] == unsent["body"]["brief_sha256"]
    assert {attempt["owner"] for attempt in attempts} == {settled["owner"], replayed["body"]["budget_owner"]}
    assert all(attempt["state"] == "settled" for attempt in attempts)
    assert all(not attempt.get("completion_saved") for attempt in attempts)
    timeline = cli("workflow", "timeline", run, "vote")["report"]["events"]
    [reused_reply] = [row for row in timeline if row.get("completion_recovered")]
    assert reused_reply["start_sequence"] == paid["seq"]
    [proof] = [row for row in timeline if row["kind"] == "owner.queue_recovered"]
    assert proof["proof"] == "no_reservation" and proof["recovered_starts"] == [unsent["seq"]]


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a process kill")
@pytest.mark.parametrize(("participant", "retry_budget"), [
    ("seat", False), ("facilitator", False), ("seat", True), ("facilitator", True),
    ("darwin", False), ("darwin", True),
], ids=("seat", "facilitator", "seat-funds", "facilitator-funds", "darwin", "darwin-funds"))
def test_workflow_council_resends_one_parked_request(tmp_path, participant, retry_budget):
    from benchmarks import replacement as fixture
    from llmcore.routing.reservations import SpendQuote
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.schedule_rules import format_due
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows

    ballot = json.dumps({"choice": "accept", "rationale": "The check passed.",
                         "strongest_objection": "Verify the boundary.", "verification": "Repeat the check."})
    darwin = participant == "darwin"
    workspace, grimoire = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    release = threading.Event()

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures, self.targeted = [], [], []

        def answer(self, body):
            assert body["stream"] and not body.get("tools")
            prompt = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if darwin and not prompt.startswith("{"):
                assert "Recorded check passed." in prompt
                if "This hosted run has no tools" not in body["messages"][0]["content"]:
                    return "Plan:\n1. Confirm the recorded check."
                self.targeted.append(body)
                if len(self.targeted) == 1:
                    return None
                assert len(self.targeted) == 2 and self.targeted[0] == self.targeted[1]
                return "Final Answer: Confirm the recorded check."
            brief = json.loads(prompt)
            facilitator = "source_round" in brief
            selected = not darwin and (facilitator if participant == "facilitator" else body["model"] == "deepseek-chat")
            reply = '{"challenges":[]}' if facilitator else ballot
            if selected:
                self.targeted.append(body["messages"])
                if len(self.targeted) == 1:
                    def stall():
                        assert release.wait(100)
                        return None

                    return stall
                assert self.targeted[0] == self.targeted[1] and len(self.targeted) == 2
            return reply

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        rounds = 2 if participant == "facilitator" else 1
        second = "second=deepseek:deepseek-chat" + ("?engine=darwin" if darwin else "")
        with config.open("a") as profile:
            profile.write(
                f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n"
                '[wairu.council]\nworkflow_seat_seconds=18\ndarwin_planning_mode="first"\ndarwin_max_model_attempts=2\n'
                f"[wairu.council.presets.release]\nrevision=1\nmax_rounds={rounds}\n"
                f'seats=["first=deepseek:{fixture.MODEL}", {json.dumps(second)}]\n'
            )
            if darwin:
                profile.write('order="fixed"\n')
            if participant == "facilitator":
                profile.write(f'facilitator="deepseek:{fixture.MODEL}"\n')

        def cli(*args, status=0, cut=None):
            child = {**env, **({"COUNCIL_CUT": cut} if cut else {})}
            code, expired, out, err = fixture.invoke(harness, [*flags[:2], *args], child, workspace, 120)
            assert not expired and code == status and not script.failures, (out, err, code, script.failures)
            return json.loads(out) if out and status in {0, 1} else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
        choices = ("team/decide", "--budget", budget, "--council-preset", "release")
        worker = ("workflow", "schedule", "worker", "--once")
        if retry_budget:
            cli("workflow", "schedule", "create", *choices, "--at", format_due(int(time.time()) - 1))
            opened = cli(*worker)
            run, vote = opened["id"], opened["steps"]["vote"]
        else:
            run = cli("workflow", "open", *choices)["id"]
            vote = cli("workflow", "run", run)["steps"]["vote"]
        cli("workflow", "decide", run, vote["approval"], "approve")
        try:
            parked = cli("workflow", "run", run, status=1)
        finally:
            release.set()
        assert parked["state"] == "recovery_pending" and parked["steps"]["record"]["state"] == "pending"
        [selected] = parked["steps"]["vote"]["service"]["unconfirmed"]
        role = "seat" if darwin else participant
        assert selected["role"] == role
        if darwin:
            assert selected["phase"]["name"] == "cognitive.think"
        before = len(script.requests)
        assert before == (3 if participant in ("facilitator", "darwin") else 2)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        child = vote["call_id"]
        preserved = [event for event in journal.replay(str(workspace), "council", child)
                     if event["kind"] == "seat.returned"]
        assert len(preserved) == (1 if darwin else before - 1)
        watched = cli("workflow", "watch", run, "--step", "vote", "--once", "--json")["steps"][0]
        assert watched["recovery_pending"] and watched["unconfirmed"] == [selected]
        sequence = selected["started_seq"]
        retry = ("--retry-council", f"vote:{sequence}")
        if participant != "facilitator" and not retry_budget and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            expected = f"--retry-council vote:{sequence}".encode()
            if darwin:
                expected = (b"cognitive.think", expected)
            run_terminal_case(
                [str(harness), *flags[:2], "workflow", "attach", run],
                {**env, "TERM": "xterm-256color"},
                [(b"Recovery pending", b"\x1b[B"), (expected, b"\x11")],
                cwd=workspace, dimensions=(28, 100), line_input=False, visible=True,
            )
        cli("workflow", "run", run, "--retry-council", f"vote:{preserved[0]['seq']}", status=2)
        if darwin:
            cli("workflow", "run", run, "--retry-council", f"vote:{selected['seat_started_seq']}", status=2)
        cli("workflow", "run", run, status=1)
        assert len(script.requests) == before
        if retry_budget:
            ledger = BudgetLedger(journal, str(workspace))
            schedules = WorkflowSchedules(Workflows(journal, workspace))
            held = ledger.status(budget)["available"] - 1_000
            ledger.reserve(budget, "background", "hold", SpendQuote("fixture", "background", "fixture", held, 1, 1, 0))
            spending = ledger.status(budget, attempts=True)["attempts"]
            cli("workflow", "run", run, *retry, cut="after_retry_started", status=-signal.SIGKILL)
            assert len(schedules.due(int(time.time()))) == 1
            waiting_for_operator = cli(*worker)
            assert waiting_for_operator["steps"]["vote"]["service"]["unconfirmed"] == [selected]
            assert schedules.due(int(time.time())) == [] and len(script.requests) == before

            cli("workflow", "run", run, *retry, cut="after_budget_wait", status=-signal.SIGKILL)
            assert len(schedules.due(int(time.time()))) == 1
            waiting_for_funds = cli(*worker)
            service = waiting_for_funds["steps"]["vote"]["service"]
            (waiter,) = service["budget_waiting"]
            denial = waiter["denial"]
            assert service["unconfirmed"] == [selected] and waiter["attempt"] == 2 and waiter["role"] == role
            assert service["authorized_retry"] == {"selected_seq": sequence, "replacement_seq": waiter["started_seq"]}
            assert denial["available_nusd"] == 1_000 and denial["held_nusd"] == ledger.status(budget)["held"]
            assert waiting_for_funds["yielded"]["waiting_budget_funds"] == {budget: denial["required_nusd"]}
            assert ledger.status(budget, attempts=True)["attempts"] == spending and len(script.requests) == before
            assert schedules.due(int(time.time())) == []
            if participant == "seat" and importlib.util.find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(harness), *flags[:2], "workflow", "attach", run], {**env, "TERM": "xterm-256color"},
                    [(b"Recovery pending", b"\x1b[B"),
                     ((f"Resend authorized for request #{sequence}".encode(), b"Available $0.000001"), b"\x11")],
                    cwd=workspace, dimensions=(32, 122), line_input=False, visible=True,
                )

            ledger.extend(budget, 10**9 + 1_000)
            rechecked = cli(*worker)
            (new_wait,) = rechecked["steps"]["vote"]["service"]["budget_waiting"]
            assert new_wait["started_seq"] == waiter["started_seq"] and new_wait["denial"]["available_nusd"] == 2_000
            assert ledger.status(budget, attempts=True)["attempts"] == spending and len(script.requests) == before
            assert schedules.due(int(time.time())) == []
            ledger.transition_reserved(budget, "background", "hold", release=True)
            assert len(schedules.due(int(time.time()))) == 1
        elif participant != "facilitator":
            cli("workflow", "run", run, *retry, cut="after_retry_authorized", status=-signal.SIGKILL)
            cli("workflow", "run", run, status=1)
            assert len(script.requests) == before
            cli("workflow", "run", run, *retry, cut="after_retry_started", status=-signal.SIGKILL)
            after_start = cli("workflow", "run", run, status=1)["steps"]["vote"]
            assert after_start["service"]["unconfirmed"] == [selected] and len(script.requests) == before
        else:
            original = config.read_text()
            config.write_text(original.replace(f"{endpoint}/v1", f"{endpoint}/changed/v1"))
            refused = cli("workflow", "run", run, *retry, status=1)
            assert refused["state"] == "recovery_pending"
            assert refused["steps"]["vote"]["reason"] == "council_roster_changed"
            assert len(script.requests) == before
            config.write_text(original)
        finished = cli(*worker) if retry_budget else cli("workflow", "run", run, *retry)
        assert finished["steps"]["vote"]["state"] == "succeeded"
        assert finished["steps"]["vote"]["outputs"]["rounds"] == rounds
        assert finished["steps"]["record"]["state"] == "awaiting_approval"
        assert decision.read_text() == "Pending\n"
        assert len(script.requests) == {"facilitator": 6, "seat": 3, "darwin": 5}[participant]
        events = list(journal.replay(str(workspace), "council", child))
        assert all(event in events for event in preserved)
        if darwin:
            [authorization] = [event["body"] for event in events if event["kind"] == "owner.phase_retry_authorized"]
            assert authorization["retry_of"] == sequence and authorization["started_seq"] == selected["seat_started_seq"]
            [replacement] = [event["body"] for event in events
                             if event["kind"] == "seat.phase_started" and event["body"].get("phase_attempt") == 2]
            assert replacement["input_sha256"] == events[sequence - 1]["body"]["input_sha256"]
            [returned] = [event["body"]["record"] for event in events if event["kind"] == "seat.returned"
                          and event["body"]["record"].get("engine") == "darwin"]
            assert [row["phase"] for row in returned["engine_phases"] if row.get("completion_recovered")] == [
                "cognitive.plan",
            ]
        else:
            [authorization] = [event["body"] for event in events if event["kind"] == "owner.retry_authorized"]
            assert authorization["requests"] == [selected] and authorization["selected_request"] == sequence
            [attempt] = [event["body"] for event in events
                         if event["kind"] == f"{participant}.started" and event["body"]["attempt"] == 2]
            assert attempt["brief_sha256"] == events[sequence - 1]["body"]["brief_sha256"]
        attempts = [row for row in cli("budget", "show", budget, "--attempts")["attempts"]
                    if row["id"] != "hold"]
        assert len(attempts) == len(script.requests)
        assert sum(row["state"] == "unknown" for row in attempts) == 1
        assert sum(row["state"] == "settled" for row in attempts) == len(attempts) - 1


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a process kill")
@pytest.mark.parametrize(("required", "agrees", "requested", "seat_count", "usd"), [
    pytest.param(False, False, None, 2, "1", id="legacy-split"),
    pytest.param(True, False, None, 2, "1", id="strict-split"),
    pytest.param(True, True, 6000, 2, "1", id="strict-agreement-with-override"),
    pytest.param(True, True, 6000, 20, "5", id="strict-wide-roster"),
    pytest.param(True, True, 6000, 8, "0.4", id="strict-tight-budget"),
])
def test_workflow_council_keeps_the_approved_decision_and_output_policy(
    tmp_path, required, agrees, requested, seat_count, usd,
):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    wide = seat_count > 2
    tight = usd == "0.4"
    expected_parallel = 5 if wide else 3
    expected_timeout = 125 if wide else 90

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.barrier = threading.Barrier(expected_parallel)
            self.active = self.peak = 0

        def answer(self, body):
            assert body.get("stream") and not body.get("tools")
            ballot = json.dumps({
                "choice": "accept" if agrees or body["model"] == fixture.MODEL else "reject",
                "rationale": "Review the recorded check.",
                "strongest_objection": "The test may omit a case.",
                "verification": "Exercise the original procedure.",
            })
            if not wide:
                return ballot
            first_group = len(self.requests) <= expected_parallel

            def respond():
                with self.lock:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                try:
                    if tight:
                        time.sleep(0.65)
                    elif first_group:
                        self.barrier.wait(15)
                    return ballot
                except threading.BrokenBarrierError as exc:
                    raise ValueError("The approved Council concurrency was not reached") from exc
                finally:
                    with self.lock:
                        self.active -= 1

            return respond

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = RITUAL.replace(
        'new_string: {step: vote, output: recommendation}', 'new_string: {step: vote, output: status}',
    ).replace("      when: {value: {step: vote, output: status}, equals: advisory}\n", "")
    if required:
        ritual = ritual.replace("        options: [accept, reject]\n",
                                "        options: [accept, reject]\n        require_recommendation: true\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(ritual)
    entry = Path(sys.executable).with_name("wairu")
    harness = tmp_path / "cut"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    script = Script()

    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n')
            profile.write('[wairu.council]\nprovider_checkpoint_batch_size=4\n')
            if requested is not None:
                profile.write('max_output_tokens=9000\n')
            if wide:
                profile.write('workflow_max_seats=19\nworkflow_seat_seconds=125\nmax_parallel=5\n')
            models = (fixture.MODEL, "deepseek-chat")
            seats = [f"reader-{index}=deepseek:{models[index % len(models)]}" for index in range(seat_count)]
            profile.write(f'[wairu.council.presets.release]\nrevision=1\nseats={json.dumps(seats)}\n')

        def cli(*args, binary=entry, expected=0, cut=None):
            child_env = {**env, **({"COUNCIL_CUT": cut} if cut else {})}
            code, expired, out, err = fixture.invoke(binary, [*flags[:2], *args], child_env, workspace, 60)
            assert code == expected and not expired, (out, err, script.failures)
            return json.loads(out) if out and code in (0, 1) else err.decode(errors="replace")

        budget = cli("budget", "create", "--usd", usd, "--max-output-tokens", "18000")["budget_id"]
        options = ["team/decide", "--council-preset", "release", "--budget", budget]
        if requested is not None:
            options.extend(["--council-tokens", str(requested)])
        if seat_count == 20:
            assert "allows up to 19 workflow voting seats" in cli("workflow", "plan", *options, expected=2)
            config.write_text(config.read_text().replace("workflow_max_seats=19\n", "workflow_max_seats=20\n"))
        plan = cli("workflow", "plan", *options)
        roster = plan["council"]["roster"]
        assert roster["output_token_limit"] == (requested or 15000)
        assert roster["generation_policy"]["count_reasoning_tokens"] is False
        assert plan["council"]["seat_seconds"] == expected_timeout
        assert plan["council"]["provider_checkpoint_batch_size"] == 4
        assert roster.get("max_parallel", 3) == expected_parallel
        assert roster["max_model_calls"] == seat_count
        run = cli("workflow", "open", *options, "--expect", plan["sha256"])["id"]
        offered = cli("workflow", "run", run)["steps"]["vote"]
        assert offered["state"] == "awaiting_approval"
        assert offered["request"].get("require_recommendation", False) is required
        cli("workflow", "decide", run, offered["approval"], "approve")
        profile = config.read_text()
        settings = "[wairu.council]\nprovider_checkpoint_batch_size=4\n"
        if requested is not None:
            settings += "max_output_tokens=9000\n"
        if wide:
            settings += (f"workflow_max_seats={20 if seat_count == 20 else 19}\n"
                         "workflow_seat_seconds=125\nmax_parallel=5\n")
        config.write_text(profile.replace(settings, "") + "\n[wairu.council]\nmax_output_tokens=1111\n"
                          "count_reasoning_tokens=true\nworkflow_max_seats=2\nworkflow_seat_seconds=1\n"
                          "max_parallel=1\nworkflow_wait_for_peer_reservations=false\n"
                          "provider_checkpoint_batch_size=1\n")
        env["COUNCIL_EXPECT_CHECKPOINT_BATCH"] = "4"
        cli("workflow", "run", run, binary=harness, expected=-signal.SIGKILL, cut="after_memo")
        assert len(script.requests) == seat_count and not script.failures
        if wide and not tight:
            assert script.peak == expected_parallel
        seat_limits = {seat["model"]: seat["generation"]["max_output_tokens"] for seat in roster["seats"]}
        for call in script.requests:
            body = call["body"]
            assert body["max_tokens"] == seat_limits[body["model"]]

    failed = required and not agrees
    recovered = cli("workflow", "run", run, expected=int(failed))
    vote = recovered["steps"]["vote"]
    memo = cli("council", "show", offered["call_id"])
    assert memo["recommendation"] == ("accept" if agrees else None)
    assert memo["generation_policy"]["max_output_tokens"] == (requested or 15000)
    assert memo["generation_policy"]["count_reasoning_tokens"] is False
    assert memo.get("max_parallel", 3) == expected_parallel
    assert vote["service"]["council"] == offered["call_id"]
    if tight:
        assert plan["council"]["wait_for_peer_reservations"] is True
        assert vote["service"]["budget_waits"] > 0
        assert vote["service"]["budget_wait_ms"] > 0
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == seat_count and all(item["state"] == "settled" for item in attempts)
    if failed:
        assert recovered["state"] == "partial"
        assert vote["state"] == "failed"
        assert vote["reason"] == "council_recommendation_required"
        assert recovered["steps"]["record"]["state"] == "skipped"
        assert recovered["steps"]["record"]["reason"] == "dependency_unsatisfied"
        assert "approval" not in recovered["steps"]["record"]
    else:
        assert vote["state"] == "succeeded"
        assert vote["outputs"]["recommendation"] == ("accept" if agrees else "")
        assert recovered["steps"]["record"]["state"] == "awaiting_approval"
    assert decision.read_text() == "Pending\n"
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    events = list(journal.replay(str(workspace), "council", offered["call_id"]))
    assert events[0]["body"]["seat_seconds"] == expected_timeout
    assert events[0]["body"]["provider_checkpoint_batch_size"] == 4
    if tight:
        assert events[0]["body"]["wait_for_peer_reservations"] is True
    assert sum(event["kind"] == "council.closed" for event in events) == 1


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("rounds", [1, 2], ids=["final-round", "later-round"])
def test_workflow_council_finishes_the_current_round_without_its_settled_provider(tmp_path, rounds):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.spending import BudgetLedger

    workspace, grimoire = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "cut"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    models = [fixture.MODEL, "deepseek-chat"]

    class Provider:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"] and body["model"] in models
            return json.dumps({"choice": "accept", "rationale": "The check passed.",
                               "strongest_objection": "Verify the boundary.", "verification": "Repeat the check."})

    script = Provider()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        profile = config.read_text() + (
            f'\n[providers.other]\ntype="deepseek"\nbase_url="{endpoint}/v1"\napi_key="{fixture.KEY}"\n'
            f'default_model="{models[1]}"\nthinking="disabled"\n'
            f'[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n'
            f'[wairu.council.presets.release]\nrevision=1\norder="fixed"\nmax_rounds={rounds}\n'
            f'seats=["first=deepseek:{models[0]}", "second=other:{models[1]}"]\n'
        )
        config.write_text(profile)

        def cli(*args, status=0, cut=False):
            child = {**env, **({"COUNCIL_CUT": "after_first_ballot"} if cut else {})}
            code, expired, out, err = fixture.invoke(harness, [*flags[:2], *args], child, workspace, 60)
            assert not expired and code == status and not script.failures, (out, err, code, script.failures)
            return json.loads(out) if out else None

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(10**9, 4096)
        run = cli("workflow", "open", "team/decide", "--council-preset", "release", "--budget", budget)["id"]
        offered = cli("workflow", "run", run)["steps"]["vote"]
        child = offered["call_id"]
        cli("workflow", "decide", run, offered["approval"], "approve")
        cli("workflow", "run", run, status=-signal.SIGKILL, cut=True)

        def replay():
            return list(journal.replay(str(workspace), "council", child))

        first_ballot = next(event for event in replay() if event["kind"] == "seat.returned")
        assert first_ballot["body"]["record"]["seat"] == "first"
        assert [row["body"]["model"] for row in script.requests] == models[:1]

        config.write_text(profile.replace(f'api_key="{fixture.KEY}"\n', "", 1))
        result = cli("workflow", "run", run, status=int(rounds > 1))
        events = replay()
        assert [row["body"]["model"] for row in script.requests] == models
        assert events[first_ballot["seq"] - 1] == first_ballot
        assert [event["body"]["round"] for event in events if event["kind"] == "round.sealed"] == [1]
        if rounds > 1:
            pending = result["steps"]["vote"]
            assert result["state"] == "recovery_pending" and pending["reason"] == "council_client_unavailable"
            assert pending["service"]["unconfirmed"] == [] and pending["service"]["through_seq"] == events[-1]["seq"]
            assert result["steps"]["record"]["state"] == "pending"
            config.write_text(profile)
            result = cli("workflow", "run", run)
        assert result["steps"]["vote"]["outputs"]["rounds"] == rounds
        assert result["steps"]["vote"]["approval"] == offered["approval"]
        assert result["steps"]["record"]["state"] == "awaiting_approval" and decision.read_text() == "Pending\n"
        assert [row["body"]["model"] for row in script.requests] == models * rounds
        assert sum(event["kind"] == "council.closed" for event in replay()) == 1
        assert [row["state"] for row in ledger.status(budget, attempts=True)["attempts"]] == ["settled"] * (2 * rounds)


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("key_loss", [None, "before-opening", "after-queue-recovery", "parked-peer"],
                         ids=["available", "missing-at-opening", "missing-at-recovery", "missing-parked-peer"])
def test_scheduled_council_recovers_an_affordable_voter_while_its_peer_waits(tmp_path, key_loss):
    from benchmarks import replacement as fixture
    from llmcore.routing.reservations import SpendQuote
    from wairu.sessions.journal import SessionJournal, UnknownJournalStream
    from wairu.sessions.schedule_rules import format_due
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = RITUAL.replace("        options: [accept, reject]\n",
                            "        options: [accept, reject]\n        require_recommendation: true\n")
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(ritual)
    harness = tmp_path / "cut"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    models = {"first": fixture.MODEL, "second": "deepseek-chat"}
    instances = dict.fromkeys(models, "deepseek")
    if key_loss == "parked-peer":
        instances["second"] = "other"

    class Provider:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"] and not body.get("tools") and body["model"] in models.values()
            return json.dumps({
                "choice": "accept", "rationale": "The check passed.",
                "strongest_objection": "One edge case remains.", "verification": "Run the original check.",
            })

    script = Provider()

    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        with config.open("a") as profile:
            if key_loss == "parked-peer":
                profile.write(f'\n[providers.other]\ntype="deepseek"\nbase_url="{endpoint}/v1"\n'
                              f'api_key="{fixture.KEY}"\ndefault_model="{models["second"]}"\nthinking="disabled"\n')
            seats = [f"{name}={instances[name]}:{model}" for name, model in models.items()]
            profile.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n'
                          f'[wairu.council.presets.release]\nrevision=1\nseats={json.dumps(seats)}\n')
        working_profile = config.read_text()
        missing_key_profile = working_profile.replace(f'api_key="{fixture.KEY}"\n', "")

        def cli(*args, expected=0, cut=None):
            child = {**env, **({"COUNCIL_CUT": cut} if cut else {})}
            code, expired, out, err = fixture.invoke(harness, [*flags[:2], *args], child, workspace, 60)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out) if out else None

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        ledger = BudgetLedger(journal, str(workspace))
        schedules = WorkflowSchedules(Workflows(journal, workspace))
        budget = ledger.create(1_000, 6000)
        cli("workflow", "schedule", "create", "team/decide", "--budget", budget, "--council-preset", "release",
            "--council-tokens", "6000", "--at", format_due(int(time.time()) - 1))
        worker = ("workflow", "schedule", "worker", "--once")
        offered = cli(*worker)
        run = offered["id"]
        vote = offered["steps"]["vote"]
        child = vote["call_id"]
        cli("workflow", "decide", run, vote["approval"], "approve")

        def fail_startup(through_seq):
            config.write_text(missing_key_profile)
            blocked = cli(*worker)
            pending = blocked["steps"]["vote"]
            assert pending.get("reason") == "council_client_unavailable", blocked.get("worker", pending.get("reason"))
            assert blocked["id"] == run and blocked["state"] == "recovery_pending"
            assert pending["approval"] == vote["approval"]
            assert pending["service"]["council"] == child and pending["service"]["through_seq"] == through_seq
            assert pending["service"]["unconfirmed"] == []
            assert blocked["steps"]["record"]["state"] == "pending" and not script.requests
            assert schedules.due(int(time.time())) == []
            watch = cli("workflow", "watch", run, "--step", "vote", "--once", "--json")["steps"][0]
            assert watch["recovery_pending"] and watch["reason"] == pending["reason"]
            assert ("child" in watch) == bool(through_seq)
            if through_seq == 0 and importlib.util.find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(harness), *flags[:2], "workflow", "attach", run], {**env, "TERM": "xterm-256color"},
                    [(b"Recovery pending", b"\x1b[B"), (b"The Council client is unavailable.", b"\x11")],
                    cwd=workspace, dimensions=(32, 122), line_input=False, visible=True,
                )
            config.write_text(working_profile)
            return pending["service"]

        if key_loss == "before-opening":
            fail_startup(0)
            with pytest.raises(UnknownJournalStream):
                list(journal.replay(str(workspace), "council", child))
            unfunded = cli("workflow", "run", run, expected=1)
        else:
            unfunded = cli(*worker)
        assert unfunded["state"] == "recovery_pending" and unfunded["steps"]["record"]["state"] == "pending"
        waiting = unfunded["steps"]["vote"]["service"]["budget_waiting"]
        cheap, expensive = sorted(waiting, key=lambda row: row["denial"]["required_nusd"])
        cost = cheap["denial"]["required_nusd"]
        assert 1_000 < cost < expensive["denial"]["required_nusd"] and not script.requests

        ceiling = 10**9
        ledger.extend(budget, ceiling)
        for key, amount in (("remaining", ceiling - cost), ("release-first", cost - 1_000)):
            ledger.reserve(budget, "other-work", key, SpendQuote("fixture", "other-work", "fixture", amount, 1, 1, 0))
        parked = cli(*worker)
        service = parked["steps"]["vote"]["service"]
        parked_by_name = {row["seat"]: row for row in service["budget_waiting"]}
        assert service["unconfirmed"] == [] and set(parked_by_name) == models.keys() and not script.requests
        assert schedules.due(int(time.time())) == []

        ledger.transition_reserved(budget, "other-work", "release-first", release=True)
        cli(*worker, expected=-signal.SIGKILL, cut="after_budget_queue_recovery")
        assert not script.requests
        recovery = list(journal.replay(str(workspace), "council", child))[-1]
        assert recovery["kind"] == "owner.queue_recovered" and recovery["body"]["proof"] == "no_reservation"
        assert recovery["body"]["requests"] == [
            {key: value for key, value in parked_by_name[cheap["seat"]].items() if key != "denial"},
        ]
        if key_loss == "after-queue-recovery":
            unavailable = fail_startup(recovery["seq"])
            assert {row["seat"]: row for row in unavailable["budget_waiting"]} == parked_by_name
            partial = cli("workflow", "run", run, expected=1)
        else:
            if key_loss == "parked-peer":
                assert (cheap["seat"], expensive["seat"]) == ("second", "first")
                config.write_text(working_profile.replace(f'api_key="{fixture.KEY}"\n', "", 1))
            partial = cli(*worker)
        partial_vote = partial["steps"]["vote"]
        assert partial["id"] == run and partial_vote["reason"] == "council_budget_wait"
        assert partial_vote["service"]["unconfirmed"] == []
        assert partial_vote["service"]["budget_waiting"] == [parked_by_name[expensive["seat"]]]
        assert [row["body"]["model"] for row in script.requests] == [models[cheap["seat"]]]
        assert schedules.due(int(time.time())) == [] and partial["steps"]["record"]["state"] == "pending"

        ledger.transition_reserved(budget, "other-work", "remaining", release=True)
        if key_loss == "parked-peer":
            blocked = cli(*worker)["steps"]["vote"]
            assert blocked["reason"] == "council_client_unavailable" and blocked["approval"] == vote["approval"]
            assert blocked["service"]["budget_waiting"] == [parked_by_name[expensive["seat"]]]
            assert blocked["service"]["unconfirmed"] == [] and len(script.requests) == 1
            config.write_text(working_profile.replace(f'{endpoint}/v1', f'{endpoint}/moved/v1', 1))
            drifted = cli("workflow", "run", run, expected=1)["steps"]["vote"]
            assert drifted["reason"] == "council_roster_changed" and drifted["service"] == blocked["service"]
            assert len(script.requests) == 1
            config.write_text(working_profile)
            finished = cli("workflow", "run", run)
        else:
            finished = cli(*worker)
        assert finished["id"] == run and finished["steps"]["vote"]["state"] == "succeeded"
        assert finished["steps"]["vote"]["approval"] == vote["approval"]
        assert finished["steps"]["record"]["state"] == "awaiting_approval" and decision.read_text() == "Pending\n"
        assert [row["body"]["model"] for row in script.requests] == [models[cheap["seat"]], models[expensive["seat"]]]
        events = list(journal.replay(str(workspace), "council", child))
        assert sum(row["kind"] == "council.closed" for row in events) == 1
        assert sum(row["state"] == "settled" for row in ledger.status(budget, attempts=True)["attempts"]) == 2


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize(("pooled", "directed"), [(False, False), (True, False), (True, True)],
                         ids=["exact", "pool", "facilitator-pool"])
def test_workflow_council_seals_independent_ballots_and_rejects_unknown_resends(
    tmp_path, monkeypatch, pooled, directed
):
    from llmcore import LLMCore

    pytest.importorskip("openai")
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
            user = next(row["content"] for row in body["messages"] if row["role"] == "user")
            system = next(row["content"] for row in body["messages"] if row["role"] == "system")
            brief = json.loads(user)
            if (
                not body.get("stream")
                or body.get("tools")
                or brief["options"] != ["accept", "reject"]
                or brief["review_evidence"]
                != {
                    "schema": "wairu.workflow.evidence.v1",
                    "text": "Recorded check passed.",
                }
                or "quoted data from the workflow" not in system
            ):
                raise ValueError("The council request did not use the approved tool-free brief")
            if "source_round" in brief:
                if [seat["ballot"]["choice"] for seat in brief["previous_round"]] != [
                    "accept",
                    "reject",
                ]:
                    raise ValueError("The facilitator did not receive the sealed dissent")
                return json.dumps(
                    {
                        **({"order": ["second", "primary"], "reason": "Start with the objection."} if directed else {}),
                        "challenges": [
                            {
                                "source": "primary",
                                "target": "second",
                                "field": "verification",
                                "question": "Does this check address the objection?",
                            }
                        ]
                    }
                )
            primary = body["model"] == fixture.MODEL
            if directed:
                expected = (["second"] if primary else []) if "previous_round" in brief else ([] if primary else ["primary"])
                if [prior["seat"] for prior in brief["earlier_ballots"]] != expected:
                    raise ValueError("The workflow voter did not receive the preceding ballot")
            if (
                primary
                and "For each viable option, identify an observable acceptance condition."
                not in system
            ):
                raise ValueError("The voting request did not receive the bundled verifier role")
            if not primary and body["model"] != "deepseek-chat":
                raise ValueError("Unexpected voting model")
            if (
                brief.get("previous_round")
                and not primary
                and not brief.get("facilitator_question")
            ):
                raise ValueError("The selected seat did not receive the facilitator's question")
            if not pooled and not self.entered.is_set():
                self.entered.set()
                if not self.release.wait(25):
                    raise ValueError("Timed out waiting for the workflow monitor")
            return json.dumps(
                {
                    "choice": "accept" if primary or "facilitator_question" in brief else "reject",
                    "rationale": "The evidence supports this vote.",
                    "strongest_objection": "Check adjacent procedures.",
                    "verification": "Repeat the recorded check.",
                }
            )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text(
        "name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n"
    )
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    trace_dir = tmp_path / "council captures"
    trace_dir.mkdir()
    tracing = ("--council-trace-dir", str(trace_dir), "--trace-context", "--trace-council-http-bodies", "10")

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        startup_log = tmp_path / "provider-startup.out"
        env["COUNCIL_INITIALIZED_PROVIDERS"] = str(startup_log)
        expected_providers = {"deepseek", "moderator"}
        if pooled:
            expected_providers.add("fallback")
        scoped_startup = getattr(LLMCore, "supports_scoped_provider_startup", False)

        def check_provider_startup():
            initialized = set(startup_log.read_text(encoding="utf-8").splitlines())
            assert expected_providers <= initialized
            if scoped_startup:
                assert initialized == expected_providers
            startup_log.write_text("", encoding="utf-8")

        config = tmp_path / "wairu.toml"
        route = "pool:review" if pooled else f"deepseek/{fixture.MODEL}"
        order = 'order="facilitator"\nknowledge="latest"\n' if directed else ""
        with config.open("a") as stream:
            for name in ("moderator", "fallback", "unrelated"):
                stream.write(f'\n[providers.{name}]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                             f'base_url="{endpoint}/v1"\nthinking="disabled"\n')
            if pooled:
                stream.write(
                    '\n[routing.pools.review]\nstrategy="priority"\n'
                    f'targets=["deepseek:{fixture.MODEL}", "deepseek:deepseek-chat#fallback"]\n'
                )
            stream.write(
                f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n"
                f"\n[wairu.council.presets.release]\nrevision=1\nmax_rounds=2\n"
                f'seats=["primary={route}", "second=deepseek/deepseek-chat"]\n'
                f'facilitator="moderator/{fixture.MODEL}"\n'
                f"{order}"
                '[wairu.council.presets.release.roles]\nprimary="wairu/council/roles/verifier"\n'
            )
        original = config.read_text()

        def cli(*args, status=0, cut=None, cwd=workspace, json_lines=False):
            child = {**env, **({"COUNCIL_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, cwd, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            if json_lines:
                return [json.loads(line) for line in stdout.splitlines()]
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
        options = ("team/decide", "--council-preset", "release", "--budget", budget)
        plan = cli("workflow", "plan", *options)
        check_provider_startup()
        assert plan["version"] == 16
        assert plan["council"]["roster"]["max_model_calls"] == 5
        assert plan["council"]["roster"]["output_token_limit"] == 200

        def approve(*, terminal=False, scheduled=False):
            if scheduled:
                from wairu.sessions.schedule_rules import format_due

                cli("workflow", "schedule", "create", *options, "--expect", plan["sha256"],
                    "--at", format_due(int(time.time()) - 1))
                opened = cli("workflow", "schedule", "worker", "--once", *tracing)
                run = opened["id"]
            else:
                run = cli("workflow", "open", *options, "--expect", plan["sha256"])["id"]
                opened = cli("workflow", "run", run, *tracing)
            step = opened["steps"]["vote"]
            assert step["state"] == "awaiting_approval"
            assert step["request"]["arguments"]["evidence"]["text"] == "Recorded check passed."
            role = step["request"]["council"]["roster"]["voter_roles"]["primary"]
            assert role["id"] == "wairu/council/roles/verifier" and len(role["sha256"]) == 64
            if terminal:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(harness), "--config", str(config), "workflow", "attach", run],
                    {**env, "TERM": "xterm-256color"},
                    [
                        (b"Awaiting approval", b"\x1b[Ba"),
                        (b"Verifier 1.0.0", b"\t\r"),
                        (b"Approved vote", b"\x11"),
                    ],
                    cwd=workspace,
                    dimensions=(28, 80),
                    line_input=False,
                )
                approval = cli("workflow", "show", run)["steps"]["vote"]
                assert (
                    approval["approval"] == step["approval"] and approval["decision"] == "approved"
                )
            else:
                cli("workflow", "decide", run, step["approval"], "approve")
            return run, step["call_id"]

        run, council = approve(
            terminal=not pooled and importlib.util.find_spec("avui") is not None, scheduled=pooled,
        )
        command = ("workflow", "schedule", "worker", "--once") if pooled else ("workflow", "run", run)
        drift, _ = approve()
        assert not script.requests and not list(trace_dir.iterdir())
        check_provider_startup()
        if pooled:
            cli(*command, *tracing, cut="before_memo", status=-signal.SIGKILL)
        else:
            with ThreadPoolExecutor(max_workers=1) as executor:
                coordinator = executor.submit(cli, *command, *tracing, cut="before_seal", status=-signal.SIGKILL)
                try:
                    # The subprocess deadline already covers cold startup.
                    while not script.entered.wait(0.1):
                        if coordinator.done():
                            coordinator.result()
                            pytest.fail("The workflow exited before its first verified Council request.")
                    [live, *live_trace] = cli("workflow", "watch", run, "--step", "vote", "--recorded-captures",
                                              "--once", "--json", json_lines=True)
                    [voting] = live["steps"]
                    assert live["coordinator_active"] and voting["state"] == "running"
                    assert voting["child"]["id"] == council and voting["child"]["activity"]["coordinator_active"]
                    assert any(seat["state"] == "in_progress" for seat in voting["child"]["activity"]["seats"])
                    assert any(row["type"] == "watch.trace_state" and row["state"] == "following"
                               for row in live_trace)
                    assert any(row.get("link") == "verified" and row["trace"].get("request_text_candidate")
                               for row in live_trace)
                    assert "Recorded check passed." not in json.dumps([live, *live_trace])
                finally:
                    script.release.set()
                coordinator.result()
        check_provider_startup()
        [initial_capture] = trace_dir.glob("*.jsonl")
        assert initial_capture.stat().st_mode & 0o777 == 0o600
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(script.requests) == len(attempts) == 5 and not script.failures
        assert all(
            row["state"] == "settled" and row["owner"].startswith(f"council/{council}/")
            for row in attempts
        )
        partial = cli("council", "show", council)
        assert partial["status"] == "incomplete" and not partial["unconfirmed"]
        [interrupted, *capture_rows] = cli("workflow", "watch", run, "--step", "vote", "--recorded-captures",
                                          "--once", "--json", json_lines=True)
        assert not interrupted["coordinator_active"]
        [voting] = interrupted["steps"]
        assert voting["state"] == "running" and voting["child"]["start_sequence"] <= interrupted["through_seq"]
        assert any(row["type"] == "watch.trace_state" and row["state"] == "interrupted" for row in capture_rows)
        if directed:
            assert partial["order"] == "facilitator" and partial["knowledge"] == "latest"
            results = [row["body"]["record"]["seat"] for row in partial["events"] if row["kind"] == "seat.returned"]
            assert results == ["primary", "second", "second", "primary"]
        cli("council", "resume", council, status=2)
        config.write_text(original.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
        cli(*command, *tracing, cut="after_memo", status=-signal.SIGKILL)
        [recovered_capture] = set(trace_dir.glob("*.jsonl")) - {initial_capture}
        finished = cli(*command, *tracing)
        assert startup_log.read_text(encoding="utf-8") == ""
        assert set(trace_dir.glob("*.jsonl")) == {initial_capture, recovered_capture}
        vote = finished["steps"]["vote"]
        assert vote["state"] == "succeeded" and vote["recovery"] == "sealed_council"
        assert vote["outputs"]["recommendation"] == "accept" and vote["outputs"]["rounds"] == 2
        assert vote["outputs"]["council"] == council
        memo = cli("council", "show", council)
        assert memo["workflow"]["workflow"] == run
        assert memo["rounds"][0]["status"] == "unresolved"
        assert memo["rounds"][0]["votes"] == {"accept": 1, "reject": 1}
        assert memo["votes"] == {"accept": 2, "reject": 0}
        assert all(row["destination_revision"] for row in memo["seats"])
        if pooled:
            assert memo["seats"][0]["pool_spend"]["attempt"] in {row["id"] for row in attempts}
        assert cli("budget", "show", budget, "--attempts")["attempts"] == attempts
        assert len(script.requests) == 5 and decision.read_text() == "Pending\n"
        [snapshot, *watch] = cli("council", "watch", council, "--recorded-captures", "--once", "--json",
                                 json_lines=True)
        assert snapshot["state"] == "closed"
        trace_states = [row for row in watch if row["type"] == "watch.trace_state"]
        assert {row["path"] for row in trace_states} == {str(initial_capture), str(recovered_capture)}
        prepared = [row for row in watch if "context" in row.get("trace", {})]
        assert len(prepared) == 5
        assert all(row["link"] == "verified" and row["trace"]["tools"] == 0 for row in prepared)
        assert {row["round"] for row in prepared if row["participant"] == "facilitator"} == {2}
        assert "Recorded check passed." not in json.dumps(watch)
        cli("council", "watch", council, "--recorded-captures", "--once", cwd=tmp_path, status=2)
        captures = (str(initial_capture), str(recovered_capture))
        timeline = cli("trace", "timeline", *captures)
        assert timeline["council_id"] == council
        assert timeline["workflow"]["run"] == run and timeline["workflow"]["step"] == "vote"
        from wairu.sessions.journal import SessionJournal

        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        events = list(journal.replay(str(workspace), "workflow", run))
        [approval] = [event["seq"] for event in events
                      if event["kind"] == "step.decided" and event["body"]["step"] == "vote"]
        [start] = [event["seq"] for event in events
                   if event["kind"] == "step.started" and event["body"]["step"] == "vote"]
        assert timeline["workflow"] == {"run": run, "step": "vote", "approval_sequence": approval, "started_sequence": start}
        owned = cli("workflow", "timeline", run, "vote")
        assert owned["kind"] == "council" and owned["report"]["workflow"] == timeline["workflow"]
        assert [source["path"] for source in owned["report"]["captures"]] == list(captures)
        assert owned["report"]["events"] == timeline["events"]
        cli("workflow", "timeline", run, "record", status=2)
        moved = recovered_capture.with_suffix(".saved")
        recovered_capture.rename(moved)
        try:
            partial = cli("workflow", "timeline", run, "vote")["report"]
            assert partial["catalog"]["unavailable"] == [{"run": timeline["captures"][1]["run"], "state": "missing"}]
            assert len(partial["captures"]) == 1 and partial["events"][-1]["kind"] == "council.closed"
        finally:
            moved.rename(recovered_capture)
        if not pooled and hasattr(socket, "SO_PEERCRED"):
            from tests.integration.test_shared_workflow import companion_child

            remote_step, remote = companion_child(workspace, Path(env["HOME"]), run, "vote", council, sibling="record")
            assert remote_step["state"] == "succeeded" and remote_step["service"]["votes"] == memo["votes"]
            assert remote["kind"] == "council" and remote["report"]["workflow"] == timeline["workflow"]
            assert not remote["report"]["captures"]
            assert any(row["kind"] == "facilitator.started" for row in remote["report"]["events"])
        assert [capture["closed"] for capture in timeline["captures"]] == [False, True]
        assert all(not capture["unavailable_links"] for capture in timeline["captures"])
        assert all(capture["http_bodies"]["version"] == 1 for capture in owned["report"]["captures"])
        [facilitator] = [row for row in timeline["events"] if row["kind"] == "facilitator.started"]
        [observation] = facilitator["observed_in"]
        [attempt] = observation["routes"]
        assert [exchange["status_code"] for exchange in attempt["http"]["exchanges"]] == [200]
        prepared = cli("trace", "inputs", captures[0], str(attempt["number"]))
        assert prepared["status"] == "observed" and prepared["basis"]["facilitator_started_sequence"] == facilitator["sequence"]
        assert prepared["basis"]["source_seal_sequence"] == facilitator["source_seal_sequence"]
        assert prepared["adapter_slots"] == {
            "system": {"position": 1, "status": "matched"}, "query": {"position": 2, "status": "matched"},
        }
        assert all(row["state"] == "included" for row in prepared["basis"]["ballots"])
        payload = tmp_path / "workflow-council-request.json"
        body = cli("trace", "body", captures[0], str(attempt["number"]), "1", "--direction", "request",
                   "--output", str(payload))
        assert body["state"] == "complete"
        request = json.loads(payload.read_bytes())
        assert request in [entry["body"] for entry in script.requests]
        assert "Recorded check passed." in json.dumps(request)
        trace_status = cli("trace", "retention", captures[1])
        assert trace_status["observed_directions"] == 0
        exported = tmp_path / "shareable-workflow-council.json"
        cli("trace", "export", captures[0], "--output", str(exported))
        assert "Recorded check passed." not in exported.read_text()
        assert "http_bodies" not in exported.read_text()
        assert cli("trace", "show", captures[1])["provider_attempts"] == []
        cli("trace", "timeline", *captures, cwd=tmp_path, status=2)
        for path in (initial_capture, recovered_capture):
            text = path.read_text()
            assert all(private not in text for private in ("Recorded check passed.", "decision.txt", "Is the recorded procedure ready?"))
        if not pooled and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [str(harness), "--config", str(config), "workflow", "attach", run],
                {**env, "TERM": "xterm-256color"},
                [(b"Awaiting approval", b"\x1b[Bl"), ((b"Workflow step vote", b"F4 Trace"), b"\x1bOS"),
                 ((b"Saved trace", b"F9 request text"), b"\x1b[20~"),
                 ((b"Private request text", b"Message 1"), b"\x1b"), (b"request text", b"\x1b"),
                 (b"Workflow step vote", b"\x1b"),
                 (b"Awaiting approval", b"\x11")],
                cwd=workspace, dimensions=(28, 80), line_input=False,
            )
        patch = finished["steps"]["record"]
        assert patch["state"] == "awaiting_approval"
        cli("workflow", "decide", run, patch["approval"], "approve")
        assert cli(*command)["state"] == "completed"
        assert decision.read_text() == "accept\n"

        refused = cli("workflow", "run", drift, status=1)
        assert refused["steps"]["vote"]["reason"] == "council_roster_changed"
        assert len(script.requests) == 5
        config.write_text(original)
        held, held_council = approve()
        cli("workflow", "run", held, *tracing, cut="seat_unknown", status=-signal.SIGKILL)
        traces = set(trace_dir.glob("*.jsonl"))
        before = len(script.requests)
        unknown = cli("workflow", "run", held, *tracing, status=1)
        assert unknown["state"] == "recovery_pending"
        assert unknown["steps"]["vote"]["reason"] == "council_request_unconfirmed"
        assert unknown["steps"]["record"]["state"] == "pending"
        assert cli("council", "show", held_council)["unconfirmed"] and len(script.requests) == before
        assert traces == set(trace_dir.glob("*.jsonl"))

        # A file names a council but does not prove its link to the workflow.
        with journal.transaction(write=True) as db:
            opening = json.loads(db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (council,)).fetchone()["body"])
            opening["review_evidence"]["text"] = "Different evidence"
            db.execute("UPDATE events SET body=? WHERE stream=? AND seq=1", (json.dumps(opening), council))
        cli("trace", "timeline", *captures, status=2)
        [invalid] = cli("workflow", "watch", run, "--step", "vote", "--recorded-captures", "--once", "--json",
                        json_lines=True)
        [invalid_vote] = invalid["steps"]
        assert invalid_vote["step"] == "vote" and invalid_vote["state"] == "succeeded"
        assert invalid_vote["child_state"] == "unavailable" and "child" not in invalid_vote
