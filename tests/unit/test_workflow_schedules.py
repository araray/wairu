from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tests.unit.test_workflows import plan, step
from tests.unit.test_shared_spending import Quote
from wairu.sessions.journal import SessionJournal
from wairu.sessions.schedule_access import PAGE_SIZE, ScheduleAccess
from wairu.sessions.schedule_rules import ScheduleRule, scheduled_time
from wairu.sessions.spending import BudgetLedger, budget_denial
from wairu.sessions.workflow_councils import waiting_council_budget
from wairu.sessions.workflow_notifications import enroll_webhook
from wairu.sessions.workflow_plan import ASK, PATCH, READ
from wairu.sessions.workflow_schedules import WorkflowSchedules
from wairu.sessions.workflows import Workflows, WorkflowTools


@pytest.fixture
def schedules(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "source.txt").write_text("pending\n")
    return WorkflowSchedules(Workflows(SessionJournal(tmp_path / "journal"), root))


@pytest.mark.asyncio
async def test_workflow_schedule_atomic_delivery_and_overlap(schedules, monkeypatch):
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    definition = plan(host, [step("read", READ, {"path": "source.txt"})])
    monkeypatch.setenv("WAIRU_TEST_HOOK", "http://127.0.0.1:1/unused")
    spec = schedules.create(
        definition, ScheduleRule(anchor_utc=10, interval_seconds=5), 300, now=9,
        webhook=enroll_webhook("WAIRU_TEST_HOOK"),
    )

    with monkeypatch.context() as cut:

        def lose_process(db, schedule, tail, action, state):
            assert action == "delivered" and state["last_run"] is not None
            raise RuntimeError("lost before cursor advance")

        cut.setattr(schedules, "_write", lose_process)
        with pytest.raises(RuntimeError, match="lost before cursor advance"):
            schedules.deliver(21)
    assert schedules.show(spec["id"])["last_run"] is None
    assert schedules.workflows.list(10) == []
    assert schedules.notifications(spec["id"], 10) == []

    with ThreadPoolExecutor(2) as workers:
        list(workers.map(schedules.deliver, [21, 21]))
    current = schedules.show(spec["id"])
    assert current["last_due_utc"] == 20 and current["coalesced"] == 2
    ((run_id, cursor),) = schedules.due(21)
    assert current["last_run"] == run_id and cursor == 1
    queued, = schedules.notifications(spec["id"], 10)
    assert queued["run_id"] == run_id and queued["state"] == "pending"
    schedules.deliver(25)
    assert schedules.show(spec["id"])["overlap_skipped"] == 1
    finished = await schedules.workflows.run(run_id, host, worker_cursor=cursor)
    assert finished["state"] == "completed" and finished["plan"] == definition
    assert schedules.due(25) == []

    schedules.deliver(30)
    (next_run,) = schedules.due(30)
    assert next_run[0] != run_id
    assert schedules.workflows.show(next_run[0])["schedule"]["due_utc"] == 30
    with pytest.raises(ValueError, match="revision changed"):
        schedules.change(spec["id"], 2, "pause", now=30)
    paused = schedules.change(spec["id"], 1, "pause", now=30)
    assert paused["revision"] == 2 and schedules.due(30) == []
    assert schedules.workflows.show(next_run[0])["state"] == "cancelled"
    resumed = schedules.change(spec["id"], 2, "resume", now=30)
    assert resumed["next_due_utc"] == 35

    replacement = plan(host, [step("new", READ, {"path": "source.txt"})])
    edited = schedules.change(
        spec["id"], 3, "edit", rule=ScheduleRule(anchor_utc=35), plan=replacement, now=30
    )
    assert edited["plan_sha256"] == replacement["sha256"]
    schedules.deliver(35)
    ((replaced_run, _),) = schedules.due(35)
    latest = schedules.workflows.show(replaced_run)
    assert latest["plan"] == replacement and latest["schedule"]["revision"] == 4
    assert schedules.workflows.show(run_id)["plan"] == definition


async def test_shared_schedule_pages_keep_catalog_order_and_reviewed_history(schedules):
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    definition = plan(host, [step("read", READ, {"path": "source.txt"})])
    rule = ScheduleRule(anchor_utc=scheduled_time("2050-01-01T00:00:00Z"))
    ids = {schedules.create(definition, rule, 300)["id"] for _ in range(PAGE_SIZE + 2)}
    access = ScheduleAccess(schedules.journal, schedules.workspace)
    first = access.list("workflow")
    newer = schedules.create(definition, rule, 300)["id"]
    second = access.list("workflow", before=first["next_before"])
    assert len(first["schedules"]) == PAGE_SIZE and len(second["schedules"]) == 2
    assert {row["id"] for row in first["schedules"] + second["schedules"]} == ids
    assert newer not in ids and second["next_before"] is None

    for revision in range(1, PAGE_SIZE + 2):
        action = "pause" if revision % 2 else "resume"
        access.change("workflow", newer, revision, action, command_id=uuid4().hex)
    history = access.history("workflow", newer)
    access.change("workflow", newer, PAGE_SIZE + 2, "delete", command_id=uuid4().hex)
    remainder = access.history("workflow", newer, after=history["next_after"], through=history["through_seq"])
    assert [row["seq"] for row in history["events"] + remainder["events"]] == list(range(1, PAGE_SIZE + 3))
    assert remainder["events"][-1]["event"] == "schedule.pause"
    assert access.show("workflow", newer)["state"] == "deleted"


@pytest.mark.parametrize("url", [
    "http://webhook.example/path", "https://user:secret@webhook.example/path",
    "https://webhook.example/path#secret", "file:///local/path",
])
def test_workflow_webhook_requires_a_safe_destination_without_echoing_it(monkeypatch, url):
    monkeypatch.setenv("WAIRU_TEST_HOOK", url)
    with pytest.raises(ValueError) as rejected:
        enroll_webhook("WAIRU_TEST_HOOK")
    assert url not in str(rejected.value)


async def test_workflow_calendar_edit_fences_old_deliveries_and_preserves_finite_count(schedules):
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    definition = plan(host, [step("read", READ, {"path": "source.txt"})])
    spring = scheduled_time("2027-03-27T00:00:00Z")
    old = schedules.create(definition, ScheduleRule(anchor_utc=spring), 300, now=spring)
    assert old["version"] == 1 and "rrule" not in old["rule"]
    schedules.deliver(spring)
    original = schedules.show(old["id"])["last_run"]
    rule = ScheduleRule.parse(None, None, None, None, None,
                              rrule="DTSTART;TZID=Europe/Paris:20270327T023000\nRRULE:FREQ=DAILY;COUNT=3")
    edited = schedules.change(old["id"], 1, "edit", rule=rule, now=spring)
    assert edited["version"] == 2 and schedules.workflows.show(original)["state"] == "cancelled"
    resumed = WorkflowSchedules(schedules.workflows)
    resumed.deliver(scheduled_time("2027-04-01T00:00:00Z"))
    result = resumed.show(old["id"])
    assert result["coalesced"] == 2 and result["next_due_utc"] is None
    assert result["last_due_utc"] == scheduled_time("2027-03-30T00:30:00Z")
    assert resumed.workflows.show(result["last_run"])["schedule"]["revision"] == 2


async def test_workflow_excessive_zoned_catchup_is_visible_without_inventing_an_occurrence(schedules, monkeypatch):
    monkeypatch.setattr("wairu.sessions.schedule_rules.MAX_CATCHUP", 2)
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    definition = plan(host, [step("read", READ, {"path": "source.txt"})])
    anchor = scheduled_time("2027-01-01T00:00:00Z")
    rule = ScheduleRule.parse(None, None, None, "Asia/Kolkata", None, cron="* * * * *")
    created = schedules.create(definition, rule, 300, now=anchor)
    schedules.deliver(anchor + 600)
    current = schedules.show(created["id"])
    assert current["state"] == "suspended" and current["suspension"] == "recurrence_catchup_limit"
    assert current["last_run"] is None and current["last_due_utc"] is None and current["coalesced"] == 0


@pytest.mark.asyncio
async def test_scheduled_approval_parks_wakes_and_expires(schedules, monkeypatch):
    seconds = [100]
    time = SimpleNamespace(time=lambda: seconds[0])
    monkeypatch.setattr("wairu.sessions.workflows.time", time)
    monkeypatch.setattr("wairu.sessions.workflow_schedules.time", time)
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    definition = plan(
        host,
        [
            step(
                "edit",
                PATCH,
                {
                    "path": "source.txt",
                    "old_string": "pending",
                    "new_string": "done",
                },
            )
        ],
    )
    spec = schedules.create(definition, ScheduleRule(anchor_utc=100, interval_seconds=20), 10)

    async def drive(run, cursor):
        return await schedules.workflows.run(run, host, worker_cursor=cursor)

    (offered,) = [result async for result in schedules.run_due(drive)]
    request = offered["steps"]["edit"]
    assert offered["claimed"] and request["approval_expires_at"] == 110
    assert [result async for result in schedules.run_due(drive)] == []
    seconds[0] = 110
    with pytest.raises(ValueError, match="approval expired"):
        await schedules.workflows.decide(offered["id"], request["approval"], True)
    (expired,) = [result async for result in schedules.run_due(drive)]
    assert expired["steps"]["edit"]["reason"] == "approval_expired"
    assert expired["state"] == "failed"

    seconds[0] = 120
    (second,) = [result async for result in schedules.run_due(drive)]
    paused = schedules.change(spec["id"], 1, "pause")
    assert paused["state"] == "paused" and second["id"] == paused["last_run"]
    await schedules.workflows.decide(second["id"], second["steps"]["edit"]["approval"], True)
    (finished,) = [result async for result in schedules.run_due(drive)]
    assert finished["state"] == "completed"
    assert (host.root / "source.txt").read_text() == "done\n"


@pytest.mark.asyncio
async def test_schedule_policy_drift_parks_without_reissuing(schedules):
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    definition = plan(host, [step("read", READ, {"path": "source.txt"})])
    spec = schedules.create(definition, ScheduleRule(anchor_utc=10), 300, now=9)
    moved = await WorkflowTools.load(
        host.root, {"wairu": {"plugins": {"files": {"max_read_size": 24}}}}
    )

    async def drive(run, cursor):
        return await schedules.workflows.run(run, moved, worker_cursor=cursor)

    (blocked,) = [result async for result in schedules.run_due(drive)]
    assert (
        not blocked["claimed"] and blocked["worker"]["reason"] == "worker_configuration_unavailable"
    )
    assert [result async for result in schedules.run_due(drive)] == []
    recovered = await schedules.workflows.run(blocked["id"], host)
    assert recovered["state"] == "completed" and recovered["claimed"]
    assert schedules.show(spec["id"])["last_run"] == recovered["id"]


def test_council_resend_ignores_other_voters_when_scheduling_a_budget_wake():
    service = {
        "authorized_retry": {"selected_seq": 6, "replacement_seq": 9},
        "budget_waiting": [{"started_seq": 8, "denial": {"limit_nusd": 460, "required_nusd": 50}}],
    }
    record = {
        "request": {"council": {"roster": {"budget_id": "shared"}}},
        "recovery_pending": True,
        "reason": "council_request_unconfirmed",
        "service": service,
    }
    assert waiting_council_budget(record) is None

    service["budget_waiting"].append({"started_seq": 9, "denial": {"limit_nusd": 500, "required_nusd": 200}})
    assert waiting_council_budget(record) == ("shared", 500, 200)

    record["reason"] = "council_roster_changed"
    assert waiting_council_budget(record) is None


async def test_budget_wake_survives_consuming_the_funds_before_worker_loss(schedules, monkeypatch):
    host = await WorkflowTools.load(Path(schedules.workspace), {})
    ledger = BudgetLedger(schedules.journal, schedules.workspace)
    quote = Quote()
    budget = ledger.create(quote.ceiling_nusd, quote.output_limit)
    ledger.reserve(budget, "peer", "hold", quote)
    route = {"instance": "fixture", "provider": "fixture", "model": "example", "target": "fixture:example#fixture",
             "store": "fixture", "destination_revision": "a" * 64, "budget": budget, "output_limit": quote.output_limit}
    definition = plan(host, [step("ask", ASK, {"instruction": "Review the evidence."})], model=route)
    schedules.create(definition, ScheduleRule(anchor_utc=100), 120, now=100)
    clock = SimpleNamespace(time=lambda: 100)
    monkeypatch.setattr("wairu.sessions.workflows.time", clock)
    monkeypatch.setattr("wairu.sessions.workflow_schedules.time", clock)

    async def provider(_client, writer, _step, record, **_options):
        attempt = record["call_id"]
        owner = f"workflow/{writer.id}/{attempt}"
        if ledger.attempt_state(budget, owner, attempt) == "started":
            ledger.finish(budget, owner, attempt, {"prompt_tokens": 1, "completion_tokens": 1}, quote.model)
            return {"state": "succeeded", "value": {}}
        try:
            ledger.reserve(budget, owner, attempt, quote, dispatch=True)
        except ValueError as exc:
            return {"state": "running", "recovery_pending": True, "reason": "model_budget_wait",
                    "service": {"call_id": attempt, "attempt": attempt, "attempt_number": 1, "spend_state": None,
                                "budget_denial": budget_denial(exc)}}
        # Admission consumed the same-cap balance that woke the occurrence.
        raise RuntimeError("lost worker after reservation")

    monkeypatch.setattr("wairu.sessions.workflows.run_workflow_model", provider)

    async def drive(run, cursor):
        return await schedules.workflows.run(run, host, model_client=object(), worker_cursor=cursor)

    (offer,) = [result async for result in schedules.run_due(drive)]
    run = offer["id"]
    await schedules.workflows.decide(run, offer["steps"]["ask"]["approval"], True)
    (waiting,) = [result async for result in schedules.run_due(drive)]
    assert schedules.due(100) == [] and waiting["yielded"]["waiting_budget_funds"] == {budget: quote.ceiling_nusd}
    ledger.transition_reserved(budget, "peer", "hold", release=True)
    assert schedules.due(100) == [(run, waiting["through_seq"])]
    with pytest.raises(RuntimeError, match="lost worker after reservation"):
        _ = [result async for result in schedules.run_due(drive)]
    interrupted = schedules.workflows.show(run)
    assert interrupted["resumed"]["yield_seq"] == waiting["through_seq"]
    assert ledger.status(budget)["available"] == 0 and schedules.due(100) == [(run, interrupted["through_seq"])]
    (finished,) = [result async for result in schedules.run_due(drive)]
    assert finished["state"] == "completed" and schedules.due(100) == []
    assert [row["state"] for row in ledger.status(budget, attempts=True)["attempts"]] == ["released", "settled"]
