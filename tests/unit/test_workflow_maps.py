import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.test_workflows import plan, step
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.schedule_rules import ScheduleRule
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.workflow_plan import ASK, GLOB, PATCH, READ
from wairu.sessions.workflow_schedules import WorkflowSchedules
from wairu.sessions.workflows import Workflows, WorkflowTools

SOURCE = {"step": "discover", "output": "files"}
FIND = step("discover", GLOB, {"pattern": "*.txt"}, exports=["files", "count"])


def mapped(name, tool=READ, arguments=None, **kwargs):
    return step(name, tool, {"path": {"item": True}, **(arguments or {})}, for_each=SOURCE, **kwargs)


async def test_map_requires_a_typed_path_roster_and_explicit_aggregate(tmp_path):
    host = await WorkflowTools.load(tmp_path, {})
    read = mapped("pages", exports=["text"], collect=["count", "items", "text"])
    with pytest.raises(ValueError, match=r"exported files\.glob list"):
        plan(host, [step("discover", GLOB, {"pattern": "*.txt"}), read])
    with pytest.raises(ValueError, match="roster-bound path"):
        plan(host, [FIND, mapped("pages", arguments={"path": {"item": 1}})])
    with pytest.raises(ValueError, match="roster-bound path"):
        plan(host, [FIND, mapped("pages", arguments={"expected_revision": "absent"})])
    with pytest.raises(ValueError, match="most 128 mapped calls"):
        plan(host, [FIND, *(mapped(f"map{pos}") for pos in range(9))])
    with pytest.raises(ValueError, match="explicitly exported"):
        plan(host, [FIND, mapped("pages", exports=["text"]), step(
            "patch", PATCH, {"path": "report", "old_string": "old", "new_string": {"step": "pages", "output": "text"}},
        )])
    with pytest.raises(ValueError, match="invalid type"):
        plan(host, [FIND, read, step(
            "patch", PATCH, {"path": "report", "old_string": "old", "new_string": {"step": "pages", "output": "items"}},
        )])

    definition = plan(host, [read, FIND])
    assert definition["version"] == 8 and definition["maximum_mapped_calls"] == 16
    assert definition["steps"][1]["needs"] == ["discover"]
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    report = await store.run(store.open(definition)["id"], host)
    assert report["state"] == "completed"
    assert report["steps"]["pages"]["outputs"] == {"count": 0, "items": [], "text": "[]"}


async def test_mapped_model_evidence_requires_complete_reads_and_replays_no_hooks(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("example\n")
    host = await WorkflowTools.load(tmp_path, {})
    arguments = {"instruction": "Inspect the file.", "evidence": {"item": True}}

    def ask(**spec):
        return step("ask", ASK, arguments, for_each=SOURCE, **spec)

    with pytest.raises(ValueError, match="positive item_budget_nusd"):
        plan(host, [FIND, ask()], model={})
    with pytest.raises(ValueError, match="positive item_budget_nusd"):
        plan(host, [FIND, ask(item_budget_nusd=True)], model={})
    with pytest.raises(ValueError, match="roster-bound evidence"):
        plan(host, [FIND, step("ask", ASK, {**arguments, "evidence": "literal"},
                              for_each=SOURCE, item_budget_nusd=100)], model={})

    async def unexpected_model(*args):
        pytest.fail("Incomplete evidence reached a model")

    model = {"budget": "fixture"}
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    definition = plan(host, [FIND, ask(item_budget_nusd=100)], model=model)
    (tmp_path / "a.txt").write_text("a" * (host.files.max_read_size + 1))
    result = await store.run(store.open(definition)["id"], host, model_client=unexpected_model)
    assert "complete bounded read" in result["steps"]["ask:1"]["reason"]
    (tmp_path / "a.txt").write_text("example\n")

    hook = {"wairu": {"hooks": {"pre_tool": [sys.executable, "-c", "pass"]}}}
    hosted = await WorkflowTools.load(tmp_path, hook)
    definition = plan(hosted, [FIND, ask(item_budget_nusd=100)], model=model)
    run = store.open(definition)["id"]
    record = JournalWriter.record

    async def interrupted(writer, command, kind, body, **kwargs):
        seq = await record(writer, command, kind, body, **kwargs)
        if kind == "step.evidence_started":
            raise asyncio.CancelledError("cut at evidence admission")
        return seq

    with monkeypatch.context() as patch:
        patch.setattr(JournalWriter, "record", interrupted)
        with pytest.raises(asyncio.CancelledError, match="cut at evidence admission"):
            await store.run(run, hosted, model_client=unexpected_model)

    resumed = (await store.run(run, hosted, model_client=unexpected_model))["steps"]["ask:1"]
    assert resumed["state"] == "unconfirmed" and resumed["reason"] == "mapped_evidence_hook_outcome_unknown"


async def test_item_budget_limits_all_concurrent_seats_but_keeps_shared_budget_authoritative(tmp_path):
    quote_type = pytest.importorskip("llmcore.routing.reservations").SpendQuote
    quote = quote_type("fixture", "review", "rev", 9, 1, 1, 1)
    ledger = BudgetLedger(SessionJournal(tmp_path / "journal"), str(tmp_path))
    budget = ledger.create(quote.ceiling_nusd * 2, 9)
    cap = quote.ceiling_nusd
    item_a = BudgetLedger(ledger.journal, ledger.workspace, owner_limit=("council/a/", cap))
    item_b = BudgetLedger(ledger.journal, ledger.workspace, owner_limit=("council/b/", cap))
    item_c = BudgetLedger(ledger.journal, ledger.workspace, owner_limit=("council/c/", cap))

    def admit(scope, owner):
        return asyncio.to_thread(scope.reserve, budget, owner, owner, quote, dispatch=True)

    outcomes = await asyncio.gather(
        admit(item_a, "council/a/first"), admit(item_a, "council/a/second"), return_exceptions=True,
    )
    assert outcomes.count(None) == 1
    assert "item budget" in str(next(outcome for outcome in outcomes if outcome))
    await admit(item_b, "council/b/first")
    with pytest.raises(ValueError, match="Shared budget"):
        await admit(item_c, "council/c/first")
    assert ledger.status(budget)["held"] == cap * 2


async def test_map_reads_refill_a_slot_under_the_workflow_job_limit(tmp_path, monkeypatch):
    for name in ("c.txt", "b.txt", "a.txt"):
        (tmp_path / name).write_text(f"content {name}\n")
    host = await WorkflowTools.load(tmp_path, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    definition = plan(host, [FIND, mapped("pages", exports=["text"], collect=["items"])], jobs=2)
    release = asyncio.Event()
    active = set()
    finish = []
    invoke = host.invoke

    async def read(tool, arguments):
        if tool != READ:
            return await invoke(tool, arguments)
        name = Path(arguments["path"]).name
        active.add(name)
        assert len(active) <= 2
        if name == "a.txt":
            await asyncio.wait_for(release.wait(), 30)
        if name == "c.txt":
            assert "a.txt" in active and finish == ["b.txt"]
            release.set()
        result = await invoke(tool, arguments)
        active.remove(name)
        finish.append(name)
        return result

    monkeypatch.setattr(host, "invoke", read)
    report = await store.run(store.open(definition)["id"], host)
    assert report["state"] == "completed"
    rows = report["steps"]["pages"]["outputs"]["items"]
    assert [(row["step"], row["path"], row["outputs"]["text"]) for row in rows] == [
        ("pages:1", "a.txt", "content a.txt"), ("pages:2", "b.txt", "content b.txt"), ("pages:3", "c.txt", "content c.txt"),
    ]


async def test_map_preserves_approved_sibling_and_denied_item_after_expansion(tmp_path, monkeypatch):
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text("draft\n")
    host = await WorkflowTools.load(tmp_path, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    definition = plan(host, [FIND, mapped(
        "edits", PATCH, {"old_string": "draft", "new_string": "checked"}, collect=["items"],
    )])
    run = store.open(definition)["id"]
    write = JournalWriter.record

    async def stop_after_expansion(writer, command, kind, body, **kwargs):
        sequence = await write(writer, command, kind, body, **kwargs)
        if kind == "step.expanded":
            raise asyncio.CancelledError
        return sequence

    with monkeypatch.context() as scoped:
        scoped.setattr(JournalWriter, "record", stop_after_expansion)
        with pytest.raises(asyncio.CancelledError):
            await store.run(run, host)

    (tmp_path / "a.txt").rename(tmp_path / "moved")
    (tmp_path / "a.txt").symlink_to(tmp_path / "moved")
    (tmp_path / "d.txt").write_text("arrived later\n")
    offered = (await store.run(run, host))["steps"]
    assert offered["edits:1"]["state"] == "failed" and offered["edits:1"]["reason"] == "A mapped file changed its resolved path"
    assert "edits:4" not in offered
    await store.decide(run, offered["edits:2"]["approval"], False)
    await store.decide(run, offered["edits:3"]["approval"], True)
    finished = await store.run(run, host)
    assert finished["state"] == "partial" and finished["steps"]["edits"]["reason"] == "mapped_items_incomplete"
    assert "outputs" not in finished["steps"]["edits"]
    assert finished["steps"]["edits:2"]["state"] == "denied"
    assert (tmp_path / "b.txt").read_text() == "draft\n"
    assert (tmp_path / "c.txt").read_text() == "checked\n"
    assert finished["steps"]["edits:3"]["bound_revision"] != finished["steps"]["edits:3"]["revision"]


async def test_map_aggregate_cap_keeps_the_original_successful_child_receipt(tmp_path, monkeypatch):
    (tmp_path / "~literal.txt").write_text("an independently saved page\n")
    host = await WorkflowTools.load(tmp_path, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    definition = plan(host, [FIND, mapped("pages", exports=["text"], collect=["text"])])
    monkeypatch.setattr("wairu.sessions.workflow_maps.MAX_COLLECTION_BYTES", 16)
    report = await store.run(store.open(definition)["id"], host)
    assert report["steps"]["pages"]["state"] == "failed"
    assert report["steps"]["pages"]["reason"] == "mapped_output_too_large"
    assert "outputs" not in report["steps"]["pages"]
    assert report["steps"]["pages:1"]["path"] == "~literal.txt"
    assert report["steps"]["pages:1"]["outputs"] == {"text": "an independently saved page"}


async def test_map_scheduled_approvals_expire_per_item(tmp_path, monkeypatch):
    clock = [100]
    time = SimpleNamespace(time=lambda: clock[0])
    monkeypatch.setattr("wairu.sessions.workflows.time", time)
    monkeypatch.setattr("wairu.sessions.workflow_schedules.time", time)
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("draft\n")
    host = await WorkflowTools.load(tmp_path, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    runs = WorkflowSchedules(store)
    definition = plan(host, [FIND, mapped("edit", PATCH, {"old_string": "draft", "new_string": "checked"})])
    runs.create(definition, ScheduleRule(anchor_utc=100), 10)

    async def drive(run, cursor):
        return await store.run(run, host, worker_cursor=cursor)

    (offered,) = [report async for report in runs.run_due(drive)]
    run = offered["id"]
    pending = offered["steps"]
    await store.decide(run, pending["edit:1"]["approval"], True)
    (one_done,) = [report async for report in runs.run_due(drive)]
    assert one_done["steps"]["edit:1"]["state"] == "succeeded"
    assert one_done["yielded"]["approval_expiry"] == 110
    assert [report async for report in runs.run_due(drive)] == []
    clock[0] = 110
    (closed,) = [report async for report in runs.run_due(drive)]
    assert closed["state"] == "partial" and closed["steps"]["edit"]["reason"] == "mapped_items_incomplete"
    assert store.approval_status(run, pending["edit:2"]["approval"], step="edit:2")["state"] == "expired"
    assert (tmp_path / "a.txt").read_text() == "checked\n" and (tmp_path / "b.txt").read_text() == "draft\n"
