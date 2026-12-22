"""Roster projection through the AVUI graph with full-sized batches and missed updates."""

import asyncio
import sqlite3
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("avui")

from avui.backend import HeadlessBackend
from avui.widgets import AgentTaskState

from wairu.host.client import HostConnectionError
from wairu.host.service import HostService
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.swarm_retry import batch_retries
from wairu.sessions.swarm_view import (
    SWARM_BATCH_PAGE_SIZE,
    format_swarm_progress,
    project_swarm_view,
    read_swarm_batch_page,
    read_swarm_roster,
    swarm_batch_label,
)
from wairu.subagents import SubagentResult
from wairu.tui.swarm_inspector import SwarmInspector


def test_progress_keeps_settled_siblings_and_counts_only_current_worker_activity():
    roster = {"generation": 2, "members": [
        {"state": "completed", "generation": 1},
        {"state": "started", "generation": 1},
        {"state": "started", "generation": 2},
        {"state": "saved tool request", "generation": 2},
    ]}
    assert format_swarm_progress(roster) == "Swarm g2 · 1/4 completed · 1 running · 1 queued · 1 unconfirmed"


def test_scheduled_progress_distinguishes_workers_without_tickets_from_held_slots():
    roster = {"generation": 2, "dispatch_control": True, "members": [
        {"ordinal": 1, "state": "started", "generation": 2},
        {"ordinal": 2, "state": "started", "generation": 2},
        {"ordinal": 3, "state": "started", "generation": 2},
        {"ordinal": 4, "state": "started", "generation": 2, "retained_completion": True},
        {"ordinal": 5, "state": "started", "generation": 1},
    ], "routes": [
        {"provider": "primary", "model": "review", "blocked_until": 0, "active_members": [2, 3, 4, 5]},
    ]}
    progress = format_swarm_progress(roster)
    assert progress == ("Swarm g2 · 0/5 completed · 1 between provider slots · 2 provider slots held"
                        " · 1 awaiting result publication · 1 unconfirmed")
    assert "3 between provider slots" in format_swarm_progress({**roster, "routes": [], "members": roster["members"][:3]})
    assert "provider slot" not in format_swarm_progress({**roster, "state": "timed_out"})


def test_progress_names_the_overload_cooldown_and_single_probe(monkeypatch):
    from wairu.sessions import swarm_view

    now = 1000.0
    monkeypatch.setattr(swarm_view.time, "time", lambda: now)
    route = {"provider": "primary", "model": "review", "blocked_until": 1005.0,
             "overload": {"probe_after": 1005.0}, "queued_members": [2], "active_members": [1]}
    roster = {"generation": 1, "routes": [route], "members": [
        {"ordinal": 1, "state": "started"}, {"ordinal": 2, "state": "started"},
    ]}
    assert format_swarm_progress(roster) == "Swarm · 0/2 completed · 1 provider slot held · 1 in overload cooldown"
    now = 1005.0
    assert format_swarm_progress(roster) == "Swarm · 0/2 completed · 1 provider slot held · 1 waiting for overload probe"


@pytest.mark.parametrize(("evidence", "label"), [
    ({}, "model attempt pending"),
    ({"provider_phase": "resolved"}, "route resolved, awaiting dispatch evidence"),
    ({"provider_phase": "adapter_entered"}, "model attempt pending"),
    ({"exchange": 1, "http_outcome": "unconfirmed"}, "HTTP exchange observed"),
    ({"exchange": 1, "http_outcome": "eof"}, "HTTP exchange ended"),
    ({"provider_phase": "schedule_releasing", "exchange": 1, "http_outcome": "eof"}, "settling provider call"),
])
def test_worker_activity_requires_transport_evidence_for_http_labels(evidence, label):
    from wairu.sessions.swarm_watch import format_worker_activity

    phase, detail = format_worker_activity({"phase": "model_request", "at": 7, **evidence})
    assert phase == label
    assert detail.startswith(f"{label[:1].upper()}{label[1:]} · journal #7")


def test_watch_reads_again_when_recovery_advances_a_closed_roster(monkeypatch):
    from wairu.sessions import swarm_watch

    stale = {"state": "timed_out", "observation": "roster_advanced", "generation": 1}
    successor = {"state": "partial", "observation": "historical", "generation": 2}
    snapshots = iter((stale, successor))
    monkeypatch.setattr(swarm_watch, "swarm_watch_snapshot", lambda *args: next(snapshots))
    monkeypatch.setattr(swarm_watch, "sleep", lambda _: None)
    seen = []
    swarm_watch.watch_swarm(None, "workspace", "batch", seen.append)
    assert seen == [stale, successor]


def test_writer_watch_counts_settled_tool_receipts_through_the_observed_cursor(tmp_path):
    from wairu.sessions.swarm_watch import _writer_receipt_counts, format_worker_activity

    journal = SessionJournal(tmp_path)
    turn = "a" * 32
    rows = [
        ("attempt.started", {}),
        ("tool.result", {"executed": True, "result": {"tool_name": "read_file_lines", "success": True}}),
        ("tool.result", {"executed": False, "result": {"tool_name": "patch_file", "success": True}}),
        ("tool.result", {"executed": True, "result": {"tool_name": "run_command", "success": True}}),
        ("attempt.started", {}),
        ("tool.result", {"executed": True, "result": {"tool_name": "patch_files", "success": True}}),
    ]
    for tail, (kind, body) in enumerate(rows):
        journal.append(stream=turn, workspace="repo", parent="", category="swarm-turn",
                       expected_tail=tail, command=str(tail), kind=kind, body=body)
    with journal.transaction() as db:
        pending = _writer_receipt_counts(db, turn, 5)
        settled = _writer_receipt_counts(db, turn, 6)

    assert pending == {"requests": 2, "reads": 1, "edits": 0}
    assert settled == {"requests": 2, "reads": 1, "edits": 1}
    _, line = format_worker_activity({"phase": "model_request", "at": 5, "writer_receipts": pending})
    assert "Writer turn · requests 2 · read receipts 1 · edit receipts 0" in line


def test_watch_classifies_results_without_exposing_tool_feedback(tmp_path):
    from wairu.sessions.file_publication import UNCONFIRMED_PUBLICATION
    from wairu.sessions.swarm_live import _TOOL_PROGRESS
    from wairu.sessions.swarm_watch import _tool_group, format_worker_activity

    journal = SessionJournal(tmp_path)
    turn = "a" * 32
    calls = {"read": "read_file_lines", "patch": "patch_file", "edit": "edit_file", "shell": "run_command",
             "publish": "patch_files", "pending": "read_file", "corrupt": "glob"}
    rows = [("attempt.settled", {"calls": [{"id": key, "name": name} for key, name in calls.items()]})]
    rows.append(("approval.decided", {"call_id": "patch", "approved": False}))
    for call, details in {
        "read": {"result": "private file contents"},
        "patch": {},
        "edit": {"result": {"failed": 1}},
        "shell": {"result": {"returncode": 2}},
        "publish": {"error_code": UNCONFIRMED_PUBLICATION},
        "pending": {},
        "corrupt": {},
    }.items():
        rows.append(("tool.result", {"executed": call != "patch", "pending": "pending" if call == "pending" else None,
                                     "result": {"tool_name": calls[call], "call_id": call,
                                                "success": call not in ("patch", "publish"), **details}}))
    for tail, (kind, body) in enumerate(rows):
        journal.append(stream=turn, workspace="repo", parent="", category="swarm-turn",
                       expected_tail=tail, command=str(tail), kind=kind, body={"step": 0, **body})
    with journal.transaction(write=True) as db:
        assert db.execute(_TOOL_PROGRESS, (turn, 1, 0)).fetchone()["settled"] == 6
        db.execute("UPDATE events SET digest=? WHERE stream=? AND seq=?", ("0" * 64, turn, len(rows)))
    with journal.transaction() as db:
        group = _tool_group(db, turn, {"step": 0, "seq": 1}, through=len(rows))
    assert group["outcomes"] == {"succeeded": 1, "denied": 1, "failed": 2, "publication unconfirmed": 1}
    assert group["settled"] == 5 and group["calls"] == 7
    assert [(row["tool"], row["state"]) for row in group["saved_results"]] == [
        ("read_file_lines", "succeeded"), ("patch_file", "denied"), ("edit_file", "failed"),
        ("run_command", "failed"), ("patch_files", "publication unconfirmed"),
    ]
    assert [row["stage"] for row in group["pending"]] == ["awaiting_result", "receipt_unavailable"]
    phase, description = format_worker_activity({"at": 1, **group})
    assert phase == "tool group" and "2 failed" in description and "1 publication unconfirmed" in description
    assert "private file contents" not in str(group)


def test_draft_watch_requires_the_verifier_lease_and_matching_generation(tmp_path):
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.swarm_draft_checks import _BASE_STEP, _CATEGORY, _run_id, draft_check_activity_in

    journal = SessionJournal(tmp_path)
    turn = "a" * 32
    run = _run_id(turn, _BASE_STEP)
    source = {"check": "regressions", "check_base": True, "base": "b" * 40}
    verifier = JournalWriter(journal, str(tmp_path), turn, _CATEGORY, run)

    def observe(generation, pin=source):
        worker = SimpleNamespace(journal=journal, workspace=str(tmp_path), generation=generation)
        with journal.transaction() as db:
            return draft_check_activity_in(db, worker, turn, _BASE_STEP, pin)

    with verifier.claim():
        journal.append(stream=run, workspace=str(tmp_path), parent=turn, category=_CATEGORY,
                       expected_tail=0, command="admit", kind="draft_check.admitted",
                       body={"turn": turn, "step": _BASE_STEP, "calls": [], "source": source,
                             "head": source["base"], "worker_generation": 1})
        running = observe(1)
        assert running["state"] == "running" and running["scope"] == "base"
        historical = observe(2)
        assert historical["state"] == "unconfirmed" and historical["generation"] == 1
        assert observe(1, {**source, "check": "other"}) is None
    assert observe(1)["state"] == "unconfirmed"


@pytest.mark.parametrize("account", [False, True], ids=["route-cooldown", "account-cooldown"])
async def test_scheduled_progress_refreshes_between_member_receipts(tmp_path, monkeypatch, account):
    from wairu.plugins import swarm
    from wairu.sessions.swarm_control import set_dispatch_hold
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot

    journal = SessionJournal(tmp_path)
    batch = SwarmReceipts(journal, "repo", "parent")
    worker_swarm = swarm.LocalSwarm(SimpleNamespace(session_id="parent"), None, journal=journal)
    worker_swarm._enabled_for = "parent"
    worker_swarm._active_batch = (batch, None)
    scheduler = RouteScheduler(journal, "repo")
    deadline = time.time() + 120
    with batch.claim():
        await batch.record("open", "batch.opened", {
            "version": 1, "session_id": "parent", "description": "Review", "items": ["alpha", "beta"],
            "member_control": 1, "route_schedule": 1, "generation_deadline": deadline,
        })
        await batch.member_event(1, None)
        await batch.member_event(2, None)
        scheduler.start_generation(batch.id, 1, dispatch_control=True)
        _, initial = await worker_swarm.active_progress()
        assert "2 between provider slots" in initial
        assert "2 between provider slots" in await worker_swarm.status_text()
        before_dispatch = swarm_watch_snapshot(journal, "repo", batch.id)
        assert format_swarm_watch(before_dispatch).count("between provider slots") == 2
        secondary = "openrouter-secondary" if account else "openrouter"
        scheduler.set_capacity("review", 1, sorted({"openrouter", secondary}), account=account)
        first = scheduler.bind(batch.id, 1, 1, deadline)
        second = scheduler.bind(batch.id, 1, 2, deadline)
        assert scheduler.poll("first", first, "openrouter", "review") == 0
        assert scheduler.poll("second", second, secondary, "review") > 0
        cursor, text = await worker_swarm.active_progress()
        assert "1 provider slot held · 1 waiting for provider" in text
        watch = swarm_watch_snapshot(journal, "repo", batch.id)
        assert watch["members"][0]["scheduling"]["state"] == "request active"
        assert "provider slot held" in format_swarm_watch(watch)
        started = read_swarm(journal, "repo", batch.id)
        view = project_swarm_view(batch.id, started)
        assert view["nodes"][1]["activity"] == "provider slot held"
        stale = project_swarm_view(batch.id, {**started, "live_worker_observation": False})
        assert all("provider slot held" not in node["detail"] for node in stale["nodes"])
        before = cursor.revision

        def unexpected(*_):
            pytest.fail("Scheduler refresh should reuse the member projection")

        monkeypatch.setattr(swarm, "read_swarm", unexpected)
        scheduler.finish("first", "throttled", hint=30)
        assert scheduler.poll("retry", first, "openrouter", "review") > 0
        cursor, text = await worker_swarm.active_progress(replace(cursor, recheck_at=0))
        assert cursor.revision == before
        assert ("1 in provider cooldown · 1 in account cooldown" if account else "2 in provider cooldown") in text
        roster = read_swarm(journal, "repo", batch.id)
        nodes = {node["id"]: node for node in project_swarm_view(batch.id, roster)["nodes"]}
        sibling = nodes[roster["members"][1]["id"]]
        assert sibling["state"] == "started"
        assert sibling["activity"] == ("account cooldown" if account else "provider cooldown")
        detail = "account cooldown" if account else "cooldown"
        assert f"{secondary}/review · {detail} ends in" in sibling["detail"]

        set_dispatch_hold(journal, "repo", batch.id, 1, pause=True)
        cursor, text = await worker_swarm.active_progress(replace(cursor, recheck_at=0))
        assert cursor.revision == before and "dispatch paused · 2 held before dispatch" in text
        worker_swarm._active_batch = None
        assert await worker_swarm.active_progress(cursor) == (None, "")


async def test_roster_can_mount_the_command_composer_after_the_first_refresh(tmp_path):
    from tests.unit.test_avui_app import wait_for

    inspector = SwarmInspector(SessionJournal(tmp_path), "workspace", "batch", backend=HeadlessBackend())
    run = asyncio.create_task(inspector.app.run_until_stopped())
    try:
        await wait_for(lambda: inspector.root.mounted)
        assert inspector.composer is None
        inspector.show({"description": "Review", "state": "open", "generation": 1, "through_seq": 1,
                        "members": [{"id": "batch/1", "ordinal": 1, "item": "parser", "state": "queued"}]})
        assert inspector.composer.mounted and inspector.composer_hint.mounted
        assert "/timeline [MEMBER]" in inspector.composer_hint.text
    finally:
        inspector.app.stop(reason="test complete")
        await run


async def test_swarm_usage_view_preserves_totals_in_a_long_report(tmp_path, monkeypatch):
    from tests.unit.test_avui_app import wait_for
    from wairu.tui import swarm_inspector

    report = "\n".join([
        "Swarm usage · batch",
        "Worker tool proposals rejected · 1",
        *(f"Provider request diagnostic {i}" for i in range(2 * swarm_inspector._USAGE_ROW_LIMIT + 10)),
        "Showing only the admitted report rows.",
    ])
    monkeypatch.setattr(swarm_inspector, "read_swarm_usage", lambda *_args, **_scope: {})
    monkeypatch.setattr(swarm_inspector, "format_swarm_usage", lambda _data, **_limits: report)
    inspector = SwarmInspector(SessionJournal(tmp_path), "workspace", "batch", backend=HeadlessBackend())
    run = asyncio.create_task(inspector.app.run_until_stopped())
    try:
        await wait_for(lambda: inspector.root.mounted)
        completed = Mock()
        await inspector._open_usage({}, completed)
        completed.assert_called_once_with(True, "")
        assert inspector.usage_panel.children[0].export_text == report
    finally:
        inspector.app.stop(reason="test complete")
        await run


def test_batch_history_is_workspace_scoped_and_paginates_equal_timestamps(tmp_path):
    journal = SessionJournal(tmp_path)
    assert read_swarm_batch_page(journal, "workspace") == []
    assert not journal.path.exists()
    batches = [f"{index:032x}" for index in range(SWARM_BATCH_PAGE_SIZE + 2)]
    for batch in batches:
        journal.append(stream=batch, workspace="workspace", parent="parent", category="swarm", expected_tail=0,
                       command="open", kind="batch.opened", body={"description": "Review\nworkspace", "items": ["x"]})
    foreign_batch = "f" * 32
    journal.append(stream=foreign_batch, workspace="elsewhere", parent="parent", category="swarm", expected_tail=0,
                   command="open", kind="batch.opened", body={"description": "Foreign", "items": ["y"]})
    journal.append(stream=batches[-1], workspace="workspace", parent="parent", category="swarm", expected_tail=1,
                   command="close", kind="batch.closed", body={"state": "completed"})
    journal.append(stream=batches[-1], workspace="workspace", parent="parent", category="swarm", expected_tail=2,
                   command="park", kind="member.parked", body={"ordinal": 1})
    with journal.transaction(write=True) as db:
        db.execute("UPDATE streams SET created='2026-01-01T00:00:00Z'")
    first = read_swarm_batch_page(journal, "workspace")
    assert [row["id"] for row in first] == batches[:SWARM_BATCH_PAGE_SIZE + 1]
    anchor = first[SWARM_BATCH_PAGE_SIZE - 1]
    second = read_swarm_batch_page(journal, "workspace", (anchor["created"], anchor["id"]))
    assert [row["id"] for row in second] == batches[SWARM_BATCH_PAGE_SIZE:]
    assert read_swarm_batch_page(journal, "workspace", anchor["id"]) == second
    assert "Review workspace · 1 worker · completed" in swarm_batch_label(second[-1])
    with pytest.raises(ValueError, match="unavailable in this workspace"):
        read_swarm_batch_page(journal, "workspace", foreign_batch)
    journal.append(stream=batches[-1], workspace="workspace", parent="parent", category="swarm", expected_tail=3,
                   command="resume", kind="batch.resumed", body={"generation": 2})
    assert read_swarm_batch_page(journal, "workspace", anchor["id"])[-1]["settled"] is None
    matches = read_swarm_batch_page(journal, "workspace", prefix=batches[-1][:-1])
    assert [row["id"] for row in matches] == batches[16:]
    private_batch = "e" * 32
    journal.append(stream=private_batch, workspace="workspace", parent="private-parent", category="swarm",
                   expected_tail=0, command="open", kind="batch.opened", body={"items": ["Private"]})
    assert [row["id"] for row in read_swarm_batch_page(journal, "workspace", parent="private-parent")] == [private_batch]
    assert read_swarm_batch_page(journal, "workspace", parent="parent") == first
    with pytest.raises(ValueError, match="unavailable in this workspace"):
        read_swarm_batch_page(journal, "workspace", private_batch, parent="parent")


def test_full_batch_keeps_selected_worker_across_generation_change_and_history_rollover(tmp_path):
    inspector = SwarmInspector(
        SessionJournal(tmp_path), "workspace", "batch", backend=HeadlessBackend()
    )
    roster = {
        "description": "Review modules",
        "state": "open",
        "generation": 1,
        "member_control": 1,
        "through_seq": 2,
        "members": [
            {"id": f"batch/{n}", "ordinal": n, "item": f"module {n}", "state": "queued"}
            for n in range(1, 129)
        ],
    }
    roster["generation"] = 2
    roster["members"][0].update(
        state="failed", generation=2, history=[{"generation": 1, "state": "started"}]
    )
    roster["members"][0]["file_reads"] = {"confirmed": 2, "unconfirmed": 1}
    inspector.show(roster)
    detail = inspector.graph.model.node("batch/1").detail
    assert "2 confirmed · 1 unconfirmed" in detail
    assert "/council reads batch --member 1 --generation 2" in detail
    assert inspector.graph.tree_view.move_cursor(110)
    assert inspector.graph.selected_node.task_id == "batch/110"

    resumed = deepcopy(roster)
    resumed.update(generation=7, through_seq=40)
    resumed["members"][0].update(
        generation=7,
        state="completed",
        messages=[{"source": {"kind": "peer", "member": 5, "generation": 7}, "message_id": "peer:abc",
                   "sequence": 3, "state": "delivered", "attempts": [{"generation": 7, "state": "delivered"}]}],
        agent_id="origin/7", source_id="previous/3", source_generation=4, continued_as="successor/1",
        role={"id": "reviews/cursor", "name": "Cursor", "version": "1.2.0", "layer": "user",
              "sha256": "a" * 64, "system_sha256": "b" * 64},
        requested_route={"grant": "local/fast", "provider": "adapter"},
        result={"summary": "Verified 履歴", "last_service": {
            "provider": "adapter", "model": "fast", "reported_model": "fast-2026"
        }},
        history=[{"generation": n, "state": "failed"} for n in range(1, 7)],
    )
    resumed["members"][109].update(generation=7, state="started")
    inspector.show(resumed)
    assert inspector.graph.selected_node.task_id == "batch/110"
    assert inspector.eligible == {"batch/110": (110, 7)}
    model = inspector.graph.model
    assert model.node("batch/1").state == AgentTaskState.SUCCEEDED
    detail = model.node("batch/1").detail
    assert "Role reviews/cursor · Cursor 1.2.0 · user" in detail
    assert "Role SHA256 " + "a" * 64 in detail and "System SHA256 " + "b" * 64 in detail
    assert "Message 3 · from member 5" in detail
    for text in ("Verified 履歴", "Requested local/fast", "Last service adapter/fast", "Provider reported fast-2026"):
        assert text in detail
    assert all(line in detail for line in ("Agent origin/7", "Continues previous/3 · generation 4", "Continued in successor/1"))
    assert model.node("batch/1/generation/1") is None
    assert model.node("batch/1/generation/2") is not None
    assert len(model) == 134

    # The stop action accepts only a single visible target.
    assert inspector.graph.tree_view.toggle_selection()
    assert inspector.graph.tree_view.move_cursor(1)
    assert inspector.graph.tree_view.toggle_selection()
    assert not inspector.can_cancel(model.node("batch/110"), None)


def test_pooled_worker_displays_the_serving_attempts_and_held_amount(tmp_path):
    inspector = SwarmInspector(SessionJournal(tmp_path), "workspace", "batch", backend=HeadlessBackend())
    inspector.show({
        "description": "Review", "state": "completed", "generation": 3, "through_seq": 8,
        "members": [{
            "id": "batch/1", "ordinal": 1, "item": "fixture.py", "state": "completed", "generation": 3,
            "requested_route": {"grant": "pool:review"},
            "pool_spending": {"attempt_count": 4, "held_nusd": 500, "recent": [
                {"generation": 1, "instance": "deepseek-primary", "model": "deepseek-chat", "state": "unknown"},
                {"generation": 3, "instance": "kimi", "model": "moonshot-v1-8k", "state": "settled"},
            ]},
        }],
    })
    detail = inspector.graph.model.node("batch/1").detail
    assert "Requested pool:review" in detail
    assert "Pool attempts 4 · held $0.0000005" in detail
    assert "Generation 1 · deepseek-primary/deepseek-chat · unknown" in detail
    assert "Generation 3 · kimi/moonshot-v1-8k · settled" in detail
    assert "Earlier attempts 2 · see budget history" in detail


async def test_retry_composer_pins_exact_cursor_and_requires_explicit_unknown_authority(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    batch = SwarmReceipts(journal, workspace, "parent")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "parent", "description": "review",
        "items": ["unknown", "failed"], "member_control": 1,
    })
    await batch.member_event(1, None)
    await batch.member_event(2, SubagentResult(error="failed"))
    inspector = SwarmInspector(journal, workspace, batch.id, backend=HeadlessBackend())
    inspector.show(inspector._snapshot())
    assert inspector.graph.tree_view.move_cursor(1)
    assert not inspector.can_retry(inspector.graph.selected_node, None)
    assert f"/retry 1 {batch.tail} 1 --retry-unknown" in inspector.graph.selected_node.detail

    async def submit(draft):
        result = asyncio.get_running_loop().create_future()
        inspector._submit_message(draft, lambda *values: result.set_result(values))
        return await asyncio.wait_for(result, timeout=4)

    assert not (await submit(f"/retry 1 {batch.tail} 2 1"))[0]
    assert not (await submit("/retry 1 1 2 1 --retry-unknown"))[0]
    assert (await submit(f"/retry 1 {batch.tail} 2 1 --retry-unknown"))[0]
    [request] = batch_retries(journal, workspace, batch.id)
    assert request["members"] == [1, 2] and request["retry_unknown"]


async def test_background_roster_retries_only_marked_workers_at_the_displayed_cursor(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    batch = SwarmReceipts(journal, workspace, "parent")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "parent", "description": "review",
        "items": ["failed A", "completed", "failed B"], "member_control": 1,
    })
    await batch.member_event(1, SubagentResult(error="failed"))
    await batch.member_event(2, SubagentResult(ok=True, summary="completed"))
    await batch.member_event(3, SubagentResult(error="failed"))
    retry = Mock(return_value={"job_id": "retry-job", "state": "queued"})
    inspector = SwarmInspector(journal, workspace, batch.id, close=lambda view: None,
                               background_tasks=SimpleNamespace(retry_background_swarm=retry))
    inspector.show(inspector._snapshot())
    assert inspector.graph.tree_view.move_cursor(1)
    node = inspector.graph.selected_node
    inspector.graph.tree_view.replace_selection((f"{batch.id}/1", f"{batch.id}/2"))
    assert not inspector.can_retry(node, None)
    inspector.graph.tree_view.replace_selection((f"{batch.id}/1", f"{batch.id}/3"))
    assert inspector.can_retry(node, None)
    inspector.retry(node, None)
    await inspector.pending[batch.id]
    assert retry.call_args.args[:5] == (batch.id, 1, batch.tail, [1, 3], False)
    assert inspector.retry_job == "retry-job" and not inspector.can_retry(node, None)
    assert not inspector.graph.selected_task_ids


async def test_owner_roster_combines_resumes_with_fresh_restarts_for_stale_readers(tmp_path):
    journal = SessionJournal(tmp_path)
    restart = Mock()
    inspector = SwarmInspector(journal, "workspace", "batch", close=lambda view: None, stage_retry=restart)
    roster = {"description": "Review", "state": "open", "generation": 2, "through_seq": 9,
              "retry_available": True, "worker_checkpoint": 1, "members": [
        {"id": "batch/1", "ordinal": 1, "item": "stale source", "state": "failed",
         "result": {"recovery_state": "worker_source_changed"}},
        {"id": "batch/2", "ordinal": 2, "item": "retry", "state": "queued"},
        {"id": "batch/3", "ordinal": 3, "item": "stale writable worker", "state": "failed",
         "result": {"recovery_state": "worker_source_changed"},
         "worktree": {"assignment": "writer", "path": "/checkout", "base": "base", "owned_paths": ["writer.txt"]}},
    ]}
    view = project_swarm_view("batch", roster)
    assert view["restartable"] == {"batch/1": [1, False]}
    assert view["retryable"] == {"batch/2": [2, False], "batch/3": [3, False]}

    inspector.show(roster)
    assert inspector.graph.tree_view.move_cursor(1)
    node = inspector.graph.selected_node
    inspector.graph.tree_view.replace_selection(("batch/1", "batch/2"))
    assert inspector.can_retry(node, None)
    inspector.retry(node, None)
    await asyncio.sleep(0)
    restart.assert_called_once_with(inspector, 2, 9, [1, 2], False, [1])
    restart.reset_mock()
    inspector.graph.tree_view.clear_selection()
    assert inspector.can_retry(node, None)
    inspector.retry(node, None)
    await asyncio.sleep(0)
    restart.assert_called_once_with(inspector, 2, 9, [1], False, [1])


async def test_recorded_owner_roster_scopes_resend_to_unconfirmed_workers(tmp_path):
    stage = Mock()
    inspector = SwarmInspector(
        SessionJournal(tmp_path), "workspace", "batch", close=lambda view: None,
        stage_retry=stage, scoped_owner_recovery=True,
    )
    inspector.show({
        "description": "Review", "state": "open", "generation": 1, "through_seq": 8,
        "retry_available": True, "worker_checkpoint": 1, "members": [
            {"id": "batch/1", "ordinal": 1, "item": "saved", "state": "failed",
             "result": {"recovery_state": "worker_reply_pending"}},
            {"id": "batch/2", "ordinal": 2, "item": "unconfirmed", "state": "started", "pending_buffered_reply": True},
        ],
    })
    assert inspector.graph.tree_view.move_cursor(1)
    node = inspector.graph.selected_node
    inspector.graph.tree_view.replace_selection(("batch/1", "batch/2"))
    assert inspector.can_retry(node, None)
    inspector.retry(node, None)
    await asyncio.sleep(0)
    stage.assert_called_once_with(inspector, 1, 8, [1, 2], False, [], retry_unknown_members=[2])


async def test_guarded_pending_reply_keeps_avui_retry_in_lookup_mode(tmp_path):
    stage_retry = Mock()
    inspector = SwarmInspector(SessionJournal(tmp_path), "workspace", "batch", close=lambda _: None,
                               stage_retry=stage_retry)
    roster = {"description": "Review", "state": "partial", "generation": 2, "through_seq": 9,
              "retry_available": True, "members": [
                  {"id": "batch/1", "ordinal": 1, "item": "Pending", "state": "failed",
                   "pending_guarded_reply": {"generation": 1, "attempt_sequence": 2, "step": 0}, "result": {}},
              ]}
    view = project_swarm_view("batch", roster)
    assert "Guarded provider reply unconfirmed" in view["nodes"][1]["detail"]
    assert "Add --retry-unknown" in view["nodes"][1]["detail"]
    inspector.show(roster)
    assert inspector.graph.tree_view.move_cursor(1)
    inspector.retry(inspector.graph.selected_node, None)
    await asyncio.sleep(0)
    stage_retry.assert_called_once_with(inspector, 2, 9, [1], False, [])
    sealed = project_swarm_view("batch", {**roster, "coding_result_sealed": True})
    assert not sealed["retryable"] and "--retry-unknown" not in sealed["nodes"][1]["detail"]
    owned = {**roster, "coding_result_sealed": True, "owner_resume_after_parent_result": True}
    assert not project_swarm_view("batch", owned)["retryable"]
    inspector.show(owned)
    assert inspector.last_roster["resume_after_parent_result"]
    assert inspector.retryable == {"batch/1": (1, False)}
    inspector.show({**owned, "dispatch_paused_at": 9})
    assert not inspector.retryable


@pytest.mark.parametrize("state", ["started", "failed"])
async def test_saved_accounting_reply_has_one_recovery_action_in_avui(tmp_path, state):
    stage_retry = Mock()
    inspector = SwarmInspector(SessionJournal(tmp_path), "workspace", "batch", close=lambda _: None,
                               stage_retry=stage_retry)
    roster = {"description": "Review", "state": "partial", "generation": 2, "through_seq": 9,
              "retry_available": True, "members": [
                  {"id": "batch/1", "ordinal": 1, "item": "Read", "state": state,
                   "dispatch_state": "saved_accounting_reply", "result": {}},
              ]}
    assert format_swarm_progress(roster) == "Swarm g2 · 0/1 completed · 1 awaiting saved reply recovery"
    view = project_swarm_view("batch", roster)
    [_, worker] = view["nodes"]
    assert worker["state"] == "saved provider reply" and "original charge" in worker["detail"]
    assert "--retry-unknown" not in worker["detail"] and "unconfirmed" not in worker["detail"]
    assert view["retryable"] == {"batch/1": [1, False]}

    inspector.show(roster)
    assert inspector.graph.tree_view.move_cursor(1)
    node = inspector.graph.selected_node
    assert node.state is AgentTaskState.PENDING
    inspector.retry(node, None)
    await asyncio.sleep(0)
    stage_retry.assert_called_once_with(inspector, 2, 9, [1], False, [])


def test_retry_progress_keeps_the_admitted_generation_and_marks_unconfirmed_results():
    request = {"id": "retry", "state": "admitted", "generation": 1, "admitted_generation": 2,
               "members": [1, 2, 3, 4, 5, 6], "detail": ""}
    trials = [
        {"generation": 2, "state": "completed"},
        {"generation": 2, "state": "started"},
        {"generation": 2, "state": "queued"},
        {"generation": 2, "state": "started", "result_settlement_pending": True},
        {"generation": 2, "state": "failed", "result": {"timed_out": True}},
    ]
    members = [
        {"id": f"batch/{ordinal}", "ordinal": ordinal, "item": f"item {ordinal}", "state": "completed",
         "generation": 3, "history": [trials[ordinal - 1]] if ordinal <= len(trials) else []}
        for ordinal in range(1, 8)
    ]
    roster = {"description": "Review", "state": "open", "generation": 3, "through_seq": 20,
              "members": members, "retry_requests": [request]}
    view = project_swarm_view("batch", roster)
    assert view["retry_notice"] == "Retry admitted · generation 2"
    assert (
        "Retry generation 2 progress · 1/6 completed · 1 awaiting roster evidence · 1 outcome unknown"
        " · 1 settlement pending · 1 timed out · 1 unstarted"
    ) in view["nodes"][0]["detail"]


async def test_mixed_recovery_migrates_the_existing_checkpoint_fence(tmp_path):
    from wairu.sessions.swarm_retry import MIXED_CHECKPOINT_RESUME, parse_retry_options, resumed_fresh_members

    journal = SessionJournal(tmp_path / "journal")
    batch = SwarmReceipts(journal, str(tmp_path), "owner")
    coordinates = {"stream": batch.id, "workspace": batch.workspace, "parent": batch.parent, "category": "swarm"}
    batch.tail = journal.append(**coordinates, expected_tail=0, command="open", kind="batch.opened",
                                body={"worker_checkpoint": {"version": 1}})
    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER require_buffered_worker_checkpoint BEFORE INSERT ON events
            WHEN NEW.kind='batch.resumed' AND json_extract(NEW.body,'$.worker_checkpoint') IS NOT 1
            BEGIN SELECT RAISE(ABORT,'Legacy checkpoint fence'); END""")
    batch.generation = 2
    args = ["--generation", "1", "--member", "1", "--member", "2", "--restart-member", "2"]
    assert parse_retry_options(args, allow_restart_members=True)["restart_members"] == [2]
    with pytest.raises(ValueError, match="matching --member"):
        parse_retry_options([*args[:-1], "3"], allow_restart_members=True)
    with pytest.raises(ValueError, match="without --restart"):
        parse_retry_options([*args, "--restart"], allow_restart_members=True)
    resumed = {"ordinals": [1, 2], "worker_checkpoint": MIXED_CHECKPOINT_RESUME, "restart_members": [2]}
    await batch.record("resume", "batch.resumed", resumed)
    assert resumed_fresh_members(resumed, 1) == {2}
    assert resumed_fresh_members({"ordinals": [1, 2], "worker_checkpoint": 1, "restart": True}, 1) == {1, 2}
    with pytest.raises(sqlite3.IntegrityError, match="recorded buffered worker checkpoint"):
        journal.append(**coordinates, expected_tail=batch.tail, command="unpinned", kind="batch.resumed", body={})
    with pytest.raises(ValueError, match="Invalid mixed buffered worker recovery"):
        resumed_fresh_members({**resumed, "restart_members": [1, 2]}, 1)


def test_owner_mixed_retry_authority_ends_at_the_admission_receipt(tmp_path):
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.swarm_streams import RecordedWorker, RecordedWorkerTurn

    journal = SessionJournal(tmp_path / "journal")
    workspace, parent, batch = str(tmp_path), "owner", "b" * 32
    worker = RecordedWorker(journal, workspace, parent, batch, 1, 2, 1, None, None, retry_unknown=True)
    turn = RecordedWorkerTurn(worker, 1)
    swarm = {"stream": batch, "workspace": workspace, "parent": parent, "category": "swarm"}
    child = {"stream": turn.id, "workspace": workspace, "parent": parent, "category": "swarm-turn"}
    effect = {"batch": batch, "turn": "a" * 32}
    opening = {"parent_effect": effect, "worker_checkpoint": {"version": 1}}
    journal.append(**swarm, expected_tail=0, command="open", kind="batch.opened", body=opening)
    old = journal.append(**child, expected_tail=0, command="attempt/old", kind="attempt.started", body={})
    journal.append(**swarm, expected_tail=1, command="mixed", kind="batch.resumed", body={
        "generation": 2, "ordinals": [1, 2], "worker_checkpoint": 2, "restart_members": [2],
        "generation_deadline": time.time() + 60, "retry_unknown": True,
        "owner_recovery": {"version": 1, "effect_sha256": contract_digest(effect)},
    })
    new = journal.append(**child, expected_tail=old, command="attempt/new", kind="attempt.started", body={})
    with journal.transaction() as db:
        assert turn._may_retry_unknown(db, {"sequence": old})
        assert not turn._may_retry_unknown(db, {"sequence": new})
        turn.worker = replace(worker, member=3)
        assert not turn._may_retry_unknown(db, {"sequence": old})


@pytest.mark.parametrize("staged", [False, True])
async def test_guarded_saved_reply_preflight_accepts_both_retained_sources(monkeypatch, staged):
    from wairu.sessions import coding_archive, swarm_retry

    batch, turn, session, budget = "swarm", "turn", "saved-session", "budget"
    binding = {"key": "request", "spend": True}
    opening = {"budget_id": budget, "llmcore_session_id": session,
               "worker": {"batch": batch, "member": 2, "origin": 1}}
    request = {"step": 0, "completion": binding, "worker_generation": 1}
    journal = SimpleNamespace(events=Mock(side_effect=[
        [{"seq": 2, "kind": "attempt.started", "body": request}],
        [{"seq": 1, "kind": "turn.opened", "body": opening}],
    ]))
    receipt = SimpleNamespace(workspace="test", id=batch, journal=journal)
    pending = {"turn_id": turn, "step": 0, "attempt_sequence": 2, "generation": 1}
    worker = {"ordinal": 2, "stream_origin": 1, "pending_guarded_reply": pending}

    async def read_reply(_client, saved_binding, saved_session):
        assert saved_binding == binding and saved_session == session
        return None if staged else object()

    stage_state = Mock(return_value={"card_native_reply": "started"})
    monkeypatch.setattr(coding_archive, "read_bound_saved_completion", read_reply)
    monkeypatch.setattr(swarm_retry, "_guarded_reply_state", stage_state)
    await swarm_retry.require_saved_worker_replies(None, receipt, [worker], guarded_budget=budget)
    if staged:
        stage_state.assert_called_once_with(receipt, worker, pending, budget)
    else:
        stage_state.assert_not_called()


@pytest.mark.parametrize("mode", ["saved", "missing", "wrong-phase", "wrong-origin", "wrong-engine"])
async def test_darwin_saved_reply_preflight_uses_the_recorded_phase_session(mode):
    from wairu.sessions.journal import JournalConflict, contract_digest
    from wairu.sessions.swarm_darwin import darwin_phase_session
    from wairu.sessions.swarm_retry import require_saved_worker_replies

    batch, stream, step = "b" * 32, "c" * 32, 3
    session = darwin_phase_session(stream, step)
    settings = {"type": "json", "path": "worker-sessions"}
    binding = {"session": {"session_id": session, "digest": None}, "store": contract_digest(settings), "key": "reply"}
    opening = {"worker": {"batch": batch, "member": 2, "origin": 2 if mode == "wrong-origin" else 1,
                         "engine": {"descriptor": {"engine": "lite" if mode == "wrong-engine" else "darwin"}}}}
    request = {
        "step": step, "completion": binding,
        "darwin_input": {"request_id": f"{stream}/model/{step if mode == 'wrong-phase' else step + 1}"},
    }
    journal = SimpleNamespace(events=Mock(side_effect=[
        [{"seq": 8, "kind": "attempt.started", "body": request}],
        [{"seq": 1, "kind": "turn.opened", "body": opening}],
    ]))
    member = {"ordinal": 2, "stream_origin": 1, "engine": "darwin", "result": {"session_id": "worker-conversation"},
              "pending_buffered_reply": {"turn_id": stream, "attempt_sequence": 8, "step": step}}
    observed = []

    async def read_reply(pin, key):
        observed.append((pin.session_id, key))
        return None if mode == "missing" else object()

    receipt = SimpleNamespace(workspace="test", id=batch, journal=journal)
    client = SimpleNamespace(get_runtime_config=lambda _key: settings, get_saved_chat_completion=read_reply)
    if mode == "saved":
        await require_saved_worker_replies(client, receipt, [member])
    elif mode == "missing":
        with pytest.raises(ValueError, match="No saved provider reply for worker 2"):
            await require_saved_worker_replies(client, receipt, [member])
    else:
        with pytest.raises(JournalConflict, match="changed"):
            await require_saved_worker_replies(client, receipt, [member])
    assert observed == ([(session, "reply")] if mode in {"saved", "missing"} else [])


async def test_saved_reply_preflight_reports_each_selected_worker(monkeypatch):
    from wairu.sessions import coding_archive
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_recovery_view import _worker_action
    from wairu.sessions.swarm_retry import require_saved_worker_replies

    members = [
        {"ordinal": ordinal, "state": "failed", "result": {"session_id": str(ordinal)},
         "pending_buffered_reply": {"turn_id": str(ordinal), "step": 1, "attempt_sequence": 6}}
        for ordinal in range(1, 5)
    ]
    members[0]["result"]["recovery_state"] = "history_changed"
    members[3]["worktree"] = {"assignment": "existing-draft"}
    members.append({"ordinal": 5, "state": "started"})
    receipt = SimpleNamespace(workspace="test", journal=SimpleNamespace(events=Mock(return_value=[
        {"seq": 6, "kind": "attempt.started", "body": {"step": 1, "completion": {"key": "saved"}}},
    ])))

    async def read_reply(_client, _binding, session_id):
        if session_id in {"1", "4"}:
            raise UnsettledTurn("history_changed", "Saved session differs")
        return object() if session_id == "2" else None

    monkeypatch.setattr(coding_archive, "read_bound_saved_completion", read_reply)
    with pytest.raises(ValueError) as exc:
        await require_saved_worker_replies(None, receipt, members)
    message = str(exc.value)
    assert receipt.journal.events.call_count == 4
    assert "Worker 1 (history_changed)" in message
    assert "--member 1 --restart-member 1 --retry-unknown" in message
    assert "Worker 4 (history_changed)" in message and "--restart-member 4" not in message
    assert "No saved provider reply for worker 3" in message
    assert "add --retry-unknown-member 3" in message
    assert "Resume the ready workers with --member 2 --member 5" in message

    roster = {"worker_checkpoint": {"version": 1}, "submission": "operator"}
    proposal = _worker_action(roster, members[0])
    assert proposal["action"] == "restart" and proposal["retry_unknown"]
    assert "saved session differs" in proposal["reason"]
    members[0]["result"]["recovery_state"] = "provider_retry_changed"
    changed = _worker_action(roster, members[0])
    assert changed["action"] == "restart" and "provider configuration changed" in changed["reason"]
    members[0]["result"]["replay_changes"] = ["providers", "context"]
    explained = _worker_action(roster, members[0])
    assert explained["replay_changes"] == ["providers", "context"]
    assert "provider settings, context settings" in explained["reason"]
    members[0]["result"]["replay_changes"] = ["private-fixture-setting"]
    assert _worker_action(roster, members[0]) == changed
    members[0]["worktree"] = members[3]["worktree"]
    assert _worker_action(roster, members[0])["action"] == "resume"


async def test_swarm_recovery_report_does_not_claim_or_advance_the_batch(tmp_path):
    from wairu.sessions.swarm_recovery_view import format_swarm_recovery, read_swarm_recovery

    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    batch = SwarmReceipts(journal, workspace, "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Private prompt", "items": ["First", "Second", "Third"],
    })
    await batch.record("settled", "member.result", {"ordinal": 1, "result": {"ok": True, "summary": "Private result"}})
    await batch.record("running", "member.started", {"ordinal": 2})
    cursor = batch.tail
    lease = journal.path.parent / f"{batch.id}.lease"
    assert not lease.exists()
    report = read_swarm_recovery(journal, workspace, batch.id)
    assert not lease.exists()
    known, choice = report["choices"]
    assert not report["blockers"] and report["workers"][0]["action"] is None
    assert known["members"] == [3] and not known["retry_unknown"]
    assert choice["members"] == [2] and choice["retry_unknown"]
    assert choice["command"] == (
        f"/swarm resume {batch.id} --generation 1 --at {cursor} --member 2 --retry-unknown"
    )
    assert "Private" not in format_swarm_recovery(report)
    assert "another provider charge is possible" in format_swarm_recovery(report)
    [only] = read_swarm_recovery(journal, workspace, batch.id, [3])["choices"]
    assert only["members"] == [3] and not only["retry_unknown"]
    with batch.claim():
        busy = read_swarm_recovery(journal, workspace, batch.id)
        assert busy["blockers"] == ["coordinator_active"] and not busy["choices"]
    assert read_swarm(journal, workspace, batch.id)["through_seq"] == cursor


@pytest.mark.parametrize("headless", [False, True])
async def test_sealed_lite_parent_offers_standalone_worker_resume(tmp_path, headless):
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.swarm_recovery_view import format_swarm_recovery, read_swarm_recovery

    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    parent = JournalWriter(journal, workspace, "owner", "coding")
    await parent.record("open", "turn.opened", {"swarm_scope": {"preset": True}} if headless else {"parent_session": "owner"})
    swarm = JournalWriter(journal, workspace, "owner", "swarm")
    await swarm.record("open", "batch.opened", {
        "version": 1, "session_id": "owner", "description": "Review", "items": ["Complete", "Interrupted"],
        "parent_effect": {"turn": parent.id, "batch": swarm.id},
    })
    await swarm.record("settled", "member.result", {"ordinal": 1, "result": {"ok": True, "summary": "Complete"}})
    await swarm.record("running", "member.started", {"ordinal": 2})
    await swarm.record("close", "batch.closed", {
        "generation": 1, "state": "partial", "coding_result": {"ok": False, "batch_id": swarm.id, "generation": 1},
    })
    report = read_swarm_recovery(journal, workspace, swarm.id)
    [choice] = report["choices"]
    assert report["resume_after_parent_result"] and not report["blockers"]
    assert choice["members"] == [2] and choice["retry_unknown"]
    assert choice["command"] == f"/swarm resume {swarm.id} --generation 1 --at {swarm.tail} --member 2 --retry-unknown"
    text = format_swarm_recovery(report)
    assert "The parent result is sealed" in text and "--resume-turn" not in text
    assert "another provider charge is possible" in text
    assert read_swarm_recovery(journal, workspace, swarm.id, [1])["choices"] == []


def test_failed_operator_writer_can_recover_the_checked_snapshot_as_an_alternative(tmp_path, monkeypatch):
    from wairu.sessions import swarm_draft_recovery, swarm_recovery_view

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    batch, check_run = "a" * 32, "b" * 32
    member = {
        "ordinal": 1, "state": "failed", "stream_origin": 1, "worktree": {"assignment": "writer"},
        "draft_check": {"check": "test"}, "result": {"error": "Maximum iterations exceeded"},
    }
    roster = {
        "batch_id": batch, "session_id": "owner", "generation": 1, "through_seq": 8,
        "state": "partial", "submission": "operator", "members": [member],
    }
    monkeypatch.setattr(swarm_recovery_view, "read_swarm", lambda *_, **kwargs: roster)
    monkeypatch.setattr(swarm_recovery_view, "batch_retries", lambda *_: [])

    def retained(journal_seen, path, batch_seen, ordinal, *, require_recoverable, repair):
        assert (journal_seen, path, batch_seen, ordinal) == (journal, tmp_path, batch, 1)
        assert require_recoverable and not repair
        return {"member_result": "failed", "stream_origin": 1, "generation": 1,
                "edit_receipt": 17, "check": {"run": check_run, "state": "failed"}}

    monkeypatch.setattr(swarm_draft_recovery, "recover_checked_draft", retained)
    read = swarm_recovery_view.read_swarm_recovery
    report = read(journal, workspace, batch)
    resume, recover = report["choices"]
    assert resume["action"] == "resume"
    assert recover["command"] == f"wairu swarm recover-draft {batch} 1 --run {check_run} --worktree <path>"
    [worker] = report["workers"]
    assert worker["action"] == "resume" and worker["checked_draft"]["edit_receipt"] == 17
    assert "Saved check failed" in swarm_recovery_view.format_swarm_recovery(report)

    member["agent_id"] = "writer"
    member["result"].update(transcript=["saved conversation"], failed_draft={"failure": {"run": check_run}})
    member["messages"] = [{"sequence": 9, "state": "parked", "attempts": []}]
    monkeypatch.setattr(swarm_recovery_view, "operator_manifest",
                        lambda *_: {"operator_submission": {"version": 4}})
    report = read(journal, workspace, batch)
    assert report["workers"][0]["parked_instructions"] == [9]
    assert report["choices"][:2] == [resume, recover]
    assert report["choices"][2] == {
        "action": "withdraw", "members": [1], "sequence": 9, "retry_unknown": False,
        "command": f"wairu swarm withdraw {batch} 9 --member 1 --generation 1 --parent owner",
    }
    assert "Parked instructions #9 block follow-up" in swarm_recovery_view.format_swarm_recovery(report)
    message = member["messages"][0]
    message["source"] = {"kind": "peer"}
    assert read(journal, workspace, batch)["choices"] == [resume, recover]
    del message["source"]
    message.update(state="unconfirmed", attempts=[{"generation": 1, "state": "unconfirmed"}])
    unknown, retained_choice = read(journal, workspace, batch)["choices"]
    assert unknown["action"] == "resume" and unknown["retry_unknown"]
    assert retained_choice == recover
    message.update(state="withdrawn", attempts=[])
    assert read(journal, workspace, batch)["choices"][0]["action"] == "follow"
    member["result"] = {"error": "Maximum iterations exceeded"}

    def unavailable(*args, **kwargs):
        raise ValueError("The original worker has an unresolved native effect")

    monkeypatch.setattr(swarm_draft_recovery, "recover_checked_draft", unavailable)
    assert read(journal, workspace, batch)["choices"] == [resume]
    with swarm_recovery_view.JournalWriter(journal, workspace, "owner", "swarm", batch).claim():
        busy = read(journal, workspace, batch)
        assert busy["blockers"] == ["coordinator_active"] and not busy["choices"]


async def test_socket_draft_reuses_message_identity_after_lost_reply(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    batch = SwarmReceipts(journal, workspace, "parent")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": "parent", "description": "review", "items": ["alpha"],
        "member_control": 1, "steering": 1, "generation_deadline": time.time() + 300,
    })
    service = HostService(journal, workspace)
    command_ids = []

    class DroppedReply:
        def permits(self, method):
            return method in service.capabilities

        async def read(self, batch_id):
            roster = await asyncio.to_thread(read_swarm_roster, journal, workspace, batch_id)
            return project_swarm_view(batch_id, roster)

        async def call(self, method, params):
            command_ids.append(params["message_id"])
            receipt = await asyncio.to_thread(service.call, method, params)
            if len(command_ids) == 1:
                raise HostConnectionError("lost after commit")
            return receipt

    inspector = SwarmInspector(None, workspace, batch.id, socket_path=tmp_path / "host.sock", backend=HeadlessBackend())
    inspector.connection = DroppedReply()
    await inspector._update()

    async def submit():
        result = asyncio.get_running_loop().create_future()
        inspector._submit_message("1 1 Check the same draft", lambda *values: result.set_result(values))
        return await asyncio.wait_for(result, timeout=5)

    assert not (await submit())[0] and inspector.read_error
    assert not (await submit())[0] and len(command_ids) == 1
    await inspector._update()
    assert (await submit())[0]
    assert command_ids[0] == command_ids[1]
    [message] = read_swarm(journal, workspace, batch.id)["members"][0]["messages"]
    assert message["message_id"] == command_ids[0]
