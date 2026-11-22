from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.schedule_rules import ScheduleRule, scheduled_time
from wairu.sessions.worktree_handoffs import WorktreeHandoffs
from wairu.sessions.worktree_schedules import WorktreeSchedules

ANCHOR = scheduled_time("2027-01-01T00:00:00Z")
RULE = ScheduleRule(anchor_utc=ANCHOR, interval_seconds=60)
TARGET = ("assignment", "base", "candidate")


@pytest.fixture
def workspace(tmp_path):
    def pins(assignment, base, head):
        return {"assignment": assignment, "base": base, "head": head, "verifier_profile_sha256": "checks",
                "reviewer_profile_sha256": "review"}

    return SimpleNamespace(workspace="repository", journal=SessionJournal(tmp_path), handoff_inputs=pins)


def test_tick_coalesces_and_serializes_writers_and_overlap(workspace):
    schedules = WorktreeSchedules(workspace)
    queue = WorktreeHandoffs(workspace)
    schedule = schedules.create(TARGET, RULE, now=ANCHOR)
    sid = schedule["id"]
    assert queue.list() == []

    simulators = [WorktreeSchedules(workspace) for _ in range(4)]
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda runner: runner.deliver(ANCHOR + 125), simulators))
    [handoff] = queue.list()
    advanced = schedules.show(sid)
    assert handoff["due_utc"] == ANCHOR + 120 and handoff["schedule_id"] == sid
    assert advanced["last_handoff"] == handoff["id"]
    assert advanced["next_due_utc"] == ANCHOR + 180 and advanced["coalesced"] == 2
    assert [e["kind"] for e in schedules.history(sid, 0, 10)] == ["schedule.opened", "schedule.delivered"]

    schedules.deliver(ANCHOR + 180)
    skipped = schedules.show(sid)
    assert skipped["overlap_skipped"] == 1 and skipped["last_handoff"] == handoff["id"]
    assert queue.list() == [handoff]
    queue.control(handoff["id"], "cancel")
    schedules.deliver(ANCHOR + 240)
    assert len(queue.list()) == 2
    assert queue.show(schedules.show(sid)["last_handoff"])["due_utc"] == ANCHOR + 240


def test_occurrence_and_cursor_roll_back_together(workspace, monkeypatch):
    schedules = WorktreeSchedules(workspace)
    queue = WorktreeHandoffs(workspace)
    schedule = schedules.create(TARGET, RULE, now=ANCHOR)
    with monkeypatch.context() as patch:
        def lose_cursor(*args):
            raise RuntimeError("commit interrupted")

        patch.setattr(schedules, "_write", lose_cursor)
        with pytest.raises(RuntimeError, match="commit interrupted"):
            schedules.deliver(ANCHOR + 120)
    assert queue.list() == [] and schedules.show(schedule["id"]) == schedule

    WorktreeSchedules(workspace).deliver(ANCHOR + 120)
    [handoff] = queue.list()
    reopened = WorktreeSchedules(workspace)
    reopened.deliver(ANCHOR + 120)
    assert queue.list() == [handoff]
    assert reopened.show(schedule["id"])["last_handoff"] == handoff["id"]


def test_worktree_cron_reuses_the_v2_cursor_after_an_interrupted_outbox(workspace, monkeypatch):
    schedules = WorktreeSchedules(workspace)
    rule = ScheduleRule.parse(None, None, None, "UTC", None, cron="*/5 * * * *")
    saved = schedules.create(TARGET, rule, now=ANCHOR)
    assert saved["version"] == 2 and saved["rule"]["cron"] == "*/5 * * * *"
    with monkeypatch.context() as cut:
        def lose_cursor(*args):
            raise RuntimeError("commit interrupted")

        cut.setattr(schedules, "_write", lose_cursor)
        with pytest.raises(RuntimeError, match="commit interrupted"):
            schedules.deliver(ANCHOR + 601)
    queue = WorktreeHandoffs(workspace)
    assert queue.list() == []
    reopened = WorktreeSchedules(workspace)
    reopened.deliver(ANCHOR + 601)
    [handoff] = queue.list()
    advanced = reopened.show(saved["id"])
    assert handoff["due_utc"] == ANCHOR + 600 and advanced["coalesced"] == 2
    assert advanced["next_due_utc"] == ANCHOR + 900
    reopened.deliver(ANCHOR + 601)
    assert queue.list() == [handoff]


@pytest.mark.asyncio
async def test_pause_wins_against_uncommitted_claim_and_revisions_fence_edits(workspace, monkeypatch):
    schedules = WorktreeSchedules(workspace)
    queue = WorktreeHandoffs(workspace)
    sid = schedules.create(TARGET, RULE, now=ANCHOR)["id"]
    schedules.deliver(ANCHOR)
    [pending] = queue.list()
    real_record = JournalWriter.record

    async def race(recording, command, kind, body, **kwargs):
        if kind == "handoff.started":
            schedules.change(sid, 1, "pause", now=ANCHOR)
        await real_record(recording, command, kind, body, **kwargs)

    async def unexpected_review(*args):
        pytest.fail("Cancelled claim started review")

    monkeypatch.setattr(JournalWriter, "record", race)
    assert (await queue.run(pending["id"], unexpected_review, now=ANCHOR))["reason"] == "schedule_pause"
    assert schedules.show(sid)["next_occurrences"] == []
    schedules.deliver(ANCHOR + 301)
    assert len(queue.list()) == 1
    resumed = schedules.change(sid, 2, "resume", now=ANCHOR + 301)
    assert resumed["next_due_utc"] == ANCHOR + 360
    with pytest.raises(ValueError, match="Schedule revision changed"):
        schedules.change(sid, 1, "delete", now=ANCHOR)

    schedules.deliver(ANCHOR + 360)
    superseded = schedules.show(sid)["last_handoff"]
    edited = schedules.change(sid, 3, "edit", rule=RULE, target=("assignment", "base", "new head"), now=ANCHOR + 360)
    assert queue.show(superseded)["reason"] == "schedule_edit"
    assert edited["next_due_utc"] == ANCHOR + 420
    schedules.deliver(ANCHOR + 420)
    assert queue.show(schedules.show(sid)["last_handoff"])["head"] == "new head"
    deleted = schedules.change(sid, 4, "delete", now=ANCHOR + 420)
    assert deleted["state"] == "deleted" and deleted["next_occurrences"] == []
    assert queue.show(deleted["last_handoff"])["reason"] == "schedule_delete"


@pytest.mark.asyncio
async def test_owner_change_fences_dispatch_and_suspends_schedule(workspace, monkeypatch):
    schedules = WorktreeSchedules(workspace)
    if schedules.owner_uid is None:
        pytest.skip("Local UID is unavailable")
    queue = WorktreeHandoffs(workspace)
    sid = schedules.create(TARGET, RULE, now=ANCHOR)["id"]
    schedules.deliver(ANCHOR)
    [job] = queue.list()
    outsider = schedules.owner_uid + 1
    monkeypatch.setattr("wairu.sessions.worktree_handoffs.local_owner_uid", lambda: outsider)
    assert queue.due(ANCHOR) == []
    with pytest.raises(ValueError, match="different local operator"):
        await queue.run(job["id"], None, now=ANCHOR)
    schedules.owner_uid = outsider
    schedules.deliver(ANCHOR + 60)
    suspended = schedules.show(sid)
    assert suspended["state"] == "suspended" and suspended["suspension"] == "operator_changed"


@pytest.mark.asyncio
async def test_candidate_drift_suspends_recurrence_until_explicit_edit(workspace):
    schedules = WorktreeSchedules(workspace)
    queue = WorktreeHandoffs(workspace)
    sid = schedules.create(TARGET, RULE, now=ANCHOR)["id"]
    schedules.deliver(ANCHOR)
    [job] = queue.list()
    enroll = workspace.handoff_inputs

    def stale(*args):
        raise ValueError("Candidate changed")

    workspace.handoff_inputs = stale
    assert (await queue.run(job["id"], None, now=ANCHOR))["state"] == "candidate_stale"
    schedules.deliver(ANCHOR + 60)
    assert schedules.show(sid)["suspension"] == "candidate_stale" and len(queue.list()) == 1
    workspace.handoff_inputs = enroll
    updated = schedules.change(sid, 1, "edit", rule=RULE, target=("assignment", "base", "replacement"), now=ANCHOR + 60)
    assert updated["state"] == "active"
    schedules.deliver(ANCHOR + 60)
    assert queue.show(schedules.show(sid)["last_handoff"])["head"] == "replacement"
