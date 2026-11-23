"""Proposal publication and operator acceptance use atomic journal boundaries."""

import sqlite3
from base64 import b64decode
from json import loads

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.session_plans import change_plan, plan_pin, read_plan, record_plan_proposal
from wairu.sessions.swarm_task_proposals import (
    ASSIGN_TASK,
    CREATE_TASKS,
    PROPOSE_TASKS,
    PROTOCOL,
    decide_proposal,
    lead_tools,
    list_proposals,
    read_proposal,
    record_lead_call,
)
from wairu.sessions.swarm_task_views import task_history
from wairu.sessions.swarm_tasks import (
    _append_task,
    _board_in,
    _tasks_in,
    _worker_change,
    _worker_list,
    add_task,
    assign_task,
    create_board,
    read_board,
)


async def _reviewed_plan(journal, workspace, parent):
    state = change_plan(journal, workspace, parent, "on")
    turn = CodingReceipts(journal, workspace, parent=parent)
    await turn.open_interactive(llmcore_session_id=parent, plan_policy=plan_pin(state))
    result = await record_plan_proposal(turn, 0, {"id": "plan", "name": "submit_plan", "arguments": {
        "markdown": "# Use exact evidence\n",
        "criteria": [{"id": "behavior", "description": "Inspect the final behavior.", "checks": ["behavior"]}],
    }})
    await turn.add("turn.closed", "", response="Ready", turn_id=turn.id, session_id=parent)
    return change_plan(journal, workspace, parent, "accept", **result["result"])


async def _draft_board(tmp_path, *, version=1):
    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    board = create_board(journal, workspace, parent)["id"]
    add_task(journal, workspace, parent, board, "baseline", "Baseline", "Inspect baseline behavior.", [])
    plan = await _reviewed_plan(journal, workspace, parent)
    turn = CodingReceipts(journal, workspace, parent=parent)
    await turn.open_interactive(llmcore_session_id=parent, accepted_plan=read_plan(journal, workspace, parent, execution=True)["execution"],
                                swarm_scope={"allow_fork": False, "allow_peers": False, "peer_group": None, "budget_id": "fixture",
                                             "routes": [], "roles": [], "guarded_streams": True, "history": None,
                                             "task_board": {"id": board, "version": 1}, "task_proposals": version})
    call = {"id": "draft", "name": PROPOSE_TASKS.name, "arguments": {
        "expected_at": 2, "plan_at": plan["at"], "plan_digest": plan["digest"], "tasks": [
            {"id": "verify", "subject": "Verify the result", "description": "Inspect the new behavior.",
             "depends": ["implement"], "criterion_id": "behavior"},
            {"id": "implement", "subject": "Implement", "description": "Update the behavior.", "depends": ["baseline"]},
        ],
    }}
    turn.steps[0] = {"calls": [call]}
    return (journal, workspace, parent, board), turn, call, plan


async def test_board_draft_and_decision_each_rollback_as_one_operation(tmp_path):
    scope, turn, call, plan = await _draft_board(tmp_path)
    journal = scope[0]
    initial = read_board(*scope)
    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER fail_tool_result BEFORE INSERT ON events WHEN NEW.kind='tool.result'
            BEGIN SELECT RAISE(ABORT,'Lost tool feedback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="Lost tool feedback"):
        await record_lead_call(turn, 0, call, PROPOSE_TASKS)
    assert list_proposals(*scope)["proposals"] == []
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER fail_tool_result")
    draft = (await record_lead_call(turn, 0, call, PROPOSE_TASKS))["result"]
    assert read_board(*scope) == initial
    proposal = draft["id"]
    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER fail_decision BEFORE INSERT ON events WHEN NEW.kind='proposal.decided'
            BEGIN SELECT RAISE(ABORT,'Lost proposal review'); END""")
    review = (*scope, proposal, draft["digest"], "accept", "Reviewed the dependency graph.")
    with pytest.raises(sqlite3.IntegrityError, match="Lost proposal review"):
        decide_proposal(*review)
    assert read_board(*scope) == initial and read_proposal(*scope, proposal)["state"] == "proposed"
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER fail_decision")
    accepted = decide_proposal(*review)
    assert decide_proposal(*review) == accepted
    assert accepted["state"] == "accepted" and accepted["published_at"] == 4
    baseline, verify, implement = read_board(*scope)["tasks"]
    assert verify["blocked_by"] == [implement["id"]] and implement["blocked_by"] == [baseline["id"]]
    assert verify["proposal"]["digest"] == draft["digest"]
    assert verify["criterion_plan"]["at"] == plan["at"] and verify["criterion_id"] == "behavior"
    assert verify["criterion"] == plan["criteria"][0]


@pytest.mark.parametrize("edit", ["board", "plan"])
async def test_proposal_approval_checks_its_original_board_and_plan_heads(tmp_path, edit):
    scope, turn, call, plan = await _draft_board(tmp_path)
    draft = (await record_lead_call(turn, 0, call, PROPOSE_TASKS))["result"]
    if edit == "board":
        add_task(*scope, "unrelated", "Another task", "Check the scope.", [])
    else:
        await turn.add("turn.closed", "", response="Ready", turn_id=turn.id, session_id=scope[2])
        current = await _reviewed_plan(*scope[:3])
        assert current["digest"] == plan["digest"] and current["at"] != plan["at"]
    initial = read_board(*scope)
    with pytest.raises(JournalConflict, match=f"{edit} changed"):
        decide_proposal(*scope, draft["id"], draft["digest"], "accept", "Reviewed the graph.")
    assert read_board(*scope) == initial
    assert read_proposal(*scope, draft["id"])["eligibility"] == f"{edit}_changed"


async def test_direct_publication_commits_all_tasks_with_their_native_result(tmp_path):
    scope, turn, call, _ = await _draft_board(tmp_path, version=PROTOCOL)
    journal = scope[0]
    call["name"] = CREATE_TASKS.name
    initial = read_board(*scope)
    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER fail_publication BEFORE INSERT ON events WHEN NEW.kind='tool.result'
            BEGIN SELECT RAISE(ABORT,'Lost publication feedback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="Lost publication feedback"):
        await record_lead_call(turn, 0, call, CREATE_TASKS)
    assert read_board(*scope) == initial
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER fail_publication")
    outcome = await record_lead_call(turn, 0, call, CREATE_TASKS)
    assert outcome["result"]["state"] == "published" and outcome["result"]["at"] == 4
    assert list_proposals(*scope)["proposals"] == []
    assert read_board(*scope)["tasks"][1]["coordinator"] == {"turn": turn.id, "step": 0, "call_id": call["id"]}


async def test_companion_applies_a_review_only_with_write_authority(tmp_path):
    scope, turn, call, _ = await _draft_board(tmp_path)
    journal, workspace, parent, board = scope
    draft = (await record_lead_call(turn, 0, call, PROPOSE_TASKS))["result"]
    address = {"board_id": board, "parent": parent, "proposal_id": draft["id"]}
    params = {**address, "digest": draft["digest"], "action": "accept", "reason": "Reviewed."}
    read_only = HostService(journal, workspace, read_only=True)
    page = read_only.call("swarm.board.proposal", address)
    assert loads(b64decode(page["data"]))["digest"] == draft["digest"]
    with pytest.raises(HostError) as denied:
        read_only.call("swarm.board.decide_proposal", params)
    assert denied.value.error["code"] == "forbidden"
    writable = HostService(journal, workspace)
    accepted = writable.call("swarm.board.decide_proposal", params)
    assert accepted["state"] == "accepted" and len(accepted["published"]) == 2


async def test_assignment_matches_the_stable_worker_and_commits_with_native_feedback(tmp_path):
    scope, turn, _, _ = await _draft_board(tmp_path, version=PROTOCOL)
    journal, workspace, parent, board = scope
    batch, unenrolled = "a" * 32, "b" * 32
    for stream, enrolled in [(batch, {"id": board, "version": 1}), (unenrolled, None)]:
        journal.append(stream=stream, workspace=workspace, parent=parent, category="swarm",
                       expected_tail=0, command="open", kind="batch.opened",
                       body={"items": ["first", "second"], "task_board": enrolled})
    target, other = f"{batch}/1", f"{batch}/2"
    with pytest.raises(ValueError, match="has not enrolled"):
        assign_task(*scope, "baseline", 1, f"{unenrolled}/1")
    add_task(*scope, "blocked", "Run the check", "Use the baseline.", ["baseline"])
    with pytest.raises(ValueError, match="prerequisites"):
        assign_task(*scope, "blocked", 1, target)

    call = {"id": "offer-baseline", "name": ASSIGN_TASK.name, "arguments": {
        "id": "baseline", "expected_revision": 1, "worker_id": target,
    }}
    turn.steps[0] = {"calls": [call]}
    assert ASSIGN_TASK not in lead_tools(1) and CREATE_TASKS in lead_tools(2) and ASSIGN_TASK not in lead_tools(2)
    initial = read_board(*scope)
    with journal.transaction(write=True) as db:
        db.execute("""CREATE TRIGGER fail_assignment BEFORE INSERT ON events WHEN NEW.kind='tool.result'
            BEGIN SELECT RAISE(ABORT,'Lost assignment feedback'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="Lost assignment feedback"):
        await record_lead_call(turn, 0, call, ASSIGN_TASK)
    assert read_board(*scope) == initial
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER fail_assignment")
    offered = (await record_lead_call(turn, 0, call, ASSIGN_TASK))["result"]["task"]
    assert offered["offer"] == {"worker_id": target, "coordinator": {"turn": turn.id, "step": 0, "call_id": call["id"]}}
    with pytest.raises(JournalConflict, match="revision 2"):
        assign_task(*scope, "baseline", 1, other)

    with journal.transaction(write=True) as db:
        head = _board_in(db, workspace, parent, board)
        tasks = _tasks_in(db, board)
        assert not _worker_list(head, tasks, {"ready": True}, other)["tasks"]
        assert _worker_list(head, tasks, {"ready": True}, target)["tasks"][0]["offer"] == offered["offer"]
        claim = {"id": "baseline", "expected_revision": 2, "action": "claim"}
        with pytest.raises(ValueError, match="different worker"):
            _worker_change(tasks, claim, {"worker_id": other}, {})
        legacy_claim = {**tasks["baseline"], "revision": 3, "state": "claimed", "owner": {"worker_id": other}}
        with pytest.raises(sqlite3.IntegrityError, match="offer-aware"):
            _append_task(journal, db, workspace, parent, head, legacy_claim, "worker/old")
        assert "offer" not in _worker_change(tasks, claim, {"worker_id": target}, {})

    params = {"board_id": board, "parent": parent, "task_id": "baseline", "revision": 2, "worker_id": other}
    with pytest.raises(HostError) as denied:
        HostService(journal, workspace, read_only=True).call("swarm.board.assign", params)
    assert denied.value.error["code"] == "forbidden"
    writable = HostService(journal, workspace)
    retargeted = writable.call("swarm.board.assign", params)
    assert retargeted["revision"] == 3 and retargeted["offer"] == {"worker_id": other}
    withdrawn = writable.call("swarm.board.assign", {**params, "revision": 3, "worker_id": None})
    assert withdrawn["ready"] and "offer" not in withdrawn
    assert [entry["action"] for entry in task_history(*scope, "baseline")["entries"]] == [
        "withdraw", "offer", "offer", "create",
    ]
