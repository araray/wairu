"""Check plan admission fences in the shared journal transaction."""

import sqlite3
from uuid import uuid4

import pytest

from wairu.sessions import coding_receipts
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.council_history import read_council_history
from wairu.sessions.council_plan import council_plan
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.session_plans import (
    CRITERIA_PLAN_TURN_VERSION,
    PLAN_TURN_VERSION,
    change_plan,
    plan_pin,
    plan_proposal_tool,
    read_plan,
    record_plan_proposal,
    validate_plan_criteria,
)
from wairu.sessions.verified_goals import _bind_criteria


def test_latest_council_plan_uses_the_current_conversations_newest_sealed_decision(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "owner"

    def open_council(owner, question, *, location=workspace):
        ident = uuid4().hex
        scope = dict(stream=ident, workspace=location, parent=owner, category="council")
        journal.append(**scope, expected_tail=0, command="open", kind="council.opened",
                       body={"conversation_id": owner, "question": question})
        return scope

    def close(scope, question, *, status="advisory"):
        journal.append(**scope, expected_tail=1, command="seal", kind="round.sealed", body={"round": 1})
        journal.append(**scope, expected_tail=2, command="close", kind="council.closed", body={
            "council_id": scope["stream"], "status": status, "recommendation": "ship" if status == "advisory" else None,
            "question": question, "options": ["ship", "wait"], "seats": [],
        })

    older = open_council(session, "Older question revisited")
    newer = open_council(session, "Newer question")
    close(newer, "Newer question")
    close(older, "Reviewed after the newer question")
    unfinished = open_council(session, "Open decision")
    close(open_council(session, "Owner ended the discussion"), "Ended discussion", status="ended")
    close(open_council("neighbor", "Another conversation"), "Another conversation")
    close(open_council(session, "Same name in another checkout", location=str(tmp_path / "other")), "Other checkout")

    rows = read_council_history(journal, workspace, parent=session)
    assert len(rows) == 4
    assert any(row["id"] == unfinished["stream"] and row["state"] == "open" and not row["rounds"] for row in rows)
    preview = council_plan(journal, workspace, session, "latest")
    assert preview["council"]["id"] == older["stream"]
    assert "Reviewed after the newer question" in preview["markdown"]
    with pytest.raises(ValueError, match="exact council ID"):
        council_plan(journal, workspace, session, "latest", at=preview["council"]["memo_seq"])
    with pytest.raises(ValueError, match="No closed council decision belongs"):
        council_plan(journal, workspace, "absent", "latest")
    split = open_council(session, "Split vote")
    close(split, "Split vote", status="unresolved")
    with pytest.raises(ValueError, match="Choose an option explicitly"):
        council_plan(journal, workspace, session, "latest")
    chosen = council_plan(journal, workspace, session, "latest", option="wait")
    assert (chosen["council"]["id"], chosen["council"]["option"]) == (split["stream"], "wait")
    assert read_plan(journal, workspace, session)["state"] == "inactive"


async def test_council_plan_requires_an_explicit_choice_and_current_replacement_cursor(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, session, council = str(tmp_path), "owner", uuid4().hex
    earlier = {"choice": "hold", "rationale": "More evidence needed.", "strongest_objection": "Rollback missing.",
               "verification": "Force an interruption."}
    memo = {
        "council_id": council, "status": "unresolved", "recommendation": None, "question": "Proceed or hold?",
        "options": ["proceed", "hold"], "seats": [{"seat": "owner", "status": "timed_out"}],
        "rounds": [{"seats": [{"seat": "critic", "status": "voted", "ballot": earlier}]}, {"seats": []}],
    }

    def append(at, kind, body):
        return journal.append(stream=council, workspace=workspace, parent="source", category="council",
                              expected_tail=at, command=kind, kind=kind, body=body)

    append(0, "council.opened", {"question": memo["question"]})
    append(1, "round.sealed", {"round": 2})
    with pytest.raises(ValueError, match="closed council memo"):
        council_plan(journal, workspace, session, council, option="proceed")
    at = append(2, "council.closed", memo)
    with pytest.raises(ValueError, match="Choose an option explicitly"):
        council_plan(journal, workspace, session, council)
    with pytest.raises(ValueError, match="sealed council brief"):
        council_plan(journal, workspace, session, council, option="unknown")
    with pytest.raises(JournalConflict, match="Council memo changed"):
        council_plan(journal, workspace, session, council, option="proceed", memo_sha256="0" * 64)
    preview = council_plan(journal, workspace, session, council, option="proceed")
    assert "Round 1 · critic · hold · Rollback missing." in preview["markdown"]
    assert "owner · timed_out" in preview["markdown"]
    first = council_plan(journal, workspace, session, council, option="proceed", at=at)
    changed = change_plan(journal, workspace, session, "revise",
                          revision=first["revision"], digest=first["digest"], feedback="Check recovery.")
    assert changed["council"] == first["council"]
    with pytest.raises(JournalConflict, match="already has a plan"):
        council_plan(journal, workspace, session, council, option="hold", at=at)
    with pytest.raises(JournalConflict, match="plan changed"):
        council_plan(journal, workspace, session, council, option="hold", at=at, plan_at=first["at"])
    replacement = council_plan(journal, workspace, session, council, option="hold", at=at, plan_at=changed["at"])
    assert replacement["revision"] > first["revision"] and replacement["council"]["option"] == "hold"
    turn = CodingReceipts(journal, workspace, parent=session)
    await turn.open_interactive(llmcore_session_id=session, plan_policy=plan_pin(replacement))
    with pytest.raises(JournalConflict, match="Resume recorded turn"):
        council_plan(journal, workspace, session, council, option="proceed", at=at, plan_at=replacement["at"])
    assert read_plan(journal, workspace, session) == replacement
    revised_call = {"id": "revision", "name": "submit_plan", "arguments": {"markdown": "# Verify recovery\n"}}
    await record_plan_proposal(turn, 0, revised_call)
    assert read_plan(journal, workspace, session)["council"] == replacement["council"]

    await turn.add("turn.closed", "", response="Ready", turn_id=turn.id, session_id=session)
    left = change_plan(journal, workspace, session, "off")
    fresh = council_plan(journal, workspace, session, council, option="proceed", at=at)
    assert fresh["revision"] > left["at"] and fresh["state"] == "review"
    assert "diff" not in read_plan(journal, workspace, session, diff=True)


async def test_plan_admission_fences_old_openings_effects_and_concurrent_review(tmp_path):
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "owner"
    state = change_plan(journal, workspace, session, "on")
    assert state["state"] == "drafting"

    # A previous release writes through the shared schema without a plan pin.
    with pytest.raises(sqlite3.IntegrityError, match="recorded read-only turn"):
        journal.append(
            stream=uuid4().hex, workspace=workspace, parent=session, category="coding",
            expected_tail=0, command="turn.opened/", kind="turn.opened", body={"version": 4},
        )
    assert not journal.streams(workspace, "coding")

    darwin = DarwinRecording(JournalWriter(journal, workspace, session, INTERACTIVE_DARWIN_RECORDING))
    route = FlyDarwinRoute("fixture", "model", "0" * 64)
    with pytest.raises(JournalConflict, match="Plan mode changed"):
        await darwin.open({"prompt": "Unplanned execution."}, route, None)
    assert not journal.streams(workspace, INTERACTIVE_DARWIN_RECORDING)

    other = CodingReceipts(journal, workspace, parent="different-session")
    await other.open_interactive(llmcore_session_id="different-session")

    turn = CodingReceipts(journal, workspace, parent=session)
    with pytest.raises(JournalConflict, match="Plan mode changed"):
        await turn.open_interactive(llmcore_session_id=session)
    await turn.open_interactive(llmcore_session_id=session, plan_policy=plan_pin(state))
    assert turn.planning
    with pytest.raises(sqlite3.IntegrityError, match="cannot start workspace effects"):
        await turn.add("effect.started", "0/write", step=0, call_id="write", proof=None)

    call = {"id": "plan", "name": "submit_plan", "arguments": {"markdown": "# Exact plan\nInspect the result."}}
    with journal.transaction(write=True) as db:
        db.execute("""
            CREATE TRIGGER fail_test_plan_feedback BEFORE INSERT ON events
            WHEN NEW.kind='tool.result'
            BEGIN SELECT RAISE(ABORT,'Test cut before plan feedback'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="Test cut before plan feedback"):
        await record_plan_proposal(turn, 0, call)
    assert read_plan(journal, workspace, session) == state
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER fail_test_plan_feedback")

    result = await record_plan_proposal(turn, 0, call)
    address = result["result"]
    assert read_plan(journal, workspace, session)["state"] == "review"
    with pytest.raises(JournalConflict, match="Resume recorded turn"):
        change_plan(journal, workspace, session, "accept", **address)
    await turn.add("turn.closed", "", response="Ready", turn_id=turn.id, session_id=session)
    accepted = change_plan(journal, workspace, session, "accept", **address)
    assert accepted["state"] == "accepted"
    assert accepted["markdown"] == call["arguments"]["markdown"]
    assert change_plan(journal, workspace, session, "accept", **address) == accepted
    with pytest.raises(JournalConflict, match="already accepted"):
        change_plan(journal, workspace, session, "off")
    action = CodingReceipts(journal, workspace, parent=session)
    execution = read_plan(journal, workspace, session, execution=True)["execution"]
    with pytest.raises(JournalConflict, match="Plan mode changed"):
        await action.open_interactive(llmcore_session_id=session)
    with pytest.raises(JournalConflict, match="Plan mode changed"):
        await darwin.open({"prompt": "Execution outside the accepted plan."}, route, None)
    await action.open_interactive(llmcore_session_id=session, accepted_plan=execution)
    assert not action.planning
    inspected = CodingReceipts(journal, workspace, action.id)
    inspected.load()
    assert inspected.status()["accepted_plan"] == execution
    assert read_plan(journal, workspace, session, execution=True)["execution"] is None


async def test_leaving_a_plan_releases_the_fence_and_preserves_the_review(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "owner"
    first = change_plan(journal, workspace, session, "on")
    left = change_plan(journal, workspace, session, "off")
    assert left["state"] == "inactive" and left["discarded"] == {"at": first["at"], "state": "drafting"}
    assert change_plan(journal, workspace, session, "off") == left

    current = change_plan(journal, workspace, session, "on")
    assert "discarded" not in current
    turn = CodingReceipts(journal, workspace, parent=session)
    await turn.open_interactive(llmcore_session_id=session, plan_policy=plan_pin(current))
    call = {"id": "plan", "name": "submit_plan", "arguments": {"markdown": "# Exact plan\nInspect the result."}}
    address = (await record_plan_proposal(turn, 0, call))["result"]
    with pytest.raises(JournalConflict, match=f"Resume recorded turn {turn.id}"):
        change_plan(journal, workspace, session, "off")
    await turn.add("turn.closed", "", response="Ready", turn_id=turn.id, session_id=session)
    changed = change_plan(journal, workspace, session, "revise", **address, feedback="Check the exact result.")
    inactive = change_plan(journal, workspace, session, "off")
    assert inactive["discarded"] == {"at": changed["at"], "state": "changes_requested", **address}
    assert not plan_pin(inactive) and "revision" not in inactive
    with pytest.raises(JournalConflict, match="requires the current revision and digest"):
        change_plan(journal, workspace, session, "accept", **address)
    assert read_plan(journal, workspace, session, execution=True)["execution"] is None

    saved = journal.events(workspace, "session-plan", changed["id"], after=address["revision"] - 1)
    assert [row["kind"] for row in saved] == ["plan.proposed", "plan.reviewed", "plan.discarded"]
    assert saved[0]["body"]["markdown"] == call["arguments"]["markdown"]
    subsequent = CodingReceipts(journal, workspace, parent=session)
    await subsequent.open_interactive(llmcore_session_id=session)
    assert not subsequent.planning and "accepted_plan" not in subsequent.opened


async def test_plan_cannot_start_during_a_pending_darwin_turn(tmp_path):
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "owner"
    writer = JournalWriter(journal, workspace, session, INTERACTIVE_DARWIN_RECORDING)
    await DarwinRecording(writer).open({"prompt": "Finish the current review."}, FlyDarwinRoute("fixture", "model", "0" * 64), None)

    with pytest.raises(JournalConflict, match=f"Resume recorded turn {writer.id}"):
        change_plan(journal, workspace, session, "on")
    assert read_plan(journal, workspace, session)["state"] == "inactive"
    assert change_plan(journal, workspace, "another-conversation", "on")["state"] == "drafting"


async def test_structured_planning_upgrades_the_fence_and_preserves_an_open_legacy_turn(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    workspace, session = str(tmp_path), "owner"
    state = change_plan(journal, workspace, session, "on")
    original = CodingReceipts(journal, workspace, parent=session)
    with monkeypatch.context() as previous:
        previous.setattr(coding_receipts, "CRITERIA_PLAN_TURN_VERSION", PLAN_TURN_VERSION)
        await original.open_interactive(llmcore_session_id=session, plan_policy=plan_pin(state))
    resumed = CodingReceipts(journal, workspace, original.id, parent=session)
    resumed.load()
    assert resumed.planning and resumed.opened["version"] == PLAN_TURN_VERSION
    assert set(plan_proposal_tool(resumed.opened["version"]).parameters["properties"]) == {"markdown"}
    criteria = [{"id": "compile", "description": "The result compiles.", "checks": ["syntax"]}]
    call = {"id": "publish", "name": "submit_plan", "arguments": {"markdown": "# Existing plan"}}
    with pytest.raises(ValueError, match="Markdown"):
        await record_plan_proposal(resumed, 0, {**call, "arguments": {**call["arguments"], "criteria": criteria}})
    await record_plan_proposal(resumed, 0, call)
    await resumed.add("turn.closed", "", response="Ready", turn_id=resumed.id, session_id=session)

    # Simulate a database that still has the version 21 admission trigger.
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER protect_session_plan_v2")
        db.execute("""CREATE TRIGGER protect_session_plan BEFORE INSERT ON events
            WHEN NEW.kind='turn.opened' AND json_extract(NEW.body, '$.version') IS NOT 21
            BEGIN SELECT RAISE(ABORT, 'Old planning admission'); END""")
    current = read_plan(journal, workspace, session)
    upgraded = CodingReceipts(journal, workspace, parent=session)
    await upgraded.open_interactive(llmcore_session_id=session, plan_policy=plan_pin(current))
    assert upgraded.planning and upgraded.opened["version"] == CRITERIA_PLAN_TURN_VERSION
    assert "criteria" in plan_proposal_tool(upgraded.opened["version"]).parameters["properties"]
    with pytest.raises(sqlite3.IntegrityError, match="cannot start workspace effects"):
        await upgraded.add("effect.started", "0/write", step=0, call_id="write", proof=None)
    revised = {**call, "arguments": {**call["arguments"], "criteria": criteria}}
    await record_plan_proposal(upgraded, 0, revised)
    assert read_plan(journal, workspace, session)["criteria"] == criteria


def test_plan_mapping_requires_unique_criteria_and_checks_from_the_enrolled_profile():
    compile_check = {"id": "compile", "description": "The result compiles.", "checks": ["syntax"]}
    with pytest.raises(ValueError, match="distinct lowercase"):
        validate_plan_criteria([compile_check, compile_check])
    with pytest.raises(ValueError, match="distinct verifier"):
        validate_plan_criteria([{**compile_check, "checks": ["syntax", "syntax"]}])
    with pytest.raises(ValueError, match="outside the pinned verifier profile: syntax"):
        _bind_criteria([compile_check], ["behavior"])
    assert _bind_criteria([compile_check], ["syntax", "behavior"]) == [compile_check]
