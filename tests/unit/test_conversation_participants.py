import asyncio
import json
import sqlite3
import threading
from hashlib import sha256
from types import SimpleNamespace

import pytest

from wairu.sessions.council import Seat
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.participant_consult import participant_consult_proof, prepare_consult_scope
from wairu.sessions.participant_discussion import (
    discussion_lease,
    discussion_status,
    open_discussion,
    run_discussion,
    skip_discussion_slot,
    stop_discussion,
)
from wairu.sessions.participant_guidance import (
    bind_participant_guidance,
    live_participant_guidance,
    prepare_participant_guidance,
    render_participant_guidance,
    validate_participant_guidance,
)
from wairu.sessions.participant_inbox import bind_participant_input, enqueue_participant_input, queued_participant_input
from wairu.sessions.participant_memory import (
    create_participant_memory,
    owner_participant_memory,
    propose_participant_lesson,
)
from wairu.sessions.participants import ConversationParticipants


async def test_cancelling_participant_during_start_records_the_committed_request(tmp_path, monkeypatch):
    from wairu.sessions import participants

    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    limits = {"max_members": 1, "ttl_seconds": 30, "calls": 1, "question_chars": 100, "response_chars": 100}
    member = host.invite("reader", {"revision": 1}, Seat.from_spec("reader=fixture:model"), "budget", "Advice.", limits)
    committed, release = threading.Event(), threading.Event()
    start = host.start

    def wait_after_commit(*args, **kwargs):
        request = start(*args, **kwargs)
        committed.set()
        assert release.wait(timeout=5)
        return request

    def unexpected_spend(*args, **kwargs):
        pytest.fail("A cancelled request reached spend admission.")

    monkeypatch.setattr(host, "start", wait_after_commit)
    monkeypatch.setattr(participants, "require_guarded_chat", lambda client: None)
    monkeypatch.setattr(participants.BudgetLedger, "bind", unexpected_spend)
    task = asyncio.create_task(host.ask(None, member, "Verify the migration.", check_persona=lambda: None))
    try:
        assert await asyncio.to_thread(committed.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    state = host.snapshot()
    [request_id] = state.requests
    assert state.outcomes[request_id]["status"] == "cancelled" and state.outcomes[request_id]["text"] is None


def test_revoking_a_discussion_member_blocks_late_peer_advice(tmp_path):
    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    limits = {"max_members": 3, "ttl_seconds": 60, "calls": 3, "question_chars": 100, "response_chars": 1_000,
              "discussion_max_rounds": 2, "discussion_timeout_seconds": 30, "guidance_max_bytes": 950}
    aliases = ["reader", "reviewer", "observer"]
    members = [host.invite(alias, {"revision": 1}, Seat.from_spec(f"{alias}=fixture:model"), "budget", "Advice.", limits)
               for alias in aliases]
    opening = open_discussion(host, aliases, 1, "What should we verify?", limits)
    calls = [host.start(member, opening["question"], discussion=(opening["id"], 1)) for member in members]
    saved = host.finish(members[1], calls[1], {"status": "returned", "response": "Previously committed advice."})

    host.leave("observer")
    replacement = host.invite("observer", {"revision": 2}, Seat.from_spec("observer=fixture:model"), "budget", "Advice.", limits)
    assert replacement["membership_id"] != members[2]["membership_id"]
    peer = host.finish(members[0], calls[0], {"status": "returned", "response": "A late peer reply."})
    revoked = host.finish(members[2], calls[2], {"status": "returned", "response": "A late revoked reply."})
    assert peer["status"] == "discussion_invitation_closed" and peer["text"] is None
    assert revoked["status"] == "invitation_closed" and revoked["text"] is None
    report = discussion_status(host.snapshot(), opening, host.clock())
    assert report["status"] == "invitation_closed" and report["replies"] == [peer, saved, revoked]
    new_discussion = open_discussion(host, aliases, 1, "What should we verify next?", limits)
    assert discussion_status(host.snapshot(), new_discussion, host.clock())["status"] == "ready"


def test_assistant_discussion_cannot_expand_its_roster_or_rounds(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    host = ConversationParticipants(journal, str(tmp_path), "owner")
    limits = {"max_members": 3, "ttl_seconds": 60, "calls": 3, "question_chars": 100, "response_chars": 1_000,
              "discussion_max_rounds": 2, "discussion_max_parallel": 2, "discussion_timeout_seconds": 30,
              "guidance_max_bytes": 2_000, "guidance_max_consults": 1}
    members = {alias: host.invite(alias, {"revision": 1}, Seat.from_spec(f"{alias}=fixture:model"),
                                 "budget", "Advice.", limits) for alias in ("reader", "reviewer", "observer")}
    selection = live_participant_guidance(max_replies=2, max_bytes=2_000)
    selection["consult"] = prepare_consult_scope(host, ["reader", "reviewer"], limits)
    turn = SimpleNamespace(id="guidance", opened={"participant_guidance": selection})
    arguments = {"aliases": ["reviewer", "reader"], "rounds": 2, "question": "What should we test?"}
    call = {"id": "call", "name": "discuss_participants", "arguments": arguments}
    proof = participant_consult_proof(turn, 0, call)
    assert [slot["alias"] for slot in proof["discussion"]["roster"]] == arguments["aliases"]
    for change in ({"rounds": 3}, {"aliases": ["reader", "reader"]}, {"aliases": ["reviewer", "observer"]}):
        with pytest.raises(ValueError, match="admitted participants"):
            participant_consult_proof(turn, 0, {**call, "arguments": {**arguments, **change}})

    effect = {"step": 0, "call_id": "call", "proof": {"participant_consult": proof}}
    proof["discussion"]["roster"][1] = {key: members["observer"][key] for key in ("alias", "membership_id")}
    fields = {"stream": turn.id, "workspace": host.workspace, "category": "coding", "parent": host.conversation}
    with journal.transaction(write=True) as db:
        bind_participant_guidance(db, journal, host.workspace, host.conversation, selection)
        journal.append_in_transaction(db, **fields, expected_tail=0, command="open", kind="turn.opened", body=turn.opened)
        with pytest.raises(sqlite3.IntegrityError):
            journal.append_in_transaction(db, **fields, expected_tail=1, command="effect", kind="effect.started", body=effect)


def test_discussion_uses_the_same_bounded_prior_round_and_fences_a_stopped_speaker(tmp_path):
    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    limits = {"max_members": 2, "ttl_seconds": 60, "calls": 3, "question_chars": 100,
              "response_chars": 1_000, "discussion_max_rounds": 2, "discussion_timeout_seconds": 30,
              "guidance_max_bytes": 950}
    members = [host.invite(alias, {"revision": 1}, Seat.from_spec(f"{alias}=fixture:model"), "budget", "Advice.", limits)
               for alias in ("reader", "reviewer")]
    question = "How should we verify the redesign?"
    evidence = {"commit": "a" * 40, "passages": [{"address": "contract.txt:1-1", "text": "Pinned source.\n"}]}
    with pytest.raises(ValueError, match="context byte allowance"):
        open_discussion(host, ["reader", "reviewer"], 2, question, {**limits, "guidance_max_bytes": 100},
                        source_evidence=evidence)
    assert not host.snapshot().discussions
    opening = open_discussion(host, ["reader", "reviewer"], 2, question, limits, source_evidence=evidence)
    starter, verifier = members
    original = host.start(starter, question, discussion=(opening["id"], 1))
    with pytest.raises(ValueError, match="previous participant discussion round"):
        host.start(verifier, question, discussion=(opening["id"], 2))
    first = host.finish(starter, original, {"status": "returned", "response": 'référence\n"' * 80})
    second_call = host.start(verifier, question, discussion=(opening["id"], 1))
    second = host.finish(verifier, second_call, {"status": "returned", "response": "Verify the old reader."})
    reply_ids = [first["request_id"], second["request_id"]]
    options = {"max_replies": 2, "max_bytes": 10_000}
    assert "sources" not in prepare_participant_guidance(host, reply_ids, **options)
    selected = prepare_participant_guidance(host, reply_ids, **options, with_sources=True)
    digest = contract_digest(evidence)
    assert selected["sources"] == {digest: evidence}
    assert [row["source_evidence_sha256"] for row in selected["replies"]] == [digest, digest]
    validate_participant_guidance(selected)
    rendered = render_participant_guidance(selected)
    assert rendered.count("Pinned source.") == 1
    with pytest.raises(ValueError, match="byte allowance"):
        prepare_participant_guidance(host, reply_ids, max_replies=2, max_bytes=len(rendered.encode()) - 1,
                                     with_sources=True)
    other = {**evidence, "commit": "b" * 40}
    foreign = {**selected, "sources": {**selected["sources"], contract_digest(other): other}}
    with pytest.raises(ValueError, match="selected reply"):
        validate_participant_guidance(foreign)
    with host.journal.transaction(write=True) as db:
        bind_participant_guidance(db, host.journal, host.workspace, host.conversation, selected)
        with pytest.raises(ValueError, match="changed"):
            bind_participant_guidance(db, host.journal, host.workspace, host.conversation, foreign)
    with pytest.raises(ValueError, match="already has a recorded request"):
        host.start(starter, question, discussion=(opening["id"], 1))

    next_calls = [host.start(member, question, discussion=(opening["id"], 2)) for member in members]
    briefs = [json.loads(host._brief(call)) for call in next_calls]
    a, b = (brief["previous_round"] for brief in briefs)
    assert all(brief["source_evidence"] == evidence for brief in briefs)
    combined = json.dumps({"source_evidence": evidence, "previous_round": a}, ensure_ascii=False)
    assert a == b and len(combined.encode()) <= limits["guidance_max_bytes"]
    assert [row["sha256"] for row in a] == [contract_digest(first), contract_digest(second)]
    assert a[0]["truncated"] and first["text"].startswith(a[0]["text"])
    with host.journal.transaction(write=True) as db:
        host.permit(db, starter, next_calls[0])
    assert stop_discussion(host, opening["id"])["status"] == "stopped"
    with host.journal.transaction(write=True) as db, pytest.raises(ValueError, match="current discussion slot"):
        host.permit(db, verifier, next_calls[1])
    for member, call in zip(members, next_calls, strict=True):
        result = host.finish(member, call, {"status": "returned", "response": "Late recommendation."})
        assert result["status"] == "discussion_stopped" and result["text"] is None
    assert discussion_status(host.snapshot(), opening, host.clock())["status"] == "stopped"


async def test_discussion_resume_preserves_an_unconfirmed_slot(tmp_path, monkeypatch):
    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    limits = {"max_members": 2, "ttl_seconds": 60, "calls": 2, "question_chars": 100,
              "response_chars": 500, "discussion_max_rounds": 2, "discussion_timeout_seconds": 30,
              "guidance_max_bytes": 4096}
    for alias in ("reader", "reviewer"):
        host.invite(alias, {"revision": 1}, Seat.from_spec(f"{alias}=fixture:model"), "budget", "Advice.", limits)
    with pytest.raises(ValueError, match="rounds"):
        open_discussion(host, ["reader", "reviewer"], 3, "Where are the risks?", limits)
    opening = open_discussion(host, ["reader", "reviewer"], 2, "Where are the risks?", limits)
    state = host.snapshot()
    call = host.start(state.members["reader"], opening["question"], discussion=(opening["id"], 1))
    reopened = ConversationParticipants(host.journal, host.workspace, host.conversation)
    calls = []

    async def answer(client, member, question, *, check_persona, discussion, delivery_turn):
        request = reopened.start(member, question, discussion=discussion, delivery_turn=delivery_turn)
        calls.append((member["alias"], request["discussion_round"]))
        reply = "Compare the recorded evidence."
        if request["discussion_round"] == 2:
            assert [row["alias"] for row in request["previous_round"]] == ["reviewer"]
        reopened.finish(member, request, {"status": "returned", "response": reply})

    monkeypatch.setattr(reopened, "ask", answer)
    for _ in range(2):
        report = await run_discussion(reopened, None, opening, lambda member: None)
        assert report["status"] == "unsettled"
        assert report["open_slots"] == [{"alias": "reader", "request_id": call["request_id"], "status": "unconfirmed"}]
    assert calls == [("reviewer", 1)]
    with discussion_lease(host, opening["id"]).claim(), pytest.raises(ValueError, match="active coordinator"):
        skip_discussion_slot(reopened, opening["id"], call["request_id"])
    with pytest.raises(ValueError, match="already settled"):
        skip_discussion_slot(reopened, opening["id"], report["replies"][0]["request_id"])
    skipped = skip_discussion_slot(reopened, opening["id"], call["request_id"])
    assert skipped["actor"] == "owner" and skipped["status"] == "skipped_by_owner" and skipped["text"] is None
    assert skip_discussion_slot(reopened, opening["id"], call["request_id"]) == skipped
    with pytest.raises(ValueError, match="already settled"):
        host.finish(state.members["reader"], call, {"status": "returned", "response": "Late advice."})
    report = await run_discussion(reopened, None, opening, lambda member: None)
    assert report["status"] == "partial" and not report["open_slots"]
    assert calls == [("reviewer", 1), ("reader", 2), ("reviewer", 2)]
    assert report["replies"][0] == skipped and len(reopened.snapshot().requests) == 4


async def test_discussion_fills_a_free_seat_without_waiting_for_its_sibling(tmp_path, monkeypatch):
    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    limits = {"max_members": 3, "ttl_seconds": 60, "calls": 1, "question_chars": 100,
              "response_chars": 500, "discussion_max_rounds": 1, "discussion_timeout_seconds": 30,
              "discussion_max_parallel": 2, "guidance_max_bytes": 4096}
    aliases = ["held", "fast", "next"]
    for alias in aliases:
        host.invite(alias, {"revision": 1}, Seat.from_spec(f"{alias}=fixture:model"), "budget", "Advice.", limits)
    opening = open_discussion(host, aliases, 1, "Where are the risks?", limits)
    held = asyncio.Event()
    release = asyncio.Event()
    active = set()

    async def ask(client, member, question, *, check_persona, discussion, delivery_turn):
        call = host.start(member, question, discussion=discussion, delivery_turn=delivery_turn)
        alias = member["alias"]
        active.add(alias)
        assert len(active) <= 2
        if alias == "held":
            held.set()
            await release.wait()
        elif alias == "fast":
            await held.wait()
        else:
            assert active == {"held", "next"}
            release.set()
        active.remove(alias)
        host.finish(member, call, {"status": "returned", "response": alias})

    monkeypatch.setattr(host, "ask", ask)
    report = await asyncio.wait_for(run_discussion(host, None, opening, lambda member: None), timeout=5)
    assert opening["max_parallel"] == 2
    assert report["status"] == "complete"
    assert [reply["alias"] for reply in report["replies"]] == aliases
    assert [reply["alias"] for reply in host.snapshot().outcomes.values()] == ["fast", "next", "held"]


def test_participant_admission_and_reply_are_fenced_to_the_live_membership(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    now = 10
    host = ConversationParticipants(journal, str(tmp_path), "owner", clock=lambda: now)
    assert not host.snapshot().members and not journal.path.exists()
    persona = {"id": "fixture-persona", "name": "Migration reviewer", "revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 1, "ttl_seconds": 50, "calls": 2, "question_chars": 60, "response_chars": 16}
    first = host.invite("reviewer", persona, seat, "budget", "Read-only advice.", limits)
    with pytest.raises(ValueError, match="participant limit"):
        host.invite("another", persona, seat, "budget", "Read-only advice.", limits)
    call = host.start(first, "Review the migration.")
    assert call["actor"] == "owner"
    with pytest.raises(ValueError, match="unsettled request"):
        host.start(first, "One more question.")
    with journal.transaction(write=True) as db:
        host.permit(db, first, call)
    host.leave("reviewer")
    with journal.transaction(write=True) as db, pytest.raises(ValueError, match="invitation.*closed"):
        host.permit(db, first, call)
    withheld = host.finish(first, call, {"status": "returned", "response": "An answer from an expired scope."})
    assert withheld["actor"] == "persona" and withheld["status"] == "invitation_closed" and withheld["text"] is None

    second = host.invite("reviewer", {**persona, "revision": 2}, seat, "budget", "Updated advice.", limits)
    replied = host.start(second, "Review the rollback.")
    message = host.finish(second, replied, {"status": "returned", "response": "Read the rollback checks before proceeding."})
    assert message["actor"] == "persona" and message["audience"] == "conversation"
    assert message["persona"]["revision"] == 2 and message["membership_id"] != first["membership_id"]
    assert message["text"] == "Read the rollbac" and message["truncated"]
    resumed = ConversationParticipants(journal, str(tmp_path), "owner", clock=lambda: now)
    assert resumed.snapshot().outcomes == {call["request_id"]: withheld, replied["request_id"]: message}
    other = ConversationParticipants(journal, str(tmp_path), "another-conversation", clock=lambda: now)
    assert not other.snapshot().members and not other.snapshot().outcomes
    now += 50
    with pytest.raises(ValueError, match="invitation.*closed"):
        resumed.start(second, "What about a late question?")


def test_participant_dialogue_pins_evidence_and_allowance_for_an_older_invitation(tmp_path, monkeypatch):
    from wairu.config import load_default_config
    from wairu.sessions import participant_dialogue
    from wairu.sessions.participant_guidance import validate_source_packets

    journal = SessionJournal(tmp_path / "journal")
    host = ConversationParticipants(journal, str(tmp_path), "owner")
    limits = {"max_members": 1, "ttl_seconds": 50, "calls": 2, "question_chars": 60, "response_chars": 80}
    member = host.invite("reviewer", {"revision": 1}, Seat.from_spec("reviewer=fixture:model"), "budget", "Advice.", limits)
    turn = "b" * 32
    saved = {"sequence": 7, "engine": "lite", "prompt": "Record the decision.", "response": "Chosen path A."}

    def exchange(db, workspace, conversation, identifier):
        assert (workspace, conversation, identifier) == (str(tmp_path), "owner", turn)
        return saved

    monkeypatch.setattr(participant_dialogue, "read_dialogue_exchange_in", exchange)
    call = host.start(member, "Check the decision.", dialogue=[f"{turn}@7:5-5"])
    defaults = load_default_config()["wairu"]["coordination"]["participants"]
    assert call["dialogue_limits"] == {"excerpts": defaults["guidance_max_replies"], "bytes": defaults["guidance_max_bytes"]}
    with journal.transaction(write=True) as db:
        host.permit(db, member, call)
    saved["response"] = "Chosen path B."
    with journal.transaction(write=True) as db, pytest.raises(ValueError, match="selected dialogue changed"):
        host.permit(db, member, call)
    assert json.loads(host._brief(call))["dialogue_evidence"][0]["text"] == "Chosen path A."
    reply = host.finish(member, call, {"status": "returned", "response": "Verify path A."})
    advice_only = prepare_participant_guidance(host, [reply["request_id"]], max_replies=2, max_bytes=8192)
    assert "sources" not in advice_only and "Chosen path A." not in render_participant_guidance(advice_only)
    selected = prepare_participant_guidance(host, [reply["request_id"]], max_replies=2, max_bytes=8192, with_sources=True)
    validate_participant_guidance(selected, conversation="owner")
    [digest] = selected["sources"]
    assert selected["sources"][digest] == {"dialogue": call["dialogue_evidence"]}
    assert selected["replies"][0]["source_evidence_sha256"] == digest
    with pytest.raises(ValueError, match="Invalid recorded participant dialogue evidence"):
        validate_participant_guidance(selected, conversation="other-owner")
    forged = {"dialogue": [{**call["dialogue_evidence"][0], "text": "Chosen path B."}]}
    with pytest.raises(ValueError, match="Invalid recorded participant dialogue evidence"):
        validate_source_packets({contract_digest(forged): forged}, conversation="owner")


def test_suspended_invitation_keeps_limits_across_reactivation(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    now = 10
    host = ConversationParticipants(journal, str(tmp_path), "owner", clock=lambda: now)
    persona = {"revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 1, "ttl_seconds": 50, "calls": 2, "question_chars": 60, "response_chars": 80}
    initial = host.invite("reviewer", persona, seat, "budget", "Advice.", limits)
    call = host.start(initial, "Review the migration.")
    host.suspend("reviewer")
    assert host.snapshot().active("reviewer", now) is None
    with pytest.raises(ValueError, match="already invited"):
        host.invite("reviewer", persona, seat, "budget", "Advice.", limits)
    with pytest.raises(ValueError, match="participant limit"):
        host.invite("reader", persona, seat, "budget", "Advice.", limits)
    with pytest.raises(ValueError, match=r"invitation.*closed"):
        host.start(initial, "Review the rollback.")

    # A new process sees the same suspended invitation and the earlier request.
    host = ConversationParticipants(journal, str(tmp_path), "owner", clock=lambda: now)
    now += 5
    resumed = host.resume("reviewer")
    assert resumed["membership_id"] != initial["membership_id"]
    assert resumed["resumed_from"] == initial["membership_id"]
    assert {key: resumed[key] for key in initial if key != "membership_id"} == {
        key: value for key, value in initial.items() if key != "membership_id"
    }
    with journal.transaction(write=True) as db, pytest.raises(ValueError, match="no longer current"):
        host.permit(db, resumed, call)
    withheld = host.finish(initial, call, {"status": "returned", "response": "Late advice."})
    assert withheld["status"] == "invitation_closed" and withheld["text"] is None
    fresh = host.start(resumed, "Review the rollback.")
    assert host.finish(resumed, fresh, {"status": "returned", "response": "New advice."})["text"] == "New advice."
    host.suspend("reviewer")
    last = host.resume("reviewer")
    with pytest.raises(ValueError, match="request allowance"):
        host.start(last, "Ask beyond the original limit.")

    host.suspend("reviewer")
    now = initial["expires_at"]
    with pytest.raises(ValueError, match="no suspended invitation"):
        host.resume("reviewer")
    replacement = host.invite("reviewer", persona, seat, "budget", "Advice.", limits)
    host.suspend("reviewer")
    host.leave("reviewer")
    assert replacement["membership_id"] not in host.snapshot().suspended
    with pytest.raises(ValueError, match="no suspended invitation"):
        host.resume("reviewer")


def test_participant_does_not_record_credentials_or_duplicate_reply(tmp_path):
    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    seat = Seat.from_spec("reviewer=fixture:model")
    member = host.invite("reviewer", {"revision": 1}, seat, "budget", "Advice.", {
        "max_members": 1, "ttl_seconds": 30, "calls": 1, "question_chars": 60, "response_chars": 80,
    })
    with pytest.raises(ValueError, match="credentials"):
        host.start(member, "password=synthetic-credential")
    assert not host.snapshot().requests
    call = host.start(member, "Check the migration.")
    record = {"status": "returned", "response": "token=synthetic-credential"}
    assert host.finish(member, call, record)["text"] == "token=[REDACTED]"
    with pytest.raises(ValueError, match="already settled"):
        host.finish(member, call, record)
    with pytest.raises(ValueError, match="request allowance"):
        host.start(member, "A second question")


def test_owner_can_direct_one_persona_to_answer_another_personas_recorded_advice(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    host = ConversationParticipants(journal, str(tmp_path), "owner")
    limits = {"max_members": 2, "ttl_seconds": 30, "calls": 3, "question_chars": 80,
              "response_chars": 100, "max_reply_depth": 1}
    first = host.invite("reader", {"revision": 1}, Seat.from_spec("reader=fixture:model"), "budget", "Read.", limits)
    second = host.invite("reviewer", {"revision": 2}, Seat.from_spec("reviewer=fixture:model"), "budget", "Review.", limits)
    a = host.start(first, "What is the main risk?")
    text = "The irreversible schema change needs verification."
    reply = host.finish(first, a, {"status": "returned", "response": text})
    b = host.start(second, "Challenge this advice.", reply_to=reply["request_id"])
    assert json.loads(host._brief(b)) == {
        "owner_question": "Challenge this advice.",
        "earlier_advice": {"actor": "persona", "alias": "reader", "request_id": a["request_id"], "text": text},
    }
    later = host.finish(second, b, {"status": "returned", "response": "Verify the old reader against migrated data."})
    assert later["reply_to"] == a["request_id"] and later["reply_depth"] == 1
    with pytest.raises(ValueError, match="admitted depth"):
        host.start(first, "One last response?", reply_to=later["request_id"])
    other = ConversationParticipants(journal, str(tmp_path), "other")
    outsider = other.invite("reader", {"revision": 1}, Seat.from_spec("reader=fixture:model"), "budget", "Read.", limits)
    with pytest.raises(ValueError, match="from this conversation"):
        other.start(outsider, "Can I see that advice?", reply_to=reply["request_id"])


def test_guidance_is_bound_to_the_published_reply_and_fences_effects(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    host = ConversationParticipants(journal, workspace, "owner")
    seat = Seat.from_spec("reviewer=fixture:model")
    member = host.invite("reviewer", {"revision": 1}, seat, "budget", "Advice.", {
        "max_members": 1, "ttl_seconds": 30, "calls": 1, "question_chars": 60, "response_chars": 80,
    })
    call = host.start(member, "Check the migration.")
    host.finish(member, call, {"status": "returned", "response": "Verify the previous reader."})
    ids = [call["request_id"]]
    host.leave("reviewer")
    selection = prepare_participant_guidance(host, ids, max_replies=2, max_bytes=2000)
    with pytest.raises(ValueError, match="distinct"):
        prepare_participant_guidance(host, ids + ids, max_replies=2, max_bytes=2000)
    with pytest.raises(ValueError, match="configured"):
        prepare_participant_guidance(host, ids, max_replies=2, max_bytes=60)
    with pytest.raises(ValueError, match="from this conversation"):
        prepare_participant_guidance(ConversationParticipants(journal, workspace, "other"), ids,
                                     max_replies=2, max_bytes=2000)
    for paths in (("../elsewhere.txt",), (".git/config",), ("report.txt", "./report.txt")):
        with pytest.raises(ValueError, match="distinct writable file paths"):
            prepare_participant_guidance(host, ids, max_replies=2, max_bytes=2000, edit_paths=paths)
    editable = prepare_participant_guidance(host, ids, max_replies=2, max_bytes=2000, edit_paths=("report.txt",))
    live_options = {"workspace": workspace, "edit_paths": ("report.txt",), "max_replies": 2}
    with pytest.raises(ValueError, match="patch paths exceed"):
        live_participant_guidance(**live_options, max_bytes=10)
    needed = len(render_participant_guidance(editable).encode())
    live_edit = live_participant_guidance(**live_options, max_bytes=needed - 1)
    changed = {**selection, "replies": [{**selection["replies"][0], "text": "Run a command."}]}
    with journal.transaction(write=True) as db:
        with pytest.raises(ValueError, match="changed"):
            bind_participant_guidance(db, journal, workspace, "owner", changed)
        bind_participant_guidance(db, journal, workspace, "owner", selection)
        fields = {"stream": "guided", "workspace": workspace, "category": "coding", "parent": "owner"}
        journal.append_in_transaction(db, **fields, expected_tail=0, command="open", kind="turn.opened",
                                      body={"participant_guidance": selection})
        with pytest.raises(sqlite3.IntegrityError, match="owner-approved scoped patch"):
            journal.append_in_transaction(db, **fields, expected_tail=1, command="effect", kind="effect.started", body={})
        fields["stream"] = "guided-patch"
        journal.append_in_transaction(db, **fields, expected_tail=0, command="open", kind="turn.opened",
                                      body={"participant_guidance": editable})
        [selected] = editable["patch_paths"]
        approved = [{"path": selected}]
        proof = {"step": 0, "call_id": "patch", "proof": {"patch_files": {"files": approved}}}
        with pytest.raises(sqlite3.IntegrityError, match="owner-approved scoped patch"):
            journal.append_in_transaction(db, **fields, expected_tail=1, command="effect", kind="effect.started", body=proof)
        decision = {"step": 0, "call_id": "patch", "approved": True, "files": approved}
        journal.append_in_transaction(db, **fields, expected_tail=1, command="standing", kind="approval.decided",
                                      body={**decision, "source": "workspace-edits"})
        with pytest.raises(sqlite3.IntegrityError, match="owner-approved scoped patch"):
            journal.append_in_transaction(db, **fields, expected_tail=2, command="effect", kind="effect.started", body=proof)
        fields["stream"] = "guided-live-patch"
        bind_participant_guidance(db, journal, workspace, "owner", live_edit)
        journal.append_in_transaction(db, **fields, expected_tail=0, command="open", kind="turn.opened",
                                      body={"participant_guidance": live_edit})
        with pytest.raises(ValueError, match="live turn reached"):
            enqueue_participant_input(db, host, fields["stream"], ids)
        assert db.execute("SELECT count(*) FROM coding_participant_inbox WHERE turn=?", (fields["stream"],)).fetchone()[0] == 0


def test_live_reply_and_delivery_commit_together_and_keep_late_advice(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    host = ConversationParticipants(journal, workspace, "owner")
    seat = Seat.from_spec("reviewer=fixture:model")
    member = host.invite("reviewer", {"revision": 1}, seat, "budget", "Advice.", {
        "max_members": 1, "ttl_seconds": 30, "calls": 2, "question_chars": 60, "response_chars": 80,
    })
    selection = live_participant_guidance(max_replies=2, max_bytes=2000)
    fields = {"stream": "guided", "workspace": workspace, "category": "coding", "parent": "owner"}
    with journal.transaction(write=True) as db:
        bind_participant_guidance(db, journal, workspace, "owner", selection)
        journal.append_in_transaction(db, **fields, expected_tail=0, command="open", kind="turn.opened",
                                      body={"participant_guidance": selection})
    first = host.start(member, "Check the migration.", delivery_turn="guided")
    record = {"status": "returned", "response": "Verify the previous reader."}
    assert host.finish(member, first, record)["delivery_state"] == "queued"
    receipts = SimpleNamespace(journal=journal, id="guided", tail=1, participant_sources_before=lambda step: {})
    [published] = queued_participant_input(receipts)
    assert published["request_id"] == first["request_id"]
    assert published["sha256"] == contract_digest(host.snapshot().outcomes[first["request_id"]])
    second = host.start(member, "Identify another check.", delivery_turn="guided")
    with journal.transaction(write=True) as db:
        with pytest.raises(sqlite3.IntegrityError, match="compatible turn owner"):
            journal.append_in_transaction(db, **fields, expected_tail=1, command="close", kind="turn.closed", body={})
        bind_participant_input(db, receipts, 0, {"participant_input": [published]})
        journal.append_in_transaction(db, **fields, expected_tail=1, command="attempt", kind="attempt.started",
                                      body={"participant_input": [published]})
        journal.append_in_transaction(db, **fields, expected_tail=2, command="close", kind="turn.closed", body={})
    assert host.finish(member, second, record)["delivery_state"] == "saved"
    assert host.snapshot().outcomes[second["request_id"]]["status"] == "returned"
    assert not queued_participant_input(receipts)


def test_taught_persona_memory_is_private_and_withdrawal_fences_spending(tmp_path):
    pytest.importorskip("semantiscan.memory.persona")
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    persona = {"id": "reviewer", "origin": "catalog-a", "revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 3, "ttl_seconds": 60, "calls": 3, "question_chars": 80, "response_chars": 160,
              "memory_top_k": 3, "memory_max_bytes": 256}
    owner = ConversationParticipants(journal, workspace, "first-session")
    second = ConversationParticipants(journal, workspace, "new-session")
    with journal.transaction(write=True) as db:
        space = create_participant_memory(db, workspace, persona)
        lesson = owner_participant_memory(db, workspace, space).change(
            "teach", operation="teach", text="Rollbacks require a signed test-camera checklist.",
        )
    owner.invite("reviewer", persona, seat, "budget", "Advice.", limits, memory_space=space)
    member = second.invite("reviewer", {**persona, "revision": 2}, seat, "budget", "Advice.", limits, memory_space=space)
    generic = second.invite("ordinary", persona, seat, "budget", "Advice.", limits)
    with pytest.raises(ValueError, match="unavailable"):
        second.invite("impostor", {**persona, "origin": "catalog-b"}, seat, "budget", "Advice.", limits, memory_space=space)
    with pytest.raises(ValueError, match="privately"):
        second.start(member, "What is required for rollbacks?", delivery_turn="parent")
    ordinary = second.start(generic, "What is required for rollbacks?")
    assert "memory_selection" not in ordinary
    call = second.start(member, "What is required for rollbacks?")
    assert call["audience"] == "owner" and call["memory_selection"] == [lesson.receipt()]
    assert json.loads(second._brief(call, member))["private_owner_taught_lessons"][0]["text"] == lesson.text
    with journal.transaction(write=True) as db:
        owner_participant_memory(db, workspace, space).change(
            "withdraw", operation="withdraw", lesson=lesson.id, expected_revision=1,
        )
        with pytest.raises(ValueError, match="changed before dispatch"):
            second.permit(db, member, call)
    assert not second.snapshot().memory_admissions
    second.finish(member, call, {"status": "failed"})
    new = second.start(member, "What is required for rollbacks?")
    assert new["memory_selection"] == []
    private = second.finish(member, new, {"status": "returned", "response": "Private reply."})
    with pytest.raises(ValueError, match="returned participant reply"):
        prepare_participant_guidance(second, [private["request_id"]], max_replies=2, max_bytes=1000)


@pytest.mark.parametrize("admitted", [False, True], ids=["before-spend", "before-publication"])
def test_shared_lesson_fences_both_dispatch_and_late_publication(tmp_path, admitted):
    pytest.importorskip("semantiscan.memory.persona")
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    persona = {"id": "reviewer", "origin": "catalog", "revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 2, "ttl_seconds": 60, "calls": 3, "question_chars": 100, "response_chars": 160,
              "memory_top_k": 1, "memory_max_bytes": 80}
    host = ConversationParticipants(journal, workspace, "new-session")
    with journal.transaction(write=True) as db:
        space = create_participant_memory(db, workspace, persona)
        memory = owner_participant_memory(db, workspace, space)
        shared = memory.change("teach", operation="teach", text="Review one archived exchange.")
        secret = memory.change("teach", operation="private", text="An unrelated private manual entry.")
    references = [(shared.id, shared.revision)]
    with pytest.raises(ValueError, match="Choose.*memory space"):
        host.invite("reviewer", persona, seat, "budget", "Advice.", limits, shared_lessons=references)
    with pytest.raises(ValueError, match="at most 1 distinct"):
        host.invite("reviewer", persona, seat, "budget", "Advice.", limits, memory_space=space,
                    shared_lessons=[*references, (secret.id, secret.revision)])
    with pytest.raises(ValueError, match="byte allowance"):
        host.invite("reviewer", persona, seat, "budget", "Advice.", {**limits, "memory_max_bytes": 10},
                    memory_space=space, shared_lessons=references)
    member = host.invite("reviewer", persona, seat, "budget", "Advice.", limits,
                         memory_space=space, shared_lessons=references)
    assert member["audience"] == "conversation" and "memory_space" not in member
    first = host.start(member, "What should we verify?")
    assert first["memory_selection"] == [shared.receipt()]
    brief = host._brief(first, member)
    assert secret.text not in brief
    assert json.loads(brief)["shared_owner_taught_lessons"] == [{"id": shared.id, "revision": 1, "text": shared.text}]
    with journal.transaction(write=True) as db:
        if admitted:
            host.permit(db, member, first)
        owner_participant_memory(db, workspace, space).change("withdraw", operation="withdraw", lesson=shared.id,
                                                              expected_revision=1)
        if not admitted:
            with pytest.raises(ValueError, match="changed before dispatch"):
                host.permit(db, member, first)
    result = host.finish(member, first, {"status": "returned", "response": "Use the withdrawn shared lesson."})
    assert result["status"] == ("memory_changed" if admitted else "memory_unconfirmed") and result["text"] is None
    assert result["memory_admitted"] == ([shared.receipt()] if admitted else [])
    with pytest.raises(ValueError, match="changed before dispatch"):
        host.start(member, "What is the current procedure?")
    assert len(host.snapshot().requests) == 1


def test_persona_proposal_uses_only_the_selected_visible_reply_and_owner_space(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    first = ConversationParticipants(journal, workspace, "first")
    other = ConversationParticipants(journal, workspace, "other")
    identity = {"id": "reviewer", "origin": "catalog-a", "revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 2, "ttl_seconds": 60, "calls": 2, "question_chars": 80, "response_chars": 160,
              "memory_top_k": 2, "memory_max_bytes": 200}
    with journal.transaction(write=True) as db:
        space = create_participant_memory(db, workspace, identity)
        wrong_space = create_participant_memory(db, workspace, {**identity, "origin": "catalog-b"})
        different_space = create_participant_memory(db, workspace, identity)
    visible = first.invite("reviewer", identity, seat, "budget", "Advice.", limits)
    hidden = first.invite("private", identity, seat, "budget", "Advice.", limits, memory_space=space)
    source = first.finish(visible, first.start(visible, "Suggest a lesson."),
                          {"status": "returned", "response": "Background\nKeep acceptance receipts.\nOptional detail."})
    private = first.finish(hidden, first.start(hidden, "Suggest a lesson."),
                           {"status": "returned", "response": "Private generated advice."})
    with journal.transaction(write=True) as db:
        for host, target, reply in ((other, space, source), (first, wrong_space, source)):
            with pytest.raises(ValueError, match="saved reply from this persona"):
                propose_participant_lesson(db, host, target, reply["request_id"], operation="invalid", max_bytes=160)
        with pytest.raises(ValueError, match="same persona memory space"):
            propose_participant_lesson(db, first, different_space, private["request_id"], operation="invalid", max_bytes=160)
        with pytest.raises(ValueError, match="outside the saved reply"):
            propose_participant_lesson(db, first, space, source["request_id"], operation="invalid", lines=(4, 4), max_bytes=160)
        staged = propose_participant_lesson(db, first, space, source["request_id"], operation="valid", lines=(2, 2), max_bytes=160)
        assert staged.text == "Keep acceptance receipts.\n"
        assert staged.source.reply_sha256 == contract_digest(source)
        assert owner_participant_memory(db, workspace, space).rank("acceptance receipts", limit=2, max_bytes=160) == []


def test_lesson_extraction_commits_with_the_reply_and_fences_an_invitation_revoked_in_flight(tmp_path):
    producer = pytest.importorskip("semantiscan.memory.persona")
    if not hasattr(producer.PersonaProposalSource, "artifact"):
        pytest.skip("Semantiscan build predates model extraction")
    from wairu.sessions.participant_training import TRAINING_QUESTION

    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    host = ConversationParticipants(journal, workspace, "owner")
    identity = {"id": "reviewer", "origin": "catalog", "revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 2, "ttl_seconds": 60, "calls": 2, "question_chars": 180, "response_chars": 200,
              "memory_lesson_max_bytes": 200}
    with journal.transaction(write=True) as db:
        space = create_participant_memory(db, workspace, identity)
    ordinary = host.invite("ordinary", identity, seat, "budget", "Advice.", limits)
    member = host.invite("reader", identity, seat, "budget", "Advice.", limits, memory_space=space)
    excerpt = "The gate is a vérified dry run."
    payload = excerpt.encode()
    artifact = producer.PersonaGitSource("guide.md", "a" * 40, "b" * 40, 1, 1, 0, len(payload), sha256(payload).hexdigest())
    training = {"space": space, "operation": "e" * 32, "source": artifact.record(), "excerpt": excerpt, "lesson_bytes": 150}
    with pytest.raises(ValueError, match="private invitation"):
        host.start(ordinary, TRAINING_QUESTION, training=training)
    call = host.start(member, TRAINING_QUESTION, training=training)
    with pytest.raises(ValueError, match="unsettled"):
        host.start(member, TRAINING_QUESTION, training=training)

    record = {"status": "returned", "response": json.dumps({"lesson": "Verify the dry run.", "quote": "vérified dry run"})}
    with journal.transaction(write=True) as db:
        host.permit(db, member, call)
        db.execute("""CREATE TRIGGER fail_training_commit BEFORE INSERT ON events
            WHEN NEW.kind='participant.replied' BEGIN SELECT RAISE(ABORT,'injected reply failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected reply failure"):
        host.finish(member, call, record)
    assert host.snapshot().outcomes == {}
    with journal.transaction(write=True) as db:
        assert owner_participant_memory(db, workspace, space).current() == []
        db.execute("DROP TRIGGER fail_training_commit")
    reply = host.finish(member, call, record)
    with journal.transaction() as db:
        [pending] = owner_participant_memory(db, workspace, space).current()
        assert pending.receipt() == reply["lesson_proposal"]
        assert pending.source.reply_sha256 == contract_digest({k: v for k, v in reply.items() if k != "lesson_proposal"})
        assert payload[pending.source.quote_start:pending.source.quote_end].decode() == "vérified dry run"

    other_call = host.start(member, TRAINING_QUESTION, training={**training, "operation": "f" * 32})
    host.leave("reader")
    late = host.finish(member, other_call, record)
    assert late["status"] == "invitation_closed" and "lesson_proposal" not in late
    with journal.transaction() as db:
        assert owner_participant_memory(db, workspace, space).current() == [pending]


@pytest.mark.parametrize("audience", ["owner", "conversation"])
def test_memory_proposal_uses_the_original_invitation_and_admitted_lessons(tmp_path, audience):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    host = ConversationParticipants(journal, workspace, "trial")
    identity = {"id": "reviewer", "origin": "catalog", "revision": 1}
    seat = Seat.from_spec("reviewer=fixture:model")
    limits = {"max_members": 2, "ttl_seconds": 60, "calls": 2, "question_chars": 80, "response_chars": 160,
              "memory_top_k": 2, "memory_max_bytes": 200}
    with journal.transaction(write=True) as db:
        space = create_participant_memory(db, workspace, identity)
        other = create_participant_memory(db, workspace, identity)
        memory = owner_participant_memory(db, workspace, space)
        original = memory.change("teach", operation="teach", text="Keep the dry-run receipt.")
    shared = [(original.id, original.revision)] if audience == "conversation" else []
    first = host.invite("reviewer", identity, seat, "budget", "Advice.", limits,
                        memory_space=space, shared_lessons=shared)
    call = host.start(first, "Which dry-run receipt is required?")
    with journal.transaction(write=True) as db:
        host.permit(db, first, call)
    reply = host.finish(first, call, {"status": "returned", "response": "Archive the revised cleanup report."})
    host.leave("reviewer")
    host.invite("reviewer", identity, seat, "budget", "Advice.", limits, memory_space=other)
    with journal.transaction(write=True) as db:
        pending = propose_participant_lesson(db, host, space, reply["request_id"], operation="proposal", max_bytes=180)
        assert pending.source.audience == audience
        assert [pin.record() for pin in pending.source.lesson_pins] == [original.receipt()]
        memory = owner_participant_memory(db, workspace, space)
        memory.change("withdraw", operation="withdraw", lesson=original.id, expected_revision=1)
        with pytest.raises(ValueError, match="changed before dispatch"):
            memory.change("approve", operation="approve", lesson=pending.id, expected_revision=1)
