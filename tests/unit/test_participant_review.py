import pytest

from wairu.sessions.council import Seat
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.participant_review import record_patch_veto, review_decision, valid_veto_decision
from wairu.sessions.participants import ConversationParticipants


@pytest.mark.parametrize("text", [
    '{"decision":"defer","decision":"veto","reason":"Drop the patch."}',
    '{"decision":"allow","reason":"This grants approval."}',
    '{"decision":"veto","reason":"Drop the patch.","extra":true}',
])
def test_review_decision_rejects_ambiguous_or_out_of_scope_answers(text):
    with pytest.raises(ValueError, match="valid review decision"):
        review_decision({"status": "returned", "text": text})
    with pytest.raises(ValueError, match="complete review decision"):
        review_decision({"status": "returned", "truncated": True, "text": '{"decision":"veto","reason":"Stop."}'})


def test_veto_receipt_cannot_approve_or_transfer_to_another_offer():
    offer = {"tool": "patch_files", "diff": "+reviewed patch", "sequence": 4}
    decision = {"approved": False, "denial_reason": "Breaks the old reader.", "participant_veto": {
        "alias": "reader", "review_request": "a" * 32, "membership_id": "b" * 32,
        "reply_sha256": "c" * 64, "offer_sha256": contract_digest(offer),
    }}
    assert valid_veto_decision(offer, decision)
    assert not valid_veto_decision(offer, {**decision, "approved": True})
    assert not valid_veto_decision({**offer, "diff": "+replacement patch"}, decision)


@pytest.mark.parametrize("action", ["reinvite", "resume"])
def test_a_new_generation_cannot_apply_a_revoked_review(tmp_path, action):
    host = ConversationParticipants(SessionJournal(tmp_path / "journal"), str(tmp_path), "owner")
    seat = Seat.from_spec("reader=fixture:model")
    limits = {"max_members": 1, "ttl_seconds": 60, "calls": 1, "question_chars": 100, "response_chars": 100}
    original = host.invite("reader", {"revision": 1}, seat, "budget", "Advice.", limits)
    if action == "resume":
        host.suspend("reader")
        host.resume("reader")
    else:
        host.leave("reader")
        host.invite("reader", {"revision": 2}, seat, "budget", "Advice.", limits)

    with pytest.raises(ValueError, match="has closed"):
        record_patch_veto(host, original, {"veto": True}, "a" * 32, check_persona=lambda: None)
