"""Private Council admission and delivery through the native tool source."""

import asyncio
import hashlib
from dataclasses import FrozenInstanceError, replace
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest
from llmcore.routing.reservations import SpendQuote

from wairu.plugins.council_consult import (
    COUNCIL_CONSULT_TOOL,
    CouncilConsultAdmission,
    LocalCouncilConsult,
)
from wairu.plugins.rune_catalog import RuneCatalog
from wairu.plugins.sources import ToolSource
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn, decide_interactive_approval
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.private_council import (
    CouncilDeliveryRevoked, admission_from_scope, admit_owner_resume, council_effect, require_parent_effect,
    unopened_private_council,
)
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tool_dispatch import ToolDispatcher, _tool_policy_digest, tool_argument_schema
from wairu.sessions.turn_cancellation import queue_cancel


REQUEST = {"question": "Choose a storage format", "options": ["SQLite", "JSON"]}


@pytest.fixture
def admission():
    return CouncilConsultAdmission(
        session_id="owner-session", preset_sha256="a" * 64, roster_sha256="b" * 64,
        budget_id="owner-budget", max_calls=2, expires_at=10,
    )


def source_for(admission, consult, *, clock=lambda: 5, session_id="owner-session"):
    return LocalCouncilConsult(session_id=session_id, admission=admission, consult=consult, clock=clock)


def decision(options):
    return {
        "council_id": "a" * 32,
        "recommendation": options[0],
        "votes": {**dict.fromkeys(options, 0), options[0]: 1, "outside admission": 500},
        "question": "Private brief",
        "review_evidence": {"private": "context"},
        "rounds": [{"private": "prior round"}],
        "preset": {"provider": "private-route"},
        "seats": [{
            "seat": "Reviewer",
            "response": "Unfiltered response",
            "ballot": {
                "choice": options[0],
                "rationale": "Recovers well after interrupted writes.",
                "strongest_objection": "Reduce coupling.",
                "verification": "Run crash recovery.",
                "hidden": "Private ballot detail",
            },
        }],
    }


async def unexpected_call(*_):
    pytest.fail("Admission was bypassed.")


def test_restored_headless_grant_keeps_its_original_expiry_and_used_requests(admission):
    source = LocalCouncilConsult(
        session_id=admission.session_id, admission=admission, consult=unexpected_call,
        recorded_consult=unexpected_call, clock=lambda: 5,
    )
    scope = source.recorded_scope()
    original = {**REQUEST, "question": "  Choose a storage format  "}
    remaining = {**REQUEST, "question": "How should we verify the change?"}
    deadline = monotonic() + 60
    reopened = LocalCouncilConsult.resume_recorded(scope, deadline, [original], unexpected_call)
    assert reopened.recorded_scope() == scope and reopened.remaining_calls == 1
    assert reopened.admission.expires_at == deadline
    assert reopened.review_arguments(remaining)["budget"] == admission.budget_id
    with pytest.raises(ValueError, match="already used"):
        reopened.review_arguments({**REQUEST, "options": list(reversed(REQUEST["options"]))})
    with pytest.raises(ValueError, match="exceed"):
        LocalCouncilConsult.resume_recorded(scope, deadline, [original, REQUEST], unexpected_call)

    expired = LocalCouncilConsult.resume_recorded(scope, monotonic() - 1, [original], unexpected_call)
    assert expired.recorded_scope() is None and expired.remaining_calls == 0
    with pytest.raises(ValueError, match="No live Council"):
        expired.review_arguments(remaining)


@pytest.mark.parametrize("approved", [True, False])
async def test_interactive_recovery_stages_only_the_exact_reviewed_council(admission, tmp_path, approved):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    launch = {"preset": {"sha256": admission.preset_sha256}, "seat_seconds": 60, "generation_policy": {}}
    source = LocalCouncilConsult(session_id=admission.session_id, admission=admission, consult=unexpected_call,
                                 recorded_consult=unexpected_call, clock=lambda: 5, recorded_launch=launch)
    scope = source.recorded_scope()
    turn = CodingReceipts(journal, workspace, parent=admission.session_id)
    await turn.open_interactive(llmcore_session_id=admission.session_id, private_council_scope=scope)
    call = {"name": COUNCIL_CONSULT_TOOL, "id": "reviewed", "arguments": REQUEST}
    await turn.add("attempt.settled", "0", step=0, calls=[call])
    assert turn.private_council_approval_cursor(0, call) is None
    request, _ = await turn._offer_approval(call, 0, None, review_arguments=source.review_arguments(REQUEST))
    allowed = decide_interactive_approval(journal, workspace, turn.id, turn.parent, request["request_id"],
                                         turn.tail, approved)
    turn.load()
    assert turn.private_council_approval_cursor(0, call) == (allowed["sequence"] if approved else None)
    assert turn.private_council_approval_cursor(0, {**call, "arguments": {**REQUEST, "question": "Another question"}}) is None
    if not approved:
        return

    catalog = LocalCouncilConsult.recovery_catalog(scope)
    dispatcher = ToolDispatcher(None, admission.session_id, sources=[catalog])
    effect = council_effect(turn, 0, call)
    turn.requests[turn.call_key(0, call["id"])]["review_arguments"]["budget"] = "another-budget"
    with pytest.raises(UnsettledTurn, match="saved private Council review changed"):
        await dispatcher._recorded_call(
            turn, 0, call, dispatcher.list_tool_entries(), None, advertised_names={COUNCIL_CONSULT_TOOL},
            tools_executed=[], pending_approvals=[],
        )
    assert not turn.effects and not journal.streams(workspace, "council")
    turn.load()
    with pytest.raises(UnsettledTurn, match=effect["child"]):
        await dispatcher._recorded_call(
            turn, 0, call, dispatcher.list_tool_entries(), None, advertised_names={COUNCIL_CONSULT_TOOL},
            tools_executed=[], pending_approvals=[],
        )
    turn.load()
    [projected] = turn.status()["calls"]
    assert projected["private_council"] == effect["child"]
    assert projected["private_council_approval_at"] == allowed["sequence"]
    assert not journal.streams(workspace, "council")
    pending = unopened_private_council(journal, workspace, turn.parent, effect["child"])
    assert pending.question == REQUEST["question"] and pending.admission.budget_id == admission.budget_id


@pytest.mark.parametrize("voter_role", [False, True], ids=["legacy", "frozen-voter"])
async def test_unopened_council_resume_checks_ownership_and_refuses_prior_spending(admission, tmp_path, voter_role):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    ledger = BudgetLedger(journal, workspace)
    budget = ledger.create(10_000, 10)
    admission = replace(admission, automatic=True, budget_id=budget)
    preset = {"sha256": admission.preset_sha256, "name": "release"}
    launch = {"preset": preset, "seat_seconds": 60, "generation_policy": {"context_preflight": True}}
    if voter_role:
        system, instructions = "Evaluate the proposal.", "Verify the rollback."
        roles = {"reviewer": {"id": "review/rollback", "sha256": "c" * 64, "instructions": instructions,
                              "system_sha256": hashlib.sha256(f"{system}\n\n{instructions}".encode()).hexdigest()}}
        preset["roles"] = {"reviewer": "review/rollback"}
        launch["voter_prompt"] = {"base": system, "roles": roles}
    source = LocalCouncilConsult(session_id=admission.session_id, admission=admission, consult=unexpected_call,
                                recorded_consult=unexpected_call, clock=lambda: 5, recorded_launch=launch)
    parent = CodingReceipts(journal, workspace, parent=admission.session_id)
    scope = source.recorded_scope()
    if voter_role:
        altered_prompt = {**launch["voter_prompt"], "base": "Change the scope of review."}
        with pytest.raises(ValueError, match="instructions differ from their role"):
            admission_from_scope({**scope, "launch": {**launch, "voter_prompt": altered_prompt}})
    await parent.open_interactive(llmcore_session_id=admission.session_id, private_council_scope=scope)
    call = {"name": COUNCIL_CONSULT_TOOL, "id": "approved", "arguments": REQUEST}
    await parent.add("attempt.settled", "0", step=0, calls=[call])
    effect = council_effect(parent, 0, call)
    assert unopened_private_council(journal, workspace, admission.session_id, effect["child"]) is None
    await parent.add_call("effect.started", 0, call["id"], call_id=call["id"], proof={"private_council": effect})
    assert unopened_private_council(journal, workspace, "somebody-else", effect["child"]) is None
    pending = unopened_private_council(journal, workspace, admission.session_id, effect["child"])
    assert pending.call.resumed_parent_at == parent.tail and pending.launch == launch
    assert pending.question == REQUEST["question"] and pending.options == tuple(REQUEST["options"])
    child = JournalWriter(journal, workspace, f"session/{parent.parent}", "council", effect["child"])
    opening = {"preset": preset, "roster_preview": {"sha256": admission.roster_sha256}}
    assert pending.call.voter_prompt(child) == launch.get("voter_prompt")
    with journal.transaction() as db:
        for changed in ({**opening, "preset": {"sha256": "f" * 64}},
                        {**opening, "roster_preview": {"sha256": "f" * 64}}):
            with pytest.raises(ValueError, match="preset or roster differs"):
                pending.call.require_opening(db, child, budget, opening=changed)
        if voter_role:
            opening.update(voter_system=system, voter_roles=roles)
            for changed in ({**opening, "voter_system": "Change the scope of review."}, {**opening, "voter_roles": {}}):
                with pytest.raises(ValueError, match="instructions differ from its parent grant"):
                    pending.call.require_opening(db, child, budget, opening=changed)
    quote = SpendQuote("fixture", "text", "price", 10, 5, 2, 3, "direct")
    ledger.reserve(budget, "council/unrelated/round/1/seat/reviewer", "unrelated", quote, dispatch=True)
    with journal.transaction() as db:
        pending.call.require_opening(db, child, budget, opening=opening)
    ledger.reserve(budget, f"council/{child.id}/round/1/seat/reviewer", "original", quote, dispatch=True)
    with pytest.raises(ValueError, match="already has spending receipts"):
        await child.record("open", "council.opened", opening,
                           before_insert=lambda db: pending.call.require_opening(db, child, budget, opening=opening))
    assert not journal.streams(workspace, "council")
    assert [row["id"] for row in ledger.status(budget, attempts=True)["attempts"]] == ["unrelated", "original"]


@pytest.mark.parametrize("delivery", ["authorized", "withheld"])
async def test_replays_only_the_bound_private_council_delivery(admission, tmp_path, delivery):
    admission = replace(admission, automatic=True)
    source = LocalCouncilConsult(session_id=admission.session_id, admission=admission, consult=unexpected_call,
                                recorded_consult=unexpected_call, clock=lambda: 5)
    scope = source.recorded_scope()
    replay = LocalCouncilConsult.recovery_catalog(scope)
    assert _tool_policy_digest(source.get_tool_definitions()[0]) == _tool_policy_digest(replay.get_tool_definitions()[0])
    assert not replay.remaining_calls
    with pytest.raises(ValueError, match="No live Council"):
        replay.review_arguments(REQUEST)
    with pytest.raises(LookupError, match="No live Council"):
        await replay.execute(COUNCIL_CONSULT_TOOL, REQUEST)

    step = 0
    call = {"name": COUNCIL_CONSULT_TOOL, "id": "original", "arguments": REQUEST}
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    parent = CodingReceipts(journal, workspace, parent=admission.session_id)
    await parent.open_interactive(llmcore_session_id=admission.session_id, private_council_scope=scope)
    await parent.add("attempt.settled", "0", step=step, calls=[call])
    effect = council_effect(parent, step, call)
    await parent.add_call("effect.started", step, call["id"], call_id=call["id"], proof={"private_council": effect})
    turn = CodingReceipts(journal, workspace, parent.id)
    turn.load()
    assert turn.status()["calls"][0]["private_council"] == effect["child"]
    runner = ToolDispatcher(None, admission.session_id)
    with pytest.raises(UnsettledTurn, match=effect["child"]):
        await runner._recorded_private_council_call(turn, step, call, effect)

    child = JournalWriter(journal, workspace, f"session/{parent.parent}", "council", effect["child"])
    opening = {
        "private_council": effect, **REQUEST, "budget_id": admission.budget_id,
        "preset": {"sha256": admission.preset_sha256}, "roster_preview": {"sha256": admission.roster_sha256},
    }
    await child.record("open", "council.opened", opening,
                       before_insert=lambda db: require_parent_effect(db, workspace, effect))
    assert unopened_private_council(journal, workspace, admission.session_id, child.id) is None
    with pytest.raises(UnsettledTurn, match=effect["child"]):
        await runner._recorded_private_council_call(turn, step, call, effect)

    saved = SimpleNamespace(opened=opening, events=[{"seq": child.tail}], active_question=lambda: opening["question"])
    wrong_owner = JournalWriter(journal, workspace, "session/someone-else", "council", child.id)
    with pytest.raises(ValueError, match="original conversation"):
        admit_owner_resume(wrong_owner, saved)
    changed = SimpleNamespace(**{**vars(saved), "active_question": lambda: "A different question"})
    with pytest.raises(ValueError, match="original question"):
        admit_owner_resume(child, changed)
    grant = admit_owner_resume(child, saved)
    assert grant.resumed_from == child.tail
    if delivery == "withheld":
        queue_cancel(journal, workspace, turn.id, uuid4().hex, turn.tail)
        with pytest.raises(CouncilDeliveryRevoked):
            admit_owner_resume(child, saved)
    await grant.seal(child, {**decision(REQUEST["options"]), "council_id": child.id})
    source.revoke()
    result = await runner._recorded_private_council_call(turn, step, call, effect)
    assert result["success"] is (delivery == "authorized")
    if delivery == "authorized":
        evidence = result["result"]
        assert evidence["council_id"] == child.id and evidence["recommendation"] == "SQLite"
        assert set(evidence) == {"council_id", "recommendation", "votes", "role_findings"}
    else:
        assert result["result"] is None
    with pytest.raises(UnsettledTurn, match="Could not verify"):
        await runner._recorded_private_council_call(turn, step, call, {**effect, "child": "a" * 32})


def test_advertises_dispatcher_schema_and_requires_approval_by_default(admission):
    source = source_for(admission, unexpected_call)
    assert isinstance(source, ToolSource)
    definition, = source.get_tool_definitions()
    assert definition.name == COUNCIL_CONSULT_TOOL
    assert definition.requires_approval
    assert not definition.idempotent
    schema = tool_argument_schema(definition)
    assert set(schema["required"]) == set(schema["properties"]) == {"question", "options"}
    assert schema["additionalProperties"] is False
    assert schema["properties"]["question"]["maxLength"] == admission.question_chars
    options = schema["properties"]["options"]
    assert (options["minItems"], options["maxItems"], options["uniqueItems"]) == (2, admission.max_options, True)
    assert options["items"]["maxLength"] == admission.option_chars

    owner_automatic = source_for(replace(admission, automatic=True), unexpected_call)
    assert not owner_automatic.get_tool_definitions()[0].requires_approval
    with pytest.raises(FrozenInstanceError):
        admission.automatic = True


async def test_dispatcher_keeps_council_approval_local_and_pins_each_activation(admission):
    calls = []
    approvals = []

    async def consult(grant, question, options):
        calls.append((grant, question, options))
        return decision(options)

    async def approve(definition, arguments, context):
        assert definition.requires_approval and arguments == REQUEST
        assert context.review_arguments == {**REQUEST, "budget": admission.budget_id, "roster": admission.roster_sha256}
        approvals.append(context)
        return len(approvals) == 2

    source = source_for(admission, consult)
    catalog = RuneCatalog(None, register_runes=False, tool_policy={
        COUNCIL_CONSULT_TOOL: {"requires_approval": False},
    })
    dispatcher = ToolDispatcher(None, "owner-session", sources=[source], rune_catalog=catalog, approval_callback=approve)
    [(definition, _)] = entries = dispatcher.list_tool_entries()
    [(other, _)] = dispatcher.list_tool_entries()
    [row], omissions = dispatcher.inspect_tool_catalog()
    assert definition.requires_approval and row["approval"] == "ask"
    assert catalog.entries == {} and omissions == []
    assert dispatcher._aggregate_tools(local_only=True) == []
    assert _tool_policy_digest(definition) == _tool_policy_digest(other)
    replacement = source_for(admission, consult).get_tool_definitions()[0]
    assert _tool_policy_digest(definition) != _tool_policy_digest(replacement)

    for call_id in ("declined", "approved"):
        [result] = await dispatcher._execute_tool_round(
            [{"name": COUNCIL_CONSULT_TOOL, "id": call_id, "arguments": REQUEST}],
            entries, tools_executed=[], pending_approvals=[],
        )
        assert result["success"] is (call_id == "approved")
    assert calls == [(admission, REQUEST["question"], tuple(REQUEST["options"]))]

    source.revoke()
    dispatcher.remove_source(source)
    assert dispatcher.list_tool_entries() == []


async def test_requires_current_owner_session_and_live_unrevoked_admission(admission):
    revoked = source_for(admission, unexpected_call)
    revoked.revoke()
    for source in (
        source_for(None, unexpected_call),
        source_for(admission, unexpected_call, session_id="other-session"),
        source_for(admission, unexpected_call, clock=lambda: admission.expires_at),
        revoked,
    ):
        assert source.get_tool_definitions() == []
        assert source.remaining_calls == 0
        with pytest.raises(LookupError):
            await source.execute(COUNCIL_CONSULT_TOOL, REQUEST)


@pytest.mark.parametrize("arguments", [
    {**REQUEST, "endpoint": "external"},
    {**REQUEST, "preset": "other"},
    {**REQUEST, "budget_id": "other"},
    {**REQUEST, "session_id": "other"},
    {**REQUEST, "evidence": ["hidden transcript"]},
    {"question": "pick"},
    {**REQUEST, "question": " "},
    {**REQUEST, "question": "q" * 65},
    {**REQUEST, "question": "password=tokenvalue"},
    {**REQUEST, "options": ["SQLite", " SQLite "]},
    {**REQUEST, "options": ["one"]},
    {**REQUEST, "options": ["one", "two", "three"]},
    {**REQUEST, "options": ["SQLite", "x" * 17]},
    {**REQUEST, "options": ["SQLite", 9]},
])
async def test_rejects_oversized_or_out_of_scope_requests_without_launch(admission, arguments):
    limits = replace(admission, question_chars=64, max_options=2, option_chars=16)
    source = source_for(limits, unexpected_call)
    with pytest.raises(ValueError):
        await source.execute(COUNCIL_CONSULT_TOOL, arguments)
    assert source.remaining_calls == admission.max_calls


async def test_consults_with_pinned_admission_and_delivers_only_bounded_findings(admission):
    admission = replace(admission, max_findings=1, finding_chars=24)
    recorded = []

    async def consult(grant, question, options):
        recorded.append((grant, question, options))
        report = decision(options)
        report["seats"].append({"seat": "Another reviewer", "ballot": {"choice": "SQLite"}})
        report["seats"][0]["ballot"]["verification"] = "token=should_be_removed"
        return report

    source = source_for(admission, consult)
    result = await source.execute(COUNCIL_CONSULT_TOOL, {
        "question": " Choose a storage format\nEvidence: interrupted writes. ",
        "options": [" SQLite ", "JSON"],
    })
    assert recorded == [(admission, "Choose a storage format\nEvidence: interrupted writes.", ("SQLite", "JSON"))]
    assert result == {
        "council_id": "a" * 32,
        "recommendation": "SQLite",
        "votes": {"SQLite": 1, "JSON": 0},
        "role_findings": [{
            "seat": "Reviewer",
            "choice": "SQLite",
            "rationale": "Recovers well after inte",
            "strongest_objection": "Reduce coupling.",
            "verification": "token=[REDACTED]",
        }],
    }
    assert source.remaining_calls == 1


async def test_holds_one_launch_at_a_time_and_does_not_repeat_a_started_request(admission):
    entered = asyncio.Event()
    release = asyncio.Event()
    launched = []

    async def consult(_grant, question, options):
        launched.append(question)
        entered.set()
        await release.wait()
        return decision(options)

    source = source_for(admission, consult)
    task = asyncio.create_task(source.execute(COUNCIL_CONSULT_TOOL, REQUEST))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert source.get_tool_definitions() == []
        with pytest.raises(RuntimeError, match="already in progress"):
            await source.execute(COUNCIL_CONSULT_TOOL, {**REQUEST, "question": "Another decision"})
    finally:
        release.set()
        await task
    with pytest.raises(RuntimeError, match="already started"):
        await source.execute(COUNCIL_CONSULT_TOOL, {**REQUEST, "options": REQUEST["options"][::-1]})
    await source.execute(COUNCIL_CONSULT_TOOL, {**REQUEST, "question": "Another decision"})
    assert launched == [REQUEST["question"], "Another decision"]
    assert source.remaining_calls == 0
    assert source.get_tool_definitions() == []


async def test_ambiguous_failure_consumes_call_and_is_not_retried(admission):
    launched = []

    async def consult(_grant, question, _options):
        launched.append(question)
        raise TimeoutError

    source = source_for(admission, consult)
    with pytest.raises(TimeoutError):
        await source.execute(COUNCIL_CONSULT_TOOL, REQUEST)
    with pytest.raises(RuntimeError, match="already started"):
        await source.execute(COUNCIL_CONSULT_TOOL, REQUEST)
    assert launched == [REQUEST["question"]]
    assert source.remaining_calls == 1


@pytest.mark.parametrize("revoke", [True, False])
async def test_closed_admission_withholds_unpublished_findings(admission, revoke):
    now = 5

    async def consult(_grant, _question, options):
        nonlocal now
        if revoke:
            source.revoke()
        else:
            now = admission.expires_at
        return decision(options)

    source = source_for(admission, consult, clock=lambda: now)
    with pytest.raises(LookupError, match="admission closed"):
        await source.execute(COUNCIL_CONSULT_TOOL, REQUEST)
    assert source.get_tool_definitions() == []
