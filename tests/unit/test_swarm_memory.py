import time

import pytest

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.participant_memory import create_participant_memory, owner_participant_memory
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_control import ensure_stop_table
from wairu.sessions.swarm_memory import member_memory, worker_memory_guidance
from wairu.sessions.swarm_streams import GUARDED_WORKER_TRANSPORT, RecordedWorker


async def test_withdrawal_after_swarm_request_preparation_fences_spending(tmp_path):
    pytest.importorskip("semantiscan.memory.persona")
    from llmcore.routing.reservations import SpendQuote

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    ledger = BudgetLedger(journal, workspace)
    budget = ledger.create(1000, 128)
    persona = {"id": "reviewer", "origin": "owner"}
    marker = "Synthetic deployment lesson"
    with journal.transaction(write=True) as db:
        ensure_stop_table(db)
        space = create_participant_memory(db, workspace, persona)
        taught = owner_participant_memory(db, workspace, space).change("teach", operation="teach", text=marker)

    writer = JournalWriter(journal, workspace, "owner", "swarm")
    opening = {
        "generation": 1, "generation_deadline": time.time() + 60, "items": ["review"],
        "budget_id": budget, "worker_transport": GUARDED_WORKER_TRANSPORT,
        "worker_preset": {"workers": [{"name": "reviewer", "memory": {"space": space}}]},
        "member_profiles": ["reviewer"], "member_roles": ["role-pin"],
        "role_bindings": {"role-pin": {"persona": persona}}, "member_memory": {"1": [taught.receipt()]},
    }
    await writer.record("1:open", "batch.opened", opening)
    await writer.record("1:start-1", "member.started", {"ordinal": 1, "stream_origin": 1})
    memory = member_memory(opening, 1)
    worker = RecordedWorker(journal, workspace, "owner", writer.id, 1, 1, 1, budget, None, owner_memory=memory)
    assert marker in worker_memory_guidance(journal, workspace, memory)
    with journal.transaction(write=True) as db:
        owner_participant_memory(db, workspace, space).change(
            "withdraw", operation="withdraw", lesson=taught.id, expected_revision=1,
        )
    quote = SpendQuote("fixture", "text", "price", 10, 8, 2, 3, "direct")
    guard = ledger.bind(budget, worker.owner(1), check_admission=worker.require_memory_dispatch)
    with pytest.raises(ValueError, match="memory changed before dispatch"):
        await guard.admit("first-attempt", quote)
    assert guard.admissions == 0 and ledger.status(budget, attempts=True)["attempts"] == []
