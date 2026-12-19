import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.participant_memory import create_participant_memory, owner_participant_memory
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_control import ensure_stop_table
from wairu.sessions.swarm_memory import MEMORY_ABSENCE_NOTICE_VERSION, member_memory, worker_memory_guidance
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
        "memory_absence_notice": MEMORY_ABSENCE_NOTICE_VERSION,
    }
    await writer.record("1:open", "batch.opened", opening)
    await writer.record("1:start-1", "member.started", {"ordinal": 1, "stream_origin": 1})
    memory = member_memory(opening, 1)
    worker = RecordedWorker(
        journal, workspace, "owner", writer.id, 1, 1, 1, budget, None,
        owner_memory=memory, memory_absence_notice=MEMORY_ABSENCE_NOTICE_VERSION,
    )
    with journal.transaction() as db:
        with pytest.raises(ValueError, match="memory availability guidance differs from admission"):
            replace(worker, memory_absence_notice=None).require_memory_dispatch(db)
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


async def test_private_worker_readers_intersect_the_workspace(tmp_path, monkeypatch):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.subagents import SubagentsPlugin

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    allowed = workspace / "src"
    allowed.mkdir()
    homework = tmp_path / "private"
    homework.mkdir()
    log = homework / "teacher.log"
    log.write_text("The synthetic lesson identifies the canary.")
    (allowed / "linked.log").symlink_to(log)
    (allowed / "visible.txt").write_text("The visible release test checks routing.")
    monkeypatch.chdir(workspace)
    files = FilesPlugin({"allowed_dirs": [str(allowed), str(homework)]})
    await files.initialize()
    subagents = SubagentsPlugin()
    await subagents.initialize()
    entries = [(tool, None) for tool in files.get_tools()]
    subagents._parent_dispatcher = SimpleNamespace(list_tool_entries=lambda: entries, tool_allowlist=None)
    scoped, policy = subagents.review_scope(workspace_only=str(workspace))
    assert policy["readers"]["grep"] == [str(allowed)]
    [grep] = [tool.handler for tool, _ in scoped if tool.name == "grep"]
    assert "outside allowed directories" in (await grep(path=str(homework), pattern="synthetic"))["error"]
    assert "outside allowed directories" in (await grep(path=str(allowed / "linked.log"), pattern="synthetic"))["error"]
    inside = await grep(path=str(allowed), pattern="visible")
    assert "visible.txt" in str(inside) and "synthetic" not in str(inside)
