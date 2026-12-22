import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from wairu.sessions import session_forks
from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal


@pytest.mark.asyncio
async def test_repeated_cancellation_keeps_the_reserved_copy_lease(tmp_path, monkeypatch):
    from llmcore.exceptions import SessionNotFoundError
    from llmcore.models import Message

    journal = SessionJournal(tmp_path)
    workspace = "/fixture"
    source = "a" * 32
    entered, finish = asyncio.Event(), asyncio.Event()
    destinations = []

    async def fork(_source, *, destination_id, **options):
        destinations.append(destination_id)
        entered.set()
        await finish.wait()

    async def missing(ident):
        raise SessionNotFoundError(ident)

    async def prefix(*args):
        return [Message(role="assistant", content="Settled test reply")]

    recorded = JournalWriter(journal, workspace, "original", "coding", source)
    await recorded.record("open", "turn.opened", {"parent_session": "original", "llmcore_session_id": "source"})
    await recorded.record("close", "turn.closed", {"response": "Settled test reply", "session_id": "source"})
    turn = SimpleNamespace(id=source, load=lambda: None, interactive=True, closed=True, archived=False,
                           opened={"parent_session": "original", "llmcore_session_id": "source"})
    monkeypatch.setattr(session_forks, "CodingReceipts", lambda *args: turn)
    monkeypatch.setattr(session_forks, "_source_prefix", prefix)
    client = SimpleNamespace(fork_session=fork, get_session=missing, supports_portable_session_imports=True,
                             get_runtime_config=lambda name: {"path": str(tmp_path / "store")})
    task = asyncio.create_task(session_forks.fork_conversation(client, journal, workspace, source))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        [destination] = destinations
        writer = JournalWriter(journal, workspace, destination, session_forks.FORK_CATEGORY, destination)
        with pytest.raises(CoordinatorBusy), writer.claim():
            pytest.fail("A second writer claimed an unfinished session copy")
    finally:
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    assert [row["kind"] for row in journal.replay(workspace, session_forks.FORK_CATEGORY, writer.id)] == ["fork.reserved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("guard_engine", ["lite", "darwin"])
async def test_cold_rewind_launch_uses_its_recorded_spending_guard(tmp_path, monkeypatch, guard_engine):
    from wairu.cli.commands import run
    from wairu.exceptions import ConfigurationError
    from wairu.sessions import journal as journal_module

    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    parent = str(uuid4())
    pool = "review-pool" if guard_engine == "lite" else None
    guard = {"budget": "workspace-budget", "pool": pool}
    if guard_engine == "darwin":
        guard["engine"] = guard_engine
    binding = {"session_id": parent, "rewind_guard": guard}
    writer = JournalWriter(journal, workspace, parent, session_forks.FORK_CATEGORY, parent)
    with writer.claim():
        await writer.record("reserve", "fork.reserved", binding)
        await writer.record("publish", "fork.completed", binding)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(journal_module, "default_journal", lambda: journal)
    session = SimpleNamespace(initialize=AsyncMock(), run=AsyncMock(), cleanup=AsyncMock(),
                              fresh_conversation=None, session_selection=None, startup_route_notice="",
                              startup_credential_missing=False)
    captured = []
    monkeypatch.setattr(run, "REPLSession", lambda **kwargs: captured.append(kwargs) or session)
    options = {"config": None, "provider": None, "model": None, "session_id": parent,
               "enable_tui": False, "early_config": {}}
    for engine in (None, "auto"):
        await run._run_interactive(**options, engine=engine)
        assert captured[-1]["budget"] == "workspace-budget" and captured[-1].get("pool") == pool
        assert captured[-1].get("record_turns", False) is (guard_engine == "lite")
        assert captured[-1]["engine"] == guard_engine
    with pytest.raises(ConfigurationError, match="recorded budget"):
        await run._run_interactive(**options, budget="another-budget")
    with pytest.raises(ConfigurationError, match="uses its recorded budget"):
        await run._run_interactive(**{**options, "provider": "deepseek"}, resume_route_override=True)
    if pool is not None:
        with pytest.raises(ConfigurationError, match="without route overrides"):
            await run._run_interactive(**{**options, "provider": "deepseek"})
    assert len(captured) == 2
