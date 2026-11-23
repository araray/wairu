import asyncio
from types import SimpleNamespace

import pytest

from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal
from wairu.sessions import session_forks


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
