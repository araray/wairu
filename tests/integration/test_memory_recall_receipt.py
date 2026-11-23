"""Carry one real scoped memory lookup through an ACP turn and reopen its evidence."""

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import EditorClient, _new, _prompt
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.long_term_memory import LongTermMemory
from wairu.sessions.journal import SessionJournal


async def test_recorded_acp_recall_reopens_after_forget_without_retrieval(plan_host, tmp_path):
    service_module = pytest.importorskip("semantiscan.memory.service")
    store_module = pytest.importorskip("semantiscan.metastore.sqlite_store")
    workspace, connect, model, transport, command, env = plan_host
    database = tmp_path / "memories.sqlite"
    store = store_module.SqliteMetaStore(str(database))
    await store.ensure_schema()
    service = service_module.MemoryService(meta_store=store)
    memory = LongTermMemory(service, namespace="review")
    fixture_text = "Memory fact about the SQLite design."
    saved = await memory.store(fixture_text, importance=0.9, session_id="source-session")
    foreign = LongTermMemory(service, namespace="foreign")
    await foreign.store("Foreign scope only.", importance=1)
    config = Path(command[-1])
    base = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(
        config.write_text,
        base + '\n[wairu.memory]\nlong_term=true\nnamespace="review"\nrecall_top_k=1\n'
        '[wairu.memory.metastore]\nbackend="sqlite"\n' + f"sqlite_path={json.dumps(str(database))}\n",
    )
    sent = []

    def reply(body):
        message_text = json.dumps(body["messages"])
        if transport.TITLE in message_text and not body.get("tools"):
            return "Memory fixture"
        sent.append(message_text)
        return "Checked the source memory."

    model.answer = reply
    try:
        async with connect(EditorClient(workspace)) as (connection, _):
            session_id = await _new(connection, workspace)
            result = await _prompt(connection, session_id, "memory_item")
            assert result.stop_reason == "end_turn"
        assert any(fixture_text in messages for messages in sent)
        assert all("Foreign scope only." not in messages for messages in sent)
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        turn, = journal.streams(str(workspace.resolve()), "coding", limit=10)

        async def inspect():
            result = await asyncio.to_thread(subprocess.run, [
                *command, "turn", "show", turn["id"],
            ], cwd=workspace, env=env, capture_output=True, text=True, timeout=20, check=True)
            assert fixture_text not in result.stdout
            return json.loads(result.stdout)["memory_recall"]

        observed = await inspect()
        item, = observed["items"]
        assert item["id"] == saved["id"] and item["source_session"] == "source-session"
        assert observed["placement"]["slot"] in ("system_prompt", "prompt")
        assert observed["namespace"] == "review" and observed["strategy"].startswith("metastore")
        events = await store.get_events(event_type="memory_searched")
        assert len(events) == 1
        assert await memory.forget(saved["id"])
        assert await inspect() == observed
        assert await store.get_events(event_type="memory_searched") == events
    finally:
        await store.close()
