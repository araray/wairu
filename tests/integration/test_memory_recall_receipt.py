"""Carry one real scoped memory lookup through an ACP turn and reopen its evidence."""

import asyncio
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import EditorClient, _new, _prompt
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.long_term_memory import LongTermMemory, LongTermMemoryConfig
from wairu.sessions.journal import SessionJournal


async def test_recorded_acp_recall_reopens_after_forget_without_retrieval(plan_host, tmp_path):
    service_module = pytest.importorskip("semantiscan.memory.service")
    store_module = pytest.importorskip("semantiscan.metastore.sqlite_store")
    workspace, connect, model, transport, command, env = plan_host
    database = tmp_path / "memories.sqlite"
    store = store_module.SqliteMetaStore(str(database))
    await store.ensure_schema()
    service = service_module.MemoryService(meta_store=store)
    settings = {"scope": "project", "owner": "team", "purpose": "review"}
    memory = LongTermMemory(service, scope=LongTermMemoryConfig.from_section(settings).resolved_scope(workspace))
    fixture_text = "Memory fact about the SQLite design."
    saved = await memory.store(fixture_text, importance=0.9, session_id="source-session")
    foreign = LongTermMemory(service, namespace=memory.namespace)
    await foreign.store("Foreign scope only. SQLite design.", importance=1)
    config = Path(command[-1])
    base = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(
        config.write_text,
        base + '\n[wairu.memory]\nlong_term=true\nscope="project"\nowner="team"\npurpose="review"\nrecall_top_k=1\n'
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
            result = await _prompt(connection, session_id, "What did we decide about SQLite design?")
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
        assert observed["namespace"] == memory.namespace
        assert observed["strategy"] in ("metastore_lexical", "metastore_lexical_fallback")
        assert item["contributions"]["relevance"] > 0
        events = await store.get_events(event_type="memory_searched")
        assert len(events) == 1
        if os.name == "posix" and importlib.util.find_spec("avui") is not None:
            from replacement_interactive import Peer

            terminal_command = [
                *command, "run", "--engine", "lite", "--record-turns", "--session", "memory-terminal",
                "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL,
            ]

            def explain_in_avui():
                with Peer(
                    terminal_command, {**env, "TERM": "xterm-256color"}, workspace, 40,
                    tmp_path / "memory-preview.log",
                ) as terminal:
                    terminal.terminal(b"Enter sends")
                    terminal.send(b"/memory scope\r")
                    terminal.terminal(b"Project memory")
                    terminal.terminal(b"purpose review")
                    terminal.send(b"/memory explain SQLite design\r")
                    terminal.terminal(b"Memory recall preview")
                    terminal.terminal(b"metastore lexical")
                    terminal.terminal(b"Previewed")
                    terminal.send(f"/memory forget {saved['id']}\r".encode())
                    terminal.terminal(b"Memory excluded from future recall")
                    terminal.terminal(b"MetaStore audit records")
                    terminal.send(b"/quit\r")
                    assert terminal.process.wait(timeout=12) == 0

            await asyncio.to_thread(explain_in_avui)
            assert await store.get_events(event_type="memory_searched") == events
            [forget_event] = await store.get_events(event_type="memory_forgotten")
            assert forget_event["payload"]["recall"] == "excluded"
            assert forget_event["payload"]["records"][0]["entity_id"] == saved["id"]
        else:
            assert (await memory.forget_with_receipt(saved["id"]))["recall"] == "excluded"
        assert all(row["id"] != saved["id"] for row in await memory.recent())
        assert await inspect() == observed
        assert await store.get_events(event_type="memory_searched") == events
    finally:
        await store.close()
