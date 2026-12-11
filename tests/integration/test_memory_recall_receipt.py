"""Carry one real scoped memory lookup through an ACP turn and reopen its evidence."""

import asyncio
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.integration.test_acp_recorded import EditorClient, _new, _prompt
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.long_term_memory import LongTermMemory, LongTermMemoryConfig
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("recorded", [False, True], ids=["plain", "recorded"])
async def test_installed_headless_lite_delivers_scoped_recall_to_deepseek(plan_host, tmp_path, recorded):
    service_module = pytest.importorskip("semantiscan.memory.service")
    store_module = pytest.importorskip("semantiscan.metastore.sqlite_store")
    workspace, _, model, transport, command, env = plan_host
    database = tmp_path / "headless-memories.sqlite"
    store = store_module.SqliteMetaStore(str(database))
    await store.ensure_schema()
    service = service_module.MemoryService(meta_store=store)
    settings = {"scope": "project", "owner": "team", "purpose": "review"}
    memory = LongTermMemory(service, scope=LongTermMemoryConfig.from_section(settings).resolved_scope(workspace))
    text = "SQLite design uses the project review decision."
    query = "Explain our SQLite design."
    try:
        saved = await memory.store(text, importance=1)
        await LongTermMemory(service, namespace=memory.namespace).store("Foreign SQLite design.", importance=1)
        with Path(command[-1]).open("a") as config:
            config.write('\n[wairu.memory]\nlong_term=true\nscope="project"\nowner="team"\npurpose="review"\n'
                         'recall_top_k=1\n[wairu.memory.metastore]\nbackend="sqlite"\n'
                         f"sqlite_path={json.dumps(str(database))}\n")
        from semantiscan.memory import factory

        if recorded and hasattr(factory, "preview_sqlite_memory"):
            from wairu.long_term_memory import preview_local_memory

            config = LongTermMemoryConfig.from_section(
                {**settings, "long_term": True, "metastore": {"sqlite_path": str(database)}},
            ).bind_project(workspace)
            vector = SimpleNamespace(get_runtime_config=lambda section: {"type": "chromadb"})
            fallback = await preview_local_memory(vector, config, query)
            assert fallback.report("system_prompt") == {
                "basis": "sqlite_lexical_fallback", "selected_items": 1, "placement": None,
            }
            assert not fallback.block
            preview = await asyncio.to_thread(
                subprocess.run, [*command, "--output-format", "json", "--record-turn", "--preview-context",
                                 "--context-text", "-p", query], cwd=workspace, env=env, capture_output=True,
                text=True, timeout=30, check=True,
            )
            preview_report = json.loads(preview.stdout)
            assert preview_report["memory_recall_preview"] == {
                "basis": "sqlite_lexical", "selected_items": 1, "placement": "system_prompt",
            }
            assert not model.requests and not await store.get_events(event_type="memory_searched")
            assert text in "\n".join(preview_report["context"]["message_excerpts"])
        model.answer = lambda body: "Checked the project decision."
        flags = ["--provider", "deepseek", "--model", transport.MODEL, "--output-format", "jsonl"]
        if recorded:
            flags.extend(("--trace-draft", "--trace-file", str(workspace / "recall.jsonl")))
        result = await asyncio.to_thread(
            subprocess.run, [*command, *flags, "-p", query], cwd=workspace, env=env, capture_output=True, text=True,
            timeout=30, check=True,
        )
        [request] = model.requests
        messages = request["body"]["messages"]
        assert messages[-1]["content"] == query
        assert text in messages[0]["content"] and messages[0]["role"] == "system"
        assert "Foreign SQLite design" not in json.dumps(messages)
        assert text not in result.stdout
        assert len(await store.get_events(event_type="memory_searched")) == 1
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        reports = [frame for frame in frames if frame["type"] == "context.memory_recall"]
        if recorded:
            from wairu.sessions.trace import inspect_trace
            from wairu.sessions.trace_context import context_progression
            from wairu.sessions.trace_timeline import inspect_timeline

            [recall] = reports
            assert recall["status"] == "prepared" and recall["selected_items"] == 1 and recall["retrieval_time_ms"] >= 0
            assert saved["id"] not in result.stdout
            assert recall["seq"] < next(frame["seq"] for frame in frames if frame["type"] == "model.started")
            journal = SessionJournal(workspace / ".local/share/wairu/journal")
            capture = workspace / "recall.jsonl"
            evidence = inspect_trace(capture, include_context=True)
            assert evidence["draft_context_tracked"]
            [attempt] = context_progression(evidence)["attempts"]
            comparison = attempt["draft_context"]
            assert comparison["status"] == "compared"
            if hasattr(factory, "preview_sqlite_memory"):
                assert comparison["counts"]["messages"]["draft"] == comparison["counts"]["messages"]["observed"]
                assert "changed" not in comparison["block_changes"]["messages"]
            timeline = inspect_timeline([capture], journal=journal, workspace=str(workspace))
            [prompt] = [event for event in timeline["events"] if event["kind"] == "prompt.headless_admitted"]
            assert prompt["sequence"] == recall["at"] and prompt["memory_recall"]["selected_items"] == 1
            assert text not in capture.read_text() and text not in json.dumps(timeline)
            opened = await asyncio.to_thread(
                subprocess.run, [*command, "--output-format", "jsonl", "--resume-turn", recall["turn_id"]],
                cwd=workspace, env=env, capture_output=True, text=True, timeout=30, check=True,
            )
            replay = [json.loads(line) for line in opened.stdout.splitlines()]
            [restored] = [frame for frame in replay if frame["type"] == "context.memory_recall"]
            assert restored["replayed"] is True
            assert all(restored[key] == recall[key] for key in ("at", "status", "selected_items", "retrieval_time_ms"))
            assert len(model.requests) == 1 and len(await store.get_events(event_type="memory_searched")) == 1
        else:
            assert not reports
    finally:
        await store.close()


async def test_recorded_acp_recall_reopens_after_forget_without_retrieval(plan_host, tmp_path):
    service_module = pytest.importorskip("semantiscan.memory.service")
    store_module = pytest.importorskip("semantiscan.metastore.sqlite_store")
    from semantiscan.memory import factory

    workspace, connect, model, transport, command, env = plan_host
    database = tmp_path / "memories.sqlite"
    store = store_module.SqliteMetaStore(str(database))
    await store.ensure_schema()
    service = service_module.MemoryService(meta_store=store)
    settings = {"scope": "project", "owner": "team", "purpose": "review"}
    memory = LongTermMemory(service, scope=LongTermMemoryConfig.from_section(settings).resolved_scope(workspace))
    fixture_text = "Memory fact about the SQLite design. Quartz calibration requires an aligned probe."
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
        preview_supported = hasattr(factory, "preview_sqlite_memory")
        if os.name == "posix" and importlib.util.find_spec("avui") is not None:
            from replacement_interactive import Peer

            terminal_command = [
                *command, "run", "--engine", "lite", "--record-turns", "--session", "memory-terminal",
                "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL,
            ]
            loop = asyncio.get_running_loop()
            revised = fixture_text.replace("requires", "now uses")

            def explain_in_avui():
                with Peer(
                    terminal_command, {**env, "TERM": "xterm-256color"}, workspace, 55,
                    tmp_path / "memory-preview.log",
                ) as terminal:
                    terminal.terminal(b"Enter sends")
                    terminal.send(b"/memory scope\r")
                    terminal.terminal(b"Project memory")
                    terminal.terminal(b"purpose review")
                    if preview_supported:
                        before = len(sent)
                        terminal.send(b"/context --text --track What do we know about quartz calibration and the aligned probe?\r")
                        terminal.terminal(b"system instructions estimate")
                        terminal.terminal(b"Quartz calibration requires an aligned probe.")
                        assert len(sent) == before
                        asyncio.run_coroutine_threadsafe(store.put_facts([{
                            "entity_id": saved["id"], "key": "memory.text", "namespace": "memory", "value": revised,
                        }], mode="replace_key"), loop).result(timeout=8)
                        terminal.send(b"What do we know about quartz calibration and the aligned probe?\r")
                        terminal.terminal(b"Checked the source memory.")
                        terminal.terminal(b"turn 1")
                        assert len(sent) == before + 1
                        system = json.loads(sent[-1])[0]["content"]
                        assert revised in system and fixture_text not in system
                        terminal.send(b"/trace context latest\r")
                        terminal.terminal("Tracked draft → adapter input".encode())
                        terminal.send(b"/context Follow up on quartz calibration and the aligned probe.\r")
                        terminal.terminal(b"draft message estimate")
                        assert len(sent) == before + 1
                    terminal.send(b"/memory explain SQLite design\r")
                    terminal.terminal(b"Memory recall preview")
                    terminal.terminal(b"metastore lexical")
                    terminal.terminal(b"Previewed")
                    terminal.send(f"/memory forget {saved['id']}\r".encode())
                    terminal.terminal(b"Memory excluded from future recall")
                    terminal.terminal(b"MetaStore audit records")
                    if preview_supported:
                        terminal.send(b"/context Quartz calibration aligned probe\r")
                        terminal.terminal(b"SQLite found no scoped matches")
                    terminal.send(b"/quit\r")
                    assert terminal.process.wait(timeout=12) == 0

            await asyncio.to_thread(explain_in_avui)
            if preview_supported:
                from wairu.sessions.trace import inspect_context_progression

                trace, = (journal.path.parent / "traces").glob("*.jsonl")
                opening = inspect_context_progression(trace)["attempts"][0]["draft_context"]
                assert opening["status"] == "compared"
                changes = opening["block_changes"]["messages"]
                assert changes.get("content_changed") or (changes["removed"] and changes["added"])
                assert fixture_text not in trace.read_text() and revised not in trace.read_text()
            after_terminal = await store.get_events(event_type="memory_searched")
            assert len(after_terminal) == len(events) + int(preview_supported)
            assert all(event in after_terminal for event in events)
            events = after_terminal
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
