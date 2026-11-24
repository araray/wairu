"""Recover part of an approved editor swarm through the installed ACP server."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _messages,
    _new,
    _prompt,
    acp,
)
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm

_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


def _worker_updates(client):
    return [
        (update.tool_call_id, update.status, worker)
        for _, update in client.updates
        if (worker := (getattr(update, "field_meta", None) or {}).get("wairu.dev/swarmWorker"))
    ]


async def test_editor_recovers_only_unconfirmed_swarm_members(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_BENCHMARKS))
    import replacement as transport
    from replacement_swarm import FINAL, ITEMS, PROMPT
    from replacement_swarm_recovery import PENDING, InterruptedSwarm

    ordinary = "Summarize this session in one line."

    class Model(InterruptedSwarm):
        def answer(self, body):
            if body["messages"][-1]["content"] == ordinary:
                assert "agent_swarm" not in {tool["function"]["name"] for tool in body.get("tools") or ()}
                return "An ordinary turn followed the swarm."
            return super().answer(body)

    class ApprovingEditor(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            assert tool_call.title == "agent_swarm"
            self.patch_ready.set()
            await self.allow.wait()
            return await super().request_permission(session_id, tool_call, options, **kwargs)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    script = Model("wairu", 45)
    with transport.serve(script) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as stream:
            stream.write(f'[wairu]\ndefault_provider="deepseek"\ndefault_model="{transport.MODEL}"\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "acp"]

        def connect(client):
            return acp.spawn_agent_process(client, *command, cwd=workspace, env=env, use_unstable_protocol=True)

        client = ApprovingEditor(workspace)
        async with connect(client) as (connection, process):
            session = await _new(connection, workspace)
            no_swarm = await _prompt(connection, session, "/swarm status")
            assert no_swarm.field_meta["wairu.dev/swarm"]["batches"] == []
            with pytest.raises(acp.RequestError) as unavailable:
                await _prompt(connection, session, "/swarm stop 1")
            assert unavailable.value.code == -32602
            assert not script.requests
            work = asyncio.create_task(_prompt(connection, session, f"/swarm task {PROMPT}"))
            try:
                await asyncio.wait_for(client.patch_ready.wait(), 15)
                assert len(script.requests) == 1
                assert not await asyncio.to_thread(journal.streams, str(workspace), "swarm")
                assert not _worker_updates(client)
                client.allow.set()
                assert await asyncio.to_thread(script.ready.wait, 15)
                [row] = await asyncio.to_thread(journal.streams, str(workspace), "swarm")
                batch = row["id"]
                async with asyncio.timeout(10):
                    while True:
                        before = await asyncio.to_thread(read_swarm, journal, str(workspace), batch)
                        live_workers = {meta["ordinal"]: (call_id, status, meta)
                                        for call_id, status, meta in _worker_updates(client)}
                        if (before["members"][0]["state"] == "completed"
                                and {ordinal: status for ordinal, (_, status, _) in live_workers.items()}
                                == {1: "completed", 2: "in_progress", 3: "in_progress"}):
                            break
                        await asyncio.sleep(0.05)
                assert all(meta["parentToolCallId"] == client.permissions[0].tool_call_id
                           and meta["generation"] == 1 and not meta["dispatchUnconfirmed"]
                           for _, _, meta in live_workers.values())
                observer = EditorClient(workspace)
                async with connect(observer) as (peer, _):
                    await _initialize(peer)
                    await peer.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                    assert _worker_updates(observer) == [live_workers[ordinal] for ordinal in (1, 2, 3)]
                    assert len(script.requests) == 7 and not observer.permissions
                process.kill()
                await process.wait()
            finally:
                client.allow.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        assert len(client.permissions) == 1
        assert [row["state"] for row in before["members"]] == ["completed", "started", "started"]
        script.retry(session, {row["item"]: row["agent_id"] for row in before["members"]})
        cut_count = len(script.requests)
        resumed = EditorClient(workspace)
        async with connect(resumed) as (connection, _):
            await _initialize(connection)
            loaded = await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            replayed = _worker_updates(resumed)
            assert [(meta["ordinal"], status, meta["dispatchUnconfirmed"]) for _, status, meta in replayed] == [
                (1, "completed", False), (2, "pending", True), (3, "pending", True),
            ]
            assert [call_id for call_id, _, _ in replayed] == [live_workers[ordinal][0] for ordinal in (1, 2, 3)]
            other = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            with pytest.raises(acp.RequestError) as foreign:
                await _prompt(connection, other, f"/swarm status {batch}")
            assert foreign.value.code == -32602 and "No verifiable matching swarm" in foreign.value.data["message"]
            inspected = await _prompt(connection, session, f"/swarm status {batch}")
            [snapshot] = inspected.field_meta["wairu.dev/swarm"]["batches"]
            assert loaded.field_meta["wairu.dev/swarm"]["batches"] == [snapshot]
            assert snapshot["generation"] == 1 and [row["dispatch_unconfirmed"] for row in snapshot["members"]] == [
                False, True, True,
            ]
            paused = await _prompt(connection, session, "/resume")
            assert paused.field_meta["wairu.dev/swarm"]["batches"] == [snapshot]
            with pytest.raises(acp.RequestError) as stale:
                await _prompt(connection, session, f"/swarm recover {batch} --generation 2 --retry-unknown")
            assert stale.value.code == -32602 and "swarm is on generation 1" in stale.value.data["message"]
            recovery = f"/swarm recover {batch} --generation 1 --member 2 --member 3"
            refused = await _prompt(connection, session, recovery)
            assert refused.field_meta["wairu.dev/swarm"]["batches"] == [snapshot]
            assert len(script.requests) == cut_count
            recovered = await _prompt(connection, session, f"{recovery} --retry-unknown")
            assert recovered.stop_reason == "end_turn"
            [settled] = recovered.field_meta["wairu.dev/swarm"]["batches"]
            assert settled["batch_id"] == batch and settled["generation"] == 2 and settled["state"] == "completed"
            assert [row["state"] for row in settled["members"]] == ["completed"] * 3
            updates = _worker_updates(resumed)[len(replayed):]
            assert {meta["ordinal"] for _, _, meta in updates} == {2, 3}
            final = {meta["ordinal"]: (call_id, status, meta["generation"]) for call_id, status, meta in updates}
            assert final == {ordinal: (live_workers[ordinal][0], "completed", 2) for ordinal in (2, 3)}
            assert recovered.field_meta["wairu.dev/turnId"] == paused.field_meta["wairu.dev/turnId"]
            await _prompt(connection, session, ordinary)
            historical = await _prompt(connection, session, f"/swarm status {batch}")
            assert historical.field_meta["wairu.dev/swarm"]["batches"] == [settled]

        reopened = EditorClient(workspace)
        async with connect(reopened) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            assert [(call_id, status, meta["generation"]) for call_id, status, meta in _worker_updates(reopened)] == [
                (live_workers[n][0], "completed", 1 if n == 1 else 2) for n in (1, 2, 3)
            ]

        assert FINAL in _messages(resumed, "agent_message_chunk")
        assert "An ordinary turn followed the swarm." in _messages(resumed, "agent_message_chunk")
        assert not resumed.permissions
        assert set(script.retries) == set(PENDING) and not script.failures
        after = await asyncio.to_thread(read_swarm, journal, str(workspace), batch)
        assert after["members"][0] == before["members"][0]
        turn = CodingReceipts(journal, str(workspace), recovered.field_meta["wairu.dev/turnId"], parent=session)
        await asyncio.to_thread(turn.load)
        assert len(turn.approvals) == len(turn.results) == 1 and turn.closed
