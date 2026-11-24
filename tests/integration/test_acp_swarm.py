"""Recover part of an approved editor swarm through the installed ACP server."""

import asyncio
import json
import os
import sys
import threading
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
            with pytest.raises(acp.RequestError) as foreign_usage:
                await _prompt(connection, other, f"/swarm usage {batch} --attempts")
            assert foreign_usage.value.code == -32602
            observed = await _prompt(connection, session, f"/swarm usage {batch} --member 1 --attempts")
            usage = observed.field_meta["wairu.dev/swarmUsage"]
            assert usage["batch_id"] == batch and usage["usage_samples"] > 0
            assert {row["member"] for row in usage["attempts"]} == {1}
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


async def test_editor_controls_workers_while_the_parent_prompt_is_active(tmp_path, monkeypatch):
    from tests.integration.test_swarm_steering import require_steering

    require_steering()
    monkeypatch.syspath_prepend(str(_BENCHMARKS))
    import replacement as transport
    from replacement_swarm import exchange

    prompt = "Review the three release items in parallel."
    guidance = "Use the current release criteria for the final finding."
    final = "The remaining worker confirmed the release criteria."

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.entered = {name: threading.Event() for name in ("alpha", "beta")}
            self.release = {name: threading.Event() for name in self.entered}
            self.requests = []
            self.failures = []
            self.steering_calls = 0

        def answer(self, body):
            messages = body["messages"]
            last = messages[-1]["content"]
            if any(message["role"] == "user" and message["content"] == prompt for message in messages):
                if not transport.native_feedback(messages, "delegate"):
                    return "delegate", "agent_swarm", {
                        "description": "Review release items", "prompt_template": "Review release item {{item}}.",
                        "items": ["alpha", "beta", "gamma"],
                    }
                report = json.loads(exchange(messages, "delegate", "agent_swarm"))
                if [(entry["item"], entry["ok"]) for entry in report["members"]] != [
                    ("alpha", True), ("beta", False), ("gamma", False),
                ]:
                    raise ValueError("The parent did not receive the partial worker results in roster order")
                return final
            if messages[-1]["role"] == "user" and guidance in last:
                evidence = exchange(messages, "release-read", "read_file_lines")
                if "release criteria evidence" not in evidence or last.count(guidance) != 1:
                    raise ValueError("The steered worker lost or duplicated its evidence or instruction")
                self.steering_calls += 1
                return "Checked release criteria. GOAL_COMPLETE"
            for name in self.entered:
                if last == f"Task: Review release item {name}.":
                    self.entered[name].set()
                    return lambda: self.initial_worker_reply(name)
            raise ValueError("Unexpected request in the controlled swarm")

        def initial_worker_reply(self, name):
            if not self.release[name].wait(40):
                raise ValueError("Fixture missed the worker control window")
            return ("release-read", "read_file_lines", {"path": "criteria.txt"}) if name == "alpha" else None

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "criteria.txt").write_text("release criteria evidence\n")
    script = Model()
    with transport.serve(script) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as stream:
            stream.write(
                f'[wairu]\ndefault_provider="deepseek"\ndefault_model="{transport.MODEL}"\n'
                "[wairu.subagents]\nmax_parallel=2\n"
            )
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "acp"]

        def connect(client):
            return acp.spawn_agent_process(client, *command, cwd=workspace, env=env, use_unstable_protocol=True)

        editor = EditorClient(workspace)
        async with connect(editor) as (connection, _):
            init = await connection.initialize(protocol_version=1)
            assert init.field_meta["wairu.dev/swarmControl"] == {
                "stop": "_wairu/swarm/stop", "steer": "_wairu/swarm/steer",
            }
            session = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            foreign = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            work = asyncio.create_task(_prompt(connection, session, f"/swarm task {prompt}"))
            try:
                assert all(await asyncio.gather(*(asyncio.to_thread(event.wait, 15) for event in script.entered.values())))
                [entry] = await asyncio.to_thread(journal.streams, str(workspace), "swarm")
                batch = entry["id"]
                parked = await asyncio.to_thread(read_swarm, journal, str(workspace), batch)
                assert [row["state"] for row in parked["members"]] == ["started", "started", "queued"]
                target = {"sessionId": session, "batchId": batch, "ordinal": 2, "generation": 1}
                for bad_target, reason in (
                    ({**target, "sessionId": foreign}, "Unknown swarm for this editor session"),
                    ({**target, "generation": 2}, "Stale generation"),
                    ({**target, "ordinal": True}, "Use the worker ordinal"),
                ):
                    with pytest.raises(acp.RequestError) as refused:
                        await connection.ext_method("wairu/swarm/stop", bad_target)
                    assert reason in refused.value.data["message"]
                assert (await asyncio.to_thread(read_swarm, journal, str(workspace), batch))["members"] == parked["members"]

                peer = EditorClient(workspace)
                async with connect(peer) as (companion, _):
                    await _initialize(companion)
                    await companion.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                    result = await _prompt(companion, session, f"/swarm stop {batch} --member 3 --generation 1")
                    receipt = result.field_meta["wairu.dev/swarmControl"]
                    assert receipt["ordinal"] == 3 and receipt["generation"] == 1
                    assert "Stop requested for worker 3" in _messages(peer, "agent_message_chunk")
                    with pytest.raises(acp.RequestError) as stale_steer:
                        await _prompt(companion, session, f"/swarm steer {batch} --generation 2 --member 1 -- Stale.")
                    assert "Stale generation" in stale_steer.value.data["message"]
                assert not work.done()

                stopped = await connection.ext_method("wairu/swarm/stop", target)
                assert await connection.ext_method("wairu/swarm/stop", target) == stopped
                assert stopped["ordinal"] == 2 and stopped["requestedAt"]
                instruction = {**target, "ordinal": 1, "messageId": "review-criteria", "text": guidance}
                queued = await connection.ext_method("wairu/swarm/steer", instruction)
                assert queued["ordinal"] == 1 and queued["sequence"] >= 1 and "text" not in queued
                assert await connection.ext_method("wairu/swarm/steer", instruction) == queued
                with pytest.raises(acp.RequestError) as reused:
                    await connection.ext_method("wairu/swarm/steer", {**instruction, "text": "Different guidance."})
                assert "Message ID already used" in reused.value.data["message"]
                script.release["alpha"].set()
                try:
                    result = await work
                except acp.RequestError as exc:
                    pytest.fail(f"Parent prompt failed with {exc.data!r}. Provider fixture failures: {script.failures!r}")
                assert result.stop_reason == "end_turn"
                assert final in _messages(editor, "agent_message_chunk")
                assert await connection.ext_method("wairu/swarm/steer", instruction) == queued
                with pytest.raises(acp.RequestError) as closed:
                    await connection.ext_method("wairu/swarm/stop", {**target, "ordinal": 1})
                assert "already finished" in closed.value.data["message"]
            finally:
                for event in script.release.values():
                    event.set()
                if not work.done():
                    work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        roster = await asyncio.to_thread(read_swarm, journal, str(workspace), batch)
        assert [row["state"] for row in roster["members"]] == ["completed", "cancelled", "cancelled"]
        [message] = roster["members"][0]["messages"]
        assert message["message_id"] == queued["messageId"] and message["state"] == "delivered"
        assert script.steering_calls == 1 and not script.failures
        assert len(editor.permissions) == 1
