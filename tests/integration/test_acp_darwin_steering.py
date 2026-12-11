"""Exercise live Darwin steering across an interrupted provider request."""

import asyncio
import json
import os
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_acp_recorded import EditorClient, _prompt
from tests.integration.test_recorded_darwin import profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.host.client import connect_host
from wairu.sessions.darwin_recording import find_darwin_recording
from wairu.sessions.journal import SessionJournal, contract_digest

acp = pytest.importorskip("acp")
schema = acp.schema
_NOTICE = "wairu.dev/darwinActivity"
_STEER = "wairu.dev/darwinSteer"


@pytest.mark.parametrize("recovery_mode", ["editor-resend", "companion-resend", "companion-pause"])
async def test_acp_darwin_preserves_attempt_guidance_and_later_steering(tmp_path, recovery_mode):
    shared_retry = recovery_mode != "editor-resend"
    shared_pause = recovery_mode == "companion-pause"
    workspace = tmp_path / "project"
    workspace.mkdir()
    target = workspace / "answer.py"
    target.write_text("value = 1\n")
    notes = ("Apply the reviewed file correction.", "Put the verified edit first.", "Late operator correction.")
    commands = tuple(uuid4().hex for _ in notes)
    plan_ready, plan_released = Event(), Event()
    lost_ready, lost_released = Event(), Event()
    final_ready, final_released = Event(), Event()
    requests = []
    script = Script()

    def hold(entered, release, reply):
        entered.set()
        release.wait(120)
        return reply

    def answer(body):
        rendered = json.dumps(body["messages"])
        requests.append((body, rendered))
        if "strategic planning agent" in rendered:
            assert len(requests) == 1 and all(note not in rendered for note in notes)
            return lambda: hold(plan_ready, plan_released, "1. Apply an exact edit.\n2. Report the effect.")
        if len(requests) == 2:
            assert notes[0] in rendered and notes[1] not in rendered
            return lambda: hold(lost_ready, lost_released, None)
        if len(requests) == 3:
            assert notes[0] in rendered and notes[1] not in rendered
            return "steering-edit", "patch_file", {"path": target.name, "old_string": "value = 1", "new_string": "value = 2"}
        assert len(requests) == 4 and "Executed patch_file" in rendered and target.read_text() == "value = 2\n"
        assert 0 < rendered.index(notes[0]) < rendered.index(notes[1]) and notes[2] not in rendered
        return lambda: hold(final_ready, final_released, "Final Answer: The reviewed file correction was applied.")

    class SteeringClient(EditorClient):
        def __init__(self, *, hold=False):
            super().__init__(workspace, hold=hold)
            self.starts = asyncio.Queue()

        async def session_update(self, session_id, update, **kwargs):
            await super().session_update(session_id, update, **kwargs)
            meta = (getattr(update, "field_meta", None) or {}).get(_NOTICE, {})
            if meta.get("type") == "darwin.model_started":
                self.starts.put_nowait(meta)

        async def start(self, attempt):
            async with asyncio.timeout(15):
                while (item := await self.starts.get())["model_call"] != attempt:
                    pass
            return item

    script.answer = answer
    with replacement.serve(script) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if shared_retry:
            with profile.open("a") as config:
                config.write("repl_shared_provider_retry = true\n")
                if shared_pause:
                    config.write("repl_shared_pause = true\n")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        launcher = str(Path(sys.executable).with_name("wairu"))
        args = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(client):
            return acp.spawn_agent_process(client, *args, cwd=workspace, env=env, use_unstable_protocol=True)

        async def initialize(connection):
            caps = schema.ClientCapabilities(fs=schema.FileSystemCapabilities(read_text_file=True),
                                             session=schema.ClientSessionCapabilities(notices=schema.NoticeCapabilities()),
                                             field_meta={_NOTICE: 1})
            init = await asyncio.wait_for(connection.initialize(protocol_version=1, client_capabilities=caps), 25)
            assert init.agent_capabilities.field_meta[_STEER] == 1

        first = SteeringClient()
        async with launch(first) as (connection, process):
            await initialize(connection)
            session = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            foreign = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            work = asyncio.create_task(_prompt(connection, session, "Improve the project file and report the result.", timeout=90))
            try:
                assert await asyncio.to_thread(plan_ready.wait, 45)
                planning = await first.start(1)
                turn = planning["turnId"]
                request = {"sessionId": session, "turnId": turn, "commandId": commands[0],
                           "text": notes[0], "at": planning["sequence"]}
                with pytest.raises(acp.RequestError):
                    await connection.ext_method(_STEER, {**request, "sessionId": foreign})
                with pytest.raises(acp.RequestError):
                    await connection.ext_method(_STEER, {**request, "at": request["at"] - 1})
                accepted = await connection.ext_method(_STEER, request)
                assert accepted["state"] == "queued" and accepted["position"] == 1 and "text" not in accepted
                assert await connection.ext_method(_STEER, request) == accepted
                with pytest.raises(acp.RequestError):
                    await connection.ext_method(_STEER, {**request, "text": "Different correction."})
                plan_released.set()
                assert await asyncio.to_thread(lost_ready.wait, 45)
                started = await first.start(2)
                assert started["steering_count"] == 1
                if shared_pause:
                    async with connect_host(workspace, command=(launcher, "host"), env=env, read_only=False) as companion:
                        pause_target = await companion.pause_target(turn)
                        assert pause_target["state"] == "ready"
                        queued = await companion.pause_turn(turn, uuid4().hex, at=pause_target["at"])
                        stopped = await work
                        paused = await companion.turn_pause(turn, queued["command_id"])
                        assert paused["state"] == "paused"
                        saved = stopped.field_meta["wairu.dev/darwinRecovery"]["paused"]
                        assert saved["sequence"] == paused["pause_seq"] and len(requests) == 2
                else:
                    process.kill()
                    await process.wait()
            finally:
                plan_released.set()
                lost_released.set()
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)

        recovered = SteeringClient(hold=True)
        try:
            async with launch(recovered) as (connection, _):
                await initialize(connection)
                loaded = await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                status = loaded.field_meta["wairu.dev/darwinRecovery"]
                assert status["pending_provider_at"] == 2
                [admitted] = status["steering"]
                assert admitted["state"] == "admitted" and admitted["attempt_seq"] == started["sequence"]
                async with connect_host(workspace, command=(launcher, "host"), env=env, read_only=False) as companion:
                    queued = await companion.steer_turn(turn, commands[1], at=status["through_seq"], text=notes[1])
                    assert queued["state"] == "queued" and queued["position"] == 2
                    assert await companion.turn_steering(turn, commands[0]) == admitted
                    with pytest.raises(acp.RequestError):
                        await _prompt(connection, session, "/resume")
                    if shared_retry:
                        review = await companion.provider_recovery(turn)
                        authorization = await companion.authorize_provider_retry(turn, at=review["retry_at"])
                        assert authorization["attempt"] == 2
                        reviewed = await _prompt(connection, session, "/recovery")
                        assert reviewed.field_meta["wairu.dev/darwinRecovery"]["shared_provider_retry"] == authorization
                        if shared_pause:
                            assert status["paused"]["command_id"] == paused["command_id"]
                    else:
                        review = await companion.provider_recovery(turn)
                        assert review["shared_retry"] is False and review["retry_at"] is None
                assert len(requests) == 2
                command = "/resume" if shared_retry else f"/retry-provider {turn} 2"
                work = asyncio.create_task(_prompt(connection, session, command, timeout=70))
                try:
                    await asyncio.wait_for(recovered.patch_ready.wait(), 35)
                    assert target.read_text() == "value = 1\n" and len(recovered.permissions) == 1
                    recovered.allow.set()
                    assert await asyncio.to_thread(final_ready.wait, 45)
                    last = await recovered.start(4)
                    assert last["steering_count"] == 2
                    late = await connection.ext_method(_STEER, {**request, "commandId": commands[2],
                                                                "text": notes[2], "at": last["sequence"]})
                    assert late["state"] == "queued"
                    final_released.set()
                    done = await work
                finally:
                    recovered.allow.set()
                    final_released.set()
                    work.cancel()
                    await asyncio.gather(work, return_exceptions=True)
                assert done.stop_reason == "end_turn"
                receipts = done.field_meta[_STEER]
                assert [row["state"] for row in receipts] == ["delivered", "delivered", "undelivered"]
                assert [row["step"] for row in receipts] == [2, 4, None]
                assert await connection.ext_method(_STEER, request) == receipts[0]
        finally:
            final_released.set()
        assert requests[1][0] == requests[2][0] and len(requests) == 4 and not script.failures
        assert target.read_text() == "value = 2\n" and recovered.buffer_reads == [str(target)]

        def steering_updates(client):
            return [(update.message_id, update.content.text) for _, update in client.updates
                    if update.session_update == "user_message_chunk" and "/steering/" in (update.message_id or "")]

        cold = SteeringClient()
        async with launch(cold) as (connection, _):
            await initialize(connection)
            loaded = await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            assert loaded.field_meta[_STEER] == receipts
        expected = [(f"{turn}/steering/{command}", f"Steer · {note}") for command, note in zip(commands[:2], notes[:2])]
        assert steering_updates(cold) == steering_updates(recovered) == expected

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        recorded = find_darwin_recording(turn, journal=journal, workspace=str(workspace), include_interactive=True)
        recorded.load()
        assert len(recorded.native_effects) == 1 and next(iter(recorded.native_effects.values()))["state"] == "succeeded"
        bindings = [event["body"]["darwin_steering_binding"] for event in journal.replay(
            str(workspace), recorded.writer.category, turn,
        ) if "darwin_steering_binding" in event["body"]]
        assert [row["commands"] for row in bindings] == [[], [commands[0]], [commands[0]], list(commands[:2])]
        assert bindings[1]["sha256"] == bindings[2]["sha256"] == contract_digest([
            {"command_id": commands[0], "text": notes[0]},
        ])
