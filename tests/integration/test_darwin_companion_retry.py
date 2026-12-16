"""Exercise a companion's durable Darwin resend and the owner's request check."""

import asyncio
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.host.protocol import HostError


@pytest.mark.parametrize("outcome", ["settled", "unavailable"])
def test_companion_authorizes_one_matching_darwin_resend(tmp_path, monkeypatch, outcome):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    entry = str(Path(sys.executable).with_name("wairu"))
    provider = Script()
    dispatched, release = Event(), Event()
    decisions = []

    def drop_reply():
        dispatched.set()
        release.wait(120)
        return None

    def answer(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Inspect the task.\n2. Report the result."
        decisions.append(body)
        if len(decisions) == 1:
            return drop_reply
        if len(decisions) == 2 and outcome == "unavailable":
            return replacement.HttpFailure(503, {"message": "Fixture service unavailable"})
        return "Final Answer: The shared Darwin resend settled."

    provider.answer = answer
    cut_listener = """\
import json
import os
from wairu.cli.main import main
from wairu.host.protocol import HostConnection
reply = HostConnection.reply
def cut_after_commit(self, frame):
    result = reply(self, frame)
    if json.loads(frame).get('method') == 'turn.provider_retry.authorize' and 'result' in json.loads(result):
        os._exit(84)
    return result
HostConnection.reply = cut_after_commit
main()
"""
    changed_request = """\
from wairu.cli.main import main
from wairu.sessions.darwin_stream import _MeteredDarwinProvider
completion = _MeteredDarwinProvider.chat_completion
async def alter_think(self, *, model, **wire):
    if self._phase == 'think':
        context = list(wire['context'])
        context[-1] = context[-1].model_copy(update={'content': context[-1].content + '\\nChanged fixture context.'})
        wire['context'] = context
    return await completion(self, model=model, **wire)
_MeteredDarwinProvider.chat_completion = alter_think
main()
"""
    socket_path = tmp_path / "host.sock"

    async def inspect(listener, turn, path=socket_path):
        async with ready_socket(listener, path, workspace) as client:
            assert client.hello.get("darwin_provider_retry") == 1
            return await client.provider_recovery(turn)

    async def authorize(listener, turn, at, path=socket_path):
        async with ready_socket(listener, path, workspace) as client:
            return await client.authorize_provider_retry(turn, at=at)

    with replacement.serve(provider) as endpoint, ExitStack() as resources:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_shared_provider_retry = true\n")
        args = ["--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui", "--session", "retry-owner"]
        launcher = (sys.executable, "-B", "-c", cut_listener, "host")
        host = resources.enter_context(local_host(workspace, env["HOME"], socket_path, command=launcher, env=env))
        try:
            with Peer([entry, *args], env, workspace, 120, tmp_path / "original.log") as owner:
                owner.terminal(b"Enter sends")
                owner.send(b"Inspect the fixture task and report its result.\r")
                assert dispatched.wait(60)
                [entry_row] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                turn = entry_row["id"]
                live = asyncio.run(inspect(host, turn))
                assert live["coordinator_active"] and live["retry_at"] is None and live["unconfirmed_attempt"] == 2
                with pytest.raises(HostError) as busy:
                    asyncio.run(authorize(host, turn, live["through_seq"]))
                assert busy.value.error["code"] == "busy"
                owner.send(b"\x03")
                owner.terminal(b"The turn is saved. Use /recovery")
                owner.send(b"/quit\r")
                owner.terminal(b"\x1b[?1049l")
                assert owner.process.wait(timeout=12) == 0
        finally:
            release.set()
        assert len(provider.requests) == 2

        snapshot = asyncio.run(inspect(host, turn))
        assert not snapshot["coordinator_active"] and snapshot["unconfirmed_attempt"] == 2
        assert snapshot["attempt_phase"] == "think" and snapshot["authorization"] is None
        at = snapshot["through_seq"]
        assert snapshot["retry_at"] == at
        assert json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json").stdout) == snapshot
        with pytest.raises(HostError) as stale:
            asyncio.run(authorize(host, turn, at - 1))
        assert stale.value.error["code"] == "conflict"
        read_only = tmp_path / "readonly.sock"
        with local_host(workspace, env["HOME"], read_only, "--read-only", command=(entry, "host"), env=env) as observer:
            assert asyncio.run(inspect(observer, turn, read_only)) == snapshot
            with pytest.raises(HostError) as denied:
                asyncio.run(authorize(observer, turn, at, read_only))
            assert denied.value.error["code"] == "forbidden"

        attached = [entry, "turn", "attach", turn, "--socket", str(socket_path)]
        viewer_env = {**env, "XDG_DATA_HOME": str(tmp_path / "viewer-data")}
        with Peer(attached, viewer_env, workspace, 120, tmp_path / "viewer.log", screen=True) as viewer:
            viewer.terminal(b"Shared Darwin")
            viewer.send(b"/recovery\r")
            viewer.terminal(f"/retry-provider {at} authorizes one matching resend".encode())
            viewer.send(f"/retry-provider {at}\r".encode())
            assert host.wait(timeout=12) == 84
            viewer.terminal(b"Repeat the same /retry-provider command after reconnecting")
            host = resources.enter_context(local_host(workspace, env["HOME"], socket_path, command=(entry, "host"), env=env))
            authorization = asyncio.run(inspect(host, turn))["authorization"]
            assert authorization["at"] == at and authorization["attempt"] == 2 and authorization["sequence"] == at + 1
            viewer.visible(f"#{authorization['sequence']} provider retry authorized", "/recovery · Ctrl+Q")
            viewer.send(b"\r")
            viewer.terminal(f"journal #{at + 1} · resume from the owner client".encode())
            assert asyncio.run(inspect(host, turn))["authorization"] == authorization
            assert len(provider.requests) == 2
            viewer.send(b"/quit\r")
            viewer.terminal(b"\x1b[?1049l")
            assert viewer.process.wait(timeout=12) == 0

        altered = [sys.executable, "-B", "-c", changed_request, *args]
        with Peer(altered, env, workspace, 120, tmp_path / "changed.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"/resume-turn\r")
            owner.terminal(b"The rebuilt Darwin request differs from the reviewed attempt")
            assert len(provider.requests) == 2
            owner.send(b"/quit\r")
            owner.terminal(b"\x1b[?1049l")
            assert owner.process.wait(timeout=12) == 0
        assert asyncio.run(inspect(host, turn))["authorization"] == authorization

        with Peer([entry, *args], env, workspace, 120, tmp_path / "resumed.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"/resume-turn\r")
            success = b"The shared Darwin resend settled."
            failure = b"The authorized Darwin resend failed."
            assert owner.terminal(success, failure) == (failure if outcome == "unavailable" else success)
            owner.send(b"/quit\r")
            owner.terminal(b"\x1b[?1049l")
            assert owner.process.wait(timeout=12) == 0
        finished = asyncio.run(inspect(host, turn))
        assert finished["authorization"] is None and finished["unconfirmed_attempt"] is None
        assert finished["state"] == ("open" if outcome == "unavailable" else "completed")
        assert asyncio.run(authorize(host, turn, at)) == authorization
        assert len(provider.requests) == 3 and len(decisions) == 2 and decisions[0] == decisions[1]
        events = json.loads(invoke(workspace, env, profile, "turn", "show", turn, "--events").stdout)
        assert sum("darwin_provider_retry_authorization" in row["body"] for row in events) == 1
        [resend] = [row for row in events if row["body"].get("darwin_provider_resend_of") == 2]
        receipt = resend["body"]["darwin_model_attempts"]["recent"][-1]
        assert receipt["number"] == 3 and receipt["outcome"] == "started"
        timeline = json.loads(invoke(workspace, env, profile, "trace", "timeline", "--turn", turn).stdout)
        [approved] = [row for row in timeline["events"] if row["kind"] == "darwin.provider_retry_authorized"]
        assert approved["sequence"] == authorization["sequence"] and approved["attempt_at"] == authorization["attempt_at"]
        [replacement_attempt] = [row for row in timeline["events"] if row.get("resend_of") == 2]
        assert replacement_attempt["attempt"] == 3 and replacement_attempt["sequence"] == resend["seq"]
        assert not provider.failures
