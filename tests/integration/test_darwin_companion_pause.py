"""Pause an active Darwin owner from a companion and reopen the saved turn."""

import asyncio
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.host.protocol import HostError

_CUT_PAUSE_REPLY = """\
import json
import os
from wairu.cli.main import main
from wairu.host.protocol import HostConnection
reply = HostConnection.reply
def cut_after_pause(self, frame):
    result = reply(self, frame)
    if json.loads(frame).get('method') == 'turn.pause' and 'result' in json.loads(result):
        os._exit(84)
    return result
HostConnection.reply = cut_after_pause
main()
"""


def test_companion_pause_survives_a_lost_reply_and_preserves_an_inflight_request(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    executable = str(Path(sys.executable).with_name("wairu"))
    provider = Script()
    entered, release = Event(), Event()
    requests = []

    def wait_for_stop():
        entered.set()
        release.wait(120)
        return None

    def answer(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Check the fixture.\n2. Report the result."
        requests.append(body)
        return wait_for_stop if len(requests) == 1 else "Final Answer: The companion pause recovered."

    provider.answer = answer
    socket_path = tmp_path / "host.sock"
    readonly = tmp_path / "read-only.sock"

    async def call(listener, method, path=socket_path, **params):
        async with ready_socket(listener, path, workspace) as client:
            assert client.hello.get("darwin_pause") == 1
            return await client.call(method, **params)

    with replacement.serve(provider) as endpoint, ExitStack() as resources:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_shared_pause = true\n"
                           "repl_pause_poll_seconds = 0.05\nrepl_shared_provider_retry = true\n")
        command = [executable, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "pause-owner"]
        launcher = (sys.executable, "-B", "-c", _CUT_PAUSE_REPLY, "host")
        host = resources.enter_context(local_host(workspace, env["HOME"], socket_path, command=launcher, env=env))
        owner = resources.enter_context(Peer(command, env, workspace, 120, tmp_path / "owner.log"))
        try:
            owner.terminal(b"Enter sends")
            owner.send(b"Check the fixture and report the result.\r")
            assert entered.wait(60)
            [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            turn_id = turn["id"]
            target = asyncio.run(call(host, "turn.pause.target", turn_id=turn_id))
            assert target["state"] == "ready"
            at = target["at"]
            with pytest.raises(HostError) as stale:
                asyncio.run(call(host, "turn.pause", turn_id=turn_id, command_id=uuid4().hex, at=at - 1))
            assert stale.value.error["code"] == "conflict"
            with local_host(workspace, env["HOME"], readonly, "--read-only", command=(executable, "host"), env=env) as observer:
                assert asyncio.run(call(observer, "turn.pause.target", readonly, turn_id=turn_id)) == target
                with pytest.raises(HostError) as refused:
                    asyncio.run(call(observer, "turn.pause", readonly, turn_id=turn_id, command_id=uuid4().hex, at=at))
                assert refused.value.error["code"] == "forbidden"

            viewer_env = {**env, "XDG_DATA_HOME": str(tmp_path / "viewer-data")}
            attach = [executable, "turn", "attach", turn_id, "--socket", str(socket_path)]
            viewer = resources.enter_context(Peer(attach, viewer_env, workspace, 120, tmp_path / "viewer.log", screen=True))
            viewer.terminal(b"Ctrl+C or /pause")
            viewer.send(b"/pause\r")
            assert host.wait(timeout=12) == 84
            viewer.terminal(b"Retry /pause after reconnecting")
            owner.terminal(b"Darwin turn paused. Use /recovery")
            assert len(provider.requests) == 2 and not release.is_set()
        finally:
            release.set()

        host = resources.enter_context(local_host(workspace, env["HOME"], socket_path, command=(executable, "host"), env=env))
        status = json.loads(invoke(workspace, env, profile, "turn", "show", turn_id).stdout)
        assert status["state"] == "open" and status["pending_provider_at"] == 2
        saved = status["paused"]
        assert saved["at"] == at
        viewer.visible(f"#{saved['sequence']} paused", "/recovery · Ctrl+Q")
        viewer.send(b"\r")
        viewer.terminal(b"resume from the original owner")
        receipt = asyncio.run(call(host, "turn.pause.status", turn_id=turn_id, command_id=saved["command_id"]))
        assert receipt["state"] == "paused" and receipt["pause_seq"] == saved["sequence"]
        opened_usage = json.loads(invoke(workspace, env, profile, "turn", "usage", turn_id, "--json").stdout)
        pauses = opened_usage["request_transitions"]["pauses"]
        assert pauses["open"] == 1 and pauses["boundaries"] == 0 and pauses["sum_us"] is None
        owner.send(b"/resume-turn\r")
        owner.terminal(b"Darwin model attempt 2 is unconfirmed")
        assert len(provider.requests) == 2
        recovery = asyncio.run(call(host, "turn.provider_retry.inspect", turn_id=turn_id))
        auth = asyncio.run(call(host, "turn.provider_retry.authorize", turn_id=turn_id, at=recovery["retry_at"]))
        assert auth["attempt"] == 2
        owner.send(b"/resume-turn\r")
        owner.terminal(b"The companion pause recovered.")
        viewer.terminal(b"The companion pause recovered.")
        resumed = asyncio.run(call(host, "turn.pause.status", turn_id=turn_id, command_id=saved["command_id"]))
        assert resumed["state"] == "resumed" and resumed["resume_seq"] > auth["sequence"]
        assert asyncio.run(call(host, "turn.pause", turn_id=turn_id, command_id=saved["command_id"], at=at)) == resumed
        assert len(provider.requests) == 3 and requests[0] == requests[1] and not provider.failures
        timeline = json.loads(invoke(workspace, env, profile, "trace", "timeline", "--turn", turn_id).stdout)
        marks = [(row["kind"], row["sequence"]) for row in timeline["events"] if row["kind"] in {"darwin.paused", "darwin.resumed"}]
        assert marks == [("darwin.paused", saved["sequence"]), ("darwin.resumed", resumed["resume_seq"])]
        settled_usage = json.loads(invoke(workspace, env, profile, "turn", "usage", turn_id, "--json").stdout)
        timing = settled_usage["request_transitions"]
        assert timing["pauses"]["open"] == 0 and timing["pauses"]["boundaries"] == timing["pauses"]["measured"] == 1
        assert 0 <= timing["pauses"]["sum_us"] <= settled_usage["journal_span_us"]
        assert timing["stages"]["model_to_request"]["paused_us"] == timing["pauses"]["sum_us"]
