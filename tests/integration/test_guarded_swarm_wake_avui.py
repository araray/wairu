"""Activate a parked guarded reviewer from a new AVUI process."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.test_companion_socket import local_host, ready_socket
from wairu.host.client import attach_host
from wairu.host.protocol import HostError

PARK = """
import os
from wairu.cli.main import main
from wairu.repl import session

class Prompts:
    def __init__(self, **kwargs):
        budget = os.environ["WAIRU_TEST_BUDGET"]
        self.inputs = iter([f"/swarm on --budget {budget} --guarded-stream --route deepseek/deepseek-chat",
                            "Review the sample."])

    async def prompt_async(self, *args, **kwargs):
        if args and args[0].startswith("Approve agent_swarm"):
            return "y"
        try:
            return next(self.inputs)
        except StopIteration:
            raise EOFError from None

session.PromptSession = Prompts
main()
"""


async def _queue_wakes(host, endpoint, workspace, worker_id, first, second):
    async with ready_socket(host, endpoint, workspace) as client:
        address = await client.call("swarm.address", worker_id=worker_id)
        assert address["target"] == worker_id and address["can_wake"]
        base = {"worker_id": worker_id, "target": address["target"], "generation": address["wake_generation"]}
        with pytest.raises(HostError) as conflict:
            await client.call("swarm.wake", **{**base, "generation": base["generation"] + 1},
                              message_id="stale", text=first)
        assert conflict.value.error["code"] == "conflict"
        first_args = {**base, "message_id": "first", "text": first}
        receipts = [
            await client.call("swarm.wake", **first_args),
            await client.call("swarm.wake", **base, message_id="second", text=second),
        ]
    async with attach_host(endpoint, workspace=workspace) as client:
        assert await client.call("swarm.wake", **first_args) == receipts[0]
    return receipts


async def _wake_status(endpoint, workspace, worker, receipts):
    async with attach_host(endpoint, workspace=workspace) as client:
        return [await client.call("swarm.wake.status", worker_id=worker, request_id=receipt["id"])
                for receipt in receipts]


@pytest.mark.parametrize("stop", [False, True], ids=["delivered", "selected-stop"])
def test_idle_avui_activates_both_queued_guarded_wakes_after_the_creator_exits(tmp_path, monkeypatch, stop):
    from llmcore.api import LLMCore

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import default_journal

    if not getattr(LLMCore, "supports_saved_stream_tool_results", False):
        pytest.skip("requires saved guarded tool-result observations")
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    calls = []
    first = 'Check the "café" field.'
    second = "Retain the original route."
    wake_dispatched = threading.Event()
    release_provider = threading.Event()

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(wire)
            query = wire["messages"][-1]["content"]
            header = {"id": "fixture", "created": 1, "model": "deepseek-chat"}
            usage = {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}
            if not wire["stream"]:
                message = {"role": "assistant", "content": "Reviewers parked."}
                finish = "stop"
                if query == "Review the sample.":
                    proposal = {"description": "Inspect", "prompt_template": "Review {{item}}",
                                "items": ["parked", "sibling"]}
                    message = {"role": "assistant", "tool_calls": [{
                        "id": "swarm", "type": "function",
                        "function": {"name": "agent_swarm", "arguments": json.dumps(proposal)},
                    }]}
                    finish = "tool_calls"
                data = {**header, "object": "chat.completion", "usage": usage,
                        "choices": [{"index": 0, "finish_reason": finish, "message": message}]}
                body, mime = json.dumps(data).encode(), "application/json"
            else:
                if stop and "Operator instruction:" in query:
                    wake_dispatched.set()
                    assert release_provider.wait(30)
                    return
                header["object"] = "chat.completion.chunk"
                answer = (
                    "Resumed the parked reviewer. GOAL_COMPLETE"
                    if "Operator instruction:" in query else "Reviewed. GOAL_COMPLETE"
                )
                frames = [
                    {**header, "choices": [{"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}]},
                    {**header, "choices": [], "usage": usage},
                ]
                body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
                mime = "text/event-stream"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server, ExitStack() as companion:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = tmp_path / "wairu.toml"
            config.write_text(
                '[llmcore]\ndefault_provider="deepseek"\ndefault_model="deepseek-chat"\n'
                f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
                '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
                f'[providers.deepseek]\ntype="deepseek"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
                'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\nthinking="disabled"\n'
                '[wairu.protocol]\ntool_loop="coding"\n'
            )
            monkeypatch.chdir(tmp_path)
            monkeypatch.setenv("HOME", str(tmp_path))
            monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
            env = {
                "PATH": os.environ["PATH"], "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
                "WAIRU_TEST_LOCAL_KEY": "loopback-only", "HF_HUB_OFFLINE": "1", "TERM": "xterm-256color",
                "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1",
                **({"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}),
            }
            base = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(config)]

            def cli(*args):
                result = subprocess.run([*base, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
                assert result.returncode == 0, result.stderr
                return json.loads(result.stdout)

            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
            launch = ["run", "--engine", "lite", "--session", "owner", "--provider", "deepseek", "--model", "deepseek-chat"]
            result = subprocess.run(
                [sys.executable, "-c", PARK, *base[3:], *launch, "--no-tui"], cwd=tmp_path,
                env={**env, "WAIRU_TEST_BUDGET": budget}, capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == 0, result.stderr
            [parked] = default_journal().streams(str(tmp_path), "swarm")
            before = cli("swarm", "status", parked["id"])
            worker, sibling = before["members"]
            assert worker["state"] == sibling["state"] == "completed"
            address = worker["agent_id"]
            attached = not stop and hasattr(socket, "SO_PEERCRED")
            if attached:
                directory = companion.enter_context(TemporaryDirectory(prefix="wairu-sock-"))
                endpoint = Path(directory) / "host.sock"
                host = companion.enter_context(local_host(tmp_path, tmp_path, endpoint))
                receipts = asyncio.run(_queue_wakes(host, endpoint, tmp_path, address, first, second))
            else:
                receipts = [cli("swarm", "wake-worker", address, text, "--target", address,
                                "--generation", "1", "--parent", "owner", "--message-id", label)
                            for label, text in (("first", first), ("second", second))]
            assert all(receipt["state"] == "queued" for receipt in receipts)

            enable = f"/swarm on --budget {budget} --guarded-stream --accept-wakes --route deepseek/deepseek-chat\r"
            def stop_activated_worker():
                assert wake_dispatched.wait(18)
                wake = cli("swarm", "wake-status", receipts[0]["id"], "--parent", "owner")
                assert wake["delivery"] == "unconfirmed"
                cli("swarm", "stop", wake["destination"], "--member", "1", "--generation", "1")

            delivery = "unconfirmed" if stop else "delivered"
            with ThreadPoolExecutor(max_workers=1) as executor:
                request_stop = executor.submit(stop_activated_worker) if stop else None
                try:
                    run_terminal_case([*base, *launch, "--tui-backend", "avui"], env, [
                        (b"Enter sends", enable.encode()),
                        (f"Wake {delivery}".encode(), b"/quit\r"),
                    ], cwd=tmp_path, dimensions=(28, 105), line_input=False)
                    if request_stop:
                        request_stop.result(timeout=20)
                finally:
                    release_provider.set()

            settled = [cli("swarm", "wake-status", receipt["id"], "--parent", "owner") for receipt in receipts]
            if attached:
                assert asyncio.run(_wake_status(endpoint, tmp_path, address, receipts)) == settled
            assert settled[0]["destination"] == settled[1]["destination"]
            assert all(receipt["delivery"] == delivery and receipt["worker_transport"] == "guarded-native-v1"
                       for receipt in settled)
            roster = cli("swarm", "status", settled[0]["destination"])
            [activated] = roster["members"]
            assert roster["budget_id"] == budget and activated["agent_id"] == address
            assert activated["state"] == ("cancelled" if stop else "completed")
            assert cli("swarm", "status", parked["id"])["members"][1] == sibling
            parked_calls = [call for call in calls if call["stream"]]
            assert len(parked_calls) == 3
            query = parked_calls[-1]["messages"][-1]["content"]
            envelopes = [json.loads(section) for section in query.split("Operator instruction:\n")[1:]]
            assert [envelope["text"] for envelope in envelopes] == [first, second]
            ledger = cli("budget", "show", budget, "--attempts")
            assert len(ledger["attempts"]) == 3
            assert sum(attempt["state"] == "settled" for attempt in ledger["attempts"]) == 3 - int(stop)
            assert (ledger["held"] > 0) == stop
        finally:
            release_provider.set()
            server.shutdown()
            thread.join(timeout=5)
