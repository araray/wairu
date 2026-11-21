"""Exercise installed guarded coding recovery across the ledger and session writes."""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.mark.parametrize(
    ("provider", "model", "cut"),
    [
        ("kimi", "moonshot-v1-8k", "before-save"),
        ("deepseek", "deepseek-chat", "after-save"),
        ("deepseek", "deepseek-chat", "after-journal"),
    ],
)
def test_budgeted_coding_checks_settlement_before_executing_tools(tmp_path, provider, model, cut):
    from llmcore.api import LLMCore

    from wairu.sessions.journal import SessionJournal

    if not getattr(LLMCore, "supports_saved_guarded_streams", False):
        pytest.skip("requires llmcore saved guarded streams")
    pytest.importorskip("openai")

    original = "answer = 0\n"
    updated = "answer = 1\n"
    source = tmp_path / "fixture.py"
    source.write_text(original)
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(wire)
            assert wire["stream"] is True and wire["stream_options"] == {"include_usage": True}
            assert wire["model"] == model
            assert wire.get("max_completion_tokens", wire.get("max_tokens")) == 100
            header = {"id": "native", "object": "chat.completion.chunk", "created": 1, "model": model}

            def chunk(delta, finish=None):
                return {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            feedback = [message for message in wire["messages"] if message["role"] == "tool"]
            if feedback:
                assert feedback[-1]["tool_call_id"] == "edit"
                assert source.read_text() == updated
                frames = [chunk({"content": "Updated the fixture."}, "stop")]
            else:
                args = json.dumps({"path": "fixture.py", "edits": [{"old": original, "new": updated}]})
                middle = len(args) // 2
                frames = [
                    chunk({"content": "Preparing the edit."}),
                    chunk({"tool_calls": [{"index": 0, "function": {"arguments": args[:middle]}}]}),
                    chunk({"tool_calls": [{"index": 0, "id": "edit", "type": "function",
                                           "function": {"name": "edit_file", "arguments": args[middle:]}}]}),
                    chunk({}, "tool_calls"),
                ]
            frames.append({**header, "choices": [], "usage": {
                "prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21,
            }})
            body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "wairu.toml"
    config.write_text(
        f'[llmcore]\ndefault_provider="{provider}"\ndefault_model="{model}"\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        f'[providers.{provider}]\ntype="{provider}"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
        f'default_model="{model}"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\n'
        'responses_api="never"\nthinking="disabled"\n'
        '[wairu.protocol]\ntool_loop="coding"\n'
    )
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "WAIRU_TEST_LOCAL_KEY": "loopback-only", "HF_HUB_OFFLINE": "1",
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost", "WAIRU_TEST_CUT": cut,
        **({"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}),
    }
    entry = "from wairu.cli.main import main; main()"
    exe = [sys.executable, "-c", entry, "--config", str(config)]

    def cli(*args, expected=0):
        result = subprocess.run(
            [*exe, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == expected, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    cut_script = """
import asyncio
import os
from pathlib import Path
from llmcore.sessions.manager import SessionManager
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

persist = SessionManager.save_session
add = CodingReceipts.add
cut = os.environ["WAIRU_TEST_CUT"]

async def wait_at_cut():
    Path("at-settlement-cut").touch()
    await asyncio.Future()

async def pause_at_save(self, session):
    step = session.messages[-1]
    if step.tool_calls and step.metadata.get("llmcore_saved_completion", {}).get("version") == 2:
        if cut == "after-save":
            await persist(self, session)
        await wait_at_cut()
    return await persist(self, session)

async def pause_at_journal(self, kind, key, **kwargs):
    await add(self, kind, key, **kwargs)
    if kind == "attempt.settled" and kwargs.get("calls"):
        await wait_at_cut()

if cut == "after-journal":
    CodingReceipts.add = pause_at_journal
else:
    SessionManager.save_session = pause_at_save
main()
"""
    try:
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        options = [
            "--engine", "lite", "--provider", provider, "--model", model,
            "--allowed-tools", "edit_file", "--output-format", "json",
        ]
        child = subprocess.Popen(
            [*exe[:2], cut_script, *exe[3:], *options,
             "--record-turn", "--budget", budget, "--print", "Set the fixture answer to one."],
            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 25
            while not (tmp_path / "at-settlement-cut").exists():
                if child.poll() is not None:
                    pytest.fail(child.stdout.read().decode())
                assert time.monotonic() < deadline, cut
                time.sleep(.02)
            assert source.read_text() == original and len(calls) == 1
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
            child.stdout.close()

        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        status = cli("turn", "show", turn["id"])
        attempt_id = (
            status["settled_spend_attempts"][0] if cut == "after-journal" else status["pending_spend_attempt"]
        )
        balance = cli("budget", "show", budget, "--attempts")
        [first] = balance["attempts"]
        assert first["id"] == attempt_id and first["owner"] == f"coding/{turn['id']}"
        assert first["state"] == "settled" and balance["held"] == 0
        resume = [*options, "--resume-turn", turn["id"]]

        if cut == "before-save":
            assert cli(*resume, expected=1)["state"] == "provider_outcome_unknown"
            status = cli("turn", "show", turn["id"])
            cli("turn", "retry-provider", turn["id"], "--at", str(status["through_seq"]))
        else:
            # Corrupt this isolated fixture's ledger state while leaving the saved
            # assistant intact. The session receipt alone must carry zero authority.
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET state='unknown' WHERE attempt=?", (attempt_id,))
            assert cli(*resume, expected=1)["state"] == "budget_unconfirmed"
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET state='settled' WHERE attempt=?", (attempt_id,))
        assert source.read_text() == original and len(calls) == 1

        result = cli(*resume)
        assert result["response"] == "Updated the fixture."
        assert result["budget_id"] == budget and source.read_text() == updated
        assert len(result["tool_calls"]) == 1 and result["tool_calls"][0]["ok"]
        assert len(calls) == (3 if cut == "before-save" else 2)
        if cut == "before-save":
            assert calls[0] == calls[1]
        final = cli("turn", "show", turn["id"])
        assert final["closed"] and len(final["settled_spend_attempts"]) == 2
        charges = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(charges) == len(calls) and all(row["state"] == "settled" for row in charges)
        assert (attempt_id in final["settled_spend_attempts"]) == (cut != "before-save")
        assert cli(*resume) == result
        assert len(calls) == len(charges)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
