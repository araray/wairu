"""Run the public council CLI across paid fallback and a killed coordinator."""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

CUT = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions import council
from wairu.sessions.journal import JournalWriter, default_journal

record = JournalWriter.record
ask = council._ask
cut = os.environ["WAIRU_TEST_COUNCIL_CUT"]

async def stop():
    Path("council-cut").touch()
    await asyncio.Future()

async def pause_after_settlement(llm, seat, brief, system, seconds, guard, **kwargs):
    reply = await ask(llm, seat, brief, system, seconds, guard, **kwargs)
    if seat.name == "pooled":
        assert reply["pool_spend"] and reply["status"] == "returned"
        journal = default_journal()
        identity = guard.owner.split("/")[1]
        while not any(event["kind"] == "seat.returned"
                      for event in journal.replay(str(Path.cwd()), "council", identity)):
            await asyncio.sleep(.02)
        await stop()
    return reply

async def pause_at_seal(self, command, kind, body, **kwargs):
    if self.category == "council" and kind == "round.sealed":
        if cut == "before-final-seal" and body["round"] == 2:
            await stop()
        if cut == "between-rounds" and body["round"] == 1:
            await record(self, command, kind, body, **kwargs)
            await stop()
    return await record(self, command, kind, body, **kwargs)

if cut == "after-settlement":
    council._ask = pause_after_settlement
else:
    JournalWriter.record = pause_at_seal
main()
"""


@pytest.mark.parametrize("cut", ["after-settlement", "between-rounds", "before-final-seal"])
def test_pooled_council_retains_paid_attempts_across_coordinator_death(tmp_path, cut):
    from llmcore.api import LLMCore

    from wairu.sessions.journal import SessionJournal

    if not getattr(LLMCore, "supports_guarded_chat_pools", False):
        pytest.skip("requires llmcore guarded pools")
    pytest.importorskip("openai")
    calls = []
    rounds = 1 if cut == "after-settlement" else 2

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, wire))
            assert wire["stream"] and wire["stream_options"] == {"include_usage": True}
            if self.path == "/primary/v1/chat/completions":
                body, mime, status = b'{"error":{"message":"Rate limit"}}', "application/json", 429
            else:
                assert self.path == "/v1/chat/completions"
                model = wire["model"]
                ballot = {"choice": "A", "rationale": "Fixture vote.", "strongest_objection": "Cost.",
                          "verification": "Repeat the check."}
                header = {"id": "vote", "object": "chat.completion.chunk", "created": 1, "model": model}
                frames = [
                    {**header, "choices": [{"index": 0, "delta": {"content": json.dumps(ballot)},
                                             "finish_reason": "stop"}]},
                    {**header, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 8,
                                                       "total_tokens": 18}},
                ]
                body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
                mime, status = "text/event-stream", 200
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            if status == 429:
                self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = tmp_path / "council.toml"
        config.write_text(
            '[llmcore]\ndefault_provider="deepseek"\ndefault_model="deepseek-chat"\n'
            '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
            f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
            f'[providers.deepseek]\ntype="deepseek"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
            'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_KEY"\nthinking="disabled"\n'
            f'[providers.primary]\ntype="deepseek"\nbase_url="http://127.0.0.1:{server.server_port}/primary/v1"\n'
            'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_KEY"\nthinking="disabled"\n'
            f'[providers.kimi]\ntype="kimi"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
            'default_model="moonshot-v1-8k"\napi_key_env_var="WAIRU_TEST_KEY"\nresponses_api="never"\n'
            '[routing.pools.review]\nstrategy="priority"\ntargets=["primary:deepseek-chat","kimi:moonshot-v1-8k"]\n'
        )
        env = {
            "PATH": os.environ["PATH"], "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "WAIRU_TEST_KEY": "loopback-only", "HF_HUB_OFFLINE": "1", "WAIRU_TEST_COUNCIL_CUT": cut,
            "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1",
            **({"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}),
        }
        entry = "from wairu.cli.main import main; main()"
        args = ["--config", str(config)]

        def invoke(*options, error=None):
            result = subprocess.run([sys.executable, "-c", entry, *args, *options], cwd=tmp_path, env=env,
                                    capture_output=True, text=True, timeout=25)
            if error:
                assert result.returncode == 2 and error in result.stderr, result.stderr
                return None
            assert result.returncode == 0, (result.stdout, result.stderr)
            return json.loads(result.stdout)

        try:
            budget = invoke("budget", "create", "--usd", "2", "--max-output-tokens", "100")["budget_id"]
            launch = [
                "council", "run", "--question", "Choose?", "--option", "A", "--option", "B",
                "--seat", "pooled=pool:review", "--seat", "exact=deepseek/deepseek-chat",
                "--budget", budget, "--guarded-stream", "--max-rounds", str(rounds),
            ]
            with subprocess.Popen([sys.executable, "-c", CUT, *args, *launch], cwd=tmp_path, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
                try:
                    deadline = time.monotonic() + 25
                    while not (tmp_path / "council-cut").exists():
                        if process.poll() is not None:
                            pytest.fail(process.stdout.read().decode())
                        assert time.monotonic() < deadline, cut
                        time.sleep(.02)
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=10)
            journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
            [identity] = journal.streams(str(tmp_path), "council")
            council = identity["id"]
            partial = invoke("council", "show", council)
            assert partial["status"] == "incomplete"
            assert partial["events"][0]["body"]["version"] == 13
            balance = invoke("budget", "show", budget, "--attempts")
            initial_sends = len(calls)
            assert len(balance["attempts"]) == initial_sends and balance["held"] > 0
            charges = partial["pending_round_charges"]
            pooled_charges = [row for row in charges if "/seat/pooled" in row["owner"]]
            resume = ["council", "resume", council]
            if cut == "after-settlement":
                winner = next(row for row in pooled_charges if row["state"] == "settled")
                [unconfirmed] = partial["unconfirmed"]
                assert unconfirmed["seat"] == "pooled"
                assert {row["state"] for row in pooled_charges} == {"unknown", "settled"}
                invoke(*resume, error="unconfirmed outcome")
                config_before = config.read_text()
                options = [
                    "--retry-unknown-at", str(partial["through_seq"]),
                    "--retry-request", str(unconfirmed["started_seq"]),
                ]
                try:
                    config.write_text(config_before + "max_attempts=1\n")
                    invoke(*resume, *options, error="routes changed")
                finally:
                    config.write_text(config_before)
                assert len(calls) == initial_sends
                result = invoke(*resume, *options)
                retried = next(seat for seat in result["seats"] if seat["seat"] == "pooled")
                assert retried["attempt"] == 2 and retried["pool_spend"]["attempt"] != winner["id"]
                assert retried["budget_owner"].endswith("/attempt/2")
                assert next(wire for path, wire in calls if path == "/primary/v1/chat/completions") == calls[-2][1]
                assert next(wire for _, wire in calls if wire["model"] == "moonshot-v1-8k") == calls[-1][1]
            elif cut == "between-rounds":
                assert not partial["unconfirmed"] and not charges
                seal = partial["events"][-1]
                assert seal["kind"] == "round.sealed" and seal["body"]["round"] == 1
                result = invoke(*resume)
                assert result["rounds"][0] == seal["body"]["decision"]
                assert {json.loads(wire["messages"][-1]["content"])["question"] for _, wire in calls[initial_sends:]} == {"Choose?"}
                assert all("previous_round" in json.loads(wire["messages"][-1]["content"]) for _, wire in calls[initial_sends:])
            else:
                winner = next(row for row in pooled_charges if row["state"] == "settled")
                assert not partial["unconfirmed"]
                assert partial["active"]["round"] == 2

                def set_tariff(revision):
                    with journal.transaction(write=True) as db:
                        db.execute(
                            "UPDATE spend_attempts SET quote=json_set(quote,'$.price_revision',?) WHERE attempt=?",
                            (revision, winner["id"]),
                        )

                set_tariff("changed-after-ballot")
                try:
                    invoke(*resume, error="recorded pool tariff")
                finally:
                    set_tariff(winner["quote"]["price_revision"])
                assert len(calls) == initial_sends
                assert invoke("council", "show", council)["through_seq"] == partial["through_seq"]
                result = invoke(*resume)
                assert len(calls) == initial_sends
            assert result["recommendation"] == "A" and len(result["rounds"]) == rounds
            final_balance = invoke("budget", "show", budget, "--attempts")
            assert final_balance["attempts"][:initial_sends] == balance["attempts"]
            sends = len(calls)
            assert invoke("council", "show", council) == result == invoke(*resume)
            assert len(calls) == sends
        finally:
            server.shutdown()
            thread.join()
