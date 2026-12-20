"""Exercise installed guarded coding recovery across the ledger and session writes."""

import asyncio
import importlib.util
import json
import os
import selectors
import shlex
import subprocess
import sys
import threading
import time
import zlib
from contextlib import asynccontextmanager, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest


@contextmanager
def guarded_coding(tmp_path, provider, model, *, pool=False, preview_release=None, structured=False,
                   structured_cutoff=False, respond=None, settings="", primary_serves=False, verifier=None,
                   grouped_edit=False):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_saved_guarded_streams", False):
        pytest.skip("requires llmcore saved guarded streams")
    if pool and not getattr(LLMCore, "supports_guarded_chat_pools", False):
        pytest.skip("requires llmcore saved guarded pools")
    pytest.importorskip("openai")

    original = "answer = 0\n"
    updated = "answer = 1\n"
    source = tmp_path / "fixture.py"
    source.write_text(original)
    calls = []
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(("GET", self.path))
            self.send_error(501)

        def do_POST(self):
            requests.append(("POST", self.path))
            if self.path == "/v1/tokenizers/estimate-token-count" and (provider == "kimi" or pool):
                self.send_error(404)
                return
            assert self.path == "/v1/chat/completions"
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(wire)
            if respond is not None:
                respond(self, wire)
                return
            assert wire["stream"] is True and wire["stream_options"] == {"include_usage": True}
            if pool and wire["model"] == "deepseek-chat" and not primary_serves:
                body = b'{"error":{"message":"Rate limit","type":"rate_limit_error"}}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Retry-After", "90")
                self.end_headers()
                self.wfile.write(body)
                return
            assert wire["model"] in ({model, "deepseek-chat"} if primary_serves else {model})
            assert wire.get("max_completion_tokens", wire.get("max_tokens")) == 100
            header = {"id": "native", "object": "chat.completion.chunk", "created": 1, "model": wire["model"]}

            def chunk(delta, finish=None):
                return {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            feedback = [message for message in wire["messages"] if message["role"] == "tool"]
            query = next(message["content"] for message in reversed(wire["messages"]) if message["role"] == "user")
            first_answer = '{"ok":false}' if structured_cutoff else '{"ok":"yes"}'
            if structured and query.startswith("The previous final answer did not satisfy"):
                assert not wire.get("tools")
                assert any(message.get("content") == first_answer for message in wire["messages"])
                assert ("output limit" in query) is structured_cutoff
                frames = [chunk({"content": '{"ok":true}'}, "stop")]
            elif "Check the budget again." in query:
                assert "Keep other files untouched." in query
                frames = [chunk({"content": "Budget still active."}, "stop")]
            elif feedback and feedback[-1]["tool_call_id"] == "edit" and verifier:
                frames = [
                    chunk({"tool_calls": [{"index": 0, "id": "verify", "type": "function", "function": {
                        "name": "run_command", "arguments": json.dumps({"command": verifier}),
                    }}]}),
                    chunk({}, "tool_calls"),
                ]
            elif feedback:
                assert feedback[-1]["tool_call_id"] == ("verify" if verifier else "edit")
                if grouped_edit and "Editor buffer differs" in feedback[-1]["content"]:
                    assert source.read_text() == original
                    result = "The editor buffer has unsaved changes."
                else:
                    assert source.read_text() == updated
                    result = first_answer if structured else "Updated the fixture."
                frames = [chunk({"content": result}, "length" if structured_cutoff else "stop")]
            else:
                edit = {"path": "fixture.py", "edits": [{"old": original, "new": updated}]}
                if grouped_edit:
                    from wairu.plugins.text_edits import byte_revision
                    from wairu.sessions.batch_patch import PATCH_FILES

                    tool = PATCH_FILES
                    args = json.dumps({"files": [{**edit, "expected_revision": byte_revision(original.encode())}]})
                else:
                    tool, args = "edit_file", json.dumps(edit)
                middle = len(args) // 2
                frames = [
                    chunk({"content": "Preparing the edit."}),
                    chunk({"tool_calls": [{"index": 0, "function": {"arguments": args[:middle]}}]}),
                    chunk({"tool_calls": [{"index": 0, "id": "edit", "type": "function",
                                           "function": {"name": tool, "arguments": args[middle:]}}]}),
                    chunk({}, "tool_calls"),
                ]
            frames.append({**header, "choices": [], "usage": {
                "prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21,
            }})
            if preview_release is not None and not feedback:
                frames[:1] = [
                    chunk({"content": "<Thi"}),
                    chunk({"content": "NK>fixture-private-reasoning</th"}),
                    chunk({"content": "ink>Preparing the edit."}),
                ]
            body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if preview_release is not None and not feedback:
                third = body.split(b"\n\n", 3)
                self.wfile.write(b"\n\n".join(third[:3]) + b"\n\n")
                self.wfile.flush()
                assert preview_release.wait(25)
                body = third[3]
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
        f'{settings}'
    )
    if pool:
        with config.open("a") as stream:
            stream.write(
                f'\n[providers.deepseek-primary]\ntype="deepseek"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
                'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\nthinking="disabled"\n'
                '[routing.pools.review]\ntargets=["deepseek-primary:deepseek-chat","kimi:moonshot-v1-8k"]\n'
                'strategy="priority"\n'
            )
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "TMPDIR": str(scratch), "PYTHONDONTWRITEBYTECODE": "1",
        "WAIRU_TEST_LOCAL_KEY": "loopback-only", "HF_HUB_OFFLINE": "1",
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost", "TERM": "xterm-256color",
        **({"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}),
        **({"TIKTOKEN_CACHE_DIR": os.environ["TIKTOKEN_CACHE_DIR"]} if "TIKTOKEN_CACHE_DIR" in os.environ else {}),
    }
    entry = "from wairu.cli.main import main; main()"
    exe = [sys.executable, "-c", entry, "--config", str(config)]

    def cli(*args, expected=0, error=None, timeout=30):
        result = subprocess.run(
            [*exe, *args], cwd=tmp_path, env={**env, "COLUMNS": "160"},
            capture_output=True, text=True, timeout=timeout,
        )
        assert result.returncode == expected, (result.stdout, result.stderr)
        if error:
            assert error in result.stderr, result.stderr
            return None
        return json.loads(result.stdout)

    try:
        yield SimpleNamespace(
            root=tmp_path, exe=exe, env=env, cli=cli, calls=calls, requests=requests,
            source=source, original=original, updated=updated, config=config,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_last_round_argument_correction_uses_the_original_guarded_budget(tmp_path):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    def respond(handler, wire):
        messages = wire["messages"]
        feedback = [message for message in messages if message["role"] == "tool"]
        correction = "Send one corrected native tool call" in json.dumps(messages)
        if feedback:
            assert not wire.get("tools") and feedback[-1]["tool_call_id"] == "corrected"
            delta, finish = {"content": "Updated the fixture."}, "stop"
        else:
            assert wire.get("tools")
            edit = {"new": "answer = 1"}
            if correction:
                assert "edits[0].old" in json.dumps(messages)
                edit["old"] = "answer = 0"
            delta, finish = {"tool_calls": [{
                "index": 0, "id": "corrected" if correction else "rejected", "type": "function", "function": {
                    "name": "edit_file", "arguments": json.dumps({"path": "fixture.py", "edits": [edit]}),
                },
            }]}, "tool_calls"
        header = {"id": "boundary", "object": "chat.completion.chunk", "model": wire["model"], "created": 1}
        frames = [
            {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**header, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            {**header, "choices": [], "usage": {"prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21}},
        ]
        data = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", respond=respond) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        args = ["--engine", "lite", "--allowed-tools", "edit_file", "--max-tool-rounds", "1", "--output-format", "json"]
        result = harness.cli(*args, "--budget", budget, "--record-turn", "-p", "Set the fixture answer to one.")
        assert result["response"] == "Updated the fixture." and result["tokens_used"] == 63
        assert harness.source.read_text() == harness.updated and len(harness.calls) == 3
        spending = harness.cli("budget", "show", budget, "--attempts")
        assert spending["held"] == 0 and [row["state"] for row in spending["attempts"]] == ["settled"] * 3
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        turn = CodingReceipts(journal, str(tmp_path), result["turn_id"])
        turn.load()
        assert turn.boundary_argument_repair_step == 1 and set(turn.steps) == {0, 1, 2}
        assert len(turn.effects) == 1
        assert {row["spend"]["attempt"] for row in turn.steps.values()} == {row["id"] for row in spending["attempts"]}


@pytest.mark.parametrize("use_pool", [False, True])
@pytest.mark.parametrize("structured_cutoff", [False, True])
def test_structured_repair_is_charged_to_the_same_guarded_turn(tmp_path, use_pool, structured_cutoff):
    provider, model = ("kimi", "moonshot-v1-8k") if use_pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=use_pool, structured=True,
                        structured_cutoff=structured_cutoff) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        if use_pool:
            harness.cli("swarm", "capacity", "set", "kimi-team", "--limit", "1", "kimi")
        route = ["--pool", "review"] if use_pool else ["--provider", provider, "--model", model]
        schema = tmp_path / "response.json"
        schema.write_text('{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}')
        result = harness.cli(*route, "--budget", budget, "--engine", "lite", "--allowed-tools", "edit_file",
                             "--record-turn", "--response-schema", str(schema), "--output-format", "json",
                             "-p", "Set the fixture answer to one.")
        assert result["structured_response"] == {"ok": True}
        assert result["response_validation"]["repair_attempts"] == 1
        assert harness.source.read_text() == harness.updated
        assert sum(message["role"] == "tool" for message in harness.calls[-1]["messages"]) == 1
        spending = harness.cli("budget", "show", budget, "--attempts")
        settled = [entry for entry in spending["attempts"] if entry["state"] == "settled"]
        unknown = [entry for entry in spending["attempts"] if entry["state"] == "unknown"]
        rate_limited = [call for call in harness.calls if use_pool and call["model"] == "deepseek-chat"]
        assert len(settled) == 3
        assert len(unknown) == len(rate_limited)
        assert all(entry["quote"]["configured_instance"] == "deepseek-primary" for entry in unknown)
        assert spending["held"] == sum(entry["ceiling"] for entry in unknown)
        assert {entry["owner"] for entry in spending["attempts"]} == {f"coding/{result['turn_id']}"}
        if structured_cutoff:
            from wairu.sessions.coding_receipts import CodingReceipts
            from wairu.sessions.journal import SessionJournal

            journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
            turn = CodingReceipts(journal, str(tmp_path), result["turn_id"])
            turn.load()
            assert turn.steps[1]["stream_finish_reason"] == "length"
            assert turn.response_repair == {"step": 2, "reason": "output_limit"}
            assert len(turn.results) == 1
        if use_pool:
            from wairu.sessions.journal import SessionJournal

            journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
            with journal.transaction() as db:
                tickets = db.execute("SELECT provider,state FROM swarm_slots WHERE batch=?", (result["turn_id"],))
                assert [tuple(ticket) for ticket in tickets] == [("kimi", "completed")] * 3


def test_jsonl_projects_live_guarded_text_and_replays_the_committed_turn(tmp_path):
    from llmcore.routing.observations import AttemptObservation

    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.recorded_provider import read_turn_attempts
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.trace import inspect_trace

    release = threading.Event()
    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", preview_release=release) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        harness.cli("swarm", "capacity", "set", "team", "--limit", "1", "deepseek", "review-alias")
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        scheduler = RouteScheduler(journal, str(tmp_path))
        peer = JournalWriter(journal, str(tmp_path), "peer", "swarm")
        args = [
            "--engine", "lite", "--provider", "deepseek", "--model", "deepseek-chat",
            "--allowed-tools", "edit_file", "--output-format", "jsonl",
        ]
        # Exercise both Python-level and original file-descriptor writes after admission.
        entry = """
import os
from wairu.cli.commands import print_cmd
from wairu.cli.main import main
create = print_cmd._create_llmcore
async def noisy(*args, **kwargs):
    print("python plugin chatter")
    os.write(1, b"native plugin chatter\\n")
    return await create(*args, **kwargs)
print_cmd._create_llmcore = noisy
main()
"""
        exe = [*harness.exe[:2], entry, *harness.exe[3:]]
        trace = tmp_path / "guarded.jsonl"
        command = [*exe, *args, "--record-turn", "--budget", budget, "--trace-file", str(trace),
                   "-p", "Set the fixture answer to one."]
        with peer.claim():
            scheduler.start_generation(peer.id, 1)
            member = scheduler.bind(peer.id, 1, 1, time.time() + 30)
            assert scheduler.poll("peer-slot", member, "review-alias", "other-model") == 0
            with subprocess.Popen(command, cwd=tmp_path, env=harness.env, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE) as child:
                prefix = bytearray()
                try:
                    deadline = time.monotonic() + 20
                    while scheduler.capacities()[0]["queued"] != 1:
                        assert child.poll() is None and time.monotonic() < deadline
                        time.sleep(.025)
                    assert harness.calls == []
                    assert harness.cli("budget", "show", budget, "--attempts")["attempts"] == []
                    scheduler.finish("peer-slot", "completed")
                    with selectors.DefaultSelector() as ready:
                        ready.register(child.stdout, selectors.EVENT_READ)
                        deadline = time.monotonic() + 20
                        markers = [b"Preparing the edit."]
                        if hasattr(AttemptObservation, "budget_admission_ns"):
                            markers.append(b'"budget_admission"')
                        while any(marker not in prefix for marker in markers):
                            assert ready.select(max(0, deadline - time.monotonic())), bytes(prefix)
                            fragment = os.read(child.stdout.fileno(), 8192)
                            if not fragment:
                                break
                            prefix.extend(fragment)
                    assert scheduler.capacities()[0]["active"] == 1
                    observed_calls = len(harness.calls)
                    observed_file = harness.source.read_text()
                finally:
                    scheduler.finish("peer-slot", "completed")
                    release.set()
                    rest, stderr = child.communicate(timeout=30)
        assert child.returncode == 0, (prefix, rest, stderr)
        assert b"Preparing the edit." in prefix
        assert observed_calls == 1 and observed_file == harness.original
        assert b"python plugin chatter" in stderr and b"native plugin chatter" in stderr
        output = bytes(prefix) + rest
        assert b"fixture-private-reasoning" not in output
        frames = [json.loads(line) for line in output.splitlines()]
        assert [frame["seq"] for frame in frames] == list(range(1, len(frames) + 1))
        assert [frame for frame in frames if frame["type"] == "result"] == [frames[-1]]
        terminal = frames[-1]
        assert terminal["result"]["response"] == "Updated the fixture."
        assert terminal["exit_code"] == 0 and terminal["replayed"] is False
        turn = terminal["turn_id"]
        saved = {event["seq"]: event for event in journal.replay(str(tmp_path), "coding", turn)}
        if hasattr(AttemptObservation, "budget_admission_ns"):
            attempts = read_turn_attempts(journal, str(tmp_path), turn, include_headless=True)["requests"]
            timings = [request["provider_outcome"]["routes"][0]["budget_admission"]
                       for request in sorted(attempts, key=lambda request: request["request_sequence"])]
            trace_admissions = [attempt["budget_admission_ns"] for attempt in inspect_trace(trace)["provider_attempts"]]
            assert len(timings) == 2 and all(timing["state"] == "admitted" for timing in timings)
            assert [timing["elapsed_ns"] for timing in timings] == trace_admissions
            assert any(frame.get("budget_admission") == timings[0] for frame in frames)
            assert all("budget_admission" not in frame for frame in frames if frame.get("activity") == "waiting_for_route")
        [proposed] = [frame for frame in frames if frame["type"] == "tool.proposed"]
        [settled] = [frame for frame in frames if frame["type"] == "tool.settled"]
        assert proposed["call_id"] == settled["call_id"] == "edit"
        assert proposed["step"] == settled["step"] == 0
        assert saved[proposed["at"]]["body"]["calls"][0]["id"] == proposed["call_id"]
        assert saved[settled["at"]]["kind"] == "tool.result"
        assert all(frame.get("attempt_at") in saved for frame in frames if frame["type"] == "response.delta")

        replay = subprocess.run([*harness.exe, *args, "--resume-turn", turn], cwd=tmp_path, env=harness.env,
                                capture_output=True, check=True, timeout=30)
        loaded = [json.loads(line) for line in replay.stdout.splitlines()]
        assert all(frame["replayed"] for frame in loaded[1:])
        assert all(frame["type"] != "response.delta" for frame in loaded)
        assert loaded[-1]["result"] == terminal["result"]
        assert [(frame["type"], frame["at"]) for frame in loaded[1:-1]] == [
            (frame["type"], frame["at"]) for frame in frames if "at" in frame
        ]
        assert len(harness.calls) == 2 and harness.source.read_text() == harness.updated
        with journal.transaction() as db:
            states = [row[0] for row in db.execute("SELECT state FROM swarm_slots WHERE batch=? ORDER BY seq", (turn,))]
        assert states == ["completed", "completed"]


@pytest.mark.parametrize("budgeted", [True, False], ids=["guarded", "ordinary"])
def test_avui_cancels_a_recorded_turn_while_another_model_holds_the_shared_slot(tmp_path, budgeted):
    pytest.importorskip("avui")
    from llmcore.api import LLMCore

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler

    if not budgeted and not getattr(LLMCore, "supports_scheduled_recorded_streams", False):
        pytest.skip("requires llmcore scheduled recorded streams")
    with guarded_coding(tmp_path, "deepseek", "deepseek-chat") as harness:
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"] if budgeted else None
        cli("swarm", "capacity", "set", "team", "--account", "--limit", "1", "deepseek", "other-alias")
        workspace = str(tmp_path)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        scheduler = RouteScheduler(journal, workspace)
        peer = JournalWriter(journal, workspace, "peer", "swarm")

        def cancel_queued():
            assert harness.calls == []
            if budgeted:
                assert cli("budget", "show", budget, "--attempts")["attempts"] == []
            return b"/cancel\r"

        with peer.claim():
            scheduler.start_generation(peer.id, 1)
            member = scheduler.bind(peer.id, 1, 1, time.time() + 30)
            assert scheduler.poll("occupied", member, "other-alias", "other-model") == 0
            run_terminal_case(
                [*harness.exe, "run", "--engine", "lite", "--tui-backend", "avui",
                 "--provider", "deepseek", "--model", "deepseek-chat",
                 "--record-turns", "--session", "owner", *(["--budget", budget] if budgeted else [])],
                harness.env,
                [(b"Enter sends", b"Set the fixture answer to one.\r"),
                 (lambda: scheduler.capacities()[0]["queued"] == 1, cancel_queued),
                 (b"Turn cancelled and archived", b"/quit\r")],
                cwd=tmp_path, dimensions=(28, 115), line_input=False,
            )
            [group] = scheduler.capacities()
            assert (group["active"], group["queued"]) == (1, 0)
            scheduler.finish("occupied", "completed")
        [entry] = journal.streams(workspace, "coding")
        receipts = CodingReceipts(journal, workspace, entry["id"], parent="owner")
        receipts.load()
        assert receipts.cancelled and receipts.archived
        assert receipts.archived["unconfirmed"]["model_step"] is None
        proof = {"source": "spend_ledger" if budgeted else "capacity_queue",
                 "step": 0, "attempt_sequence": receipts.provider_attempt["sequence"]}
        assert receipts.archived["provider_not_sent"] == proof
        recovery = cli("turn", "recovery", receipts.id, "--json")
        assert recovery["phase"] == "archived" and recovery["provider_not_sent"] == proof
        assert "unconfirmed_model_step" not in recovery
        assert harness.calls == [] and harness.source.read_text() == harness.original
        if budgeted:
            assert cli("budget", "show", budget, "--attempts")["attempts"] == []
        with journal.transaction() as db:
            [state] = db.execute("SELECT state FROM swarm_slots WHERE batch=?", (receipts.id,))
        assert state[0] == "cancelled"


async def test_native_recorded_schedule_opens_the_adapter_only_after_consumption():
    from llmcore.api import LLMCore
    from llmcore.routing.scheduling import call_provider

    if not getattr(LLMCore, "supports_scheduled_recorded_streams", False):
        pytest.skip("requires llmcore scheduled recorded streams")
    actions = []

    class Schedule:
        @asynccontextmanager
        async def slot(self, provider, model):
            assert (provider, model) == ("instance", "model")
            actions.append("admit")
            try:
                yield
            finally:
                actions.append("release")

    async def adapter(**kwargs):
        assert kwargs == {"model": "model", "stream": True}
        actions.append("sdk open")

        async def response():
            try:
                yield "one"
                await asyncio.Future()
            finally:
                actions.append("sdk close")

        return response()

    provider = SimpleNamespace(chat_completion=adapter)
    kwargs = {"schedule": Schedule(), "model": "model", "instance": "instance", "stream": True,
              "deferred_stream_open": True}
    untouched = await call_provider(provider, **kwargs)
    await untouched.aclose()
    assert actions == []

    source = await call_provider(provider, **kwargs)
    assert await anext(source) == "one" and actions == ["admit", "sdk open"]
    await source.aclose()
    assert actions == ["admit", "sdk open", "sdk close", "release"]


@pytest.mark.parametrize(("capacity", "interrupt"), [
    ("route", False), ("account", False), ("route", True),
], ids=["route", "account", "interrupted-route"])
def test_headless_distinguishes_route_wait_from_reasoning_and_text(tmp_path, capacity, interrupt):
    from llmcore.api import LLMCore
    from llmcore.routing.context_manifest import AttemptContextPolicy

    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.recorded_provider import read_turn_attempts
    from wairu.sessions.swarm_scheduling import RouteScheduler

    if not hasattr(AttemptContextPolicy, "stream_activity_observer") or not getattr(
        LLMCore, "supports_scheduled_recorded_streams", False,
    ):
        pytest.skip("requires scheduled native stream activity")
    begin_payload, release = threading.Event(), threading.Event()
    private = "Retain no reasoning text from this fixture."

    def respond(request, wire):
        assert wire["stream"] is True
        header = {"id": "progress", "object": "chat.completion.chunk", "created": 1, "model": wire["model"]}

        def frame(delta, finish=None):
            return f"data: {json.dumps({**header, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n".encode()

        reason = frame({"role": "assistant", "reasoning_content": private})
        tail = frame({"content": "Answer arrived."}, "stop") + b"data: [DONE]\n\n"
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Content-Length", str(len(reason) + len(tail)))
        request.end_headers()
        request.wfile.flush()
        assert begin_payload.wait(20)
        request.wfile.write(reason)
        request.wfile.flush()
        assert release.wait(20)
        with suppress(BrokenPipeError, ConnectionResetError):
            request.wfile.write(tail)

    capture = tmp_path / "progress.jsonl"

    def progress_rows():
        return [row for line in capture.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")
                if (row := json.loads(line))["type"] == "model.progress"]

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    scheduler = RouteScheduler(journal, workspace)
    holder = JournalWriter(journal, workspace, "peer", "swarm")
    with (
        guarded_coding(tmp_path, "deepseek", "deepseek-chat", settings="stream_tools=true\n", respond=respond) as harness,
        holder.claim(),
    ):
        if capacity == "account":
            scheduler.set_capacity("team", 1, ["deepseek", "peer-alias"], account=True)
            holder_route = "peer-alias", "peer-model"
        else:
            scheduler.set_route_limit("deepseek", "deepseek-chat", 1)
            holder_route = "deepseek", "deepseek-chat"
        scheduler.start_generation(holder.id, 1)
        ticket = scheduler.bind(holder.id, 1, 1, time.time() + 75)
        assert scheduler.poll("occupied", ticket, *holder_route) == 0
        with capture.open("wb") as output, subprocess.Popen(
            [*harness.exe, "--engine", "lite", "--record-turn", "--max-tool-rounds", "0",
             "--output-format", "jsonl", "-p", "Return an answer."],
            cwd=tmp_path, env=harness.env, stdout=output, stderr=subprocess.PIPE,
        ) as process:
            try:
                deadline = time.monotonic() + 45
                while len(queued := [row for row in progress_rows() if row.get("activity") == "waiting_for_route"]) < 2:
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
                earlier, waiting = queued[:2]
                assert waiting["route_wait"]["state"] == "queued"
                assert (waiting["route_wait"]["instance"], waiting["route_wait"]["model"]) == ("deepseek", "deepseek-chat")
                assert waiting["route_wait"]["wait_ms"] > earlier["route_wait"]["wait_ms"]
                assert "status_code" not in waiting and "since_payload_ms" not in waiting and harness.calls == []
                scheduler.finish("occupied", "completed")
                deadline = time.monotonic() + 15
                while not (headers := [row for row in progress_rows() if row.get("activity") == "awaiting_payload"]):
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
                assert headers[-1]["status_code"] == 200 and "first_payload" not in headers[-1]["client_timing"]
                begin_payload.set()
                while len(reasoning := [row for row in progress_rows() if row.get("activity") == "reasoning"]) < 2:
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
                first, later = reasoning[-2:]
                assert first["state"] == later["state"] == "waiting"
                assert first["status_code"] == later["status_code"] == 200
                assert first["stream_activity"]["reasoning_chunks"] == later["stream_activity"]["reasoning_chunks"] == 1
                assert "first_visible_ms" not in later and later["since_payload_ms"] > first["since_payload_ms"]
                assert first["route_wait"] == later["route_wait"]
                assert first["route_wait"]["state"] == "admitted"
                assert first["route_wait"]["wait_ms"] >= waiting["route_wait"]["wait_ms"]
                if interrupt:
                    [turn] = journal.streams(workspace, "coding")
                    recovery_arguments = (journal, workspace, turn["id"])
                    source = read_turn_attempts(*recovery_arguments, include_headless=True)["requests"][0]
                    assert source["provider_outcome"]["routes"][0]["client_timing"] == first["client_timing"]
                    process.kill()
                    assert process.wait(timeout=15) != 0
                    reopened = read_turn_attempts(*recovery_arguments, include_headless=True)["requests"][0]
                    assert reopened["state"] == "unconfirmed"
                    assert reopened["provider_outcome"] == source["provider_outcome"]
                else:
                    release.set()
                    assert process.wait(timeout=15) == 0, process.stderr.read()
            finally:
                begin_payload.set()
                release.set()
                if process.poll() is None:
                    process.kill()

    assert len(harness.calls) == 1
    if interrupt:
        assert private not in json.dumps(reopened) and private not in capture.read_text()
        return
    settled = progress_rows()[-1]
    assert settled["state"] == "wait_ended"
    if drain := settled.get("stream_drain"):
        assert settled["activity"] == "settling_reply"
        assert drain["at_ns"] <= drain["finish_ns"]
    else:
        assert settled["activity"] == "text"
    assert settled["elapsed_ms"] - settled["since_payload_ms"] > later["elapsed_ms"] - later["since_payload_ms"]
    [turn] = journal.streams(workspace, "coding")
    [attempt] = read_turn_attempts(journal, workspace, turn["id"], include_headless=True, include_usage=True)["requests"]
    [route] = attempt["provider_outcome"]["routes"]
    timing = route["client_timing"]
    assert timing == first["client_timing"] == settled["client_timing"]
    assert timing["first_payload"]["kinds"] == ["reasoning"]
    wait = timing["queue_wait"]
    assert wait["state"] == "admitted"
    assert wait["end_ns"] - wait["queued_ns"] >= waiting["route_wait"]["wait_ms"] * 1_000_000
    entered_at = route["dispatch_timing"]["adapter_entered_ns"]
    assert wait["end_ns"] <= entered_at < timing["first_payload"]["at_ns"] < attempt["first_stream_text_ns"]
    assert private not in capture.read_text()
    assert private not in json.dumps(attempt)


@pytest.mark.parametrize(("provider", "model", "scope"), [
    ("deepseek", "deepseek-chat", "read"),
    ("vllm", "qwen4", "read"),
    ("vllm", "qwen4", "stream_idle"),
])
def test_headless_progress_preserves_a_typed_timeout_after_headers(tmp_path, provider, model, scope):
    accepted, release = threading.Event(), threading.Event()

    def respond(request, wire):
        assert wire["stream"] is True
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.end_headers()
        request.wfile.flush()
        accepted.set()
        assert release.wait(20)

    settings = "stream_tools=true\n"
    if scope == "stream_idle":
        settings += "stream_idle_seconds=2\n"
    with guarded_coding(tmp_path, provider, model, settings=settings, respond=respond) as harness:
        provider_settings = f'timeout={30 if scope == "stream_idle" else 2}\n'
        if provider == "vllm":
            provider_settings += 'transport="httpx"\nfallback_context_length=32768\n'
        config = harness.config.read_text().replace('[wairu.protocol]', f'{provider_settings}[wairu.protocol]')
        harness.config.write_text(config)
        try:
            result = subprocess.run(
                [*harness.exe, "--engine", "lite", "--record-turn", "--max-tool-rounds", "0",
                 "--output-format", "jsonl", "-p", "Return an answer."],
                cwd=tmp_path, env=harness.env, capture_output=True, text=True, timeout=25,
            )
        finally:
            release.set()
        assert accepted.is_set() and len(harness.calls) == 1
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        [ended] = [row for row in rows if row.get("state") == "wait_ended"]
        assert ended["type"] == "model.progress" and ended["status_code"] == 200
        assert ended["activity"] == "awaiting_payload" and "since_payload_ms" not in ended
        assert ended["failure"] == {"kind": "transport_timeout", "timeout_scope": scope}
        assert rows[-1]["type"] == "result" and rows[-1]["exit_code"] == result.returncode != 0
        assert not any(row["type"] == "model.settled" for row in rows)


def test_disconnected_gzip_stream_keeps_its_observed_events_inspectable(tmp_path):
    message = "private response text"
    event = {"id": "fixture", "object": "chat.completion.chunk", "model": "deepseek-chat",
             "choices": [{"index": 0, "delta": {"content": message}, "finish_reason": None}]}
    frame = f"data: {json.dumps(event)}\n\n".encode()
    compressor = zlib.compressobj(wbits=31)
    part = compressor.compress(frame) + compressor.flush(zlib.Z_SYNC_FLUSH)
    unsent = compressor.compress(b"data: [DONE]\n\n") + compressor.flush()

    def respond(request, wire):
        assert wire["stream"] is True
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Content-Encoding", "gzip")
        request.send_header("Content-Length", str(len(part) + len(unsent)))
        request.end_headers()
        request.wfile.write(part)

    capture = tmp_path / "private.jsonl"
    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", settings="stream_tools=true\n",
                        respond=respond) as harness:
        result = subprocess.run(
            [*harness.exe, "--engine", "lite", "--record-turn", "--max-tool-rounds", "0",
             "--output-format", "jsonl", "--trace-file", str(capture), "--trace-http-bodies", "5", "-p", "Answer."],
            cwd=tmp_path, env=harness.env, capture_output=True, text=True, timeout=40,
        )
        assert result.returncode != 0 and len(harness.calls) == 1
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        assert rows[-1]["type"] == "result" and not any(row["type"] == "model.settled" for row in rows)
        report = harness.cli("trace", "wire-response", str(capture), "1.1")

    assert report["state"] == "readable" and report["body_state"] == "prefix"
    assert report["format"] == "chat_completions_sse" and report["content_encoding"] == "gzip"
    assert report["body_bytes"] == len(part) and report["decoded_bytes"] == len(frame)
    assert report["http_status"] == 200 and report["frames"] == 1 and report["done_frames"] == 0
    assert report["choices"][0]["content_bytes"] == len(message)
    assert "first_sse_text" in report["response_timing"] and message not in json.dumps(report)


def test_direct_vllm_service_advisory_defers_new_dispatch_and_keeps_unknown_spend(tmp_path):
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.recorded_provider import read_turn_attempts
    from wairu.sessions.swarm_scheduling import RouteScheduler

    def respond(request, wire):
        assert wire["stream"] is True
        body = b'{"error":{"message":"Service temporarily unavailable"}}'
        request.send_response(503)
        request.send_header("Content-Type", "application/json")
        request.send_header("Retry-After", "90")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    with guarded_coding(tmp_path, "vllm", "qwen4", settings="stream_tools=true\n", respond=respond) as harness:
        instance = "local-fixture"
        cards = tmp_path / "cards"
        cards.mkdir()
        (cards / "local-fixture.json").write_text(json.dumps({
            "provider": instance, "model_id": "qwen4", "model_type": "chat",
            "context": {"max_input_tokens": 32768, "max_output_tokens": 2048},
            "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
        }))
        config = harness.config.read_text().replace(
            "[wairu.protocol]", 'transport="httpx"\nfallback_context_length=32768\n[wairu.protocol]',
        ).replace('default_provider="vllm"', f'default_provider="{instance}"').replace("[providers.vllm]", f"[providers.{instance}]")
        harness.config.write_text(config + f"\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n")
        workspace = str(tmp_path)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        scheduler = RouteScheduler(journal, workspace)
        scheduler.set_route_limit(instance, "qwen4", 4)
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        command = [*harness.exe, "--engine", "lite", "--budget", budget, "--record-turn", "--max-tool-rounds", "0",
                   "--output-format", "jsonl", "-p"]
        result = subprocess.run([*command, "Return the first answer."], cwd=tmp_path, env=harness.env,
                                capture_output=True, text=True, timeout=25)
        assert result.returncode != 0 and len(harness.calls) == 1, result.stderr
        [turn] = journal.streams(workspace, "coding")
        [request] = read_turn_attempts(journal, workspace, turn["id"], include_headless=True)["requests"]
        assert request["provider_outcome"]["failure"] == {
            "kind": "service_error", "status_code": 503, "retry_after_ms": 90_000,
        }
        with journal.transaction() as db:
            cooled = db.execute("SELECT capacity,blocked_until,strikes FROM swarm_routes WHERE provider=?", (instance,)).fetchone()
        assert cooled["capacity"] == 4 and cooled["strikes"] == 0 and cooled["blocked_until"] > time.time()

        capture = tmp_path / "cooling.jsonl"
        with capture.open("wb") as stdout, subprocess.Popen(
            [*command, "Return the next answer."], cwd=tmp_path, env=harness.env, stdout=stdout, stderr=subprocess.PIPE,
        ) as waiting:
            try:
                deadline = time.monotonic() + 15
                while b'"waiting_for_route"' not in capture.read_bytes():
                    assert waiting.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
                [second] = [row for row in journal.streams(workspace, "coding") if row["id"] != turn["id"]]
                stop = harness.cli("turn", "cancel", second["id"], "--at", str(second["tail"]))
                assert waiting.wait(timeout=8) != 0
            finally:
                if waiting.poll() is None:
                    waiting.kill()
        assert len(harness.calls) == 1
        [cancelled] = [event for event in journal.events(workspace, "coding", second["id"])
                       if event["kind"] == "turn.cancelled"]
        assert cancelled["body"]["command_id"] == stop["command_id"]
        with journal.transaction() as db:
            queued = db.execute(
                "SELECT state,started_at FROM swarm_slots WHERE workspace=? AND batch=?", (workspace, second["id"]),
            ).fetchone()
        assert tuple(queued) == ("cancelled", None)
        spending = harness.cli("budget", "show", budget, "--attempts")
        [charge] = spending["attempts"]
        assert charge["state"] == "unknown" and spending["held"] == charge["ceiling"] > 0


def test_darwin_swarm_closes_a_stream_that_only_sends_keepalives(tmp_path):
    from benchmarks import replacement as fixture

    accepted, release = threading.Event(), threading.Event()

    def respond(request, wire):
        assert wire["stream"] is True
        assert wire["max_tokens"] == 1234
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.end_headers()
        accepted.set()
        with suppress(BrokenPipeError, ConnectionResetError):
            while not release.is_set():
                request.wfile.write(b": keepalive\n\n")
                request.wfile.flush()
                release.wait(0.15)

    with guarded_coding(
        tmp_path, "vllm", "qwen4", settings="stream_idle_seconds=2\nmax_output_tokens=1234\n", respond=respond,
    ) as harness:
        profile = harness.config.read_text().replace(
            "[wairu.protocol]", 'timeout=30\ntransport="httpx"\nfallback_context_length=32768\n[wairu.protocol]',
        )
        harness.config.write_text(profile + '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\n')
        fixture.git(tmp_path, "init", "-qb", "main")
        fixture.git(tmp_path, "add", "fixture.py")
        fixture.git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
        cli = harness.cli
        checkout = tmp_path.with_name(tmp_path.name + "-writer")
        assignment = cli("worktree", "create", str(checkout), "--target", "main", "--owns", "fixture.py")
        cli("swarm", "capacity", "set", "held-provider", "--limit", "1", "vllm")
        try:
            result = cli("swarm", "run", "--model", "vllm:qwen4", "--task", "Update the fixture.",
                         "--member-engine", "1=darwin", "--worktree", f"1={assignment['assignment']}",
                         "--require-edit", "1", "--member-timeout", "20")
        finally:
            release.set()
        assert accepted.is_set() and len(harness.calls) == 1
        [member] = result["members"]
        assert member["state"] == "failed" and member["result"]["recovery_state"] == "provider_outcome_unknown"
        [route_status] = result["routes"]
        assert route_status["active"] == 0 and route_status["requests"] == 1
        assert (checkout / "fixture.py").read_text() == harness.original
        timeline = cli("swarm", "timeline", result["batch_id"], "--member", "1")
        events = timeline["worker_events"]
        [attempt] = [event for event in events if event["kind"] == "attempt.started"]
        assert attempt["provider_diagnostics"]["failure"] == {"kind": "transport_timeout", "timeout_scope": "stream_idle"}
        [route] = attempt["provider_diagnostics"]["routes"]
        assert route["http"]["exchanges"][0]["status_code"] == 200
        assert not any(event["kind"] in ("attempt.settled", "tool.result") for event in events)


def test_guarded_swarm_records_a_sdk_disconnect_before_headers(tmp_path):
    pytest.importorskip("httpx2")
    model = "deepseek-chat"
    dropped = threading.Event()

    def respond(request, wire):
        assert wire["stream"] is True
        query = next(row["content"] for row in reversed(wire["messages"]) if row["role"] == "user")
        if "Disconnect this review" in query and not dropped.is_set():
            dropped.set()
            request.close_connection = True
            return
        assert "Finish the control review" in query or "Disconnect this review" in query
        header = {"id": "control", "object": "chat.completion.chunk", "created": 1, "model": model}
        frames = [
            {**header, "choices": [{"index": 0, "delta": {"content": "Control passed.\nGOAL_COMPLETE"},
                                   "finish_reason": "stop"}]},
            {**header, "choices": [], "usage": {"prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21}},
        ]
        body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    with guarded_coding(tmp_path, "deepseek", model, respond=respond) as harness:
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        result = cli("swarm", "run", "--budget", budget, "--model", f"deepseek:{model}",
                     "--task", "Disconnect this review", "--task", "Finish the control review", timeout=90)
        assert len(harness.calls) == 2
        assert [row["state"] for row in result["members"]] == ["failed", "completed"]
        report = cli("swarm", "timeline", result["batch_id"], "--member", "1")
        [attempt] = [item for item in report["worker_events"] if item["kind"] == "attempt.started"]
        diagnostics = attempt["provider_diagnostics"]
        assert diagnostics["failure"] == {"kind": "transport_connection"}
        [route] = diagnostics["routes"]
        assert route["outcome"] == "unconfirmed"
        assert route["http"]["exchanges"] == [{"exchange": 1, "outcome": "unconfirmed"}]
        charges = cli("budget", "show", budget, "--attempts")["attempts"]
        assert sorted(row["state"] for row in charges) == ["settled", "unknown"]
        batch = result["batch_id"]
        recovery = cli("swarm", "recovery", batch)
        [blocked, sibling] = recovery["workers"]
        assert blocked["pending_guarded_reply"] == {
            "generation": 1, "turn_id": attempt["turn_id"], "attempt_sequence": attempt["sequence"], "step": 0,
        }
        assert sibling["action"] is None and "pending_guarded_reply" not in sibling
        lookup, authorized = recovery["choices"]
        assert lookup["members"] == authorized["members"] == [1]
        assert not lookup["retry_unknown"] and authorized["retry_unknown"]
        assert len(harness.calls) == 2 and not recovery["blockers"]
        cli(*shlex.split(lookup["command"])[1:], expected=2, error="No saved provider reply for worker 1")
        assert len(harness.calls) == 2
        assert cli("swarm", "recovery", batch) == recovery
        assert cli("budget", "show", budget, "--attempts")["attempts"] == charges
        retried = cli(*shlex.split(authorized["command"])[1:])
        assert len(harness.calls) == 3
        assert retried["generation"] == 2
        assert [row["state"] for row in retried["members"]] == ["completed", "completed"]
        original = next(wire for wire in harness.calls if "Disconnect this review" in json.dumps(wire))
        assert original["messages"] == harness.calls[-1]["messages"]
        final_charges = cli("budget", "show", budget, "--attempts")["attempts"]
        assert final_charges[:len(charges)] == charges
        assert sorted(row["state"] for row in final_charges) == ["settled", "settled", "unknown"]
        cli(*shlex.split(authorized["command"])[1:], expected=2, error="Stale generation 1")
        assert len(harness.calls) == 3
        assert cli("budget", "show", budget, "--attempts")["attempts"] == final_charges
        done = cli("swarm", "recovery", batch)
        assert not done["choices"] and all("pending_guarded_reply" not in row for row in done["workers"])


@pytest.mark.parametrize("already_authorized", [False, True])
def test_vllm_retry_extends_read_timeout_for_only_the_pinned_feedback(tmp_path, already_authorized):
    import inspect

    from llmcore.api import LLMCore

    from benchmarks import replacement
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler

    if "http_read_timeout" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore request-scoped read timeout")

    def respond(request, wire):
        assert wire["stream"] is True
        feedback = [message for message in wire["messages"] if message["role"] == "tool"]
        if feedback:
            assert len(feedback) == 1 and "answer = 0" in feedback[0]["content"]
            answer = "The recovered file read shows answer = 0."
        else:
            answer = ("read", "read_file_lines", {"path": "fixture.py", "offset": 1, "limit": 1})
        mime, body = replacement.completion(wire, answer)
        encoded = body.encode()
        request.send_response(200)
        request.send_header("Content-Type", mime)
        request.send_header("Content-Length", str(len(encoded)))
        request.end_headers()
        if feedback:
            request.wfile.flush()
            time.sleep(1.6)
        with suppress(BrokenPipeError, ConnectionResetError):
            request.wfile.write(encoded)

    with guarded_coding(tmp_path, "vllm", "qwen4", settings="stream_tools=true\n", respond=respond) as harness:
        profile = harness.config.read_text().replace(
            "[wairu.protocol]", 'timeout=1\ntransport="httpx"\nfallback_context_length=32768\n[wairu.protocol]',
        )
        harness.config.write_text(profile)
        common = ["--engine", "lite", "--provider", "vllm", "--model", "qwen4",
                  "--allowed-tools", "read_file_lines", "--output-format", "jsonl"]

        def run(*args):
            process = subprocess.run([*harness.exe, *common, *args], cwd=tmp_path, env=harness.env,
                                     capture_output=True, text=True, timeout=30)
            return process, [json.loads(line) for line in process.stdout.splitlines()]

        first, journal_rows = run("--record-turn", "-p", "Read the fixture and report its answer.")
        assert first.returncode != 0, first.stderr
        [read] = [row for row in journal_rows if row["type"] == "tool.settled"]
        assert read["name"] == "read_file_lines" and read["ok"] and len(harness.calls) == 2
        turn = read["turn_id"]
        saved = harness.cli("turn", "show", turn)
        assert saved["provider_retry_eligible"] and saved["unsettled_model_step"] == 1
        if already_authorized:
            harness.cli("turn", "retry-provider", turn, "--at", str(saved["through_seq"]))
            saved = harness.cli("turn", "show", turn)
        def retry(at):
            return ["--resume-turn", turn, "--retry-provider-at", str(at), "--retry-read-timeout", "8"]

        harness.config.write_text(profile.replace('/v1"', '/different/v1"'))
        rejected, refused = run(*retry(saved["through_seq"]))
        assert rejected.returncode != 0 and len(harness.calls) == 2
        assert refused[-1]["state"] == "contract_changed"
        harness.config.write_text(profile)

        cursor = harness.cli("turn", "show", turn)["through_seq"]
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        if already_authorized:
            scheduler = RouteScheduler(journal, str(tmp_path))
            holder = JournalWriter(journal, str(tmp_path), "peer", "swarm")
            capture = tmp_path / "queued.jsonl"
            with holder.claim(), capture.open("wb") as output:
                scheduler.set_route_limit("vllm", "qwen4", 1)
                scheduler.start_generation(holder.id, 1)
                slot = scheduler.bind(holder.id, 1, 1, time.time() + 40)
                assert scheduler.poll("occupied", slot, "vllm", "qwen4") == 0
                with subprocess.Popen([*harness.exe, *common, *retry(cursor)], cwd=tmp_path, env=harness.env,
                                      stdout=output, stderr=subprocess.PIPE) as queued:
                    try:
                        deadline = time.monotonic() + 25
                        while b'"activity":"waiting_for_route"' not in capture.read_bytes():
                            assert queued.poll() is None and time.monotonic() < deadline
                            time.sleep(.025)
                        assert len(harness.calls) == 2
                    finally:
                        if queued.poll() is None:
                            queued.kill()
                        queued.communicate(timeout=10)
                        scheduler.finish("occupied", "completed")
            recovered, rows = run("--resume-turn", turn)
        else:
            recovered, rows = run(*retry(cursor))
        assert recovered.returncode == 0, recovered.stderr
        assert len(harness.calls) == 3 and harness.calls[1] == harness.calls[2]
        [live] = [row for row in rows if row["type"] == "model.started" and not row["replayed"]]
        assert live["step"] == 1 and live["http_read_timeout"] == 8
        assert all(row["replayed"] for row in rows if row["type"] == "tool.settled")
        assert rows[-1]["result"]["response"] == "The recovered file read shows answer = 0."
        events = journal.events(str(tmp_path), "coding", turn)
        [authorization] = [event for event in events if event["kind"] == (
            "attempt.retry_transport" if already_authorized else "attempt.owner_retry"
        )]
        assert authorization["body"]["http_read_timeout"] == 8
        capacity_retry = [event["body"]["http_read_timeout"] for event in events if event["kind"] == "attempt.capacity_retry"]
        assert capacity_retry == ([8] if already_authorized else [])


@pytest.mark.parametrize("capacity", ["account", "route"])
def test_recorded_avui_stream_and_headless_turns_share_one_slot(tmp_path, monkeypatch, capacity):
    pytest.importorskip("avui")
    from llmcore.api import LLMCore

    from benchmarks import replacement
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_http import inspect_http
    from wairu.sessions.trace_timeline import inspect_timeline

    if not getattr(LLMCore, "supports_scheduled_recorded_streams", False):
        pytest.skip("requires llmcore scheduled recorded streams")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    holding, release_buffer, release_stream = threading.Event(), threading.Event(), threading.Event()
    prefix = "Live review prefix."
    tail = " The stream finished."

    def respond(request, wire):
        prompt = wire["messages"][-1]["content"]
        if wire.get("stream"):
            assert "Review live capacity" in prompt
            envelope = {"id": "scheduled-stream", "object": "chat.completion.chunk", "created": 1, "model": wire["model"]}

            def data(content, reason=None):
                return f"data: {json.dumps({**envelope, 'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': reason}]})}\n\n"

            mime, start, end = "text/event-stream", data(prefix), data(tail, "stop") + "data: [DONE]\n\n"
        else:
            if "Hold the first slot" in prompt:
                holding.set()
                assert release_buffer.wait(90)
            else:
                assert "Finish after the stream" in prompt
            mime, end = replacement.completion(wire, "Buffered review finished.")
            start = ""
        body = (start + end).encode()
        request.send_response(200)
        request.send_header("Content-Type", mime)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        with suppress(BrokenPipeError, ConnectionResetError):
            if start:
                request.wfile.write(start.encode())
                request.wfile.flush()
                assert release_stream.wait(65)
                body = end.encode()
            request.wfile.write(body)

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", respond=respond) as harness:
        first, captures = tmp_path / "print-checkout", tmp_path / "traces"
        second = tmp_path / "terminal-checkout" if capacity == "account" else first
        for folder in {first, second, captures}:
            folder.mkdir()
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        if capacity == "account":
            harness.cli("swarm", "capacity", "set", "team", "--account", "--limit", "1", "deepseek")
        else:
            from wairu.sessions.swarm_scheduling import RouteScheduler

            RouteScheduler(journal, str(first)).set_route_limit("deepseek", "deepseek-chat", 1)
        children = []

        def launch(prompt):
            child = subprocess.Popen(
                [*harness.exe, "--engine", "lite", "--record-turn", "--output-format", "json", "-p", prompt],
                cwd=first, env=harness.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            children.append(child)
            return child

        def expect_queued(workspace, *, after=0):
            deadline = time.monotonic() + 20
            with journal.transaction() as db:
                while not (row := db.execute(
                    "SELECT generation FROM swarm_slots WHERE workspace=? AND state='queued' AND generation>?",
                    (str(workspace), after),
                ).fetchone()):
                    assert time.monotonic() < deadline
                    time.sleep(.025)
                return row["generation"]

        def finish(child):
            out, err = child.communicate(timeout=25)
            assert child.returncode == 0, err
            assert json.loads(out)["response"] == "Buffered review finished."

        try:
            holder = launch("Hold the first slot")
            assert holding.wait(25)
            argv = [*harness.exe, "run", "--engine", "lite", "--tui-backend", "avui"]
            with Peer([*argv, "--record-turns", "--session", "owner"], harness.env, second, 35,
                      tmp_path / "capacity-before-restart.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Review live capacity.\r")
                before_restart = expect_queued(second)
                peer.send(b"/status\r")
                peer.terminal("Provider capacity · deepseek:deepseek-chat · Queued".encode())
                if capacity == "account":
                    peer.terminal("Account group · team · 1/1 active · 1 queued".encode())
                assert len(harness.calls) == 1, "Opening a lazy stream spent a provider request while queued"
                peer.kill()
            [batch] = [row for row in journal.streams(str(second), "coding") if row["parent"] == "owner"]
            resume = [*argv, "--resume-turn", batch["id"], "--trace-dir", str(captures), "--trace-http"]
            with Peer(resume, harness.env, second, 90, tmp_path / "capacity.log", screen=True) as peer:
                expect_queued(second, after=before_restart)
                assert len(harness.calls) == 1
                release_buffer.set()
                finish(holder)
                peer.terminal(prefix.encode())
                peer.send(b"/status\r")
                peer.visible("Provider capacity · deepseek:deepseek-chat · Slot held",
                             "Current provider attempt · deepseek:deepseek-chat · Reading response stream")
                assert len(harness.calls) == 2
                peer.send(b"\x1b")
                waiter = launch("Finish after the stream")
                expect_queued(first)
                assert len(harness.calls) == 2 and harness.calls[1]["stream"] is True
                release_stream.set()
                peer.terminal(tail.strip().encode())
                peer.terminal(b"turn 1")
                finish(waiter)
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        finally:
            release_buffer.set()
            release_stream.set()
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=10)
        assert len(harness.calls) == 3
        events = journal.events(str(second), "coding", batch["id"])
        initial, resumed = [row for row in events if row["kind"] == "attempt.started"]
        assert initial["body"]["completion"]["tool_stream"] is resumed["body"]["completion"]["tool_stream"] is True
        assert initial["seq"] == before_restart
        assert events[-1]["body"]["response"] == prefix + tail
        with journal.transaction() as db:
            assert [row[0] for row in db.execute("SELECT state FROM swarm_slots ORDER BY seq")] == [
                "completed", "abandoned", "completed", "completed",
            ]
        [capture] = captures.glob("*.jsonl")
        report = inspect_trace(capture)
        assert report["provider_attempts"][0]["outcome"] == "returned"
        [exchange] = inspect_http(report, "1")["exchanges"]
        assert exchange["response"]["status_code"] == 200
        timeline = inspect_timeline([capture], journal=journal, workspace=str(second))
        [recovered] = [row for row in timeline["events"] if row["kind"] == "attempt.capacity_retry"]
        assert recovered["original_attempt_sequence"] == before_restart
        [settled_start] = [row for row in timeline["events"] if row["kind"] == "attempt.started" and "retry_sequence" in row]
        assert settled_start["prior_start_sequence"] == before_restart
        original = read_tool_inventory(journal, str(second), batch["id"], before_restart)
        assert (original["outcome"], original["outcome_sequence"]) == ("not sent", recovered["sequence"])


@pytest.mark.parametrize("capacity", ["account", "route"])
@pytest.mark.parametrize("cut", ["queued", "active"])
def test_recorded_turn_recovers_only_a_proved_capacity_wait(tmp_path, cut, capacity):
    from llmcore.api import LLMCore

    from benchmarks import replacement
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler

    if not getattr(LLMCore, "supports_scheduled_recorded_streams", False):
        pytest.skip("requires llmcore scheduled recorded streams")
    reached_provider, release_provider = threading.Event(), threading.Event()
    prompt = "Check whether the interrupted request can be recovered."

    def respond(request, wire):
        assert wire["messages"][-1]["content"] == prompt
        reached_provider.set()
        assert release_provider.wait(45)
        mime, body = replacement.completion(wire, "Recovered the queued request.")
        request.send_response(200)
        request.send_header("Content-Type", mime)
        request.send_header("Content-Length", str(len(body.encode())))
        request.end_headers()
        with suppress(BrokenPipeError, ConnectionResetError):
            request.wfile.write(body.encode())

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", respond=respond) as harness:
        workspace = str(tmp_path)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        scheduler = RouteScheduler(journal, workspace)
        if capacity == "account":
            scheduler.set_capacity("team", 1, ["deepseek"], account=True)
        else:
            scheduler.set_route_limit("deepseek", "deepseek-chat", 1)
        holder = JournalWriter(journal, workspace, "peer", "swarm")
        options = ["--engine", "lite", "--provider", "deepseek", "--model", "deepseek-chat", "--output-format", "json"]
        with holder.claim():
            if cut == "queued":
                scheduler.start_generation(holder.id, 1)
                member = scheduler.bind(holder.id, 1, 1, time.time() + 40)
                assert scheduler.poll("occupied", member, "deepseek", "deepseek-chat") == 0
            child = subprocess.Popen(
                [*harness.exe, *options, "--record-turn", "-p", prompt],
                cwd=tmp_path, env=harness.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                if cut == "active":
                    assert reached_provider.wait(30)
                else:
                    deadline = time.monotonic() + 30
                    with journal.transaction() as db:
                        while not db.execute("SELECT 1 FROM swarm_slots WHERE state='queued'").fetchone():
                            assert not reached_provider.is_set(), "Model called before the configured slot was free"
                            assert child.poll() is None and time.monotonic() < deadline
                            time.sleep(.025)
                    assert not reached_provider.is_set()
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=10)
                release_provider.set()
            if cut == "queued":
                scheduler.finish("occupied", "completed")

        assert len(harness.calls) == (1 if cut == "active" else 0)
        [turn] = journal.streams(workspace, "coding")
        initial = harness.cli("turn", "show", turn["id"])
        resume = [*options, "--resume-turn", turn["id"]]
        if cut == "active":
            assert initial["provider_retry_eligible"] and "provider_wait" not in initial
            assert harness.cli(*resume, expected=1)["state"] == "provider_outcome_unknown"
            assert len(harness.calls) == 1
            return

        assert initial["provider_wait"] == "capacity" and not initial["provider_retry_eligible"]
        result = harness.cli(*resume)
        assert result["response"] == "Recovered the queued request." and len(harness.calls) == 1
        events = journal.events(workspace, "coding", turn["id"])
        [first, second] = [row for row in events if row["kind"] == "attempt.started"]
        [retry] = [row for row in events if row["kind"] == "attempt.capacity_retry"]
        assert retry["body"]["attempt_sequence"] == first["seq"]
        assert second["body"]["owner_retry_sequence"] == retry["seq"]
        for field in ("replay_pin", "initial_input"):
            assert first["body"][field] == second["body"][field]
        assert harness.cli(*resume)["response"] == result["response"] and len(harness.calls) == 1


@pytest.mark.parametrize(("provider", "model", "scheduled", "explicit", "limit_source", "settings"), [
    ("deepseek", "deepseek-chat", True, False, None, ""),
    ("kimi", "moonshot-v1-8k", False, False, None, ""),
    ("openai", "gpt-4.1-mini", False, False, None, ""),
    ("openai", "gpt-4.1-mini", False, True, None, ""),
    ("openrouter", "z-ai/glm-5.3-flash", True, True, "openrouter_free_tier_per_minute", ""),
    ("openrouter", "z-ai/glm-5.3-flash", True, True, "upstream_provider_shared_pool", ""),
    ("openrouter", "z-ai/glm-5.3-flash", True, True, "upstream_provider_shared_pool",
     '[wairu.compaction]\nauto="literal"\nreactive=true\n'),
], ids=["scheduled-deepseek", "ungrouped-kimi", "buffered-openai", "explicit-buffered-openai",
        "openrouter-account", "openrouter-upstream", "openrouter-reactive"])
def test_headless_retries_an_http_429_on_native_tool_feedback(tmp_path, provider, model, scheduled, explicit, limit_source, settings):
    from benchmarks import replacement
    from wairu.host.client import connect_host
    from wairu.host.protocol import TURN_PROVIDER_CLIENT_TIMING, TURN_PROVIDER_PHASES, TURN_TOOLS_TRANSPORT
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    source = tmp_path / "fixture.py"
    feedback = []
    # An ungrouped OpenAI SDK client makes its normal two retries before
    # handing the error back. The host must account for all three requests.
    rejections = 1 if scheduled else 3

    def respond(request, wire):
        code, headers = 200, {}
        if any(row["role"] == "tool" for row in wire["messages"]):
            feedback.append((time.monotonic(), wire))
            assert source.read_text() == "answer = 1\n"
            if len(feedback) <= rejections:
                code, headers = 429, {"Retry-After": "1.1"}
                error = {"message": "Rate limit", "type": "rate_limit_error"}
                if limit_source:
                    error["metadata"] = {"limit_source": limit_source}
                mime, body = "application/json", json.dumps({"error": error})
            else:
                mime, body = replacement.completion(wire, "Finished after the cooldown.")
        else:
            args = {"path": "fixture.py", "edits": [{"old": "answer = 0\n", "new": "answer = 1\n"}]}
            mime, body = replacement.completion(wire, ("edit", "edit_file", args))
        data = body.encode()
        request.send_response(code)
        request.send_header("Content-Type", mime)
        request.send_header("Content-Length", str(len(data)))
        for name, value in headers.items():
            request.send_header(name, value)
        request.end_headers()
        request.wfile.write(data)

    with guarded_coding(tmp_path, provider, model, respond=respond, settings=settings) as harness:
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        workspace = str(tmp_path)
        scheduler = RouteScheduler(journal, workspace)
        if scheduled:
            if limit_source:
                scheduler.set_capacity("team", 1, [provider, "router-alias"], account=True)
            else:
                scheduler.set_capacity("team", 1, [provider])
        trace = tmp_path / "throttle.jsonl"
        selection = ["--provider", provider, "--model", model] if explicit else []
        process = subprocess.run([
            *harness.exe, "--engine", "lite", *selection, "--record-turn", "--allowed-tools", "edit_file",
            "--output-format", "jsonl", "--trace-file", str(trace), "--trace-http", "-p", "Set the answer to one.",
        ], cwd=tmp_path, env=harness.env, capture_output=True, text=True, timeout=35)
        assert process.returncode == 0, process.stderr
        frames = [json.loads(line) for line in process.stdout.splitlines()]
        [retry] = [frame for frame in frames if frame["type"] == "model.retry_scheduled"]
        assert retry["step"] == 1 and retry["status_code"] == 429
        assert frames[-1]["result"]["response"] == "Finished after the cooldown."
        assert len(harness.calls) == rejections + 2
        last_at, last_wire = feedback[-1]
        assert last_at - feedback[-2][0] >= 1.1
        assert all(wire == last_wire for _, wire in feedback[:-1])
        if limit_source:
            [group] = scheduler.capacities(account_only=True)
            assert ("blocked_until" in group) == (limit_source == "openrouter_free_tier_per_minute")
        [turn] = journal.streams(workspace, "coding")
        events = journal.events(workspace, "coding", turn["id"])
        assert sum(row["kind"] == "effect.started" for row in events) == 1
        [confirmed] = [row for row in events if row["kind"] == "attempt.throttled_retry"]
        assert confirmed["seq"] == retry["at"]
        original = confirmed["body"]["attempt_sequence"]
        rejected = read_tool_inventory(journal, workspace, turn["id"], original)
        [route] = rejected["provider_outcome"]["routes"]
        assert rejected["outcome"] == "rate limited" and rejected["outcome_sequence"] == confirmed["seq"]
        assert (route["instance"], route["status_code"], route["outcome"]) == (provider, 429, "failed")
        wire = route["http"]
        assert wire["state"] == "observed" and wire["missing"] == 0 and not wire["limited"]
        assert [(row["exchange"], row["status_code"]) for row in wire["exchanges"]] == [
            (index, 429) for index in range(1, rejections + 1)
        ]
        assert all(row["outcome"] in {"eof", "closed"} for row in wire["exchanges"])
        accepted = read_tool_inventory(journal, workspace, turn["id"], rejected["attempts"][-1]["sequence"])
        assert accepted["selected_step"] == rejected["selected_step"] == 1
        assert accepted["outcome"] == "reply recorded"
        success = accepted["provider_outcome"]["routes"][-1]
        assert success["outcome"] == "returned"
        [exchange] = success["http"]["exchanges"]
        assert exchange["status_code"] == 200 and exchange["outcome"] in {"eof", "closed"}

        async def inspect_rejected():
            async with connect_host(tmp_path, command=(*harness.exe, "host"), env=harness.env, read_only=True) as client:
                assert await client.turn_tools(turn["id"], attempt=original) == rejected
                client.hello["capabilities"].remove(TURN_TOOLS_TRANSPORT)
                legacy = await client.turn_tools(turn["id"], attempt=original)
                legacy_route, = legacy["provider_outcome"]["routes"]
                assert legacy_route == {key: value for key, value in route.items()
                                        if key not in {"http", "http_transfers"}}
                client.hello["capabilities"].remove(TURN_PROVIDER_CLIENT_TIMING)
                client.hello["capabilities"].remove(TURN_PROVIDER_PHASES)
                basic = await client.turn_tools(turn["id"], attempt=original)
                [basic_route] = basic["provider_outcome"]["routes"]
                assert basic_route == {key: value for key, value in legacy_route.items()
                                       if key not in {"phases", "dispatch_timing", "context_packing",
                                                      "client_timing", "budget_admission"}}

        asyncio.run(inspect_rejected())


THROTTLE_CUT = """
import asyncio
from wairu.cli.main import main
from wairu.sessions import recorded_throttle

wait = recorded_throttle.wait_for_throttle_retry

async def hold_before_dispatch(*args, **kwargs):
    await wait(*args, **kwargs)
    await asyncio.Future()

recorded_throttle.wait_for_throttle_retry = hold_before_dispatch
main()
"""


@pytest.mark.parametrize(("before_stream", "cancel"), [(True, False), (False, False), (True, True)],
                         ids=["http-rejection", "stream-error", "cancel-cooldown"])
def test_avui_recovers_only_a_rate_limit_before_the_stream_opens(tmp_path, monkeypatch, before_stream, cancel):
    pytest.importorskip("avui")
    from llmcore.api import LLMCore

    from benchmarks import replacement
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.turn_recovery import read_turn_recovery

    if not getattr(LLMCore, "supports_scheduled_recorded_streams", False):
        pytest.skip("requires llmcore scheduled recorded streams")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    started = []

    def respond(request, wire):
        started.append(time.monotonic())
        if cancel and len(started) == 1:
            args = {"path": "fixture.py", "edits": [{"old": "answer = 0\n", "new": "answer = 1\n"}]}
            mime, text = replacement.completion(wire, ("edit", "edit_file", args))
            body = text.encode()
            request.send_response(200)
        elif before_stream and len(started) == (2 if cancel else 1):
            body = b'{"error":{"message":"Rate limit","type":"rate_limit_error"}}'
            request.send_response(429)
            request.send_header("Retry-After", "20" if cancel else "8")
            mime = "application/json"
        elif len(started) == 1:
            request.send_response(200)
            mime = "text/event-stream"
            body = (
                b'data: {"id":"partial","object":"chat.completion.chunk","model":"deepseek-chat",'
                b'"choices":[{"index":0,"delta":{"content":"Partial answer."},"finish_reason":null}]}\n\n'
                b'data: {"error":{"message":"Rate limit","type":"rate_limit_error","code":429}}\n\n'
            )
        else:
            mime, text = replacement.completion(wire, "Finished the recovered stream.")
            body = text.encode()
            request.send_response(200)
        request.send_header("Content-Type", mime)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", respond=respond) as harness:
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        workspace = str(tmp_path)
        RouteScheduler(journal, workspace).set_capacity("team", 1, ["deepseek"])
        argv = [*harness.exe, "run", "--engine", "lite", "--tui-backend", "avui"]
        # The first process can observe an expired cooldown under load. Keep
        # its next dispatch behind the cut while the UI reads the original receipt.
        opening = [*argv[:2], THROTTLE_CUT, *argv[3:]] if before_stream and not cancel else argv
        with Peer([*opening, "--record-turns", "--session", "owner"], harness.env, tmp_path, 35,
                  tmp_path / "before-retry.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Check the saved cooldown.\r")
            if cancel:
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
            if not before_stream:
                peer.terminal(b"provider_outcome_unknown")
                peer.send(b"/status\r")
                peer.terminal("Provider recovery · Reply unconfirmed".encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                assert len(harness.calls) == 1
                [turn] = journal.streams(workspace, "coding")
                report = read_turn_recovery(journal, workspace, turn["id"])
                [route] = report["provider_outcome"]["routes"]
                [exchange] = route["http"]["exchanges"]
                assert route["outcome"] == "failed" and exchange["status_code"] == 200
                assert all(row["kind"] != "attempt.throttled_retry"
                           for row in journal.events(workspace, "coding", turn["id"]))
                return
            deadline = time.monotonic() + 15
            while True:
                records = journal.streams(workspace, "coding")
                if records and any(row["kind"] == "attempt.throttled_retry"
                                   for row in journal.events(workspace, "coding", records[0]["id"])):
                    break
                assert time.monotonic() < deadline
                time.sleep(.025)
            peer.terminal("Provider cooldown · HTTP 429 · retry in".encode())
            if cancel:
                peer.send(b"/cancel\r")
                peer.terminal(b"Turn cancelled and archived")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
                [entry] = records
                turn = CodingReceipts(journal, workspace, entry["id"], parent="owner")
                turn.load()
                assert turn.cancelled and turn.archived
                assert turn.archived["unconfirmed"] == {"model_step": None, "effects": [], "session_hook": False}
                assert len(harness.calls) == 2 and harness.source.read_text() == harness.updated
                exchange = replacement.native_feedback(harness.calls[1]["messages"], "edit")
                assert len(exchange) == 2 and exchange[0] == ("call", "edit_file") and exchange[1][2] is False
                assert turn.call_key(0, "edit") in turn.results
                events = journal.events(workspace, "coding", turn.id)
                assert sum(row["kind"] == "attempt.started" for row in events) == 2
                return
            peer.send(b"/status\r")
            peer.visible("Provider recovery · HTTP 429 · retry")
            assert len(harness.calls) == 1
            peer.kill()
        [turn] = records
        with Peer([*argv, "--resume-turn", turn["id"]], harness.env, tmp_path, 35,
                  tmp_path / "after-retry.log") as peer:
            peer.terminal(b"Finished the recovered stream.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert len(harness.calls) == 2 and harness.calls[0] == harness.calls[1]
        assert started[1] - started[0] >= 8
        events = journal.events(workspace, "coding", turn["id"])
        assert sum(row["kind"] == "attempt.throttled_retry" for row in events) == 1
        assert events[-1]["kind"] == "turn.closed"


CUT_SCRIPT = """
import asyncio
import os
from pathlib import Path
from llmcore.sessions.manager import SessionManager
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.spending import BudgetGuard

persist = SessionManager.save_session
add = CodingReceipts.add
admit = BudgetGuard.admit
finish = BudgetGuard.finish
cut = os.environ["WAIRU_TEST_CUT"]
verified_replies = 0

if os.environ.get("WAIRU_TEST_LEGACY_POOL"):
    from llmcore.api import LLMCore

    LLMCore.supports_guarded_pool_cooldown_recovery = False

async def wait_at_cut():
    Path("at-settlement-cut").touch()
    await asyncio.Future()

async def pause_at_save(self, session):
    step = session.messages[-1]
    matches = not step.tool_calls if cut == "saved-final" else bool(step.tool_calls)
    if matches and step.metadata.get("llmcore_saved_completion", {}).get("version") in (2, 3, 4):
        if cut in ("after-save", "saved-final"):
            await persist(self, session)
        await wait_at_cut()
    return await persist(self, session)

async def pause_at_journal(self, kind, key, **kwargs):
    await add(self, kind, key, **kwargs)
    matches = kwargs.get("step") == 1 and not kwargs.get("calls") if cut == "settled-final" else kwargs.get("calls")
    if kind == "attempt.settled" and matches:
        await wait_at_cut()

async def pause_before_admission(self, attempt, quote):
    if self.admissions == (0 if cut == "before-first-admission" else 1):
        await wait_at_cut()
    await admit(self, attempt, quote)

async def pause_before_finish(self, attempt, *, usage, model, **kwargs):
    global verified_replies
    if usage is not None:
        verified_replies += 1
        if cut == "before-finish" or verified_replies == 2:
            await wait_at_cut()
    return await finish(self, attempt, usage=usage, model=model, **kwargs)

if cut in ("after-journal", "settled-final"):
    CodingReceipts.add = pause_at_journal
elif cut in ("before-first-admission", "before-next-admission"):
    BudgetGuard.admit = pause_before_admission
elif cut in ("before-finish", "before-final-finish"):
    BudgetGuard.finish = pause_before_finish
elif cut == "pool-refusal":
    from llmcore.memory.manager import MemoryManager

    prepare_context = MemoryManager.prepare_context

    async def limit_primary(self, **kwargs):
        if kwargs["provider_name"] == "deepseek-primary" and kwargs.get("required_tool_result_ids"):
            kwargs["local_context_limit"] = 128
        return await prepare_context(self, **kwargs)

    async def pause_after_refusal(self, kind, key, **kwargs):
        await add(self, kind, key, **kwargs)
        if kind == "attempt.pool_input_refused":
            await wait_at_cut()

    MemoryManager.prepare_context = limit_primary
    CodingReceipts.add = pause_after_refusal
else:
    SessionManager.save_session = pause_at_save
if os.environ.get("WAIRU_TEST_INTERACTIVE"):
    from wairu.repl import session

    class OnePrompt:
        def __init__(self, **kwargs):
            pass

        async def prompt_async(self, *args, **kwargs):
            return "Set the fixture answer to one."

    session.PromptSession = OnePrompt
main()
"""

PAUSE_AFTER_APPROVAL = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

approve = CodingReceipts.interactive_approval

async def pause_after_approval(self, *args, **kwargs):
    approved = await approve(self, *args, **kwargs)
    if approved:
        while not Path("release-approved-effect").exists():
            await asyncio.sleep(0.02)
    return approved

CodingReceipts.interactive_approval = pause_after_approval
main()
"""


def kill_at_spend_cut(harness, cut, args, *, interactive=False, expected_calls=1, edited=False, legacy_pool=False):
    env = {**harness.env, "WAIRU_TEST_CUT": cut}
    if interactive:
        env["WAIRU_TEST_INTERACTIVE"] = "1"
    if legacy_pool:
        env["WAIRU_TEST_LEGACY_POOL"] = "1"
    child = subprocess.Popen(
        [*harness.exe[:2], CUT_SCRIPT, *harness.exe[3:], *args],
        cwd=harness.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 25
        while not (harness.root / "at-settlement-cut").exists():
            if child.poll() is not None:
                pytest.fail(child.stdout.read().decode())
            assert time.monotonic() < deadline, cut
            time.sleep(.02)
        assert harness.source.read_text() == (harness.updated if edited else harness.original)
        assert len(harness.calls) == expected_calls
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
        child.stdout.close()


@pytest.mark.parametrize(("pool", "cut"), [(False, "before-finish"), (True, "before-finish"), (False, "before-save")])
def test_guarded_native_proposal_recovers_from_its_private_reply(tmp_path, pool, cut):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    provider, model = ("kimi", "moonshot-v1-8k") if pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=pool) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        route = ["--pool", "review"] if pool else ["--provider", provider, "--model", model]
        output = ["--engine", "lite", "--allowed-tools", "edit_file", "--output-format", "json"]
        initial_calls = 2 if pool else 1
        kill_at_spend_cut(harness, cut, [*route, *output, "--record-turn", "--budget", budget,
                                       "-p", "Set the fixture answer to one."], expected_calls=initial_calls)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [stream] = journal.streams(str(tmp_path), "coding")
        turn = CodingReceipts(journal, str(tmp_path), stream["id"])
        turn.load()
        assert turn.inflight == 0 and not turn.effects

        charges = harness.cli("budget", "show", budget, "--attempts")["attempts"]
        winner = charges[-1]
        assert winner["state"] == ("started" if cut == "before-finish" else "settled")
        assert winner["completion_saved"] is True
        recovery = harness.cli("turn", "recovery", turn.id, "--json")
        assert recovery["card_native_reply"] == winner["state"] and not recovery["recovery"]["retry_eligible"]
        harness.cli("turn", "retry-provider", turn.id, "--at", str(recovery["through_seq"]), expected=2,
                    error="The native reply is saved")
        watch = subprocess.run([*harness.exe, "turn", "watch", turn.id, "--once", "--json"], cwd=tmp_path,
                               env=harness.env, capture_output=True, text=True, timeout=25, check=True)
        assert any(row.get("card_native_reply") == winner["state"] for row in map(json.loads, watch.stdout.splitlines()))
        resume = [*output, "--resume-turn", turn.id]
        if not pool and cut == "before-finish":
            key = harness.env.pop("WAIRU_TEST_LOCAL_KEY")
            try:
                missing = harness.cli(*resume, expected=3)
                assert missing["state"] == "provider_credentials_required"
            finally:
                harness.env["WAIRU_TEST_LOCAL_KEY"] = key
            assert harness.source.read_text() == harness.original and len(harness.calls) == initial_calls
            assert harness.cli("budget", "show", budget, "--attempts")["attempts"] == charges
        if pool:
            # A retained reply for a modified receipt must never admit its edit or resend the provider call.
            with journal.transaction(write=True) as db:
                fingerprint = db.execute("SELECT digest FROM card_native_completions WHERE attempt=?",
                                         (winner["id"],)).fetchone()["digest"]
                db.execute("UPDATE card_native_completions SET digest='changed' WHERE attempt=?", (winner["id"],))
            refused = harness.cli(*resume, expected=1)
            assert refused["state"] == "budget_unconfirmed"
            assert len(harness.calls) == initial_calls and harness.source.read_text() == harness.original
            with journal.transaction(write=True) as db:
                db.execute("UPDATE card_native_completions SET digest=? WHERE attempt=?",
                           (fingerprint, winner["id"]))

        completed = harness.cli(*resume)
        assert completed["response"] == "Updated the fixture." and completed["tokens_used"] == 42
        assert harness.cli(*resume) == completed
        assert harness.source.read_text() == harness.updated and len(harness.calls) == initial_calls + 1
        turn.load()
        assert len(turn.effects) == 1 and turn.steps[0]["spend"]["attempt"] == winner["id"]
        settled = harness.cli("budget", "show", budget, "--attempts")["attempts"]
        assert [row["state"] for row in settled] == (["unknown"] if pool else []) + ["settled", "settled"]
        assert not any(row.get("completion_saved") for row in settled)


@pytest.mark.parametrize(("pool", "key_present"), [(False, False), (True, False), (True, True)],
                         ids=["direct-missing-key", "pool-missing-key", "pool-key-present"])
def test_headless_recovers_a_retained_final_reply_without_provider_startup(tmp_path, pool, key_present):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    provider, model = ("kimi", "moonshot-v1-8k") if pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=pool) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        route = ["--pool", "review"] if pool else ["--provider", provider, "--model", model]
        output = ["--engine", "lite", "--allowed-tools", "edit_file", "--output-format", "json"]
        expected_calls = 3 if pool else 2
        kill_at_spend_cut(harness, "before-final-finish", [*route, *output, "--record-turn", "--budget", budget,
                                                         "-p", "Set the fixture answer to one."],
                          expected_calls=expected_calls, edited=True)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [stream] = journal.streams(str(tmp_path), "coding")
        turn = CodingReceipts(journal, str(tmp_path), stream["id"])
        turn.load()
        assert turn.inflight == 1 and len(turn.effects) == 1
        before = harness.cli("budget", "show", budget, "--attempts")["attempts"][-1]
        assert before["completion_saved"] and before["state"] == "started"

        if not key_present:
            harness.env.pop("WAIRU_TEST_LOCAL_KEY")
        entry = """\
from llmcore.providers.manager import ProviderManager
from wairu.cli.main import main

def unexpected_provider(*args, **kwargs):
    raise AssertionError('The retained final answer attempted provider startup')

ProviderManager._initialize_configured_provider = unexpected_provider
main()
"""
        command = [*harness.exe[:2], entry, *harness.exe[3:], *output, "--resume-turn", turn.id]

        def resume():
            result = subprocess.run(command, cwd=tmp_path, env=harness.env, capture_output=True, text=True, timeout=40)
            assert result.returncode == 0, (result.stdout, result.stderr)
            return json.loads(result.stdout)

        result = resume()
        assert result["response"] == "Updated the fixture." and result["tokens_used"] == 42
        assert resume() == result and len(harness.calls) == expected_calls
        after = harness.cli("budget", "show", budget, "--attempts")["attempts"][-1]
        assert after["id"] == before["id"] and after["state"] == "settled" and not after.get("completion_saved")
        turn.load()
        assert turn.closed == result and len(turn.effects) == 1 and turn.steps[1]["spend"]["attempt"] == before["id"]


@contextmanager
def retained_terminal_reply(tmp_path, monkeypatch, *, pool, final_reply, grouped_edit=False):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal, UninitializedJournal

    provider, model = ("kimi", "moonshot-v1-8k") if pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=pool, grouped_edit=grouped_edit) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        route = ["--pool", "review"] if pool else ["--provider", provider, "--model", model]
        command = ["run", "--engine", "lite", "--record-turns", "--tui-backend", "avui"]
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        workspace = str(tmp_path)
        cut = tmp_path / "at-settlement-cut"
        launch = [*harness.exe[:2], CUT_SCRIPT, *harness.exe[3:], *command, *route,
                  "--budget", budget, "--session", "owner"]
        cut_name = "before-final-finish" if final_reply else "before-finish"
        with Peer(launch, {**harness.env, "WAIRU_TEST_CUT": cut_name},
                  tmp_path, 45, tmp_path / "opening.terminal") as peer:
            peer.terminal(b"Enter sends")
            if pool:
                peer.send(f"/swarm on --route {provider}/{model}\r".encode())
                peer.terminal(b"Local swarm on.")
            peer.send(b"Set the fixture answer to one.\r")
            if final_reply:
                with selectors.DefaultSelector() as poll:
                    poll.register(peer.output, selectors.EVENT_READ)
                    while True:
                        assert peer.process.poll() is None and time.monotonic() < peer.deadline
                        if poll.select(timeout=.05):
                            peer.read("recorded edit approval")
                        with suppress(UninitializedJournal, FileNotFoundError):
                            if identities := journal.streams(workspace, "coding"):
                                turn = CodingReceipts(journal, workspace, identities[0]["id"], parent="owner")
                                turn.load()
                                if list(turn.pending_approval_requests()):
                                    break
                [approval] = harness.cli("turn", "show", turn.id)["pending_approvals"]
                harness.cli("turn", "decide", turn.id, approval["request_id"], "allow",
                            "--session", "owner", "--at", str(approval["sequence"]))
            while not cut.exists():
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(.02)
            assert harness.source.read_text() == (harness.updated if final_reply else harness.original)
            peer.kill()

        [identity] = journal.streams(workspace, "coding")
        turn = CodingReceipts(journal, workspace, identity["id"], parent="owner")
        turn.load()
        if pool:
            assert turn.opened["swarm_scope"]
        expected_edits = 1 if final_reply else 0
        assert turn.inflight == expected_edits and len(turn.effects) == expected_edits
        winner = harness.cli("budget", "show", budget, "--attempts")["attempts"][-1]
        assert winner["state"] == "started" and winner["completion_saved"]
        model_requests = list(harness.requests)
        yield SimpleNamespace(harness=harness, turn=turn, winner=winner, model_requests=model_requests,
                              route=route, command=command, budget=budget, expected_edits=expected_edits)


@pytest.mark.parametrize(("pool", "final_reply"), [(False, True), (True, True), (False, False)],
                         ids=["direct-conversation", "pool-explicit-resume", "pending-edit"])
def test_avui_recovers_a_retained_reply_with_the_provider_key_removed(tmp_path, monkeypatch, pool, final_reply):
    with retained_terminal_reply(tmp_path, monkeypatch, pool=pool, final_reply=final_reply) as recorded:
        harness, turn, winner = recorded.harness, recorded.turn, recorded.winner
        from replacement_interactive import Peer

        harness.env.pop("WAIRU_TEST_LOCAL_KEY")
        resume = ["--resume-turn", turn.id] if pool else ["--session", "owner", *recorded.route]
        with Peer([*harness.exe, *recorded.command, *resume], harness.env, tmp_path, 35,
                  tmp_path / "recovered.terminal", screen=True) as peer:
            peer.visible("Updated the fixture." if final_reply else "Turn is pending.")
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0

        turn.load()
        assert harness.requests == recorded.model_requests and len(turn.effects) == recorded.expected_edits
        after = harness.cli("budget", "show", recorded.budget, "--attempts")["attempts"][-1]
        if not final_reply:
            assert after == winner and turn.closed is None and turn.inflight == 0
            assert harness.source.read_text() == harness.original and not turn.requests
            return
        assert turn.closed["response"] == "Updated the fixture."
        assert turn.steps[1]["spend"]["attempt"] == winner["id"] and harness.source.read_text() == harness.updated
        assert turn.steps[1]["fork_boundary"]["assistant_id"] == turn.steps[1]["assistant_id"]
        assert after["id"] == winner["id"] and after["state"] == "settled" and not after.get("completion_saved")


@pytest.mark.parametrize(("pool", "final_reply", "patch", "dirty"), [
    (False, True, False, False), (True, True, False, False),
    (False, False, False, False), (True, False, False, False),
    (False, False, True, False), (False, False, True, True),
], ids=["direct-final", "pool-final", "direct-proposal", "pool-proposal", "patch-proposal", "dirty-patch-proposal"])
async def test_acp_reopens_a_retained_reply_with_the_provider_key_removed(
    tmp_path, monkeypatch, pool, final_reply, patch, dirty,
):
    acp = pytest.importorskip("acp")
    from tests.integration.test_acp_recorded import EditorClient, _initialize, _messages, _prompt
    from wairu.sessions.batch_patch import PATCH_FILES

    class Client(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            if not patch:
                return await super().request_permission(session_id, tool_call, options, **kwargs)
            self.permissions.append(tool_call)
            assert [option.option_id for option in options] == ["allow-once", "reject-once"]
            assert [Path(location.path) for location in tool_call.locations] == [tmp_path / "fixture.py"]
            assert "+answer = 1" in tool_call.content[0].content.text
            return {"outcome": {"outcome": "selected", "optionId": "allow-once"}}

        async def read_text_file(self, session_id, path, **kwargs):
            self.buffer_reads.append(path)
            assert Path(path) == tmp_path / "fixture.py"
            if self.dirty:
                return {"content": "answer = 'unsaved'\n"}
            return {"content": Path(path).read_text()}

    with retained_terminal_reply(tmp_path, monkeypatch, pool=pool, final_reply=final_reply, grouped_edit=patch) as recorded:
        harness, turn, winner = recorded.harness, recorded.turn, recorded.winner
        key = harness.env.pop("WAIRU_TEST_LOCAL_KEY")
        client = Client(tmp_path)

        def connection(editor):
            return acp.spawn_agent_process(editor, *harness.exe, "acp", cwd=tmp_path,
                                           env=harness.env, use_unstable_protocol=True)

        async with connection(client) as (peer, _):
            await _initialize(peer)
            loaded = await peer.load_session(session_id="owner", cwd=str(tmp_path), mcp_servers=[])
            recovery = loaded.field_meta["wairu.dev/providerRecovery"]
            load_hint = _messages(client, "agent_message_chunk")
            assert recovery["card_native_reply"] == winner["state"] and not recovery["recovery"]["retry_eligible"]
            assert recovery["through_seq"] == turn.tail
            if pool:
                [cooldown] = recovery["pool_cooldowns"]
                assert cooldown["target"] == "deepseek:deepseek-chat#deepseek-primary"
                assert cooldown["until_ms"] == turn.pool_cooldowns[cooldown["target"]]
                assert "pool_retry_at_ms" not in recovery
            assert harness.cli("budget", "show", recorded.budget, "--attempts")["attempts"][-1] == winner
            assert not client.permissions and harness.requests == recorded.model_requests
            result = await _prompt(peer, "owner", "/resume")
        assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == turn.id
        assert "Enter `resume` to use the original reply." in load_hint
        assert not client.permissions and harness.requests == recorded.model_requests
        turn.load()

        if final_reply:
            assert turn.closed["response"] == "Updated the fixture." and len(turn.effects) == 1
            assert turn.steps[1]["spend"]["attempt"] == winner["id"]
            messages = [row for _, row in client.updates if row.session_update == "agent_message_chunk"
                        and row.message_id == f"{turn.id}/turn.closed"]
            assert [row.content.text for row in messages] == ["Updated the fixture."]
            after = harness.cli("budget", "show", recorded.budget, "--attempts")["attempts"][-1]
            assert after["id"] == winner["id"] and after["state"] == "settled" and not after.get("completion_saved")
            return

        pending = result.field_meta["wairu.dev/providerRecovery"]
        assert pending["card_native_reply"] == "started" and pending["blocked"] == "provider_credentials_required"
        assert "`wairu auth add INSTANCE`" in _messages(client, "agent_message_chunk")
        assert turn.inflight == 0 and not turn.requests and not turn.effects
        assert harness.source.read_text() == harness.original
        assert harness.cli("budget", "show", recorded.budget, "--attempts")["attempts"][-1] == winner

        calls = len(harness.calls)
        harness.env["WAIRU_TEST_LOCAL_KEY"] = key
        if pool:
            original_profile = harness.config.read_text()
            harness.config.write_text(original_profile.replace('/v1"', '/changed/v1"', 1))
            changed = Client(tmp_path)
            try:
                async with connection(changed) as (peer, _):
                    await _initialize(peer)
                    await peer.load_session(session_id="owner", cwd=str(tmp_path), mcp_servers=[])
                    reply = await _prompt(peer, "owner", "/resume")
                assert reply.field_meta["wairu.dev/providerRecovery"]["blocked"] == "contract_changed"
                assert not changed.permissions and harness.requests == recorded.model_requests
                assert harness.cli("budget", "show", recorded.budget, "--attempts")["attempts"][-1] == winner
            finally:
                harness.config.write_text(original_profile)

        owner = Client(tmp_path, dirty=dirty)
        async with connection(owner) as (peer, _):
            await _initialize(peer)
            await peer.load_session(session_id="owner", cwd=str(tmp_path), mcp_servers=[])
            assert not owner.permissions
            complete = await _prompt(peer, "owner", "/resume")
        turn.load()
        assert complete.stop_reason == "end_turn" and complete.field_meta["wairu.dev/turnId"] == turn.id
        assert turn.blocked is None, (turn.blocked, complete.field_meta)
        assert [permission.title for permission in owner.permissions] == [PATCH_FILES if patch else "edit_file"]
        assert owner.buffer_reads and set(owner.buffer_reads) == {str(harness.source)}
        assert turn.steps[0]["spend"]["attempt"] == winner["id"]
        if dirty:
            assert turn.closed["response"] == "The editor buffer has unsaved changes."
            assert not turn.effects and harness.source.read_text() == harness.original
        else:
            assert turn.closed["response"] == "Updated the fixture." and len(turn.effects) == 1
            assert harness.source.read_text() == harness.updated
        continuation = harness.calls[calls:]
        assert [request["model"] for request in continuation] == ["moonshot-v1-8k" if pool else "deepseek-chat"]
        assert all(any(row.get("tool_call_id") == "edit" for row in request["messages"]) for request in continuation)
        if pool:
            charges = harness.cli("budget", "show", recorded.budget, "--attempts")["attempts"]
            assert [entry["state"] for entry in charges] == ["unknown", "settled", "settled"]
            assert charges[1]["id"] == winner["id"]


@pytest.mark.parametrize(("pool", "cut"), [(False, "saved-final"), (False, "settled-final"), (True, "saved-final")])
def test_headless_guarded_final_reply_can_recover_without_a_provider(tmp_path, pool, cut):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    provider, model = ("kimi", "moonshot-v1-8k") if pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=pool) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        route = ["--pool", "review"] if pool else ["--provider", provider, "--model", model]
        output = ["--engine", "lite", "--allowed-tools", "edit_file", "--output-format", "json"]
        kill_at_spend_cut(harness, cut, [*route, *output, "--record-turn", "--budget", budget,
                                       "-p", "Set the fixture answer to one."], expected_calls=3 if pool else 2, edited=True)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        workspace = str(tmp_path)
        [stream] = journal.streams(workspace, "coding")
        turn = CodingReceipts(journal, workspace, stream["id"])
        turn.load()
        assert not turn.closed and turn.inflight == (None if cut == "settled-final" else 1)
        if cut == "settled-final":
            # Older direct quotes did not include the instance. Exercise that
            # recovery format while leaving the pinned session reply intact.
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET quote=json_remove(quote,'$.configured_instance') WHERE budget=?",
                           (budget,))
        before = harness.cli("budget", "show", budget, "--attempts")
        attempts = before["attempts"]
        assert len(attempts) == len(harness.calls)
        assert [row["state"] for row in attempts if row["state"] != "settled"] == (["unknown"] if pool else [])
        winner = attempts[-1]["id"]
        assert attempts[-1]["quote"].get("configured_instance", provider) == provider

        harness.env.pop("WAIRU_TEST_LOCAL_KEY")
        entry = """\
from llmcore.providers.manager import ProviderManager
from wairu.cli.main import main

def unexpected_provider(*args, **kwargs):
    raise AssertionError('A settled answer attempted provider startup')

ProviderManager._initialize_configured_provider = unexpected_provider
main()
"""
        command = [*harness.exe[:2], entry, *harness.exe[3:], *([] if pool else route), *output,
                   "--resume-turn", turn.id]

        def resume(expected):
            result = subprocess.run(command, cwd=workspace, env=harness.env, capture_output=True, text=True, timeout=40)
            assert result.returncode == expected, (result.stdout, result.stderr)
            return json.loads(result.stdout)

        with journal.transaction(write=True) as db:
            db.execute("UPDATE spend_attempts SET state='unknown' WHERE attempt=?", (winner,))
        assert resume(1)["state"] == "budget_unconfirmed"
        turn.load()
        assert not turn.closed and turn.inflight == (None if cut == "settled-final" else 1)
        with journal.transaction(write=True) as db:
            db.execute("""UPDATE spend_attempts SET state='settled', quote=json_set(quote,'$.configured_instance','other')
                          WHERE attempt=?""", (winner,))
        assert resume(1)["state"] == "budget_unconfirmed"
        with journal.transaction(write=True) as db:
            db.execute("UPDATE spend_attempts SET quote=? WHERE attempt=?", (json.dumps(attempts[-1]["quote"]), winner))

        saved = resume(0)
        assert saved["response"] == "Updated the fixture." and saved["budget_id"] == budget
        assert saved["tokens_used"] == 42 and len(saved["tool_calls"]) == 1 and saved["tool_calls"][0]["ok"]
        if pool:
            assert saved["pool"] == "review"
        assert resume(0) == saved
        turn.load()
        assert turn.closed == saved and turn.steps[1]["spend"]["attempt"] == winner
        assert len(turn.effects) == 1 and harness.source.read_text() == harness.updated
        assert len(harness.calls) == len(attempts) and harness.cli("budget", "show", budget, "--attempts") == before


@pytest.mark.parametrize("explicit_model", [True, False], ids=["explicit-model", "provider-default-model"])
def test_budgeted_headless_resume_keeps_its_route_after_defaults_change(tmp_path, explicit_model):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    provider, model, instance = "deepseek", "deepseek-chat", "named-route"
    with guarded_coding(tmp_path, provider, model) as harness:
        profile = harness.config.read_text().replace('[providers.deepseek]', f'[providers.{instance}]').replace(
            f'default_model="{model}"', 'default_model="profile-default"', 1,
        )
        harness.config.write_text(profile)
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        route = ["--model", f"{instance}:{model}"] if explicit_model else ["--provider", instance]
        output = ["--allowed-tools", "edit_file", "--output-format", "json"]
        kill_at_spend_cut(harness, "before-next-admission", [*route, *output, "--record-turn", "--budget", budget,
                                                           "-p", "Set the fixture answer to one."], edited=True)
        workspace = str(tmp_path)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [stream] = journal.streams(workspace, "coding")
        turn = CodingReceipts(journal, workspace, stream["id"])
        turn.load()
        assert turn.opened.get("headless_route", {}).get("choice") == {"provider": instance, "model": model, "effort": None}
        assert turn.opened["llmcore_bootstrap"]["model"] == (model if explicit_model else "profile-default")
        assert turn.inflight == 1 and len(turn.results) == 1
        assert len(harness.cli("budget", "show", budget, "--attempts")["attempts"]) == 1

        profile = profile.replace(f'default_provider="{provider}"\ndefault_model="profile-default"',
                                  'default_provider="unavailable"\ndefault_model="different-model"', 1)
        profile += '\n[wairu.darwin]\nengine="darwin"\n'
        harness.config.write_text(profile)
        resume = ["--output-format", "json", "--resume-turn", turn.id]
        assert harness.cli(*resume, "--provider", provider, expected=1)["state"] == "contract_changed"
        assert harness.cli(*resume, "--model", "unapproved-model", expected=1)["state"] == "contract_changed"
        harness.config.write_text(profile.replace('/v1"', '/changed/v1"'))
        assert harness.cli(*resume, expected=1)["state"] == "contract_changed"
        assert len(harness.calls) == 1
        harness.config.write_text(profile)

        result = harness.cli(*resume)
        assert result["response"] == "Updated the fixture." and result["engine"] == "lite"
        assert harness.cli(*resume) == result and len(harness.calls) == 2
        assert all(call["model"] == model for call in harness.calls)
        turn.load()
        assert turn.closed == result and len(turn.effects) == 1 and harness.source.read_text() == harness.updated
        charges = harness.cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(charges) == 2
        assert all(row["state"] == "settled" and row["quote"]["configured_instance"] == instance for row in charges)


@pytest.mark.parametrize(("fallback", "configured_target"), [
    pytest.param(False, "deepseek-primary", id="unadmitted-feedback"),
    pytest.param(True, "deepseek-primary", id="saved-fallback"),
    pytest.param(True, "DeepSeek-Primary", id="saved-fallback-route-alias"),
])
def test_headless_pool_resume_uses_its_saved_members_after_defaults_change(tmp_path, fallback, configured_target):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k", pool=True, primary_serves=not fallback) as harness:
        cli = harness.cli
        profile = harness.config.read_text().replace(
            'targets=["deepseek-primary:', f'targets=["{configured_target}:',
        )
        harness.config.write_text(profile)
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        launch = ["--record-turn", "--budget", budget, "--pool", "review", "--allowed-tools", "edit_file",
                  "--output-format", "json", "-p", "Set the fixture answer to one."]
        kill_at_spend_cut(harness, "after-save" if fallback else "before-next-admission", launch,
                         expected_calls=2 if fallback else 1, edited=not fallback)
        workspace = str(tmp_path)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [stream] = journal.streams(workspace, "coding")
        turn = CodingReceipts(journal, workspace, stream["id"])
        turn.load()
        assert turn.pool is not None
        balance = cli("budget", "show", budget, "--attempts")
        saved = balance["attempts"]
        assert [row["state"] for row in saved] == (["unknown", "settled"] if fallback else ["settled"])

        changed = profile.replace('default_provider="kimi"\ndefault_model="moonshot-v1-8k"',
                                  'default_provider="unavailable"\ndefault_model="different-model"', 1)
        changed += '\n[wairu.darwin]\nengine="darwin"\n'
        harness.config.write_text(changed)
        resume = ["--output-format", "json", "--resume-turn", turn.id]
        assert cli(*resume, "--provider", "kimi", expected=1)["state"] == "contract_changed"
        harness.config.write_text(changed.replace("/v1\"", "/changed/v1\"", 1))
        refused = cli(*resume, expected=1)
        assert refused["state"] == "contract_changed" and "pool membership" in refused["detail"]
        assert cli("budget", "show", budget, "--attempts") == balance
        assert len(harness.calls) == len(saved)

        harness.config.write_text(changed)
        result = cli(*resume)
        assert result["response"] == "Updated the fixture." and result["pool"] == "review"
        assert result["engine"] == "lite" and result["budget_id"] == budget
        assert result["tokens_used"] == 42 and cli(*resume) == result
        turn.load()
        assert turn.closed == result and len(turn.effects) == 1 and harness.source.read_text() == harness.updated
        assert turn.pool.destination_bindings().keys() == {
            "deepseek:deepseek-chat#deepseek-primary", "kimi:moonshot-v1-8k#kimi",
        }
        assert turn.steps[0]["spend"]["attempt"] == saved[-1]["id"]
        assert sum(row["model"] == "moonshot-v1-8k" for row in harness.calls) == (2 if fallback else 0)
        assert sum(row["model"] == "deepseek-chat" for row in harness.calls) == (1 if fallback else 2)
        assert set(turn.pool_cooldowns) == ({"deepseek:deepseek-chat#deepseek-primary"} if fallback else set())
        final = cli("budget", "show", budget, "--attempts")
        assert final["attempts"][:len(saved)] == saved and final["held"] == balance["held"]
        assert len(final["attempts"]) == len(harness.calls)
        assert sum(row["state"] == "settled" for row in final["attempts"]) == 2


@contextmanager
def rate_limited_pool(tmp_path, *, retry_after=60, limited_models=("deepseek-chat", "moonshot-v1-8k")):
    rejected = set()

    def respond(handler, wire):
        model = wire["model"]
        if model in limited_models and model not in rejected:
            rejected.add(model)
            body = b'{"error":{"message":"Fixture rate limit","type":"rate_limit_error"}}'
            handler.send_response(429)
            handler.send_header("Retry-After", str(retry_after))
            handler.send_header("Content-Type", "application/json")
        else:
            header = {"id": "native", "object": "chat.completion.chunk", "created": 1, "model": model}
            frames = [
                {**header, "choices": [{"index": 0, "delta": {"content": "The pool recovered."}, "finish_reason": "stop"}]},
                {**header, "choices": [], "usage": {"prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21}},
            ]
            body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k", pool=True, respond=respond) as harness:
        yield harness


def test_guarded_pool_prefers_an_available_account_in_a_fresh_process(tmp_path):
    """A previous process's account cooldown must not park an available pool."""
    with rate_limited_pool(tmp_path, retry_after=120, limited_models=("deepseek-chat",)) as harness:
        cli = harness.cli
        cli("swarm", "capacity", "set", "primary", "--account", "--limit", "1", "deepseek-primary")
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        launch = ["--output-format", "json", "--record-turn", "--budget", budget, "--pool", "review"]
        opened = cli(*launch, "-p", "Finish the first independent task.")
        assert opened["response"] == "The pool recovered."
        original = cli("budget", "show", budget, "--attempts")
        assert [row["state"] for row in original["attempts"]] == ["unknown", "settled"]
        [account] = cli("swarm", "capacity", "list", "--account")
        assert account["blocked_until"] > time.time()

        second = cli(*launch, "-p", "Finish the second independent task.")
        assert opened["turn_id"] != second["turn_id"] and second["response"] == "The pool recovered."
        assert [request["model"] for request in harness.calls] == [
            "deepseek-chat", "moonshot-v1-8k", "moonshot-v1-8k",
        ]
        after = cli("budget", "show", budget, "--attempts")
        assert after["attempts"][:2] == original["attempts"] and after["held"] == original["held"]
        assert len(after["attempts"]) == 3 and after["attempts"][-1]["state"] == "settled"


def test_headless_exhausted_pool_waits_without_spending_again(tmp_path):
    with rate_limited_pool(tmp_path) as harness:
        def invoke(*args, expected=0):
            result = subprocess.run(
                [*harness.exe, *args], cwd=tmp_path, env=harness.env, capture_output=True, text=True, timeout=35,
            )
            assert result.returncode == expected, (result.stdout, result.stderr)
            return result.stdout

        def lines(*args, expected=0):
            return [json.loads(line) for line in invoke(*args, expected=expected).splitlines()]

        cli = harness.cli
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        frames = lines("--output-format", "jsonl", "--record-turn", "--budget", budget, "--pool", "review",
                       "-p", "Confirm the original pool can complete a request.", expected=1)
        result = frames[-1]
        assert result["state"] == "budget_unconfirmed"
        turn = result["turn_id"]
        observed = [frame for frame in frames if frame["type"] == "model.pool_cooldown"]
        assert len(observed) == 2 and all(frame["status_code"] == 429 and frame["attempt_at"] > 0 for frame in observed)
        cooldowns = [{"target": frame["target"], "until_ms": frame["until_ms"]} for frame in observed]
        cooldowns.sort(key=lambda row: (row["until_ms"], row["target"]))
        assert result["pool_cooldowns"] == cooldowns
        assert {row["target"] for row in cooldowns} == {
            "deepseek:deepseek-chat#deepseek-primary", "kimi:moonshot-v1-8k#kimi",
        }
        deadline = cooldowns[0]["until_ms"]
        assert result["pool_retry_at_ms"] == deadline
        status = cli("turn", "show", turn)
        assert status["pool_retry_at_ms"] == deadline and status["pool_cooldowns"] == cooldowns
        watch = lines("turn", "watch", turn, "--json", "--once")
        watched = [frame for record in watch for frame in record.get("events", ()) if frame["type"] == "model.pool_cooldown"]
        assert [frame["target"] for frame in watched] == [frame["target"] for frame in observed]
        assert invoke("turn", "watch", turn, "--once").count("HTTP 429 · until") == 2

        balance = cli("budget", "show", budget, "--attempts")
        assert [row["state"] for row in balance["attempts"]] == ["unknown", "unknown"]
        resume = ["--resume-turn", turn, "--output-format", "json"]
        rejected_without_approval = cli(*resume, expected=1)
        assert rejected_without_approval["state"] == "provider_outcome_unknown"
        reviewed = cli("turn", "show", turn)
        assert rejected_without_approval["recovery"]["through_seq"] == reviewed["through_seq"]
        cli("turn", "retry-provider", turn, "--at", str(reviewed["through_seq"]))
        pending = cli("turn", "show", turn)
        blocked = cli(*resume, expected=1)
        assert blocked["state"] == "pool_cooling_down" and blocked["pool_retry_at_ms"] == deadline
        limited = lines("--resume-turn", turn, "--output-format", "jsonl", expected=1)[-1]
        assert limited["state"] == "pool_cooling_down" and limited["pool_retry_at_ms"] == deadline
        still_pending = cli("turn", "show", turn)
        assert still_pending["provider_retry"]["pending"] and still_pending["provider_retry"] == pending["provider_retry"]
        events = cli("turn", "show", turn, "--events")
        assert sum(event["kind"] == "attempt.started" for event in events) == 1
        assert len(harness.calls) == 2 and cli("budget", "show", budget, "--attempts") == balance

        time.sleep(max(0, (deadline + 30 - time.time_ns() // 1_000_000) / 1_000))
        completed = cli(*resume)
        assert completed["response"] == "The pool recovered." and cli(*resume) == completed
        final = cli("budget", "show", budget, "--attempts")
        assert len(harness.calls) == 3 and final["attempts"][:2] == balance["attempts"]
        assert len(final["attempts"]) == 3 and final["attempts"][2]["state"] == "settled"
        assert final["held"] == balance["held"]
        closed = cli("turn", "show", turn)
        assert closed["closed"] and "pool_cooldowns" not in closed


async def test_acp_respects_a_terminal_pools_cooldown_before_an_authorized_retry(tmp_path, monkeypatch):
    acp = pytest.importorskip("acp")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from tests.integration.test_acp_recorded import EditorClient, _initialize, _messages, _prompt
    from wairu.sessions.journal import SessionJournal

    with rate_limited_pool(tmp_path) as harness:
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        argv = [*harness.exe, "run", "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                "--pool", "review", "--budget", budget, "--session", "owner"]
        with Peer(argv, harness.env, tmp_path, 45, tmp_path / "opening.terminal") as terminal:
            terminal.terminal(b"Enter sends")
            terminal.send(b"Confirm the original pool can complete a request.\r")
            terminal.terminal(b"budget_unconfirmed")
            terminal.kill()

        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [opening] = journal.streams(str(tmp_path), "coding")
        ident = opening["id"]
        status = cli("turn", "show", ident)
        deadline = status["pool_retry_at_ms"]
        assert len(status["pool_cooldowns"]) == 2
        before = cli("budget", "show", budget, "--attempts")
        assert [row["state"] for row in before["attempts"]] == ["unknown", "unknown"]
        assert [request["model"] for request in harness.calls] == ["deepseek-chat", "moonshot-v1-8k"]

        def connection(client):
            return acp.spawn_agent_process(client, *harness.exe, "acp", cwd=tmp_path,
                                           env=harness.env, use_unstable_protocol=True)

        editor = EditorClient(tmp_path)
        async with connection(editor) as (peer, _):
            await _initialize(peer)
            loaded = await peer.load_session(session_id="owner", cwd=str(tmp_path), mcp_servers=[])
            view = loaded.field_meta["wairu.dev/providerRecovery"]
            assert view["pool_cooldowns"] == status["pool_cooldowns"] and view["pool_retry_at_ms"] == deadline
            assert view["recovery"]["retry_eligible"]
            assert "All recorded pool members are cooling down" in _messages(editor, "agent_message_chunk")
            assert "HTTP 429" in _messages(editor, "agent_message_chunk")
            review = await _prompt(peer, "owner", "resume")
            pending = review.field_meta["wairu.dev/providerRecovery"]
            assert pending["blocked"] == "provider_outcome_unknown"
            assert pending["pool_retry_at_ms"] == deadline and pending["recovery"]["retry_eligible"]
            authorized = await _prompt(peer, "owner", f"retry-provider {ident} {pending['through_seq']}")
            retry = authorized.field_meta["wairu.dev/providerRetry"]
            early = await _prompt(peer, "owner", "resume")
            waiting = early.field_meta["wairu.dev/providerRecovery"]
            assert early.stop_reason == "end_turn" and waiting["blocked"] == "pool_cooling_down"
            assert waiting["pool_retry_at_ms"] == deadline and waiting["recovery"]["authorization_sequence"] == retry["sequence"]
        assert not editor.permissions and len(harness.calls) == 2
        assert cli("budget", "show", budget, "--attempts") == before
        assert cli("turn", "show", ident)["provider_retry"]["pending"]

        await asyncio.sleep(max(0, (deadline + 30 - time.time_ns() // 1_000_000) / 1_000))
        recovered = EditorClient(tmp_path)
        async with connection(recovered) as (peer, _):
            await _initialize(peer)
            await peer.load_session(session_id="owner", cwd=str(tmp_path), mcp_servers=[])
            complete = await _prompt(peer, "owner", "resume")
        assert complete.stop_reason == "end_turn" and complete.field_meta["wairu.dev/turnId"] == ident
        assert "The pool recovered." in _messages(recovered, "agent_message_chunk")
        assert len(harness.calls) == 3 and not recovered.permissions
        after = cli("budget", "show", budget, "--attempts")
        assert after["attempts"][:2] == before["attempts"] and after["held"] == before["held"]
        assert len(after["attempts"]) == 3 and after["attempts"][-1]["state"] == "settled"


def test_pool_preview_distinguishes_the_native_input_cap_from_the_quote(tmp_path, monkeypatch):
    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k", pool=True,
                        settings="coding_pool_input_limit=2000\n") as harness:
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "2", "--max-output-tokens", "1000")["budget_id"]
        spending = ["--budget", budget, "--pool", "review"]
        common = ["--engine", "lite", "--record-turn", "--max-tool-rounds", "0", "--output-format", "json", *spending]
        draft = "Retain this opening input." + " record" * 2750
        before = cli("budget", "show", budget, "--attempts")
        preview = cli(*common, "--preview-context", "-p", draft, expected=1)
        assert preview["status"] == "estimated_input_overflow"
        assert preview["pool_input_limit"] == 2000
        for candidate in preview["candidates"]:
            assert candidate["context"]["reserved_response_tokens"] == 1000
            assert candidate["guarded_limits"]["input_limit"] > 2000
            estimate = candidate["native_input_forecast"]
            assert estimate["status"] == "estimated_overflow"
            assert estimate["estimated_input_tokens"] > estimate["input_limit_tokens"] == 2000
        assert draft not in json.dumps(preview)
        assert not harness.requests and cli("turn", "list") == []
        assert cli("budget", "show", budget, "--attempts") == before

        entry = Path(sys.executable).with_name("wairu")
        if os.name != "nt" and entry.is_file() and importlib.util.find_spec("avui") is not None:
            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            command = [str(entry), "--config", str(harness.config), "run", "--engine", "lite", "--record-turns",
                       "--tui-backend", "avui", *spending]
            with Peer(command, harness.env, tmp_path, 100, tmp_path / "terminal.log") as terminal:
                terminal.terminal(b"Enter sends")
                terminal.send(f"\x1b[200~/context {draft}\x1b[201~\r".encode())
                terminal.terminal(b"Configured native input limit")
                terminal.terminal(b"estimated overflow")
                terminal.send(b"/quit\r")
                assert terminal.process.wait(timeout=15) == 0
            assert not harness.requests and cli("turn", "list") == []

        refusal = cli(*common, "-p", draft, expected=1)
        turn = cli("turn", "show", refusal["turn_id"])
        assert turn["last_context_preflight"]["available_input_tokens"] == 2000
        events = cli("turn", "show", refusal["turn_id"], "--events")
        refusals = [row["body"]["rejection"] for row in events if row["kind"] == "attempt.pool_input_refused"]
        assert {row["instance"] for row in refusals} == {"deepseek-primary", "kimi"}
        assert all(row["input_tokens"] > row["input_limit"] == 2000 for row in refusals)
        assert not harness.calls and cli("budget", "show", budget, "--attempts") == before

        inspected_requests = list(harness.requests)
        harness.config.write_text(harness.config.read_text().replace(
            "coding_pool_input_limit=2000", 'coding_pool_input_limit="model-window"',
        ))
        ready = cli(*common, "--preview-context", "-p", draft)
        assert ready["status"] == "ready" and ready["pool_input_limit"] == "model-window"
        for candidate in ready["candidates"]:
            forecast = candidate["native_input_forecast"]
            assert forecast["status"] == "within_estimate"
            assert forecast["input_limit_tokens"] == candidate["guarded_limits"]["input_limit"] - 1000
        assert harness.requests == inspected_requests and cli("budget", "show", budget, "--attempts") == before


def test_guarded_coding_settles_with_the_retained_writer_before_applying_an_edit(tmp_path):
    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k") as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        script = '''
import sqlite3
from unittest.mock import patch

from wairu.cli.main import main
from wairu.sessions.spending import BudgetLedger

finish = BudgetLedger.finish

def require_existing_writer(self, *args, **kwargs):
    acquire = self.journal._acquire_write_transaction

    def busy_on_open(*options, connection=None, **settings):
        if connection is None:
            raise sqlite3.OperationalError("Fixture prevents a fresh journal writer after dispatch")
        return acquire(*options, connection=connection, **settings)

    with patch.object(self.journal, "_acquire_write_transaction", busy_on_open):
        return finish(self, *args, **kwargs)

BudgetLedger.finish = require_existing_writer
main()
'''
        command = [*harness.exe[:2], script, *harness.exe[3:], "--engine", "lite", "--record-turn", "--budget", budget,
                   "--model", "kimi:moonshot-v1-8k", "--allowed-tools", "edit_file", "--output-format", "json",
                   "-p", "Change the fixture answer to one."]
        completed = subprocess.run(command, cwd=tmp_path, env=harness.env, capture_output=True, text=True, timeout=90)
        assert completed.returncode == 0, (completed.stdout, completed.stderr)
        result = json.loads(completed.stdout)
        assert result["response"] == "Updated the fixture." and harness.source.read_text() == harness.updated
        assert len(harness.calls) == 2
        settled = harness.cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(settled) == 2 and all(row["state"] == "settled" for row in settled)
        events = harness.cli("turn", "show", result["turn_id"], "--events")
        kinds = [row["kind"] for row in events]
        assert kinds.count("effect.started") == 1 and kinds.index("attempt.settled") < kinds.index("effect.started")
        assert harness.cli("--resume-turn", result["turn_id"], "--output-format", "json") == result
        assert len(harness.calls) == 2


def test_capped_pool_compacts_a_settled_opening_before_dispatch(tmp_path, monkeypatch):
    from tests.integration import test_interactive_handoff as history_fixture
    from wairu.sessions.coding_handoff import CATEGORY
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    cap = 4100
    settings = (f'coding_pool_input_limit={cap}\ntool_schema_budget=3072\n'
                '[wairu.compaction]\nauto="literal"\nkeep_recent=2\nthreshold=0.8\n')
    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k", pool=True, primary_serves=True,
                        settings=settings) as harness:
        transcript = history_fixture.conversation()
        transcript.messages[3].content = "VERIFIER START\n" + " repeated output" * 600 + "\nVERIFIED RESULT"
        store = tmp_path / "sessions"
        store.mkdir()
        snapshot = store / "owner.json"
        snapshot.write_text(transcript.model_dump_json())
        original_bytes = snapshot.read_bytes()
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        workspace = str(tmp_path)
        monkeypatch.setattr(history_fixture, "default_journal", lambda: journal)
        original = history_fixture._closed_turn(tmp_path, transcript.messages, "owner", "deepseek-primary", "deepseek-chat")
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        original_spend = harness.cli("budget", "show", budget, "--attempts")
        crash = '''
import os
from wairu.cli.main import main
from wairu.sessions.coding_handoff import KIND
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record

async def stop_after_handoff(self, command, kind, body, **options):
    sequence = await record(self, command, kind, body, **options)
    if kind == KIND:
        os.write(1, b"\\r\\nFixture cut after handoff\\r\\n")
        os._exit(75)
    return sequence

JournalWriter.record = stop_after_handoff
main()
'''
        interactive = ["run", "--engine", "lite", "--tui-backend", "avui"]
        command = [*harness.exe[:2], crash, *harness.exe[3:], *interactive, "--record-turns",
                   "--session", "owner", "--budget", budget, "--pool", "review"]
        task = "Check the budget again. Keep other files untouched."
        with Peer(command, harness.env, tmp_path, 140, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/context {task}\r".encode())
            forecast = peer.terminal(b"literal handoff would fit", b"below watermark", b"still exceed the budget")
            assert not harness.calls and not journal.streams(workspace, CATEGORY)
            assert snapshot.read_bytes() == original_bytes
            assert harness.cli("budget", "show", budget, "--attempts") == original_spend
            peer.send((task + "\r").encode())
            outcome = peer.terminal(b"Fixture cut after handoff", b"context_request_overflow")
            if outcome == b"context_request_overflow":
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=20) == 0
            else:
                assert peer.process.wait(timeout=20) == 75

        [fresh] = [item for item in journal.streams(workspace, "coding") if item["id"] != original.id]
        turn = CodingReceipts(journal, workspace, fresh["id"], parent="owner")
        turn.load()
        assert forecast == b"literal handoff would fit" and outcome == b"Fixture cut after handoff", turn.context_pressure
        assert not harness.calls and turn.context_pressure is None and not turn.steps
        assert harness.cli("budget", "show", budget, "--attempts") == original_spend
        harness.config.write_text(harness.config.read_text().replace(
            f"coding_pool_input_limit={cap}", "coding_pool_input_limit=0",
        ))
        command = [*harness.exe, *interactive, "--resume-turn", turn.id]
        with Peer(command, harness.env, tmp_path, 140, tmp_path / "resumed.log") as resumed:
            resumed.terminal(b"Budget still active.")
            completion = resumed.terminal(b"tokens: in", b"budget_unconfirmed")
            assert completion == b"tokens: in"
            resumed.send(b"/quit\r")
            assert resumed.process.wait(timeout=20) == 0

        turn.load()
        pressure = turn.context_pressure
        assert pressure["outcome"] == "compacted", pressure
        assert turn.opened["pool_input_limit"] == cap
        policy = pressure["pool_input_budget"]
        assert policy["configured_limit"] == policy["input_limit_tokens"] == cap
        assert pressure["before_tokens"] > policy["message_limit_tokens"] >= pressure["after_tokens"]
        assert pressure["before_tokens"] < 0.8 * pressure["budget"]["prompt_tokens_available"]
        [stream] = journal.streams(workspace, CATEGORY)
        [handoff] = journal.events(workspace, CATEGORY, stream["id"])
        assert handoff["body"]["source_turn"] == original.id and handoff["seq"] == pressure["handoff"]["sequence"]
        [call] = harness.calls
        texts = [row["content"] for row in call["messages"]]
        assert handoff["body"]["text"] in texts and "VERIFIED RESULT" in handoff["body"]["text"]
        assert transcript.messages[-2].content in texts and transcript.messages[3].content not in texts
        [settled] = harness.cli("budget", "show", budget, "--attempts")["attempts"]
        assert settled["state"] == "settled" and turn.closed["response"] == "Budget still active."


@pytest.mark.parametrize(("surface", "input_limit"), [
    ("headless", 8000), ("avui", 8000), ("headless-verifier", 8000),
    ("headless-verifier", "model-window"), ("avui", "model-window"),
])
def test_capped_foreground_pool_resumes_the_saved_edit_feedback(tmp_path, monkeypatch, surface, input_limit):
    from benchmarks.replacement import native_feedback
    from llmcore.sessions.completion import pooled_spend_attempt
    from wairu.sessions.journal import SessionJournal

    interactive = surface == "avui"
    verifier = None
    if surface == "headless-verifier":
        verifier = shlex.join((sys.executable, "-B", "verify.py"))
        (tmp_path / "verify.py").write_text(
            "from pathlib import Path\n"
            "assert Path('fixture.py').read_text() == 'answer = 1\\n'\n"
            "with Path('verified').open('a') as marker: marker.write('verified\\n')\n",
        )
    if interactive:
        pytest.importorskip("avui")
    setting = f"coding_pool_input_limit={json.dumps(input_limit)}"
    with guarded_coding(
        tmp_path, "kimi", "moonshot-v1-8k", pool=True, primary_serves=True,
        settings=setting + "\n", verifier=verifier,
    ) as harness:
        if input_limit == "model-window":
            harness.config.write_text(harness.config.read_text().replace(
                'default_provider="kimi"', 'default_provider="unavailable-default"', 1,
            ))
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "2", "--max-output-tokens", "100")["budget_id"]
        spending = ["--budget", budget, "--pool", "review"]
        prompt = "Set the fixture answer to one."
        allowed = "edit_file,run_command" if verifier else "edit_file"
        headless = ["--engine", "lite", "--allowed-tools", allowed, "--output-format", "json"]
        terminal = ["run", "--engine", "lite", "--tui-backend", "avui"]
        if not interactive:
            check = ["--require-check", verifier, "--reserve-check-round", "--max-tool-rounds", "2"] if verifier else []
            kill_at_spend_cut(
                harness, "pool-refusal", [*headless, *check, "--record-turn", *spending, "--print", prompt], edited=True,
            )
        else:
            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            command = [*harness.exe[:2], CUT_SCRIPT, *harness.exe[3:], *terminal, "--record-turns",
                       "--session", "owner", *spending]
            with Peer(command, {**harness.env, "WAIRU_TEST_CUT": "pool-refusal"}, tmp_path, 45,
                      tmp_path / "before-pool-refusal.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send((prompt + "\r").encode())
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
                deadline = time.monotonic() + 30
                while not (tmp_path / "at-settlement-cut").exists():
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.02)
                peer.kill()
        assert harness.source.read_text() == harness.updated
        assert [call["model"] for call in harness.calls] == ["deepseek-chat"]

        workspace = str(tmp_path)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [identity] = journal.streams(workspace, "coding")
        turn = identity["id"]
        recovery = cli("turn", "recovery", turn, "--json")["recovery"]
        assert recovery["state"] == "unadmitted" and recovery["retry_eligible"] is False
        proof = recovery["pool_input_preflight"]
        assert proof["instance"] == "deepseek-primary" and proof["preparation_source"] == "tool_feedback"
        assert proof["input_tokens"] > proof["input_limit"] == 0

        with harness.config.open() as config:
            updated = config.read().replace(setting, "coding_pool_input_limit=0")
        harness.config.write_text(updated)
        if not interactive:
            answer = cli(*headless, "--resume-turn", turn)
            assert answer["response"] == "Updated the fixture."
            if verifier:
                assert answer["required_check"]["status"] == "passed"
                assert (tmp_path / "verified").read_text() == "verified\n"
        else:
            with Peer([*harness.exe, *terminal, "--resume-turn", turn], harness.env, tmp_path, 45,
                      tmp_path / "after-pool-refusal.log") as peer:
                peer.terminal(b"Updated the fixture.")
                deadline = time.monotonic() + 25
                while not any(event["kind"] == "turn.closed" for event in journal.events(workspace, "coding", turn)):
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.02)
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        assert harness.source.read_text() == harness.updated
        assert len(harness.calls) == (3 if verifier else 2)
        assert [call["model"] for call in harness.calls[:2]] == ["deepseek-chat", "moonshot-v1-8k"]
        [assistant, result] = native_feedback(harness.calls[1]["messages"], "edit")
        assert assistant == ("call", "edit_file") and result[0] == "reply" and result[2] is False
        events = journal.events(workspace, "coding", turn)
        assert events[-1]["kind"] == "turn.closed"
        assert events[0]["body"]["pool_input_limit"] == input_limit
        assert sum(event["kind"] == "effect.started" for event in events) == (2 if verifier else 1)
        [refusal] = [event for event in events if event["kind"] == "attempt.pool_input_refused"]
        assert refusal["seq"] == proof["at"]
        starts = [event["body"] for event in events if event["kind"] == "attempt.started" and event["body"]["step"] == 1]
        original, resumed = starts
        assert original["replay_pin"] == resumed["replay_pin"]
        assert original["completion"]["session"] == resumed["completion"]["session"]
        balance = cli("budget", "show", budget, "--attempts")
        assert [charge["state"] for charge in balance["attempts"]] == ["settled"] * len(harness.calls)
        ledger_ids = {charge["id"] for charge in balance["attempts"]}
        for attempt in starts:
            assert pooled_spend_attempt(
                attempt["completion"]["key"], "review", "deepseek-primary", "deepseek-chat",
            ) not in ledger_ids


@pytest.mark.parametrize("fault", ["once", "twice", "after_commit"])
def test_guarded_coding_retries_journal_contention_only_with_no_admission(tmp_path, fault):
    from wairu.sessions.journal import SessionJournal

    entry = """
from contextlib import closing
import os
import sqlite3

from wairu.cli.main import main
from wairu.sessions.spending import BudgetLedger

fault = os.environ['WAIRU_TEST_ADMISSION_LOCK']
to_block = 2 if fault == 'twice' else 1
reserve = BudgetLedger.reserve

def locked_reserve(self, *args, **kwargs):
    global to_block
    if not to_block:
        return reserve(self, *args, **kwargs)
    to_block -= 1
    if fault == 'after_commit':
        reserve(self, *args, **kwargs)
    with closing(sqlite3.connect(self.journal.path, isolation_level=None, timeout=0)) as blocker:
        blocker.execute('BEGIN IMMEDIATE')
        try:
            with self.journal.transaction(write=True, timeout=0):
                raise AssertionError('The SQLite write lock was bypassed')
        finally:
            blocker.rollback()

BudgetLedger.reserve = locked_reserve
main()
"""
    provider, model = "deepseek", "deepseek-chat"
    with guarded_coding(tmp_path, provider, model) as harness:
        budget = harness.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        options = ["--engine", "lite", "--provider", provider, "--model", model, "--allowed-tools", "edit_file",
                   "--output-format", "json"]
        result = subprocess.run(
            [*harness.exe[:2], entry, *harness.exe[3:], *options, "--record-turn", "--budget", budget,
             "-p", "Set the fixture answer to one."],
            cwd=tmp_path, env={**harness.env, "WAIRU_TEST_ADMISSION_LOCK": fault},
            capture_output=True, text=True, timeout=150,
        )
        assert result.returncode == (0 if fault == "once" else 1), (result.stdout, result.stderr)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        if fault != "once":
            assert json.loads(result.stdout)["state"] == "budget_admission_busy"
            assert harness.calls == [] and harness.source.read_text() == harness.original
            before = harness.cli("budget", "show", budget, "--attempts")["attempts"]
            assert len(before) == (1 if fault == "after_commit" else 0)
            if fault == "after_commit":
                assert before[0]["state"] == "started"
                assert harness.cli(*options, "--resume-turn", turn["id"], expected=1)["state"] == "provider_outcome_unknown"
                assert harness.calls == []
                assert harness.cli("budget", "show", budget, "--attempts")["attempts"] == before
                assert not any(row["kind"] == "attempt.undispatched_retry"
                               for row in journal.events(str(tmp_path), "coding", turn["id"]))
                return
            result = harness.cli(*options, "--resume-turn", turn["id"])
        else:
            result = json.loads(result.stdout)
        assert result["response"] == "Updated the fixture." and harness.source.read_text() == harness.updated
        events = journal.events(str(tmp_path), "coding", turn["id"])
        retries = [row for row in events if row["kind"] == "attempt.undispatched_retry"]
        assert len(retries) == (2 if fault == "twice" else 1)
        starts = [row for row in events if row["kind"] == "attempt.started" and row["body"]["step"] == 0]
        assert len(starts) == len(retries) + 1
        assert [row["body"]["attempt_sequence"] for row in retries] == [row["seq"] for row in starts[:-1]]
        assert len({row["body"]["replay_pin"] for row in starts}) == 1
        assert sum(row["kind"] == "effect.started" for row in events) == 1
        entries = harness.cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(entries) == len(harness.calls) == 2 and all(item["state"] == "settled" for item in entries)
        assert {row["body"]["completion"]["key"] for row in starts[:-1]}.isdisjoint(item["id"] for item in entries)


@pytest.mark.parametrize(("pool", "previous_admission"), [
    (False, False), (False, True), (True, False), (True, True),
], ids=["direct-initial", "direct-feedback", "pool-initial", "pool-after-throttle"])
def test_guarded_turn_resumes_only_without_an_admission_for_the_interrupted_step(tmp_path, pool, previous_admission):
    from wairu.sessions.journal import SessionJournal

    provider, model = ("kimi", "moonshot-v1-8k") if pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=pool) as harness:
        cli, calls = harness.cli, harness.calls
        budget = cli("budget", "create", "--usd", "2", "--max-output-tokens", "100")["budget_id"]
        options = ["--engine", "lite", "--allowed-tools", "edit_file", "--output-format", "json"]
        if not pool:
            options += ["--provider", provider, "--model", model]
        kill_at_spend_cut(
            harness, "before-next-admission" if previous_admission else "before-first-admission",
            [*options, "--record-turn", "--budget", budget, *(["--pool", "review"] if pool else []),
             "--print", "Set the fixture answer to one."],
            expected_calls=int(previous_admission), edited=previous_admission and not pool,
        )

        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        status = cli("turn", "show", turn["id"])
        original_balance = cli("budget", "show", budget, "--attempts")
        assert len(original_balance["attempts"]) == int(previous_admission)
        resume = [*options, "--resume-turn", turn["id"]]
        if pool and previous_admission:
            [initial] = original_balance["attempts"]
            assert initial["id"] == status["pending_pool_attempts"][0]
            assert initial["state"] == "unknown" and original_balance["held"] == initial["ceiling"]
            assert "provider_admission" not in status and status["provider_retry_eligible"]
            assert cli(*resume, expected=1)["state"] == "provider_outcome_unknown"
            assert cli("budget", "show", budget, "--attempts") == original_balance
            assert len(calls) == 1 and harness.source.read_text() == harness.original
            return

        assert status["provider_admission"] == "not_recorded" and not status["provider_retry_eligible"]
        result = cli(*resume)
        assert result["response"] == "Updated the fixture." and result["budget_id"] == budget
        assert harness.source.read_text() == harness.updated
        assert [call["model"] for call in calls] == (["deepseek-chat", model, model] if pool else [model, model])
        events = journal.events(str(tmp_path), "coding", turn["id"])
        [recovery] = [event for event in events if event["kind"] == "attempt.undispatched_retry"]
        assert recovery["body"]["step"] == int(previous_admission)
        assert sum(event["kind"] == "effect.started" for event in events) == 1
        final = cli("turn", "show", turn["id"])
        verified = cli("budget", "show", budget, "--attempts")
        assert final["provider_retry"]["source"] == "spend_ledger" and final["closed"]
        assert len(verified["attempts"]) == len(calls)
        assert len(final["settled_spend_attempts"]) == 2
        assert cli(*resume) == result and len(calls) == len(verified["attempts"])


def test_budgeted_avui_resumes_an_unadmitted_request_under_the_original_budget(tmp_path, monkeypatch):
    pytest.importorskip("avui")

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.spending import format_usd

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat") as harness:
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        argv = ["run", "--engine", "lite"]
        kill_at_spend_cut(harness, "before-first-admission", [
            *argv, "--provider", "deepseek", "--model", "deepseek-chat", "--record-turns",
            "--budget", budget, "--session", "owner", "--no-tui",
        ], interactive=True, expected_calls=0)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        assert cli("turn", "show", turn["id"])["provider_admission"] == "not_recorded"

        def turn_closed():
            events = journal.events(str(tmp_path), "coding", turn["id"])
            return bool(events and events[-1]["kind"] == "turn.closed")

        run_terminal_case(
            [*harness.exe, *argv, "--tui-backend", "avui", "--resume-turn", turn["id"]], harness.env,
            [(b"/allow 1", b"/allow 1\r"), (b"Updated the fixture.", b""), (turn_closed, b"/quit\r")],
            cwd=tmp_path, dimensions=(25, 100), line_input=False,
        )
        result = cli("turn", "show", turn["id"])
        assert result["budget_id"] == budget and result["closed"]
        assert result["provider_retry"]["source"] == "spend_ledger"
        assert len(harness.calls) == len(result["settled_spend_attempts"]) == 2
        assert harness.source.read_text() == harness.updated
        balance = cli("budget", "show", budget)
        settled = f"{format_usd(balance['settled'])} settled"
        reopen = [*harness.exe, *argv, "--tui-backend", "avui", "--session", "owner", "--record-turns"]
        with Peer(reopen, harness.env, tmp_path, 45, tmp_path / "usage.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/usage last\r")
            peer.visible(f"Last recorded turn · {turn['id']}", "Saved model steps · 2 records",
                         "32 / 10 tokens", "3 recorded · 2 settled · 1 not sent", f"Turn budget · {budget}", settled)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert cli("budget", "show", budget) == balance
        assert len(harness.calls) == 2


@pytest.mark.parametrize(
    ("provider", "model", "cut"),
    [
        ("kimi", "moonshot-v1-8k", "before-save"),
        ("deepseek", "deepseek-chat", "after-save"),
        ("deepseek", "deepseek-chat", "after-journal"),
    ],
)
def test_budgeted_coding_checks_settlement_before_executing_tools(tmp_path, provider, model, cut):
    from wairu.sessions.journal import SessionJournal

    with guarded_coding(tmp_path, provider, model) as harness:
        cli, calls = harness.cli, harness.calls
        source, original, updated = harness.source, harness.original, harness.updated
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        options = [
            "--engine", "lite", "--provider", provider, "--model", model,
            "--allowed-tools", "edit_file", "--output-format", "json",
        ]
        kill_at_spend_cut(
            harness, cut, [*options, "--record-turn", "--budget", budget, "--print", "Set the fixture answer to one."],
        )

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


@pytest.mark.parametrize("cut", ["before-save", "after-save"])
def test_pooled_coding_recovers_the_actual_member_charge_before_an_edit(tmp_path, cut):
    from wairu.sessions.journal import SessionJournal

    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k", pool=True) as harness:
        cli, calls, source = harness.cli, harness.calls, harness.source
        if cut == "after-save":
            harness.config.write_text(harness.config.read_text().replace(
                'default_provider="kimi"', 'default_provider="unavailable-default"', 1,
            ))
        budget = cli("budget", "create", "--usd", "2", "--max-output-tokens", "100")["budget_id"]
        quote = cli("budget", "quote", budget, "pool:review")
        assert [member["instance"] for member in quote["members"]] == ["deepseek-primary", "kimi"]
        assert all(member["fits_available_funds"] for member in quote["members"])
        assert len(calls) == 0 and cli("budget", "show", budget, "--attempts")["attempts"] == []
        options = ["--engine", "lite", "--allowed-tools", "edit_file", "--output-format", "json"]
        kill_at_spend_cut(
            harness, cut, [*options, "--record-turn", "--budget", budget, "--pool", "review",
                           "--print", "Set the fixture answer to one."],
            expected_calls=2,
        )
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        status = cli("turn", "show", turn["id"])
        balance = cli("budget", "show", budget, "--attempts")
        first, winner = balance["attempts"]
        assert status["pool"] == "review" and status["pending_pool_attempts"] == [first["id"], winner["id"]]
        assert first["state"] == "unknown" and first["quote"]["configured_instance"] == "deepseek-primary"
        assert winner["state"] == "settled" and winner["quote"]["configured_instance"] == "kimi"
        assert balance["held"] == first["ceiling"]
        resume = [*options, "--resume-turn", turn["id"]]

        original_config = harness.config.read_text()
        try:
            harness.config.write_text(original_config + "max_attempts=1\n")
            denied = cli(*resume, expected=1)
            assert denied["state"] == "contract_changed"
        finally:
            harness.config.write_text(original_config)
        assert source.read_text() == harness.original and len(calls) == 2
        if cut == "before-save":
            denied = cli(*resume, expected=1)
            assert denied["state"] == "provider_outcome_unknown"
            assert len(calls) == 2 and source.read_text() == harness.original
            status = cli("turn", "show", turn["id"])
            cli("turn", "retry-provider", turn["id"], "--at", str(status["through_seq"]))
        else:
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET quote=json_set(quote,'$.configured_instance','spoof') WHERE attempt=?",
                           (winner["id"],))
            try:
                denied = cli(*resume, expected=1)
                assert denied["state"] == "budget_unconfirmed"
                assert len(calls) == 2 and source.read_text() == harness.original
            finally:
                with journal.transaction(write=True) as db:
                    db.execute(
                        "UPDATE spend_attempts SET quote=json_set(quote,'$.configured_instance','kimi') WHERE attempt=?",
                        (winner["id"],),
                    )
        result = cli(*resume)
        assert result["pool"] == "review" and result["response"] == "Updated the fixture."
        assert source.read_text() == harness.updated
        expected_models = ["deepseek-chat", "moonshot-v1-8k", "moonshot-v1-8k"]
        if cut == "before-save":
            expected_models.append("moonshot-v1-8k")
            assert calls[1] == calls[2]
        assert [call["model"] for call in calls] == expected_models
        settled = cli("turn", "show", turn["id"])["settled_spend_attempts"]
        ledger = cli("budget", "show", budget, "--attempts")
        assert ledger["attempts"][:2] == [first, winner]
        assert ledger["held"] == balance["held"]
        assert len(ledger["attempts"]) == len(calls)
        if cut == "after-save":
            assert settled[0] == winner["id"]
        else:
            assert settled[0] != winner["id"]
        sends = len(calls)
        assert cli(*resume) == result and len(calls) == sends


def test_pending_avui_reports_ordered_guarded_provider_failover(tmp_path):
    pytest.importorskip("avui")

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal

    with guarded_coding(tmp_path, "kimi", "moonshot-v1-8k", pool=True) as harness:
        cli = harness.cli
        budget = cli("budget", "create", "--usd", "2", "--max-output-tokens", "100")["budget_id"]
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

        def inspect_and_approve():
            [turn] = journal.streams(str(tmp_path), "coding")
            recovery = cli("turn", "recovery", turn["id"], "--json")
            [approval] = cli("turn", "show", turn["id"])["pending_approvals"]
            observed = recovery["provider_outcome"]
            assert observed["step"] == 0 and observed["observed_routes"] == 2
            assert recovery["phase"] == "approval" and recovery["through_seq"] == approval["sequence"]
            assert observed["attempt_sequence"] < approval["sequence"]
            primary, fallback = observed["routes"]
            assert (primary["instance"], primary["outcome"], primary["status_code"]) == (
                "deepseek-primary", "unconfirmed", 429,
            )
            assert (fallback["instance"], fallback["outcome"]) == ("kimi", "returned")
            balance = cli("budget", "show", budget, "--by-route")
            charges = {row["configured_instance"]: row for row in balance["routes"]}
            assert charges["deepseek-primary"]["held"] == balance["held"] > 0
            assert charges["deepseek-primary"]["holds"]["unknown"]["attempts"] == 1
            assert charges["deepseek-primary"]["prompt_tokens"] is None
            assert charges["kimi"]["settled"] == balance["settled"] > 0
            assert charges["kimi"]["usage_receipts"] == 1
            assert len(harness.calls) == 2 and harness.source.read_text() == harness.original
            cli("turn", "decide", turn["id"], approval["request_id"], "allow",
                "--session", "owner", "--at", str(approval["sequence"]))
            return b""

        run_terminal_case(
            [*harness.exe, "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns",
             "--session", "owner", "--budget", budget, "--pool", "review"],
            harness.env,
            [(b"Enter sends", b"Set the fixture answer to one.\r"), (b"/allow 1", b"/usage budget\r"),
             ((b"deepseek-primary:deepseek-chat", b"kimi:moonshot-v1-8k"), inspect_and_approve),
             (b"tokens: in", b"/quit\r")],
            cwd=tmp_path, dimensions=(25, 100), line_input=False, visible=True,
        )
        assert len(harness.calls) == 3 and harness.source.read_text() == harness.updated


@pytest.mark.parametrize("pool", [False, True], ids=["exact-route", "fallback-pool"])
def test_budgeted_avui_recovery_checks_ledger_before_requesting_and_committing_approval(tmp_path, pool):
    pytest.importorskip("avui")

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    provider, model = ("kimi", "moonshot-v1-8k") if pool else ("deepseek", "deepseek-chat")
    with guarded_coding(tmp_path, provider, model, pool=pool) as harness:
        cli = harness.cli
        with harness.config.open("a") as config:
            config.write(
                '[wairu.project]\nscoped_instructions=true\n'
                f'[wairu.compaction]\nauto="model"\nsummary_route="{provider}:{model}"\n'
                'threshold=0.99\n'
                '[routing]\nenabled=true\ndefault_pool="alternate"\n'
                '[routing.pools.alternate]\nstrategy="priority"\ntargets=["deepseek:unused-model"]\n'
            )
        (tmp_path / "AGENTS.md").write_text("Keep other files untouched.\n")
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        launch_route = ["--pool", "review"] if pool else ["--provider", provider, "--model", model]
        initial_calls = 2 if pool else 1
        if pool:
            cli("run", "--record-turns", "--pool", "review", expected=2, error="--pool requires --budget")
            cli("run", "--record-turns", "--budget", budget, *launch_route, "--model", model,
                expected=2, error="--pool requires --budget")
        kill_at_spend_cut(harness, "after-save", [
            "run", "--engine", "lite", *launch_route,
            "--record-turns", "--budget", budget, "--session", "owner", "--no-tui",
        ], interactive=True, expected_calls=initial_calls, legacy_pool=pool)
        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        workspace = str(tmp_path)
        [identity] = journal.streams(workspace, "coding")
        turn = CodingReceipts(journal, workspace, identity["id"], parent="owner")
        turn.load()
        assert turn.interactive
        assert turn.opened.get("task_profile_version", turn.opened["version"]) == (13 if pool else 11)
        assert turn.budget_id == budget
        assert turn.opened["profile_version"] == 7 and turn.tracks_file_instructions
        assert turn.opened["compaction"]["summary_budget"] == budget
        balance = cli("budget", "show", budget, "--attempts")
        winner = balance["attempts"][-1]
        attempt = winner["id"]
        if pool:
            first = balance["attempts"][0]
            assert turn.pool_name == "review" and "budget_route" not in turn.opened
            assert not turn.pool.destination_bindings() and not turn.pool_cooldown_recovery
            assert turn.status()["pending_pool_attempts"] == [first["id"], attempt]
            assert first["state"] == "unknown" and balance["held"] == first["ceiling"]
            assert winner["quote"]["configured_instance"] == "kimi" and winner["state"] == "settled"
            config = harness.config.read_text()
            harness.config.write_text(config.replace('tool_loop="coding"', 'tool_loop="coding"\ncoding_pool_input_limit=8000'))
        else:
            assert turn.opened["budget_route"] == {
                "grant": "deepseek/deepseek-chat", "provider": "deepseek", "instance": "deepseek",
            }
            assert turn.status()["pending_spend_attempt"] == attempt
        assert attempt is not None and not turn.requests
        resume = ["run", "--engine", "lite", "--tui-backend", "avui", "--resume-turn", turn.id]
        cli(*resume, "--budget", budget, expected=2, error="--budget requires a new recorded Lite or Darwin conversation")

        def set_fixture_state(state):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET state=? WHERE budget=? AND attempt=?", (state, budget, attempt))

        def set_fixture_tariff(revision):
            with journal.transaction(write=True) as db:
                db.execute(
                    "UPDATE spend_attempts SET quote=json_set(quote,'$.price_revision',?) WHERE budget=? AND attempt=?",
                    (revision, budget, attempt),
                )

        def check_missing_settlement():
            assert cli("turn", "show", turn.id)["pending_approvals"] == []
            assert len(harness.calls) == initial_calls and harness.source.read_text() == harness.original
            return b"/quit\r"

        def inspect_without_settlement():
            set_fixture_state("unknown")
            if winner.get("completion_saved"):
                recovery = cli("turn", "recovery", turn.id, "--json")
                assert recovery["card_native_reply"] == "unknown"
                cli("turn", "retry-provider", turn.id, "--at", str(recovery["through_seq"]),
                    expected=2, error="The native reply is saved")
            return b"/recovery\r"

        try:
            hint = (b"Use /resume-turn to reopen the saved turn." if winner.get("completion_saved")
                    else b"authorizes one resend")
            run_terminal_case(
                [*harness.exe, "run", "--engine", "lite", "--record-turns", "--budget", budget,
                 "--session", "owner", "--tui-backend", "avui", *launch_route],
                harness.env,
                [(b"Enter sends", b"/status\r"), (b"Reply saved", inspect_without_settlement), (hint, b"/quit\r")],
                cwd=tmp_path, dimensions=(25, 100), line_input=False,
            )
            assert len(harness.calls) == initial_calls
        finally:
            set_fixture_state("settled")

        set_fixture_state("unknown")
        run_terminal_case(
            [*harness.exe, *resume], harness.env, [(b"budget_unconfirmed", check_missing_settlement)],
            cwd=tmp_path, dimensions=(25, 100), line_input=False,
        )
        set_fixture_state("settled")

        def approve_from_another_terminal():
            report = cli("turn", "show", turn.id)
            [approval] = report["pending_approvals"]
            assert approval["tool"] == "edit_file"
            assert report["settled_spend_attempts"] == [attempt]
            assert len(harness.calls) == initial_calls and harness.source.read_text() == harness.original
            decide = [
                "turn", "decide", turn.id, approval["request_id"], "allow",
                "--session", "owner", "--at", str(approval["sequence"]),
            ]
            if pool:
                set_fixture_tariff("different-price-revision")
                try:
                    cli(*decide, expected=2, error="The charge differs from the recorded pool tariff")
                finally:
                    set_fixture_tariff(winner["quote"]["price_revision"])
            else:
                set_fixture_state("unknown")
                try:
                    cli(*decide, expected=2, error="no matching within-budget settlement")
                finally:
                    set_fixture_state("settled")
            assert cli("turn", "show", turn.id)["pending_approvals"] == [approval]
            assert len(harness.calls) == initial_calls and harness.source.read_text() == harness.original
            grant = cli(*decide)
            assert grant["approved"] and grant["sequence"] == approval["sequence"] + 1
            if pool:
                set_fixture_tariff("changed-after-consent")
                (tmp_path / "release-approved-effect").touch()
            return b""

        def next_turn():
            turn.load()
            assert turn.closed["response"] == "Updated the fixture."
            return b"Check the budget again.\r"

        def followup_committed():
            latest = journal.streams(workspace, "coding")[0]["id"]
            if latest == turn.id:
                return False
            followup = CodingReceipts(journal, workspace, latest, parent="owner")
            followup.load()
            if pool and followup.closed:
                assert followup.opened["pool_input_limit"] == 8000
                assert followup.pool.destination_bindings() and followup.pool_cooldown_recovery
            return followup.closed is not None

        actions = []
        if pool:
            def check_effect_blocked():
                turn.load()
                assert turn.approvals[turn.call_key(0, "edit")]["approved"]
                assert not turn.effects and not turn.results
                assert len(harness.calls) == initial_calls and harness.source.read_text() == harness.original
                return b"/quit\r"

            command = [*harness.exe[:2], PAUSE_AFTER_APPROVAL, *harness.exe[3:], *resume]
            run_terminal_case(
                command, harness.env,
                [(b"/allow 1", approve_from_another_terminal), (b"budget_unconfirmed", check_effect_blocked)],
                cwd=tmp_path, dimensions=(25, 100), line_input=False,
            )
            set_fixture_tariff(winner["quote"]["price_revision"])
        else:
            actions.append((b"/allow 1", approve_from_another_terminal))
        actions.extend([(b"tokens: in", next_turn), (b"Budget still active.", b""), (followup_committed, b"/quit\r")])
        run_terminal_case(
            [*harness.exe, *resume], harness.env,
            actions,
            cwd=tmp_path, dimensions=(25, 100), line_input=False,
        )
        assert harness.source.read_text() == harness.updated
        [later, earlier] = journal.streams(workspace, "coding")
        assert earlier["id"] == turn.id
        turn.load()
        assert len(turn.effects) == len(turn.results) == 1
        next_record = cli("turn", "show", later["id"])
        assert next_record["closed"] and next_record["budget_id"] == budget
        assert len(next_record["settled_spend_attempts"]) == 1
        observed = cli("turn", "recovery", later["id"], "--json")["provider_outcome"]
        assert observed["step"] == 0
        serving = observed["routes"][-1]
        assert (serving["instance"], serving["model"], serving["outcome"]) == (provider, model, "returned")
        events = cli("turn", "show", later["id"], "--events")
        [pressure] = [event["body"] for event in events if event["kind"] == "context.pressure"]
        assert pressure["outcome"] == "below_watermark"
        if pool:
            assert next_record["pool"] == "review"
            [opening] = [event["body"] for event in events if event["kind"] == "turn.opened"]
            new_pool = opening["budget_pool"]
            offers = new_pool["offers"]
            unpinned_offers = [
                {key: value for key, value in offer.items() if key != "destination_revision"}
                for offer in offers
            ]
            assert {**new_pool, "offers": unpinned_offers} == turn.opened["budget_pool"]
            assert pressure["routes"] == [
                {"instance": offer["instance"], "model": offer["model"], "window": offer["quote"]["input_limit"]}
                for offer in offers
            ]
            assert pressure["budget"]["context_window_tokens"] == min(route["window"] for route in pressure["routes"])
        else:
            assert [route["model"] for route in pressure["routes"]] == ["deepseek-chat"]
        balance = cli("budget", "show", budget, "--attempts")
        assert balance["attempts"][initial_calls - 1] == winner
        assert len(balance["attempts"]) == len(harness.calls) == (5 if pool else 3)
        if pool:
            assert balance["attempts"][0] == first
            assert [item["state"] for item in balance["attempts"]] == ["unknown", "settled", "unknown", "settled", "settled"]
            assert balance["held"] == sum(item["ceiling"] for item in balance["attempts"] if item["state"] == "unknown")
        else:
            assert balance["held"] == 0
            assert all(item["state"] == "settled" for item in balance["attempts"])
