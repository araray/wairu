"""Qualify the installed Lite loop against the OpenAI Responses wire format."""

import json
import os
import shlex
import sqlite3
import subprocess
import sys
from functools import partial
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from wairu.sessions.journal import SessionJournal
from wairu.sessions.patch_undo import PatchUndo
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_http import format_http, inspect_http

MODEL = "gpt-6-luna"


def reasoning_item(call_id):
    return {"type": "reasoning", "id": f"rs_{call_id}", "summary": [],
            "encrypted_content": f"fixture-opaque-{call_id}"}


def function_arguments(arguments):
    return json.dumps(arguments, sort_keys=True, separators=(", ", " : "))


def responses_completion(body, answer, *, truncate_tool=None, stream_fault=None, partial_arguments=False):
    truncated = False
    if isinstance(answer, str):
        output = [{"type": "message", "id": "msg_answer", "role": "assistant",
                   "status": "in_progress" if stream_fault == "unfinished-text" else "completed",
                   "content": [{"type": "output_text", "text": answer, "annotations": []}]}]
    else:
        call_id, name, arguments = answer
        truncated = name == truncate_tool
        incomplete_function = stream_fault == "incomplete-function" and name == "edit_file"
        arguments_json = function_arguments(arguments)
        output = [reasoning_item(call_id), {
            "type": "function_call", "id": f"fc_{call_id}",
            "status": "incomplete" if truncated or incomplete_function else "completed",
            "call_id": call_id, "name": name,
            "arguments": arguments_json[:-3] if truncated and partial_arguments else arguments_json,
        }]
    output_tokens = body.get("max_output_tokens", 5) if truncated and partial_arguments else 5
    response = {
        "id": "resp_fixture", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
        "output": output, "usage": {"input_tokens": 20, "output_tokens": output_tokens, "total_tokens": 20 + output_tokens},
        **({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}} if truncated else {}),
    }
    if isinstance(answer, str) and stream_fault == "queued-text":
        response["status"] = "queued"
    if not body.get("stream"):
        return "application/json", json.dumps(response)
    events = [{"type": "response.created", "response": {**response, "status": "in_progress", "output": []}}]
    fault = None
    if isinstance(answer, str):
        events.extend({"type": "response.output_text.delta", "output_index": 0, "content_index": 0,
                       "item_id": "msg_answer", "delta": piece} for piece in (answer[:8], answer[8:]))
        events.extend((
            {"type": "response.output_text.done", "output_index": 0, "content_index": 0,
             "item_id": "msg_answer", "text": answer + " More remains." if stream_fault == "conflicting-text-done" else answer},
            {"type": "response.output_item.done", "output_index": 0, "item": output[0]},
        ))
    else:
        function = output[1]
        events.append({"type": "response.output_item.added", "output_index": 0, "item": output[0]})
        events.append({"type": "response.output_item.added", "output_index": 1, "item": {
            **function, "arguments": "", "status": "in_progress",
        }})
        arguments = function["arguments"]
        events.extend({"type": "response.function_call_arguments.delta", "output_index": 1,
                       "item_id": function["id"], "delta": piece} for piece in (arguments[:5], arguments[5:]))
        if function["name"] == "edit_file":
            fault = stream_fault
        events.extend((
            {"type": "response.function_call_arguments.done", "output_index": 1, "item_id": function["id"],
             "arguments": arguments + " " if fault == "conflicting-function-done" else arguments},
            {"type": "response.output_item.done", "output_index": 1, "item": dict(function)},
        ))
    if fault == "conflict":
        response["output"][1]["arguments"] += " "
    if fault != "disconnect":
        events.append({"type": f"response.{response['status']}", "response": response})
    return "text/event-stream", "".join(
        f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': i})}\n\n"
        for i, event in enumerate(events)
    )


class ResponsesCodingScript(replacement.CodingScript):
    def __init__(self, workspace, *, stream=False, effort=None, reject_effort=False):
        super().__init__("wairu", workspace)
        self.stream = stream
        self.effort = effort
        self.reject_effort = reject_effort

    def answer(self, body):
        if bool(body.get("stream")) is not self.stream:
            raise ValueError(f"Expected stream={self.stream}, received {body.get('stream')!r}")
        if body.get("store") is not False or body.get("previous_response_id"):
            raise ValueError("Unexpected server storage in the Responses request")
        effort = (body.get("reasoning") or {}).get("effort")
        if effort != self.effort:
            raise ValueError(f"Expected reasoning effort {self.effort!r}, received {effort!r}")
        items = body["input"]
        for call_id, (name, arguments) in zip(self.call_ids[:len(self.checks)], self.steps):
            positions = [index for index, row in enumerate(items)
                         if row.get("call_id") == call_id and row["type"] == "function_call"]
            if len(positions) != 1:
                raise ValueError(f"Missing exact Responses function-call occurrence for {call_id}")
            [position] = positions
            call = items[position]
            if (
                position == 0 or position + 1 == len(items) or items[position - 1] != reasoning_item(call_id)
                or call["name"] != name or call["arguments"] != function_arguments(arguments)
                or items[position + 1]["type"] != "function_call_output" or items[position + 1]["call_id"] != call_id
            ):
                raise ValueError(f"Lost Responses reasoning or native pairing for {call_id}")

        messages = []
        for item in items:
            if item.get("type") == "function_call":
                messages.append({"role": "assistant", "tool_calls": [
                    {"id": item["call_id"], "function": {"name": item["name"]}},
                ]})
            elif item.get("type") == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
            elif "role" in item:
                messages.append(item)
        answer = super().answer({**body, "messages": messages})
        if self.reject_effort and len(self.checks) == 2:
            return replacement.HttpFailure(400, {
                "type": "invalid_request_error", "code": "unsupported_value",
                "message": f"Unsupported value: 'high' is not supported with the '{MODEL}' model. Supported values are: 'low'.",
            })
        return answer


def configure_responses(root, endpoint, *, stream=False, transport="sdk", provider="openai", model=MODEL):
    env, _ = replacement.configure("wairu", root, endpoint)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", OPENAI_API_KEY=replacement.KEY,
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    settings = profile.read_text()
    route = 'responses_api="always"\nthinking="disabled"'
    if provider == "openai":
        settings = settings.replace(f'api_key="{replacement.KEY}"\n', "")
        route = f'responses_api="auto"\ntransport="{transport}"\nparam_policy="adapt"'
    profile.write_text(settings.replace(
        'default_provider="deepseek"', 'default_provider="unavailable-startup"',
    ).replace('[providers.deepseek]', f'[providers.{provider}]').replace(
        f'default_model="{replacement.MODEL}"', f'default_model="{model}"',
    ).replace('thinking="disabled"', route).replace(
        "[wairu.protocol]\n", f"[wairu.protocol]\nstream_tools={str(stream).lower()}\n",
    ) + (
        '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n'
    ))
    return env, profile


@pytest.mark.parametrize(("provider", "model", "launcher", "interactive", "store"), [
    pytest.param("deepseek", "deepseek-v4-flash", "wairu", False, "json", id="deepseek-responses"),
    pytest.param("kimi", "kimi-k2.5", "wairu-next", False, "json", id="kimi-chat"),
    pytest.param("kimi", "kimi-k2.5", "wairu-next", True, "json", id="kimi-chat-interactive"),
    pytest.param("deepseek", "deepseek-v4-flash", "wairu", False, "sqlite", id="deepseek-responses-sqlite"),
    pytest.param("kimi", "kimi-k2.5", "wairu-next", True, "sqlite", id="kimi-chat-interactive-sqlite"),
])
def test_budgeted_foreground_cutoff_replays_the_original_reply_without_an_edit(
    tmp_path, monkeypatch, provider, model, launcher, interactive, store,
):
    from wairu.sessions.tool_outcomes import EXIT_OUTPUT_TRUNCATED

    pytest.importorskip("openai")
    if store == "sqlite":
        pytest.importorskip("aiosqlite")
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])
    responses = provider == "deepseek"
    second_launcher = "wairu-next" if launcher == "wairu" else "wairu"

    def answer(body):
        assert body["stream"] is True and body["model"] == model
        if responses:
            assert body["store"] is False and body["max_output_tokens"] == 96
        else:
            assert body["max_completion_tokens"] == 96
        if len(script.requests) == 1:
            return "read", "read_file_lines", {"path": "quote.py"}
        if interactive and len(script.requests) == 3:
            assert not body.get("tools") and "discarded-edit" not in json.dumps(body["messages"])
            return "The file was read. The edit remains unfinished."
        assert len(script.requests) == 2
        if responses:
            [feedback] = [item for item in body["input"] if item.get("type") == "function_call_output"]
            assert feedback["call_id"] == "read"
        else:
            assert replacement.native_feedback(body["messages"], "read")[-1][0] == "reply"
        return "discarded-edit", "edit_file", {"path": "quote.py", "edits": [
            {"old": replacement.ORIGINAL, "new": replacement.EXPECTED},
        ]}

    script.answer = answer
    plain_completion = replacement.completion

    def chat_completion(body, reply):
        clipped = reply[0] == "discarded-edit"
        mime, payload = plain_completion(body, reply, fragment_tools=clipped)
        if clipped:
            head, _, tail = payload.split("\n\n", 2)
            payload = head + "\n\n" + tail.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
        return mime, payload

    if not responses:
        monkeypatch.setattr(replacement, "completion", chat_completion)
    interrupt = """
import os
import runpy
import sys
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add
async def stop(self, kind, key, **body):
    if kind == 'attempt.settled' and body.get('truncated_tool_stream') is True:
        if os.isatty(1):
            os.write(1, b'Finished saving the provider cutoff')
        os._exit(73)
    return await original(self, kind, key, **body)
CodingReceipts.add = stop
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
    def respond(body, reply):
        return responses_completion(body, reply, truncate_tool="edit_file", partial_arguments=True)

    with replacement.serve(script, responses=respond if responses else None) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True, provider=provider, model=model)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        cards = tmp_path / "cards"
        cards.mkdir()
        (cards / "writer.json").write_text(json.dumps({
            "provider": provider, "model_id": model, "model_type": "chat",
            "context": {"max_input_tokens": 32768, "max_output_tokens": 1024},
            "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
        }))
        settings = profile.read_text()
        if not responses:
            settings = settings.replace('responses_api="always"', 'responses_api="never"')
        if store == "sqlite":
            session_db = tmp_path / "sessions.db"
            settings = settings.replace(
                f'type="json"\npath={json.dumps(str(tmp_path / "sessions"))}',
                f'type="sqlite"\npath={json.dumps(str(session_db))}',
            ) + '\n[storage.sqlite]\njournal_mode="wal"\nbusy_timeout_ms=5000\n'
        profile.write_text(settings + f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n')
        entry = Path(sys.executable).with_name(launcher)

        def invoke(*args, app=launcher, cut=False, code=0):
            command = [str(entry.with_name(app))]
            if cut:
                command = [sys.executable, "-B", "-c", interrupt, *command]
            result = subprocess.run([*command, "--config", str(profile), *args], cwd=workspace, env=env,
                                    capture_output=True, text=True, timeout=90)
            assert result.returncode == code and not script.failures, (result.stdout, result.stderr, script.failures)
            return result.stdout

        budget = json.loads(invoke("budget", "create", "--usd", "1", "--max-output-tokens", "96"))["budget_id"]
        args = ("--engine", "lite", "--model", f"{provider}:{model}", "--allowed-tools", "read_file_lines,edit_file",
                "--output-format", "jsonl")
        if interactive:
            pytest.importorskip("avui")
            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            command = [sys.executable, "-B", "-c", interrupt, str(entry), "--config", str(profile), "run",
                       "--session", "cutoff-owner", "--engine", "lite", "--budget", budget,
                       "--provider", provider, "--model", model]
            with Peer(command, env, workspace, 90, tmp_path / "foreground.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(replacement.PROMPT.encode() + b"\r")
                peer.terminal(b"Finished saving the provider cutoff")
                assert peer.process.wait(timeout=10) == 73
        else:
            invoke(*args, "--record-turn", "--budget", budget, "-p", replacement.PROMPT, cut=True, code=73)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        saved = json.loads(invoke("budget", "show", budget, "--attempts"))["attempts"]
        assert len(saved) == len(script.requests) == 2 and all(row["state"] == "settled" for row in saved)
        assert (workspace / "quote.py").read_text() == replacement.ORIGINAL
        if store == "sqlite":
            profile.write_text(profile.read_text().replace("busy_timeout_ms=5000", "busy_timeout_ms=15000"))

        if interactive:
            command = [str(entry.with_name(second_launcher)), "--config", str(profile), "--resume", "cutoff-owner"]
            with Peer(command, env, workspace, 90, tmp_path / "resume.log") as peer:
                peer.terminal(b"during a tool proposal")
                peer.send(b"/quit\r")
                with pytest.raises(ValueError, match="Client closed"):
                    while True:
                        peer.read("terminal shutdown")
                assert peer.process.wait(timeout=5) == 0
        else:
            resume = (*args, "--resume-turn", turn["id"])
            output = invoke(*resume, app=second_launcher, code=EXIT_OUTPUT_TRUNCATED)
            frames = [json.loads(line) for line in output.splitlines()]
            [cutoff] = [frame for frame in frames if frame["type"] == "model.settled" and frame.get("truncated_tool_stream")]
            assert cutoff["recovered"] is True and cutoff["finish_reason"] == "length"
            assert frames[-1]["status"] == "incomplete" and frames[-1]["result"]["truncated_tool_stream"] is True
            assert not any(frame["type"] == "tool.proposed" and frame["step"] >= 1 for frame in frames)
            replay = invoke(*resume, code=EXIT_OUTPUT_TRUNCATED)
            assert json.loads(replay.splitlines()[-1])["result"] == frames[-1]["result"]
        final = json.loads(invoke("budget", "show", budget, "--attempts"))
        assert final["held"] == 0 and len(final["attempts"]) == len(script.requests) == (3 if interactive else 2)
        assert all(row["state"] == "settled" for row in final["attempts"])
        by_id = {row["id"]: row for row in final["attempts"]}
        assert all(by_id[row["id"]] == row for row in saved)
        assert (workspace / "quote.py").read_text() == replacement.ORIGINAL
        events = journal.events(str(workspace), "coding", turn["id"])
        assert sum(event["kind"] == "effect.started" for event in events) == 1
        [reconciled] = [event for event in events if event["kind"] == "attempt.reconciled"]
        assert reconciled["body"]["truncated_tool_stream"] is True and reconciled["body"]["calls"] == []
        [closed] = [event for event in events if event["kind"] == "turn.closed"]
        assert closed["body"]["truncated_tool_stream"] is True
        [staged] = [event for event in events if event["kind"] == "attempt.started" and event["body"]["step"] == 1]
        assert staged["body"]["accept_truncated_tool_stream"] is True
        if store == "sqlite":
            import sqlite3
            from contextlib import closing

            assert session_db.is_file()
            with closing(sqlite3.connect(session_db)) as database:
                assert database.execute("PRAGMA journal_mode").fetchone() == ("wal",)
                assert database.execute("PRAGMA quick_check").fetchone() == ("ok",)


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"], ids=["classic", "next"])
@pytest.mark.parametrize("first", ["kimi", "deepseek"])
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_council_recovers_a_guarded_responses_ballot_without_the_original_provider(tmp_path, launcher, first, stream):
    from wairu.sessions.spending import BudgetLedger

    pytest.importorskip("openai")
    second = "deepseek" if first == "kimi" else "kimi"
    structured = first == "deepseek"
    models = {"kimi": "kimi-k2.5", "deepseek": "deepseek-v4-flash"}
    ballot_data = {"choice": "A", "rationale": "The fixture supports A.",
                   "strongest_objection": "A could go stale.", "verification": "Check the revision."}
    ballot = json.dumps(ballot_data)
    original_usage = {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}
    usage = {**original_usage, "input_tokens_details": {"cached_tokens": 7},
             "output_tokens_details": {"reasoning_tokens": 2}}
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def answer(body):
        position = len(script.requests) - 1
        assert position < 2 and body["model"] == models[(first, second)[position]]
        assert body["max_output_tokens"] == 64 and body["stream"] is stream and body["store"] is False
        assert not body.get("tools") and "messages" not in body
        if structured:
            schema = body["text"]["format"]
            assert schema["type"] == "json_schema" and schema["name"] == "wairu_council_ballot_v1"
            assert set(schema["schema"]["required"]) <= ballot_data.keys()
        else:
            assert not body.get("text", {}).get("format")
        return ballot

    def respond(body, text):
        media, frames = responses_completion(body, text)
        return media, frames.replace(json.dumps(original_usage), json.dumps(usage))

    script.answer = answer
    interrupt = """
import os
import sys
from wairu.cli.main import main, next_main
from wairu.sessions.spending import BudgetLedger

launcher, settle = sys.argv[1:3]
del sys.argv[1:3]
finish = BudgetLedger.finish
def stop(self, budget, owner, attempt, usage, model, **kwargs):
    if owner.endswith('/seat/lead') and usage is not None:
        if settle == 'after':
            finish(self, budget, owner, attempt, usage, model, **kwargs)
        os._exit(73)
    return finish(self, budget, owner, attempt, usage, model, **kwargs)
BudgetLedger.finish = stop
(next_main if launcher == 'wairu-next' else main)()
"""
    with replacement.serve(script, responses=respond) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, provider=first, model=models[first], stream=stream)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        cards = tmp_path / "cards"
        cards.mkdir()
        for provider, model in models.items():
            (cards / f"{provider}.json").write_text(json.dumps({
                "provider": provider, "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 32768, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
        profile.write_text(profile.read_text() + (
            f'\n[providers.{second}]\napi_key="{replacement.KEY}"\nbase_url="{endpoint}/v1"\n'
            f'default_model="{models[second]}"\nresponses_api="always"\nthinking="disabled"\n'
            f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
            '\n[wairu.council]\nverified_reply_max_bytes=1024\n'
        ))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(tmp_path))
        budget = ledger.create(1_000_000_000, 64)
        resume_launcher = "wairu-next" if launcher == "wairu" else "wairu"
        after_charge = first == "deepseek"

        def invoke(*args, app=launcher, cut=False, code=0):
            executable = [str(Path(sys.executable).with_name(app))]
            if cut:
                executable = [sys.executable, "-B", "-c", interrupt, app, "after" if after_charge else "before"]
            result = subprocess.run([*executable, "--config", str(profile), "council", *args], cwd=tmp_path,
                                    env=env, capture_output=True, text=True, timeout=120)
            assert result.returncode == code and not script.failures, (result.stdout, result.stderr, script.failures)
            return json.loads(result.stdout) if result.stdout.strip() else None

        options = ("run", "--question", "Which verified outcome?", "--option", "A", "--option", "B", "--min-votes", "2",
                   "--seat", f"lead={first}:{models[first]}", "--seat", f"peer={second}:{models[second]}",
                   "--record", "--structured-ballots" if structured else "--prompt-ballots",
                   "--max-output-tokens", "64", "--order", "fixed", "--max-parallel", "1",
                   "--budget", budget, *(("--guarded-stream",) if stream else ()))
        preview = invoke(*options, "--preview-roster")["roster_preview"]
        assert all(seat.get("destination_revision") for seat in preview["seats"])
        invoke(*options, "--expect-roster", preview["sha256"], cut=True, code=73)
        assert len(script.requests) == 1
        [held] = ledger.status(budget, attempts=True)["attempts"]
        assert held["state"] == ("settled" if after_charge else "started") and held["completion_saved"] is True
        [council] = journal.streams(str(tmp_path), "council")
        [pending] = invoke("show", council["id"])["unconfirmed"]
        assert pending["seat"] == "lead" and pending["completion_saved"] is True
        profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', "", 1))

        memo = invoke("resume", council["id"], app=resume_launcher)
        assert len(script.requests) == 2 and memo["votes"]["A"] == 2
        lead, peer = memo["seats"]
        assert lead["completion_recovered"] is True and lead["spend_attempt"] == held["id"]
        assert peer["status"] == "voted"
        for seat in (lead, peer):
            assert seat["usage"]["reasoning_tokens"] == 2 and seat["usage"]["cached_tokens"] == 7
        final = ledger.status(budget, attempts=True)
        assert final["held"] == 0 and [item["state"] for item in final["attempts"]] == ["settled", "settled"]
        assert final["attempts"][0]["id"] == held["id"] and final["attempts"][0]["quote"] == held["quote"]
        assert final["attempts"][0].get("completion_saved") is None
        (tmp_path / "council-responses-grade.json").write_text(json.dumps({
            "launcher": launcher, "resume_launcher": resume_launcher,
            "recovered_provider": first, "pending_provider": second,
            "state_at_cut": held["state"], "lead_requests": 1, "peer_requests": 1,
            "structured": structured, "streamed": stream, "votes": memo["votes"], "reasoning_tokens": 4,
            "cached_input_tokens": 14, "remaining_hold": final["held"],
        }, indent=2) + "\n")


STORED_RESPONSE_ENTRY = """
import importlib
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path

from wairu.sessions import stored_response

root = Path(os.environ['FIXTURE_ROOT'])
http = importlib.import_module('httpx2' if importlib.util.find_spec('httpx2') else 'httpx')

async def transport(_self, request):
    assert request.url.host == 'api.openai.com'
    if request.url.path == '/v1/models':
        return http.Response(200, json={'object': 'list', 'data': []})
    body = json.loads(request.content) if request.content else None
    with (root / 'requests.jsonl').open('a') as file:
        file.write(json.dumps([request.method, request.url.path, dict(request.url.params), body]) + '\\n')
    if request.method == 'GET':
        assert request.url.path == ('/v1/responses/resp_final' if os.environ['FIXTURE_STEP'] == '1' else '/v1/responses/resp_fixture')
        assert dict(request.url.params) == {'stream': 'true', 'starting_after': '0'}
        if os.getenv('FIXTURE_EXPIRED'):
            return http.Response(404, json={'error': {'message': 'Fixture operation unavailable'}})
        fixture = 'resumed-final.sse' if os.environ['FIXTURE_STEP'] == '1' else 'resumed.sse'
    else:
        assert request.url.path == '/v1/responses'
        assert body['stream'] is body['background'] is body['store'] is True
        feedback = [item for item in body['input'] if item.get('type') == 'function_call_output']
        if feedback:
            assert len(feedback) == 1 and feedback[0]['call_id'] == 'verify'
            fixture = 'final.sse'
        else:
            fixture = 'initial.sse' if os.environ['FIXTURE_STEP'] == '1' else 'created.sse'
    return http.Response(200, headers={'Content-Type': 'text/event-stream'}, text=(root / fixture).read_text())

http.AsyncHTTPTransport.handle_async_request = transport
if os.getenv('FIXTURE_CUT'):
    write = stored_response._write_checkpoint
    def cut(turn, attempt, checkpoint):
        write(turn, attempt, checkpoint)
        if attempt['step'] == int(os.environ['FIXTURE_STEP']):
            os._exit(76)
    stored_response._write_checkpoint = cut
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""


SWARM_STORED_RESPONSE_ENTRY = """
import importlib
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path
from threading import Event

from wairu.sessions import stored_response
from wairu.sessions.swarm_receipts import SwarmReceipts

root = Path(os.environ['FIXTURE_ROOT'])
http = importlib.import_module('httpx2' if importlib.util.find_spec('httpx2') else 'httpx')
sibling_done = Event()

async def transport(_self, request):
    assert request.url.host == 'api.openai.com'
    if request.url.path == '/v1/models':
        return http.Response(200, json={'object': 'list', 'data': []})
    if request.method == 'GET':
        assert request.url.path == '/v1/responses/resp_feedback'
        assert dict(request.url.params) == {'stream': 'true', 'starting_after': '0'}
        phase, fixture = 'feedback', 'feedback-replay.sse'
    else:
        assert request.method == 'POST' and request.url.path == '/v1/responses'
        body = json.loads(request.content)
        assert body['stream'] is body['background'] is body['store'] is True
        feedback = [item for item in body['input'] if item.get('type') == 'function_call_output']
        if feedback:
            assert len(feedback) == 1 and feedback[0]['call_id'] == 'read'
            assert 'stored fixture line' in feedback[0]['output']
            phase, fixture = 'feedback', 'feedback.sse'
        elif 'SIBLING-ASSIGNMENT' in json.dumps(body['input']):
            phase, fixture = 'sibling', 'sibling.sse'
        else:
            phase, fixture = 'initial', 'initial.sse'
    with (root / 'requests.jsonl').open('a') as file:
        file.write(json.dumps([request.method, phase]) + '\\n')
    if request.method == 'GET' and os.getenv('FIXTURE_UNAVAILABLE'):
        return http.Response(404, json={'error': {'message': 'Fixture operation unavailable'}})
    return http.Response(200, headers={'Content-Type': 'text/event-stream'}, text=(root / fixture).read_text())

http.AsyncHTTPTransport.handle_async_request = transport
if os.getenv('FIXTURE_CUT'):
    write = stored_response._write_checkpoint
    def cut(turn, attempt, checkpoint):
        write(turn, attempt, checkpoint)
        if turn.worker.member == 1 and attempt['step'] == 1:
            os._exit(76 if sibling_done.wait(30) else 77)
    stored_response._write_checkpoint = cut

    record_result = SwarmReceipts.member_event
    async def settled(self, ordinal, result, **kwargs):
        await record_result(self, ordinal, result, **kwargs)
        if ordinal == 2 and result is not None and result.ok:
            sibling_done.set()
    SwarmReceipts.member_event = settled
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""


COUNCIL_STORED_RESPONSE_ENTRY = """
import asyncio
import importlib
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path

from wairu.sessions import council_openai_response
from wairu.sessions.journal import JournalWriter

root = Path(os.environ['FIXTURE_ROOT'])
interrupted = os.environ['COUNCIL_INTERRUPTED']
peer = os.environ.get('FIXTURE_PEER')
peer_mode = os.environ.get('FIXTURE_PEER_MODE')
http = importlib.import_module('httpx2' if importlib.util.find_spec('httpx2') else 'httpx')
sibling_done = asyncio.Event()
joined_lookups = asyncio.Event()
observed_lookups = set()

async def transport(_self, request):
    assert request.url.host == 'api.openai.com'
    if request.url.path == '/v1/models':
        return http.Response(200, json={'object': 'list', 'data': []})
    if request.method == 'GET':
        model = request.url.path.removeprefix('/v1/responses/resp_')
        assert model == interrupted or (peer_mode == 'accepted' and model == peer)
        assert dict(request.url.params) == {'stream': 'true', 'starting_after': '0'}
        fixture = model + '-replay.sse'
    else:
        assert request.method == 'POST' and request.url.path == '/v1/responses'
        body = json.loads(request.content)
        model = body['model']
        assert body['stream'] is body['background'] is body['store'] is True and not body.get('tools')
        cut_model = model == interrupted or (peer_mode == 'accepted' and model == peer)
        fixture = model + ('-created.sse' if cut_model and os.getenv('FIXTURE_CUT') else '.sse')
    with (root / 'requests.jsonl').open('a') as file:
        file.write(json.dumps([request.method, model]) + '\\n')
    if request.method == 'GET' and os.getenv('FIXTURE_CONCURRENT_LOOKUPS'):
        observed_lookups.add(model)
        if len(observed_lookups) == 2:
            joined_lookups.set()
        await asyncio.wait_for(joined_lookups.wait(), timeout=8)
    if request.method == 'POST' and os.getenv('FIXTURE_CUT') and peer_mode == 'unknown' and model == peer:
        sibling_done.set()
        await asyncio.Event().wait()
    if request.method == 'GET' and os.getenv('FIXTURE_UNAVAILABLE') in ('1', model):
        return http.Response(404, json={'error': {'message': 'Fixture operation unavailable'}})
    return http.Response(200, headers={'Content-Type': 'text/event-stream'}, text=(root / fixture).read_text())

http.AsyncHTTPTransport.handle_async_request = transport
if os.getenv('FIXTURE_CUT'):
    record_checkpoint = council_openai_response.CouncilOpenAIResponse.record
    async def cut(self, record, checkpoint):
        await record_checkpoint(self, record, checkpoint)
        operation = checkpoint['operation']['response_id']
        if peer_mode == 'accepted' and operation == 'resp_' + peer:
            sibling_done.set()
        if operation == 'resp_' + interrupted:
            try:
                await asyncio.wait_for(sibling_done.wait(), timeout=20)
            except TimeoutError:
                os._exit(77)
            os._exit(76)
    council_openai_response.CouncilOpenAIResponse.record = cut

    record_group = JournalWriter.record_group
    async def settled(self, events, *args, **kwargs):
        result = await record_group(self, events, *args, **kwargs)
        if any(kind == 'seat.returned' and body['record']['seat'] == 'peer' for _, kind, body in events):
            sibling_done.set()
        return result
    JournalWriter.record_group = settled
    record = JournalWriter.record
    async def settled_single(self, command, kind, body, *args, **kwargs):
        result = await record(self, command, kind, body, *args, **kwargs)
        if kind == 'seat.returned' and body['record']['seat'] == 'peer':
            sibling_done.set()
        return result
    JournalWriter.record = settled_single
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""


def _council_responses_cli(tmp_path, interrupted, replies):
    import llmcore
    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    env, profile = configure_responses(tmp_path, "https://api.openai.com")
    profile.write_text(profile.read_text().replace('responses_api="auto"', 'responses_api="always"').replace(
        "[wairu.protocol]", "[wairu.protocol]\nrecover_openai_stored_responses=true",
    ))
    env["PYTHONPATH"] = os.pathsep.join(str(Path(package.__file__).resolve().parents[1]) for package in (wairu, llmcore))
    env.update(FIXTURE_ROOT=str(tmp_path), COUNCIL_INTERRUPTED=interrupted)
    for model, answer in replies.items():
        _, wire = responses_completion({"stream": True, "model": model}, json.dumps(answer))
        wire = wire.replace("resp_fixture", f"resp_{model}")
        (tmp_path / f"{model}.sse").write_text(wire)
        opening, remainder = wire.split("\n\n", 1)
        (tmp_path / f"{model}-created.sse").write_text(opening + "\n\n")
        (tmp_path / f"{model}-replay.sse").write_text(remainder)
    entry = Path(sys.executable).with_name("wairu")
    base = ["-B", "-c", COUNCIL_STORED_RESPONSE_ENTRY, str(entry), "--config", str(profile), "council"]

    def cli(*args, expected=0, **stage):
        code, timed_out, output, error = replacement.invoke(sys.executable, [*base, *args], {**env, **stage}, workspace, 45)
        assert not timed_out and code in (expected if isinstance(expected, tuple) else (expected,)), (
            code, output.decode(), error.decode(),
        )
        return output, error

    return cli, workspace, profile, SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")


@pytest.mark.parametrize("scenario", ["voter", "facilitator", "paused-voter"])
def test_council_resumes_an_accepted_openai_text_reply(tmp_path, scenario):
    from wairu.cli.commands.council import format_memo
    from wairu.sessions.swarm_scheduling import RouteScheduler

    moderated = scenario == "facilitator"
    lead, peer, moderator = MODEL, "gpt-6-sol", "gpt-5"
    interrupted = moderator if moderated else lead
    ballot = {"choice": "A", "rationale": "Original ballot", "strongest_objection": "Check the scope",
              "verification": "Run the original check"}
    cli, workspace, profile, journal = _council_responses_cli(tmp_path, interrupted, {
        lead: ballot, peer: {**ballot, "choice": "B"}, moderator: {"challenges": []},
    })
    if not moderated:
        RouteScheduler(journal, str(workspace)).set_route_limit("openai", lead, 1)
    options = ["--facilitator", f"openai:{moderator}", "--max-rounds", "2"] if moderated else ["--max-rounds", "1"]
    cli("run", "--question", "Which change should ship?", "--option", "A", "--option", "B",
        "--seat", f"lead=openai:{lead}", "--seat", f"peer=openai:{peer}", "--record", "--prompt-ballots",
        *options, expected=76, FIXTURE_CUT="1")
    [council] = journal.streams(str(workspace), "council")
    council_id = council["id"]
    report = json.loads(cli("show", council_id)[0])
    [pending] = report["unconfirmed"]
    assert pending["openai_response_accepted"] is True
    assert pending["role"] == ("facilitator" if moderated else "seat")
    assert f"resp_{interrupted}" not in json.dumps(report)
    assert "OpenAI accepted" in format_memo(report) and "--retry-unknown-at" not in format_memo(report)
    with journal.transaction() as db:
        [saved] = db.execute("SELECT checkpoint FROM council_openai_response_checkpoints WHERE start_seq=?",
                             (pending["started_seq"],))
        checkpoint = json.loads(saved["checkpoint"])["response"]
        assert checkpoint.keys() == {"version", "target", "operation", "scheduled"}
        assert checkpoint["scheduled"] is not moderated
        assert "Which change should ship?" not in saved["checkpoint"]

    resume = ("resume", council_id)
    _, error = cli(*resume, "--retry-unknown-at", str(report["through_seq"]), "--retry-request",
                   str(pending["started_seq"]), expected=(1, 2))
    assert b"Resume the accepted OpenAI Council response" in error
    _, error = cli(*resume, expected=(1, 2), FIXTURE_UNAVAILABLE="1")
    assert b"OpenAI accepted the Council request" in error
    assert json.loads(cli("show", council_id)[0])["unconfirmed"] == [pending]

    if scenario == "paused-voter":
        active = report["active"]
        cli("pause", council_id, "--round", str(active["round"]), "--revision", str(active["brief_revision"]),
            "--seal", str(active["seal_seq"]))
        paused = json.loads(cli("show", council_id)[0])
        assert paused["status"] == "paused" and paused["unconfirmed"] == [pending]
        assert "--retry-unknown-at" not in format_memo(paused)
        resume += ("--pause-seq", str(paused["pause"]["pause_seq"]))

    profile.write_text(profile.read_text().replace("recover_openai_stored_responses=true", "recover_openai_stored_responses=false"))
    result = json.loads(cli(*resume)[0])
    assert json.loads(cli("show", council_id)[0]) == result
    recovered = result["rounds"][1]["facilitation"] if moderated else result["seats"][0]
    assert recovered["completion_recovered"] is True and recovered["attempt"] == 1
    assert recovered["usage"]["token_source"] == "provider" and recovered["usage"]["total_tokens"] == 25
    assert recovered["status"] == ("published" if moderated else "voted")
    if not moderated:
        assert recovered["ballot"]["rationale"] == "Original ballot"
    calls = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert [call for call in calls if call[0] == "GET"] == [["GET", interrupted]] * 2
    assert sorted(call[1] for call in calls if call[0] == "POST") == sorted(
        [lead, peer, moderator, lead, peer] if moderated else [lead, peer]
    )
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM council_openai_response_checkpoints").fetchone()[0] == 0
    assert not list((tmp_path / "sessions").rglob("*.json"))


@pytest.mark.parametrize("scenario", ["unknown", "paused-unknown", "accepted"])
def test_council_settles_a_recoverable_seat_while_a_peer_stays_pending(tmp_path, scenario):
    from wairu.cli.commands.council import format_memo

    lead, peer, queued = MODEL, "gpt-6-sol", "gpt-5"
    ballot = {"choice": "A", "rationale": "Original ballot", "strongest_objection": "Check the scope",
              "verification": "Run the original check"}
    cli, workspace, _, journal = _council_responses_cli(tmp_path, lead, {
        lead: ballot, peer: {**ballot, "choice": "B"}, queued: ballot,
    })
    peer_mode = "accepted" if scenario == "accepted" else "unknown"
    fixture = {"FIXTURE_PEER": peer, "FIXTURE_PEER_MODE": peer_mode}
    cli("run", "--question", "Which change should ship?", "--option", "A", "--option", "B",
        "--seat", f"lead=openai:{lead}", "--seat", f"peer=openai:{peer}", "--seat", f"queued=openai:{queued}",
        "--record", "--prompt-ballots", "--max-rounds", "1", "--max-parallel", "2",
        expected=76, FIXTURE_CUT="1", **fixture)
    [council] = journal.streams(str(workspace), "council")
    council_id = council["id"]
    before = json.loads(cli("show", council_id)[0])
    pending = {request["seat"]: request for request in before["unconfirmed"]}
    assert set(pending) == {"lead", "peer"} and pending["lead"]["openai_response_accepted"]
    assert bool(pending["peer"].get("openai_response_accepted")) is (peer_mode == "accepted")
    resume = ("resume", council_id)
    if scenario == "paused-unknown":
        active = before["active"]
        cli("pause", council_id, "--round", str(active["round"]), "--revision", str(active["brief_revision"]),
            "--seal", str(active["seal_seq"]))
        paused = json.loads(cli("show", council_id)[0])
        assert "--retry-unknown-at" not in format_memo(paused)
        partial_resume = (*resume, "--pause-seq", str(paused["pause"]["pause_seq"]))
    else:
        partial_resume = resume
    concurrent = {"FIXTURE_CONCURRENT_LOOKUPS": "1"} if peer_mode == "accepted" else {}
    result = json.loads(cli(*partial_resume, expected=1, FIXTURE_UNAVAILABLE=peer, **fixture, **concurrent)[0])
    assert result["status"] == "incomplete" and result["unconfirmed"] == [pending["peer"]]
    [settled] = [row for row in result["events"] if row["kind"] == "seat.returned"]
    assert settled["body"]["record"]["seat"] == "lead" and settled["body"]["record"]["attempt"] == 1
    assert settled["body"]["record"]["completion_recovered"] is True
    assert settled["body"]["record"]["ballot"] == ballot
    assert not any(row["kind"] in {"owner.retry_authorized", "round.sealed"} for row in result["events"])
    assert json.loads(cli("show", council_id)[0]) == result

    def calls():
        return [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]

    gathered = [["GET", lead]] + ([["GET", peer]] if peer_mode == "accepted" else [])
    assert sorted(calls()) == sorted([["POST", lead], ["POST", peer], *gathered])
    if peer_mode == "unknown":
        cli(*resume, "--retry-unknown-at", str(result["through_seq"]), "--retry-request",
            str(pending["peer"]["started_seq"]), expected=1, **fixture)
    result = json.loads(cli(*resume, **fixture)[0])
    peer_attempt = 2 if peer_mode == "unknown" else 1
    assert {row["seat"]: row["attempt"] for row in result["seats"]} == {"lead": 1, "peer": peer_attempt, "queued": 1}
    assert [method for method, model in calls() if model == lead] == ["POST", "GET"]
    assert [method for method, model in calls() if model == peer] == (
        ["POST", "POST"] if peer_mode == "unknown" else ["POST", "GET", "GET"]
    )


@pytest.mark.parametrize("step", [0, 1])
def test_resume_accepted_responses_without_a_second_generation(tmp_path, step):
    """Kill the CLI after checkpointing a proposal or its native feedback reply."""
    import llmcore
    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    env, profile = configure_responses(tmp_path, "https://api.openai.com", stream=True)
    profile.write_text(profile.read_text().replace('responses_api="auto"', 'responses_api="always"').replace(
        "[wairu.protocol]", "[wairu.protocol]\nrecover_openai_stored_responses=true",
    ))
    env["PYTHONPATH"] = os.pathsep.join(str(Path(package.__file__).resolve().parents[1]) for package in (wairu, llmcore))
    env["FIXTURE_ROOT"] = str(tmp_path)
    env["FIXTURE_STEP"] = str(step)
    command = "printf 'verified\\n' >> checked.txt"
    body = {"stream": True, "model": MODEL}
    _, original = responses_completion(body, ("verify", "run_command", {"command": command}))
    header, remains = original.split("\n\n", 1)
    (tmp_path / "initial.sse").write_text(original)
    (tmp_path / "created.sse").write_text(header + "\n\n")
    (tmp_path / "resumed.sse").write_text(remains)
    _, final = responses_completion(body, "The verification finished.")
    final = final.replace("resp_fixture", "resp_final")
    (tmp_path / "final.sse").write_text(final)
    (tmp_path / "resumed-final.sse").write_text(final.split("\n\n", 1)[1])
    entry = Path(sys.executable).with_name("wairu")
    base = ["-B", "-c", STORED_RESPONSE_ENTRY, str(entry), "--config", str(profile)]

    def cli(args, expected=0, **stage):
        code, timed_out, output, error = replacement.invoke(sys.executable, [*base, *args], {**env, **stage}, workspace, 45)
        assert not timed_out and code == expected, (code, output.decode(), error.decode())
        return output

    cli(["--record-turn", "--engine", "lite", "--provider", "openai", "--model", MODEL,
         "--output-format", "jsonl", "--allowed-tools", "run_command", "-p", "Verify this workspace."],
        76, FIXTURE_CUT="1")
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [turn] = journal.streams(str(workspace), "coding")
    turn_id = turn["id"]
    from wairu.sessions.turn_recovery import read_turn_recovery

    snapshot = read_turn_recovery(journal, str(workspace), turn_id)
    assert snapshot["recovery"]["state"] == "openai_response_accepted"
    assert snapshot["recovery"]["retry_eligible"] is False
    assert "resp_fixture" not in json.dumps(snapshot)
    assert (workspace / "checked.txt").exists() == bool(step)

    resume = ["--resume-turn", turn_id, "--output-format", "jsonl"]
    if step == 0:
        assert b"OpenAI accepted" in cli(resume, 1, FIXTURE_EXPIRED="1")
        snapshot = read_turn_recovery(journal, str(workspace), turn_id)
        cli([*resume, "--retry-provider-at", str(snapshot["through_seq"])], 1)
        assert not (workspace / "checked.txt").exists()

    # Resume also honors the original opt-in after the config default changes.
    profile.write_text(profile.read_text().replace("recover_openai_stored_responses=true", "recover_openai_stored_responses=false"))
    result = cli(resume)
    assert "The verification finished." in result.decode()
    assert (workspace / "checked.txt").read_text().splitlines() == ["verified"]
    assert "The verification finished." in cli(resume).decode()
    calls = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert [call[0] for call in calls] == (["POST", "GET", "GET", "POST"] if step == 0 else ["POST", "POST", "GET"])
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM coding_openai_response_checkpoints WHERE stream=?", (turn_id,)).fetchone()[0] == 0


def test_swarm_recovers_original_openai_reply_after_native_feedback(tmp_path):
    """Recover one scheduled worker without resending its verified read or restarting a settled sibling."""
    import llmcore
    import wairu

    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_retry import SAVED_OPENAI_RESPONSE

    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    (workspace / "proof.txt").write_text("stored fixture line\n")
    env, profile = configure_responses(tmp_path, "https://api.openai.com", stream=True)
    profile.write_text(profile.read_text().replace('responses_api="auto"', 'responses_api="always"').replace(
        "[wairu.protocol]", "[wairu.protocol]\nrecover_openai_stored_responses=true",
    ))
    env["PYTHONPATH"] = os.pathsep.join(str(Path(package.__file__).resolve().parents[1]) for package in (wairu, llmcore))
    env["FIXTURE_ROOT"] = str(tmp_path)
    body = {"stream": True, "model": MODEL}
    for stage, answer in (
        ("initial", ("read", "read_file_lines", {"path": "proof.txt", "offset": 1, "limit": 1})),
        ("feedback", "The verified line is stored fixture line. GOAL_COMPLETE"),
        ("sibling", "The independent sibling is complete. GOAL_COMPLETE"),
    ):
        _, raw = responses_completion(body, answer)
        raw = raw.replace("resp_fixture", f"resp_{stage}")
        (tmp_path / f"{stage}.sse").write_text(raw)
        if stage == "feedback":
            (tmp_path / "feedback-replay.sse").write_text(raw.split("\n\n", 1)[1])
    entry = Path(sys.executable).with_name("wairu")
    base = ["-B", "-c", SWARM_STORED_RESPONSE_ENTRY, str(entry), "--config", str(profile)]

    def cli(args, expected=0, **stage):
        code, timed_out, output, error = replacement.invoke(sys.executable, [*base, *args], {**env, **stage}, workspace, 70)
        assert not timed_out and code == expected, (code, output.decode(), error.decode())
        return output, error

    cli(["swarm", "run", "--stream", "--task", "Review line 1 of proof.txt using its numbered reader.",
         "--task", "SIBLING-ASSIGNMENT: Confirm the independent control.", "--model", f"openai:{MODEL}"],
        76, FIXTURE_CUT="1")
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [batch] = journal.streams(str(workspace), "swarm")
    batch_id = batch["id"]
    roster = read_swarm(journal, str(workspace), batch_id)
    worker, sibling = roster["members"]
    assert worker["dispatch_state"] == SAVED_OPENAI_RESPONSE and sibling["state"] == "completed"
    assert "resp_feedback" not in json.dumps(roster)
    assert roster["generation"] == 1

    profile.write_text(profile.read_text().replace("recover_openai_stored_responses=true", "recover_openai_stored_responses=false"))
    resume = ["swarm", "resume", batch_id, "--member", "1"]
    _, refusal = cli([*resume, "--generation", "1", "--restart-member", "1", "--retry-unknown"], 2)
    assert b"accepted OpenAI response" in refusal
    cli([*resume, "--generation", "1"], 1, FIXTURE_UNAVAILABLE="1")
    pending = read_swarm(journal, str(workspace), batch_id)
    assert pending["members"][0]["dispatch_state"] == SAVED_OPENAI_RESPONSE
    assert pending["members"][1] == sibling
    cli([*resume, "--generation", str(pending["generation"])])
    final = read_swarm(journal, str(workspace), batch_id)
    assert final["members"][1] == sibling
    assert "stored fixture line" in json.dumps(final["members"][0]["result"])
    calls = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert sorted(calls) == [["GET", "feedback"], ["GET", "feedback"], ["POST", "feedback"],
                             ["POST", "initial"], ["POST", "sibling"]]
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM coding_openai_response_checkpoints").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM events WHERE kind='tool.result'").fetchone()[0] == 1


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
def test_recorded_darwin_distinguishes_partial_usage_from_measured_zero(tmp_path, transport):
    from tests.integration.test_recorded_darwin import invoke

    plan = "1. Answer the fixture directly."
    answer = "Final Answer: Recorded usage checked."
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda body: (
        plan if "strategic planning agent" in json.dumps(body) else answer
    ))

    def partial_usage(body, text):
        mime, content = responses_completion(body, text)
        assert mime == "application/json"
        response = json.loads(content)
        response["usage"] = ({"input_tokens": 24} if text == plan else {
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
        })
        return mime, json.dumps(response)

    with replacement.serve(script, responses=partial_usage) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, transport=transport)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text().replace('responses_api="auto"', 'responses_api="always"'))
        run = invoke(tmp_path, env, profile, "--engine", "darwin", "--record-turn", "--provider", "openai",
                     "--model", MODEL, "--output-format", "json", "-p", "Reply with the fixture result.")
        assert run.returncode == 0 and not script.failures, (run.stdout, run.stderr, script.failures)
        turn = json.loads(run.stdout)["turn_id"]
    assert len(script.requests) == 2
    assert all(request["path"] == "/v1/responses" for request in script.requests)

    reopened = invoke(tmp_path, env, profile, "turn", "usage", turn, "--json")
    assert reopened.returncode == 0, reopened.stderr
    report = json.loads(reopened.stdout)
    assert report["token_coverage"] == {"input": 2, "output": 1, "total": 1}
    assert report["measured_total_tokens"] == 0
    assert report["token_details"]["reasoning_tokens"] == {"tokens": 0, "samples": 1}
    page = invoke(tmp_path, env, profile, "turn", "usage", turn, "--attempts", "--json")
    assert page.returncode == 0, page.stderr
    zero, partial = json.loads(page.stdout)["requests"]
    assert (zero["prompt_tokens"], zero["completion_tokens"], zero["reasoning_tokens"]) == (0, 0, 0)
    assert partial["prompt_tokens"] == 24 and "completion_tokens" not in partial and "cost" not in partial
    assert "cached_tokens" not in zero and "cached_tokens" not in partial
    rendered = invoke(tmp_path, env, profile, "turn", "usage", turn, "--attempts")
    assert rendered.returncode == 0, rendered.stderr
    assert "0 in / 0 out" in rendered.stdout and "24 in / Unavailable out" in rendered.stdout
    assert len(script.requests) == 2


@pytest.mark.parametrize("mode", ["enabled", "disabled", "streamed", "unsolicited"])
def test_responses_verifier_synthesis_preserves_catalog_across_restart(tmp_path, mode):
    import llmcore

    import wairu
    from wairu.sessions.tool_outcomes import EXIT_TOOL_REJECTED

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    command = "printf 'verified\\n' >> checked.txt"
    enabled = mode != "disabled"
    streamed = mode in {"streamed", "unsolicited"}
    expected_exit = EXIT_TOOL_REJECTED if mode == "unsolicited" else 0

    def read_result(output):
        if streamed:
            return json.loads(output.splitlines()[-1])["result"]
        return json.loads(output)

    class Verifier:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            if any(item.get("call_id") == "verify" and item["type"] == "function_call_output"
                   for item in body["input"]):
                if mode == "unsolicited":
                    return "unexpected", "run_command", {"command": "touch unexpected.txt"}
                return "The required check passed."
            if [tool["name"] for tool in body.get("tools", ())] == ["run_command"]:
                return "verify", "run_command", {"command": command}
            return "Ready to run the required check."

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add_call

async def add(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == "tool.result" and wire_id == "verify":
        os._exit(76)

CodingReceipts.add_call = add
main()
"""
    with replacement.serve(script := Verifier(), responses=responses_completion) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True)
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
            str(Path(package.__file__).resolve().parents[1]) for package in (wairu, llmcore)
        ))
        config = profile.read_text().replace('responses_api="auto"', 'responses_api="always"')
        setting = f"preserve_responses_tool_cache={json.dumps(enabled)}"
        profile.write_text(config.replace("[wairu.protocol]", "[wairu.protocol]\n" + setting))
        flags = ["--config", str(profile), "--engine", "lite", "--provider", "openai", "--model", MODEL,
                 "--output-format", "jsonl" if streamed else "json", "--allowed-tools", "run_command"]
        code, timed_out, _, error = replacement.invoke(
            sys.executable, ["-P", "-c", cut, *flags, "--record-turn", "--require-check", command,
                             "--reserve-check-round", "--max-tool-rounds", "3", "-p", "Verify this project."],
            env, workspace, 45,
        )
        assert not timed_out and code == 76, (code, error.decode(), script.failures)
        assert (workspace / "checked.txt").read_text().splitlines() == ["verified"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace.resolve()), "coding")
        # Resume under the admitted setting even if the preference changes.
        profile.write_text(profile.read_text().replace(setting, f"preserve_responses_tool_cache={json.dumps(not enabled)}"))
        resume = [*flags, "--resume-turn", turn["id"]]
        code, timed_out, output, error = replacement.invoke(entry, resume, env, workspace, 45)
        assert not timed_out and code == expected_exit, (code, output.decode(), error.decode(), script.failures)
        result = read_result(output)
        assert result["required_check"]["status"] == "passed"
        if mode != "unsolicited":
            assert result["response"] == "The required check passed."
        assert (workspace / "checked.txt").read_text().splitlines() == ["verified"]
        assert not (workspace / "unexpected.txt").exists()
        assert len(script.requests) == 3 and not script.failures
        _, verifier, synthesis = [request["body"] for request in script.requests]
        assert [tool["name"] for tool in verifier["tools"]] == ["run_command"]
        if enabled:
            assert synthesis.get("tool_choice") == "none" and synthesis["tools"] == verifier["tools"]
        else:
            assert not synthesis.get("tools") and synthesis.get("tool_choice") is None
        # The paired native result is still in the actual final request.
        assert any(item.get("call_id") == "verify" and item["type"] == "function_call_output"
                   for item in synthesis["input"])
        events = journal.events(str(workspace.resolve()), "coding", turn["id"])
        opened = [event["body"] for event in events if event["kind"] == "attempt.started"]
        assert len(opened) == 3
        assert opened[-1]["tool_inventory"]["counts"]["requested"] == 0
        assert opened[-1].get("disabled_tool_catalog_sha256") == (
            opened[-2]["tool_inventory"]["request_sha256"] if enabled else None
        )
        assert sum(event["kind"] == "effect.started" for event in events) == 1
        if mode == "unsolicited":
            [final] = [event["body"] for event in events if event["kind"] == "attempt.settled" and event["body"]["step"] == 2]
            assert final["tool_rejection"]["issue"]["code"] == "unadvertised_tool" and final["calls"] == []
        if streamed:
            settled = {row["step"]: row for line in output.splitlines()
                       if (row := json.loads(line))["type"] == "model.settled"}
            assert settled[2]["context"]["tool_schema_tokens"] == settled[1]["context"]["tool_schema_tokens"] > 0
        code, timed_out, replay, error = replacement.invoke(entry, resume, env, workspace, 30)
        assert not timed_out and code == expected_exit and read_result(replay) == result, error.decode()
        assert len(script.requests) == 3


# Keep SDK admission and destination verification active. Only the fixture's
# terminal HTTP transport rewrites the verified request to loopback.
GUARDED_RESPONSES_ENTRY = """
import importlib
import os
import runpy
import sys
from wairu.sessions.coding_receipts import CodingReceipts

def loopback(send):
    async def dispatch(self, request):
        assert str(request.url) in ('https://api.openai.com/v1/responses', 'https://api.openai.com/v1/models',
                                    'https://api.openai.com/v1/responses/input_tokens')
        request.url = request.url.copy_with(scheme='http', host='127.0.0.1', port=int(os.environ['FIXTURE_PORT']))
        return await send(self, request)
    return dispatch

for name in ('httpx', 'httpx2'):
    if importlib.util.find_spec(name) is not None:
        transport = importlib.import_module(name).AsyncHTTPTransport
        transport.handle_async_request = loopback(transport.handle_async_request)

if os.getenv('CUT_AFTER_PROVIDER_SAVE'):
    add = CodingReceipts.add
    async def cut(self, kind, key, **body):
        if kind == 'attempt.settled' and body.get('step') == 1:
            os._exit(73)
        return await add(self, kind, key, **body)
    CodingReceipts.add = cut
if os.getenv('CUT_BEFORE_PROVIDER_SETTLEMENT'):
    from wairu.sessions.spending import BudgetGuard

    finish = BudgetGuard.finish
    verified = 0
    async def cut_before_settlement(self, attempt, *, usage, model, **kwargs):
        global verified
        if usage is not None:
            verified += 1
            if verified == 2:
                os._exit(73)
        return await finish(self, attempt, usage=usage, model=model, **kwargs)
    BudgetGuard.finish = cut_before_settlement
if window_file := os.getenv('FIXTURE_INPUT_WINDOW'):
    from pathlib import Path
    from llmcore.context.recovery import ContextRecoveryDispatch
    check = ContextRecoveryDispatch.check
    def record_window(self, body, **kwargs):
        result = check(self, body, **kwargs)
        Path(window_file).write_text(str(self.policy.input_limit(result.context_window, result.reserved_tokens)))
        return result
    ContextRecoveryDispatch.check = record_window
if os.getenv('CUT_AFTER_COUNTED_RETRY'):
    add = CodingReceipts.add
    async def cut_retry(self, kind, key, **body):
        result = await add(self, kind, key, **body)
        if kind == 'context.retry.prepared':
            os._exit(74)
        return result
    CodingReceipts.add = cut_retry
if os.getenv('FIXTURE_BUSY_ADMISSION_ONCE'):
    import sqlite3
    from contextlib import closing
    from wairu.sessions.spending import BudgetLedger

    reserve = BudgetLedger.reserve
    def contended_reservation(self, *args, **kwargs):
        BudgetLedger.reserve = reserve
        with closing(sqlite3.connect(self.journal.path, isolation_level=None, timeout=0)) as blocker:
            blocker.execute('BEGIN IMMEDIATE')
            try:
                with self.journal.transaction(write=True, timeout=0):
                    raise AssertionError('The SQLite write lock was bypassed')
            finally:
                blocker.rollback()
    BudgetLedger.reserve = contended_reservation
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""


@pytest.mark.parametrize(("count_input", "before_settlement"), [(False, False), (True, False), (True, True)])
def test_budgeted_responses_resumes_a_saved_tool_call_at_the_original_effort(
    tmp_path, monkeypatch, count_input, before_settlement,
):
    pytest.importorskip("openai")
    if before_settlement:
        from llmcore.api import LLMCore

        if not hasattr(LLMCore, "recover_card_native_completion"):
            pytest.skip("requires llmcore staged native card replies")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = ResponsesCodingScript(workspace, stream=True, effort="high")
    counts = []

    def count(body):
        counts.append(body)
        return {"object": "response.input_tokens", "input_tokens": 20}

    with replacement.serve(script, responses=responses_completion, count_responses=count) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True)
        profile.write_text(profile.read_text().replace(f'base_url="{endpoint}/v1"\n',
                                                      f'guarded_responses_input_count={str(count_input).lower()}\n'))
        env["FIXTURE_PORT"] = endpoint.rsplit(":", 1)[1]
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        entry = Path(sys.executable).with_name("wairu")
        base = [sys.executable, "-B", "-c", GUARDED_RESPONSES_ENTRY, str(entry), "--config", str(profile)]

        def cli(args, expected=0, *, cut=False, timeout=55):
            stage = "CUT_BEFORE_PROVIDER_SETTLEMENT" if before_settlement else "CUT_AFTER_PROVIDER_SAVE"
            child_env = {**env, **({stage: "1"} if cut else {})}
            code, expired, output, error = replacement.invoke(base[0], [*base[1:], *args], child_env, workspace, timeout)
            assert not expired and code == expected and not script.failures, (output, error, script.failures)
            return json.loads(output) if output.strip() else None

        budget = cli(["budget", "create", "--usd", "0.05" if count_input else "10",
                      "--max-output-tokens", "64"])["budget_id"]
        cli(["--record-turn", "--engine", "lite", "--model", f"openai:{MODEL}", "--effort", "high",
             "--budget", budget, "--allowed-tools", "edit_file,run_command", "-p", replacement.PROMPT], 73, cut=True)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
        charges = cli(["budget", "show", budget, "--attempts"])["attempts"]
        assert [attempt["state"] for attempt in charges] == ["settled", "started" if before_settlement else "settled"]
        if before_settlement:
            assert charges[-1]["completion_saved"] is True
        # Resume completes the remaining tools and their durable writes under one deadline.
        result = cli(["--resume-turn", turn["id"], "--output-format", "json"], timeout=90)
        assert result["response"] == replacement.FINAL
        assert len(script.requests) == 4
        assert all(request["body"]["max_output_tokens"] == 64 for request in script.requests)
        final = cli(["budget", "show", budget, "--attempts"])["attempts"]
        assert len(final) == 4 and {attempt["state"] for attempt in final} == {"settled"}
        by_id = {attempt["id"]: attempt for attempt in final}
        assert by_id[charges[0]["id"]] == charges[0]
        if before_settlement:
            assert by_id[charges[-1]["id"]]["quote"] == charges[-1]["quote"]
            assert not by_id[charges[-1]["id"]].get("completion_saved")
        else:
            assert by_id[charges[-1]["id"]] == charges[-1]
        if count_input:
            assert len(counts) == len(script.requests)
            for counted, request in zip(counts, script.requests):
                assert counted == {name: request["body"][name] for name in counted}
            assert all(attempt["quote"]["input_limit"] == 20 for attempt in final)
        else:
            assert not counts
    assert (workspace / "quote.py").read_text() == replacement.EXPECTED
    events = journal.events(str(workspace), "coding", turn["id"])
    assert sum(event["kind"] == "effect.started" and event["body"]["step"] == 1 for event in events) == 1


def test_counted_responses_context_cut_recovers_without_replaying_the_old_effect(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    (workspace / "report.py").write_text(
        'from pathlib import Path\nwith Path("executions").open("a") as out: out.write("once\\n")\n'
        'print("EARLY-FACT", "OLD-DETAIL-BULK " * 160)\n'
    )
    (workspace / "latest.txt").write_text("CURRENT-FACT\n")
    window_file = tmp_path / "input-allowance"
    counts = []
    task = "Verify the old and current evidence and report the outcome."

    def tool_outputs(body):
        return {item["call_id"]: item["output"] for item in body["input"] if item.get("type") == "function_call_output"}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            assert body["reasoning"]["effort"] == "high"
            if len(self.requests) == 1:
                return "early", "run_command", {"command": shlex.join([sys.executable, "report.py"])}
            if len(self.requests) == 2:
                assert "EARLY-FACT" in tool_outputs(body)["early"]
                return "current", "read_file_lines", {"path": "latest.txt"}
            assert "CURRENT-FACT" in tool_outputs(body)["current"]
            assert task in json.dumps(body)
            assert "OLD-DETAIL-BULK " * 30 not in json.dumps(body)
            return "Verified the two observations."

    script = Script()

    def count(body):
        allowance = int(window_file.read_text())
        outputs = tool_outputs(body)
        exceeds = "current" in outputs and "OLD-DETAIL-BULK " * 30 in outputs.get("early", "")
        tokens = allowance + 1 if exceeds else 20
        counts.append((allowance, tokens))
        return {"object": "response.input_tokens", "input_tokens": tokens}

    with replacement.serve(script, responses=responses_completion, count_responses=count) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True)
        profile.write_text(profile.read_text().replace(f'base_url="{endpoint}/v1"\n',
                                                      'guarded_responses_input_count=true\n').replace(
            '[wairu.protocol]\n', '[wairu.protocol]\ndirect_input_window_preflight=true\n',
        ) + '\n[wairu.compaction]\nreactive=true\nauto="literal"\nkeep_recent=1\nthreshold=0.99\n')
        env.update(FIXTURE_PORT=endpoint.rsplit(":", 1)[1], FIXTURE_INPUT_WINDOW=str(window_file))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        entry = Path(sys.executable).with_name("wairu")
        base = ["-B", "-c", GUARDED_RESPONSES_ENTRY, str(entry), "--config", str(profile)]

        def cli(args, expected=0, *, cut=False):
            child_env = {**env, **({"CUT_AFTER_COUNTED_RETRY": "1"} if cut else {})}
            code, expired, output, error = replacement.invoke(sys.executable, [*base, *args], child_env, workspace, 120)
            assert not expired and code == expected and not script.failures, (output, error, script.failures)
            return output

        budget = json.loads(cli(["budget", "create", "--usd", "0.05", "--max-output-tokens", "64"]))["budget_id"]
        cli(["--record-turn", "--engine", "lite", "--provider", "openai", "--model", MODEL, "--effort", "high",
             "--budget", budget, "--allowed-tools", "read_file_lines,run_command", "-p", task], expected=74, cut=True)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        assert len(script.requests) == 2 and len(counts) == 3 and counts[2][1] > counts[2][0]
        before = json.loads(cli(["budget", "show", budget, "--attempts"]))["attempts"]
        assert len(before) == 2 and all(item["state"] == "settled" for item in before)
        frames = [json.loads(line) for line in cli(["--resume-turn", turn["id"], "--output-format", "jsonl"]).splitlines()]
        [refused] = [frame for frame in frames if frame["type"] == "model.context_rejected"]
        assert refused["replayed"] and refused["request_not_sent"] and refused["api"] == "responses"
        assert refused["input_tokens"] <= refused["input_limit"] == counts[2][0]
        assert refused["counted_input_tokens"] == counts[2][1]
        assert frames[-1]["result"]["response"] == "Verified the two observations."
        final = json.loads(cli(["budget", "show", budget, "--attempts"]))["attempts"]
        assert len(final) == len(script.requests) == 3 and len(counts) == 4
        assert all(item in final for item in before) and all(item["state"] == "settled" for item in final)
        assert (workspace / "executions").read_text() == "once\n"


def test_budgeted_avui_responses_keeps_effort_and_spending_across_an_approval_restart(tmp_path, monkeypatch):
    from wairu.sessions.journal import _is_contention

    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    script = ResponsesCodingScript(workspace, stream=True, effort="high")
    with replacement.serve(script, responses=responses_completion,
                           count_responses=lambda _: {"object": "response.input_tokens", "input_tokens": 20}) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True)
        profile.write_text(profile.read_text().replace(f'base_url="{endpoint}/v1"\n',
                                                      'guarded_responses_input_count=true\n'))
        env["FIXTURE_PORT"] = endpoint.rsplit(":", 1)[1]
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        entry = Path(sys.executable).with_name("wairu")
        base = [sys.executable, "-B", "-c", GUARDED_RESPONSES_ENTRY, str(entry), "--config", str(profile)]

        def budget_cli(*args):
            code, expired, output, error = replacement.invoke(base[0], [*base[1:], "budget", *args], env, workspace, 30)
            assert not expired and code == 0, error
            return json.loads(output)

        budget = budget_cli("create", "--usd", "0.05", "--max-output-tokens", "64")["budget_id"]
        first = [*base, "run", "--session", "owner", "--budget", budget, "--provider", "openai",
                 "--model", MODEL, "--effort", "high"]
        initial_env = {**env, "FIXTURE_BUSY_ADMISSION_ONCE": "1"}
        with Peer(first, initial_env, workspace, 90, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(replacement.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.kill()
        before = budget_cli("show", budget, "--attempts")["attempts"]
        assert len(before) == len(script.requests) == 2
        assert all(attempt["quote"]["input_limit"] == 20 for attempt in before)
        assert (workspace / "quote.py").read_text() == replacement.ORIGINAL
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        original = journal.events(str(workspace), "coding", turn["id"])
        [retry] = [event for event in original if event["kind"] == "attempt.undispatched_retry"]
        blocked = next(event for event in original if event["seq"] == retry["body"]["attempt_sequence"])
        assert blocked["body"]["completion"]["key"] not in {attempt["id"] for attempt in before}
        with Peer([*base, "--resume", "owner"], env, workspace, 90, tmp_path / "resume.log") as peer:
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 2
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            peer.send(b"/allow 2\r")
            peer.terminal(replacement.FINAL.encode())
            # The terminal can render the final text while it commits the turn.
            # Keep the external observer within the original terminal deadline.
            while True:
                assert peer.process.poll() is None and monotonic() < peer.deadline
                try:
                    wait = max(0.0, min(0.25, peer.deadline - monotonic()))
                    with journal.transaction(timeout=wait) as db:
                        events = journal.events_in(db, str(workspace), "coding", turn["id"])
                    if any(event["kind"] == "turn.closed" for event in events):
                        break
                except sqlite3.OperationalError as exc:
                    if not _is_contention(exc):
                        raise
                sleep(0.02)
            peer.send(b"/quit\r")
            with pytest.raises(ValueError, match="Client closed"):
                while True:
                    peer.read("terminal shutdown")
            assert peer.process.wait(timeout=5) == 0
        after = budget_cli("show", budget, "--attempts")["attempts"]

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS)
    assert all(request["body"]["max_output_tokens"] == 64 for request in script.requests)
    assert len(after) == 4 and {item["state"] for item in after} == {"settled"}
    by_id = {attempt["id"]: attempt for attempt in after}
    assert all(by_id[attempt["id"]] == attempt for attempt in before)
    assert executions.read_text().splitlines() == ["verified"]


@pytest.mark.parametrize(("provider", "model", "transport", "stream"), [
    pytest.param("openai", MODEL, "sdk", False, id="openai-sdk-json"),
    pytest.param("openai", MODEL, "sdk", True, id="openai-sdk-sse"),
    pytest.param("openai", MODEL, "httpx", False, id="openai-httpx-json"),
    pytest.param("openai", MODEL, "httpx", True, id="openai-httpx-sse"),
    pytest.param("kimi", "moonshot-v1-8k", "sdk", False, id="kimi-sdk-json"),
    pytest.param("deepseek", "deepseek-v4-flash", "sdk", False, id="deepseek-sdk-json"),
])
def test_responses_reports_wire_input_and_retained_output(tmp_path, provider, model, transport, stream):
    from llmcore.providers.base import BaseProvider

    pytest.importorskip("openai")
    if not stream and (provider != "openai" or transport == "httpx"):
        if not hasattr(BaseProvider, "buffered_chat_destination_for_model"):
            pytest.skip("requires the llmcore Responses observation and buffered routing updates")
    entry = Path(sys.executable).with_name("wairu")
    next_entry = entry.with_name("wairu-next")
    if not entry.is_file() or not next_entry.is_file():
        pytest.skip("Requires both installed Wairu entry points")
    capture = tmp_path / "responses.jsonl"
    prompt = "Check the résumé fixture."
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda body: "Checked.")
    with replacement.serve(script, responses=responses_completion, count_kimi=lambda _: 20) as endpoint:
        env, profile = configure_responses(
            tmp_path, endpoint, transport=transport, stream=stream, provider=provider, model=model,
        )
        command = ["--config", str(profile), "--provider", provider, "--model", model, "--record-turn",
                   "--trace-file", str(capture), "--trace-http-bodies", "5", "--output-format",
                   "jsonl" if stream else "json", "-p", prompt]
        code, expired, output, error = replacement.invoke(next_entry if stream else entry, command, env, tmp_path, 40)
        assert code == 0 and not expired and not script.failures, error.decode(errors="replace")
        turn_id = json.loads(output.splitlines()[-1] if stream else output)["turn_id"]
        code, expired, output, error = replacement.invoke(entry, ["turn", "usage", turn_id, "--json"], env, tmp_path, 20)
        assert code == 0 and not expired, error.decode(errors="replace")

    [request] = script.requests
    assert request["path"] == "/v1/responses"
    assert bool(request["body"].get("stream")) is stream
    canonical = json.dumps({key: request["body"][key] for key in ("input", "instructions", "tools", "text")
                            if key in request["body"]}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    report = inspect_http(inspect_trace(capture), "1")
    [exchange] = report["exchanges"]
    estimate = {"version": 1, "exchange": 1, "input_tokens": (len(canonical) + 3) // 4,
                "input_bytes": len(canonical.encode("utf-8"))}
    assert exchange["request"]["endpoint"] == "responses" and exchange["native_input"] == estimate
    assert "HTTP 200 · Responses" in format_http(report)
    assert "Prepared wire input" in format_http(report)
    usage = json.loads(output)
    assert {key: usage["native_input"]["latest"][key] for key in estimate} == estimate
    assert "Prepared wire input" in {row["metric"] for row in usage["rows"]}
    assert prompt not in capture.read_text()
    receipts = []
    for launcher in (entry, next_entry):
        code, expired, output, error = replacement.invoke(
            launcher, ["trace", "wire-response", str(capture), "1.1"], env, tmp_path, 20,
        )
        assert code == 0 and not expired, error.decode(errors="replace")
        receipts.append(output)
    assert receipts[0] == receipts[1]
    observed = json.loads(output)
    assert observed["state"] == "readable" and observed["response_status"] == "completed"
    assert observed["format"] == ("responses_sse" if stream else "responses_json")
    assert observed["body_bytes"] == len(responses_completion(request["body"], "Checked.")[1].encode())
    assert observed["outputs"][0]["content_bytes"] == len(b"Checked.")
    assert b"Checked." not in output and b"resp_fixture" not in output
    assert len(script.requests) == 1


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"], ids=["classic", "next"])
@pytest.mark.parametrize(("provider", "model", "scenario"), [
    *((provider, model, scenario) for provider, model in (
        ("openai", MODEL), ("kimi", "kimi-k2.5"), ("deepseek", "deepseek-v4-flash"),
    ) for scenario in ("ordinary", "resume", "second-rejection")),
    ("kimi", "kimi-k2.5", "budgeted-resume"),
    ("deepseek", "deepseek-v4-flash", "budgeted-resume"),
    ("kimi", "kimi-k2.5", "budgeted-offline-unsettled"),
    ("deepseek", "deepseek-v4-flash", "budgeted-offline-charged"),
    ("deepseek", "deepseek-v4-flash", "budgeted-offline-proposal"),
])
def test_scheduled_swarm_pins_responses_and_confirms_exact_saved_reads(tmp_path, scenario, provider, model, launcher):
    from llmcore.context.native_input import RESPONSES_API, measure_native_input
    from llmcore.providers.kimi_provider import KimiProvider

    from wairu.sessions.spending import BudgetLedger

    pytest.importorskip("openai")
    if provider != "openai" and not hasattr(KimiProvider, "supports_guarded_buffered_chat"):
        pytest.skip("requires llmcore scheduled Kimi and DeepSeek Responses proofs")
    entrypoint = Path(sys.executable).with_name(launcher)
    if not entrypoint.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "archive.txt").write_text("Older evidence. " * 750 + "\n")
    (workspace / "current.txt").write_text("Current verified evidence.\n")
    assignment = "Check the archived evidence and give the current result."
    budgeted = scenario.startswith("budgeted-")
    offline = scenario.startswith("budgeted-offline-")
    proposal = scenario == "budgeted-offline-proposal"
    refusal = replacement.HttpFailure(400, {
        "type": "invalid_request_error", "code": "context_length_exceeded", "message": "Input context limit exceeded.",
    })
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def exchange(body, call_id):
        return [row for row in body["input"] if row.get("call_id") == call_id or row == reasoning_item(call_id)]

    def answer(body):
        step = len(script.requests)
        assert body["model"] == model and body["stream"] is True and body["store"] is False
        if budgeted:
            assert body["max_output_tokens"] == 64
        assert not body.get("previous_response_id") and assignment in json.dumps(body["input"])
        if step == 1:
            return "call_archive", "read_file_lines", {"path": "archive.txt", "limit": 1}
        if step == 2:
            assert len(exchange(body, "call_archive")) == 3
            return "call_current", "read_file_lines", {"path": "current.txt", "limit": 1}
        current = exchange(body, "call_current")
        assert [item["type"] for item in current] == ["reasoning", "function_call", "function_call_output"]
        if step == 3:
            assert len(exchange(body, "call_archive")) == 3
            return "Current verified evidence. GOAL_COMPLETE" if scenario == "ordinary" else refusal
        assert step == 4 and not exchange(body, "call_archive")
        previous = script.requests[2]["body"]
        assert current == exchange(previous, "call_current")
        assert measure_native_input(body, api=RESPONSES_API)[1] < measure_native_input(previous, api=RESPONSES_API)[1]
        if proposal:
            return "call_again", "read_file_lines", {"path": "current.txt", "limit": 1}
        return refusal if scenario == "second-rejection" else "Current verified evidence. GOAL_COMPLETE"

    script.answer = answer
    bootstrap = """
import os
import sys
from openai import _base_client
from wairu.cli.main import main, next_main
from wairu.sessions.spending import BudgetGuard
from wairu.sessions.swarm_streams import RecordedWorkerTurn

transport = getattr(_base_client, 'httpx2', None) or _base_client.httpx
forward = transport.AsyncHTTPTransport.handle_async_request
fixture_endpoint = sys.argv[1]
async def local_fixture(self, request):
    assert request.url.host == 'api.openai.com' and request.method == 'POST' and request.url.path == '/v1/responses'
    forwarded = transport.Request(request.method, fixture_endpoint + request.url.path, content=await request.aread(),
                                  headers={'content-type': 'application/json'})
    return await forward(self, forwarded)

if sys.argv[4] == 'openai':
    transport.AsyncHTTPTransport.handle_async_request = local_fixture
if sys.argv[2] == 'cut':
    record = RecordedWorkerTurn.add
    async def exit_after_retry(self, kind, *args, **kwargs):
        await record(self, kind, *args, **kwargs)
        if kind == 'context.retry.prepared':
            os._exit(74)
    RecordedWorkerTurn.add = exit_after_retry
if sys.argv[2] == 'before-charge':
    finish = BudgetGuard.finish
    async def cut_before_charge(self, attempt, *, usage, model, **kwargs):
        if usage is not None:
            os._exit(73)
        return await finish(self, attempt, usage=usage, model=model, **kwargs)
    BudgetGuard.finish = cut_before_charge
if sys.argv[2] == 'before-session':
    from llmcore.sessions.manager import SessionManager
    save = SessionManager.save_session_if_input
    async def cut_before_session(self, conversation, pin):
        if conversation.messages[-1].metadata.get('llmcore_saved_completion'):
            os._exit(73)
        return await save(self, conversation, pin)
    SessionManager.save_session_if_input = cut_before_session
if sys.argv[2] == 'offline':
    from llmcore.providers.manager import ProviderManager
    def unexpected_provider(*args, **kwargs):
        raise AssertionError('Offline settlement tried to initialize a model provider')
    async def unexpected_http(*args, **kwargs):
        raise AssertionError('Offline settlement made an HTTP request')
    ProviderManager._initialize_configured_provider = unexpected_provider
    transport.AsyncHTTPTransport.handle_async_request = unexpected_http
launcher = sys.argv[3]
del sys.argv[1:5]
(next_main if launcher == 'wairu-next' else main)()
"""
    with replacement.serve(script, responses=responses_completion, count_kimi=lambda _: 20) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True, provider=provider, model=model)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        settings = profile.read_text()
        if provider == "openai":
            settings = settings.replace(f'base_url="{endpoint}/v1"\n', "")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        budget_flags = []
        if budgeted:
            cards = tmp_path / "cards"
            cards.mkdir()
            (cards / "fixture.json").write_text(json.dumps({
                "provider": provider, "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 32768, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
            settings += f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
            ledger = BudgetLedger(journal, str(workspace))
            budget = ledger.create(1_000_000_000, 64)
            budget_flags = ["--budget", budget]
        profile.write_text(settings + (
            '\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\nthreshold=0.99\n'
            if scenario != "ordinary" else ""
        ))

        def cli(*args, mode=None, expected=0):
            flags = ["--config", str(profile), "swarm", *args]
            if mode:
                flags = ["-B", "-c", bootstrap, endpoint, mode, launcher, provider, *flags]
            code, expired, output, error = replacement.invoke(
                sys.executable if mode else entrypoint, flags, env, workspace, timeout=150,
            )
            assert not expired, f"Swarm {args[0]} timed out after {len(script.requests)} fixture requests"
            assert code == expected and not script.failures, (
                output.decode(errors="replace"), error.decode(errors="replace"), script.failures,
            )
            if expected == 2 and "--settle" in args:
                assert b"unfinished results" in error
            return json.loads(output) if output else None

        outcome = cli("run", "--task", assignment, "--model", f"{provider}:{model}",
                      *(budget_flags or ["--stream"]), "--require-workspace-read", "current.txt:1-1",
                      mode=("run" if provider == "openai" else None) if scenario == "ordinary" else "cut",
                      expected=0 if scenario == "ordinary" else 74)
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        assert len(script.requests) == 3
        before = None
        staged_balance = None
        if scenario != "ordinary":
            roster = cli("watch", batch["id"], "--once", "--json")
            member, = roster["members"]
            before = member["activity"]
            assert before["phase"] == "context_recovery" and before["context_api"] == RESPONSES_API
            assert before["context_retry_sequence"] > before["at"] and before["input_bytes"] > 0
            assert member["read_coverage"]["confirmed"] == 0
            if budgeted:
                before_charges = ledger.status(budget, attempts=True)["attempts"]
                assert [record["state"] for record in before_charges] == ["settled", "settled", "unknown"]
            if offline:
                cli("resume", batch["id"], "--generation", "1", "--settle", "--at", str(roster["through_seq"]),
                    mode="offline", expected=2)
                assert len(script.requests) == 3 and ledger.status(budget, attempts=True)["attempts"] == before_charges
            profile.write_text(profile.read_text().replace("reactive=true", "reactive=false"))
            if offline:
                cut = "before-session" if scenario == "budgeted-offline-charged" else "before-charge"
                cli("resume", batch["id"], "--generation", "1", "--member", "1", mode=cut, expected=73)
                staged_balance = ledger.status(budget, attempts=True)
                staged = staged_balance["attempts"][-1]
                assert staged_balance["attempts"][:-1] == before_charges
                assert staged["completion_saved"] is True
                assert staged["state"] == ("settled" if cut == "before-session" else "started")
                assert len(script.requests) == 4
                profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', ""))
                roster = cli("status", batch["id"])
                assert roster["generation"] == 2
                settle = ("resume", batch["id"], "--generation", str(roster["generation"]), "--settle",
                          "--at", str(roster["through_seq"]))
                recovery = cli("recovery", batch["id"])
                outcome = cli(*settle, mode="offline", expected=2 if proposal else 0)
                [offer] = [choice for choice in recovery["choices"] if choice["action"] == "check_saved_reply"]
                assert offer["members"] == [1] and offer["retry_unknown"] is False
                assert offer["command"].split()[2:] == list(settle)
                if proposal:
                    assert ledger.status(budget, attempts=True) == staged_balance
                    assert cli("status", batch["id"]) == roster
                    assert len(script.requests) == 4
                    [pending] = roster["members"]
                    assert pending["read_coverage"]["confirmed"] == 0 and pending["state"] == "started"
                    return
                assert cli(*settle, mode="offline") == outcome
            else:
                outcome = cli("resume", batch["id"], "--generation", "1", "--member", "1",
                              mode="resume" if provider == "openai" else None,
                              expected=1 if scenario == "second-rejection" else 0)
            assert len(script.requests) == 4
        rows = journal.events(str(workspace), "swarm-turn", turn["id"])
        assert sum(row["kind"] == "tool.result" for row in rows) == 2
        assert not [row for row in rows if row["kind"] == "attempt.owner_retry"]
        if before is not None:
            [retry] = [row for row in rows if row["kind"] == "context.retry.prepared"]
            assert retry["seq"] == before["context_retry_sequence"]
            assert any(row["kind"] == "attempt.started" and row["body"].get("context_retry_sequence") == retry["seq"]
                       for row in rows)
        after, = cli("watch", batch["id"], "--once", "--json")["members"]
        if scenario == "second-rejection":
            assert outcome["members"][0]["state"] == "failed"
            assert after["activity"]["context_retry_stop"]["code"] == "retry_exhausted"
            assert after["read_coverage"]["confirmed"] == 0
        else:
            assert outcome["members"][0]["state"] == "completed"
            assert after["read_coverage"] == {"confirmed": 1, "awaiting_confirmation": 0, "sealed": True, "total": 1}
            if before is not None:
                [handoff] = journal.streams(str(workspace), "coding-context")
                [published] = journal.events(str(workspace), "coding-context", handoff["id"])
                assert published["body"] == retry["body"]["handoff"]
        if budgeted:
            balance = ledger.status(budget, attempts=True)
            charges = balance["attempts"]
            assert len(charges) == 4 and charges[:-1] == before_charges
            assert charges[-1]["state"] == "settled"
            assert all(charge["quote"]["output_limit"] == 64 for charge in charges)
            assert balance["held"] == charges[2]["ceiling"]
            assert balance["held"] + balance["settled"] + balance["available"] == balance["limit"]
            if staged_balance is not None:
                staged = staged_balance["attempts"][-1]
                assert charges[-1]["id"] == staged["id"] and charges[-1]["quote"] == staged["quote"]
                assert not charges[-1].get("completion_saved")
        (tmp_path / "scheduled-responses-grade.json").write_text(json.dumps({
            "scenario": scenario, "provider": provider, "launcher": launcher, "native_api": RESPONSES_API,
            "completion_requests": len(script.requests),
            "original_input_bytes": before["input_bytes"] if before else None,
            "final_input_bytes": measure_native_input(script.requests[-1]["body"], api=RESPONSES_API)[1],
            "tool_results": 2, "confirmed_reads": after["read_coverage"]["confirmed"],
            "final_state": outcome["members"][0]["state"],
            **({"ledger_states": [charge["state"] for charge in charges]} if budgeted else {}),
            **({"staged_charge_state": staged["state"], "offline_requests": len(script.requests) - 4}
               if staged_balance is not None else {}),
        }, indent=2) + "\n")


@pytest.mark.parametrize("crossed_item", [False, True])
def test_responses_stream_binds_interleaved_arguments_to_their_output_items(crossed_item):
    from llmcore.providers.openai_responses import ResponsesFailed, ResponsesStreamNormalizer
    from llmcore.sessions.completion import NativeStreamEvidence

    envelope = {"id": "resp_interleaved", "model": MODEL}
    calls = [
        {"type": "function_call", "id": "fc_a", "call_id": "a", "name": "read_file_lines", "arguments": '{"path":"a"}'},
        {"type": "function_call", "id": "fc_b", "call_id": "b", "name": "read_file_lines", "arguments": '{"path":"b"}'},
    ]
    normalizer = ResponsesStreamNormalizer(verify_terminal=True)
    evidence = NativeStreamEvidence(allow_tools=True)

    def feed(event):
        for chunk in normalizer.feed(event):
            evidence.observe(chunk, "")

    feed({"type": "response.created", "response": envelope})
    for index, call in zip((1, 3), calls, strict=True):
        feed({"type": "response.output_item.added", "output_index": index, "item": {**call, "arguments": ""}})
    first = {"type": "response.function_call_arguments.delta", "output_index": 1, "item_id": "fc_a", "delta": '{"path":'}
    if crossed_item:
        with pytest.raises(ResponsesFailed, match="unmatched function argument delta"):
            feed({**first, "item_id": "fc_b"})
        return

    feed(first)
    feed({**first, "output_index": 3, "item_id": "fc_b"})
    feed({**first, "delta": '"a"}'})
    feed({**first, "output_index": 3, "item_id": "fc_b", "delta": '"b"}'})
    feed({"type": "response.completed", "response": {**envelope, "status": "completed", "output": [
        reasoning_item("a"), calls[0], reasoning_item("b"), calls[1],
    ]}})
    finish, group = evidence.require_terminal()
    assert finish == "tool_calls"
    assert [(call["id"], call["function"]["arguments"]) for call in group] == [
        ("a", '{"path":"a"}'), ("b", '{"path":"b"}'),
    ]


@pytest.mark.parametrize(("transport", "stream", "effort"), [
    ("sdk", False, None), ("sdk", True, None), ("sdk", True, "high"),
    ("httpx", False, None), ("httpx", True, "low"),
])
def test_installed_responses_replays_native_feedback_after_a_pending_approval_restart(
    tmp_path, monkeypatch, transport, stream, effort,
):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    baseline = replacement.snapshot(workspace)
    script = ResponsesCodingScript(workspace, stream=stream, effort=effort)
    captures = tmp_path / "traces"
    captures.mkdir()
    previous = None
    with replacement.serve(script, responses=responses_completion) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=stream, transport=transport)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        if effort == "high":
            from tests.integration.test_interactive_handoff import _closed_turn, conversation

            with profile.open("a") as config:
                config.write('\n[routing]\nenabled=true\ndefault_pool="other"\n'
                             '[routing.classifier]\nchain=["magic_string"]\n'
                             '[routing.pools.other]\ntargets=["openai:gpt-4.1-mini#openai"]\n'
                             '[wairu.compaction]\nauto="literal"\nthreshold=0.001\nkeep_recent=2\n')
            history = conversation()
            (tmp_path / "sessions").mkdir()
            (tmp_path / "sessions/owner.json").write_text(history.model_dump_json())
            with monkeypatch.context() as seeded:
                seeded.setenv("HOME", env["HOME"])
                seeded.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                previous = _closed_turn(workspace, history.messages, provider="openai", model=MODEL)
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--session", "owner", "--trace-dir", str(captures), "--trace-http"],
                  env, workspace, 90, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            selection = f"/model openai:{MODEL}" + (f" --effort {effort}" if effort else "")
            peer.send((selection + "\r").encode())
            peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
            peer.kill()

        [turn] = [row for row in journal.streams(str(workspace), "coding") if previous is None or row["id"] != previous.id]
        with Peer([*command, "--resume", "owner"], env, workspace, 90, tmp_path / "resume.log") as peer:
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 2 and not executions.exists()
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            assert (workspace / "quote.py").read_text() == replacement.EXPECTED and not executions.exists()
            peer.send(b"/allow 2\r")
            peer.terminal(replacement.FINAL.encode())
            while not any(event["kind"] == "turn.closed" for event in journal.events(str(workspace), "coding", turn["id"])):
                assert peer.process.poll() is None and monotonic() < peer.deadline
                sleep(0.02)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS)
    assert [request["path"] for request in script.requests] == ["/v1/responses"] * 4
    assert executions.read_text().splitlines() == ["verified"]
    result = replacement.grade(workspace, baseline, expected_artifacts=["verifier-count"])
    assert result["scoped_exact_edit"] and result["held_out_pass"], result["changed"]
    assert all(b"fixture-opaque-" not in log.read_bytes() for log in tmp_path.glob("*.log"))
    [capture] = captures.glob("*.jsonl")
    private = capture.read_bytes()
    assert all(value not in private for value in (b"fixture-opaque-", replacement.KEY.encode(), b"/v1/responses"))
    report = inspect_trace(capture)
    assert len(report["provider_attempts"]) == 2
    for number in ("1", "2"):
        observed = inspect_http(report, number)
        assert observed["status"] == "observed"
        [exchange] = observed["exchanges"]
        assert exchange["request"]["endpoint"] == "responses"
        assert exchange["request"]["byte_count"] > 0
        assert exchange["response"]["status_code"] == 200
        assert exchange["response"]["state"] == "eof"
        assert exchange["response"]["byte_count"] > 0
        assert "HTTP 200 · Responses" in format_http(observed)
    portable = tmp_path / "shareable.json"
    export_shareable_trace(capture, portable)
    assert all(value not in portable.read_bytes() for value in (b'"endpoint"', b'"byte_count"', b'"fingerprint"'))
    events = journal.events(str(workspace), "coding", turn["id"])
    if previous:
        [measurement] = [event["body"] for event in events if event["kind"] == "context.pressure"]
        [route] = measurement["routes"]
        assert (route["instance"], route["model"]) == ("openai", MODEL)
        assert measurement["outcome"] == "compacted" and measurement["after_tokens"] < measurement["before_tokens"]
        assert all("Keep this recent question." in json.dumps(request["body"]) for request in script.requests)
    assert events[0]["body"]["options"].get("effort") == effort
    assert sum(event["kind"] == "effect.started" for event in events) == 3
    [proof] = [
        event["body"]["proof"] for event in events if event["kind"] == "effect.started"
        and "undo_token" in (event["body"].get("proof") or {})
    ]
    store = PatchUndo(journal, workspace)
    [undo] = store.inverse_plan(proof["undo_token"], lambda path, *, write: Path(path).resolve(), approved=[proof])
    assert undo.path == workspace / "quote.py"
    assert undo.before == replacement.EXPECTED.encode() and undo.after == replacement.ORIGINAL.encode()
    attempts = [event["body"]["completion"] for event in events if event["kind"] == "attempt.started"]
    assert len(attempts) == 4
    assert all(bool(attempt.get("tool_stream")) is stream and bool(attempt.get("stream")) is stream for attempt in attempts)
    if stream:
        settled = [event["body"] for event in events if event["kind"] == "attempt.settled"]
        assert [step["stream_finish_reason"] for step in settled] == ["tool_calls"] * 3 + ["stop"]


@pytest.mark.parametrize(("provider", "model", "wire_effort", "first_launcher"), [
    ("kimi", "moonshot-v1-8k", None, "wairu"),
    ("deepseek", "deepseek-v4-flash", "none", "wairu-next"),
])
def test_recorded_native_responses_approval_survives_switching_launchers(
    tmp_path, monkeypatch, provider, model, wire_effort, first_launcher,
):
    from llmcore.providers.kimi_provider import KimiProvider

    pytest.importorskip("avui")
    if not hasattr(KimiProvider, "supports_recorded_stream"):
        pytest.skip("requires llmcore verified SDK Responses streaming")
    classic = Path(sys.executable).with_name("wairu")
    next_entry = classic.with_name("wairu-next")
    if not classic.is_file() or not next_entry.is_file():
        pytest.skip("Requires both installed Wairu launchers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", model)
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    script = ResponsesCodingScript(workspace, stream=True, effort=wire_effort)
    captures = tmp_path / "traces"
    captures.mkdir()
    start_classic = first_launcher == "wairu"
    with replacement.serve(script, responses=responses_completion, count_kimi=lambda _: 20) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True, provider=provider, model=model)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        options = ["--config", str(profile), "run", "--engine", "lite", "--provider", provider,
                   "--model", model, "--trace-dir", str(captures), "--trace-http"]
        classic_args = [str(classic), *options, "--no-tui"]
        next_args = [str(next_entry), *options, "--tui-backend", "avui"]
        first, second = (classic_args, next_args) if start_classic else (next_args, classic_args)
        with Peer([*first, "--session", "owner"], env, workspace, 60, tmp_path / "first.log") as peer:
            peer.terminal(b"wairu [owner]>" if start_classic else b"Enter sends")
            peer.send(replacement.PROMPT.encode() + b"\r")
            approval = b"Approve edit_file?" if start_classic else b"/allow 1"
            try:
                observed = peer.terminal(approval, b"failed (HTTP", b"provider_outcome_unknown")
            except TimeoutError:
                assert not script.failures, script.failures
                raise
            assert observed == approval, script.failures
            assert len(script.requests) == 2, script.failures
            assert (workspace / "quote.py").read_text() == replacement.ORIGINAL
            peer.kill()

        [turn] = journal.streams(str(workspace), "coding")
        with Peer([*second, "--resume-turn", turn["id"]], env, workspace, 60, tmp_path / "resumed.log") as peer:
            peer.terminal(b"/allow 1" if start_classic else b"Approve edit_file?")
            assert len(script.requests) == 2 and not executions.exists()
            peer.send(b"/allow 1\r" if start_classic else b"y\r")
            peer.terminal(b"/allow 2" if start_classic else b"Approve run_command?")
            assert (workspace / "quote.py").read_text() == replacement.EXPECTED and not executions.exists()
            peer.send(b"/allow 2\r" if start_classic else b"y\r")
            peer.terminal(replacement.FINAL.encode())
            while not any(event["kind"] == "turn.closed" for event in journal.events(str(workspace), "coding", turn["id"])):
                assert peer.process.poll() is None and monotonic() < peer.deadline
                sleep(0.02)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS)
    assert [request["path"] for request in script.requests] == ["/v1/responses"] * 4
    assert executions.read_text().splitlines() == ["verified"]
    events = journal.events(str(workspace), "coding", turn["id"])
    settled = [row["body"]["stream_finish_reason"] for row in events if row["kind"] == "attempt.settled"]
    assert settled == ["tool_calls"] * 3 + ["stop"]
    offers = [{item["name"] for item in request["body"]["tools"]} for request in script.requests[:3]]
    assert all(("read_file_ranges" in offered) == (not start_classic) for offered in offers)
    traces = [inspect_trace(path) for path in captures.glob("*.jsonl")]
    assert len(traces) == 2 and all(trace["turn_id"] == turn["id"] for trace in traces)
    for trace in traces:
        assert len(trace["provider_attempts"]) == 2
        for number in ("1", "2"):
            [exchange] = inspect_http(trace, number)["exchanges"]
            assert exchange["request"]["endpoint"] == "responses" and exchange["response"]["state"] == "eof"


@pytest.mark.parametrize(("provider", "model", "launcher"), [
    ("kimi", "kimi-k2.5", "wairu"),
    ("deepseek", "deepseek-v4-flash", "wairu-next"),
])
def test_installed_responses_shortens_rejected_feedback_without_rerunning_the_tool(
    tmp_path, monkeypatch, provider, model, launcher,
):
    from llmcore.context.native_input import RESPONSES_API, measure_native_input
    from llmcore.providers.kimi_provider import KimiProvider

    if getattr(KimiProvider, "supports_native_context_recovery", False) is not True:
        pytest.skip("requires llmcore native SDK Responses context recovery")
    entry = Path(sys.executable).with_name(launcher)
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    if launcher == "wairu-next":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", model)
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "verify.py").write_text(
        'from pathlib import Path\nwith Path("runs").open("a") as count: count.write("once\\n")\n'
        'print("BEGIN\\n" + "fixture output " * 670 + "END")\n',
    )
    command = shlex.join([sys.executable, "verify.py"])
    final = "The saved verifier result was checked."
    attempts = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def feedback(body):
        exchange_types = {"reasoning", "function_call", "function_call_output"}
        return [item for item in body["input"] if item.get("type") in exchange_types]

    def answer(body):
        assert body["stream"] is True and body["store"] is False
        if len(attempts.requests) == 1:
            return "verify", "run_command", {"command": command}
        if len(attempts.requests) == 2:
            return replacement.HttpFailure(400, {
                "code": "context_length_exceeded", "message": "Fixture native context limit exceeded.",
            })
        assert len(attempts.requests) == 3
        rejected = attempts.requests[1]["body"]
        original = feedback(rejected)
        prepared = feedback(body)
        assert [item["type"] for item in prepared] == ["reasoning", "function_call", "function_call_output"]
        assert prepared[:2] == original[:2] and prepared[-1]["call_id"] == original[-1]["call_id"] == "verify"
        assert len(prepared[-1]["output"].encode()) < len(original[-1]["output"].encode())
        before = measure_native_input(rejected, api=RESPONSES_API)
        after = measure_native_input(body, api=RESPONSES_API)
        assert after[0] < before[0] and after[1] < before[1]
        return final

    attempts.answer = answer
    with replacement.serve(attempts, responses=responses_completion, count_kimi=lambda _: 20) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True, provider=provider, model=model)
        with profile.open("a") as settings:
            settings.write('\n[wairu.compaction]\nauto="literal"\nreactive=true\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        classic = launcher == "wairu"
        flags = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--session", "owner",
                 "--provider", provider, "--model", model]
        flags.extend(["--no-tui"] if classic else ["--tui-backend", "avui"])
        with Peer(flags, env, workspace, 55, tmp_path / "terminal.log") as peer:
            peer.terminal(b"wairu [owner]>" if classic else b"Enter sends")
            peer.send(b"Run the workspace verifier and report its result.\r")
            peer.terminal(b"Approve run_command?" if classic else b"/allow 1")
            [turn] = journal.streams(str(workspace), "coding")
            peer.send(b"y\r" if classic else b"/allow 1\r")
            assert peer.terminal(final.encode(), b"provider_outcome_unknown") == final.encode(), attempts.failures
            while not any(event["kind"] == "turn.closed" for event in journal.events(str(workspace), "coding", turn["id"])):
                assert peer.process.poll() is None and monotonic() < peer.deadline
                sleep(0.02)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not attempts.failures and [request["path"] for request in attempts.requests] == ["/v1/responses"] * 3
    assert (workspace / "runs").read_text().splitlines() == ["once"]
    events = journal.events(str(workspace), "coding", turn["id"])
    assert sum(event["kind"] == "context.retry.prepared" for event in events) == 1
    assert sum(event["kind"] == "turn.closed" for event in events) == 1


def test_incomplete_responses_edit_is_rejected_before_repair(tmp_path, monkeypatch):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = ResponsesCodingScript(workspace)
    original_answer = script.answer
    final = "The edit was not completed."

    def answer(body):
        if len(script.requests) <= 2:
            return original_answer(body)
        assert len(script.requests) == 3
        items = body["input"]
        rejected = script.call_ids[1]
        assert not any(item.get("call_id") == rejected or item == reasoning_item(rejected) for item in items)
        assert any(item.get("type") == "function_call_output" and item.get("call_id") == script.call_ids[0]
                   for item in items)
        assert "output limit" in json.dumps(items)
        return final

    script.answer = answer
    responder = partial(responses_completion, truncate_tool="edit_file")
    with replacement.serve(script, responses=responder) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint)
        command = [str(entry), "--config", str(profile), "--engine", "lite", "--provider", "openai", "--model", MODEL,
                   "--allowed-tools", "edit_file"]
        first = subprocess.run([*command, "--record-turn", "-p", replacement.PROMPT], cwd=workspace, env=env,
                               capture_output=True, text=True, timeout=30)
        assert first.returncode == 0 and final in first.stdout, (first.stdout, first.stderr)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        resumed = subprocess.run([*command, "--resume-turn", turn["id"]], cwd=workspace, env=env,
                                 capture_output=True, text=True, timeout=30)
        assert resumed.returncode == 0 and final in resumed.stdout, (resumed.stdout, resumed.stderr)

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS[:2])
    assert len(script.requests) == 3 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    events = journal.events(str(workspace), "coding", turn["id"])
    assert not any(event["kind"] == "approval.requested" for event in events)
    settled = [event["body"] for event in events if event["kind"] in ("attempt.settled", "attempt.reconciled")]
    assert [step["step"] for step in settled] == [0, 1, 2]
    assert settled[1]["calls"] == []
    assert settled[1]["tool_rejection"] == {"issue": {"call": 1, "code": "output_limit"},
                                               "reason": "rejected", "repair": True}
    assert sum(event["kind"] == "effect.started" for event in events) == 1


@pytest.mark.parametrize("transport,stream,fault", [
    ("sdk", False, "unfinished-text"),
    ("httpx", False, "queued-text"),
    ("sdk", True, "conflicting-text-done"),
    ("httpx", True, "conflicting-text-done"),
])
def test_responses_keeps_unverified_final_text_pending(tmp_path, transport, stream, fault):
    from wairu.cli.commands.print_cmd import EXIT_PROVIDER_UNAVAILABLE

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])
    answer_text = "Recorded value: verified."

    def answer(body):
        assert bool(body.get("stream")) is stream
        if len(script.requests) == 1:
            return "read", "read_file_lines", {"path": "quote.py"}
        assert len(script.requests) == 2
        [feedback] = [item for item in body["input"] if item.get("type") == "function_call_output"]
        assert feedback["call_id"] == "read" and "quote.py" in feedback["output"]
        return answer_text

    script.answer = answer
    with replacement.serve(script, responses=partial(responses_completion, stream_fault=fault)) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, transport=transport, stream=stream)
        command = ["--config", str(profile), "--engine", "lite", "--provider", "openai", "--model", MODEL,
                   "--output-format", "jsonl" if stream else "json"]
        code, expired, output, error = replacement.invoke(
            entry, [*command, "--record-turn", "-p", "Read quote.py and report its recorded value."], env, workspace, 50,
        )
        assert not expired and code in (1, EXIT_PROVIDER_UNAVAILABLE), (output, error)
        if stream:
            first_final = json.loads(output.splitlines()[-1])
            assert first_final["type"] == "result" and "result" not in first_final
            assert answer_text not in json.dumps(first_final)
        else:
            assert answer_text.encode() not in output
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace.resolve()), "coding")
        code, expired, output, error = replacement.invoke(
            entry, [*command, "--resume-turn", turn["id"]], env, workspace, 50,
        )
        assert not expired and code == 1, (output, error)
        assert json.loads(output.splitlines()[-1] if stream else output)["state"] == "provider_outcome_unknown"
    assert not script.failures and len(script.requests) == 2
    assert (workspace / "quote.py").read_text() == replacement.ORIGINAL
    events = journal.events(str(workspace.resolve()), "coding", turn["id"])
    assert not any(event["kind"] == "turn.closed" for event in events)
    assert sum(event["kind"] == "effect.started" for event in events) == 1
    assert [event["body"]["step"] for event in events if event["kind"] == "attempt.settled"] == [0]


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
def test_buffered_responses_keeps_an_incomplete_function_pending(tmp_path, monkeypatch, transport):
    from wairu.cli.commands.print_cmd import EXIT_PROVIDER_UNAVAILABLE

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = ResponsesCodingScript(workspace)
    responder = partial(responses_completion, stream_fault="incomplete-function")
    with replacement.serve(script, responses=responder) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, transport=transport)
        command = ["--config", str(profile), "--engine", "lite", "--provider", "openai", "--model", MODEL,
                   "--output-format", "json", "--allowed-tools", "edit_file"]
        code, expired, _, error = replacement.invoke(
            entry, [*command, "--record-turn", "-p", replacement.PROMPT], env, workspace, 60,
        )
        assert (workspace / "quote.py").read_text() == replacement.ORIGINAL
        assert not expired and code == EXIT_PROVIDER_UNAVAILABLE, error.decode(errors="replace")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace.resolve()), "coding")
        code, expired, resumed, error = replacement.invoke(
            entry, [*command, "--resume-turn", turn["id"]], env, workspace, 60,
        )
        assert not expired and code == 1, error.decode(errors="replace")
        assert json.loads(resumed)["state"] == "provider_outcome_unknown"

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS[:2])
    assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    events = journal.events(str(workspace.resolve()), "coding", turn["id"])
    assert not any(event["kind"] in ("approval.requested", "turn.closed") for event in events)
    assert sum(event["kind"] == "effect.started" for event in events) == 1
    settled = [event["body"] for event in events if event["kind"] in ("attempt.settled", "attempt.reconciled")]
    assert [step["step"] for step in settled] == [0]


@pytest.mark.parametrize(("provider", "model", "fault"), [
    *(("openai", MODEL, fault) for fault in (
        "disconnect", "conflict", "output-cap", "reject-effort", "conflicting-function-done", "incomplete-function",
    )),
    ("kimi", "moonshot-v1-8k", "conflicting-function-done"),
    ("deepseek", "deepseek-v4-flash", "disconnect"),
])
def test_streamed_responses_keep_an_unverified_edit_pending(tmp_path, monkeypatch, provider, model, fault):
    from llmcore.providers.kimi_provider import KimiProvider

    pytest.importorskip("avui")
    if provider != "openai" and not hasattr(KimiProvider, "supports_recorded_stream"):
        pytest.skip("requires llmcore verified SDK Responses streaming")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", model)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    reject_effort = fault == "reject-effort"
    effort = {"deepseek": "none"}.get(provider)
    script = ResponsesCodingScript(workspace, stream=True, effort="high" if reject_effort else effort,
                                   reject_effort=reject_effort)
    responder = partial(responses_completion, truncate_tool="edit_file" if fault == "output-cap" else None,
                        stream_fault=fault)
    captures = tmp_path / "traces"
    captures.mkdir()
    with replacement.serve(script, responses=responder, count_kimi=lambda _: 20) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True, provider=provider, model=model)
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--session", "owner", "--provider", provider, "--model", model,
                   "--trace-dir", str(captures), "--trace-http"],
                  env, workspace, 60, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            if reject_effort:
                peer.send(f"/model openai:{MODEL} --effort high\r".encode())
                peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            peer.terminal(b"HTTP 400" if reject_effort else b"provider_outcome_unknown")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        with Peer([*command, "--resume", "owner"], env, workspace, 60, tmp_path / "resume.log") as peer:
            peer.terminal(b"provider_outcome_unknown")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS[:2])
    assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    [capture] = captures.glob("*.jsonl")
    [exchange] = inspect_http(inspect_trace(capture), "2")["exchanges"]
    assert exchange["request"]["endpoint"] == "responses"
    assert exchange["response"]["status_code"] == (400 if reject_effort else 200)
    assert exchange["response"]["byte_count"] > 0
    if reject_effort:
        assert exchange["response"]["state"] == "eof"
        assert b"Unsupported value" not in (tmp_path / "first.log").read_bytes()
    journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
    [turn] = journal.streams(str(workspace), "coding")
    events = journal.events(str(workspace), "coding", turn["id"])
    assert not any(event["kind"] == "approval.requested" for event in events)
    settled = [event["body"] for event in events if event["kind"] in ("attempt.settled", "attempt.reconciled")]
    assert [step["step"] for step in settled] == [0]


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
def test_recorded_responses_output_cutoff_recovers_without_running_partial_edit(tmp_path, transport):
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def answer(body):
        assert body["max_output_tokens"] == 8192 and body["stream"] is True
        if len(script.requests) == 1:
            return "prior-read", "read_file_lines", {"path": "quote.py"}
        feedback = [item for item in body["input"] if item.get("type") == "function_call_output"]
        assert len(feedback) == 1 and feedback[0]["call_id"] == "prior-read"
        if len(script.requests) == 2:
            return "cutoff-edit", "edit_file", {"path": "quote.py", "edits": [
                {"old": replacement.ORIGINAL, "new": replacement.EXPECTED},
            ]}
        assert len(script.requests) == 3
        previous = script.requests[1]["body"]["input"]
        assert feedback == [item for item in previous if item.get("type") == "function_call_output"]
        assert reasoning_item("prior-read") in body["input"]
        assert not body.get("tools") and "cutoff-edit" not in json.dumps(body["input"])
        assert "Do not repeat any action" in json.dumps(body["input"])
        return "The source was read. The edit remains unfinished."

    script.answer = answer
    bootstrap = """
import os
import runpy
import sys
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def cut_after_provider_save(self, kind, key, **body):
    if kind == 'attempt.settled' and body.get('truncated_tool_stream') is True:
        os._exit(73)
    return await add(self, kind, key, **body)
CodingReceipts.add = cut_after_provider_save
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
    respond = partial(responses_completion, truncate_tool="edit_file", partial_arguments=True)
    with replacement.serve(script, responses=respond) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True, transport=transport)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nmax_output_tokens=8192\nretry_truncated_tool_proposal=false\n",
        ))
        options = ["--config", str(profile), "--model", f"openai:{MODEL}", "--engine", "lite",
                   "--allowed-tools", "edit_file", "--output-format", "jsonl"]

        def cli(argv, expected):
            result = subprocess.run(argv, cwd=workspace, env=env, text=True, capture_output=True, timeout=45)
            assert result.returncode == expected and not script.failures, (result.stdout, result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        cli([sys.executable, "-B", "-c", bootstrap, str(entry), *options, "--pin-task", "-p", replacement.PROMPT], 73)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
        profile.write_text(profile.read_text().replace("max_output_tokens=8192", "max_output_tokens=256"))
        frames = cli([str(entry), *options, "--resume-turn", turn["id"]], 8)
        [cutoff] = [event for event in frames if event["type"] == "model.settled" and event.get("truncated_tool_stream")]
        assert cutoff["recovered"] is True and cutoff["finish_reason"] == "length" and cutoff["step"] == 1
        assert not any(event["type"] == "tool.proposed" and event["step"] >= 1 for event in frames)
        assert frames[-1]["status"] == "incomplete" and frames[-1]["result"]["truncated_tool_stream"] is True
        assert "The source was read." in frames[-1]["result"]["response"]
        [usage] = cli([str(entry), "--config", str(profile), "turn", "usage", turn["id"], "--attempts", "--json"], 0)
        [meter] = [row for row in usage["requests"] if row.get("truncated_tool_stream")]
        assert meter["request_sequence"] == cutoff["attempt_at"] and meter["usage"]["source"] == "provider-reported"
        assert meter["usage"]["fields"]["completion_tokens"] == 8192
    assert len(script.requests) == 3 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    events = journal.events(str(workspace), "coding", turn["id"])
    assert sum(event["kind"] == "effect.started" for event in events) == 1
