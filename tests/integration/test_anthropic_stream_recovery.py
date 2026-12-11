"""Verify recorded Claude Messages streams against the installed SDK and HTTP transports."""

import json
import os
import sys
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import TraceRecorder, inspect_trace
from wairu.sessions.trace_bodies import RANGE_LIMIT, inspect_http_body
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_find import find_trace_attempts
from wairu.sessions.trace_http import format_http, inspect_http

MODEL = "claude-sonnet-4-6"


def signed_blocks(call_id):
    return [
        {"type": "thinking", "thinking": "Fixture summary", "signature": f"fixture-signature-{call_id}"},
        {"type": "redacted_thinking", "data": f"fixture-redacted-{call_id}"},
    ]


def message_events(answer):
    message = {"type": "message", "id": "msg_fixture", "role": "assistant", "model": MODEL, "content": [],
               "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 20, "output_tokens": 1}}
    events = [{"type": "message_start", "message": message}]
    if isinstance(answer, str):
        blocks = [({"type": "text", "text": ""}, [{"type": "text_delta", "text": answer}])]
        reason = "end_turn"
    else:
        call_id, name, args = answer
        thinking, redacted = signed_blocks(call_id)
        serialized = json.dumps(args, separators=(", ", " : "))
        blocks = [
            ({"type": "thinking", "thinking": "", "signature": ""}, [
                {"type": "thinking_delta", "thinking": thinking["thinking"]},
                {"type": "signature_delta", "signature": thinking["signature"]},
            ]),
            (redacted, []),
            ({"type": "tool_use", "id": call_id, "name": name, "input": {}}, [
                {"type": "input_json_delta", "partial_json": part} for part in (serialized[:7], serialized[7:])
            ]),
        ]
        reason = "tool_use"
    for index, (block, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": index, "content_block": block})
        events.extend({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
        events.append({"type": "content_block_stop", "index": index})
    events.extend([
        {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
         "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ])
    return events


def encode_events(events):
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def completion(body, answer, *, interrupt_edit=False):
    if body.get("stream") is not True:
        raise ValueError("Expected a streaming Messages request")
    events = message_events(answer)
    if interrupt_edit and not isinstance(answer, str) and answer[1] == "edit_file":
        events.pop()
    return "text/event-stream", encode_events(events)


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
@pytest.mark.parametrize("provider", ["anthropic", "commandcode"])
def test_recorded_messages_output_cutoff_recovers_without_replaying_a_partial_edit(tmp_path, transport, provider):
    pytest.importorskip("anthropic")
    entrypoint = Path(sys.executable).with_name("wairu")
    if not entrypoint.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])
    read = ("toolu_prior_read", "read_file_lines", {"path": "quote.py"})
    edit = ("toolu_cutoff_edit", "edit_file", {"path": "quote.py", "edits": [
        {"old": replacement.ORIGINAL, "new": replacement.EXPECTED},
    ]})

    def exchange(body):
        [assistant] = [
            message for message in body["messages"]
            if message["role"] == "assistant" and any(block.get("id") == read[0] for block in message["content"])
        ]
        [feedback] = [
            block for message in body["messages"] if message["role"] == "user"
            for block in message["content"] if block.get("tool_use_id") == read[0]
        ]
        return assistant, feedback

    def answer(body):
        assert body["model"] == MODEL and body["max_tokens"] == 8192 and body["stream"] is True
        assert body["output_config"]["effort"] == "high"
        step = len(script.requests)
        if step == 1:
            return read
        assistant, feedback = exchange(body)
        assert assistant["content"] == [
            *signed_blocks(read[0]), {"type": "tool_use", "id": read[0], "name": read[1], "input": read[2]},
        ]
        assert feedback["type"] == "tool_result" and replacement.OLD in feedback["content"]
        if step == 2:
            return edit
        assert step == 3 and exchange(body) == exchange(script.requests[1]["body"])
        rendered = json.dumps(body["messages"])
        assert not body.get("tools") and edit[0] not in rendered
        assert "Do not repeat any action" in rendered
        return "The source was read. The edit remains unfinished."

    def respond(body, result):
        if result != edit:
            return completion(body, result)
        events = message_events(result)
        fragments = [event for event in events if event.get("delta", {}).get("type") == "input_json_delta"]
        fragments[-1]["delta"]["partial_json"] = fragments[-1]["delta"]["partial_json"].split('"old"', 1)[0]
        events[-2]["delta"]["stop_reason"] = "max_tokens"
        events[-2]["usage"]["output_tokens"] = 8192
        return "text/event-stream", encode_events(events)

    script.answer = answer
    bootstrap = """
import os
import runpy
import sys
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def cut_after_provider_save(self, kind, key, **body):
    if kind == "attempt.settled" and body.get("truncated_tool_stream") is True:
        os._exit(73)
    return await record(self, kind, key, **body)
CodingReceipts.add = cut_after_provider_save
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""
    catalog = [{"id": MODEL, "owned_by": provider, "supported_endpoints": ["/messages"]}]
    with replacement.serve(script, messages=respond, catalog=catalog) as endpoint:
        env, profile = configure(tmp_path, endpoint, transport, provider=provider)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nmax_output_tokens=8192\n",
        ))
        options = [
            "--config", str(profile), "--model", f"{provider}:{MODEL}", "--effort", "high", "--engine", "lite",
            "--allowed-tools", "edit_file", "--output-format", "jsonl",
        ]

        def cli(command, args, expected):
            code, expired, output, error = replacement.invoke(command, args, env, workspace, 55)
            assert code == expected and not expired and not script.failures, (output, error, script.failures)
            return [json.loads(line) for line in output.splitlines()]

        cli(sys.executable, ["-B", "-c", bootstrap, str(entrypoint), *options, "--pin-task", "-p", replacement.PROMPT], 73)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
        profile.write_text(profile.read_text().replace("max_output_tokens=8192", "max_output_tokens=256"))
        frames = cli(entrypoint, [*options, "--resume-turn", turn["id"]], 8)
        [cutoff] = [event for event in frames if event["type"] == "model.settled" and event.get("truncated_tool_stream")]
        assert cutoff["recovered"] is True and cutoff["finish_reason"] == "length" and cutoff["step"] == 1
        assert frames[-1]["status"] == "incomplete" and frames[-1]["result"]["truncated_tool_stream"] is True
        assert "The source was read." in frames[-1]["result"]["response"]
        [usage] = cli(entrypoint, ["--config", str(profile), "turn", "usage", turn["id"], "--attempts", "--json"], 0)
        [meter] = [row for row in usage["requests"] if row.get("truncated_tool_stream")]
        assert meter["request_sequence"] == cutoff["attempt_at"] and meter["usage"]["source"] == "provider-reported"
        assert meter["usage"]["fields"]["completion_tokens"] == 8192
    assert len(script.requests) == 3 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    events = journal.events(str(workspace), "coding", turn["id"])
    [effect] = [event["body"] for event in events if event["kind"] == "effect.started"]
    assert effect["call_id"] == read[0] and effect["step"] == 0


class MessagesCodingScript(replacement.CodingScript):
    def answer(self, body):
        if (body.get("output_config") or {}).get("effort") != "high":
            raise ValueError("The selected effort did not reach the Messages request")
        messages = body["messages"]
        prior = len(self.checks)
        for call_id, (name, args) in zip(self.call_ids[:prior], self.steps[:prior], strict=True):
            # The normal coding grader checks the matching result on the next
            # message. Also require the signed prefix and the exact native call.
            expected = [*signed_blocks(call_id), {"type": "tool_use", "id": call_id, "name": name, "input": args}]
            if messages.count({"role": "assistant", "content": expected}) != 1:
                raise ValueError("Missing exact signed native tool request")
        return super().answer(body)


def configure(root, endpoint, transport, *, provider="anthropic"):
    env, _ = replacement.configure("wairu", root, endpoint)
    key_name = "COMMANDCODE_API_KEY" if provider == "commandcode" else "ANTHROPIC_API_KEY"
    transport_settings = (
        f'transport="{transport}"\nmax_retries=0' if provider == "commandcode"
        else f'backend="{transport}"\ncapability_lookup=false'
    )
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", **{key_name: replacement.KEY},
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        'default_provider="deepseek"', 'default_provider="unavailable-startup"',
    ).replace('[providers.deepseek]', f'[providers.{provider}]').replace(
        f'base_url="{endpoint}/v1"', f'base_url="{endpoint}"',
    ).replace(
        f'api_key="{replacement.KEY}"\n', "",
    ).replace('thinking="disabled"', transport_settings).replace(
        "[wairu.protocol]\n", "[wairu.protocol]\nstream_tools=true\n",
    ) + '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n')
    return env, profile


@pytest.mark.parametrize("transport", ["httpx", "sdk"])
def test_scheduled_commandcode_messages_adopts_a_saved_review_after_process_loss(tmp_path, transport):
    pytest.importorskip("anthropic")
    entrypoint = Path(sys.executable).with_name("wairu")
    if not entrypoint.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "work"
    workspace.mkdir()
    evidence = "The reconciliation interval is 37 seconds."
    (workspace / "reference.txt").write_text(evidence + "\n")
    assignment = "Read reference.txt and report the recorded reconciliation interval."
    call_id = "toolu_reference_read"
    args = {"path": "reference.txt", "limit": 1}
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def answer(body):
        if body["model"] != MODEL or body.get("stream") is not True or assignment not in json.dumps(body["messages"]):
            raise ValueError("The worker lost its assigned model, native stream or original task")
        if (body.get("output_config") or {}).get("effort") != "high":
            raise ValueError("The worker lost its admitted reasoning effort")
        if len(script.requests) == 1:
            return call_id, "read_file_lines", args
        if len(script.requests) != 2:
            raise ValueError("The resumed worker sent another completion request")
        messages = body["messages"]
        expected = {"role": "assistant", "content": [
            *signed_blocks(call_id), {"type": "tool_use", "id": call_id, "name": "read_file_lines", "input": args},
        ]}
        if messages.count(expected) != 1:
            raise ValueError("The signed native tool request did not survive the handoff")
        feedback = [part for message in messages if message["role"] == "user" for part in message["content"]
                    if part.get("type") == "tool_result" and part.get("tool_use_id") == call_id]
        if len(feedback) != 1 or evidence not in feedback[0]["content"]:
            raise ValueError("The paired read result did not reach Messages")
        return "The reconciliation interval is 37 seconds. GOAL_COMPLETE"

    script.answer = answer
    bootstrap = """
import os
import runpy
import sys
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_before_settlement(self, kind, key, **body):
    if kind == "attempt.settled" and body.get("step") == 1:
        os._exit(77)
    return await record(self, kind, key, **body)
RecordedWorkerTurn.add = stop_before_settlement
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""
    catalog = [{"id": MODEL, "owned_by": "command-code", "supported_endpoints": ["/messages"]}]
    with replacement.serve(script, messages=completion, catalog=catalog) as endpoint:
        gateway = endpoint + "/provider"
        env, profile = configure(tmp_path, gateway, transport, provider="commandcode")
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        original = profile.read_text()

        def cli(*args, cut=False, expected=0):
            options = ["--config", str(profile), "swarm", *args]
            command = entrypoint
            if cut:
                command = sys.executable
                options = ["-B", "-c", bootstrap, str(entrypoint), *options]
            code, expired, output, error = replacement.invoke(command, options, env, workspace, 55)
            assert code == expected and not expired and not script.failures, (
                output.decode(errors="replace"), error.decode(errors="replace"), script.failures,
            )
            return json.loads(output) if output.strip() else None

        cli("run", "--task", assignment, "--model", f"commandcode:{MODEL}?effort=high", "--stream",
            "--require-workspace-read", "reference.txt:1-1", cut=True, expected=77)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        assert [request["path"] for request in script.requests] == ["/provider/v1/messages"] * 2
        resume = ("resume", batch["id"], "--generation", "1", "--member", "1")
        profile.write_text(original.replace(gateway, endpoint + "/other"))
        cli(*resume, expected=2)
        assert len(script.requests) == 2
        profile.write_text(original)
        result = cli(*resume)
        assert len(script.requests) == 2
        assert result["members"][0]["state"] == "completed"
        member, = cli("watch", batch["id"], "--once", "--json")["members"]
        assert member["read_coverage"] == {"confirmed": 1, "awaiting_confirmation": 0, "sealed": True, "total": 1}
        events = journal.events(str(workspace), "swarm-turn", turn["id"])
        [effect] = [event for event in events if event["kind"] == "effect.started"]
        assert effect["body"]["call_id"] == call_id
        [recovered] = [event["body"] for event in events if event["kind"] == "attempt.reconciled"]
        assert recovered["step"] == 1 and recovered["stream_finish_reason"] == "stop"
        assert evidence in recovered["text"]


async def local_backend(root, endpoint, transport="httpx"):
    from llmcore.api import LLMCore

    return await LLMCore.create(config_overrides={
        "llmcore": {"default_provider": "anthropic", "default_model": MODEL},
        "providers": {"anthropic": {"base_url": endpoint, "default_model": MODEL, "api_key": replacement.KEY,
                                    "backend": transport, "capability_lookup": False}},
        "storage": {"vector": {"type": ""}, "session": {"type": "json", "path": str(root / "sessions")}},
        "embedding": {"enabled": False},
    }, env_prefix=None)


def buffered_completion(_body, answer):
    message = message_events(answer)[0]["message"]
    if isinstance(answer, str):
        message.update(stop_reason="end_turn", content=[{"type": "text", "text": answer}])
    else:
        call_id, name, args = answer
        message.update(stop_reason="tool_use", content=[
            *signed_blocks(call_id), {"type": "tool_use", "id": call_id, "name": name, "input": args},
        ])
    return "application/json", json.dumps(message)


@pytest.mark.parametrize("reject_retry", [False, True], ids=["resume", "second-rejection"])
@pytest.mark.parametrize(("provider", "transport"), [
    ("anthropic", "sdk"), ("anthropic", "httpx"), ("commandcode", "sdk"), ("commandcode", "httpx"),
])
def test_scheduled_swarm_reuses_a_saved_messages_context_retry(tmp_path, reject_retry, provider, transport):
    from llmcore.context.native_input import ANTHROPIC_MESSAGES_API, measure_native_input

    pytest.importorskip("anthropic")
    pytest.importorskip("httpx2")
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "archive.txt").write_text("Older evidence. " * 750 + "\n")
    (workspace / "current.txt").write_text("Current verified evidence.\n")
    assignment = "Check the archived evidence and give the current result."
    failure = replacement.HttpFailure(400, {
        "type": "invalid_request_error", "message": "prompt is too long: 200001 tokens > 200000 maximum",
    })
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def exchange(body, call_id):
        pair = []
        for row in body["messages"]:
            if matches := [block for block in row["content"]
                           if block.get("id") == call_id or block.get("tool_use_id") == call_id]:
                pair.extend(row["content"] if row["role"] == "assistant" else matches)
        return pair

    def answer(body):
        step = len(script.requests)
        assert body["model"] == MODEL and body["stream"] is True
        assert (body.get("output_config") or {}).get("effort") == "high"
        assert assignment in json.dumps(body["messages"])
        if step == 1:
            return "toolu_archive", "read_file_lines", {"path": "archive.txt", "limit": 1}
        if step == 2:
            assert exchange(body, "toolu_archive")
            return "toolu_current", "read_file_lines", {"path": "current.txt", "limit": 1}
        if step == 3:
            assert exchange(body, "toolu_archive") and exchange(body, "toolu_current")
            return failure
        assert step == 4 and not exchange(body, "toolu_archive")
        previous = script.requests[2]["body"]
        assert exchange(body, "toolu_current") == exchange(previous, "toolu_current")
        assert measure_native_input(body, api=ANTHROPIC_MESSAGES_API)[1] < measure_native_input(
            previous, api=ANTHROPIC_MESSAGES_API,
        )[1]
        return failure if reject_retry else "Current verified evidence. GOAL_COMPLETE"

    script.answer = answer
    bootstrap = """
import os
import sys
import importlib
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

fixture_endpoint, mode, provider, wire_transport = sys.argv[1:5]
if provider == "anthropic":
    http = importlib.import_module("httpx2" if wire_transport == "sdk" else "httpx")
    forward = http.AsyncHTTPTransport.handle_async_request
    async def local_fixture(self, request):
        assert request.url.host == "api.anthropic.com"
        forwarded = http.Request(request.method, fixture_endpoint + request.url.path, content=await request.aread(),
                                 headers={"content-type": "application/json"})
        return await forward(self, forwarded)
    http.AsyncHTTPTransport.handle_async_request = local_fixture
if mode == "cut":
    record = RecordedWorkerTurn.add
    async def stop_after_retry(self, kind, *args, **kwargs):
        await record(self, kind, *args, **kwargs)
        if kind == "context.retry.prepared":
            os._exit(74)
    RecordedWorkerTurn.add = stop_after_retry
del sys.argv[1:5]
main()
"""
    entrypoint = Path(sys.executable).with_name("wairu")
    catalog = [{"id": MODEL, "owned_by": provider, "supported_endpoints": ["/messages"]}]
    with replacement.serve(script, messages=completion, catalog=catalog) as endpoint:
        base_url = endpoint if provider == "anthropic" else f"{endpoint}/provider"
        env, profile = configure(tmp_path, base_url, transport, provider=provider)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = profile.read_text()
        if provider == "anthropic":
            config = config.replace(f'base_url="{endpoint}"\n', "")
        profile.write_text(config + (
            '\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\nthreshold=0.99\n'
        ))

        def cli(*args, mode=None, expected=0):
            flags = ["--config", str(profile), "swarm", *args]
            if mode:
                flags = ["-B", "-c", bootstrap, endpoint, mode, provider, transport, *flags]
            code, expired, output, error = replacement.invoke(
                sys.executable if mode else entrypoint, flags, env, workspace, 55,
            )
            assert code == expected and not expired and not script.failures, (output, error, len(script.requests), script.failures)
            return json.loads(output) if output else None

        cli("run", "--task", assignment, "--model", f"{provider}:{MODEL}?effort=high", "--stream",
            "--require-workspace-read", "current.txt:1-1", mode="cut", expected=74)
        assert len(script.requests) == 3
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        member_before, = cli("watch", batch["id"], "--once", "--json")["members"]
        before = member_before["activity"]
        assert before["phase"] == "context_recovery" and before["context_api"] == ANTHROPIC_MESSAGES_API
        assert before["context_retry_sequence"] > before["at"] and before["input_bytes"] > 0
        assert member_before["read_coverage"]["confirmed"] == 0
        profile.write_text(profile.read_text().replace("reactive=true", "reactive=false"))
        outcome = cli("resume", batch["id"], "--generation", "1", "--member", "1", mode="resume",
                      expected=1 if reject_retry else 0)
        assert len(script.requests) == 4
        expected_path = "/v1/messages" if provider == "anthropic" else "/provider/v1/messages"
        assert [request["path"] for request in script.requests] == [expected_path] * 4
        assert outcome["members"][0]["state"] == ("failed" if reject_retry else "completed")
        rows = journal.events(str(workspace), "swarm-turn", turn["id"])
        [first_rejection, *_] = [row["body"]["rejection"] for row in rows if row["kind"] == "attempt.context_rejected"]
        assert first_rejection["provider"] == provider and first_rejection["context_window"] == 200000
        assert sum(row["kind"] == "tool.result" for row in rows) == 2
        assert not [row for row in rows if row["kind"] == "attempt.owner_retry"]
        [retry] = [row for row in rows if row["kind"] == "context.retry.prepared"]
        assert retry["seq"] == before["context_retry_sequence"]
        [admitted] = [row for row in rows if row["kind"] == "attempt.started" and row["body"].get("context_retry_sequence")]
        assert admitted["body"]["context_retry_sequence"] == retry["seq"]
        if reject_retry:
            stopped = cli("watch", batch["id"], "--once", "--json")["members"][0]["activity"]
            assert stopped["context_api"] == ANTHROPIC_MESSAGES_API
            assert stopped["context_retry_stop"] == {"code": "retry_exhausted", "request_not_sent": False}
        else:
            completed, = cli("watch", batch["id"], "--once", "--json")["members"]
            assert completed["read_coverage"] == {"confirmed": 1, "awaiting_confirmation": 0, "sealed": True, "total": 1}
            [handoff] = journal.streams(str(workspace), "coding-context")
            [published] = journal.events(str(workspace), "coding-context", handoff["id"])
            assert published["body"] == retry["body"]["handoff"]
        (tmp_path / "scheduled-messages-recovery.json").write_text(json.dumps({
            "provider": provider, "transport": transport, "effort": "high",
            "native_api": before["context_api"], "retry_rejected": reject_retry,
            "original_input_bytes": before["input_bytes"],
            "retry_input_bytes": measure_native_input(script.requests[-1]["body"], api=ANTHROPIC_MESSAGES_API)[1],
            "recorded_tool_results": sum(row["kind"] == "tool.result" for row in rows),
            "completion_requests": len(script.requests), "retry_sequence": retry["seq"],
            "final_state": outcome["members"][0]["state"],
        }, indent=2) + "\n")


@pytest.mark.parametrize("fault", [None, "missing-stop", "open-block", "late-event", "crossed-delta", "missing-signature"])
async def test_messages_receipt_requires_complete_native_blocks(fault):
    from llmcore.exceptions import StreamCompletionUnconfirmed
    from llmcore.providers.anthropic_provider import AnthropicProvider
    from llmcore.providers.anthropic_stream_receipt import verified_message_chunks

    arguments = {"path": "example.py", "nullable": None}
    events = message_events(("toolu_fixture", "check", arguments))
    if fault == "missing-stop":
        events.pop()
    elif fault == "open-block":
        events.pop(-3)
    elif fault == "late-event":
        events.append({"type": "error", "error": {"type": "overloaded_error"}})
    elif fault == "crossed-delta":
        next(event for event in events if event.get("delta", {}).get("type") == "input_json_delta")["index"] = 0
    elif fault == "missing-signature":
        events = [event for event in events if event.get("delta", {}).get("type") != "signature_delta"]

    async def stream():
        for event in events:
            yield event

    received = []
    if fault:
        with pytest.raises(StreamCompletionUnconfirmed):
            async for chunk in verified_message_chunks(stream(), AnthropicProvider._normalize_usage):
                received.append(chunk)
        assert not received
    else:
        [chunk] = [item async for item in verified_message_chunks(stream(), AnthropicProvider._normalize_usage)]
        [choice] = chunk["choices"]
        assert choice["finish_reason"] == "tool_calls"
        assert chunk["usage"]["total_tokens"] == 25
        delta = choice["delta"]
        assert delta["anthropic_content"] == [
            *signed_blocks("toolu_fixture"),
            {"type": "tool_use", "id": "toolu_fixture", "name": "check", "input": arguments},
        ]
        [call] = delta["tool_calls"]
        assert call["index"] == 0
        assert call["function"]["arguments"] == json.dumps(arguments, separators=(", ", " : "))


@pytest.mark.parametrize("last_line", ["", None, "data: {\"type\":\"ping\"}"])
async def test_messages_sse_requires_a_complete_frame_with_matching_type(last_line):
    from llmcore.exceptions import StreamCompletionUnconfirmed
    from llmcore.providers.anthropic_stream_receipt import verified_sse_events

    async def lines():
        if last_line == "data: {\"type\":\"ping\"}":
            for line in ("event: message_stop", last_line, ""):
                yield line
        else:
            for line in ("event: message_stop", 'data: {"type":', 'data: "message_stop"}'):
                yield line
            if last_line is not None:
                yield last_line

    if last_line == "":
        assert [item async for item in verified_sse_events(lines())] == [{"type": "message_stop"}]
    else:
        with pytest.raises(StreamCompletionUnconfirmed):
            assert [item async for item in verified_sse_events(lines())] == []


@pytest.mark.parametrize("stream", [False, True])
async def test_rejected_signed_calls_stay_out_of_the_next_request(tmp_path, stream):
    pytest.importorskip("anthropic")
    from llmcore.context.tool_feedback import TOOL_PROPOSAL_REJECTION
    from llmcore.models import Tool

    call = ("toolu_declined", "check", {})
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda _: call)

    def respond(body, answer):
        if body.get("stream"):
            return completion(body, answer)
        return buffered_completion(body, answer)

    with replacement.serve(script, messages=respond) as endpoint:
        backend = await local_backend(tmp_path, endpoint)
        try:
            pin = await backend.get_session_input_pin("rejected")
            key = "1" * 32
            tool = Tool(name="check", description="Fixture verifier", parameters={"type": "object"})
            result = await backend.chat(
                "Try the verifier.", session_id=pin.session_id, stream=stream, tools=[tool], retain_tool_requests=True,
                validate_tool_proposal=lambda _: False, session_input_pin=pin, completion_key=key,
            )
            if stream:
                assert [text async for text in result] == []
            saved = await backend.get_saved_chat_completion(pin, key)
            assert saved is not None and saved.assistant.metadata[TOOL_PROPOSAL_REJECTION] == "rejected"
            assert not saved.assistant.tool_calls and "anthropic_content" not in saved.assistant.metadata
            script.answer = lambda _: "Fixed."
            assert await backend.chat("Repair the proposal.", session_id=pin.session_id) == "Fixed."
        finally:
            await backend.close()
    assert not script.failures and len(script.requests) == 2
    repaired = json.dumps(script.requests[1]["body"])
    assert "fixture-signature-" not in repaired and "toolu_declined" not in repaired


@pytest.mark.parametrize(("transport", "statuses"), [
    ("httpx", (200,)), ("httpx", (400,)), ("sdk", (200,)), ("sdk", (400,)), ("sdk", (503, 200)), ("sdk", (429, 200)),
])
async def test_buffered_messages_trace_records_status_and_provider_retries(tmp_path, transport, statuses):
    pytest.importorskip("anthropic")
    from llmcore.exceptions import ProviderError

    answer = "Buffered fixture answer."
    failure = {"type": "api_error", "message": "fixture-private-error-detail"}
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[])

    def reply(_body):
        status = statuses[len(script.requests) - 1]
        return replacement.HttpFailure(status, failure) if status >= 400 else answer

    script.answer = reply
    capture = tmp_path / "buffered.jsonl"
    with replacement.serve(script, messages=buffered_completion) as endpoint:
        backend = await local_backend(tmp_path, endpoint, transport)
        recorder = TraceRecorder(capture, provider_attempts=True, trace_http=True)
        try:
            with recorder.attempt(schemas=0, feedback=0, staged=0):
                options = recorder.provider_options(backend.chat)
                if statuses[-1] == 400:
                    with pytest.raises(ProviderError):
                        await backend.chat("Return the fixture answer.", **options)
                else:
                    assert await backend.chat("Return the fixture answer.", **options) == answer
        finally:
            await recorder.aclose(0)
            await backend.close()

    assert not script.failures and [item["path"] for item in script.requests] == ["/v1/messages"] * len(statuses)
    attempts = inspect_trace(capture)["provider_attempts"]
    assert [attempt["outcome"] for attempt in attempts] == [
        "failed" if status >= 400 else "returned" for status in statuses
    ]
    exchanges = []
    for attempt, status in zip(attempts, statuses, strict=True):
        [row] = attempt["http"]["exchanges"]
        exchanges.append(row)
        expected = json.dumps({"error": failure}) if status >= 400 else buffered_completion({}, answer)[1]
        assert row["request"]["endpoint"] == "messages"
        assert row["request"]["state"] == "buffered" and row["request"]["byte_count"] > 0
        assert row["response"]["status_code"] == status
        assert row["response"]["state"] == "eof" and row["response"]["byte_count"] == len(expected.encode())
    if len(exchanges) > 1:
        first, second = exchanges
        assert first["request"]["fingerprint"] == second["request"]["fingerprint"]
        portable = tmp_path / "shareable.jsonl"
        export_shareable_trace(capture, portable)
        first_status = f"exchange-status={statuses[0]}"
        where = [first_status, "outcome=failed"]
        report = find_trace_attempts([capture, portable], where)
        assert report["matched"] == 2 and report["undetermined"] == 0
        assert [row["attempt"] for row in report["matches"]] == [1, 1]
        assert [row["matching_exchanges"] for row in report["matches"]] == [[1], [1]]
        assert [row["fields"]["exchange-status"]["value"] for row in report["matches"]] == [[
            {"exchange": 1, "value": statuses[0]},
        ]] * 2
        returned = find_trace_attempts([capture, portable], ["exchange-status=200", "outcome=returned"])
        assert [row["attempt"] for row in returned["matches"]] == [2, 2]
        assert find_trace_attempts([capture, portable], [first_status, "outcome=returned"])["matched"] == 0
        if statuses[0] == 429:
            assert find_trace_attempts([capture, portable], ["http-rate-limits", "outcome=failed"])["matched"] == 2
        constrained = find_trace_attempts([capture, portable], [*where, "request-bytes>0"])
        assert constrained["matched"] == 1 and constrained["undetermined"] == 1
        assert constrained["coverage"]["request-bytes"] == {"observed": 2, "redacted": 2}
        assert first["response"]["fingerprint"] != second["response"]["fingerprint"]
    raw = capture.read_bytes()
    assert all(value not in raw for value in (replacement.KEY.encode(), answer.encode(), b"fixture-private-error-detail"))


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
async def test_traced_unrecorded_messages_stream_closes_when_its_consumer_leaves(tmp_path, transport):
    pytest.importorskip("anthropic")
    answer = "Fixture text before the consumer closes."
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda _: answer)
    capture = tmp_path / "closed-stream.jsonl"
    with replacement.serve(script, messages=completion) as endpoint:
        backend = await local_backend(tmp_path, endpoint, transport)
        recorder = TraceRecorder(capture, provider_attempts=True, trace_http=True)
        try:
            with recorder.attempt(schemas=0, feedback=0, staged=0):
                options = recorder.provider_options(backend.chat)
                stream = await backend.chat("Return the fixture answer.", stream=True, save_session=False, **options)
                try:
                    assert await anext(stream) == answer
                finally:
                    await stream.aclose()
        finally:
            await recorder.aclose(0)
            await backend.close()

    [attempt] = inspect_trace(capture)["provider_attempts"]
    assert attempt["outcome"] == "closed"
    [exchange] = attempt["http"]["exchanges"]
    assert exchange["response"]["state"] == "closed" and exchange["response"]["byte_count"] > 0


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_installed_messages_stream_preserves_the_native_edit_boundary(tmp_path, monkeypatch, transport, interrupted):
    pytest.importorskip("avui")
    pytest.importorskip("anthropic")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    script = MessagesCodingScript("wairu", workspace)
    captures = tmp_path / "traces"
    captures.mkdir()
    with replacement.serve(script, messages=partial(completion, interrupt_edit=interrupted)) as endpoint:
        env, profile = configure(tmp_path, endpoint, transport)
        command = [str(entry), "--config", str(profile)]
        first = [*command, "run", "--session", "owner", "--trace-dir", str(captures), "--trace-http"]
        with Peer(first, env, workspace, 90, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model anthropic:{MODEL} --effort high\r".encode())
            peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            peer.terminal(b"provider_outcome_unknown" if interrupted else b"/allow 1")
            assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
            [capture] = captures.glob("*.jsonl")
            deadline = time.monotonic() + 5
            while True:
                observed = inspect_trace(capture)["provider_attempts"]
                if len(observed) == 2 and observed[1]["finished"]:
                    break
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            peer.kill()
        with Peer([*command, "--resume", "owner"], env, workspace, 90, tmp_path / "resume.log") as peer:
            peer.terminal(b"provider_outcome_unknown" if interrupted else b"/allow 1")
            assert len(script.requests) == 2 and not executions.exists()
            if not interrupted:
                peer.send(b"/allow 1\r")
                peer.terminal(b"/allow 2")
                assert (workspace / "quote.py").read_text() == replacement.EXPECTED and not executions.exists()
                peer.send(b"/allow 2\r")
                peer.terminal(replacement.FINAL.encode())
                peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures, script.failures
    assert [request["path"] for request in script.requests] == ["/v1/messages"] * (2 if interrupted else 4)
    assert all(b"fixture-signature-" not in log.read_bytes() and b"fixture-redacted-" not in log.read_bytes()
               for log in tmp_path.glob("*.log"))
    [capture] = captures.glob("*.jsonl")
    raw = capture.read_bytes()
    assert all(value not in raw for value in (
        b"fixture-signature-", b"fixture-redacted-", replacement.KEY.encode(), b"/v1/messages",
    ))
    report = inspect_trace(capture)
    assert len(report["provider_attempts"]) == 2
    for number, (call_id, (name, args)) in enumerate(zip(script.call_ids[:2], script.steps[:2], strict=True), 1):
        observed = inspect_http(report, str(number))
        [exchange] = observed["exchanges"]
        _, response = completion({"stream": True}, (call_id, name, args), interrupt_edit=interrupted)
        assert exchange["request"]["endpoint"] == "messages" and exchange["request"]["byte_count"] > 0
        assert exchange["response"]["status_code"] == 200
        assert exchange["response"]["state"] in ("eof", "closed")
        assert exchange["response"]["byte_count"] == len(response.encode())
        assert "HTTP 200 · Messages" in format_http(observed)
    assert report["provider_attempts"][1]["outcome"] == ("failed" if interrupted else "returned")

    portable = tmp_path / "shareable.json"
    export_shareable_trace(capture, portable)
    assert all(value not in portable.read_bytes() for value in (b'"endpoint"', b'"byte_count"', b'"fingerprint"'))
    journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
    [turn] = journal.streams(str(workspace), "coding")
    events = journal.events(str(workspace), "coding", turn["id"])
    attempts = [event["body"]["completion"] for event in events if event["kind"] == "attempt.started"]
    assert all(attempt["stream"] and attempt["tool_stream"] for attempt in attempts)
    settled = [event["body"] for event in events if event["kind"] == "attempt.settled"]
    if interrupted:
        assert [step["stream_finish_reason"] for step in settled] == ["tool_calls"]
        assert not any(event["kind"] == "approval.requested" for event in events)
        assert (workspace / "quote.py").read_text() == replacement.ORIGINAL and not executions.exists()
    else:
        assert [step["stream_finish_reason"] for step in settled] == ["tool_calls"] * 3 + ["stop"]
        assert script.checks == list(replacement.MAIN_STEPS)
        assert executions.read_text().splitlines() == ["verified"]


@pytest.mark.parametrize("transport", ["sdk", "httpx"])
def test_messages_trace_keeps_only_a_proven_prefix_after_process_loss(tmp_path, monkeypatch, transport):
    pytest.importorskip("anthropic")
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    answer = "Receiving the Claude response."
    events = message_events(answer)
    prefix, rest = encode_events(events[:3]).encode(), encode_events(events[3:]).encode()
    release = Event()
    model_requests = []
    token_counts = []

    class HeldResponse(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/v1/messages/count_tokens":
                token_counts.append(self.path)
                body, mime = b'{"input_tokens":20}', "application/json"
                size = len(body)
            elif self.path == "/v1/messages":
                model_requests.append(data)
                body, mime = prefix, "text/event-stream"
                size = len(prefix) + len(rest)
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if self.path == "/v1/messages":
                release.wait(30)

    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    captures = tmp_path / "traces"
    captures.mkdir()
    with ThreadingHTTPServer(("127.0.0.1", 0), HeldResponse) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            env, profile = configure(tmp_path, f"http://127.0.0.1:{server.server_port}", transport)
            command = [
                str(entry), "--config", str(profile), "run", "--session", "owner", "--provider", "anthropic",
                "--model", MODEL, "--trace-dir", str(captures), "--trace-http-bodies", "2",
            ]
            with monkeypatch.context() as environment, Peer(
                command, env, workspace, 60, tmp_path / "held.log",
            ) as peer:
                environment.chdir(workspace)
                environment.setenv("HOME", env["HOME"])
                environment.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                peer.terminal(b"Enter sends")
                peer.send(replacement.PROMPT.encode() + b"\r")
                peer.terminal(answer.encode())
                [capture] = captures.glob("*.jsonl")
                deadline = time.monotonic() + 5
                while True:
                    report = inspect_trace(capture)
                    if report["provider_attempts"]:
                        exchanges = inspect_http(report, "1")["exchanges"]
                        if (exchanges and exchanges[0]["samples"]
                                and inspect_http_body(capture, "1", 1, "request")["state"] == "complete"):
                            break
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.01)
                peer.kill()
                [request] = model_requests
                report = inspect_trace(capture)
                assert not report["closed"] and token_counts
                [exchange] = inspect_http(report, "1")["exchanges"]
                assert exchange["request"]["endpoint"] == "messages"
                assert exchange["request"]["byte_count"] == len(request)
                assert exchange["response"]["status_code"] == 200 and exchange["response"]["state"] == "unconfirmed"
                assert exchange["response"]["byte_count"] == len(prefix) and "fingerprint" not in exchange["response"]

                saved = inspect_http_body(capture, "1", 1, "request")
                assert saved["state"] == "complete" and saved["retained"] == len(request)
                for offset in range(0, len(request), RANGE_LIMIT):
                    output = tmp_path / f"request-{offset}.json"
                    inspect_http_body(capture, "1", 1, "request", output=output, offset=offset)
                    assert output.read_bytes() == request[offset:offset + RANGE_LIMIT]
                assert replacement.KEY.encode() not in request
                assert inspect_http_body(capture, "1", 1, "response")["state"] == "unsealed"
        finally:
            release.set()
            server.shutdown()
            thread.join()
