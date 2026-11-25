"""Verify recorded Claude Messages streams against the installed SDK and HTTP transports."""

import json
import sys
from functools import partial
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from wairu.sessions.journal import SessionJournal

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


def completion(body, answer, *, interrupt_edit=False):
    if body.get("stream") is not True:
        raise ValueError("Expected a streaming Messages request")
    events = message_events(answer)
    if interrupt_edit and not isinstance(answer, str) and answer[1] == "edit_file":
        events.pop()
    return "text/event-stream", "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )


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


def configure(root, endpoint, transport):
    env, _ = replacement.configure("wairu", root, endpoint)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", ANTHROPIC_API_KEY=replacement.KEY,
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        'default_provider="deepseek"', 'default_provider="unavailable-startup"',
    ).replace('[providers.deepseek]', '[providers.anthropic]').replace(
        f'base_url="{endpoint}/v1"', f'base_url="{endpoint}"',
    ).replace(
        f'api_key="{replacement.KEY}"\n', "",
    ).replace('thinking="disabled"', f'backend="{transport}"\ncapability_lookup=false').replace(
        "[wairu.protocol]\n", "[wairu.protocol]\nstream_tools=true\n",
    ) + '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n')
    return env, profile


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
    from llmcore.api import LLMCore
    from llmcore.context.tool_feedback import TOOL_PROPOSAL_REJECTION
    from llmcore.models import Tool

    call = ("toolu_declined", "check", {})
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda _: call)

    def respond(body, answer):
        if body.get("stream"):
            return completion(body, answer)
        events = message_events(answer)
        message = events[0]["message"]
        message["stop_reason"] = "end_turn" if isinstance(answer, str) else "tool_use"
        message["content"] = (
            [{"type": "text", "text": answer}] if isinstance(answer, str)
            else [*signed_blocks(call[0]), {"type": "tool_use", "id": call[0], "name": call[1], "input": call[2]}]
        )
        return "application/json", json.dumps(message)

    with replacement.serve(script, messages=respond) as endpoint:
        backend = await LLMCore.create(config_overrides={
            "llmcore": {"default_provider": "anthropic", "default_model": MODEL},
            "providers": {"anthropic": {"base_url": endpoint, "default_model": MODEL,
                                        "api_key": replacement.KEY, "backend": "httpx", "capability_lookup": False}},
            "storage": {"vector": {"type": ""}, "session": {"type": "json", "path": str(tmp_path / "sessions")}},
            "embedding": {"enabled": False},
        }, env_prefix=None)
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
    with replacement.serve(script, messages=partial(completion, interrupt_edit=interrupted)) as endpoint:
        env, profile = configure(tmp_path, endpoint, transport)
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--session", "owner"], env, workspace, 90, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model anthropic:{MODEL} --effort high\r".encode())
            peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            peer.terminal(b"provider_outcome_unknown" if interrupted else b"/allow 1")
            assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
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
