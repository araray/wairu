"""Run the installed recorded Lite loop against OpenRouter-shaped SSE."""

import json
import shlex
import subprocess
import sys
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from unittest.mock import AsyncMock

import pytest

import wairu
from benchmarks import replacement
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_bodies import inspect_http_body
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_http import inspect_http

MODEL = "google/gemini-3.5-flash"


def native_buffered_completion(base, body, answer):
    mime, raw = base(body, answer)
    return mime, json.dumps({**json.loads(raw), "system_fingerprint": "fixture"})


def reasoning_detail(call_id):
    return {"type": "reasoning.encrypted", "data": f"opaque-fixture-{call_id}",
            "format": "google-gemini-v1", "index": 0}


def stream_response(body, answer, *, fault, usage_total=25, repeat_finish=False):
    envelope = {"id": "gen-fixture", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}

    def choice(delta, finish=None):
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    if isinstance(answer, str):
        frames = [choice({"role": "assistant", "content": part}) for part in (answer[:8], answer[8:])]
        frames.append(choice({}, "stop"))
    else:
        call_id, name, args = answer
        payload = json.dumps(args, separators=(", ", " : "), ensure_ascii=False)
        frames = [
            choice({"role": "assistant", "reasoning_details": [reasoning_detail(call_id)]}),
            choice({"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                                    "function": {"name": name, "arguments": payload[:6]}}]}),
            choice({"tool_calls": [{"index": 0, "function": {"arguments": payload[6:]}}]}),
            choice({}, "tool_calls"),
        ]
        if fault == "truncated-tool":
            frames = [*frames[:2], choice({}, "length")]
        elif name == "edit_file":
            if fault == "missing-terminal":
                frames.pop()
            elif fault == "late-reasoning":
                frames.append(choice({"reasoning_details": [reasoning_detail("late")]}))
            elif fault == "in-band-error":
                frames[-1] = {**choice({}, "error"), "error": {"code": 502, "message": "Stream upstream failed"}}
    if usage_total is not None:
        trailer = choice({"role": "assistant"}, frames[-1]["choices"][0]["finish_reason"]) if repeat_finish else {"choices": []}
        frames.append({**trailer, "usage": {
            "prompt_tokens": 20, "completion_tokens": 5, "total_tokens": usage_total,
            "cost": 0.0000125, "completion_tokens_details": {"reasoning_tokens": 2},
            "prompt_tokens_details": {"cached_tokens": 12},
        }})
    return "text/event-stream", "".join(
        f"data: {json.dumps({**envelope, **frame})}\n\n" for frame in frames
    ) + "data: [DONE]\n\n"


class OpenRouterCodingScript(replacement.CodingScript):
    def __init__(self, workspace, backend, effort):
        super().__init__("wairu", workspace)
        self.backend, self.effort = backend, effort

    def answer(self, body):
        if body.get("stream") is not True:
            raise ValueError("Expected a native streaming Chat Completions request")
        effort = (body.get("reasoning") or {}).get("effort") if self.backend == "native" else body.get("reasoning_effort")
        if effort != self.effort:
            raise ValueError("The selected effort changed")
        messages = body["messages"]
        for call_id, (name, arguments) in zip(self.call_ids[:len(self.checks)], self.steps):
            positions = [index for index, row in enumerate(messages)
                         if any(call["id"] == call_id for call in row.get("tool_calls") or [])]
            if len(positions) != 1:
                raise ValueError("Missing exact assistant tool call")
            [position] = positions
            assistant = messages[position]
            [call] = assistant["tool_calls"]
            if (
                assistant.get("reasoning_details") != [reasoning_detail(call_id)]
                or call["function"] != {"name": name, "arguments": json.dumps(
                    arguments, separators=(", ", " : "), ensure_ascii=False,
                )}
                or position + 1 == len(messages)
                or messages[position + 1].get("tool_call_id") != call_id
            ):
                raise ValueError("Lost OpenRouter reasoning details or exact tool feedback")
        return super().answer(body)


def configure(root, base, provider, backend):
    env, _ = replacement.configure("wairu", root, base)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", OPENROUTER_API_KEY=replacement.KEY,
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        'default_provider="deepseek"', 'default_provider="offline-startup"',
    ).replace('[providers.deepseek]', f'[providers.{provider}]\ntype="openrouter"').replace(
        f'api_key="{replacement.KEY}"\n', 'api_key_env_var="OPENROUTER_API_KEY"\n',
    ).replace('thinking="disabled"', (
        f'backend="{"sdk" if backend == "native" else "openai"}"\n'
        f'transport="{"httpx" if backend == "httpx" else "sdk"}"'
    )) + '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n')
    return env, profile


@pytest.mark.parametrize(("backend", "fault"), [
    ("openai", None), ("httpx", None), ("native", None),
    ("openai", "in-band-error"), ("httpx", "missing-terminal"), ("native", "late-reasoning"),
], ids=["openai-sdk", "direct-http", "openrouter-sdk", "http-200-error", "missing-terminal", "late-reasoning"])
def test_installed_openrouter_streams_replay_the_exact_tool_turn(tmp_path, monkeypatch, backend, fault):
    pytest.importorskip("avui")
    if backend == "native":
        pytest.importorskip("openrouter")
    use_picker = backend == "openai" and fault is None
    output_limit = 8192 if backend == "native" and fault is None else None
    entry = Path(sys.executable).with_name("wairu-next" if use_picker else "wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=fault, repeat_finish=fault is None))
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    provider = "gateway" if fault else "openrouter"
    effort = None if fault else "high"
    script = OpenRouterCodingScript(workspace, backend, effort)
    captures = tmp_path / "traces"
    captures.mkdir()

    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, provider, backend)
        if output_limit is not None:
            profile.write_text(profile.read_text().replace(
                "[wairu.protocol]\n", f"[wairu.protocol]\nmax_output_tokens={output_limit}\n",
            ))
        argv = [str(entry), "--config", str(profile)]
        launch = [*argv, "run", "--session", "owner", "--trace-dir", str(captures), "--trace-http"]
        if backend == "native" and not fault:
            launch.extend(("--trace-context", "--trace-http-bodies", "5"))
        with Peer(launch, env, workspace, 90, tmp_path / "before.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            if use_picker:
                peer.send(b"/model openrouter:\r")
                peer.terminal(b"Filter models")
                peer.send((MODEL + "\r").encode())
                peer.terminal(b"Choose effort")
                # Effort choices are default, none, minimal, low, medium, high.
                peer.send(b"\x1b[B" * 5 + b"\r")
            else:
                selection = f"/model {provider}:{MODEL}" + (f" --effort {effort}" if effort else "")
                peer.send((selection + "\r").encode())
            peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            if fault:
                peer.terminal(b"provider_outcome_unknown")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            else:
                assert peer.terminal(b"/allow 1", b"The request to the model failed") == b"/allow 1", script.failures
                if backend == "native":
                    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                    [active_turn] = journal.streams(str(workspace), "coding")
                    watch = subprocess.run(
                        [*argv, "turn", "watch", active_turn["id"], "--recorded-captures", "--once", "--json"],
                        cwd=workspace, env=env, text=True, capture_output=True, check=True, timeout=25,
                    )
                    watched = [json.loads(line) for line in watch.stdout.splitlines()]
                    effects = [event for row in watched if row["type"] == "receipt" for event in row["events"]]
                    [patch] = [event for event in effects if event["type"] == "tool.proposed" and event["name"] == "edit_file"]
                    provider_rows = [row for row in watched if row["type"] == "watch.trace" and row.get("attempt_at") == patch["attempt_at"]]
                    [context] = [item["trace"]["context"] for item in provider_rows if "context" in item["trace"]]
                    assert context["messages"]["total"] >= 4 and context["tools"]["total"] > 0
                    assert {row["link"] for row in provider_rows} == {"verified"}
                    assert any(row["trace"].get("status_code") == 200 for row in provider_rows)
                    assert any(row["type"] == "watch.tools" and row["pending"][0]["stage"] == "awaiting_approval" for row in watched)
                    assert all(private not in watch.stdout for private in (replacement.KEY, replacement.PROMPT, "opaque-fixture-"))
                    [capture] = captures.glob("*.jsonl")
                    response_args = ["wire-response", str(capture), "2.1", "--host"]
                    wire = subprocess.run(
                        [str(entry), "trace", *response_args], cwd=workspace, env=env, text=True,
                        capture_output=True, check=True, timeout=15,
                    )
                    response = json.loads(wire.stdout)
                    assert response["state"] == "readable", response
                    assert response["format"] == "chat_completions_sse" and response["done_frames"] == 1
                    assert (response["body_state"], response["outcome"]) in {("prefix", "closed"), ("complete", "eof")}
                    assert response["usage_frames"] == 1 and response["malformed_frames"] == 0
                    timing = response["response_timing"]
                    assert timing["clock"] == "http_request"
                    assert timing["first_sse_data"]["by_ns"] <= timing["first_sse_payload"]["by_ns"]
                    assert "first_sse_text" not in timing
                    [choice] = response["choices"]
                    assert choice["finish_reason"] == "tool_calls" and choice["finish_count"] == 2
                    assert choice["reasoning_detail_items"] == 1 and choice["content_bytes"] == 0
                    [tool] = choice["tool_calls"]
                    assert (tool["name"], tool["arguments"], tool["fragments"]) == ("edit_file", "object", 2)
                    [pending] = response["host"]["tool_execution"]["calls"]
                    assert pending["state"] == "awaiting approval"
                    assert pending["receipts"]["approval_request"] > response["host"]["outcome_sequence"]
                    assert "opaque-fixture-" not in wire.stdout and "quote.py" not in wire.stdout
                peer.send(b"/usage last\r")
                peer.visible("Usage", "Provider-reported fees · $0.000025 USD · 2/2 reported")
                peer.send(b"/status\r")
                peer.visible(
                    f"{provider}:{MODEL} · effort {effort}",
                    "This run · token sources · 2 provider-reported",
                    "This run · cache read · 24 tokens · 2/2 calls · 60.0% of input where known",
                    "This run · reasoning output · 4 tokens within output · 2/2",
                    "This run · provider-reported fees · $0.000025 USD · 2/2 reported",
                )
                peer.kill()
            assert (workspace / "quote.py").read_text() == replacement.ORIGINAL and not executions.exists()
            assert len(script.requests) == 2

        if output_limit is not None:
            content = profile.read_text()
            assert f"max_output_tokens={output_limit}" in content
            profile.write_text(content.replace(f"max_output_tokens={output_limit}", "max_output_tokens=4096"))
        with Peer([*argv, "--resume", "owner"], env, workspace, 90, tmp_path / "after.log") as peer:
            peer.terminal(b"provider_outcome_unknown" if fault else b"/allow 1")
            assert len(script.requests) == 2
            if not fault:
                peer.send(b"/allow 1\r")
                peer.terminal(b"/allow 2")
                assert (workspace / "quote.py").read_text() == replacement.EXPECTED and not executions.exists()
                peer.send(b"/allow 2\r")
                peer.terminal(replacement.FINAL.encode())
                peer.terminal(b"turn 1")
                peer.send(b"/usage run\r")
                peer.terminal("This run · token sources · 2 provider-reported".encode())
                peer.terminal("This run · cache read · 24 tokens · 2/2 calls · 60.0% of input where known".encode())
                peer.terminal("This run · provider-reported fees · $0.000025 USD · 2/2 reported".encode())
                peer.send(b"/usage session\r")
                peer.terminal(b"48 tokens")
                peer.terminal(b"8 tokens within output")
                peer.terminal(b"$0.000050 USD")
                peer.terminal(f"{provider}:{MODEL} · 4 records".encode())
                peer.terminal(b"$0.000050 USD")
                if backend == "native":
                    peer.send(("/trace " + shlex.join(response_args) + "\r").encode())
                    peer.terminal(b"argument bytes")
                    peer.terminal(b"Host attempt #")
                    peer.terminal("Call 1 edit_file · succeeded".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert script.failures == []
    assert [request["path"] for request in script.requests] == ["/v1/chat/completions"] * (2 if fault else 4)
    assert all(b"opaque-fixture-" not in log.read_bytes() for log in tmp_path.glob("*.log"))
    [capture] = captures.glob("*.jsonl")
    evidence = inspect_trace(capture)
    assert len(evidence["provider_attempts"]) == 2
    for selector in ("1", "2"):
        http = inspect_http(evidence, selector)
        assert http["status"] == "observed"
        [exchange] = http["exchanges"]
        assert exchange["request"]["endpoint"] == "chat_completions"
        assert exchange["request"]["byte_count"] > 0
        assert exchange["response"]["status_code"] == 200
        assert exchange["response"]["byte_count"] > 0
        assert exchange["response"]["state"] in ("eof", "closed")
    private = capture.read_bytes()
    assert all(value not in private for value in (b"opaque-fixture-", replacement.KEY.encode(), replacement.PROMPT.encode()))
    assert ("http_bodies" in evidence) == (backend == "native" and fault is None)
    portable = tmp_path / "portable.json"
    export_shareable_trace(capture, portable)
    public = portable.read_bytes()
    assert all(value not in public for value in (b'"byte_count"', b'"fingerprint"', b'"endpoint"'))
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    [turn] = journal.streams(str(workspace), "coding")
    events = journal.events(str(workspace), "coding", turn["id"])
    assert events[0]["body"]["options"].get("effort") == effort
    if output_limit is not None:
        assert events[0]["body"]["max_output_tokens"] == output_limit
        assert [request["body"]["max_tokens"] for request in script.requests] == [output_limit] * 4
        usage = subprocess.run(
            [*argv, "turn", "usage", turn["id"], "--json"], cwd=workspace, env=env,
            text=True, capture_output=True, check=True, timeout=25,
        )
        assert json.loads(usage.stdout)["max_output_tokens"] == output_limit
    starts = [row["body"]["completion"] for row in events if row["kind"] == "attempt.started"]
    assert starts and all(binding.get("tool_stream") is True for binding in starts)
    settled = [row["body"]["stream_finish_reason"] for row in events if row["kind"] == "attempt.settled"]
    if fault:
        assert settled == ["tool_calls"]
        assert not any(row["kind"] == "approval.requested" for row in events)
        assert not executions.exists() and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    else:
        assert settled == ["tool_calls"] * 3 + ["stop"]
        assert executions.read_text().splitlines() == ["verified"]


@pytest.mark.parametrize("retry", [False, True], ids=["summary-only", "retry"])
def test_capped_native_tool_reply_is_adopted_without_running_partial_calls(tmp_path, monkeypatch, retry):
    pytest.importorskip("openrouter")
    from inspect import signature

    from llmcore import LLMCore

    if "accept_truncated_tool_stream" not in signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore cutoff receipts")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)

    def completion(body, answer):
        cutoff = isinstance(answer, tuple) and answer[0] == "cutoff-call"
        return stream_response(body, answer, fault="truncated-tool" if cutoff else None, repeat_finish=True)

    monkeypatch.setattr(replacement, "completion", completion)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    marker = workspace / "calls"
    command = f"exec {shlex.quote(sys.executable)} -B -c " + shlex.quote(
        "from pathlib import Path; Path('calls').open('a').write('once\\n'); print('verified marker')",
    )

    class Script:
        lock = Lock()
        requests = []
        failures = []

        def answer(self, body):
            assert body["max_tokens"] == 8192
            if len(self.requests) == 1:
                return "original-call", "run_command", {"command": command}
            feedback = replacement.native_feedback(body["messages"], "original-call")
            assert "verified marker" in json.dumps(feedback)
            if len(self.requests) == 2:
                return "cutoff-call", "run_command", {"command": command}
            assert not replacement.native_feedback(body["messages"], "cutoff-call")
            assert "opaque-fixture-cutoff-call" not in json.dumps(body["messages"])
            if retry:
                if len(self.requests) == 3:
                    assert body["tools"] and any(
                        "Wairu discarded it" in (row.get("content") or "") for row in body["messages"]
                    )
                    return "small-read", "read_file_lines", {"path": "quote.py"}
                assert len(self.requests) == 4 and replacement.native_feedback(body["messages"], "small-read")
                return "The marker was verified and quote.py was read."
            assert len(self.requests) == 3 and not body.get("tools")
            assert any("Do not repeat any action" in (row.get("content") or "") for row in body["messages"])
            return "The marker was verified. No further work ran."

    program = """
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
    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n",
            f"[wairu.protocol]\nstream_tools=true\nmax_output_tokens=8192\nretry_truncated_tool_proposal={str(retry).lower()}\n",
        ))
        base = ["--config", str(profile)]
        options = ["--model", f"openrouter:{MODEL}", "--engine", "lite", "--allowed-tools", "run_command,read_file_lines",
                   "--output-format", "jsonl"]

        def cli(argv, expected=0):
            result = subprocess.run(argv, cwd=workspace, env=env, text=True, capture_output=True, timeout=30)
            assert result.returncode == expected, (result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        cli([sys.executable, "-B", "-c", program, str(entry), *base, *options,
             "--pin-task", "-p", "Write one test marker and verify it."], expected=73)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        assert len(script.requests) == 2 and marker.read_text() == "once\n"
        frames = cli([str(entry), *base, *options, "--resume-turn", turn["id"]], expected=0 if retry else 8)
        [cutoff] = [row for row in frames if row.get("truncated_tool_stream")]
        assert cutoff["type"] == "model.settled" and cutoff["step"] == 1 and cutoff["recovered"] is True
        assert bool(cutoff.get("retry_truncated_tool_stream")) is retry
        assert [row["call_id"] for row in frames if row["type"] == "tool.proposed" and row["step"] >= 1] == (
            ["small-read"] if retry else []
        )
        result = frames[-1]["result"]
        assert frames[-1]["status"] == ("ok" if retry else "incomplete")
        assert result["response"].startswith("The marker was verified")
        assert bool(result.get("truncated_tool_stream")) is not retry
        [usage] = cli([str(entry), *base, "turn", "usage", turn["id"], "--attempts", "--json"])
        [record] = [row for row in usage["requests"] if row.get("truncated_tool_stream")]
        assert record["request_sequence"] == cutoff["attempt_at"] and record["state"] == "settled"
        assert record["usage"]["source"] == "provider-reported"
    assert len(script.requests) == (4 if retry else 3) and not script.failures
    assert marker.read_text() == "once\n"


def test_terminal_recovers_a_capped_edit_without_a_required_check(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openrouter")
    from inspect import signature

    from llmcore import LLMCore

    if "accept_truncated_tool_stream" not in signature(LLMCore.chat).parameters:
        pytest.skip("Requires llmcore native stream cutoff handling")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", lambda body, answer: stream_response(
        body, answer, fault="truncated-tool" if isinstance(answer, tuple) and answer[0] == "partial-edit" else None,
        repeat_finish=True,
    ))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    source = workspace / "quote.py"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            assert body["max_tokens"] == 8192
            if len(self.requests) == 1:
                return "read-source", "read_file_lines", {"path": "quote.py"}
            assert replacement.native_feedback(messages, "read-source")
            if len(self.requests) == 2:
                return "partial-edit", "patch_file", {
                    "path": "quote.py", "old_string": replacement.OLD, "new_string": "discard this edit",
                }
            assert "opaque-fixture-partial-edit" not in json.dumps(messages)
            assert all("partial-edit" not in json.dumps(row) for row in messages)
            if len(self.requests) == 3:
                if not body.get("tools"):
                    return "The edit remains unfinished."
                assert any("Wairu discarded it" in (row.get("content") or "") for row in messages)
                return "small-edit", "patch_file", {
                    "path": "quote.py", "old_string": replacement.OLD, "new_string": replacement.NEW,
                }
            assert len(self.requests) == 4 and replacement.native_feedback(messages, "small-edit")
            return "The small edit is complete."

    with replacement.serve(script := Script()) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nstream_tools=true\nmax_output_tokens=8192\n",
        ))
        argv = [str(entry), "--config", str(profile)]
        with Peer([*argv, "run", "--session", "owner"], env, workspace, 60, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model openrouter:{MODEL}\r".encode())
            peer.terminal(b"Route selected")
            peer.send(b"Read quote.py and correct the quote.\r")
            assert peer.terminal(
                b"/allow 1", b"The edit remains unfinished", b"The request to the model failed",
            ) == b"/allow 1", script.failures
            assert source.read_text() == replacement.ORIGINAL and len(script.requests) == 3
            peer.kill()
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nretry_truncated_tool_proposal=false\n",
        ))
        with Peer([*argv, "--resume", "owner"], env, workspace, 60, tmp_path / "after.log") as peer:
            peer.terminal(b"/allow 1")
            assert source.read_text() == replacement.ORIGINAL and len(script.requests) == 3
            peer.send(b"/allow 1\r")
            peer.terminal(b"The small edit is complete.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert source.read_text() == replacement.EXPECTED
    assert len(script.requests) == 4 and not script.failures


def test_capped_native_feedback_stream_summarizes_a_failed_required_check(tmp_path, monkeypatch):
    pytest.importorskip("openrouter")
    from inspect import signature

    from benchmarks.chess_observations import report_trial
    from llmcore import LLMCore

    if "accept_truncated_tool_stream" not in signature(LLMCore.chat).parameters:
        pytest.skip("Requires llmcore native stream cutoff handling")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)

    def completion(body, answer):
        return stream_response(body, answer, fault=None, repeat_finish=True)

    monkeypatch.setattr(replacement, "completion", completion)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    marker = workspace / "verifier-ran"
    command = f"exec {shlex.quote(sys.executable)} -B -c " + shlex.quote(
        "from pathlib import Path; Path('verifier-ran').open('a').write('once\\n'); "
        "print('the verifier found a mismatch'); raise SystemExit(7)",
    )

    class Script:
        lock = Lock()
        requests = []
        failures = []

        def answer(self, body):
            assert body["max_tokens"] == 8192
            if len(self.requests) == 1:
                return "inspect-quote", "read_file_lines", {"path": "quote.py"}
            if len(self.requests) == 2:
                [verifier] = body["tools"]
                assert verifier["function"]["name"] == "run_command"
                assert verifier["function"]["parameters"]["properties"]["command"]["enum"] == [command]
                return "required-verifier", "run_command", {"command": command}
            assert len(self.requests) == 3 and not body.get("tools")
            feedback = replacement.native_feedback(body["messages"], "required-verifier")
            assert "the verifier found a mismatch" in json.dumps(feedback)
            return "The required check found a mismatch and exited with code 7."

    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        env["XDG_DATA_HOME"] = str(tmp_path / "data")
        capture = tmp_path / "native"
        capture.mkdir()
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nmax_output_tokens=8192\n",
        ))
        result = subprocess.run([
            str(entry), "--config", str(profile), "--model", f"openrouter:{MODEL}", "--engine", "lite",
            "--allowed-tools", "run_command", "--max-tool-rounds", "2", "--output-format", "jsonl",
            "--trace-file", str(capture / "trace.jsonl"), "--trace-context", "--trace-http",
            "--require-check", command, "--reserve-check-round", "--pin-task", "-p", "Inspect and verify the checkout.",
        ], cwd=workspace, env=env, text=True, capture_output=True, timeout=35)
        assert result.returncode == 9, (result.stderr, script.failures)
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        final = frames[-1]["result"]
        assert final["response"] == "The required check found a mismatch and exited with code 7."
        assert final["required_check"]["status"] == "failed" and final["required_check"]["exit_code"] == 7
        assert not any(frame["type"] == "tool.proposed" and frame["step"] == 2 for frame in frames)
    assert len(script.requests) == 3 and not script.failures
    assert marker.read_text() == "once\n"
    summary = report_trial(tmp_path, workspace, summary=True)
    assert summary["model_requests"] == {"settled": 3}
    assert summary["required_check"] == final["required_check"]
    catalogs = summary["wire_tool_catalogs"]["exchanges"]
    tool_counts = [len(request["body"].get("tools") or ()) for request in script.requests]
    assert [(row["step"], row["host_count"], row["wire_count"]) for row in catalogs] == [
        (step, count, count) for step, count in enumerate(tool_counts)
    ]


@pytest.mark.parametrize(("boundary", "room"), [
    (None, True), ("saved", True), ("settled", True), (None, False),
], ids=["live", "provider-save", "journal-save", "reserved-check-boundary"])
def test_required_check_recovers_a_cutoff_tool_proposal(tmp_path, monkeypatch, boundary, room):
    pytest.importorskip("openrouter")
    from inspect import signature

    from llmcore import LLMCore
    if "accept_truncated_tool_stream" not in signature(LLMCore.chat).parameters:
        pytest.skip("Requires llmcore native stream cutoff handling")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", lambda body, answer: stream_response(
        body, answer, fault="truncated-tool" if isinstance(answer, tuple) and answer[0] == "cutoff" else None,
        repeat_finish=True,
    ))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    source = workspace / "quote.py"
    verify = workspace / "verify_cutoff.py"
    verify.write_text(
        "from pathlib import Path\n"
        "text = Path('quote.py').read_text()\n"
        "with Path('verifications').open('a') as out: out.write('check\\n')\n"
        f"if {replacement.NEW!r} not in text:\n"
        "    print('The quote still needs a correction')\n"
        "    raise SystemExit(7)\n"
        "print('Verified the small edit')\n",
        encoding="utf-8",
    )
    command = shlex.join([sys.executable, "-B", verify.name])

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests) - 1
            if step == 0:
                return "failed-check", "run_command", {"command": command}
            assert "The quote still needs a correction" in json.dumps(
                replacement.native_feedback(body["messages"], "failed-check"),
            )
            if step == 1:
                return "cutoff", "patch_file", {
                    "path": "quote.py", "old_string": replacement.OLD, "new_string": "discard this edit",
                }
            assert not replacement.native_feedback(body["messages"], "cutoff")
            assert "discard this edit" not in json.dumps(body["messages"])
            if not room:
                assert step == 2 and not body.get("tools")
                return "The verifier failed and the edit remains incomplete."
            if step == 2:
                assert any("Wairu discarded it" in (row.get("content") or "") for row in body["messages"])
                assert "patch_file" in {tool["function"]["name"] for tool in body["tools"]}
                return "small-edit", "patch_file", {
                    "path": "quote.py", "old_string": replacement.OLD, "new_string": replacement.NEW,
                }
            if step == 3:
                assert replacement.native_feedback(body["messages"], "small-edit")
                return "passed-check", "run_command", {"command": command}
            assert step == 4 and "Verified the small edit" in json.dumps(
                replacement.native_feedback(body["messages"], "passed-check"),
            )
            return "The correction passed the verifier."

    program = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def interrupt(self, kind, key, **body):
    cutoff = kind == 'attempt.settled' and body.get('retry_truncated_tool_stream')
    if cutoff and os.environ['CUTOFF_BOUNDARY'] == 'saved':
        os._exit(73)
    await add(self, kind, key, **body)
    if cutoff:
        os._exit(73)
CodingReceipts.add = interrupt
main()
"""
    with replacement.serve(script := Script()) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nmax_output_tokens=8192\n",
        ))
        base = ["--config", str(profile), "--model", f"openrouter:{MODEL}", "--engine", "lite",
                "--allowed-tools", "patch_file,run_command", "--tool-scope", "patch_file,run_command",
                "--output-format", "jsonl"]
        launch = [*base, "--require-check", command, "--reserve-check-round", "--max-tool-rounds",
                  "6" if room else "3", "--pin-task", "-p", "Correct the quote and verify the edit."]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def cli(argv, expected):
            result = subprocess.run(argv, cwd=workspace, env=env, text=True, capture_output=True, timeout=55)
            assert result.returncode == expected, (result.stdout[-1500:], result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        if boundary:
            env["CUTOFF_BOUNDARY"] = boundary
            cli([sys.executable, "-B", "-c", program, *launch], 73)
            [turn] = journal.streams(str(workspace), "coding")
            assert len(script.requests) == 2 and source.read_text() == replacement.ORIGINAL
            assert (workspace / "verifications").read_text() == "check\n"
            profile.write_text(profile.read_text().replace(
                "[wairu.protocol]\n", "[wairu.protocol]\nretry_truncated_tool_proposal=false\n",
            ))
            frames = cli([str(entry), *base, "--resume-turn", turn["id"]], 0)
        else:
            frames = cli([str(entry), *launch], 0 if room else 8)
        [cutoff] = [row for row in frames if row["type"] == "model.settled" and row.get("truncated_tool_stream")]
        assert cutoff["step"] == 1 and bool(cutoff.get("retry_truncated_tool_stream")) is room
        assert not any(row.get("call_id") == "cutoff" for row in frames)
        final = frames[-1]["result"]
        assert bool(final.get("truncated_tool_stream")) is not room
        assert final["required_check"]["status"] == ("passed" if room else "failed")
    assert len(script.requests) == (5 if room else 3) and not script.failures
    assert source.read_text() == (replacement.EXPECTED if room else replacement.ORIGINAL)
    assert (workspace / "verifications").read_text() == "check\n" * (2 if room else 1)


@pytest.mark.parametrize("fault,check_exit", [
    ("valid", 7), ("rejected", 7), ("missing-terminal", 7), ("rejected", 0),
])
def test_tools_disabled_stream_rejection_keeps_the_required_check(tmp_path, monkeypatch, fault, check_exit):
    pytest.importorskip("openrouter")
    from inspect import signature

    from llmcore import LLMCore
    from wairu.sessions.tool_dispatch import _TOOLS_DISABLED_REJECTION_DIAGNOSTIC

    if fault != "valid" and "accept_tools_disabled_stream_rejection" not in signature(LLMCore.chat).parameters:
        pytest.skip("Requires llmcore tools-disabled stream rejection receipts")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    unsolicited = ("unsolicited-call", "edit_file", {
        "path": "quote.py", "old_string": "ready = True", "new_string": "ready = False",
    })

    def completion(body, answer):
        summary = not body.get("tools")
        if summary and fault != "valid":
            return stream_response(body, unsolicited, fault=None if fault == "rejected" else "missing-terminal",
                                   repeat_finish=True)
        return stream_response(body, answer, fault=None, repeat_finish=True)

    monkeypatch.setattr(replacement, "completion", completion)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    marker = workspace / "verifier-ran"
    command = f"exec {shlex.quote(sys.executable)} -B -c " + shlex.quote(
        "from pathlib import Path; Path('verifier-ran').open('a').write('once\\n'); "
        f"print({('the verifier found a mismatch' if check_exit else 'the verifier passed')!r}); "
        f"raise SystemExit({check_exit})",
    )

    class Script:
        lock = Lock()
        requests = []
        failures = []

        def answer(self, body):
            assert body["max_tokens"] == 8192
            if len(self.requests) == 1:
                return "inspect-quote", "read_file_lines", {"path": "quote.py"}
            if len(self.requests) == 2:
                [verifier] = body["tools"]
                assert verifier["function"]["name"] == "run_command"
                assert verifier["function"]["parameters"]["properties"]["command"]["enum"] == [command]
                return "required-verifier", "run_command", {"command": command}
            assert len(self.requests) == 3 and not body.get("tools")
            if fault == "valid":
                return "The required check found a mismatch and exited with code 7." if check_exit \
                    else "The required check passed."
            return unsolicited

    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        env["XDG_DATA_HOME"] = str(tmp_path / "data")
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nmax_output_tokens=8192\n",
        ))
        options = ["--model", f"openrouter:{MODEL}", "--engine", "lite", "--allowed-tools", "run_command",
                   "--max-tool-rounds", "2", "--output-format", "jsonl", "--require-check", command,
                   "--reserve-check-round", "--pin-task", "-p", "Inspect and verify the checkout."]
        result = subprocess.run(
            [str(entry), "--config", str(profile), *options],
            cwd=workspace, env=env, text=True, capture_output=True, timeout=35,
        )
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        if fault == "missing-terminal":
            assert result.returncode == 1, (result.stderr, script.failures)
            assert "provider_outcome_unknown" in result.stdout
        else:
            if check_exit:
                assert result.returncode == 9, (result.stderr, script.failures)
                final = frames[-1]["result"]
                assert final["response"] == (
                    "The required check found a mismatch and exited with code 7." if fault == "valid"
                    else _TOOLS_DISABLED_REJECTION_DIAGNOSTIC
                )
                assert final["required_check"]["status"] == "failed" and final["required_check"]["exit_code"] == 7
            else:
                # A passed required check keeps the durable tool rejection
                # exit (7) with its passed check still present.
                assert result.returncode == 7, (result.stderr, script.failures)
                final = frames[-1]["result"]
                assert final["response"] == _TOOLS_DISABLED_REJECTION_DIAGNOSTIC
                assert final["required_check"]["status"] == "passed"
                assert final["tool_stop"] == "invalid_tool_proposal"
            assert not any(frame["type"] == "tool.proposed" and frame["step"] == 2 for frame in frames)
            assert "ready = False" not in json.dumps(frames)
            # A normal resume of the closed result replays the same
            # verification record without sending more model requests.
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [closed_turn] = journal.streams(str(workspace), "coding")
            resumed = subprocess.run(
                [str(entry), "--config", str(profile), "--output-format", "jsonl",
                 "--resume-turn", closed_turn["id"]],
                cwd=workspace, env=env, text=True, capture_output=True, timeout=35,
            )
            assert resumed.returncode == (9 if check_exit else 7), (resumed.stderr, script.failures)
            replay = [json.loads(line) for line in resumed.stdout.splitlines()]
            assert replay[-1]["result"]["required_check"] == final["required_check"]
            assert replay[-1]["result"]["response"] == final["response"]
    assert len(script.requests) == 3 and not script.failures
    assert marker.read_text() == "once\n"
    assert (workspace / "quote.py").read_text() == replacement.ORIGINAL


@pytest.mark.parametrize("mode", ["live", "reopen", "older-host"])
def test_recorded_edit_feedback_shows_the_removed_line_before_verification(tmp_path, monkeypatch, mode):
    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", lambda body, answer: stream_response(body, answer, fault=None))

    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    target = workspace / "board.py"
    untouched = "# Fixture context outside the replacement"
    target.write_text(f"{untouched}\nready = True\nmaterials = 'old'\n")
    verify = shlex.quote(sys.executable) + " -B -c " + shlex.quote(
        "from board import ready, materials; assert ready and materials == 'new'",
    )

    class Script:
        lock = Lock()
        requests = []
        failures = []

        def answer(self, body):
            messages = body["messages"]
            if len(self.requests) == 1:
                return "new-materials", "edit_file", {"path": "board.py", "edits": [
                    {"old": "ready = True\nmaterials = 'old'", "new": "materials = 'new'"},
                ]}
            if len(self.requests) == 2:
                feedback = replacement.native_feedback(messages, "new-materials")
                payload = json.loads(feedback[-1][1])
                assert untouched not in feedback[-1][1]
                if mode == "older-host":
                    assert "replacement_diff" not in payload
                else:
                    assert payload["replacement_diff"] == {"omitted_replacements": 0, "excerpts": [{
                        "replacement": 1, "diff": "@@ -1,2 +1 @@\n-ready = True\n-materials = 'old'\n+materials = 'new'",
                    }]}
                if mode != "live":
                    assert payload["recovery"] == "post_image_observed"
                return "restore-ready", "patch_file", {"path": "board.py", "old_string": "materials = 'new'",
                                                       "new_string": "ready = True\nmaterials = 'new'"}
            if len(self.requests) == 3:
                restored = json.loads(replacement.native_feedback(messages, "restore-ready")[-1][1])
                assert ("replacement_diff" in restored) is (mode != "older-host")
                return "verify", "run_command", {"command": verify}
            assert len(self.requests) == 4
            assert "Exit code: 0" in replacement.native_feedback(messages, "verify")[-1][1]
            return "Verified both changes."

    cut_after_write = """
import os, runpy, sys
from wairu.sessions import tool_dispatch
from wairu.sessions.coding_receipts import CodingReceipts

if OLDER_HOST:
    digest = tool_dispatch.contract_digest
    def old_digest(value):
        if isinstance(value, dict) and 'literal_edit_feedback' in value:
            value = {k: v for k, v in value.items() if k != 'literal_edit_feedback'}
        return digest(value)
    tool_dispatch.contract_digest = old_digest

add_call = CodingReceipts.add_call
async def cut(self, kind, step, call, **kwargs):
    if kind == 'tool.result' and call == 'new-materials':
        os._exit(79)
    return await add_call(self, kind, step, call, **kwargs)
CodingReceipts.add_call = cut
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        arguments = ["--config", str(profile), "--engine", "lite", "--output-format", "jsonl",
                     "--allowed-tools", "edit_file,patch_file,run_command"]
        first = [*arguments, "--model", f"openrouter:{MODEL}", "--pin-task", "--require-check", verify, "-p",
                 "Update the board materials while keeping the renderer ready, then run the verifier."]

        def invoke(command, expected):
            result = subprocess.run(command, cwd=workspace, env=env, capture_output=True, text=True, timeout=35)
            assert result.returncode == expected, (result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        if mode == "live":
            frames = invoke([str(entry), *first], 0)
        else:
            invoke([sys.executable, "-B", "-c", cut_after_write.replace("OLDER_HOST", repr(mode == "older-host")),
                    str(entry), *first], 79)
            assert target.read_text() == f"{untouched}\nmaterials = 'new'\n"
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [turn] = journal.streams(str(workspace), "coding")
            frames = invoke([str(entry), *arguments, "--resume-turn", turn["id"]], 0)
    assert not script.failures and len(script.requests) == 4
    assert frames[-1]["result"]["required_check"]["status"] == "passed"
    assert target.read_text() == f"{untouched}\nready = True\nmaterials = 'new'\n"


def test_native_openrouter_trace_keeps_the_response_prefix_after_process_loss(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer
    from llmcore.routing.context_manifest import AttemptContextPolicy

    answer = "Receiving the first fragment."
    reasoning = "Private fixture reasoning."
    tool_arguments = '{"path":"private-fixture-path"}'
    activity_supported = hasattr(AttemptContextPolicy, "stream_activity_observer")
    frame = {"id": "gen-held", "object": "chat.completion.chunk", "created": 1, "model": MODEL, "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": answer}, "finish_reason": None},
    ]}

    def delta_frame(delta):
        return f"data: {json.dumps({**frame, 'choices': [{**frame['choices'][0], 'delta': delta}]})}\n\n".encode()

    reasoning_prefix = b""
    if activity_supported:
        reasoning_prefix = delta_frame({
            "role": "assistant", "reasoning": reasoning, "reasoning_details": [reasoning_detail("held")],
        })
    text_prefix = f"data: {json.dumps(frame)}\n\n".encode()
    prefix = reasoning_prefix + text_prefix
    heartbeat = b": provider still working " + b"." * 1_000 + b"\n\n"
    if activity_supported:
        heartbeat += delta_frame({"tool_calls": [{"index": 0, "id": "held-call", "type": "function",
                                                   "function": {"name": "read_file", "arguments": tool_arguments}}]})
    send_text = Event()
    send_more = Event()
    release = Event()
    requests = []

    class HeldResponse(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, len(body), json.loads(body).get("stream")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(prefix) + len(heartbeat) + len(b"data: [DONE]\n\n")))
            self.end_headers()
            if reasoning_prefix:
                self.wfile.write(reasoning_prefix)
                self.wfile.flush()
                assert send_text.wait(30)
            self.wfile.write(text_prefix)
            self.wfile.flush()
            if send_more.wait(30):
                self.wfile.write(heartbeat)
                self.wfile.flush()
            release.wait(30)

    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    captures = tmp_path / "traces"
    captures.mkdir()
    with ThreadingHTTPServer(("127.0.0.1", 0), HeldResponse) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            monkeypatch.setattr(replacement, "MODEL", MODEL)
            env, profile = configure(tmp_path, f"http://127.0.0.1:{server.server_port}", "openrouter", "native")
            launch = [str(entry), "--config", str(profile), "run", "--session", "owner",
                      "--provider", "openrouter", "--model", MODEL, "--trace-dir", str(captures),
                      "--trace-context", "--trace-http-bodies", "1"]
            with monkeypatch.context() as workspace_environment, Peer(
                launch, env, workspace, 60, tmp_path / "held.log",
            ) as peer:
                workspace_environment.chdir(workspace)
                workspace_environment.setenv("HOME", env["HOME"])
                workspace_environment.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                peer.terminal(b"Enter sends")
                peer.send(replacement.PROMPT.encode() + b"\r")
                if activity_supported:
                    peer.terminal(b"Receiving reasoning")
                    send_text.set()
                peer.terminal(answer.encode())
                [capture] = captures.glob("*.jsonl")
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                [turn] = journal.streams(str(workspace), "coding")

                def wait_for_prefix(size):
                    from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in

                    deadline = time.monotonic() + 5
                    while True:
                        with journal.transaction() as db:
                            matches = [
                                transfer for result in provider_outcomes_for_turn_in(db, turn["id"]).values()
                                for route in result["routes"] for transfer in route.get("http_transfers", ())
                                if transfer.get("response_bytes") == size
                            ]
                        if matches:
                            return matches[0]
                        assert peer.process.poll() is None and time.monotonic() < deadline
                        time.sleep(.02)

                first = wait_for_prefix(len(prefix))
                peer.terminal(f"{len(prefix):,} B".encode())
                peer.send(b"/status\r")
                peer.terminal(b"Model request")
                peer.terminal(b"stream consumption started")
                peer.terminal(b"Dispatch timing")
                peer.terminal(b"dispatch to adapter")
                peer.terminal(b"First visible text")
                # Wrapped timing rows can push the remaining details below the inline viewport.
                peer.send(b"\t" + b"\x1b[B" * 5)
                peer.terminal(b"Prepared input")
                peer.terminal(b"tool declarations")
                peer.send(b"\x1b[B" * 4)
                peer.terminal(b"HTTP transfer")
                if activity_supported:
                    peer.terminal(b"2 chunks")
                peer.send(b"\x1b[B" * 4)
                peer.terminal(b"Estimated context tokens")
                # The terminal update can reuse the existing "Prepared " prefix.
                peer.terminal(b"message sources")
                send_more.set()
                latest = wait_for_prefix(len(prefix) + len(heartbeat))
                peer.terminal(f"{len(prefix) + len(heartbeat):,} B".encode())
                assert latest["response_mode"] == "raw_stream"
                assert first["request_bytes"] == latest["request_bytes"] == requests[0][1]
                assert first["response_fragments"] < latest["response_fragments"]
                assert latest["body_sample_after_request_ns"] == first["body_sample_after_request_ns"]
                assert 0 <= latest["headers_after_request_ns"] <= latest["body_sample_after_request_ns"]
                live_watch = subprocess.run(
                    [str(entry), "turn", "watch", turn["id"], "--once", "--json"], cwd=workspace, env=env,
                    text=True, capture_output=True, check=True, timeout=15,
                )
                [reading] = [row for line in live_watch.stdout.splitlines()
                             if (row := json.loads(line))["type"] == "watch.model"]
                assert reading["coordinator_active"] and reading["http_transfer"] == latest
                assert reading["prepared_context"]["messages"] >= 2
                assert reading["prepared_context"]["tools"] > 0
                if activity_supported:
                    assert reading["stream_activity"] == {
                        "chunks": 3, "reasoning_chunks": 1, "text_chunks": 1, "tool_call_chunks": 1,
                        "usage_chunks": 0, "latest_payload": "tool_call",
                    }
                    assert reasoning not in live_watch.stdout and "private-fixture-path" not in live_watch.stdout
                packing = reading["context_packing"]
                assert packing["estimated_budget"]["tool_schema_tokens"] > 0
                assert sum(packing["preparation"]["source_counts"].values()) == reading["prepared_context"]["messages"]
                deadline = time.monotonic() + 5
                while True:
                    trace = inspect_trace(capture)
                    if trace["provider_attempts"]:
                        exchanges = inspect_http(trace, "1")["exchanges"]
                        if (exchanges and exchanges[0]["samples"]
                                and inspect_http_body(capture, "1", 1, "request")["state"] == "complete"):
                            break
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.01)
                observed = tmp_path / "trace-live.jsonl"
                command = [str(entry), "--config", str(profile), "trace", "follow", str(capture)]
                with observed.open("wb") as output, subprocess.Popen(
                    command, cwd=workspace, env=env, stdout=output, stderr=subprocess.PIPE,
                ) as follower:
                    try:
                        deadline = time.monotonic() + 15
                        while '"state": "following"' not in observed.read_text():
                            assert follower.poll() is None and time.monotonic() < deadline
                            time.sleep(.025)
                        live = [json.loads(line) for line in observed.read_text().splitlines()]
                        [prepared] = [row for row in live if row.get("phase") == "adapter_entered"]
                        [headers] = [row for row in live if row.get("http_phase") == "headers"]
                        assert prepared["context"]["messages"]["total"] >= 2
                        assert headers["status_code"] == 200 and headers["provider_attempt"] == prepared["provider_attempt"]
                        peer.kill()
                        assert follower.wait(timeout=10) == 0, follower.stderr.read()
                    finally:
                        if follower.poll() is None:
                            follower.kill()
        finally:
            send_text.set()
            release.set()
            server.shutdown()
            thread.join()

    [capture] = captures.glob("*.jsonl")
    frames = [json.loads(line) for line in observed.read_text().splitlines()]
    assert frames[-1]["type"] == "trace.state" and frames[-1]["state"] == "interrupted"
    assert frames[-1]["through_trace_seq"] == max(row.get("trace_seq", 0) for row in frames)
    assert all(row["schema"] == "wairu.trace.follow.v1" for row in frames)
    assert all(private not in observed.read_text() for private in (replacement.KEY, replacement.PROMPT, answer))
    assert not any({"fingerprint", "context_manifest"} & row.keys() for row in frames)
    report = inspect_trace(capture)
    assert not report["closed"]
    [exchange] = inspect_http(report, "1")["exchanges"]
    assert requests == [("/v1/chat/completions", exchange["request"]["byte_count"], True)]
    assert exchange["response"]["status_code"] == 200
    assert exchange["response"]["state"] == "unconfirmed"
    assert exchange["response"]["byte_count"] == len(prefix) + len(heartbeat)
    assert "fingerprint" not in exchange["response"]

    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    [turn] = journal.streams(str(workspace), "coding")
    watch = subprocess.run(
        [str(entry), "turn", "watch", turn["id"], "--capture", str(capture), "--once", "--json"],
        cwd=workspace, env=env, text=True, capture_output=True, check=True, timeout=25,
    )
    watched = [json.loads(line) for line in watch.stdout.splitlines()]
    [request] = [row for row in watched if row["type"] == "watch.model"]
    [prepared] = [row for row in watched if row.get("trace", {}).get("phase") == "adapter_entered"]
    [headers] = [row for row in watched if row.get("trace", {}).get("http_phase") == "headers"]
    assert request["attempt_at"] == prepared["attempt_at"] == headers["attempt_at"]
    assert request["provider_outcome"] == "unconfirmed" and headers["trace"]["status_code"] == 200
    assert request["http_outcome"] == "unconfirmed" and request["http_transfer"] == latest
    assert request["dispatch_timing"] == reading["dispatch_timing"]
    assert request["context_packing"] == reading["context_packing"]
    if activity_supported:
        assert request["stream_activity"] == reading["stream_activity"]
    assert not request["coordinator_active"]
    assert watched[-1]["type"] == "watch.trace_state" and watched[-1]["state"] == "interrupted"
    assert all(private not in watch.stdout for private in (replacement.KEY, replacement.PROMPT, answer))

    with monkeypatch.context() as workspace_environment:
        workspace_environment.chdir(workspace)
        workspace_environment.setenv("HOME", env["HOME"])
        workspace_environment.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        assert inspect_http_body(capture, "1", 1, "request")["state"] == "complete"
        assert inspect_http_body(capture, "1", 1, "response")["state"] == "unsealed"


@pytest.mark.parametrize("cut", [False, True], ids=["live", "resume"])
def test_headless_steering_reaches_the_next_native_tool_exchange(tmp_path, monkeypatch, cut):
    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    entered, release = Event(), Event()
    correction = "Private fixture correction. Verify the file before finishing."
    command_id = "c" * 32
    tool, arguments = replacement.tool_steps("wairu")[0]

    class Script:
        lock = Lock()
        requests = []
        failures = []

        def answer(self, body):
            number = len(self.requests)
            if number == 1:
                def held():
                    entered.set()
                    assert release.wait(30)
                    return "inspect", tool, arguments

                return held
            if cut and number == 2:
                return "inspect", tool, arguments
            return "The original task and the correction were addressed."

    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        base = [str(entry), "--config", str(profile)]
        options = ["--engine", "lite", "--provider", "openrouter", "--model", MODEL,
                   "--allowed-tools", tool, "--output-format", "jsonl"]

        def cli(*args, input=None):
            result = subprocess.run([*base, *args], cwd=workspace, env=env, input=input,
                                    text=True, capture_output=True, timeout=25)
            assert result.returncode == 0, result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()]

        process = subprocess.Popen([*base, *options, "-p", replacement.PROMPT, "--pin-task", "--allow-steering"],
                                   cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            assert entered.wait(15) and process.poll() is None
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [turn] = journal.streams(str(workspace), "coding")
            identifier = turn["id"]
            [status] = cli("turn", "show", identifier)
            steer = ("turn", "steer", identifier, "-", "--at", str(status["through_seq"]), "--command-id", command_id)
            [queued] = cli(*steer, input=correction)
            assert queued["state"] == "queued" and queued["command_id"] == command_id
            snapshot = cli("turn", "watch", identifier, "--once", "--json")
            assert [row["commands"] for row in snapshot if row["type"] == "watch.steering"] == [[queued]]
            if cut:
                process.kill()
                process.communicate(timeout=10)
                release.set()
                [current] = cli("turn", "show", identifier)
                cli("turn", "retry-provider", identifier, "--at", str(current["through_seq"]))
                frames = cli(*options, "--resume-turn", identifier)
            else:
                release.set()
                output, error = process.communicate(timeout=20)
                assert process.returncode == 0, error
                frames = [json.loads(line) for line in output.splitlines()]
            [delivered] = cli(*steer, input=correction)
        finally:
            release.set()
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)

    assert not script.failures and len(script.requests) == (3 if cut else 2)
    assert delivered["state"] == "delivered" and delivered["step"] == 1
    assert all(correction not in json.dumps(item) for item in (*script.requests[:-1], *frames, *snapshot))
    feedback = script.requests[-1]["body"]["messages"]
    assert correction in json.dumps(feedback) and replacement.PROMPT in json.dumps(feedback)
    assert replacement.native_feedback(feedback, "inspect")[0] == ("call", tool)
    assert sum(row["type"] == "tool.settled" and row["executed"] for row in frames) == 1
    [admitted] = [row for row in frames if row["type"] == "model.started" and "steering_count" in row]
    assert admitted["steering_count"] == 1 and admitted["at"] == delivered["attempt_seq"]


def test_headless_steering_wins_the_race_with_structured_answer_publication(tmp_path, monkeypatch):
    pytest.importorskip("openrouter")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(native_buffered_completion, replacement.completion))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    ready, proceed = tmp_path / "answer-ready", tmp_path / "allow-close"
    schema = tmp_path / "answer.schema.json"
    schema.write_text(json.dumps({"type": "object", "required": ["status"], "properties": {"status": {"type": "string"}}}))
    correction = "Report corrected in the status field."

    class Script:
        lock = Lock()
        requests = []
        failures = []

        def answer(self, body):
            if len(self.requests) == 1:
                return "Status is ready."
            return json.dumps({"status": "corrected" if correction in json.dumps(body["messages"]) else "candidate"})

    # Hold the candidate immediately before the journal's publication fence.
    launch = """
import asyncio
import sys
from pathlib import Path
from wairu.cli.commands import print_cmd
from wairu.cli.main import main

ready, proceed = map(Path, sys.argv[1:3])
del sys.argv[1:3]
original = print_cmd._record_headless_result
async def hold_once(*args):
    if not ready.exists():
        ready.touch()
        async with asyncio.timeout(20):
            while not proceed.exists():
                await asyncio.sleep(.02)
    return await original(*args)
print_cmd._record_headless_result = hold_once
main()
"""
    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        argv = [sys.executable, "-B", "-c", launch, str(ready), str(proceed), "--config", str(profile),
                "--engine", "lite", "--provider", "openrouter", "--model", MODEL, "-p", "Write the status.",
                "--allow-steering", "--response-schema", str(schema), "--output-format", "jsonl"]
        with subprocess.Popen(argv, cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner:
            try:
                deadline = time.monotonic() + 15
                while not ready.exists():
                    if owner.poll() is not None:
                        pytest.fail(owner.communicate()[1])
                    assert time.monotonic() < deadline
                    time.sleep(.02)
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                [turn] = journal.streams(str(workspace), "coding")
                steering = subprocess.run(
                    [str(Path(sys.executable).with_name("wairu")), "turn", "steer", turn["id"], "-", "--at", str(turn["tail"])],
                    input=correction, cwd=workspace, env=env, text=True, capture_output=True, timeout=10,
                )
                assert steering.returncode == 0, steering.stderr
                proceed.touch()
                output, error = owner.communicate(timeout=20)
                assert owner.returncode == 0, error
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=10)
    assert len(script.requests) == 3 and not script.failures
    frames = [json.loads(line) for line in output.splitlines()]
    [result] = [row["result"] for row in frames if row["type"] == "result"]
    assert result["structured_response"] == {"status": "corrected"}
    assert result["response_validation"]["repair_attempts"] == 1
    events = list(journal.replay(str(workspace), "coding", turn["id"]))
    assert [row["kind"] for row in events].count("turn.closed") == 1
    assert events[-1]["body"]["structured_response"] == {"status": "corrected"}


@pytest.mark.parametrize("status", [200, 400, 503])
def test_native_openrouter_trace_records_buffered_http_status(tmp_path, monkeypatch, status):
    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)

    class BufferedResponse:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            if body.get("stream"):
                raise ValueError("Expected one buffered request")
            if status == 400 or (status == 503 and len(self.requests) == 1):
                return replacement.HttpFailure(status, {"code": status, "message": "Rejected fixture request"})
            return "Buffered fixture response."

    capture = tmp_path / "buffered.jsonl"
    script = BufferedResponse()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        monkeypatch.setattr(replacement, "completion", partial(native_buffered_completion, replacement.completion))
        command = [str(entry), "--config", str(profile), "--engine", "lite",
                   "--provider", "openrouter", "--model", MODEL, "--trace-file", str(capture), "--trace-http",
                   "-p", "Return a brief response."]
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=40)
    assert (result.returncode == 0) is (status != 400)
    expected = [503, 200] if status == 503 else [status]
    assert len(script.requests) == len(expected) and not script.failures
    trace = inspect_trace(capture)
    [attempt] = trace["provider_attempts"]
    assert attempt["outcome"] == ("failed" if status == 400 else "returned")
    exchanges = attempt["http"]["exchanges"]
    assert [exchange["response"]["status_code"] for exchange in exchanges] == expected
    for exchange in exchanges:
        assert exchange["request"]["endpoint"] == "chat_completions"
        assert exchange["response"]["byte_count"] > 0
        assert exchange["response"]["state"] == "eof"
    if status == 503:
        first, second = exchanges
        assert first["request"]["fingerprint"] == second["request"]["fingerprint"]
        assert first["response"]["fingerprint"] != second["response"]["fingerprint"]


async def test_openrouter_closes_the_native_http_client_it_supplies_to_the_sdk():
    pytest.importorskip("openrouter")
    from llmcore.providers.openrouter_provider import OpenRouterProvider

    provider = OpenRouterProvider({"api_key": replacement.KEY, "backend": "sdk"})
    client = provider._openrouter_http
    try:
        assert client is not None and not client.is_closed
    finally:
        await provider.close()
    assert client.is_closed


@pytest.mark.parametrize("usage_total", [25, None, 41], ids=["reported", "absent", "inconsistent"])
async def test_ordinary_stream_usage_uses_complete_provider_totals(tmp_path, monkeypatch, usage_total):
    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.tool_dispatch import ToolDispatcher

    class PlainReply:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            if body.get("stream") is not True:
                raise ValueError("Expected a plain stream")
            return "Plain streamed fixture reply."

    script = PlainReply()
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None, usage_total=usage_total))
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "httpx")
        monkeypatch.setenv("HOME", env["HOME"])
        monkeypatch.setenv("OPENROUTER_API_KEY", env["OPENROUTER_API_KEY"])
        monkeypatch.chdir(tmp_path)
        backend = await _create_llmcore(profile, "openrouter", MODEL)
        recount = AsyncMock(return_value=17)
        monkeypatch.setattr(backend, "_count_completion_tokens", recount)
        try:
            dispatcher = ToolDispatcher(backend, "plain-usage", provider="openrouter", model=MODEL,
                                        on_token=lambda _: None, continuation_instruction="")
            reply = await dispatcher.run_turn("Reply from the fixture.", "Provide a short reply.")
            assert reply.response_text == "Plain streamed fixture reply."
            metadata = (await backend.get_session("plain-usage")).messages[-1].metadata
            if usage_total == 25:
                recount.assert_not_awaited()
                assert metadata["token_usage_source"] == "provider"
                assert metadata["llmcore_provider_usage"]["reasoning_tokens"] == 2
                assert dispatcher.usage_tally.input_tokens == metadata["prompt_tokens"] == 20
                assert dispatcher.usage_tally.output_tokens == metadata["completion_tokens"] == 5
            else:
                recount.assert_awaited_once()
                assert "llmcore_provider_usage" not in metadata
                assert dispatcher.usage_tally.output_tokens == metadata["completion_tokens"] == 17
        finally:
            await backend.close()
    assert len(script.requests) == 1 and not script.failures


@pytest.mark.parametrize(("default_currency", "extra", "expected"), [
    ("USD", {"cost": 0}, {"reported_cost_usd": 0}),
    ("USD", {"cost": 0.125, "currency": "EUR"}, {}),
    (None, {"cost": 0.125}, {}),
    (None, {"cost": 0.125, "currency": "USD"}, {"reported_cost_usd": 0.125}),
    ("USD", {"cost": -1, "reasoning_tokens": 3}, {"reasoning_tokens": 3}),
    ("USD", {"cost": float("inf"), "reasoning_tokens": True}, {}),
    ("USD", {"completion_tokens_details": {"reasoning_tokens": 9}}, {}),
    (None, {"completion_tokens_details": {"reasoning_tokens": 0}}, {"reasoning_tokens": 0}),
])
def test_usage_observation_preserves_only_documented_cost_and_reasoning(default_currency, extra, expected):
    from llmcore.sessions.usage_observation import observed_provider_usage

    counters = {"prompt_tokens": 4, "completion_tokens": 5}
    result = observed_provider_usage({"usage": {**counters, **extra}}, "gateway",
                                     default_currency=default_currency)
    assert result == {"version": 1, **counters, **expected}


def test_responses_usage_distinguishes_missing_reasoning_count_from_zero():
    from llmcore.providers.openai_responses import normalize_usage
    from llmcore.sessions.usage_observation import observed_provider_usage

    raw = {"input_tokens": 4, "output_tokens": 5}
    missing = observed_provider_usage({"usage": normalize_usage(raw)}, "openai")
    assert "reasoning_tokens" not in missing
    measured = normalize_usage({**raw, "output_tokens_details": {"reasoning_tokens": 0}})
    assert observed_provider_usage({"usage": measured}, "openai")["reasoning_tokens"] == 0
