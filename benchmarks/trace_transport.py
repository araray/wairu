"""Compare sustained Lite stream latency and retention on a local OpenRouter fixture."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODES = ("disabled", "metadata", "context", "bodies")
MODEL = "openai/gpt-4.1-mini"
KEY = "local-trace-benchmark"
PROMPT = "Return the trace benchmark stream."
TOOL_PROMPT = "Read the local fixture before returning the trace benchmark stream."
TOOL_CONTINUATION = "Use the returned fixture text to finish the response."
TOOL_NAME = "read_fixture"
TOOL_ID = "benchmark-read"
TOOL_OUTPUT = "Local fixture read verified.\n" + "fixture data " * 320
CHUNKS = 64
TEXT = "abcdefgh" * 512
FRAME_PAUSE = 0.002
RETENTION_MINUTES = 15


def stream_frames():
    envelope = {"id": "gen-benchmark", "object": "chat.completion.chunk", "model": MODEL, "created": 1}

    def frame(delta, finish=None, **extra):
        data = {**envelope, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
        return f"data: {json.dumps(data, separators=(',', ':'))}\n\n".encode()

    content = frame({"content": TEXT})
    terminal = frame({}, "stop", usage={"prompt_tokens": 12, "completion_tokens": 32768, "total_tokens": 32780})
    return [content * 8] * (CHUNKS // 8) + [terminal + b"data: [DONE]\n\n"]


def tool_replies():
    message = {"role": "assistant", "content": None, "tool_calls": [{
        "id": TOOL_ID, "type": "function", "function": {"name": TOOL_NAME, "arguments": "{}"},
    }]}
    answer = {"role": "assistant", "content": TEXT * CHUNKS}
    return {
        stage: json.dumps({
            "id": "gen-benchmark", "object": "chat.completion", "model": MODEL, "created": 1,
            "choices": [{"index": 0, "message": row, "finish_reason": reason}],
            "usage": {"prompt_tokens": 12, "completion_tokens": count, "total_tokens": 12 + count},
        }, separators=(",", ":")).encode()
        for stage, row, reason, count in (("proposal", message, "tool_calls", 8), ("feedback", answer, "stop", 32768))
    }


class FixtureServer(ThreadingHTTPServer):
    request_queue_size = 64

    def __init__(self):
        self.frames = stream_frames()
        self.tool_bodies = tool_replies()
        self.response_bytes = sum(map(len, self.frames))
        self.requests = []
        self.model_requests = 0
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), StreamHandler)


class StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path != "/v1/models" or self.headers.get("Authorization") != f"Bearer {KEY}":
            self.send_error(400)
            return
        with self.server.lock:
            self.server.model_requests += 1
        body = json.dumps({"data": [{"id": MODEL, "object": "model", "created": 1, "owned_by": "fixture"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != f"Bearer {KEY}":
            self.send_error(400)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        request = json.loads(body)
        stage = request_stage(request)
        if request.get("model") != MODEL or stage is None or (request.get("stream") is True) != (stage == "plain"):
            self.send_error(400)
            return
        with self.server.lock:
            self.server.requests.append((stage, len(body), hashlib.sha256(body).digest()))
        if stage != "plain":
            body = self.server.tool_bodies[stage]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        frames = self.server.frames
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(sum(map(len, frames))))
        self.end_headers()
        for index, frame in enumerate(frames, 1):
            self.wfile.write(frame)
            self.wfile.flush()
            if index < len(frames):
                time.sleep(FRAME_PAUSE)


def request_stage(request):
    messages = request["messages"]
    users = [message["content"] for message in messages if message["role"] == "user"]
    if users == [PROMPT]:
        return "plain"
    if users not in ([TOOL_PROMPT], [TOOL_PROMPT, TOOL_CONTINUATION]):
        return None
    calls = [call for message in messages if message["role"] == "assistant" for call in message.get("tool_calls") or ()]
    results = [message for message in messages if message["role"] == "tool"]
    if users == [TOOL_PROMPT] and not calls and not results:
        return "proposal"
    if users == [TOOL_PROMPT, TOOL_CONTINUATION] and len(calls) == len(results) == 1:
        call, result = calls[0], results[0]
        if (call.get("id") == result.get("tool_call_id") == TOOL_ID
                and call.get("function") == {"name": TOOL_NAME, "arguments": "{}"}
                and result.get("content") == TOOL_OUTPUT):
            return "feedback"
    return None


def latency(samples):
    ordered = sorted(samples)
    return {
        "median_ms": round(statistics.median(ordered) / 1_000_000, 3),
        "p95_ms": round(ordered[math.ceil(len(ordered) * 0.95) - 1] / 1_000_000, 3),
    }


@dataclass(frozen=True)
class Capture:
    run: str
    trace_bytes: int
    missing_file_events: int
    missing_http_observations: int
    incomplete_trace: bool
    incomplete_bodies: Counter
    missing_context_manifests: int


def read_capture(path, mode, responses):
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_bodies import inspect_http_body

    report = inspect_trace(path, include_context=mode in ("context", "bodies"))
    attempts = report.get("provider_attempts", ())
    missing_events = report["missing_events"]
    complete = report["closed"] and report["exit_code"] == 0 and not missing_events
    complete &= len(attempts) == len(responses)
    missing_http = missing_context = 0
    incomplete_bodies = Counter()
    for index, (stage, expected_response) in enumerate(responses):
        attempt = attempts[index] if index < len(attempts) else {}
        http = attempt.get("http", {})
        exchanges = http.get("exchanges", ())
        exchange = exchanges[0] if len(exchanges) == 1 else {}
        request, response = exchange.get("request", {}), exchange.get("response", {})
        lost = http.get("missing_observations", 0)
        missing_http += lost
        if mode in ("context", "bodies") and "context_manifest" not in attempt:
            missing_context += 1
        complete &= (
            not lost and http.get("status") == "observed" and attempt.get("finished") is True
            and request.get("state") == "buffered"
            and response.get("status_code") == 200 and response.get("state") in ("eof", "closed")
            and response.get("byte_count") == expected_response
        )
        if mode == "bodies":
            if exchange:
                for direction, expected in (("request", request.get("byte_count")), ("response", expected_response)):
                    receipt = inspect_http_body(path, str(index + 1), 1, direction)
                    status = receipt["state"]
                    if status != "complete":
                        incomplete_bodies[f"{stage}.{direction}.{status}"] += 1
                    elif type(expected) is not int or receipt.get("retained") != expected or receipt.get("observed") != expected:
                        incomplete_bodies[f"{stage}.{direction}.size_mismatch"] += 1
            else:
                incomplete_bodies[f"{stage}.both.exchange_unobserved"] += 2
    return Capture(report["run"], path.stat().st_size, missing_events, missing_http, not complete,
                   incomplete_bodies, missing_context)


async def run_client(workspace, port, mode, turns, concurrency, workload, seal_delay_ms):
    from llmcore.api import LLMCore

    from wairu.plugins.base import ToolDefinition
    from wairu.sessions import trace_bodies
    from wairu.sessions.journal import default_journal
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.sessions.trace import TraceRecorder

    config = {
        "llmcore": {"default_provider": "openrouter", "default_model": MODEL},
        "providers": {"openrouter": {"api_key": KEY, "base_url": f"http://127.0.0.1:{port}/v1",
                                     "default_model": MODEL, "transport": "httpx", "max_retries": 0}},
        "storage": {"vector": {"type": ""}, "session": {"type": "json", "path": str(workspace / "sessions")}},
        "embedding": {"enabled": False},
    }
    expected = TEXT * CHUNKS
    captures = workspace / "captures"
    captures.mkdir()
    fixture = workspace / "fixture.txt"
    fixture.write_text(TOOL_OUTPUT)

    async def read_fixture():
        return await asyncio.to_thread(fixture.read_text)

    tool = ToolDefinition(TOOL_NAME, "Read the local fixture text.", {"type": "object", "properties": {}}, read_fixture)
    if mode == "bodies" and seal_delay_ms:
        publish = trace_bodies._publish

        def delayed_publish(*args, **kwargs):
            time.sleep(seal_delay_ms / 1000)
            return publish(*args, **kwargs)

        trace_bodies._publish = delayed_publish

    backend = await LLMCore.create(config_overrides=config, env_prefix=None)

    async def one_turn(turn_id, uses_tool):
        path = captures / f"{turn_id}.jsonl"
        started = time.perf_counter_ns()
        recorder = None
        if mode != "disabled":
            recorder = TraceRecorder(
                path, provider_attempts=True, trace_http=True, trace_context=mode in ("context", "bodies"),
                trace_http_bodies=RETENTION_MINUTES if mode == "bodies" else None,
                body_workspace=workspace,
            )
        exit_code = 1
        first = None

        def visible(token):
            nonlocal first
            if first is None and token:
                first = time.perf_counter_ns() - started

        try:
            dispatcher = ToolDispatcher(
                backend, turn_id, provider="openrouter", model=MODEL, recorder=recorder,
                on_token=visible, continuation_instruction=TOOL_CONTINUATION if uses_tool else "",
                tools=[tool] if uses_tool else [],
            )
            result = await dispatcher.run_turn(TOOL_PROMPT if uses_tool else PROMPT, "You are the trace benchmark fixture.")
            reply = time.perf_counter_ns() - started
            calls = [(row["tool_name"], row.get("result")) for row in result.tools_executed]
            if (result.response_text != expected or result.pending_approvals or (not uses_tool and first is None)
                    or calls != ([(TOOL_NAME, TOOL_OUTPUT)] if uses_tool else [])):
                raise ValueError("The fixture delivered a different Lite reply")
            exit_code = 0
        finally:
            if recorder is not None:
                await recorder.aclose(exit_code)
        return first, reply, time.perf_counter_ns() - started, path, uses_tool

    async def wave(prefix, count):
        work = iter(range(count))

        async def lane():
            return [await one_turn(f"{prefix}-{index}", workload == "mixed" and index % 2 == 0) for index in work]

        batches = await asyncio.gather(*(lane() for _ in range(concurrency)))
        return [sample for batch in batches for sample in batch]

    try:
        await wave("warmup", concurrency)
        started = time.perf_counter()
        samples = await wave("turn", turns)
        elapsed = time.perf_counter() - started
    finally:
        await backend.close()

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    response_bytes = sum(map(len, stream_frames()))
    tool_sizes = tuple((stage, len(body)) for stage, body in tool_replies().items())
    traces = [read_capture(path, mode, tool_sizes if uses_tool else (("plain", response_bytes),))
              for _, _, _, path, uses_tool in samples if mode != "disabled"]
    retained = default_journal().path.parent / "trace-http-bodies"
    measured_runs = {capture.run for capture in traces}
    bodies = sum(
        path.stat().st_size for path in retained.glob("*/*/*")
        if path.parent.name in measured_runs and path.name != "lease"
    )
    incomplete = sum((capture.incomplete_bodies for capture in traces), Counter())
    metrics = {
        "first_stream_text": latency(firsts) if (firsts := [first for first, *_ in samples if first is not None]) else None,
        "reply": latency([reply for _, reply, *_ in samples]),
        "closed_turn": latency([total for _, _, total, _, _ in samples]),
        "turns_per_second": round(turns / elapsed, 2),
        "peak_client_rss_kib": rss if sys.platform != "darwin" else rss // 1024,
        "trace_bytes_per_turn": round(sum(capture.trace_bytes for capture in traces) / turns, 1),
        "body_store_bytes_per_turn": round(bodies / turns, 1),
        "missing_file_events": sum(capture.missing_file_events for capture in traces),
        "missing_http_observations": sum(capture.missing_http_observations for capture in traces),
        "incomplete_traces": sum(capture.incomplete_trace for capture in traces),
        "incomplete_body_directions": sum(incomplete.values()),
        "incomplete_body_breakdown": dict(incomplete),
        "missing_context_manifests": sum(capture.missing_context_manifests for capture in traces),
    }
    if workload == "mixed":
        metrics["reply_by_kind"] = {name: latency(values) for name, kind in (("text", False), ("tool", True))
                                    if (values := [reply for _, reply, _, _, uses_tool in samples if uses_tool is kind])}
    return metrics


def run_suite(directory, cache, turns, concurrency, trials, workload, seal_delay_ms):
    with tempfile.TemporaryDirectory(dir=directory, prefix=".wairu-trace-load-") as scratch, FixtureServer() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        runs = []
        reference_requests = {}
        tool_turns = ((turns + 1) // 2 + (concurrency + 1) // 2) if workload == "mixed" else 0
        expected_stages = Counter(plain=turns + concurrency - tool_turns, proposal=tool_turns, feedback=tool_turns)
        try:
            for trial in range(trials):
                offset = trial % len(MODES)
                for mode in (*MODES[offset:], *MODES[:offset]):
                    workspace = Path(scratch) / f"{trial}-{mode}"
                    for area in ("home", "cache", "config", "state", "data", "tmp"):
                        (workspace / area).mkdir(parents=True)
                    env = {
                        "PATH": os.environ["PATH"], "HOME": str(workspace / "home"),
                        "XDG_CACHE_HOME": str(workspace / "cache"), "XDG_CONFIG_HOME": str(workspace / "config"),
                        "XDG_STATE_HOME": str(workspace / "state"), "XDG_DATA_HOME": str(workspace / "data"),
                        "TMPDIR": str(workspace / "tmp"), "TIKTOKEN_CACHE_DIR": str(cache),
                        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "LC_ALL": "C",
                    }
                    args = [sys.executable, "-B", str(Path(__file__).resolve()), str(workspace),
                            "--turns", str(turns), "--concurrency", str(concurrency),
                            "--mode", mode, "--port", str(server.server_port),
                            "--workload", workload, "--seal-delay-ms", str(seal_delay_ms)]
                    before = len(server.requests)
                    catalog_before = server.model_requests
                    result = subprocess.run(args, cwd=workspace, env=env, check=True, stdout=subprocess.PIPE, text=True)
                    observed = server.requests[before:]
                    if Counter(stage for stage, _, _ in observed) != expected_stages:
                        raise ValueError("The modes sent different numbers of plain, proposal or native feedback requests")
                    catalog_lookups = server.model_requests - catalog_before
                    for stage, size, digest in observed:
                        if reference_requests.setdefault(stage, (size, digest)) != (size, digest):
                            raise ValueError(f"The modes sent different {stage} request bodies")
                    runs.append({"trial": trial + 1, "mode": mode, "catalog_lookups": catalog_lookups,
                                 **json.loads(result.stdout)})
        finally:
            server.shutdown()
            thread.join()
        return {
            "provider": "openrouter", "transport": "httpx", "workload": workload, "seal_delay_ms": seal_delay_ms,
            "turns_per_trial": turns, "concurrency": concurrency,
            "warmup_per_trial": concurrency, "text_bytes": CHUNKS * len(TEXT),
            "request_wire_bytes": {stage: size for stage, (size, _) in reference_requests.items()},
            "response_wire_bytes": {"plain": server.response_bytes,
                                    **{stage: len(body) for stage, body in server.tool_bodies.items() if stage in reference_requests}},
            "requests_per_trial_with_warmup": dict(+expected_stages),
            "runs": runs,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="existing directory for temporary benchmark files")
    parser.add_argument("--turns", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workload", choices=("text", "mixed"), default="mixed")
    parser.add_argument("--seal-delay-ms", type=int, default=0, help="delay each retained-body publication in its disk worker")
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.turns, args.concurrency, args.trials) < 1:
        parser.error("turns, concurrency and trials must be positive")
    if args.seal_delay_ms < 0:
        parser.error("seal delay must be nonnegative")
    if (args.mode is None) != (args.port is None):
        parser.error("the worker needs both mode and port")
    if args.mode is not None:
        logging.disable(logging.WARNING)
        sys.addaudithook(loopback_network)
        result = asyncio.run(run_client(args.directory, args.port, args.mode, args.turns, args.concurrency,
                                        args.workload, args.seal_delay_ms))
    else:
        cache = Path(os.getenv("TIKTOKEN_CACHE_DIR", Path(sys.prefix) / "share" / "tiktoken")).resolve()
        if not cache.is_dir():
            parser.error("set TIKTOKEN_CACHE_DIR to a populated offline tokenizer cache")
        result = run_suite(args.directory.resolve(strict=True), cache, args.turns, args.concurrency, args.trials,
                           args.workload, args.seal_delay_ms)
    print(json.dumps(result, indent=2))


def loopback_network(event, args):
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event == "socket.connect" and isinstance(args[1], tuple):
        host = args[1][0]
    else:
        return
    if host not in ("127.0.0.1", b"127.0.0.1"):
        raise RuntimeError("The trace benchmark uses loopback connections only")


if __name__ == "__main__":
    main()
