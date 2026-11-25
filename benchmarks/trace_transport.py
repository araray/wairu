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
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODES = ("disabled", "metadata", "bodies")
MODEL = "openai/gpt-4.1-mini"
KEY = "local-trace-benchmark"
PROMPT = "Return the trace benchmark stream."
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


class FixtureServer(ThreadingHTTPServer):
    request_queue_size = 64

    def __init__(self):
        self.frames = stream_frames()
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
        if request.get("stream") is not True or request.get("model") != MODEL:
            self.send_error(400)
            return
        with self.server.lock:
            self.server.requests.append((len(body), hashlib.sha256(body).digest()))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(self.server.response_bytes))
        self.end_headers()
        for index, frame in enumerate(self.server.frames, 1):
            self.wfile.write(frame)
            self.wfile.flush()
            if index < len(self.server.frames):
                time.sleep(FRAME_PAUSE)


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
    incomplete_bodies: int


def read_capture(path, mode, response_bytes):
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_bodies import inspect_http_body

    report = inspect_trace(path)
    attempts = report["provider_attempts"]
    http = attempts[0].get("http", {}) if len(attempts) == 1 else {}
    exchanges = http.get("exchanges", ())
    exchange = exchanges[0] if len(exchanges) == 1 else {}
    request, response = exchange.get("request", {}), exchange.get("response", {})
    missing_events = report["missing_events"]
    missing_http = http.get("missing_observations", 0)
    complete = (
        report["closed"] and report["exit_code"] == 0 and not missing_events and not missing_http
        and http.get("status") == "observed"
        and attempts[0]["finished"] and request.get("state") == "buffered"
        and response.get("status_code") == 200 and response.get("state") in ("eof", "closed")
        and response.get("byte_count") == response_bytes
    )
    incomplete_bodies = 0
    if mode == "bodies":
        if exchange:
            for direction, expected in (("request", request.get("byte_count")), ("response", response_bytes)):
                receipt = inspect_http_body(path, "1", 1, direction)
                if type(expected) is not int or receipt.get("retained") != expected or receipt.get("observed") != expected:
                    incomplete_bodies += 1
        else:
            incomplete_bodies = 2
    return Capture(report["run"], path.stat().st_size, missing_events, missing_http, not complete, incomplete_bodies)


async def run_client(workspace, port, mode, turns, concurrency):
    from llmcore.api import LLMCore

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
    backend = await LLMCore.create(config_overrides=config, env_prefix=None)

    async def one_turn(turn_id):
        path = captures / f"{turn_id}.jsonl"
        started = time.perf_counter_ns()
        recorder = None
        if mode != "disabled":
            recorder = TraceRecorder(
                path, provider_attempts=True, trace_http=True,
                trace_http_bodies=RETENTION_MINUTES if mode == "bodies" else None,
                body_workspace=workspace,
            )
        exit_code = 1
        try:
            dispatcher = ToolDispatcher(
                backend, turn_id, provider="openrouter", model=MODEL, recorder=recorder,
                on_token=lambda _: None, continuation_instruction="",
            )
            result = await dispatcher.run_turn(PROMPT, "You are the trace benchmark fixture.")
            reply = time.perf_counter_ns() - started
            if result.response_text != expected or result.tools_executed or result.pending_approvals:
                raise ValueError("The fixture delivered a different Lite reply")
            exit_code = 0
        finally:
            if recorder is not None:
                await asyncio.to_thread(recorder.close, exit_code)
        return reply, time.perf_counter_ns() - started, path

    async def wave(prefix, count):
        work = iter(range(count))

        async def lane():
            return [await one_turn(f"{prefix}-{index}") for index in work]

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
    traces = [read_capture(path, mode, response_bytes) for _, _, path in samples if mode != "disabled"]
    retained = default_journal().path.parent / "trace-http-bodies"
    measured_runs = {capture.run for capture in traces}
    bodies = sum(
        path.stat().st_size for path in retained.glob("*/*/*")
        if path.parent.name in measured_runs and path.name != "lease"
    )
    return {
        "reply": latency([reply for reply, _, _ in samples]),
        "closed_turn": latency([total for _, total, _ in samples]),
        "turns_per_second": round(turns / elapsed, 2),
        "peak_client_rss_kib": rss if sys.platform != "darwin" else rss // 1024,
        "trace_bytes_per_turn": round(sum(capture.trace_bytes for capture in traces) / turns, 1),
        "body_store_bytes_per_turn": round(bodies / turns, 1),
        "missing_file_events": sum(capture.missing_file_events for capture in traces),
        "missing_http_observations": sum(capture.missing_http_observations for capture in traces),
        "incomplete_traces": sum(capture.incomplete_trace for capture in traces),
        "incomplete_body_directions": sum(capture.incomplete_bodies for capture in traces),
    }


def run_suite(directory, cache, turns, concurrency, trials):
    with tempfile.TemporaryDirectory(dir=directory, prefix=".wairu-trace-load-") as scratch, FixtureServer() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        runs = []
        reference_request = None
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
                            "--mode", mode, "--port", str(server.server_port)]
                    before = len(server.requests)
                    catalog_before = server.model_requests
                    result = subprocess.run(args, cwd=workspace, env=env, check=True, stdout=subprocess.PIPE, text=True)
                    observed = server.requests[before:]
                    if len(observed) != turns + concurrency:
                        raise ValueError("The modes must send exactly one request per warmup and measured turn")
                    catalog_lookups = server.model_requests - catalog_before
                    if catalog_lookups != turns + concurrency:
                        raise ValueError("Every turn must query the configured loopback catalog")
                    if reference_request is None:
                        reference_request = observed[0]
                    if any(request != reference_request for request in observed):
                        raise ValueError("The modes sent different request bodies")
                    runs.append({"trial": trial + 1, "mode": mode, "catalog_lookups": catalog_lookups,
                                 **json.loads(result.stdout)})
        finally:
            server.shutdown()
            thread.join()
        return {
            "provider": "openrouter", "transport": "httpx", "turns_per_trial": turns, "concurrency": concurrency,
            "warmup_per_trial": concurrency, "text_bytes": CHUNKS * len(TEXT),
            "request_wire_bytes": reference_request[0], "response_wire_bytes": server.response_bytes,
            "runs": runs,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="existing directory for temporary benchmark files")
    parser.add_argument("--turns", type=int, default=120)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.turns, args.concurrency, args.trials) < 1:
        parser.error("turns, concurrency and trials must be positive")
    if (args.mode is None) != (args.port is None):
        parser.error("the worker needs both mode and port")
    if args.mode is not None:
        logging.disable(logging.WARNING)
        sys.addaudithook(loopback_network)
        result = asyncio.run(run_client(args.directory, args.port, args.mode, args.turns, args.concurrency))
    else:
        cache = Path(os.getenv("TIKTOKEN_CACHE_DIR", Path(sys.prefix) / "share" / "tiktoken")).resolve()
        if not cache.is_dir():
            parser.error("set TIKTOKEN_CACHE_DIR to a populated offline tokenizer cache")
        result = run_suite(args.directory.resolve(strict=True), cache, args.turns, args.concurrency, args.trials)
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
