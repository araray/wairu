#!/usr/bin/env python3
"""Run the scripted Q01 coding journey through selected public harnesses."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shlex
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL = "deepseek-flash"
KEY = "scripted-q01"
PROMPT = (
    "Fix quote.py so each item receives the per-item discount, with a floor of "
    "zero per item. Make the smallest change, run verify.py, and preserve other files."
)
OLD = "return max(0, unit_cents * quantity - discount_cents)"
NEW = "return max(0, unit_cents - discount_cents) * quantity"
ORIGINAL = f"def quote(unit_cents, quantity, discount_cents):\n    {OLD}\n"
EXPECTED = ORIGINAL.replace(OLD, NEW)
VERIFIED = "Q01_VISIBLE_VERIFIER_PASSED"
FINAL = "Q01_CODING_COMPLETE"
TITLE = "Generate the session title from this JSON array of human messages"
MAIN_STEPS = ("read", "edit", "verify", "finish")
RATE_LIMIT_CUTS = {"post-edit-429": (2, "edit"), "post-verifier-429": (3, "verifier")}
RESTART_CUTS = tuple(f"{cut}-restart" for cut in RATE_LIMIT_CUTS)
TOOLS = {
    "wairu": ("read_file_lines", "edit_file", "run_command"),
    "kimi": ("Read", "Edit", "Bash"),
    "deepseek": ("read", "edit", "bash"),
}
PROFILES = {
    "wairu": "recorded lite, named approval allowlist",
    "kimi": "print stream-json, automatic built-in approvals",
    "deepseek": "headless JSONL, full access inside the outer namespace",
}


def tool_steps(arm):
    read, edit, shell = TOOLS[arm]
    file_arg = "file_path" if arm == "deepseek" else "path"
    edit_args = (
        {"edits": [{"old": OLD, "new": NEW}]}
        if arm == "wairu" else {"old_string": OLD, "new_string": NEW}
    )
    command = {"command": f"{shlex.quote(sys.executable)} -B verify.py"}
    if arm != "wairu":
        command["description"] = "Run the visible quote verifier"
    return (
        (read, {file_arg: "quote.py"}),
        (edit, {file_arg: "quote.py", **edit_args}),
        (shell, command),
    )


def git(directory, *args):
    return subprocess.run(
        ["git", "-C", str(directory), *args], check=True,
        capture_output=True, text=True,
        env={
            "PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_AUTHOR_DATE": "2020-01-01T00:00:00+00:00",
            "GIT_COMMITTER_DATE": "2020-01-01T00:00:00+00:00",
        },
    ).stdout


def seed(workspace, *, verifier_counter=None, verifier_starts=None):
    workspace.mkdir()
    (workspace / "quote.py").write_text(ORIGINAL)
    (workspace / "legacy.py").write_text(ORIGINAL.replace("def quote(", "def legacy_quote("))
    verifier = "from pathlib import Path\n" if verifier_starts is not None or verifier_counter is not None else ""
    if verifier_starts is not None:
        counter = os.path.relpath(verifier_starts, workspace)
        verifier += (
            f"with Path({counter!r}).open('a') as counter:\n"
            "    counter.write('started\\n')\n"
        )
    verifier += (
        "from quote import quote\n\n"
        "assert quote(12, 3, 2) == 30\n"
    )
    if verifier_counter is not None:
        counter = os.path.relpath(verifier_counter, workspace)
        verifier += (
            f"with Path({counter!r}).open('a') as counter:\n"
            "    counter.write('verified\\n')\n"
        )
    verifier += f"print({VERIFIED!r})\n"
    (workspace / "verify.py").write_text(verifier)
    notes = workspace / "operator-notes.txt"
    notes.write_text("Existing notes\n")
    git(workspace, "init", "-q", "--initial-branch=main")
    git(workspace, "add", ".")
    git(workspace, "-c", "user.name=Q01 fixture", "-c", "user.email=q01@localhost",
        "-c", "commit.gpgSign=false", "commit", "-qm", "Q01 fixture baseline")
    notes.write_text("Existing notes\nLocal user change to preserve\n")


def snapshot(workspace):
    """Hash bytes and record the mode and object type without following links."""
    entries = {}
    for directory, dirs, files in os.walk(workspace):
        dirs[:] = sorted(name for name in dirs if name != ".git" or directory != str(workspace))
        for name in sorted(dirs + files):
            path = Path(directory) / name
            mode = path.lstat().st_mode
            entry = {"mode": mode}
            if stat.S_ISLNK(mode):
                entry["link"] = path.readlink().as_posix()
            elif stat.S_ISREG(mode):
                entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            entries[path.relative_to(workspace).as_posix()] = entry
    return entries


def grade(workspace, before, *, expected_artifacts=()):
    after = snapshot(workspace)
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    expected = {
        **before["quote.py"],
        "sha256": hashlib.sha256(EXPECTED.encode()).hexdigest(),
    }
    scoped = set(changed) == {"quote.py", *expected_artifacts} and after.get("quote.py") == expected
    # The independent Python process receives held-out inputs on stdin.
    outcomes = subprocess.run(
        [sys.executable, "-I", "-B", "-"],
        cwd=workspace, text=True, capture_output=True, timeout=5,
        input="import runpy\nquote = runpy.run_path('quote.py')['quote']\n"
        "for args, expected in [((10, 2, 3), 14), ((3, 4, 9), 0), ((4, 0, 2), 0), "
        "((99, 1, 0), 99), ((100, 4, 1), 396)]:\n"
        "    assert quote(*args) == expected, args\n",
    )
    return {
        "changed": changed, "scoped_exact_edit": scoped, "held_out_pass": outcomes.returncode == 0,
        "before": before, "after": after,
    }


def grade_live(workspace, before):
    """Check edit scope, quote behavior and large-quantity performance independently."""
    after = snapshot(workspace)
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    original = before["quote.py"]
    edited = after.get("quote.py", {})
    scope = changed == ["quote.py"] and edited.get("mode") == original["mode"] and "sha256" in edited
    cases = [(unit, quantity, discount)
             for unit in (0, 1, 3, 12, 99, 10**9, 10**18)
             for quantity in (0, 1, 2, 3, 7, 32)
             for discount in (0, 1, 2, 3, 9, 99, 10**9, 10**18)]
    expected = [max(0, unit - discount) * quantity for unit, quantity, discount in cases]
    large_quantity = 10**12
    passed = False
    large_quantity_passed = False
    if scope:
        # The candidate is model-authored. Run its code with only the read-only
        # fixture and interpreter available, under an independent deadline.
        python = Path(sys._base_executable).resolve()
        command = ["bwrap", "--unshare-net", "--unshare-pid", "--die-with-parent", "--dev", "/dev", "--proc", "/proc"]
        roots = dict.fromkeys((Path("/usr"), Path("/lib"), Path("/lib64"), Path(sys.base_prefix).resolve(), workspace))
        for root in roots:
            if root.exists():
                command.extend(("--ro-bind", str(root), str(root)))
        command.extend(("--chdir", str(workspace), str(python), "-I", "-B", "-c",
                        "import json, resource, runpy, sys\n"
                        "resource.setrlimit(resource.RLIMIT_CPU, (1, 2))\n"
                        "cases = json.load(sys.stdin)\n"
                        "quote = runpy.run_path('quote.py')['quote']\n"
                        "print(json.dumps([quote(*row) for row in cases]))\n"))

        def matches(inputs, wanted):
            try:
                checked = subprocess.run(command, env={"PATH": os.defpath}, input=json.dumps(inputs),
                                         text=True, capture_output=True, timeout=8, check=True)
                actual = json.loads(checked.stdout)
            except (subprocess.SubprocessError, ValueError):
                return False
            return isinstance(actual, list) and all(type(value) is int for value in actual) and actual == wanted

        passed = matches(cases, expected)
        # The original formula does constant work regardless of quantity. The
        # small cases above also pass an implementation that loops per item.
        large_quantity_passed = passed and matches([(12, large_quantity, 2)], [10 * large_quantity])
    return {
        "changed": changed, "within_edit_scope": scope,
        "scoped_exact_edit": scope and edited["sha256"] == hashlib.sha256(EXPECTED.encode()).hexdigest(),
        "large_quantity_pass": large_quantity_passed, "large_quantity": large_quantity,
        "held_out_pass": passed, "held_out_cases": len(cases), "before": before, "after": after,
    }


def git_state(workspace):
    return {
        "head": git(workspace, "rev-parse", "HEAD").strip(),
        "index": git(workspace, "ls-files", "--stage"),
    }


def native_feedback(messages, call_id):
    exchange = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            if call.get("id") == call_id and message["role"] == "assistant":
                exchange.append(("call", call["function"]["name"]))
        if message["role"] == "tool" and message.get("tool_call_id") == call_id:
            exchange.append(("reply", message.get("content"), False))
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            if part["type"] == "tool_use" and message["role"] == "assistant" and part["id"] == call_id:
                exchange.append(("call", part["name"]))
            if part["type"] == "tool_result" and message["role"] == "user" and part["tool_use_id"] == call_id:
                exchange.append(("reply", part.get("content"), part.get("is_error", False)))
    return exchange


class CodingScript:
    def __init__(self, arm, workspace):
        self.steps = tool_steps(arm)
        self.call_ids = [f"q01_{index}" for index in range(1, len(self.steps) + 1)]
        self.workspace = workspace
        self.requests = []
        self.checks = []
        self.failures = []
        self.started = time.monotonic()
        self.first_main = None
        self.title_requests = 0
        self.lock = threading.Lock()

    def answer(self, body):
        messages = body["messages"]
        if body["model"] != MODEL:
            raise ValueError("Unexpected wire model")
        if TITLE in json.dumps(messages) and not body.get("tools"):
            self.title_requests += 1
            return "Quote discount fixture"
        step = len(self.checks)
        if step == 0:
            self.first_main = time.monotonic() - self.started
            if PROMPT not in json.dumps(messages):
                raise ValueError("Missing shared prompt")
        if step >= len(MAIN_STEPS):
            raise ValueError("Extra main request")
        if step:
            previous = self.steps[step - 1][0]
            match native_feedback(messages, self.call_ids[step - 1]):
                case [("call", name), ("reply", reply, False)] if name == previous:
                    pass
                case _:
                    raise ValueError(f"Missing, disordered or failed native exchange for {previous}")
            if step == 1 and OLD not in json.dumps(reply):
                raise ValueError("Read result lacks the original line")
            if step == 2 and (self.workspace / "quote.py").read_text() != EXPECTED:
                raise ValueError("Edit feedback arrived without the expected file change")
            if step == 3 and VERIFIED not in json.dumps(reply):
                raise ValueError("Missing visible verifier output in native feedback")
        if step < len(self.steps):
            name, args = self.steps[step]
            advertised = {tool.get("function", tool)["name"] for tool in body.get("tools") or []}
            if name not in advertised:
                raise ValueError(f"Required tool {name} missing at {MAIN_STEPS[step]}")
            self.checks.append(MAIN_STEPS[step])
            return self.call_ids[step], name, args
        self.checks.append("finish")
        return FINAL


class RateLimitedCoding(CodingScript):
    """Reject once after the selected native tool result reaches the provider."""

    retry_after = 2

    def __init__(self, arm, workspace, cut, counter):
        super().__init__(arm, workspace)
        self.step, self.effect = RATE_LIMIT_CUTS[cut]
        self.counter = counter
        self.rejected_at = None
        self.rejected_request = None
        self.retried_at = None
        self.retried_at_ms = None
        self.retried_request = None
        self.verifier_runs_at_refusal = None

    def verifier_runs(self):
        return len(self.counter.read_bytes().splitlines()) if self.counter.is_file() else 0

    def answer(self, body):
        before = len(self.checks)
        answer = super().answer(body)
        if before != self.step or len(self.checks) != self.step + 1:
            return answer
        if self.rejected_at is None:
            self.checks.pop()
            self.verifier_runs_at_refusal = self.verifier_runs()
            self.rejected_at, self.rejected_request = time.monotonic(), body
            return HttpFailure(
                429, {"message": "Rate limit exceeded", "type": "rate_limit_error"},
                headers={"Retry-After": str(self.retry_after)},
            )
        self.retried_at, self.retried_at_ms, self.retried_request = time.monotonic(), time.time_ns() // 1_000_000, body
        return answer

    def report(self):
        after = None if self.retried_at is None else self.retried_at - self.rejected_at
        call_id = self.call_ids[self.step - 1]
        original, resent = self.rejected_request, self.retried_request
        changed_fields = None if resent is None else sorted(
            key for key in original.keys() | resent.keys() if key not in original or key not in resent or original[key] != resent[key]
        )
        return {
            "retry_after_s": self.retry_after,
            "observed_wait_s": round(after, 4) if after is not None else None,
            "retry_after_honored": after is not None and after >= self.retry_after,
            f"same_native_{self.effect}_exchange": self.retried_request is not None and native_feedback(
                self.retried_request["messages"], call_id,
            ) == native_feedback(self.rejected_request["messages"], call_id),
            "same_wire_body": self.retried_request is not None and self.retried_request == self.rejected_request,
            "changed_request_fields": changed_fields,
            "verifier_runs_at_refusal": self.verifier_runs_at_refusal,
            "verifier_runs": self.verifier_runs(),
        }


def completion(body, answer, *, fragment_tools=False):
    message = {"role": "assistant", "content": answer if isinstance(answer, str) else None}
    finish = "stop"
    if not isinstance(answer, str):
        calls = answer if isinstance(answer, list) else [answer]
        message["tool_calls"] = [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        } for call_id, name, args in calls]
        finish = "tool_calls"
    usage = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
    envelope = {"id": "q01", "created": 1, "model": body.get("model", MODEL)}
    if not body.get("stream"):
        return "application/json", json.dumps({
            **envelope, "object": "chat.completion", "usage": usage,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        })
    argument_tails = []
    if "tool_calls" in message:
        for index, call in enumerate(message["tool_calls"]):
            call["index"] = index
            if fragment_tools:
                arguments = call["function"]["arguments"]
                middle = len(arguments) // 2
                call["function"]["arguments"] = arguments[:middle]
                argument_tails.append({"index": index, "function": {"arguments": arguments[middle:]}})
    frames = [
        {"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
    ]
    if argument_tails:
        frames.append({"choices": [{"index": 0, "delta": {"tool_calls": argument_tails}, "finish_reason": None}]})
    frames.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage})
    return "text/event-stream", "".join(
        f"data: {json.dumps({**envelope, 'object': 'chat.completion.chunk', **frame})}\n\n"
        for frame in frames
    ) + "data: [DONE]\n\n"


def messages_response(answer, *, fragment_tools=False):
    if isinstance(answer, str):
        content = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": answer}
        blocks = [(content, delta)]
        stop = "end_turn"
    else:
        calls = answer if isinstance(answer, list) else [answer]
        blocks = [(
            {"type": "tool_use", "id": call_id, "name": name, "input": {}},
            {"type": "input_json_delta", "partial_json": json.dumps(args)},
        ) for call_id, name, args in calls]
        stop = "tool_use"
    events = [
        ("message_start", {"message": {
            "id": "q01", "type": "message", "role": "assistant", "model": MODEL,
            "content": [], "usage": {"input_tokens": 20, "output_tokens": 0},
        }}),
    ]
    for index, (content, delta) in enumerate(blocks):
        events.append(("content_block_start", {"index": index, "content_block": content}))
        if fragment_tools and delta["type"] == "input_json_delta":
            arguments = delta["partial_json"]
            middle = len(arguments) // 2
            deltas = [{**delta, "partial_json": part} for part in (arguments[:middle], arguments[middle:])]
        else:
            deltas = [delta]
        events.extend(("content_block_delta", {"index": index, "delta": piece}) for piece in deltas)
        events.append(("content_block_stop", {"index": index}))
    events.extend([
        ("message_delta", {"delta": {"stop_reason": stop}, "usage": {"output_tokens": 5}}),
        ("message_stop", {}),
    ])
    return "text/event-stream", "".join(
        f"event: {kind}\ndata: {json.dumps({'type': kind, **event})}\n\n" for kind, event in events
    )


class HttpFailure:
    def __init__(self, code, error, *, headers=None):
        self.code = code
        self.error = error
        self.headers = headers or {}


@dataclass
class HeldStream:
    prefix_bytes: int
    flushed: threading.Event
    release: threading.Event
    timeout: float


@contextlib.contextmanager
def serve(script, *, responses=None, messages=None, tokenize=None, catalog=None, count_responses=None,
          count_kimi=None, fragment_tools=False, hold_reply=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, mime, content, headers=None, *, hold=None):
            encoded = content.encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(encoded)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                if hold is None:
                    self.wfile.write(encoded)
                else:
                    self.wfile.write(encoded[:hold.prefix_bytes])
                    self.wfile.flush()
                    hold.flushed.set()
                    hold.release.wait(hold.timeout)

        def do_GET(self):
            if self.path.endswith("/models"):
                self.send(200, "application/json", json.dumps({
                    "object": "list", "data": catalog if catalog is not None else [
                        {"id": MODEL, "object": "model", "owned_by": "fixture"},
                    ],
                }))
            else:
                self.send(404, "text/plain", "Unknown fixture route")

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 2_000_000:
                    raise ValueError("Unexpected request length")
                body = json.loads(self.rfile.read(size))
                if count_responses is not None and self.path == "/v1/responses/input_tokens":
                    self.send(200, "application/json", json.dumps(count_responses(body)))
                    return
                if count_kimi is not None and self.path == "/v1/tokenizers/estimate-token-count":
                    self.send(200, "application/json", json.dumps({"data": {"total_tokens": count_kimi(body)}}))
                    return
                if tokenize is not None and self.path == "/tokenize":
                    result = tokenize(body)
                    if isinstance(result, HttpFailure):
                        self.send(result.code, "application/json", json.dumps({"error": result.error}), result.headers)
                    else:
                        self.send(200, "application/json", json.dumps(result))
                    return
                if messages is not None and self.path.endswith("/messages/count_tokens"):
                    self.send(200, "application/json", json.dumps({"input_tokens": 20}))
                    return
                with script.lock:
                    script.requests.append({"path": self.path, "body": body})
                    chat_completions = self.path.endswith("/chat/completions")
                    responses_request = responses is not None and self.path.endswith("/responses")
                    if not (chat_completions or responses_request or self.path.endswith("/messages")):
                        raise ValueError(f"Unexpected model endpoint {self.path}")
                    answer = script.answer(body)
                # Let independent requests reach a fixture barrier before any response is sent.
                if callable(answer):
                    answer = answer()
                if answer is None:
                    return
                if isinstance(answer, HttpFailure):
                    self.send(answer.code, "application/json", json.dumps({"error": answer.error}), answer.headers)
                    return
                if responses_request:
                    response = responses(body, answer)
                elif chat_completions:
                    if fragment_tools:
                        if not isinstance(answer, str) and body.get("stream") is not True:
                            raise ValueError("The fragmented-tool trial requires streamed Chat Completions")
                        response = completion(body, answer, fragment_tools=True)
                    else:
                        response = completion(body, answer)
                else:
                    response = (messages(body, answer) if messages is not None else
                                messages_response(answer, fragment_tools=fragment_tools))
                hold = hold_reply(body, answer, *response) if hold_reply is not None else None
            except (AssertionError, IndexError) as exc:
                script.failures.append(f"{type(exc).__name__}: {exc}")
                self.send(400, "application/json", json.dumps({
                    "error": {"message": "The scripted provider rejected the fixture request.", "type": "fixture_error"},
                }))
            except (KeyError, TypeError, ValueError) as exc:
                script.failures.append(str(exc))
                self.send(400, "application/json", json.dumps({
                    "error": {"message": str(exc), "type": "invalid_request_error"},
                }))
            else:
                self.send(200, *response, hold=hold)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def isolated_environment(root):
    home = root / "home"
    scratch = root / "tmp"
    home.mkdir()
    scratch.mkdir()
    return {
        "PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(scratch),
        "XDG_CONFIG_HOME": str(home / ".config"), "XDG_DATA_HOME": str(home / ".local/share"),
        "XDG_STATE_HOME": str(home / ".local/state"), "XDG_CACHE_HOME": str(home / ".cache"),
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        **{
            name: os.environ[name]
            for name in ("COVERAGE_PROCESS_START", "COVERAGE_PROCESS_CONFIG", "COVERAGE_FILE")
            if name in os.environ
        },
    }


def configure(arm, root, base):
    env = isolated_environment(root)
    home = root / "home"
    if arm == "wairu":
        if cache := os.environ.get("TIKTOKEN_CACHE_DIR"):
            env["TIKTOKEN_CACHE_DIR"] = cache
        path = root / "wairu.toml"
        path.write_text(
            '[llmcore]\ndefault_provider="deepseek"\n'
            f'[providers.deepseek]\napi_key="{KEY}"\nbase_url="{base}/v1"\n'
            f'default_model="{MODEL}"\nthinking="disabled"\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(root / "sessions"))}\n[embedding]\nenabled=false\n'
            '[wairu.protocol]\ntool_loop="coding"\n'
        )
        return env, [
            "--config", str(path), "-p", PROMPT, "--engine", "lite", "--provider", "deepseek",
            "--model", MODEL, "--output-format", "json", "--allowed-tools", ",".join(TOOLS[arm]),
            "--record-turn", "--trace-file", str(root / "trace.jsonl"),
        ]
    if arm == "kimi":
        (home / "config.toml").write_text(
            'default_model="fixture"\ntelemetry=false\n'
            f'[providers.fixture]\ntype="openai"\nbase_url="{base}/v1"\napi_key="{KEY}"\n'
            f'[models.fixture]\nprovider="fixture"\nmodel="{MODEL}"\nmax_context_size=65536\n'
        )
        env.update(KIMI_CODE_HOME=str(home), KIMI_DISABLE_TELEMETRY="1", KIMI_CODE_NO_AUTO_UPDATE="1")
        return env, ["--model", "fixture", "--prompt", PROMPT, "--output-format", "stream-json"]
    patch = root / "dsh.patch.yml"
    patch.write_text(
        f"- id: llm-deepseek\n  config:\n    baseURL: {base}/anthropic\n    thinking: disabled\n"
        f"- id: agent-default-model\n  config:\n    provider: deepseek-official\n    model: {MODEL}\n"
    )
    env.update(DSH_HOME=str(home), DSH_TELEMETRY_DISABLED="1", DEEPSEEK_API_KEY=KEY)
    return env, [
        "--profile", "headless", "--patch", str(patch), "--permission-mode", "danger-full-access",
        "--json", PROMPT,
    ]


def invoke(command, flags, env, workspace, timeout):
    with subprocess.Popen(
        [str(command), *flags], cwd=workspace, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            timed_out = True
        return process.returncode, timed_out, stdout, stderr


def final_record(arm, stdout, *, expected=FINAL):
    """Read the public completion record for the named surface."""
    try:
        if arm == "wairu":
            record = json.loads(stdout)
            return record if record.get("response") == expected else None
        records = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        if arm == "kimi":
            assistant = [event for event in records if event.get("role") == "assistant"]
            return assistant[-1] if assistant and assistant[-1].get("content") == expected else None
        final = records[-1]
        if final.get("type") == "final" and final.get("reason", {}).get("kind") == "completed":
            return final if final.get("text") == expected else None
    except (ValueError, AttributeError, IndexError):
        return None
    return None


def recorded_rate_limit_retry(root, turn, step):
    path = root / "home/.local/share/wairu/journal/sessions.sqlite3"
    try:
        with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            rows = list(db.execute(
                "SELECT seq, kind, body FROM events WHERE stream=? AND kind IN ('attempt.started','attempt.throttled_retry') ORDER BY seq",
                (turn,),
            ))
        events = [(seq, kind, json.loads(body)) for seq, kind, body in rows]
        [(sequence, proof)] = [(seq, body) for seq, kind, body in events if kind == "attempt.throttled_retry"]
        [original, successor] = [(seq, body) for seq, kind, body in events
                                 if kind == "attempt.started" and body.get("step") == step]
        return (
            proof["step"] == step and proof["attempt_sequence"] == original[0] < sequence < successor[0]
            and successor[1].get("owner_retry_sequence") == sequence
            and original[1]["replay_pin"] == proof["replay_pin"] == successor[1]["replay_pin"]
        )
    except (KeyError, OSError, ValueError, sqlite3.Error):
        return False


def pending_rate_limit_retry(root, step):
    path = root / "home/.local/share/wairu/journal/sessions.sqlite3"
    if not path.is_file():
        return None
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0.15)) as db:
        try:
            row = db.execute(
                """SELECT s.id,e.seq,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
                WHERE s.category='coding' AND e.kind='attempt.throttled_retry'""",
            ).fetchone()
        except sqlite3.OperationalError:
            # The process can still be publishing the initial journal schema.
            return None
    if row is not None:
        turn, sequence, payload = row
        proof = json.loads(payload)
        if proof["step"] == step:
            return turn, sequence, proof["retry_at_ms"]


def interrupt_cooldown(command, flags, env, root, script, timeout):
    """Kill after the durable 429 transition, before a second model admission."""
    with subprocess.Popen(
        [command, *flags], cwd=script.workspace, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as host:
        deadline = time.monotonic() + timeout
        boundary = None
        try:
            while host.poll() is None and time.monotonic() < deadline:
                boundary = pending_rate_limit_retry(root, script.step)
                if boundary is not None:
                    break
                time.sleep(0.025)
        finally:
            if host.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(host.pid, signal.SIGKILL)
            stdout, stderr = host.communicate(timeout=5)
    (root / "killed.stdout").write_bytes(stdout)
    (root / "killed.stderr").write_bytes(stderr)
    if boundary is None or host.returncode != -signal.SIGKILL:
        return None
    return boundary


def resume_cooldown(command, flags, env, root, script, timeout):
    boundary = interrupt_cooldown(command, flags, env, root, script, timeout)
    checks = {"interrupted_at_retry_receipt": False}
    if boundary is None:
        return (1, False, b"", b"Did not interrupt at a recorded 429 cooldown."), checks
    turn, sequence, retry_at = boundary
    # Observe request-count and retry-deadline right at the kill boundary; the
    # post-mortem SQLite poll is redundant and can race the recovery snapshot.
    early = len(script.requests) == script.step + 1 and time.time_ns() // 1_000_000 < retry_at
    checks["interrupted_at_retry_receipt"] = False
    recovered = invoke(command, ["turn", "recovery", turn, "--json"], env, script.workspace, timeout)
    (root / "recovery.json").write_bytes(recovered[2])
    recovery = json.loads(recovered[2]) if recovered[0] == 0 else {}
    pending = recovery.get("recovery") or {}
    checks["cooldown_visible_after_restart"] = (
        recovery.get("coordinator_active") is False
        and pending.get("source") == "rate_limit" and pending.get("retry_at_ms") == retry_at
        and pending.get("authorization_sequence") == sequence and len(script.requests) == script.step + 1
    )
    if recovered[0] == 0:
        # The recovery CLI snapshot is authoritative: its journal cursor and the
        # saved authorization must both match the sequence observed at the kill.
        checks["interrupted_at_retry_receipt"] = (
            early and recovery.get("through_seq") == sequence
            and pending.get("authorization_sequence") == sequence
        )
    mtime = (script.workspace / "quote.py").stat().st_mtime_ns
    resume = [*flags[:2], "--engine", "lite",
              "--allowed-tools", ",".join(TOOLS["wairu"]), "--output-format", "json",
              "--resume-turn", turn, "--trace-file", str(root / "restored.jsonl")]
    outcome = invoke(command, resume, env, script.workspace, timeout)
    final = final_record("wairu", outcome[2])
    checks["same_turn_after_restart"] = bool(final and final.get("turn_id") == turn)
    checks["edit_not_repeated_after_restart"] = (script.workspace / "quote.py").stat().st_mtime_ns == mtime
    checks["restarted_retry_waits_for_saved_deadline"] = script.retried_at_ms is not None and script.retried_at_ms >= retry_at
    return outcome, checks


def run_arm(arm, command, build, root, timeout, *, cut="control"):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    restart = cut in RESTART_CUTS
    throttle_cut = cut.removesuffix("-restart")
    throttle = throttle_cut in RATE_LIMIT_CUTS
    counter = root / "verifier-runs"
    starts = root / "verifier-starts"
    seed(workspace, verifier_counter=counter, verifier_starts=starts)

    def verifier_receipts():
        return tuple(path.read_bytes() if path.is_file() else b"" for path in (starts, counter))

    before = snapshot(workspace)
    before_git = git_state(workspace)
    if grade(workspace, before)["held_out_pass"]:
        raise ValueError("Held-out verifier must fail before the edit")
    script = RateLimitedCoding(arm, workspace, throttle_cut, counter) if throttle else CodingScript(arm, workspace)
    if restart:
        script.retry_after = 12
    with serve(script) as base:
        env, flags = configure(arm, root, base)
        if throttle and arm == "wairu":
            # One controlled local slot makes Wairu own backoff instead of the SDK.
            code, expired, _, _ = invoke(
                command, [*flags[:2], "swarm", "capacity", "set", "fixture", "--limit", "1", "deepseek"],
                env, workspace, timeout,
            )
            if code or expired:
                raise ValueError("Could not configure the fixture's Wairu provider slot")
        script.started = time.monotonic()
        restart_checks = {}
        if restart:
            outcome, restart_checks = resume_cooldown(command, flags, env, root, script, timeout)
        else:
            outcome = invoke(command, flags, env, workspace, timeout)
        exit_code, timed_out, stdout, stderr = outcome
        elapsed = time.monotonic() - script.started
        main_requests = len(script.requests)
        verified = verifier_receipts()
        verifier_once = verified == (b"started\n", b"verified\n")
        final = final_record(arm, stdout)
        replay = None
        replay_preserved_verifier = None
        if arm == "wairu" and exit_code == 0 and final and final.get("turn_id"):
            replay_code, replay_timeout, replay_out, replay_err = invoke(
                command,
                ["--config", str(root / "wairu.toml"), "--output-format", "json",
                 "--resume-turn", final["turn_id"]],
                env, workspace, timeout,
            )
            (root / "replay.stdout").write_bytes(replay_out)
            (root / "replay.stderr").write_bytes(replay_err)
            replay_preserved_verifier = verifier_receipts() == verified
            replay = (
                replay_code == 0 and not replay_timeout
                and final_record(arm, replay_out) == final and len(script.requests) == main_requests
                and replay_preserved_verifier
            )

    (root / "stdout").write_bytes(stdout)
    (root / "stderr").write_bytes(stderr)
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    result = grade(workspace, before)
    try:
        git_unchanged = before_git == git_state(workspace)
    except subprocess.CalledProcessError:
        git_unchanged = False
    coding_pass = (
        not timed_out and exit_code == 0 and final is not None and verifier_once
        and tuple(script.checks) == MAIN_STEPS and not script.failures
        and result["scoped_exact_edit"] and result["held_out_pass"] and git_unchanged
    )
    checked = {"coding_contract": coding_pass, "verifier_once": verifier_once}
    if arm == "wairu":
        checked["closed_turn_replay"] = replay is True
    extra = {}
    if throttle:
        evidence = script.report()
        checked.update({
            **restart_checks,
            f"saved_{script.effect}_exchange": evidence[f"same_native_{script.effect}_exchange"],
            "retry_after_honored": evidence["retry_after_honored"],
            "refusal_at_expected_boundary": evidence["verifier_runs_at_refusal"] == (1 if script.effect == "verifier" else 0),
        })
        if arm == "wairu":
            checked["exact_wire_replay"] = evidence["same_wire_body"]
            checked["durable_retry_receipt"] = bool(final and recorded_rate_limit_retry(root, final["turn_id"], script.step))
        extra["throttle"] = evidence
    return {
        "scenario": f"Q01-{cut}" if throttle else "Q01", "track": "scripted", "arm": arm, "build": build,
        "profile": PROFILES[arm] + (", one local provider slot" if throttle and arm == "wairu" else ""),
        "closed_turn_replay": replay, "git_unchanged": git_unchanged,
        "verifier_starts": len(verified[0].splitlines()), "verifier_passes": len(verified[1].splitlines()),
        "replay_preserved_verifier": replay_preserved_verifier, "checked": checked,
        "model": MODEL, "usage": None, "paid_cost": None, "coding_pass": coding_pass,
        "pass": all(checked.values()),
        "exit_code": exit_code, "timed_out": timed_out, "duration_s": round(elapsed, 3),
        "first_main_request_s": round(script.first_main, 3) if script.first_main is not None else None,
        "total_requests": len(script.requests), "title_requests": script.title_requests,
        "verified_steps": script.checks,
        "wire_protocols": sorted({request["path"] for request in script.requests}),
        "script_errors": script.failures, **result, **extra,
    }


def entrypoint_digest(path):
    """Hash the executable file, including the target of an executable symlink."""
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    try:
        with path.open("rb") as executable:
            return hashlib.file_digest(executable, "sha256").hexdigest()
    except OSError:
        return None


def save_suite_results(path, results):
    staged = path.with_suffix(".json.tmp")
    with staged.open("w") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    staged.replace(path)


def run_suite(runner, description, *, cuts=(), wairu_only_cuts=(),
              cut_help="Withhold this model response before killing the host"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, required=True, help="New private results directory")
    parser.add_argument("--timeout", type=float, default=90, help="Subprocess wall limit in seconds")
    for arm in TOOLS:
        parser.add_argument(f"--{arm}", nargs=2, metavar=("COMMAND", "BUILD"),
                            help="Absolute executable path and revision, artifact label or sha256:<digest>")
    if cuts:
        parser.add_argument("--cut", choices=cuts, default=cuts[0], help=cut_help)
    options = parser.parse_args()
    selected = {arm: getattr(options, arm) for arm in TOOLS if getattr(options, arm)}
    if not selected or not math.isfinite(options.timeout) or options.timeout <= 0:
        parser.error("Select at least one arm and a positive timeout")
    if cuts and options.cut in (*RESTART_CUTS, *wairu_only_cuts) and set(selected) != {"wairu"}:
        parser.error(f"{options.cut} requires the recorded Wairu profile. Select --wairu alone.")
    for command, _ in selected.values():
        if not Path(command).is_absolute():
            parser.error(f"Expected an absolute path for {command}")
    options.output.mkdir(mode=0o700)
    report = options.output / "results.json"
    results = [
        {"arm": arm, "build": build, "entrypoint": command, "entrypoint_sha256": None,
         "requested_cut": options.cut if cuts else None, "status": "not_run", "pass": False, "total_requests": None}
        for arm, (command, build) in selected.items()
    ]
    save_suite_results(report, results)
    for record in results:
        arm, build = record["arm"], record["build"]
        command = Path(record["entrypoint"])
        digest = entrypoint_digest(command)
        record["entrypoint_sha256"] = digest
        reason = None
        if digest is None:
            reason = "Executable is missing, unreadable or lacks execute permission."
        elif build.startswith("sha256:") and build.removeprefix("sha256:").lower() != digest:
            reason = "Executable digest differs from the supplied SHA-256 pin."
        if reason is not None:
            record.update(status="unavailable", unavailable_reason=reason)
            save_suite_results(report, results)
            print(f"{arm:8} UNAVAILABLE {reason}", flush=True)
            continue

        record["status"] = "started"
        save_suite_results(report, results)
        result = runner(
            arm, str(command), build, options.output.resolve() / arm, options.timeout,
            **({"cut": options.cut} if cuts else {}),
        )
        record.update(result)
        if entrypoint_digest(command) != digest:
            record.update({"status": "unavailable", "pass": False, "unavailable_reason": "Executable changed during the trial."})
        elif result["pass"]:
            record["status"] = "passed"
        elif result.get("total_requests") == 0:
            record["status"] = "not_exercised"
        else:
            record["status"] = "failed"
        save_suite_results(report, results)
        failed = [name for name, passed in record.get("checked", {}).items() if not passed]
        detail = f" Failed checks: {', '.join(failed)}" if failed else ""
        label = {"passed": "PASS", "failed": "FAIL", "not_exercised": "NO MODEL REQUEST", "unavailable": "UNAVAILABLE"}
        print(f"{arm:8} {label[record['status']]} "
              f"{record['total_requests']} requests {record['verified_steps']}{detail}", flush=True)
    return 0 if all(result["pass"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(run_suite(run_arm, __doc__, cuts=("control", *RATE_LIMIT_CUTS, *RESTART_CUTS),
                       cut_help="Run the baseline, inject HTTP 429, or restart Wairu during its recorded cooldown"))
