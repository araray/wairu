"""Qualify the installed Lite loop against the OpenAI Responses wire format."""

import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from time import monotonic, sleep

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


def responses_completion(body, answer, *, truncate_edit=False, stream_fault=None):
    truncated = False
    if isinstance(answer, str):
        output = [{"type": "message", "id": "msg_answer", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": answer, "annotations": []}]}]
    else:
        call_id, name, arguments = answer
        truncated = truncate_edit and name == "edit_file"
        output = [reasoning_item(call_id), {
            "type": "function_call", "id": f"fc_{call_id}", "status": "completed",
            "call_id": call_id, "name": name, "arguments": function_arguments(arguments),
        }]
    response = {
        "id": "resp_fixture", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
        "output": output, "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        **({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}} if truncated else {}),
    }
    if not body.get("stream"):
        return "application/json", json.dumps(response)
    events = [{"type": "response.created", "response": {**response, "status": "in_progress", "output": []}}]
    fault = None
    if isinstance(answer, str):
        events.extend({"type": "response.output_text.delta", "output_index": 0, "content_index": 0,
                       "item_id": "msg_answer", "delta": piece} for piece in (answer[:8], answer[8:]))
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
        if bool(body.get("stream")) is not self.stream or body.get("store") is not False or body.get("previous_response_id"):
            raise ValueError("Unexpected transport or server storage in the Responses request")
        if (body.get("reasoning") or {}).get("effort") != self.effort:
            raise ValueError("The request did not use the selected reasoning effort")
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


def configure_responses(root, endpoint, *, stream=False, transport="sdk"):
    env, _ = replacement.configure("wairu", root, endpoint)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", OPENAI_API_KEY=replacement.KEY,
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        'default_provider="deepseek"', 'default_provider="unavailable-startup"',
    ).replace('[providers.deepseek]', '[providers.openai]').replace(
        f'api_key="{replacement.KEY}"\n', "",
    ).replace('thinking="disabled"', f'responses_api="auto"\ntransport="{transport}"\nparam_policy="adapt"').replace(
        "[wairu.protocol]\n", f"[wairu.protocol]\nstream_tools={str(stream).lower()}\n",
    ) + (
        '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n'
    ))
    return env, profile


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


def test_incomplete_responses_edit_never_becomes_a_tool_proposal(tmp_path, monkeypatch):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = ResponsesCodingScript(workspace)
    responder = partial(responses_completion, truncate_edit=True)
    with replacement.serve(script, responses=responder) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint)
        command = [str(entry), "--config", str(profile), "--engine", "lite", "--provider", "openai", "--model", MODEL]
        first = subprocess.run([*command, "--record-turn", "-p", replacement.PROMPT], cwd=workspace, env=env,
                               capture_output=True, text=True, timeout=30)
        assert first.returncode == 3
        assert "incomplete native tool proposal" in " ".join((first.stdout + first.stderr).split())
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        resumed = subprocess.run([*command, "--resume-turn", turn["id"]], cwd=workspace, env=env,
                                 capture_output=True, text=True, timeout=30)
        assert resumed.returncode == 1
        assert "provider_outcome_unknown" in resumed.stdout + resumed.stderr

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS[:2])
    assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    events = journal.events(str(workspace), "coding", turn["id"])
    assert not any(event["kind"] == "approval.requested" for event in events)
    settled = [event["body"] for event in events if event["kind"] in ("attempt.settled", "attempt.reconciled")]
    assert [step["step"] for step in settled] == [0]


@pytest.mark.parametrize("fault", ["disconnect", "conflict", "output-cap", "reject-effort"])
def test_streamed_responses_keep_an_unverified_edit_pending(tmp_path, monkeypatch, fault):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    reject_effort = fault == "reject-effort"
    script = ResponsesCodingScript(workspace, stream=True, effort="high" if reject_effort else None,
                                   reject_effort=reject_effort)
    responder = partial(responses_completion, truncate_edit=fault == "output-cap", stream_fault=fault)
    captures = tmp_path / "traces"
    captures.mkdir()
    with replacement.serve(script, responses=responder) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint, stream=True)
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--session", "owner", "--provider", "openai", "--model", MODEL,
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
