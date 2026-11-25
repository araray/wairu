"""Qualify the installed Lite loop against the OpenAI Responses wire format."""

import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from benchmarks import replacement
from wairu.sessions.journal import SessionJournal

MODEL = "gpt-6-luna"


def reasoning_item(call_id):
    return {"type": "reasoning", "id": f"rs_{call_id}", "summary": [],
            "encrypted_content": f"fixture-opaque-{call_id}"}


def function_arguments(arguments):
    return json.dumps(arguments, sort_keys=True, separators=(", ", " : "))


def responses_completion(body, answer, *, truncate_edit=False):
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
    return "application/json", json.dumps({
        "id": "resp_fixture", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
        "output": output, "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        **({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}} if truncated else {}),
    })


class ResponsesCodingScript(replacement.CodingScript):
    def answer(self, body):
        if body.get("stream") or body.get("store") is not False or body.get("previous_response_id"):
            raise ValueError("Expected a buffered, locally replayable Responses request")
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
        return super().answer({**body, "messages": messages})


def configure_responses(root, endpoint):
    env, _ = replacement.configure("wairu", root, endpoint)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", OPENAI_API_KEY=replacement.KEY,
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        'default_provider="deepseek"', 'default_provider="unavailable-startup"',
    ).replace('[providers.deepseek]', '[providers.openai]').replace(
        f'api_key="{replacement.KEY}"\n', "",
    ).replace('thinking="disabled"', 'responses_api="auto"') + (
        '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n'
    ))
    return env, profile


def test_installed_responses_replays_native_feedback_after_a_pending_approval_restart(tmp_path, monkeypatch):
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
    script = ResponsesCodingScript("wairu", workspace)
    captures = tmp_path / "traces"
    captures.mkdir()
    with replacement.serve(script, responses=responses_completion) as endpoint:
        env, profile = configure_responses(tmp_path, endpoint)
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--session", "owner", "--trace-dir", str(captures)],
                  env, workspace, 90, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model openai:{MODEL}\r".encode())
            peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 2 and (workspace / "quote.py").read_text() == replacement.ORIGINAL
            peer.kill()

        with Peer([*command, "--resume", "owner"], env, workspace, 90, tmp_path / "resume.log") as peer:
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 2 and not executions.exists()
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            assert (workspace / "quote.py").read_text() == replacement.EXPECTED and not executions.exists()
            peer.send(b"/allow 2\r")
            peer.terminal(replacement.FINAL.encode())
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and script.checks == list(replacement.MAIN_STEPS)
    assert [request["path"] for request in script.requests] == ["/v1/responses"] * 4
    assert executions.read_text().splitlines() == ["verified"]
    undo = ".wairu/undo/1-edit_file"
    result = replacement.grade(workspace, baseline, expected_artifacts=[
        "verifier-count", ".wairu", ".wairu/undo", undo, f"{undo}/meta.json", f"{undo}/pre_image",
    ])
    assert result["scoped_exact_edit"] and result["held_out_pass"], result["changed"]
    assert all(b"fixture-opaque-" not in log.read_bytes() for log in tmp_path.glob("*.log"))
    [capture] = captures.glob("*.jsonl")
    assert b"fixture-opaque-" not in capture.read_bytes()
    journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
    [turn] = journal.streams(str(workspace), "coding")
    events = journal.events(str(workspace), "coding", turn["id"])
    assert sum(event["kind"] == "effect.started" for event in events) == 3
    assert all("stream" not in event["body"]["completion"]
               for event in events if event["kind"] == "attempt.started")


def test_incomplete_responses_edit_never_becomes_a_tool_proposal(tmp_path, monkeypatch):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    script = ResponsesCodingScript("wairu", workspace)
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
