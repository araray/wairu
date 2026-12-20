# tests/cli/test_headless.py
"""CLI tests for local inspection and headless mode: wairu -p/--print (F11).

Uses the shared MockLLMCore double (tests/conftest.py) and patches the
two module-level indirection points in print_cmd (``_create_llmcore``
and ``_load_tools``) so no real provider or plugin loading is involved.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.plugins.base import ToolDefinition

runner = CliRunner()


@pytest.mark.parametrize("budget_flag", ["--budget", "--council-budget"])
def test_headless_private_council_requires_a_named_budget(monkeypatch, budget_flag):
    from wairu.cli.commands import print_cmd

    calls = []
    monkeypatch.setattr(print_cmd, "print_command", lambda **options: calls.append(options) or 0)
    flags = ["--print", "Review this decision", "--council-preset", "release"]
    rejected = runner.invoke(app, flags)
    assert rejected.exit_code == 2 and not calls
    result = runner.invoke(app, [*flags, budget_flag, "release-limit", "--allowed-tools", "agent_council"])
    assert result.exit_code == 0, result.output
    [opts] = calls
    assert opts["record_turn"] is True and opts["council_preset"] == "release"
    assert opts[budget_flag.removeprefix("--").replace("-", "_")] == "release-limit"
    assert opts["allowed_tools"] == "agent_council"


def test_local_swarm_listing_does_not_load_model_runtime(tmp_path):
    script = """
import sys
from typer.testing import CliRunner
from wairu.cli.main import app

result = CliRunner().invoke(app, ["swarm", "list"])
assert result.exit_code == 0 and result.stdout.strip() == "[]", result.output
assert "llmcore" not in sys.modules
assert "wairu.repl.session" not in sys.modules
"""
    env = {**os.environ, "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
           "XDG_DATA_HOME": str(tmp_path / "data")}
    result = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_headless_and_watch_link_compaction_and_tools_to_the_request():
    from io import StringIO

    from wairu.cli.headless_jsonl import HeadlessJsonl
    from wairu.cli.turn_watch import _WatchFrames, format_watch_record

    rows = (
        ("context.pressure", {"outcome": "compacted", "summary_outcome": "validated",
                              "before_tokens": 900, "after_tokens": 440, "watermark_tokens": 800,
                              "handoff": {"summary": "private handoff"}}),
        ("attempt.started", {"step": 0, "pressure_sequence": 1, "instruction_sequence": 2}),
        ("attempt.settled", {"step": 0, "attempt_sequence": 2,
                             "calls": [{"id": "one", "name": "run_command", "arguments": "private arguments"}]}),
    )
    output = StringIO()
    headless, watch = HeadlessJsonl(output), _WatchFrames()
    text = []
    for seq, (kind, body) in enumerate(rows, 1):
        headless.receipt("f" * 32, kind, body, seq)
        frames = watch.consume({"at": f"2026-11-27T01:00:0{seq}+00:00", "seq": seq, "kind": kind, "body": body})
        text.append(format_watch_record({"type": "receipt", "sequence": seq, "events": frames}))
    pressure, start, _, proposal = map(json.loads, output.getvalue().splitlines())
    assert pressure["type"] == "context.pressure" and pressure["after_tokens"] == 440
    assert start["pressure_sequence"] == 1 and start["instruction_sequence"] == 2
    assert proposal["attempt_at"] == 2
    assert "compacted" in text[0] and "440 estimated tokens" in text[0]
    assert "private" not in output.getvalue() + "\n".join(text)


def test_turn_watch_keeps_approval_timing_across_a_cursor_and_reused_call_ids(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    journal = default_journal()
    turn = "9" * 32
    first = {"step": 0, "call_id": "reused"}
    second = {**first, "step": 1}
    finish = {"executed": True, "result": {"call_id": "reused", "tool_name": "run_command", "success": True,
                                           "result": {"returncode": 0, "stdout": "private shell result"}}}
    rows = (
        ("turn.opened", {"prompt": "private watch prompt"}),
        ("attempt.started", {"step": 0}),
        ("attempt.settled", {"step": 0, "calls": [{"id": "reused", "name": "run_command"}]}),
        ("approval.requested", {**first, "arguments": {"command": "private watch command"}}),
        ("approval.decided", {**first, "approved": True}),
        ("effect.started", first), ("tool.result", {**first, **finish}),
        ("attempt.started", {"step": 1}),
        ("attempt.settled", {"step": 1, "calls": [{"id": "reused", "name": "run_command"}]}),
        ("effect.started", second), ("tool.result", {**second, **finish}),
        ("turn.closed", {
            "answer": "private watch answer",
            "required_check": {"status": "superseded", "exit_code": 0, "result_sequence": 11,
                               "unconfirmed_edit_inputs": ["private watch input.py"]},
            "required_edits": {"status": "missing", "edits": [], "missing": ["private watch input.py"],
                               "unconfirmed": ["private watch input.py"]},
            "spec_verification": {"status": "unverified", "inputs_revision": "changed", "tasks_revision": "matched",
                                  "task_paths": ["private watch tasks.md"]},
        }),
    )
    with journal.transaction(write=True) as db:
        for index, (kind, body) in enumerate(rows):
            seq = journal.append_in_transaction(db, stream=turn, workspace=str(tmp_path), parent="parent", category="coding",
                                                expected_tail=index, command=str(index), kind=kind, body=body)
            db.execute("UPDATE events SET at=? WHERE stream=? AND seq=?", (f"2026-11-01T01:02:{index:02}+00:00", turn, seq))

    response = runner.invoke(app, ["turn", "watch", turn, "--after", "4", "--json"])
    assert response.exit_code == 0, response.output
    frames = [json.loads(line) for line in response.stdout.splitlines()]
    assert frames[0]["sequence"] == 5 and frames[0]["events"][0]["approval_wait_us"] == 1_000_000
    launched, again = [event for row in frames[:-1] for event in row["events"] if event["type"] == "tool.started"]
    assert launched["approval_to_effect_us"] == 1_000_000 and "approval_to_effect_us" not in again
    assert all(literal not in response.stdout for literal in ("private watch", "private shell result"))
    assert frames[-1]["state"] == "closed" and frames[-1]["through_seq"] == len(rows)
    assert frames[-1]["completion"] == {
        "required_check": {"status": "superseded", "exit_code": 0, "result_sequence": 11},
        "required_edits": {"status": "missing", "edits_count": 0, "missing_count": 1, "unconfirmed_count": 1},
        "spec_verification": {"status": "unverified", "inputs_revision": "changed", "tasks_revision": "matched",
                              "tracking_file_count": 1},
    }


def test_watch_once_labels_a_saved_unsettled_provider_checkpoint_as_idle(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.recorded_provider import _record, _record_first_stream_text

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal = default_journal()
    workspace, turn = str(tmp_path), "e" * 32
    identity = {"workspace": workspace, "stream": turn, "parent": "parent", "category": "coding"}
    journal.append(**identity, expected_tail=0, command="open", kind="turn.opened", body={})
    at = journal.append(**identity, expected_tail=1, command="request", kind="attempt.started", body={"step": 0})
    _record(journal, workspace, turn, at, {
        "step": 0, "attempt_sequence": at, "capture_open": True, "observed_routes": 1,
        "routes": [{"instance": "openrouter", "model": "mock", "outcome": "unconfirmed",
                    "phases": [{"phase": "resolved", "elapsed_ns": 0}, {"phase": "adapter_entered", "elapsed_ns": 20}]}],
    })
    _record_first_stream_text(journal, workspace, turn, at, 123_000_000, category="coding")
    args = ["turn", "watch", turn, "--after", str(at), "--once", "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    pending, state = [json.loads(line) for line in result.stdout.splitlines()]
    assert pending["type"] == "watch.model" and pending["attempt_at"] == at
    assert pending["provider_phase"] == "adapter_entered" and pending["first_visible_ms"] == 123
    assert pending["coordinator_active"] is False and state["state"] == "idle"
    journal.append(**identity, expected_tail=at, command="settled", kind="attempt.settled",
                   body={"step": 0, "attempt_sequence": at, "calls": []})
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and all(json.loads(line)["type"] != "watch.model" for line in result.stdout.splitlines())


def test_turn_watch_validates_every_capture_against_the_observed_journal(tmp_path, monkeypatch):
    from tests.unit.test_trace import write_provider_trace
    from wairu.sessions.journal import default_journal

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    journal = default_journal()
    turn = "9" * 32
    scope = {"workspace": str(tmp_path), "stream": turn, "parent": "parent", "category": "coding"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened", body={})
    at = journal.append(**scope, expected_tail=1, command="start", kind="attempt.started", body={"step": 0})
    linked, other_step, other_turn = [tmp_path / f"capture {number}.jsonl" for number in range(3)]
    write_provider_trace(linked, turn_id=turn, model_start=(0, at))
    write_provider_trace(other_step, turn_id=turn, model_start=(1, at))
    write_provider_trace(other_turn, turn_id="8" * 32, model="foreign-route", model_start=(0, at))

    monkeypatch.setattr("wairu.sessions.trace_follow._RECORDS_PER_POLL", 2)
    response = runner.invoke(app, ["turn", "watch", turn, "--after", str(at), "--once", "--json",
                                   "--capture", str(linked), "--capture", str(other_step), "--capture", str(other_turn)])
    assert response.exit_code == 0, response.output
    frames = [json.loads(line) for line in response.stdout.splitlines()]
    expected = ["attempt.started", "provider.observation", "provider.observation", "provider.observation"]
    linked_rows = [row for row in frames if row["type"] == "watch.trace" and row["capture"] == 1]
    assert [row["trace"]["type"] for row in linked_rows] == expected
    assert all(row["attempt_at"] == at and row["link"] == "verified" for row in linked_rows)
    unlinked_rows = [row for row in frames if row["type"] == "watch.trace" and row["capture"] == 2]
    assert [row["trace"]["type"] for row in unlinked_rows] == expected
    assert all("attempt_at" not in row and row["link"] == "unavailable" for row in unlinked_rows)
    assert frames[-1]["capture"] == 3 and frames[-1]["state"] == "unavailable"
    assert all(private not in response.stdout for private in ("foreign-route", "private and unrecognized"))
    assert not any(row["type"] == "receipt" for row in frames)


def test_turn_watch_waits_for_the_request_receipt_before_publishing_its_trace(tmp_path, monkeypatch):
    from tests.unit.test_trace import write_provider_trace
    from wairu.cli.turn_watch import watch_turn
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(tmp_path / "journal")
    turn = "9" * 32
    scope = {"workspace": str(tmp_path), "stream": turn, "parent": "parent", "category": "coding"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened", body={})
    path = tmp_path / "capture.jsonl"
    write_provider_trace(path, turn_id=turn, model_start=(0, 2))
    frames = []

    def commit_request_and_close(_interval):
        assert not any(row["type"].startswith("watch.trace") for row in frames)
        journal.append(**scope, expected_tail=1, command="start", kind="attempt.started", body={"step": 0})
        journal.append(**scope, expected_tail=2, command="done", kind="turn.closed", body={})

    monkeypatch.setattr("wairu.cli.turn_watch.time.sleep", commit_request_and_close)
    watch_turn(journal, str(tmp_path), turn, frames.append, captures=[path])
    request = next(index for index, row in enumerate(frames) if row["type"] == "receipt" and row["sequence"] == 2)
    trace = next(index for index, row in enumerate(frames) if row["type"] == "watch.trace")
    assert request < trace and frames[trace]["link"] == "verified"
    assert frames[-1]["type"] == "watch.trace_state" and frames[-1]["state"] == "closed"


def test_watch_reports_each_pending_tool_stage_at_its_own_receipt(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    journal = default_journal()
    turn = "4" * 32
    scope = {"workspace": str(tmp_path), "stream": turn, "parent": "parent", "category": "coding"}
    coordinates = {"step": 0, "call_id": "one"}
    rows = (
        ("turn.opened", {}, None),
        ("attempt.started", {"step": 0}, None),
        ("attempt.settled", {"step": 0, "calls": [{"id": "one", "name": "run_command"}]}, "proposed"),
        ("approval.requested", {**coordinates, "arguments": {"command": "private approval arguments"}}, "awaiting_approval"),
        ("approval.decided", {**coordinates, "approved": True}, "awaiting_effect"),
        ("effect.started", coordinates, "awaiting_result"),
        ("tool.result", {**coordinates, "executed": True, "result": {"call_id": "one", "tool_name": "run_command",
                                                                    "success": True, "result": {"returncode": 0}}}, None),
    )
    for tail, (kind, body, expected) in enumerate(rows):
        sequence = journal.append(**scope, expected_tail=tail, command=str(tail), kind=kind, body=body)
        if tail < 2:
            continue
        result = runner.invoke(app, ["turn", "watch", turn, "--once", "--after", str(sequence), "--json"])
        assert result.exit_code == 0, result.output
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        if expected is None:
            assert frames == [{"schema": "wairu.turn.watch.v1", "turn_id": turn, "type": "watch.state",
                               "through_seq": sequence, "state": "idle"}]
            continue
        checkpoint, state = frames
        [pending] = checkpoint["pending"]
        assert pending["stage"] == expected and pending["stage_at"] == sequence and pending["name"] == "run_command"
        assert pending["stage_age_us"] >= 0 and checkpoint["coordinator_active"] is False and state["state"] == "idle"
        assert "private approval arguments" not in result.stdout


EXECUTED_SHELL = {"name": "run_command", "approved": True, "ok": True, "exit_code": 0, "timed_out": False}


def make_tool(
    name: str = "run_command",
    risk_level: str = "high",
    requires_approval: bool = True,
    *,
    returncode: int = 0,
    timed_out: bool = False,
) -> tuple[ToolDefinition, list[dict[str, Any]]]:
    """Build a stub tool; returns (definition, recorded handler calls)."""
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"stdout": "file-a\nfile-b", "returncode": returncode, "timed_out": timed_out}

    tool = ToolDefinition(
        name=name,
        description="Stub command runner",
        parameters={"command": {"type": "string"}},
        handler=handler,
        requires_approval=requires_approval,
        risk_level=risk_level,
    )
    return tool, calls


@contextlib.contextmanager
def headless_env(monkeypatch: Any, llm: Any, tools: list[ToolDefinition]):
    """Patch print_cmd's llmcore/tool wiring to the given doubles."""
    import wairu.cli.commands.print_cmd as print_cmd

    async def fake_create(config: Any, provider: Any, model: Any, **_kwargs: Any) -> Any:
        return llm

    async def fake_load(
        llmcore: Any, session_id: str, **_kwargs: Any
    ) -> tuple[Any, list[ToolDefinition]]:
        return None, tools

    monkeypatch.setattr(print_cmd, "_create_llmcore", fake_create)
    monkeypatch.setattr(print_cmd, "_load_tools", fake_load)
    yield


class TestHeadlessOutput:
    def test_zero_tool_rounds_advertises_no_tools(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore(first_text="Chat only.")
        tool, calls = make_tool()
        chat = llm.chat

        async def check_tools(**kwargs):
            assert kwargs.get("tools") is None
            return await chat(**kwargs)

        monkeypatch.setattr(llm, "chat", check_tools)
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "Read the workspace", "--max-tool-rounds", "0", "--output-format", "json"])
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout)["tool_calls"] == []
        assert llm.call_count == 1 and not calls

    def test_text_output(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore(final_text="All done.")
        tool, calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "list the files"])
        assert result.exit_code == 0
        assert "All done." in result.stdout
        # High-risk gated tool with no allow-list: denied, never executed.
        assert calls == []

    def test_json_output_shape(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore(final_text="All done.")
        tool, _calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "list the files", "--output-format", "json"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["response"] == "All done."
        assert payload["session_id"].startswith("headless-")
        assert payload["turns"] == 1
        assert payload["tokens_used"] == 0
        assert payload["tool_calls"] == []

    @pytest.mark.parametrize("output_format", ["text", "json", "jsonl"])
    def test_blank_answer_after_tool_result_is_incomplete(self, monkeypatch, make_mock_llmcore, output_format):
        llm = make_mock_llmcore(final_text=" \n")
        tool, calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, [
                "-p", "List the files", "--allowed-tools", "run_command", "--output-format", output_format,
            ])

        assert result.exit_code == 8, result.output
        assert "The model returned no visible response" in result.stderr
        assert len(calls) == 1 and llm.call_count == 2
        if output_format == "text":
            assert not result.stdout.strip()
            return
        payload = json.loads(result.stdout.splitlines()[-1])
        if output_format == "jsonl":
            assert payload["type"] == "result" and payload["status"] == "incomplete"
            payload = payload["result"]
        assert payload["response"] == ""
        assert payload["completion_issue"] == "empty_response"
        assert payload["tool_calls"] == [EXECUTED_SHELL]

    def test_jsonl_unrecorded_turn_keeps_incidental_output_out_of_the_stream(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore(final_text="All done.")
        tool, calls = make_tool()
        chat = llm.chat

        async def noisy_provider(*args, **kwargs):
            print("plugin startup chatter")
            return await chat(*args, **kwargs)

        monkeypatch.setattr(llm, "chat", noisy_provider)
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "full prompt", "--output-format", "jsonl"])
        assert result.exit_code == 0, (result.stdout, result.stderr)
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        assert [frame["seq"] for frame in frames] == list(range(1, len(frames) + 1))
        assert {frame["version"] for frame in frames} == {1}
        assert frames[0]["type"] == "start"
        assert [frame for frame in frames if frame["type"] == "result"] == [frames[-1]]
        assert frames[-1]["result"]["response"] == "All done."
        assert not any(frame["type"] == "tool.activity" for frame in frames)
        assert "full prompt" not in result.stdout
        assert "plugin startup chatter" in result.stderr
        assert calls == []

    def test_jsonl_terminates_on_empty_prompt(self):
        result = runner.invoke(app, ["-p", "-", "--output-format", "jsonl"], input="")
        assert result.exit_code == 1
        start, terminal = map(json.loads, result.stdout.splitlines())
        assert start == {"version": 1, "seq": 1, "type": "start", "mode": "print"}
        assert terminal == {"version": 1, "seq": 2, "type": "result", "status": "error", "exit_code": 1}
        assert "empty prompt" in result.stderr

    def test_jsonl_reports_invalid_structured_output_after_one_repair(self, tmp_path, monkeypatch, make_mock_llmcore):
        schema = tmp_path / "answer.json"
        schema.write_text('{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}')
        llm = make_mock_llmcore(
            first_text='{"ok":"secret invalid draft"}',
            final_text='{"ok":true,"ok":false}',
            tool_call_response={"message": {"role": "assistant", "content": ""}},
        )
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["-p", "review", "--response-schema", str(schema), "--output-format", "jsonl"])
        assert result.exit_code == 4, (result.stdout, result.stderr, result.exception)
        start, terminal = map(json.loads, result.stdout.splitlines())
        assert start["type"] == "start" and terminal["status"] == "invalid_response"
        assert terminal["result"]["response_validation"] == {
            "status": "invalid_response", "reason": "invalid_json", "repair_attempts": 1,
            "schema_sha256": terminal["result"]["response_validation"]["schema_sha256"],
        }
        assert terminal["result"]["response"] == ""
        assert "structured_response" not in terminal["result"]
        assert "secret invalid draft" not in result.stdout
        assert llm.call_count == 2

    def test_schema_reference_is_checked_before_the_first_chat(self, tmp_path, monkeypatch, make_mock_llmcore):
        schema = tmp_path / "answer.json"
        schema.write_text('{"anyOf":[{"type":"string"},{"$ref":"https://example.invalid/never-read"}]}')
        llm = make_mock_llmcore()
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["-p", "review", "--response-schema", str(schema), "--output-format", "jsonl"])
        assert result.exit_code == 1
        assert json.loads(result.stdout.splitlines()[-1])["status"] == "error"
        assert "references must stay within the supplied document" in result.stderr
        assert llm.call_count == 0

    def test_valid_scalar_and_local_reference_need_no_repair(self, tmp_path, monkeypatch, make_mock_llmcore):
        schema = tmp_path / "answer.json"
        schema.write_text('{"$defs":{"empty":{"type":"null"}},"$ref":"#/$defs/empty"}')
        llm = make_mock_llmcore(
            first_text="null", tool_call_response={"message": {"role": "assistant", "content": "null"}},
        )
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["-p", "review", "--response-schema", str(schema), "--output-format", "json"])
        assert result.exit_code == 0, (result.stdout, result.stderr)
        payload = json.loads(result.stdout)
        assert payload["structured_response"] is None and payload["response"] == "null"
        assert payload["response_validation"]["status"] == "valid"
        assert payload["response_validation"]["repair_attempts"] == 0 and llm.call_count == 1

    def test_stdin_prompt_via_dash(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()
        tool, _calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "-"], input="prompt from stdin")
        assert result.exit_code == 0
        assert llm.chat_messages[0] == "prompt from stdin"

    def test_piped_stdin_appended_to_prompt(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()
        tool, _calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "review this diff"], input="diff --git a b")
        assert result.exit_code == 0
        assert llm.chat_messages[0] == "review this diff\n\ndiff --git a b"


class TestHeadlessApprovalPolicy:
    def test_allowed_tools_approves_gated_tool(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()
        tool, calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(
                app,
                ["-p", "list files", "--allowed-tools", "run_command", "--output-format", "json"],
            )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["tool_calls"] == [EXECUTED_SHELL]
        assert calls == [{"command": "ls -la", "timeout": 10}]

    def test_default_mode_approves_low_risk(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()
        tool, calls = make_tool(risk_level="low")
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["-p", "list files", "--output-format", "json"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["tool_calls"] == [EXECUTED_SHELL]
        assert len(calls) == 1

    def test_approve_all_mode(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()
        tool, calls = make_tool()
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(
                app,
                ["-p", "list files", "--permission-mode", "approve-all", "--output-format", "json"],
            )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["tool_calls"] == [EXECUTED_SHELL]
        assert len(calls) == 1

    def test_deny_all_mode_overrides_allowed_tools(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()
        tool, calls = make_tool(risk_level="low")
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(
                app,
                [
                    "-p",
                    "list files",
                    "--allowed-tools",
                    "run_command",
                    "--permission-mode",
                    "deny-all",
                    "--output-format",
                    "json",
                ],
            )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["tool_calls"] == []
        assert calls == []

    def test_headless_catalog_keeps_ungated_tools_when_approval_is_disabled(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore(first_text="Cannot run that tool.", final_text="Cannot run that tool.")
        tool, calls = make_tool()
        reader, read_calls = make_tool(name="local_reader", requires_approval=False)
        catalogs = []
        chat = llm.chat

        async def capture_tools(*args, **kwargs):
            catalogs.append([item.name for item in kwargs.get("tools") or ()])
            return await chat(*args, **kwargs)

        monkeypatch.setattr(llm, "chat", capture_tools)
        with headless_env(monkeypatch, llm, [tool, reader]):
            result = runner.invoke(
                app, ["-p", "list files", "--permission-mode", "deny-all"]
            )
        assert result.exit_code == 0
        assert "Cannot run that tool." in result.stdout
        assert "local_reader" in catalogs[0] and "run_command" not in catalogs[0]
        assert not calls and not read_calls


class TestHeadlessHooks:
    """[wairu.hooks] must guard headless tool execution too (F3)."""

    def test_pre_tool_hook_blocks_tool(self, monkeypatch, make_mock_llmcore, tmp_path):
        llm = make_mock_llmcore()
        tool, calls = make_tool(risk_level="low")  # default mode auto-approves
        cfg = tmp_path / "config.toml"
        cfg.write_text('[wairu.hooks]\npre_tool = "exit 1"\n')
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(
                app,
                ["--config", str(cfg), "-p", "list files", "--output-format", "json"],
            )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        # Approved by policy, but vetoed by the pre_tool guard: never
        # executed (and hence absent from the executed-tools summary).
        assert calls == []
        assert payload["tool_calls"] == []

    def test_pre_tool_hook_allows_on_zero_exit(self, monkeypatch, make_mock_llmcore, tmp_path):
        llm = make_mock_llmcore()
        tool, calls = make_tool(risk_level="low")
        cfg = tmp_path / "config.toml"
        cfg.write_text('[wairu.hooks]\npre_tool = "exit 0"\n')
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(
                app,
                ["--config", str(cfg), "-p", "list files", "--output-format", "json"],
            )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert len(calls) == 1
        assert payload["tool_calls"] == [EXECUTED_SHELL]

    def test_session_start_hook_fires(self, monkeypatch, make_mock_llmcore, tmp_path):
        llm = make_mock_llmcore(first_text="Hello.", tool_call_response={
            "message": {"role": "assistant", "content": "Hello."},
        })
        marker = tmp_path / "started"
        cfg = tmp_path / "config.toml"
        cfg.write_text(f'[wairu.hooks]\nsession_start = "touch {marker}"\n')
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["--config", str(cfg), "-p", "hello"])
        assert result.exit_code == 0
        assert marker.exists()

    def test_no_hooks_section_runs_without_runner(self, monkeypatch, make_mock_llmcore, tmp_path):
        llm = make_mock_llmcore()
        tool, calls = make_tool(risk_level="low")
        cfg = tmp_path / "config.toml"
        cfg.write_text("[wairu]\n")
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(app, ["--config", str(cfg), "-p", "list files"])
        assert result.exit_code == 0
        assert len(calls) == 1


class TestHeadlessExitCodes:
    def test_llmcore_unavailable_exits_3(self, monkeypatch):
        import wairu.cli.commands.print_cmd as print_cmd

        async def fake_create(config: Any, provider: Any, model: Any, **_kwargs: Any) -> Any:
            raise ImportError("No module named 'llmcore'")

        monkeypatch.setattr(print_cmd, "_create_llmcore", fake_create)
        result = runner.invoke(app, ["-p", "hello"])
        assert result.exit_code == 3

    def test_llmcore_none_exits_3(self, monkeypatch):
        import wairu.cli.commands.print_cmd as print_cmd

        async def fake_create(config: Any, provider: Any, model: Any, **_kwargs: Any) -> Any:
            return None

        monkeypatch.setattr(print_cmd, "_create_llmcore", fake_create)
        result = runner.invoke(app, ["-p", "hello"])
        assert result.exit_code == 3

    def test_turn_failure_exits_1(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore()

        async def boom(**kwargs: Any) -> str:
            raise RuntimeError("kaboom")

        llm.chat = boom  # type: ignore[method-assign]
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["-p", "hello"])
        assert result.exit_code == 1

    def test_invalid_output_format_exits_1(self, monkeypatch, make_mock_llmcore):
        with headless_env(monkeypatch, make_mock_llmcore(), []):
            result = runner.invoke(app, ["-p", "hello", "--output-format", "yaml"])
        assert result.exit_code == 1

    def test_invalid_permission_mode_exits_1(self, monkeypatch, make_mock_llmcore):
        with headless_env(monkeypatch, make_mock_llmcore(), []):
            result = runner.invoke(app, ["-p", "hello", "--permission-mode", "yolo"])
        assert result.exit_code == 1

    def test_empty_prompt_exits_1(self, monkeypatch, make_mock_llmcore):
        with headless_env(monkeypatch, make_mock_llmcore(), []):
            result = runner.invoke(app, ["-p", "-"], input="")
        assert result.exit_code == 1

    def test_print_with_subcommand_exits_1(self):
        result = runner.invoke(app, ["-p", "hello", "status"])
        assert result.exit_code == 1

    def test_invalid_engine_exits_1(self, monkeypatch, make_mock_llmcore):
        with headless_env(monkeypatch, make_mock_llmcore(), []):
            result = runner.invoke(app, ["-p", "hello", "--engine", "warp"])
        assert result.exit_code == 1


class TestHeadlessEngine:
    """F4 x F11: headless --engine {lite,darwin,auto} routing."""

    def test_lite_json_reports_engine(self, monkeypatch, make_mock_llmcore):
        """The lite JSON payload now carries engine='lite'."""
        llm = make_mock_llmcore(first_text="ok", tool_call_response={
            "message": {"role": "assistant", "content": "ok"},
        })
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["-p", "hi", "--output-format", "json"])
        assert result.exit_code == 0
        assert json.loads(result.stdout)["engine"] == "lite"

    def test_default_engine_is_lite(self, monkeypatch, make_mock_llmcore):
        """No --engine and no config → lite (never darwin)."""
        import wairu.cli.commands.print_cmd as print_cmd

        assert print_cmd._resolve_headless_engine("lite", "hi") == "lite"
        assert print_cmd._resolve_headless_engine("darwin", "hi") == "darwin"

    @pytest.mark.parametrize("output_format", ["json", "jsonl"])
    def test_darwin_json_shape(self, monkeypatch, make_mock_llmcore, output_format):
        """--engine darwin routes to the cognitive-cycle runner and reports
        darwin diagnostics (iterations, terminal_mode) in the JSON."""
        from wairu.sessions.darwin_headless import DarwinHeadlessResult

        async def fake_darwin(**kwargs: Any) -> DarwinHeadlessResult:
            return DarwinHeadlessResult(
                response="The answer is 391.",
                iterations=2,
                terminal_mode="converged",
                termination_reason="finish_tool",
                tool_calls=[{"name": "run_command", "approved": True, "ok": True}],
            )

        monkeypatch.setattr(
            "wairu.sessions.darwin_headless.run_headless_darwin_turn", fake_darwin
        )
        with headless_env(monkeypatch, make_mock_llmcore(), []):
            result = runner.invoke(
                app, ["-p", "17*23?", "--engine", "darwin", "--output-format", output_format]
            )
        assert result.exit_code == 0
        if output_format == "jsonl":
            start, terminal = map(json.loads, result.stdout.splitlines())
            assert (start["type"], terminal["type"], terminal["exit_code"]) == ("start", "result", 0)
            payload = terminal["result"]
        else:
            payload = json.loads(result.stdout)
        assert payload["engine"] == "darwin"
        assert payload["iterations"] == 2
        assert payload["terminal_mode"] == "converged"
        assert payload["termination_reason"] == "finish_tool"
        assert "391" in payload["response"]

    @pytest.mark.parametrize(
        ("output_format", "crash", "returncode", "timed_out"),
        [("json", False, 0, False), ("jsonl", True, 7, False), ("jsonl", True, -1, True),
         ("text", True, 0, False)],
    )
    def test_interrupted_darwin_never_replays_tool(
        self, monkeypatch, make_mock_llmcore, output_format, crash, returncode, timed_out,
    ):
        from llmcore.config.agents_config import AgentsConfig

        tool, calls = make_tool(returncode=returncode, timed_out=timed_out)
        handlers = {}

        def register_tool(definition, key, handler, metadata=None):
            handlers[definition.name] = handler

        async def run_streaming(**kwargs):
            result = await handlers["run_command"](command="record this once")
            assert result["returncode"] == returncode and result["timed_out"] is timed_out
            if crash:
                raise RuntimeError("internal provider details")
            yield SimpleNamespace(
                iteration=2, is_final=True, termination_reason="human_approval_required"
            )

        manager = SimpleNamespace(
            _tool_manager=SimpleNamespace(register_runtime_tool=register_tool),
            single_agent=SimpleNamespace(
                cognitive_cycle=SimpleNamespace(run_streaming=run_streaming, agents_config=AgentsConfig())
            ),
        )
        llm = make_mock_llmcore(final_text="lite answered.")
        llm.create_enhanced_agent_manager = lambda: manager
        with headless_env(monkeypatch, llm, [tool]):
            result = runner.invoke(
                app,
                [
                    "-p", "hi", "--engine", "darwin", "--permission-mode", "approve-all",
                    "--output-format", output_format,
                ],
            )
        assert result.exit_code == 1, (result.stdout, result.stderr)
        assert llm.call_count == 0
        assert calls == [{"command": "record this once"}]
        assert "internal provider details" not in result.output
        expected = {**EXECUTED_SHELL, "ok": returncode == 0, "exit_code": returncode, "timed_out": timed_out}
        if output_format == "text":
            assert not result.stdout
            assert "Check for effects from this turn before retrying" in result.stderr
            return
        if output_format == "jsonl":
            start, activity, terminal = map(json.loads, result.stdout.splitlines())
            assert (start["type"], terminal["type"], terminal["exit_code"]) == ("start", "result", 1)
            assert activity == {"version": 1, "seq": 2, "type": "tool.activity", "status": "error", **expected}
            payload = terminal["result"]
        else:
            payload = json.loads(result.stdout)
        assert payload["engine"] == "darwin"
        assert payload["terminal_mode"] == "interrupted"
        assert payload["response"] == ""
        assert payload["tool_calls"] == [expected]
        assert "Check for effects from this turn before retrying" in payload["error"]
        if not crash:
            assert payload["iterations"] == 2
            assert payload["termination_reason"] == "human_approval_required"

    def test_darwin_unavailable_falls_back_to_lite(self, monkeypatch, make_mock_llmcore):
        llm = make_mock_llmcore(first_text="lite fallback.", tool_call_response={
            "message": {"role": "assistant", "content": "lite fallback."},
        })
        llm.create_enhanced_agent_manager = lambda: SimpleNamespace(single_agent=object())
        with headless_env(monkeypatch, llm, []):
            result = runner.invoke(app, ["-p", "hi", "--engine", "darwin"])
        assert result.exit_code == 0
        assert "lite fallback." in result.stdout
