"""Exercise headless context recovery through the public recorded CLI."""

import asyncio
import json
import multiprocessing
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from base64 import b64decode
from pathlib import Path
from threading import Lock
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from tests.integration.test_interactive_handoff import _command
from tests.integration.test_process_jobs import until
from tests.integration.test_shared_spending import create
from tests.integration.test_shared_spending import routes as sdk_routes
from wairu.sessions.journal import JournalWriter

routes = sdk_routes


@pytest.mark.parametrize("retain", [True, False], ids=["retained", "opt-out"])
def test_failed_scoped_checkpoint_guidance_survives_a_read_and_restart(tmp_path, retain):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "answer.txt"
    target.write_text("before\n")
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        "value = Path('answer.txt').read_text()\n"
        "with Path('checks').open('a') as record: record.write(value)\n"
        "raise SystemExit(0 if value == 'after\\n' else 7)\n"
    )
    verifier = f"{shlex.quote(sys.executable)} -B verify.py"
    hint = "The required check already failed and only verified reads followed it."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            if step == 0:
                return "checkpoint", "run_command", {"command": verifier}
            if step == 1:
                assert "Exit code: 7" in fixture.native_feedback(messages, "checkpoint")[-1][1]
                return "inspect", "read_file_lines", {"path": "answer.txt"}
            if step == 2:
                assert fixture.native_feedback(messages, "inspect")[0] == ("call", "read_file_lines")
                assert (hint in messages[-1]["content"]) is retain
                return "repair", "patch_file", {"path": "answer.txt", "old_string": "before", "new_string": "after"}
            if step == 3:
                assert hint not in messages[-1]["content"] and target.read_text() == "after\n"
                return "verification", "run_command", {"command": verifier}
            assert step == 4 and "Exit code: 0" in fixture.native_feedback(messages, "verification")[-1][1]
            return "Repaired and verified."

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add_call
async def after_checkpoint(self, kind, step, wire_id, **body):
    await record(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and body['result']['tool_name'] == 'run_command':
        assert body['result']['result']['returncode'] == 7
        os._exit(73)

CodingReceipts.add_call = after_checkpoint
main()
"""
    entry = Path(sys.executable).with_name("wairu")
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        config = profile.read_text() + "check_after_rounds=0\nverifier_only_run_command=true\n"
        profile.write_text(config + f"retain_failed_check_guidance = {str(retain).lower()}\n")
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl"]
        initial = [*common, "--record-turn", "--model", f"deepseek:{fixture.MODEL}",
                   "--allowed-tools", "read_file_lines,patch_file,run_command", "--require-edit", "answer.txt",
                   "--require-check", verifier, "--reserve-check-round", "--max-tool-rounds", "4",
                   "-p", "Change answer.txt from before to after and verify it."]
        host = fixture.invoke(sys.executable, ["-B", "-c", cut, *initial], env, workspace, 40)
        assert host[0:2] == (73, False), (host[2], host[3], script.failures)
        assert (workspace / "checks").read_text() == "before\n"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(workspace), "coding")
        before = journal.events(str(workspace), "coding", turn["id"])
        assert before[0]["body"].get("retain_failed_check_guidance", False) is retain
        assert before[-1]["kind"] == "tool.result"

        profile.write_text(config + f"retain_failed_check_guidance = {str(not retain).lower()}\n")
        code, expired, output, diagnostics = fixture.invoke(
            entry, [*common, "--resume-turn", turn["id"]], env, workspace, 50,
        )
        assert (code, expired) == (0, False), (output, diagnostics, script.failures)
        result = json.loads(output.splitlines()[-1])["result"]
        assert result["required_check"]["status"] == "passed"
        assert journal.events(str(workspace), "coding", turn["id"])[:len(before)] == before
        assert not script.failures and len(script.requests) == 5
        assert (workspace / "checks").read_text() == "before\nafter\n"


@pytest.mark.parametrize("compact", [False, True], ids=["legacy-json", "compact-json"])
def test_native_numbered_feedback_keeps_source_and_cursor_after_restart(tmp_path, compact):
    import wairu
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    original = ['piece = "♞"  # retain quotes and indentation', '\treturn "é"', *[f"row {n}" for n in range(3, 14)]]
    (workspace / "source.py").write_text("\n".join(original) + "\n", encoding="utf-8")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.pages = []

        def answer(self, body):
            if len(self.requests) == 1:
                return "page-1", "read_file_lines", {"path": "source.py", "limit": 13, "max_chars": 61}
            messages = body["messages"]
            [call, reply] = fixture.native_feedback(messages, "page-1")
            assert call == ("call", "read_file_lines")
            first = json.loads(reply[1])
            assert first["lines"] == [f"1|{original[0]}", f"2|{original[1]}"]
            assert first["next_read"]["expected_revision"] == first["revision"]
            assert bool("\n" not in reply[1] and "♞" in reply[1]) is compact
            if len(self.requests) == 2:
                self.pages.append(reply[1])
                cues = [line for entry in messages for line in (entry.get("content") or "").splitlines()
                        if line.startswith("To continue, call read_file_lines with these continuation arguments: ")]
                [cue] = cues
                arguments = json.loads(cue.split("continuation arguments: ", 1)[1])
                assert arguments == {**first["next_read"], "path": "source.py"}
                return "page-2", "read_file_lines", arguments
            assert len(self.requests) == 3 and reply[1] == self.pages[0]
            [_, second] = fixture.native_feedback(messages, "page-2")
            page = json.loads(second[1])
            assert page["revision"] == first["revision"] and page["lines"][0] == "3|row 3"
            return "Read the numbered source and its continuation."

    hold = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add_call
async def cut(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and wire_id == 'page-1':
        os._exit(73)
CodingReceipts.add_call = cut
main()
"""
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu launcher")
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        base = profile.read_text()
        profile.write_text(base + f"compact_numbered_feedback={str(compact).lower()}\n")
        launch = [*flags[:2], "--allowed-tools", "read_file_lines", "--tool-scope", "read_file_lines",
                  "--engine", "lite", "--model", f"deepseek:{fixture.MODEL}", "--output-format", "jsonl"]

        def cli(argv, expected):
            result = subprocess.run(argv, cwd=workspace, env=env, text=True, capture_output=True, timeout=40)
            assert result.returncode == expected, (result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        cli([sys.executable, "-B", "-c", hold, *launch, "--record-turn", "-p", "Read the first two numbered source pages."], 73)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        assert turn.opened["compact_numbered_feedback"] is compact
        assert turn.opened["numbered_read_guidance"] == 2
        key = turn.call_key(0, "page-1")
        original_at = turn.result_sequences[key]
        assert bool(turn.results[key]["result"].get("compact_line_json")) is compact
        profile.write_text(base + f"compact_numbered_feedback={str(not compact).lower()}\nnumbered_page_guidance=false\n")
        frames = cli([str(entry), *launch, "--resume-turn", turn.id], 0)
        assert frames[-1]["status"] == "ok"
        turn.load()
        assert turn.result_sequences[key] == original_at
        assert len(turn.results) == 2 and not turn.approvals
        assert len(script.requests) == 3 and not script.failures


@pytest.mark.parametrize("mode", ["default", "disabled", "reactive"])
def test_headless_tool_annotations_compact_after_two_local_refusals(tmp_path, mode):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "verifier.py").write_text(
        'from pathlib import Path\n'
        'with Path("checks").open("a") as record: record.write("once\\n")\n'
        'print("start\\n" + "word " * 6000 + "MIDDLE" + "word " * 6000 + "\\nend")\n'
    )
    command = shlex.join([sys.executable, "-B", "verifier.py"])

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "verify", "run_command", {"command": command}
            assert len(self.requests) == 2
            [call, reply] = fixture.native_feedback(body["messages"], "verify")
            assert call == ("call", "run_command")
            assert "start" in reply[1] and "end" in reply[1]
            assert "MIDDLE" not in reply[1] and "Use read_tool_output with artifact" in reply[1]
            return "Verified the retained build output."

    host = """
import os
from pathlib import Path
from llmcore.memory.manager import MemoryManager
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

async def window(*args, **kwargs):
    return 3400 if Path('checks').exists() else 32000

save = CodingReceipts.add
async def record(self, kind, *args, **body):
    await save(self, kind, *args, **body)
    if kind == 'feedback.tool_schemas_compacted':
        os._exit(74)

MemoryManager._get_precise_context_length = window
CodingReceipts.add = record
next_main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        base = profile.read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"').replace(
            "[providers.deepseek]", "[providers.openrouter]",
        ) + "max_output_tokens=768\n"
        disabled = "compact_tool_annotations=false\n"
        if mode == "reactive":
            base += '\n[wairu.compaction]\nauto="literal"\nreactive=true\n'
        opted_out = base.replace("max_output_tokens=768\n", "max_output_tokens=768\n" + disabled)
        profile.write_text(opted_out if mode == "disabled" else base)
        args = [*flags[:2], "--output-format", "jsonl", "--allowed-tools", "run_command,read_tool_output",
                "--model", f"openrouter:{fixture.MODEL}"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", host, *args, "--record-turn", "-p", "Run the verifier and report its output."],
            env, workspace, 40,
        )
        assert not expired and len(script.requests) == 1, (output, error, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        assert (workspace / "checks").read_text() == "once\n"
        assert turn.rejections == {1: 2} and turn.compact_feedback, (output, error, turn.last_preflight)
        if mode == "disabled":
            assert code != 0 and b"context_feedback_overflow" in output, (output, error)
            assert "compact_tool_annotations" not in turn.opened and not turn.tool_schema_recovery
            return

        assert code == 74, (output, error, turn.last_preflight)
        assert turn.opened["compact_tool_annotations"] is True
        assert turn.reactive_context is (mode == "reactive")
        recovery = turn.tool_schema_recovery
        assert turn.compact_sequences[1] < recovery["preflight_sequence"] < recovery["sequence"]
        profile.write_text(opted_out)
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", host, *args, "--resume-turn", turn.id], env, workspace, 40,
        )
        assert code == 0 and not expired and not script.failures, (output, error, script.failures)
        assert b"Verified the retained build output." in output and len(script.requests) == 2
        assert (workspace / "checks").read_text() == "once\n"
        before, after = [{tool["function"]["name"]: tool["function"] for tool in req["body"]["tools"]}
                         for req in script.requests]
        assert list(before) == list(after) and {"run_command", "read_tool_output"} <= before.keys()
        assert before != after
        for name, original in before.items():
            shortened = after[name]
            assert original.keys() == shortened.keys()
            assert shortened["description"] == original["description"].partition(". ")[0] + (
                "." if ". " in original["description"] else ""
            )
            assert shortened["parameters"] == {
                **original["parameters"],
                "properties": {name: {k: v for k, v in field.items() if k != "description"}
                               for name, field in original["parameters"]["properties"].items()},
            }
        [attempt] = [entry for entry in journal.events(str(workspace), "coding", turn.id, after=recovery["sequence"])
                     if entry["kind"] == "attempt.started"]
        assert attempt["body"]["tool_schema_sequence"] == recovery["sequence"]


@pytest.mark.parametrize("keep_open", [None, False], ids=["default", "disabled"])
def test_recorded_lite_retains_wal_during_model_calls(tmp_path, keep_open):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    observed = []
    marker = tmp_path / "retention-active"
    probe = """\
from contextlib import asynccontextmanager
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal

original = SessionJournal.retain_wal

@asynccontextmanager
async def track(self, *, enabled=True):
    async with original(self, enabled=enabled):
        if enabled:
            active = Path("retention-active")
            active.touch()
            try:
                yield
            finally:
                active.unlink()
        else:
            yield

SessionJournal.retain_wal = track
main()
"""

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            observed.append(marker.is_file())
            return "Inspection complete."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if keep_open is False:
            with Path(flags[1]).open("a") as profile:
                profile.write("keep_journal_open=false\n")
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-B", "-c", probe, *flags], env, tmp_path, 40
        )

    assert (code, expired) == (0, False), (stdout, stderr)
    assert observed == [keep_open is not False] and not script.failures
    assert not marker.exists()
    [turn] = journal.streams(str(tmp_path), "coding")
    assert journal.events(str(tmp_path), "coding", turn["id"])[-1]["kind"] == "turn.closed"


@pytest.mark.parametrize(("text", "finish", "cut"), [
    ("The inspection is complete.", "stop", False),
    ("I inspected the first", "length", False),
    ("", "length", True),
])
def test_recorded_buffered_finish_survives_recovery(tmp_path, monkeypatch, text, finish, cut):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    complete = fixture.completion

    def buffered_completion(body, answer):
        mime, payload = complete(body, answer)
        assert mime == "application/json"
        reply = json.loads(payload)
        reply["choices"][0]["finish_reason"] = finish
        return mime, json.dumps(reply)

    monkeypatch.setattr(fixture, "completion", buffered_completion)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            return text

    crash = """\
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add
async def cut(self, kind, *args, **kwargs):
    if kind == "attempt.settled":
        os._exit(74)
    await original(self, kind, *args, **kwargs)
CodingReceipts.add = cut
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + 'stream_tools=false\n[wairu.plugins.files]\nallowed_dirs=["."]\n')
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", "read_file_lines"]
        initial = [*common, "--provider", "deepseek", "--model", fixture.MODEL, "--record-turn",
                   "-p", "Inspect the project and report the result."]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if cut:
            code, expired, stdout, stderr = fixture.invoke(sys.executable, ["-B", "-c", crash, *initial], env, workspace, 40)
            assert (code, expired) == (74, False), (stdout, stderr)
            [stream] = journal.streams(str(workspace), "coding")
            before = CodingReceipts(journal, str(workspace), stream["id"])
            before.load()
            assert before.recoverable_provider_attempt and not before.steps
            initial = [*common, "--resume-turn", before.id]

        code, expired, stdout, stderr = fixture.invoke(entry, initial, env, workspace, 40)
        assert (code, expired) == (8 if finish == "length" else 0, False), (stdout, stderr)
        frames = [json.loads(row) for row in stdout.splitlines()]
        [settled] = [row for row in frames if row["type"] == "model.settled"]
        assert settled["finish_reason"] == finish
        assert settled["recovered"] is cut
        result = frames[-1]["result"]
        assert result["response"] == text and result.get("output_truncated", False) is (finish == "length")
        turn = CodingReceipts(journal, str(workspace), result["turn_id"])
        turn.load()
        assert turn.steps[0]["buffered_finish_reason"] == finish
        assert "stream_finish_reason" not in turn.steps[0]
        reopened = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 40)
        assert reopened[:2] == (code, False), reopened
        replay = json.loads(reopened[2].splitlines()[-1])["result"]
        assert replay == result
        assert len(script.requests) == 1 and not script.failures


@pytest.mark.parametrize(("repair_finish", "crash_at"), [
    ("stop", None),
    ("stop", "response.repair_requested"),
    ("length", "attempt.settled"),
])
def test_structured_reply_cannot_accept_output_cutoff(tmp_path, monkeypatch, repair_finish, crash_at):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.py").write_text("value = 2\n")
    schema = workspace / "answer.schema.json"
    schema.write_text(json.dumps({"type": "object", "required": ["finding"],
                                  "properties": {"finding": {"type": "string"}}}))
    prefix = '{"finding":"Partially generated"}'
    completed = '{"finding":"The source sets value to 2."}'
    make_reply = fixture.completion

    def buffered_completion(body, answer):
        mime, payload = make_reply(body, answer)
        assert mime == "application/json"
        if answer in (prefix, completed):
            reply = json.loads(payload)
            reply["choices"][0]["finish_reason"] = "length" if answer == prefix else repair_finish
            payload = json.dumps(reply)
        return mime, payload

    monkeypatch.setattr(fixture, "completion", buffered_completion)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            feedback = [message for message in messages if message["role"] == "tool"]
            if not feedback:
                return "read-source", "read_file_lines", {"path": "answer.py"}
            assert len(feedback) == 1 and feedback[0]["tool_call_id"] == "read-source"
            assert "value = 2" in feedback[0]["content"]
            if len(self.requests) == 2:
                return prefix
            assert len(self.requests) == 3 and not body.get("tools")
            assert "output limit" in messages[-1]["content"]
            return completed

    crash = """\
import os, sys
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
target = sys.argv.pop(1)
original = CodingReceipts.add
async def cut(self, kind, *args, **kwargs):
    if target == "attempt.settled" == kind and kwargs.get("step") == 1:
        os._exit(74)
    await original(self, kind, *args, **kwargs)
    if target == "response.repair_requested" == kind:
        os._exit(74)
CodingReceipts.add = cut
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + 'stream_tools=false\n[wairu.plugins.files]\nallowed_dirs=["."]\n')
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", "read_file_lines"]
        start = [*common, "--provider", "deepseek", "--model", fixture.MODEL, "--record-turn",
                 "--response-schema", str(schema), "-p", "Inspect the value in answer.py and report a finding."]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if crash_at:
            code, expired, stdout, stderr = fixture.invoke(
                sys.executable, ["-B", "-c", crash, crash_at, *start], env, workspace, 45,
            )
            assert (code, expired) == (74, False), (stdout, stderr)
            assert len(script.requests) == 2
            [stream] = journal.streams(str(workspace), "coding")
            schema.unlink()
            start = [*common, "--resume-turn", stream["id"]]

        code, expired, stdout, stderr = fixture.invoke(entry, start, env, workspace, 45)
        failed = repair_finish == "length"
        assert (code, expired) == (4 if failed else 0, False), (stdout, stderr)
        frames = [json.loads(row) for row in stdout.splitlines()]
        result = frames[-1]["result"]
        assert frames[-1]["status"] == ("invalid_response" if failed else "ok")
        assert result["response_validation"]["repair_attempts"] == 1
        if failed:
            assert result["response_validation"]["reason"] == "output_limit"
            assert result["output_truncated"] and result["response"] == "" and "structured_response" not in result
        else:
            assert result["structured_response"] == json.loads(completed)
            assert not result.get("output_truncated")
        turn = CodingReceipts(journal, str(workspace), result["turn_id"])
        turn.load()
        assert turn.response_repair == {"step": 2, "reason": "output_limit"}
        assert len(turn.results) == 1 and not turn.steps[2]["calls"]
        assert turn.steps[1]["buffered_finish_reason"] == "length"
        assert turn.steps[2]["buffered_finish_reason"] == repair_finish
        if crash_at == "attempt.settled":
            assert any(row["type"] == "model.settled" and row["step"] == 1 and row["recovered"] for row in frames)
        reopened = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 45)
        assert reopened[:2] == (code, False), reopened
        assert json.loads(reopened[2].splitlines()[-1])["result"] == result
        assert len(script.requests) == 3 and not script.failures


@pytest.mark.parametrize("supported", [True, False])
def test_recorded_lite_reasoning_limit_survives_a_profile_change(tmp_path, monkeypatch, supported):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    complete = fixture.completion

    def limited_completion(body, answer):
        mime, content = complete(body, answer)
        if answer == "Partial":
            assert mime == "text/event-stream"
            content = content.replace('"finish_reason": "stop"', '"finish_reason": "length"')
        return mime, content

    monkeypatch.setattr(fixture, "completion", limited_completion)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert supported
            assert body["max_tokens"] == 320 and body["thinking_token_budget"] == 96
            assert not body.get("tools")
            if "Keep the user's requested format" in body["messages"][-1]["content"]:
                return '{"verified":true}'
            return "Partial"

    crash = """\
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
add = CodingReceipts.add
async def cut(self, kind, *args, **kwargs):
    await add(self, kind, *args, **kwargs)
    if kind == "attempt.settled" and kwargs.get("stream_finish_reason") == "length":
        os._exit(74)
CodingReceipts.add = cut
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        config = profile.read_text()
        provider = "vllm" if supported else "deepseek"
        if supported:
            config = config.replace('default_provider="deepseek"', 'default_provider="vllm"')
            config = config.replace("[providers.deepseek]", '[providers.vllm]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=65536')
            config = config.replace('thinking="disabled"\n', "")
        config += ("max_output_tokens=320\nreasoning_tokens=96\nstream_tools=true\n"
                   "[context_management]\nreserved_response_tokens=640\n")
        profile.write_text(config)
        common = ["--config", str(profile), "--engine", "lite", "--output-format", "jsonl"]
        initial = [*common, "--provider", provider, "--model", fixture.MODEL, "--record-turn",
                   "--max-tool-rounds", "0", "-p", "Return only a JSON object with the boolean field verified."]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if not supported:
            code, expired, stdout, stderr = fixture.invoke(entry, initial, env, workspace, 40)
            assert code != 0 and not expired and "cannot set a separate reasoning limit" in stderr.decode(), (stdout, stderr)
            assert not script.requests
            assert not journal.path.exists() or journal.streams(str(workspace), "coding") == []
            return

        code, expired, stdout, stderr = fixture.invoke(sys.executable, ["-B", "-c", crash, *initial], env, workspace, 40)
        assert (code, expired) == (74, False), (stdout, stderr)
        [turn] = journal.streams(str(workspace), "coding")
        opening = journal.events(str(workspace), "coding", turn["id"])[0]["body"]
        assert opening["reasoning_tokens"] == 96 and opening["max_output_tokens"] == 320
        assert opening["response_token_reserve"] == 640
        profile.write_text(config.replace("reasoning_tokens=96", "reasoning_tokens=400\nreserve_output_context=false")
                           .replace("reserved_response_tokens=640", "reserved_response_tokens=1200"))
        code, expired, stdout, stderr = fixture.invoke(entry, [*common, "--resume-turn", turn["id"]], env, workspace, 40)
        assert (code, expired) == (0, False), (stdout, stderr)
        frames = [json.loads(line) for line in stdout.splitlines()]
        assert frames[-1]["result"]["response"] == '{"verified":true}'
        assert [row["finish_reason"] for row in frames if row["type"] == "model.settled"] == ["length", "stop"]
        assert len(script.requests) == 2 and not script.failures
        settled = [row["body"] for row in journal.events(str(workspace), "coding", turn["id"])
                   if row["kind"] == "attempt.settled"]
        assert [row["headless_context_observation"]["reserved_response_tokens"] for row in settled] == [640, 640]
        code, expired, stdout, stderr = fixture.invoke(
            entry, ["--config", str(profile), "turn", "usage", turn["id"], "--json"], env, workspace, 40,
        )
        assert (code, expired) == (0, False), (stdout, stderr)
        usage = json.loads(stdout)
        assert usage["reasoning_tokens"] == 96 and usage["max_output_tokens"] == 320
        assert {row["metric"] for row in usage["rows"]} >= {"Requested output limit", "Requested reasoning limit"}


def test_pin_task_checks_the_guidance_limit_before_loading_a_provider(tmp_path, monkeypatch):
    from wairu.cli.commands import print_cmd
    from wairu.cli.main import app
    from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "profile.toml"
    config.write_text('[wairu.project]\nscoped_instructions=true\n')
    (tmp_path / "AGENTS.md").write_text("Required project guidance.")
    create_client = AsyncMock(side_effect=AssertionError("Should not load a provider"))
    monkeypatch.setattr(print_cmd, "_create_llmcore", create_client)
    result = CliRunner().invoke(app, ["--config", str(config), "--pin-task", "-p", "t" * MAX_GUIDANCE_BYTES])
    assert result.exit_code == 1 and "exceed the native request guidance limit" in result.stderr
    create_client.assert_not_called()


def test_openrouter_task_pin_survives_host_loss_after_a_native_tool(tmp_path):
    from benchmarks import replacement as fixture

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    guidance = "Keep the evidence in the final answer."
    (workspace / "AGENTS.md").write_text(guidance)
    prompt = "Run the one-time build check without changing source files."
    command = "printf 'once\\n' >> checks; printf 'verified-build\\n'"

    class Script:
        def __init__(self):
            self.requests = []
            self.failures = []
            self.lock = Lock()

        def answer(self, body):
            messages = body["messages"]
            assert prompt in messages[-1]["content"] and guidance in messages[-1]["content"]
            if len(self.requests) == 1:
                return "verify", "run_command", {"command": command}
            assert len(self.requests) == 2
            assert "verified-build" in str(fixture.native_feedback(messages, "verify"))
            return "The build is verified."

    terminate_after_check = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def cut(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == 'tool.result' and body['result']['tool_name'] == 'run_command':
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = cut
next_main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            'default_provider="deepseek"', 'default_provider="openrouter"',
        ).replace("[providers.deepseek]", "[providers.openrouter]"))
        common = [*flags[:2], "--output-format", "jsonl", "--allowed-tools", "run_command"]
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", terminate_after_check, *common, "--pin-task", "-p", prompt,
                             "--model", f"openrouter:{fixture.MODEL}"], env, workspace, 40,
        )
        assert code == -signal.SIGKILL and not expired, (stdout, stderr, script.failures)
        started = [json.loads(line) for line in stdout.splitlines()]
        [opening] = [row for row in started if row["type"] == "turn.opened"]
        assert opening["pin_task"] and prompt not in stdout.decode() and len(script.requests) == 1
        capture = tmp_path / "watch.jsonl"
        watch_args = ["turn", "watch", opening["turn_id"], "--json"]
        with capture.open("wb") as output, subprocess.Popen(
            [str(entry), *watch_args], cwd=workspace, env=env, stdout=output, stderr=subprocess.PIPE,
        ) as watch:
            try:
                until(lambda: '"state": "idle"' in capture.read_text() or watch.poll() is not None)
                assert watch.poll() is None, watch.stderr.read()
                code, expired, stdout, stderr = fixture.invoke(
                    entry, [*common, "--resume-turn", opening["turn_id"]], env, workspace, 40,
                )
                assert watch.wait(timeout=12) == 0, watch.stderr.read()
            finally:
                if watch.poll() is None:
                    watch.kill()
        watched = [json.loads(line) for line in capture.read_text().splitlines()]
        receipts = [record for record in watched if record["type"] == "receipt"]
        assert watched[-1]["state"] == "closed" and receipts[-1]["events"] == [{"type": "turn.closed"}]
        assert all(record["turn_id"] == opening["turn_id"] for record in watched)
        sequences = [record["sequence"] for record in receipts]
        assert sequences == sorted(set(sequences))
        [effect] = [event for receipt in receipts for event in receipt["events"] if event["type"] == "tool.settled"]
        assert effect["name"] == "run_command" and effect["exit_code"] == 0 and effect["effect_to_result_us"] > 0
        assert all(text not in capture.read_text() for text in (prompt, guidance, "verified-build", "printf"))
        last_tool = next(receipt for receipt in receipts if effect in receipt["events"])["sequence"]
        watch_code, deadline, continued, error = fixture.invoke(
            entry, [*watch_args, "--once", "--after", str(last_tool - 1)], env, workspace, 20,
        )
        assert watch_code == 0 and not deadline, error
        assert [json.loads(line) for line in continued.splitlines()][0]["events"] == [effect]
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        denied, deadline, output, error = fixture.invoke(entry, [*watch_args, "--once"], env, foreign, 20)
        assert denied == 2 and not deadline and not output and b"Unknown recorded turn in this workspace" in error
    assert code == 0 and not expired, (stdout, stderr, script.failures)
    frames = [json.loads(line) for line in stdout.splitlines()]
    [new_request] = [row for row in frames if row["type"] == "model.started" and not row["replayed"]]
    assert new_request["step"] == 1 and new_request["task_pinned"]
    assert frames[-1]["result"]["response"] == "The build is verified."
    assert (workspace / "checks").read_text() == "once\n" and len(script.requests) == 2 and not script.failures


@pytest.mark.parametrize("mode", ["model", "owner", "failed", "legacy"])
def test_shell_feedback_offload_is_saved_before_the_provider_uses_the_artifact(tmp_path, mode):
    from benchmarks import replacement as fixture
    from wairu.sessions.trace import inspect_trace

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    needle = "MIDDLE_BUILD_FAILURE"
    exit_code = 7 if mode == "failed" else 0
    offloaded = mode in ("model", "owner")
    (workspace / "verifier.py").write_text(
        "from pathlib import Path\n"
        "with Path('checks').open('a') as file: file.write('once\\n')\n"
        f"print('BUILD_START\\n' + 'a' * 9000 + {needle!r} + 'b' * 9000 + '\\nBUILD_END')\n"
        f"raise SystemExit({exit_code})\n"
    )
    command = shlex.join([sys.executable, "-B", "verifier.py"])

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if len(self.requests) == 1:
                return "verify", "run_command", {"command": command}
            [call, reply] = fixture.native_feedback(messages, "verify")
            assert call == ("call", "run_command")
            assert "BUILD_START" in reply[1] and "BUILD_END" in reply[1]
            assert f"Exit code: {exit_code}" in reply[1]
            if offloaded:
                assert needle not in reply[1] and len(reply[1].encode()) < 1100
            else:
                assert needle in reply[1] and len(reply[1].encode()) > 18000
            if mode != "model":
                assert not body.get("tools") and "Use read_tool_output" not in reply[1]
                assert ("Owner can read artifact" in reply[1]) is (mode == "owner")
                return "The build result was recorded."
            if len(self.requests) == 2:
                artifact = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", reply[1])[1]
                return "read-check", "read_tool_output", {"artifact_id": artifact, "find": needle, "limit": len(needle)}
            [_, page] = fixture.native_feedback(messages, "read-check")
            result = json.loads(page[1])
            assert result["data"] == needle and result["match_start"] == 9012
            return "Found the named error in the retained build log."

    terminate_after_projection = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def cut(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == 'feedback.offloaded':
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = cut
"""
    if mode == "legacy":
        terminate_after_projection += """
from wairu.cli.commands import print_cmd
print_cmd.offload_shell_feedback_from_config = lambda _: True
"""
    terminate_after_projection += "\nnext_main()\n"
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            'default_provider="deepseek"', 'default_provider="openrouter"',
        ).replace("[providers.deepseek]", "[providers.openrouter]") + 'offload_shell_feedback=true\n')
        common = [*flags[:2], "--output-format", "jsonl", "--allowed-tools", "run_command,read_tool_output"]
        limit = ["--max-tool-rounds", "1"] if mode != "model" else []
        capture = tmp_path / "resumed.jsonl"
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", terminate_after_projection, *common, *limit, "--pin-task",
                             *([] if offloaded else ["--trace-file", str(capture)]),
                             "--model", f"openrouter:{fixture.MODEL}", "-p", "Run the build and examine its error."],
            env, workspace, 40,
        )
        if not offloaded:
            assert code == 0 and not expired and len(script.requests) == 2, (stdout, stderr, script.failures)
            assert not script.failures and (workspace / "checks").read_text() == "once\n"
            assert inspect_trace(capture)["counts"].get("feedback.offloaded", 0) == 0
            assert not any(json.loads(line)["type"] == "context.feedback_offloaded" for line in stdout.splitlines())
            return
        assert code == -signal.SIGKILL and not expired and len(script.requests) == 1, (stdout, stderr, script.failures)
        before = [json.loads(line) for line in stdout.splitlines()]
        [offload] = [row for row in before if row["type"] == "context.feedback_offloaded"]
        assert offload["original_bytes"] > 18000 and offload["projected_bytes"] < 1100
        assert offload.get("reader") == ("owner" if mode == "owner" else None)
        assert needle not in stdout.decode()
        profile.write_text(profile.read_text().replace("offload_shell_feedback=true", "offload_shell_feedback=false"))
        code, expired, stdout, stderr = fixture.invoke(
            entry, [*common, "--resume-turn", offload["turn_id"], "--trace-file", str(capture),
                    "--trace-context", "--trace-http"], env, workspace, 40,
        )
    assert code == 0 and not expired, (stdout, stderr, script.failures)
    after = [json.loads(line) for line in stdout.splitlines()]
    [saved] = [row for row in after if row["type"] == "context.feedback_offloaded"]
    assert saved["replayed"] and saved["at"] == offload["at"] and saved["projected_bytes"] == offload["projected_bytes"]
    assert saved.get("reader") == offload.get("reader")
    assert len(script.requests) == (2 if mode == "owner" else 3) and not script.failures
    assert (workspace / "checks").read_text() == "once\n"
    assert inspect_trace(capture)["counts"]["feedback.offloaded"] == 1
    code, expired, stdout, stderr = fixture.invoke(entry, ["trace", "context", str(capture)], env, workspace, 20)
    assert code == 0 and not expired, (stdout, stderr)
    report = json.loads(stdout)
    assert report["turn_id"] == offload["turn_id"] and report["capture_closed"]
    for row in report["attempts"]:
        assert row["adapter_entry_observed"] and row["usage"]["prompt_tokens"] == 20
        assert row["input"]["estimated_budget"]["final_token_count"] > 0
        [request] = row["http"]["requests"]
        assert request["state"] == "buffered" and request["byte_count"] > 0
    if mode == "model":
        read, finish = report["attempts"]
        assert finish["transition"]["from_attempt"] == read["number"]
        assert finish["transition"]["block_changes"]["messages"]["added"] > 0
    else:
        from base64 import b64decode

        [_, reply] = fixture.native_feedback(script.requests[-1]["body"]["messages"], "verify")
        artifact = re.search(r"Owner can read artifact ([a-f0-9]{32})", reply[1])[1]
        code, expired, output, error = fixture.invoke(entry, [
            "turn", "output", offload["turn_id"], artifact, "--find", needle, "--limit", str(len(needle)),
        ], env, workspace, 20)
        assert code == 0 and not expired, error
        page = json.loads(output)
        assert page["start"] == 9012 and b64decode(page["base64"]) == needle.encode()
    assert needle.encode() not in stdout and not stderr


@pytest.mark.parametrize("reactive", [False, True], ids=["proactive", "combined"])
@pytest.mark.parametrize("numbered", [False, True], ids=["shell", "numbered"])
def test_installed_headless_compaction_reuses_a_cut_saved_before_dispatch(tmp_path, reactive, numbered):
    from benchmarks import replacement as fixture
    from wairu.sessions.headless_compaction import HEADLESS_COMPACTION_EVENT
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "first.txt").write_text("current evidence 1\n")
    (workspace / "second.txt").write_text("current evidence 2\n")
    task = "Verify both evidence files and report the results."
    old_output = "large old feedback " * 900
    (workspace / "previous.txt").write_text(old_output[:10_005] + "\ncurrent evidence 2\n")
    old_call = "old-lines" if numbered else "old-shell"
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_compaction import HEADLESS_COMPACTION_EVENT

original = CodingReceipts.add
async def exit_after_compaction(self, kind, *args, **kwargs):
    await original(self, kind, *args, **kwargs)
    if kind == HEADLESS_COMPACTION_EVENT:
        os._exit(74)

CodingReceipts.add = exit_after_compaction
main()
"""

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.handoff = None
            self.old_page = None

        def answer(self, body):
            messages = body["messages"]
            assert sum(message["content"] == task for message in messages if message["role"] == "user") == 1
            if feedback := fixture.native_feedback(messages, "second-read"):
                assert "current evidence 2" in feedback[-1][1]
                assert self.handoff in [message["content"] for message in messages]
                return "Verified both evidence files."
            if feedback := fixture.native_feedback(messages, "first-read"):
                assert "current evidence 1" in feedback[-1][1]
                assert not fixture.native_feedback(messages, old_call)
                self.handoff, = [message["content"] for message in messages if message["role"] == "assistant"
                                 and (message.get("content") or "").startswith("Handoff from settled conversation history")]
                assert len(self.handoff) < len(old_output) / 2
                excerpts = [json.loads(line) for line in self.handoff.splitlines() if line.startswith("{")]
                if numbered:
                    quote, = [record for record in excerpts if record.get("result_for") == old_call]
                    old_page = self.old_page
                    assert quote["read_again"] == {
                        "path": old_page["path"], "expected_revision": old_page["revision"],
                        "offset": 1, "limit": 1, "column_offset": 7, "max_chars": 10_000,
                    }
                    assert quote["row_head"].startswith("1|") and quote["row_tail"] == old_page["lines"][0][-72:]
                    assert quote["next_read"] == old_page["next_read"]
                    return "second-read", "read_file_lines", quote["next_read"]
                assert "omitted_chars" in self.handoff
                assert any(quote.get("calls") == [{"id": "old-shell", "name": "run_command"}] for quote in excerpts)
                assert any(quote.get("result_for") == "old-shell" for quote in excerpts)
                return "second-read", "read_file_lines", {"path": "second.txt"}
            if feedback := fixture.native_feedback(messages, old_call):
                if numbered:
                    self.old_page = json.loads(feedback[-1][1])
                    assert self.old_page["lines"] == ["1|" + old_output[7:10_005]]
                    assert self.old_page["next_read"]["offset"] == 2
                else:
                    assert old_output[:8000] in feedback[-1][1]
                return "first-read", "read_file_lines", {"path": "first.txt"}
            if numbered:
                return old_call, "read_file_lines", {
                    "path": "previous.txt", "column_offset": 7, "limit": 2, "max_chars": 10_000,
                }
            return "old-shell", "run_command", {
                "command": shlex.join([sys.executable, "-c", "print('large old feedback ' * 900)"]),
            }

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        if reactive:
            profile.write_text(profile.read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"')
                               .replace('[providers.deepseek]', '[providers.openrouter]'))
        with profile.open("a") as config:
            config.write('\n[wairu.compaction]\nheadless_threshold_tokens=2000\nkeep_recent=2\n')
            if reactive:
                config.write('auto="literal"\nreactive=true\n')
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", "run_command"]

        def run(command, expected=0):
            result = subprocess.run(command, cwd=workspace, env=env, text=True, capture_output=True, timeout=40)
            assert result.returncode == expected, (result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        opened = run([sys.executable, "-B", "-c", crash, *common, "--record-turn", "-p", task], 74)
        [cut] = [row for row in opened if row["type"] == HEADLESS_COMPACTION_EVENT]
        assert cut["step"] == 2 and cut["after_tokens"] < cut["watermark_tokens"] < cut["before_tokens"]
        assert len(script.requests) == 2
        profile.write_text(profile.read_text().replace("headless_threshold_tokens=2000", "headless_threshold_tokens=99999"))
        trace = tmp_path / "resumed.jsonl"
        resumed = run([str(entry), *common, "--resume-turn", cut["turn_id"], "--trace-context", "--trace-file", str(trace)])
        assert resumed[-1]["result"]["response"] == "Verified both evidence files."
        [replayed] = [row for row in resumed if row["type"] == HEADLESS_COMPACTION_EVENT]
        assert replayed["replayed"] and replayed["at"] == cut["at"]
        assert len(script.requests) == 4 and not script.failures

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        rows = list(journal.replay(str(workspace), "coding", cut["turn_id"]))
        assert rows[0]["body"]["headless_compaction"]["rolling_read_evidence"] == 1
        assert [row["seq"] for row in rows if row["kind"] == HEADLESS_COMPACTION_EVENT] == [cut["at"]]
        assert [row["body"].get("pressure_sequence") for row in rows if row["kind"] == "attempt.started"] == [
            None, None, cut["at"], cut["at"],
        ]
        from wairu.sessions.trace import inspect_trace
        from wairu.sessions.trace_ancestry import inspect_ancestry
        from wairu.sessions.trace_context import context_progression
        from wairu.sessions.trace_timeline import inspect_timeline

        capture = inspect_trace(trace, include_context=True)
        observed = context_progression(capture)["attempts"]
        assert len(observed) == 2 and all(row["pressure_sequence"] == cut["at"] for row in observed)
        assert all(row["input"]["preparation"]["source_counts"]["compacted_history"] == 1 for row in observed)
        timeline = inspect_timeline([trace], journal=journal, workspace=str(workspace))
        [decision] = [row for row in timeline["events"] if row["kind"] == HEADLESS_COMPACTION_EVENT]
        assert decision["after_tokens"] == cut["after_tokens"]
        ancestry = inspect_ancestry(capture, "1")
        assert ancestry["state"] == "matched_at_adapter_input"
        [watermark] = ancestry["cuts"]
        assert (watermark["scope"], watermark["cause"], watermark["sequence"]) == ("local", "watermark", cut["at"])
        assert script.handoff not in trace.read_text()


@pytest.mark.parametrize("reader", ["read_file", "read_file_lines", "read_file_ranges"])
def test_saved_text_matching_uses_the_assistant_occurrence_for_reused_call_ids(reader):
    from types import SimpleNamespace

    from llmcore.models import Message

    from wairu.sessions.journal import contract_bytes
    from wairu.sessions.saved_text_reads import (
        SAVED_BATCH_READ_POLICY, SAVED_NUMBERED_READ_POLICY, SAVED_TEXT_READ_POLICY, match_saved_text_reads,
    )
    from wairu.sessions.tool_dispatch import format_tool_result_content

    turn = SimpleNamespace(
        id="f" * 32, workspace="/work", steps={}, results={}, result_sequences={}, call_key=lambda step, call: (step, call),
        coding_rolling_policy={"rolling_read_evidence": SAVED_BATCH_READ_POLICY},
        offloaded_feedback={}, compact_feedback={}, settled_retry_feedback={},
    )
    covered = []
    for step, content in enumerate(("old evidence", "new evidence")):
        path = {"path": "evidence.txt"}
        arguments = {"ranges": [path]} if reader == "read_file_ranges" else path
        declaration = {"id": "read-again", "type": "function", "function": {
            "name": reader, "arguments": json.dumps(arguments),
        }}
        execution = {"tool_name": reader, "local_text_source": "evidence.txt", "success": True}
        if reader == "read_file":
            execution.update(local_text_read=True, result={"content": content, "size": len(content)})
        elif reader == "read_file_lines":
            execution.update(file_page=True, result={"path": "/work/evidence.txt", "lines": [f"1|{content}"]})
        else:
            execution.update(compact_range_feedback=True, result={"results": [
                {"path": "/work/evidence.txt", "lines": [f"1|{content}"], "revision": "sha256:" + "a" * 64},
            ]})
        assistant = Message(role="assistant", content="", tool_calls=[declaration])
        feedback = format_tool_result_content(json.loads(contract_bytes(execution)))
        result = Message(role="tool", tool_call_id="read-again", content=feedback)
        covered.extend((assistant, result))
        turn.steps[step] = {"request_id": assistant.id, "calls": [
            {"id": "read-again", "name": reader, "arguments": arguments},
        ]}
        turn.results[step, "read-again"] = {"executed": True, "result": execution}
        turn.result_sequences[step, "read-again"] = step + 10

    matched = match_saved_text_reads(turn, covered)
    assert [matched[message.id]["receipt"] for message in covered[1::2]] == [10, 11]
    assert {entry["assistant"] for entry in matched.values()} == {covered[0].id, covered[2].id}
    assert len({entry["ref"] for entry in matched.values()}) == 2
    assert match_saved_text_reads(turn, [covered[0], covered[3], covered[2], covered[1]]) == {}
    if reader == "read_file_ranges":
        pages = turn.results[0, "read-again"]["result"]["result"]["results"]
        for unsafe in ({**pages[0], "path": "/other/evidence.txt"}, {"error": "Unresolved source"}):
            pages.append(unsafe)
            feedback = format_tool_result_content(json.loads(contract_bytes(turn.results[0, "read-again"]["result"])))
            assert match_saved_text_reads(turn, [covered[0], covered[1].model_copy(update={"content": feedback})]) == {}
            pages.pop()
        turn.coding_rolling_policy["rolling_read_evidence"] = SAVED_NUMBERED_READ_POLICY
        assert match_saved_text_reads(turn, covered) == {}
    if reader == "read_file":
        excerpt = '{"saved_text":"earlier-selector"}'
        turn.offloaded_feedback[1] = {"saved_text_calls": ["read-again"], "feedback": {"read-again": excerpt}}
        projected = covered[1].model_copy(update={"content": excerpt})
        assert match_saved_text_reads(turn, [covered[0], projected, *covered[2:]]) == matched
        mismatched = projected.model_copy(update={"content": excerpt + " "})
        assert match_saved_text_reads(turn, [covered[0], mismatched, *covered[2:]]) == {covered[3].id: matched[covered[3].id]}
    if reader == "read_file_lines":
        from wairu.plugins.line_reader import compact_line_feedback

        execution = turn.results[0, "read-again"]["result"]
        page = execution["result"]
        page.update(offset=1, limit=1, total_lines=1, revision="sha256:" + "a" * 64, lines=["1|" + "old evidence " * 100])
        full = covered[1].model_copy(update={"content": format_tool_result_content(json.loads(contract_bytes(execution)))})
        original = match_saved_text_reads(turn, [covered[0], full])
        compact = compact_line_feedback(page)
        projected = full.model_copy(update={"content": compact})
        assert match_saved_text_reads(turn, [covered[0], projected]) == {}
        for projections in (turn.compact_feedback, turn.settled_retry_feedback):
            feedback = {"read-again": compact}
            projections[1] = feedback if projections is turn.compact_feedback else {"feedback": feedback}
            assert match_saved_text_reads(turn, [covered[0], projected]) == original
            forged = compact + " "
            feedback["read-again"] = forged
            assert match_saved_text_reads(turn, [covered[0], full.model_copy(update={"content": forged})]) == {}
            projections.clear()
    turn.coding_rolling_policy["rolling_read_evidence"] = SAVED_TEXT_READ_POLICY
    assert match_saved_text_reads(turn, covered) == (matched if reader == "read_file" else {})


@pytest.mark.parametrize("reactive", [False, True], ids=["local-preflight", "reactive-retry"])
def test_headless_reopens_a_numbered_page_compacted_before_the_history_cut(tmp_path, reactive):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal, contract_bytes
    from wairu.sessions.tool_dispatch import format_tool_result_content

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "evidence.txt"
    marker = "ORIGINAL-NUMBERED-PAGE"
    source.write_text("z!" * 600 + marker + "z!" * 11_000 + "\n")
    (workspace / "recent.txt").write_text("new observation " * 256 + "\n")
    task = "Read the evidence and recent observation. Verify the original source from the recorded evidence."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            position = len(self.requests)
            if position == 1:
                return "evidence", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            if position == 2:
                delivered = fixture.native_feedback(messages, "evidence")[-1][1]
                assert json.loads(delivered)["compacted"] is True and marker not in delivered
                return "recent", "read_file_lines", {"path": "recent.txt", "limit": 1}
            if position == 3:
                assert fixture.native_feedback(messages, "recent")
                assert not fixture.native_feedback(messages, "evidence")
                [quote] = [row for message in messages if message["role"] == "assistant"
                           for line in (message.get("content") or "").splitlines() if line.startswith("{")
                           and (row := json.loads(line)).get("result_for") == "evidence"]
                assert "saved_text" in quote, "The history cut detached the original numbered page"
                return "original", "read_saved_text", {"ref": quote["saved_text"], "limit": 2000}
            assert position == 4
            restored = fixture.native_feedback(messages, "original")[-1][1]
            assert marker in json.loads(restored)["data"] and "CHANGED-WORKING-COPY" not in restored
            return "Reopened the original numbered evidence."

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.headless_compacted' and kwargs['step'] == 2:
        os._exit(74)

CodingReceipts.add = stop
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile_path = Path(flags[1])
        if reactive:
            profile_path.write_text(profile_path.read_text().replace(
                'tool_loop="coding"', 'tool_loop="coding"\ndirect_input_window_preflight=true',
            ))
        with profile_path.open("a") as profile:
            profile.write('\n[providers.local-vllm]\ntype="vllm"\ntransport="httpx"\n'
                          f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\nfallback_context_length=8192\n'
                          '\n[wairu.compaction]\nkeep_recent=1\nheadless_threshold_bytes=4096\n'
                          'headless_reopen_text_reads=true\n')
            if reactive:
                profile.write('auto="literal"\nreactive=true\n')
        common = [*flags[:2], "--engine", "lite", "--provider", "local-vllm", "--model", fixture.MODEL,
                  "--allowed-tools", "read_file_lines,read_saved_text", "--output-format", "jsonl"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", cut, *common, "--record-turn", "-p", task], env, workspace, 60,
        )
        assert (code, expired, script.failures, len(script.requests)) == (74, False, [], 2), (output, error)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        if reactive:
            assert turn.context_retry["step"] == 1 and "evidence" in turn.context_retry["feedback"]
            assert turn.settled_retry_feedback[1] == {
                "sequence": turn.context_retry["sequence"], "feedback": turn.context_retry["feedback"],
            }
        else:
            assert "evidence" in turn.compact_feedback[1]
        source.write_text("CHANGED-WORKING-COPY\n")
        entry = Path(sys.executable).with_name("wairu")
        code, expired, output, error = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 60)
        assert (code, expired, script.failures, len(script.requests)) == (0, False, [], 4), (output, error)
    turn.load()
    original = turn.results[turn.call_key(0, "evidence")]["result"]
    raw = format_tool_result_content(json.loads(contract_bytes(original))).encode()
    [page] = turn.saved_text_pages.values()
    assert page["source_result_sequence"] == turn.result_sequences[turn.call_key(0, "evidence")]
    assert page["context_cut_sequence"] > page["source_result_sequence"] and marker in original["result"]["lines"][0]
    [result] = [row["result"]["result"] for row in turn.results.values() if row["result"]["tool_name"] == "read_saved_text"]
    assert result["encoding"] == "utf-8" and result["data"].encode() == raw[page["start"]:page["end"]]
    assert [row["result"]["tool_name"] for row in turn.results.values()] == [
        "read_file_lines", "read_file_lines", "read_saved_text",
    ]
    assert source.read_text() == "CHANGED-WORKING-COPY\n"


@pytest.mark.parametrize("case", ["staged", "history", "batch", "deleted", "resend", "changed_resend",
                                  "search_staged", "search_history", "search_deleted", "search_edge", "search_shadow",
                                  "search_resend", "search_changed_resend", "grep_staged", "grep_history", "grep_deleted",
                                  "grep_resend", "grep_changed_resend"])
def test_foreground_rechecks_native_source_after_an_external_edit(tmp_path, case):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace_timeline import inspect_timeline

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    search = case.startswith("search_")
    grep = case.startswith("grep_")
    edge = case in {"search_edge", "search_shadow"}
    mode = case.removeprefix("search_").removeprefix("grep_")
    delete = mode == "deleted"
    if search:
        pytest.importorskip("semantiscan")
    if edge:
        pytest.importorskip("tree_sitter_javascript")
    suffix = ".js" if edge else ".py" if search else ".txt"
    source = workspace / f"source{suffix}"
    neighbor = workspace / f"neighbor{suffix}"
    original = b"ORIGINAL-WORKSPACE-ROW\n"
    updated = b"UPDATED-WORKSPACE-ROW\n"
    stable = "UNCHANGED-WORKSPACE-ROW"
    if edge:
        original = b"import './dependency';\nimport './steady';\n"
        (workspace / "dependency.js").write_text("export const changed = 1;\n")
        (workspace / "steady.js").write_text("export const stable = 1;\n")
        stable = f"// {stable}"
    elif search:
        original, updated = (b"# fixtureMarker " + row for row in (original, updated))
        stable = f"# fixtureMarker {stable}"
    elif grep:
        original, updated = (b"fixtureMarker " + row for row in (original, updated))
        stable = f"fixtureMarker {stable}"
        (workspace / "z-after.txt").write_text("fixtureMarker result beyond the first page\n")
    source.write_bytes(original)
    neighbor.write_text(stable + "\n")
    later = mode == "history"
    retry = mode in {"resend", "changed_resend"}
    edit_from_grep = grep and later
    repaired = updated.replace(b"UPDATED-WORKSPACE-ROW", b"VERIFIED-REPAIR-ROW")
    reader = "search_code" if search else "grep" if grep else {
        "deleted": "read_file", "batch": "read_file_ranges",
    }.get(mode, "read_file_lines")
    read = {"path": source.name}
    if search:
        read = {"query": "what does source.js import?", "strategy": "dependency"} if edge else {"query": "fixtureMarker", "top_k": 2}
    if grep:
        read = {"pattern": "fixtureMarker", "include": "*.txt", "max_results": 2,
                "view": "lines" if later else "grouped"}
    if case == "batch":
        read = {"ranges": [read, {"path": neighbor.name}]}
    marker = ({"source_revision_superseded": True, "source_state": "missing", "path": str(source)} if delete
              else {"source_revision_superseded": True, "read_current": {
                  "path": str(source), "expected_revision": byte_revision(updated),
              }})
    if search:
        marker = {"file_path": source.name, "status": "superseded", **{key: value for key, value in marker.items() if key != "path"}}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            position = len(self.requests)
            if position == 1:
                return [("evidence", reader, read),
                        ("neighbor", "read_file_lines", {"path": neighbor.name})]
            messages = body["messages"]
            content = fixture.native_feedback(messages, "evidence")[-1][1]
            assert "UNCHANGED-WORKSPACE-ROW" in fixture.native_feedback(messages, "neighbor")[-1][1]
            if later and position == 2:
                assert original.decode().strip() in content
                if grep:
                    assert "next_search" in json.loads(content)
                return "checkpoint", "read_file_lines", {"path": neighbor.name}
            if case == "batch":
                content = json.loads(content)["results"]
                assert "UNCHANGED-WORKSPACE-ROW" in json.dumps(content[1:])
                content = json.dumps(content[0])
            if search:
                report = json.loads(content)
                rows = {hit["file_path"]: hit for hit in report["results"]}
                assert report.get("repeat_search") is True
                if edge:
                    [hit] = [hit for hit in report["results"] if hit.get("dependency_evidence_superseded")]
                    assert hit["status"] == "current" and "import './dependency';" in hit["content"]
                    assert [item["imported"] for row in report["results"] for item in row["relationships"]] == ["steady.js"]
                    return "Verified the edited workspace."
                assert stable == rows[neighbor.name]["content"]
                assert original.decode().strip() not in content
                content = json.dumps(rows[source.name])
            if grep:
                report = json.loads(content)
                assert report.get("rerun_search") is True and "next_search" not in report, report
                assert original.decode().strip() not in content
                [unchanged] = report["matches" if later else "files"]
                assert unchanged["file"] == str(neighbor) and stable in json.dumps(unchanged)
                [replacement] = report["superseded_files"]
                content = json.dumps(replacement)
            if position == 2 + int(later):
                assert json.loads(content) == marker
                if delete:
                    return "Verified the edited workspace."
                return "fresh", "read_file_lines", marker["read_current"]
            if edit_from_grep and position == 5:
                feedback = fixture.native_feedback(messages, "repair")[-1][1]
                assert json.loads(feedback)["revision"] == byte_revision(repaired)
                assert json.loads(content)["read_current"]["expected_revision"] == byte_revision(repaired)
                assert source.read_bytes() == repaired
                return "Verified the edited workspace."
            assert json.loads(content) == marker
            assert updated.decode().strip() in fixture.native_feedback(messages, "fresh")[-1][1]
            if edit_from_grep:
                return "repair", "patch_file", {"path": source.name, "old_string": updated.decode().strip(),
                                                "new_string": repaired.decode().strip()}
            return "Verified the edited workspace."

    stop = ("checkpoint",) if later else ("evidence", "neighbor")
    cut = f"""
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

save = CodingReceipts.add
async def record(self, kind, *args, **body):
    await save(self, kind, *args, **body)
    if kind == 'tool.result' and all(self.call_key({int(later)}, call) in self.results for call in {stop!r}):
        os._exit(74)

CodingReceipts.add = record
main()
"""
    cut_attempt = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

save = CodingReceipts.add
async def record(self, kind, *args, **body):
    await save(self, kind, *args, **body)
    if kind == 'attempt.started' and body['step'] == 1:
        os._exit(74)

CodingReceipts.add = record
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        if case == "batch":
            with Path(flags[1]).open("a") as profile:
                profile.write("\n[wairu.plugins.files]\nbatch_reads=true\n")
        if search:
            with Path(flags[1]).open("a") as profile:
                profile.write('\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\n')
        tools = ",".join(dict.fromkeys(["read_file_lines", reader]))
        if edit_from_grep:
            tools += ",patch_file"
        common = [*flags[:2], "--engine", "lite", "--allowed-tools", tools, "--output-format", "jsonl"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", cut, *common, "--record-turn", "-p", "Check the workspace files."],
            env, workspace, 45,
        )
        assert (code, expired, script.failures) == (74, False, []), (script.failures, output, error)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        original_result = turn.results[turn.call_key(0, "evidence")]
        assert turn.opened["recent_live_source_limits"] == {"paths": 64, "bytes": 8 * 1024 * 1024}
        with Path(flags[1]).open("a") as profile:
            profile.write("\n[wairu.compaction]\nrecent_live_max_paths=0\n")
            if grep:
                profile.write("recent_live_grep=false\n")
        if delete:
            source.unlink()
        elif case == "search_edge":
            (workspace / "dependency.js").write_text("export const changed = 2;\n")
        elif case == "search_shadow":
            (workspace / "dependency.ts").write_text("export const changed = 3;\n")
        else:
            source.write_bytes(updated)
        entry = Path(sys.executable).with_name("wairu")
        trace = tmp_path / "resume.jsonl"
        resume = [*common, "--resume-turn", turn.id]
        if retry:
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", cut_attempt, *resume], env, workspace, 45,
            )
            assert (code, expired, len(script.requests)) == (74, False, 1), (output, error)
            turn.load()
            resume += ["--retry-provider-at", str(turn.tail)]
            if mode == "changed_resend":
                source.write_bytes(b"CHANGED-AFTER-ADMISSION\n")
        code, expired, output, error = fixture.invoke(
            entry, [*resume, "--trace-file", str(trace)], env, workspace, 45,
        )
        assert not script.failures and not expired, (script.failures, output, error)
        if mode == "changed_resend":
            assert code != 0 and b"provider_retry_changed" in error and len(script.requests) == 1
        else:
            assert code == 0 and b"Verified the edited workspace." in output, (output, error)
            assert len(script.requests) == (2 if delete or edge else 3 + int(later) + int(edit_from_grep))
    turn.load()
    assert turn.results[turn.call_key(0, "evidence")] == original_result
    if grep:
        assert original_result["result"]["local_grep_observation"] is True
        assert "next_search" in original_result["result"]["result"]
    assert (original.decode().splitlines()[0] if edge else original.decode().strip()) in json.dumps(original_result)
    sequence = turn.result_sequences[turn.call_key(0, "evidence")]
    expected = {str(sequence): {source.name: "missing" if delete else byte_revision(updated)}}
    attempts = [row["body"] for row in journal.replay(str(workspace), "coding", turn.id)
                if row["kind"] == "attempt.started" and row["body"]["step"] == 1 + int(later)]
    if edge:
        [(rank, ordinal)] = [(rank, ordinal)
                             for rank, row in enumerate(original_result["result"]["result"]["results"], 1)
                             for ordinal, item in enumerate(row["relationships"], 1) if item["imported"] == "dependency.js"]
        assert [attempt["live_search_edge_retirement"] for attempt in attempts] == [{str(sequence): [[rank, ordinal]]}]
    else:
        assert [attempt["live_source_retirement"] for attempt in attempts] == [expected] * (2 if mode == "resend" else 1)
    if mode != "changed_resend":
        observed = inspect_timeline([trace], journal=journal, workspace=str(workspace))["events"]
        field, count = ("live_search_edge_retirement", "edges") if edge else ("live_source_retirement", "sources")
        assert any(event.get(field) == {"read_results": [sequence], count: 1} for event in observed)


def test_avui_rechecks_native_source_during_the_same_turn(tmp_path, monkeypatch):
    import select

    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "source.txt"
    neighbor = workspace / "neighbor.txt"
    source.write_bytes(b"BEFORE-EDITOR-SAVE\n")
    current = b"AFTER-EDITOR-SAVE\n"
    neighbor.write_text("STABLE-REFERENCE\n")
    final = "The live workspace was verified."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.position = [], [], 0

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Live workspace"
            self.position += 1
            if self.position == 1:
                return "source", "read_file_lines", {"path": source.name}
            content = fixture.native_feedback(messages, "source")[-1][1]
            if self.position == 2:
                assert "BEFORE-EDITOR-SAVE" in content
                source.write_bytes(current)
                return "other", "read_file_lines", {"path": neighbor.name}
            assert json.loads(content) == {"source_revision_superseded": True,
                                           "read_current": {"path": str(source), "expected_revision": byte_revision(current)}}
            assert "STABLE-REFERENCE" in fixture.native_feedback(messages, "other")[-1][1]
            assert self.position == 3
            return final

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        entry = Path(sys.executable).with_name("wairu-next")
        command = [str(entry), *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns",
                   "--session", "owner", "--max-tool-rounds", "4"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with Peer(command, env, workspace, 45, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Verify the two workspace files.\r")
            peer.terminal(final.encode())
            [stream] = journal.streams(str(workspace), "coding")

            def closed_turn():
                if select.select([peer.output], [], [], 0)[0]:
                    peer.read("the recorded terminal turn to close")
                rows = list(journal.replay(str(workspace), "coding", stream["id"]))
                return rows if any(row["kind"] == "turn.closed" for row in rows) else None

            rows = until(closed_turn)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert script.position == 3 and not script.failures, script.failures
    [read] = [row for row in rows if row["kind"] == "tool.result" and row["body"]["result"]["call_id"] == "source"]
    [attempt] = [row for row in rows if row["kind"] == "attempt.started" and row["body"]["step"] == 2]
    assert attempt["body"]["live_source_retirement"] == {str(read["seq"]): {source.name: byte_revision(current)}}


@pytest.mark.parametrize("surface,storage,reader", [
    (surface, storage, reader)
    for surface in ("headless", "interactive")
    for storage, readers in (("handoff", ("numbered", "plain", "search")),
                             ("native", ("numbered", "plain", "search")),
                             ("external", ("numbered", "plain", "batch", "search", "grep")))
    for reader in readers
] + [("headless", "external_resend", "numbered"), ("headless", "external_refuse", "numbered")])
def test_foreground_retires_a_source_read_after_an_edit(tmp_path, monkeypatch, surface, storage, reader):
    import select

    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_ancestry import inspect_ancestry
    from wairu.sessions.trace_timeline import inspect_timeline

    interactive = surface == "interactive"
    external = storage.startswith("external")
    resend = storage in ("external_resend", "external_refuse")
    changed_resend = storage == "external_refuse"
    rolling = storage != "native"
    batch = reader == "batch"
    plain = reader == "plain"
    search = reader == "search"
    grep = reader == "grep"
    if search:
        pytest.importorskip("semantiscan")
    if interactive:
        pytest.importorskip("avui")
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
        from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    old, new = "ORIGINAL-SOURCE-ROW", "CURRENT-SOURCE-ROW"
    sibling = "UNCHANGED-NEIGHBOR-ROW"
    if search:
        old, new, sibling = (f"# fixtureMarker {marker}" for marker in (old, new, sibling))
    elif grep:
        old, new, sibling = (f"fixtureMarker {marker}" for marker in (old, new, sibling))
    suffix = ".py" if search else ".txt"
    target, neighbor = workspace / f"edited{suffix}", workspace / f"untouched{suffix}"
    ending = "\r\n" if plain else "\n"
    target.write_bytes((old + ending + "z! " * 420 + ending).encode())
    original_bytes = target.read_bytes()
    neighbor.write_text(sibling + "\n" + "y! " * 420 + "\n")
    (workspace / "notes.txt").write_text("x! " * 1300 + "\n")
    (workspace / "checkpoint.txt").write_text("CHECKPOINT\n")
    if grep:
        (workspace / "z-last.txt").write_text("fixtureMarker later match\n")
    task = "Read the numbered source, repair its first row, and inspect the live revision."
    final = "Verified the current row."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.position = 0

        def answer(self, body):
            messages = body["messages"]
            if interactive and fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Source freshness"
            self.position += 1
            position = self.position
            if position == 1:
                if search:
                    return [("old", "search_code", {"query": "fixtureMarker", "top_k": 2}),
                            ("neighbor", "read_file_lines", {"path": neighbor.name, "limit": 2})]
                if grep:
                    return [("old", "grep", {"pattern": "fixtureMarker", "max_results": 2,
                                             "view": "lines"}),
                            ("neighbor", "read_file_lines", {"path": neighbor.name, "limit": 2})]
                if plain:
                    return [("old", "read_file", {"path": "edited.txt"}),
                            ("neighbor", "read_file", {"path": "untouched.txt"})]
                if batch:
                    return [("old", "read_file_ranges", {"ranges": [{"path": target.name, "limit": 1},
                                                                       {"path": neighbor.name, "limit": 1}]}),
                            ("neighbor", "read_file_lines", {"path": neighbor.name, "limit": 2})]
                return [("old", "read_file_lines", {"path": "edited.txt", "limit": 2}),
                        ("neighbor", "read_file_lines", {"path": "untouched.txt", "limit": 2})]
            if position == 2:
                assert old in fixture.native_feedback(messages, "old")[-1][1]
                return "notes", "read_file_lines", {"path": "notes.txt", "limit": 1}
            if rolling:
                quotes = {row["result_for"]: row for message in messages if message["role"] == "assistant"
                          for line in (message.get("content") or "").splitlines() if line.startswith("{")
                          and "result_for" in (row := json.loads(line))}
            else:
                quotes = {}
                for key in ("old", "neighbor"):
                    content = fixture.native_feedback(messages, key)[-1][1]
                    quotes[key] = {"text": content} if plain and content.startswith("File size:") else json.loads(content)
            assert sibling in json.dumps(quotes["neighbor"]), "The request lost the unchanged source row"
            if position == 3:
                if not ((search or grep) and rolling and quotes["old"].get("omitted_chars")):
                    assert old in json.dumps(quotes["old"]), "The request did not retain the original source row"
                if external:
                    return "checkpoint", "read_file_lines", {"path": "checkpoint.txt", "limit": 1}
                return "edit", "patch_file", {"path": target.name, "old_string": old, "new_string": new}
            observation = quotes["old"]
            assert old not in json.dumps(observation)
            if external:
                assert old not in json.dumps(messages)
            if batch:
                if "text" in observation:
                    affected, unaffected = json.loads(observation["text"])["results"]
                    assert sibling in json.dumps(unaffected)
                else:
                    [affected] = observation["numbered_ranges"]
                    [unaffected] = observation["read_ranges_again"]
                    assert unaffected["range"] == 2
                    assert unaffected["read_again"]["path"] == str(neighbor)
                    assert unaffected["read_again"]["expected_revision"] == byte_revision(neighbor.read_bytes())
                observation = affected
            if grep:
                assert observation.get("rerun_search") is True and "next_search" not in observation
                if "matches" in observation:
                    [retained] = observation["matches"]
                    assert retained["file"] == str(neighbor) and sibling in json.dumps(retained)
                else:
                    assert observation["read_again"] == [{"path": str(neighbor),
                                                          "expected_revision": byte_revision(neighbor.read_bytes())}]
                [observation] = observation["superseded_files"]
            if search and not observation.get("search_evidence_superseded"):
                projection = json.loads(observation["text"]) if "text" in observation else observation
                by_path = {hit["file_path"]: hit for hit in projection["results"]}
                assert by_path[neighbor.name]["content"] == sibling
                observation = by_path[target.name]
            elif search and external:
                by_path = {hit["file_path"]: hit for hit in observation["search_results"]}
                assert by_path[neighbor.name]["next_read"]["expected_revision"] == byte_revision(neighbor.read_bytes())
                assert observation["repeat_search"] is True
                observation = by_path[target.name]
            assert observation.get("source_revision_superseded") or (
                search and rolling and observation.get("search_evidence_superseded") and observation.get("repeat_search")
            )
            if position == 4:
                if external:
                    assert not fixture.native_feedback(messages, "edit")
                    revision = byte_revision(target.read_bytes())
                else:
                    edit = json.loads(fixture.native_feedback(messages, "edit")[-1][1])
                    assert edit["replaced"] == 1
                    revision = edit["revision"]
                current = observation.get("read_current")
                expected = {"path": str(target), "expected_revision": revision}
                if not observation.get("search_evidence_superseded"):
                    assert current == expected
                else:
                    current = expected
                return "current", "read_file_lines", {**current, "limit": 1}
            assert position == 5 and new in fixture.native_feedback(messages, "current")[-1][1]
            return final

    cut = """
import os
from wairu.cli.main import main, next_main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add
async def stop_after_effect(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if kind == "tool.result" and body.get("result", {}).get("call_id") == os.environ["SOURCE_FIXTURE_STOP"]:
        os._exit(74)
    if kind == "attempt.started" and body["step"] == 3 and os.environ.get("SOURCE_FIXTURE_WITHHOLD") == "1":
        os._exit(74)

CodingReceipts.add = stop_after_effect
"""
    cut += "next_main()\n" if interactive else "main()\n"
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"),
                   SOURCE_FIXTURE_STOP="checkpoint" if external else "edit")
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        with profile.open("a") as config:
            if search:
                config.write('\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\n')
            if batch:
                config.write("\n[wairu.plugins.files]\nbatch_reads=true\n")
            config.write("\n[wairu.compaction]\n")
            if rolling:
                config.write(f"{surface}_threshold_bytes=8200\nkeep_recent=1\n")
        entry = Path(sys.executable).with_name("wairu-next" if interactive else "wairu")
        common = flags[:2]
        if interactive:
            common += ["run", "--engine", "lite", "--tui-backend", "avui"]
            launch = [sys.executable, "-B", "-c", cut, *common, "--record-turns", "--session", "owner", "--max-tool-rounds", "6"]
            with Peer(launch, env, workspace, 45, tmp_path / "initial-terminal.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(task.encode() + b"\r")
                if not external:
                    peer.terminal(b"/allow 1")
                    peer.send(b"/allow 1\r")

                def stopped():
                    result = peer.process.poll()
                    if result is None and select.select([peer.output], [], [], 0)[0]:
                        try:
                            peer.read("the pre-edit process cut")
                        except ValueError:
                            # The PTY can close before poll sees the child's exit.
                            result = peer.process.wait(timeout=2)
                    return None if result is None else (result,)

                assert until(stopped, seconds=25) == (74,), script.failures
        else:
            tools = "read_file_lines,patch_file" + {
                "plain": ",read_file", "search": ",search_code", "batch": ",read_file_ranges", "grep": ",grep",
            }.get(reader, "")
            common += ["--engine", "lite", "--allowed-tools", tools, "--output-format", "jsonl"]
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", cut, *common, "--record-turn", "-p", task], env, workspace, 45,
            )
            assert (code, expired) == (74, False), (script.failures, output, error)
        assert not script.failures, "\n".join(script.failures)
        assert script.position == 3
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        original_cut = turn.rolling_cut
        assert bool(original_cut) is rolling
        if external:
            assert target.read_bytes() == original_bytes
            if not (search or grep):
                assert old in original_cut["text"]
            target.write_bytes(original_bytes.replace(old.encode(), new.encode()))
        assert new in target.read_text() and old not in target.read_text()
        with profile.open("a") as config:
            option = f"{surface}_retire_stale_sources" if rolling else "retire_recent_sources"
            config.write(f"{option}=false\n")
            if plain:
                config.write("retire_whole_file_sources=false\n")
            if search:
                config.write("retire_search_sources=false\n")
            if grep:
                config.write("recent_live_grep=false\n")
            if external:
                config.write("recent_live_max_paths=0\n")
        resume = [*common, "--resume-turn", turn.id, "--trace-context"]
        if interactive:
            traces = tmp_path / "traces"
            traces.mkdir()
            with Peer([str(entry), *resume, "--trace-dir", str(traces)], env, workspace, 45,
                      tmp_path / "resumed-terminal.log") as peer:
                try:
                    peer.terminal(final.encode())
                except TimeoutError as exc:
                    pytest.fail(f"{exc}; provider requests={script.position}, failures={script.failures}")

                def sealed():
                    if select.select([peer.output], [], [], 0)[0]:
                        peer.read("the resumed source turn to close")
                    return any(row["kind"] == "turn.closed" for row in journal.replay(str(workspace), "coding", turn.id))

                until(sealed)
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            [trace] = traces.glob(f"{turn.id}-*.jsonl")
        else:
            trace = tmp_path / "resumed.jsonl"
            if resend:
                code, expired, output, error = fixture.invoke(
                    sys.executable, ["-B", "-c", cut, *common, "--resume-turn", turn.id],
                    {**env, "SOURCE_FIXTURE_WITHHOLD": "1"}, workspace, 45,
                )
                assert (code, expired, script.position) == (74, False, 3), (script.failures, output.decode(), error.decode())
                turn.load()
                original_attempt = turn.provider_attempt
                resume += ["--retry-provider-at", str(turn.tail)]
                if changed_resend:
                    target.write_bytes(b"EDITED-AFTER-RESEND-ADMISSION\n")
            code, expired, output, error = fixture.invoke(
                entry, [*resume, "--trace-file", str(trace)], env, workspace, 45,
            )
            if changed_resend:
                assert code != 0 and not expired and b"provider_retry_changed" in error
                assert not script.failures and script.position == 3
                turn.load()
                assert turn.provider_attempt == original_attempt
                assert original_attempt["live_handoff_source_retirement"]
                return
            assert (code, expired) == (0, False), (script.failures, output, error)
        assert not script.failures, script.failures
        assert script.position == 5
    turn.load()
    rows = list(journal.replay(str(workspace), "coding", turn.id))
    events = inspect_timeline([trace], journal=journal, workspace=str(workspace))["events"]
    candidates = [event for event in events if event["kind"] == "attempt.started" and event["step"] == 3]
    assert len(candidates) == (2 if resend else 1)
    first = candidates[-1]
    read_sequence = turn.result_sequences[turn.call_key(0, "old")]
    edit = None if external else turn.result_sequences[turn.call_key(2, "edit")]
    if plain:
        saved = turn.results[turn.call_key(0, "old")]["result"]
        assert saved["local_text_observation"] == {"path": target.name, "revision": byte_revision(original_bytes)}
        assert "\r" not in saved["result"]["content"]
        assert target.read_bytes().startswith((new + "\r\n").encode())
    if search:
        assert turn.opened["search_source_history"] is True
        result = turn.results[turn.call_key(0, "old")]["result"]
        assert result["workspace_search"] is True and old in json.dumps(result["result"])
    if grep:
        result = turn.results[turn.call_key(0, "old")]["result"]
        assert result["local_grep_observation"] is True and "next_search" in result["result"]
    capture = inspect_trace(trace, include_context=True)
    if rolling:
        cut_row = next(row for row in rows if row["seq"] == original_cut["sequence"])
        assert cut_row["body"]["text"] == original_cut["text"]
        if not (search or grep):
            assert old in cut_row["body"]["text"]
        if external:
            assert first["live_source_retirement"] == {"read_results": [read_sequence], "sources": 1}
            assert first["live_handoff_source_retirement"]["read_results"] == [read_sequence]
            if resend:
                attempts = [row["body"] for row in rows if row["kind"] == "attempt.started" and row["body"]["step"] == 3]
                assert all(attempt["replay_pin"] == original_attempt["replay_pin"] for attempt in attempts)
        else:
            assert first["handoff_source_retirement"] == {"pages": 1, "edit_results": [edit]}
        ancestry = inspect_ancestry(capture, "1")
        if interactive:
            ancestry = ancestry["active_history"]
        assert ancestry["state"] == "matched_at_adapter_input"
    else:
        [attempt] = [row["body"] for row in rows if row["kind"] == "attempt.started" and row["body"]["step"] == 3]
        assert attempt["recent_source_retirement"] == {
            "pages": 1, "read_results": [turn.result_sequences[turn.call_key(0, "old")]], "edit_results": [edit],
        }
        assert first["recent_source_retirement"] == attempt["recent_source_retirement"]
        assert ["history_tool_result", "tool_exchange", 1] in capture["provider_attempts"][0]["context"]["preparation"]["changes"]
        session_id = attempt["completion"]["session"]["session_id"]
        session = json.loads((tmp_path / "sessions" / f"{session_id}.json").read_text())
        [stored] = [message for message in session["messages"] if message.get("tool_call_id") == "old"]
        assert old in stored["content"]
    assert old not in trace.read_text()


@pytest.mark.parametrize("case", ["restart", "resend", "streamed", "edit-first", "denied"])
def test_recorded_search_feedback_matches_the_approved_edit_in_its_own_exchange(tmp_path, monkeypatch, case):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_timeline import inspect_timeline

    pytest.importorskip("semantiscan")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    old, new, other = "fixtureMarker = 5", "fixtureMarker = 9", "fixtureMarker = 23"
    (workspace / "board.py").write_text(old + "\n")
    (workspace / "sibling.py").write_text(other + "\n")
    search = "search", "search_code", {"query": "fixtureMarker", "top_k": 2}
    edit = "patch", "patch_file", {"path": "board.py", "old_string": old, "new_string": new}
    neighbor = "read", "read_file_lines", {"path": "sibling.py", "limit": 1}
    proposed = [edit, search, neighbor] if case == "edit-first" else [search, neighbor, edit]
    task, final = "Search this workspace and apply the reviewed edit.", "Observed the reviewed workspace."
    projected = case in {"restart", "resend", "streamed"}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.position = 0

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Workspace search"
            if case == "streamed":
                assert body.get("stream") is True
            self.position += 1
            if self.position == 1:
                return proposed
            assert self.position == 2
            [assistant] = [m for m in messages if m.get("tool_calls")]
            assert [call["id"] for call in assistant["tool_calls"]] == [call_id for call_id, *_ in proposed]
            assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [call_id for call_id, *_ in proposed]
            payload = json.loads(fixture.native_feedback(messages, "search")[-1][1])
            hits = {row["file_path"]: row for row in payload["results"]}
            assert hits["sibling.py"]["content"] == other and hits["sibling.py"]["status"] == "current"
            assert other in fixture.native_feedback(messages, "read")[-1][1]
            patch = fixture.native_feedback(messages, "patch")[-1][1]
            if case == "denied":
                assert "denied" in patch.lower()
            else:
                assert json.loads(patch)["replaced"] == 1
            updated = hits["board.py"]
            if projected:
                assert updated == {"file_path": "board.py", "status": "superseded", "source_revision_superseded": True,
                                   "read_current": {"path": str(workspace / "board.py"),
                                                    "expected_revision": json.loads(patch)["revision"]}}
                assert old not in json.dumps(payload)
            else:
                assert updated["status"] == "current" and updated["content"] == (old if case == "denied" else new)
            return final

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if __CUT__:
        os._exit(74)

CodingReceipts.add = stop
main()
"""
    cut = cut.replace("__CUT__", 'kind == "attempt.started" and body.get("step") == 1' if case == "resend" else
                      'kind == "tool.result" and body.get("result", {}).get("tool_name") == "patch_file"')
    script = Script()
    trace = tmp_path / "native.jsonl"
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        with profile.open("a") as config:
            if case == "streamed":
                config.write("stream_tools=true\n")
            config.write('\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if case == "denied":
            pytest.importorskip("avui")
            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            traces = tmp_path / "traces"
            traces.mkdir()
            entry = Path(sys.executable).with_name("wairu-next")
            launch = [str(entry), *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns",
                      "--session", "owner", "--max-tool-rounds", "4", "--trace-dir", str(traces), "--trace-context"]
            with Peer(launch, env, workspace, 45, tmp_path / "terminal.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(task.encode() + b"\r")
                peer.terminal(b"/deny 1")
                peer.send(b"/deny 1 Keep the original image.\r")
                peer.terminal(final.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            [stream] = journal.streams(str(workspace), "coding")
            [trace] = traces.glob(f"{stream['id']}-*.jsonl")
        else:
            entry = Path(sys.executable).with_name("wairu")
            common = [*flags[:2], "--engine", "lite", "--allowed-tools", "search_code,patch_file,read_file_lines",
                      "--output-format", "jsonl"]
            if case in {"restart", "resend"}:
                code, expired, out, err = fixture.invoke(
                    sys.executable, ["-B", "-c", cut, *common, "--record-turn", "-p", task], env, workspace, 45,
                )
                assert (code, expired) == (74, False), (script.failures, out, err)
                assert script.position == 1 and (workspace / "board.py").read_text() == new + "\n"
                [stream] = journal.streams(str(workspace), "coding")
                continuation = ["--resume-turn", stream["id"]]
                if case == "resend":
                    pending = CodingReceipts(journal, str(workspace), stream["id"])
                    pending.load()
                    continuation += ["--retry-provider-at", str(pending.tail)]
                with profile.open("a") as config:
                    config.write("\n[wairu.compaction]\nretire_search_sources=false\n")
            else:
                continuation = ["--record-turn", "-p", task]
            code, expired, out, err = fixture.invoke(
                entry, [*common, *continuation, "--trace-file", str(trace), "--trace-context"], env, workspace, 45,
            )
            assert (code, expired) == (0, False), (script.failures, out, err)
        assert not script.failures and script.position == 2, script.failures

    [stream] = journal.streams(str(workspace), "coding")
    turn = CodingReceipts(journal, str(workspace), stream["id"])
    turn.load()
    assert turn.opened["staged_search_source_history"] is True
    [patch_receipt] = [row for row in turn.results.values() if row["result"]["tool_name"] == "patch_file"]
    assert patch_receipt["executed"] is (case != "denied")
    search_receipt = turn.results[turn.call_key(0, "search")]["result"]["result"]
    assert (new if case == "edit-first" else old) in json.dumps(search_receipt)
    assert (workspace / "board.py").read_text() == (old if case == "denied" else new) + "\n"
    events = inspect_timeline([trace], journal=journal, workspace=str(workspace))["events"]
    attempts = [row for row in events if row["kind"] == "attempt.started" and row["step"] == 1]
    assert len(attempts) == (2 if case == "resend" else 1)
    if projected:
        proof = {
            "pages": 1, "read_results": [turn.result_sequences[turn.call_key(0, "search")]],
            "edit_results": [turn.result_sequences[turn.call_key(0, "patch")]],
        }
        assert all(attempt["staged_source_retirement"] == proof for attempt in attempts)
        if case == "resend":
            started = [row["body"] for row in journal.replay(str(workspace), "coding", turn.id)
                       if row["kind"] == "attempt.started" and row["body"]["step"] == 1]
            assert started[0]["replay_pin"] == started[1]["replay_pin"]
        capture = inspect_trace(trace, include_context=True)
        assert any(["required_staged_tool_result", "tool_exchange", 1] in row["context"]["preparation"]["changes"]
                   for row in capture["provider_attempts"] if row.get("context"))
        [session] = (tmp_path / "sessions").glob("headless-*.json")
        [stored] = [m for m in json.loads(session.read_text())["messages"] if m.get("tool_call_id") == "search"]
        assert old in stored["content"]
    else:
        assert "staged_source_retirement" not in attempts[0]


@pytest.mark.parametrize("history", ["pending-retry", "pending-live", "rolling-retry", "rolling-full", "rolling-restricted"])
def test_headless_reopens_a_search_excerpt_after_a_native_context_retry(tmp_path, history):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("semantiscan")
    workspace = tmp_path / "checkout"
    source = workspace / "code"
    source.mkdir(parents=True)
    restricted = history == "rolling-restricted"
    stem = "evidência" if restricted else "evidence"
    for index in range(16):
        (source / f"{stem}_{index:02d}.py").write_text(f"fixtureMarker {index} " + "z!" * 480 + "\n")
    (workspace / "recent.txt").write_text("A subsequent file observation.\n")
    live = history == "pending-live"
    rolling = history.startswith("rolling-")
    full = history in {"rolling-full", "rolling-restricted"}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            position = len(self.requests)
            messages = body["messages"]
            if position == 1:
                return "search", "search_code", {"query": "fixtureMarker", "top_k": 2 if full else 16}
            if position == 2:
                projection = json.loads(fixture.native_feedback(messages, "search")[-1][1])
                if live:
                    hit, unaffected, *_ = projection["results"]
                    assert projection["repeat_search"] is True
                    assert hit["status"] == "superseded" and "saved_text" not in hit
                    assert unaffected["status"] == "current" and "saved_text" in unaffected and "content" not in unaffected
                    return "fresh", "read_file_lines", hit["read_current"]
                if not full:
                    assert projection["omitted_excerpts"] == 16
                    self.original_ref = projection["results"][0]["saved_text"]
                if rolling:
                    return "recent", "read_file_lines", {"path": "recent.txt", "limit": 1}
                return "archived", "read_saved_text", {"ref": self.original_ref, "limit": 1024}
            if rolling and position == 3:
                assert not fixture.native_feedback(messages, "search")
                [quote] = [row for message in messages if message["role"] == "assistant"
                           for line in (message.get("content") or "").splitlines() if line.startswith("{")
                           and (row := json.loads(line)).get("result_for") == "search"]
                assert "saved_text" in quote, "The context cut detached the search result"
                return "search-index", "read_saved_text", {"ref": quote["saved_text"], "limit": 1024}
            if rolling and position == 4:
                index = json.loads(fixture.native_feedback(messages, "search-index")[-1][1])
                assert index.get("scope") == "historical code search index", "The saved search index became unavailable"
                assert index["hits"] == (2 if full else 16)
                if restricted:
                    assert index["withheld_ranks"] == [2]
                    assert len(index["data"].splitlines()) == 1 and self.withdrawn_path not in index["data"]
                hit = json.loads(index["data"].splitlines()[0])
                assert hit["rank"] == 1 and hit["path"].startswith("code/")
                if not full:
                    assert hit["saved_text"] == self.original_ref
                return "archived", "read_saved_text", {"ref": hit["saved_text"], "limit": 1024}
            assert position == (5 if rolling else 3)
            if live:
                current = json.loads(fixture.native_feedback(messages, "fresh")[-1][1])
                assert current["lines"] == ["1|CHANGED-WORKING-COPY"]
                return "Verified the current search source."
            page = json.loads(fixture.native_feedback(messages, "archived")[-1][1])
            assert page["scope"] == "historical code search excerpt" and page["data"].startswith("fixtureMarker ")
            return "Reopened the original search excerpt."

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if (kind, kwargs.get('step')) == __BOUNDARY__:
        os._exit(74)

CodingReceipts.add = stop
main()
"""
    cut = cut.replace("__BOUNDARY__", repr(("context.headless_compacted", 2) if rolling else ("context.retry.prepared", 1)))
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            'tool_loop="coding"', 'tool_loop="coding"\ndirect_input_window_preflight=true',
        ) + '\n[providers.local-vllm]\ntype="vllm"\ntransport="httpx"\n'
            f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\nfallback_context_length=9216\n'
            '\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\ntarget_path="code"\n'
            '\n[wairu.compaction]\nauto="literal"\nreactive=true\n'
            f'headless_threshold_bytes={4096 if rolling else 65536}\nheadless_reopen_text_reads=true\nkeep_recent=1\n')
        if not live:
            with profile.open("a") as config:
                config.write("recent_live_max_paths=0\n")
        common = [*flags[:2], "--engine", "lite", "--provider", "local-vllm", "--model", fixture.MODEL,
                  "--allowed-tools", "search_code,read_file_lines,read_saved_text", "--output-format", "jsonl"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", cut, *common, "--record-turn", "-p", "Search for fixtureMarker and recover the original excerpt."],
            env, workspace, 60,
        )
        assert (code, expired, script.failures, len(script.requests)) == (74, False, [], 2 if rolling else 1), (output, error)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        hits = turn.results[turn.call_key(0, "search")]["result"]["result"]["results"]
        hit = hits[0]
        Path(hit["next_read"]["path"]).write_text("CHANGED-WORKING-COPY\n")
        if restricted:
            other = Path(hits[1]["next_read"]["path"])
            outside = tmp_path / "outside-read-scope.py"
            outside.write_text("outside private content\n")
            other.unlink()
            other.symlink_to(outside)
            script.withdrawn_path = hits[1]["file_path"]
        origin = turn.rolling_cut["sequence"] if rolling else turn.context_retry["sequence"]
        code, expired, output, error = fixture.invoke(
            Path(sys.executable).with_name("wairu"), [*common, "--resume-turn", turn.id], env, workspace, 60,
        )
        assert (code, expired, script.failures, len(script.requests)) == (0, False, [], 5 if rolling else 3), (output, error)
    turn.load()
    if not rolling:
        assert turn.settled_retry_feedback[1]["sequence"] == origin
    pages = list(turn.saved_text_pages.values())
    if live:
        assert not pages
        pending = json.loads(turn.settled_retry_feedback[1]["feedback"]["search"])
        assert pending["results"][0]["saved_text"]
        sequence = turn.result_sequences[turn.call_key(0, "search")]
        [attempt] = [row["body"] for row in journal.replay(str(workspace), "coding", turn.id)
                     if row["kind"] == "attempt.started" and row["body"]["step"] == 1 and row["body"].get("live_source_retirement")]
        assert set(attempt["live_source_retirement"][str(sequence)]) == {hit["file_path"]}
        return
    assert len(pages) == (2 if rolling else 1)
    origin_field = "context_cut_sequence" if rolling else "context_retry_sequence"
    assert all(page[origin_field] >= origin for page in pages)
    assert all(page["source_result_sequence"] == turn.result_sequences[turn.call_key(0, "search")] for page in pages)
    recovered = turn.results[turn.call_key(3 if rolling else 1, "archived")]["result"]["result"]
    assert recovered["data"] == hit["content"] and recovered["excerpt_revision"] == hit["excerpt_revision"]
    if rolling:
        from wairu.sessions.saved_search_reads import saved_search_index
        from wairu.sessions.saved_text_reads import SavedTextReader, active_saved_evidence_cut, valid_saved_text_roster

        cut, _ = active_saved_evidence_cut(turn)
        [entry] = [item for item in cut["saved_text_reads"] if item.get("kind") == "search_index"]
        original = turn.results[turn.call_key(0, "search")]["result"]["result"]["results"]
        denied = original[1]["file_path"]
        reader = SavedTextReader(turn, lambda tool, path: tool == "search_code" and path != denied)
        filtered = asyncio.run(reader.read(entry["ref"]))
        assert filtered["withheld_ranks"] == [2] and denied not in filtered["data"]
        assert filtered["disclosed_bytes"] == len(filtered["data"].encode())
        index = saved_search_index(turn, 0, "search")
        denied_row = json.loads(index["search_index"].splitlines()[1])
        with pytest.raises(ValueError, match="Saved text access was withdrawn"):
            asyncio.run(reader.read(denied_row["saved_text"]))
        forged = [{**item, "sha256": "0" * 64} if item is entry else item for item in cut["saved_text_reads"]]
        assert not valid_saved_text_roster(turn, {**cut, "saved_text_reads": forged})
        if not full:
            assert pages[0][origin_field] == origin < pages[1][origin_field]
        if restricted:
            from wairu.sessions.tool_inventory_receipts import read_tool_inventory, valid_tool_execution
            from wairu.sessions.turn_usage import read_turn_usage

            raw = index["search_index"].encode()
            _, denied_span = index["search_index_spans"]
            start = raw.index("ê".encode()) + 1
            split_page = asyncio.run(reader.read(entry["ref"], offset=start))
            assert split_page["encoding"] == "base64" and split_page["withheld_ranks"] == [2]
            assert b64decode(split_page["data"]) == raw[start:denied_span[2]]
            empty = asyncio.run(reader.read(entry["ref"], offset=denied_span[2], limit=2))
            assert empty["data"] == "" and empty["disclosed_bytes"] == 0
            assert empty["withheld_ranks"] == [2] and empty["next_offset"] == denied_span[2] + 2
            assert pages[0]["withheld_hits"] == 1 and pages[0]["disclosed_bytes"] == len(filtered["data"].encode())
            usage = read_turn_usage(turn.journal, turn.workspace, turn.id)["tool_activity"]["saved_text_recovery"]
            assert usage["bytes"] == pages[0]["disclosed_bytes"] + len(recovered["data"].encode())
            inventory = read_tool_inventory(turn.journal, turn.workspace, turn.id)
            [attempt] = [row["sequence"] for row in inventory["attempts"] if row["step"] == 2]
            view = read_tool_inventory(turn.journal, turn.workspace, turn.id, attempt=attempt)
            execution = view["tool_execution"]
            assert valid_tool_execution(execution, proposal=execution["proposal_sequence"], through=view["through_seq"])
            assert pages[0] in [row.get("saved_text_page") for row in execution["calls"]]


@pytest.mark.parametrize("archive", [False, True], ids=["literal-cut", "archive-cut"])
@pytest.mark.parametrize("indexed", [False, True], ids=["byte-pages", "indexed-pages"])
@pytest.mark.parametrize("worker", [False, True], ids=["foreground", "worker"])
def test_a_later_cut_keeps_verified_historical_pages_exact(archive, indexed, worker):
    from types import SimpleNamespace

    from llmcore.models import Message

    from wairu.sessions.coding_handoff import _archive_extract, _literal_extract
    from wairu.sessions.journal import contract_bytes
    from wairu.sessions.saved_text_reads import (
        RETAIN_SAVED_TEXT_PAGES_POLICY, SAVED_BATCH_PAGE_POLICY, SAVED_BATCH_READ_POLICY, quoted_saved_pages,
        retained_saved_text_pages,
    )
    from wairu.sessions.tool_dispatch import format_tool_result_content

    name = "read_saved_text"
    opened = {"worker": {}, "compaction": {"rolling_reopen_text_reads": True}} if worker else {}
    turn = SimpleNamespace(
        opened=opened,
        steps={}, results={}, saved_text_pages={}, call_key=lambda step, call: (step, call),
        coding_rolling_policy={"rolling_read_evidence": SAVED_BATCH_PAGE_POLICY if indexed
                               else RETAIN_SAVED_TEXT_PAGES_POLICY},
    )
    messages, results = [], []
    specs = [(0, "A" * 90), (90, "B" * 90), (90, "B" * 90), (180, "unverified"), (270, "C" * 5000)]
    for step, (offset, data) in enumerate(specs):
        batch = ({"batch_index": 1 if step == 0 else 2, "first_line": 1, "last_line": 1} if indexed else {})
        if indexed and step < 3:
            offset = 0
        args = {"ref": ("b" if step == 2 else "a") * 32, "offset": offset}
        call = {"id": "reused", "name": name, "arguments": args}
        declaration = {"id": call["id"], "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        assistant = Message(role="assistant", content="", tool_calls=[declaration])
        execution = {"tool_name": name, "success": True,
                     "result": {"data": data, "start": offset, "ref": args["ref"], **batch}}
        feedback = format_tool_result_content(json.loads(contract_bytes(execution)))
        result = Message(role="tool", tool_call_id=call["id"], content=feedback)
        messages.extend((assistant, result))
        results.append(result)
        turn.steps[step] = {"request_id": assistant.id, "calls": [call]}
        if data != "unverified":
            turn.results[step, call["id"]] = {"result": execution}
            turn.saved_text_pages[step, call["id"]] = {
                "source_result_sequence": 8, "start": offset, "end": offset + len(data), **batch,
            }

    protected = retained_saved_text_pages(turn, messages)
    assert protected == {results[0].id, results[2].id}
    render = _archive_extract if archive else _literal_extract
    byte_limit = 1400 if archive else 2400
    _, rows = render(messages, byte_limit, native_calls=True, head_chars=10, tail_chars=10, exact_tool_feedback=protected)
    by_source = {row["source"]: row for row in rows}
    for result in (results[0], results[2]):
        assert by_source[result.id]["text"] == result.content
    if worker:
        opened["compaction"]["rolling_coalesce_saved_text_pages"] = True
    else:
        turn.coding_rolling_policy["coalesce_saved_text_pages"] = True
    prefix, _ = _literal_extract(messages[:4], 2400, native_calls=True, head_chars=10, tail_chars=10,
                                  exact_tool_feedback={results[0].id, results[1].id})
    assert quoted_saved_pages(turn, {"text": prefix}) == {8: results[1].id}
    assert not retained_saved_text_pages(turn, messages[4:], prefix_sources=messages[:4], prefix_text=prefix)
    clipped, _ = _literal_extract(messages[:4], 2400, native_calls=True, head_chars=10, tail_chars=10,
                                   exact_tool_feedback={results[0].id})
    assert quoted_saved_pages(turn, {"text": clipped}) == {8: results[0].id}
    assert retained_saved_text_pages(turn, messages[4:], prefix_sources=messages[:4], prefix_text=clipped) == {results[2].id}
    turn.saved_text_pages[2, "reused"]["source_result_sequence"] = 9
    assert retained_saved_text_pages(turn, messages[4:], prefix_sources=messages[:4], prefix_text=prefix) == {results[2].id}
    if worker:
        opened["compaction"]["rolling_reopen_text_reads"] = False
    turn.coding_rolling_policy["rolling_read_evidence"] = SAVED_BATCH_READ_POLICY
    assert not retained_saved_text_pages(turn, messages)


def test_saved_file_seek_uses_utf8_offsets_and_returns_terminal_misses():
    from wairu.sessions.saved_text_reads import _saved_text_match_page

    text = "é hélice | hélice".encode()
    first = _saved_text_match_page(text, 0, 7, "hélice")
    assert (first["match_start"], first["match_end"], first["data"]) == (3, 10, "hélice")
    second = _saved_text_match_page(text, first["match_end"], 7, "hélice")
    assert (second["match_start"], second["match_end"], second["next_offset"]) == (13, 20, None)
    miss = _saved_text_match_page(text, 0, 7, "Hélice")
    assert miss == {
        "start": 20, "end": 20, "available_bytes": 20, "next_offset": None,
        "encoding": "utf-8", "data": "", "match_start": None, "match_end": None,
    }
    with pytest.raises(ValueError, match="exceeds the requested page size"):
        _saved_text_match_page(text, 0, 6, "hélice")


def test_saved_numbered_windows_use_absolute_lines_and_byte_limits():
    from wairu.sessions.saved_text_reads import _numbered_window

    evidence = {
        "path": "/work/source.py", "revision": "sha256:" + "a" * 64, "offset": 40,
        "column_offset": 2, "lines": ["40|α", "41|TokenHeader", "42|last"], "truncated": True,
    }
    first = _numbered_window(evidence, 40, 10, None)
    assert first["lines"] == ["40|α"] and first["next_line"] == 41 and first["column_offset"] == 2
    match = _numbered_window(evidence, None, 18, "TOKENHEADER")
    assert match["lines"] == ["41|TokenHeader"] and match["next_line"] == 42
    assert match["first_line"] == 41 and match["column_offset"] == 0 and match["source_page_truncated"]
    outside = _numbered_window(evidence, 1, 10, None)
    assert outside["saved_first_line"] == 40 and outside["saved_last_line"] == 42 and "error" in outside
    assert "error" in _numbered_window(evidence, None, 16, "missing")
    assert "error" in _numbered_window(evidence, 40, 8, None)


@pytest.mark.asyncio
async def test_saved_address_feedback_requires_an_intact_source_and_active_path_grant(monkeypatch):
    from hashlib import sha256
    from types import SimpleNamespace

    from wairu.sessions import saved_text_reads as archive
    from wairu.sessions.tool_dispatch import execute_tool
    from wairu.sessions.tool_outcomes import tool_error_summary, tool_outcome_ok

    execution = {"tool_name": "read_file_lines", "local_text_source": "engine.cpp",
                 "result": {"offset": 4, "lines": ["4|earlier", "5|marker"], "truncated": False,
                            "path": "/checkout/engine.cpp", "revision": "sha256:" + "a" * 64, "total_lines": 5}}
    ref = "a" * 32
    entry = {"ref": ref, "sha256": sha256(archive._saved_feedback(execution).encode()).hexdigest()}
    policy = {"rolling_reopen_text_reads": True, "rolling_saved_text_address_hints": True}
    turn = SimpleNamespace(opened={"worker": {}, "compaction": policy}, coding_rolling_policy=None)
    permitted = True
    reader = archive.SavedTextReader(turn, lambda _, path: path is None or permitted)
    monkeypatch.setattr(archive, "_saved_text_source", lambda _, value: (entry, execution, {}) if value == ref else None)
    tool = reader.definition()
    invalid = {"ref": ref, "match": "marker", "offset": 2}

    feedback = await execute_tool(tool, invalid)
    assert not tool_outcome_ok(tool.name, feedback)
    assert tool_error_summary({**feedback, "tool_name": tool.name}) == {"error_code": "invalid_args"}
    assert feedback["result"]["error"] == "Retry with the same ref and match. Omit offset for numbered rows."
    repaired = await execute_tool(tool, {"ref": ref, "match": "marker"})
    assert tool_outcome_ok(tool.name, repaired) and repaired["result"]["lines"] == ["5|marker"]

    permitted = False
    denied = await execute_tool(tool, invalid)
    assert denied["error_code"] == "execution_failed" and "offset" not in denied["error"]
    permitted = True
    entry["sha256"] = "0" * 64
    damaged = await execute_tool(tool, invalid)
    assert damaged["error_code"] == "execution_failed" and "offset" not in damaged["error"]


def test_raw_saved_match_source_requires_a_match_inside_a_numbered_row():
    from wairu.sessions.saved_text_reads import _batch_match_source, _feedback_json

    first = {"path": "/work/TokenHeader.py", "revision": "sha256:" + "a" * 64, "offset": 40,
             "lines": ["40|é TokenHeader", "41|next"]}
    second = {"path": "/work/other.py", "revision": "sha256:" + "b" * 64, "offset": 53,
              "lines": ["53|TokenHeader"]}
    batch = {"results": [first, second]}
    encoded = _feedback_json(batch)
    field = b"TokenHeader"
    first_source = encoded.index(field)
    in_path = encoded.index(field, first_source + len(field))
    second_source = encoded.rindex(field)
    assert _batch_match_source(batch, encoded, first_source, first_source + len(field), {1, 2}) == {
        "batch_index": 1, "path": first["path"], "revision": first["revision"], "line": 40,
    }
    assert _batch_match_source(batch, encoded, second_source, second_source + len(field), {1, 2}) == {
        "batch_index": 2, "path": second["path"], "revision": second["revision"], "line": 53,
    }
    assert _batch_match_source(batch, encoded, in_path, in_path + len(field), {1, 2}) is None
    assert _batch_match_source(batch, encoded, second_source, second_source + len(field), {1}) is None
    assert _batch_match_source(batch, encoded, first_source, in_path + len(field), {1, 2}) is None
    assert _batch_match_source(batch, encoded + b" ", first_source, first_source + len(field), {1, 2}) is None


def test_saved_batch_source_binding_checks_every_native_windows_path(monkeypatch):
    from pathlib import PureWindowsPath
    from types import SimpleNamespace

    from wairu.plugins import line_reader
    from wairu.sessions import saved_text_reads

    monkeypatch.setattr(saved_text_reads, "PurePath", PureWindowsPath)
    monkeypatch.setattr(line_reader, "Path", PureWindowsPath)
    root = PureWindowsPath(r"C:\Work\Sandbox")
    turn = SimpleNamespace(workspace=str(root), coding_rolling_policy={
        "rolling_read_evidence": saved_text_reads.PARTIAL_SAVED_BATCH_POLICY,
    })
    first = {"path": str(root / "src" / "one.py"), "revision": "sha256:" + "a" * 64, "lines": ["1|one"],
             "offset": 1, "total_lines": 1, "truncated": False}
    second = {**first, "path": str(root / "two.py"), "lines": ["1|two"]}
    saved = {"tool_name": "read_file_ranges", "result": {"results": [first, second]}}
    assert saved_text_reads._source_paths(turn, saved) == ("src/one.py", "two.py")
    for path in (r"D:\Work\Sandbox\two.py", r"C:\Work\Sandbox\..\two.py", r"C:\Work\Other\two.py"):
        second["path"] = path
        assert saved_text_reads._source_paths(turn, saved) == ()
        assert saved_text_reads._read_source_paths(turn, saved, 1) == ("src/one.py",)
        with pytest.raises(ValueError, match="no verified saved page"):
            saved_text_reads._read_source_paths(turn, saved, 2)


@pytest.mark.parametrize("mode", ["matched-anchor", "unmatched-anchor", "multiple-anchors", "many-anchors", "explicit-inline"])
def test_required_edit_uses_recoverable_large_file_feedback(tmp_path, mode):
    import wairu
    from benchmarks import replacement as fixture

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "answer.txt"
    before, after = "selected = before", "selected = after"
    original = "a" * 5000 + "\ndef select_example():\n    " + before + "\n" + "b" * 5000 + "\n"
    if mode == "multiple-anchors":
        original += "select_example()\n"
    if mode == "many-anchors":
        original += "select_example()\n" * 4
    target.write_text(original)
    offload = mode in ("matched-anchor", "multiple-anchors")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            request = len(self.requests)
            if request == 1:
                return "source", "read_file", {"path": target.name}
            if request == 2:
                _, reply = fixture.native_feedback(messages, "source")
                if offload:
                    data = json.loads(reply[1])
                    if mode == "multiple-anchors":
                        fragment, call_site = data["focus_windows"]
                        assert call_site == {"match": "select_example", "first_line": 5, "text": "select_example()\n"}
                        assert len(fragment["text"].encode()) + len(call_site["text"].encode()) <= 4096
                    else:
                        fragment = data["focus"]
                    assert fragment["match"] == "select_example" and fragment["first_line"] == 2
                    assert fragment["text"].startswith(f"def select_example():\n    {before}\n")
                    assert fragment["text"] in original and len(reply[1].encode()) < 5000
                    assert data["path"] == target.name and data["available_bytes"] > 10000
                    return "reopen", "read_saved_text", {"ref": data["saved_text"], "match": before, "limit": 100}
                assert before in reply[1] and len(reply[1].encode()) > 10000
            if offload and request == 3:
                _, reopened = fixture.native_feedback(messages, "reopen")
                assert json.loads(reopened[1])["data"].startswith(before)
            if request == (3 if offload else 2):
                return "edit", "patch_file", {"path": target.name, "old_string": before, "new_string": after}
            _, reply = fixture.native_feedback(messages, "edit")
            assert json.loads(reply[1])["replaced"] == 1
            return "Corrected the requested line."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parent.parent)
        profile = Path(flags[1])
        base = profile.read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"').replace(
            "[providers.deepseek]", "[providers.openrouter]",
        )
        profile.write_text(base + "offload_file_feedback=false\n" if mode == "explicit-inline" else base)
        selected = "missing_example" if mode == "unmatched-anchor" else "select_example"
        code, expired, output, error = fixture.invoke(
            sys.executable,
            ["-c", "from wairu.cli.main import main; main()", *flags[:2],
             "--output-format", "jsonl", "--model", f"openrouter:{fixture.MODEL}",
             "--allowed-tools", "read_file,read_saved_text,patch_file", "--require-edit", target.name, "-p",
             f"Change the selected line in {selected} in answer.txt."],
            env, workspace, 45,
        )
    assert code == 0 and not expired and not script.failures, (output, error, script.failures)
    frames = [json.loads(line) for line in output.splitlines()]
    [result] = [row["result"] for row in frames if row["type"] == "result"]
    assert result["required_edits"]["status"] == "passed"
    assert target.read_text() == original.replace(before, after)
    count = sum(row["type"] == "context.feedback_offloaded" for row in frames)
    assert count == (1 if offload else 0)


@pytest.mark.parametrize("gated", [False, True], ids=["schema-repair", "withheld-reader"])
def test_selector_rejection_recovers_original_evidence_after_restart(tmp_path, gated):
    from benchmarks import replacement as fixture
    from llmcore import LLMCore
    from wairu.host.service import HostService
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    if not getattr(LLMCore, "supports_tool_proposal_string_constraints", False):
        pytest.skip("requires recorded string-constraint diagnostics")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("Current seed is 17.\n")
    bad_selector = "private-invalid-selector-" * 3
    expected = {"code": "argument_schema", "call": 1, "tool": "read_saved_text", "violations": [
        {"path": ["ref"], "rule": "maxLength", "bound": 32}, {"path": ["ref"], "rule": "pattern"},
    ]}
    if gated:
        expected = {"code": "unadvertised_tool", "call": 1}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            assert ("read_saved_text" in {item["function"]["name"] for item in body["tools"]}) is not gated
            if step == 1:
                return "read-answer", "read_file_lines", {"path": "answer.txt", "limit": 1}
            messages = body["messages"]
            assert "Current seed is 17." in fixture.native_feedback(messages, "read-answer")[-1][1]
            if step == 2:
                return "bad-ref", "read_saved_text", {"ref": bad_selector}
            assert step == 3 and bad_selector not in json.dumps(body)
            correction = messages[-1]["content"]
            if gated:
                assert "outside the advertised catalog" in correction
            else:
                assert "`ref` must contain at most 32 characters" in correction
                assert "`ref` must match the tool's declared string format" in correction
                assert "If no selector was delivered, answer from the original tool results" in correction
            return "The current seed is 17."

    crash = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def cut(self, kind, *args, **fields):
    await original(self, kind, *args, **fields)
    if kind == 'attempt.settled' and fields.get('tool_rejection'):
        os._exit(79)

CodingReceipts.add = cut
next_main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        base = profile.read_text()
        rolling = "\n[wairu.compaction]\nheadless_threshold_bytes=100000\nheadless_reopen_text_reads=true\n"
        profile.write_text(base + f"saved_text_requires_selector={str(gated).lower()}\n" + rolling)
        args = [*flags[:2], "--output-format", "jsonl", "--engine", "lite",
                "--allowed-tools", "read_file_lines,read_saved_text"]
        code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", crash, *args, "--record-turn",
                                                                     "-p", "Read the current seed."], env, workspace, 45)
        assert code == 79 and not expired and len(script.requests) == 2, (output, error, script.failures)
        turn_id = next(row["turn_id"] for line in output.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        profile.write_text(base + "native_argument_repair_hint=false\n"
                           + f"saved_text_requires_selector={str(not gated).lower()}\n" + rolling)
        launcher = Path(sys.executable).with_name("wairu-next")
        code, expired, output, error = fixture.invoke(launcher, [*args, "--resume-turn", turn_id], env, workspace, 45)
        assert code == 0 and not expired and not script.failures, (output, error, script.failures)
    assert json.loads(output.splitlines()[-1])["result"]["response"] == "The current seed is 17."
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    turn = CodingReceipts(journal, str(workspace), turn_id)
    turn.load()
    assert turn.opened["saved_text_requires_selector"] is gated
    assert bool(turn.provider_attempt.get("saved_text_tool_withheld")) is gated
    assert turn.steps[1]["tool_rejection"]["issue"] == expected
    assert len(turn.results) == 1 and bad_selector not in json.dumps(turn.steps)
    service = HostService(journal, str(workspace), read_only=True)
    attempt, = [row["sequence"] for row in read_tool_inventory(journal, str(workspace), turn_id)["attempts"] if row["step"] == 1]
    scope = {"turn_id": turn_id, "attempt": attempt,
             "include_issues": True, "include_schema_fields": True}
    legacy = service.call("turn.tools", scope)
    latest = service.call("turn.tools", {**scope, "include_string_constraints": True})
    assert json.loads(b64decode(legacy["data"]))["tool_execution"]["issue"] == {"code": expected["code"], "call": 1}
    assert json.loads(b64decode(latest["data"]))["tool_execution"]["issue"] == expected


@pytest.mark.parametrize("policy", ["brief", "verbose", "generic"])
def test_scoped_verifier_rejection_repairs_the_turn_after_restart(tmp_path, policy):
    from benchmarks import replacement as fixture
    from llmcore import LLMCore
    from wairu.host.service import HostService
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory
    from wairu.sessions.tool_outcomes import BRIEF_ENUM_ARGUMENT_REPAIR

    if not getattr(LLMCore, "supports_tool_proposal_enum_constraints", False):
        pytest.skip("requires recorded enum-constraint diagnostics")
    enum_hints = policy != "generic"
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("seed = 17\n")
    (workspace / "verify.py").write_text('from pathlib import Path\nwith Path("checks").open("a") as out: out.write("pass\\n")\n')
    verifier = f"{shlex.quote(sys.executable)} verify.py"
    rejected = f"{shlex.quote(sys.executable)} -c 'open(\"unexpected-effect\", \"w\").close()'"
    diagnostic = {"code": "argument_schema", "call": 1}
    expected = {**diagnostic, "tool": "run_command", "violations": [{"path": ["command"], "rule": "enum"}]}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            messages = body["messages"]
            assert "unexpected-effect" not in json.dumps(body)
            if step == 1:
                shell = next(item["function"] for item in body["tools"] if item["function"]["name"] == "run_command")
                assert shell["parameters"]["properties"]["command"]["enum"] == [verifier]
                return "bad-shell", "run_command", {"command": rejected}
            if step == 2:
                correction = messages[-1]["content"]
                assert ("`command` must be one of" in correction) is enum_hints
                assert ("If you were inspecting source, use `read_file_lines` instead." in correction) == (policy == "brief")
                assert ("For verification, copy the exact command from the advertised schema." in correction) == (policy == "brief")
                assert ("Use the advertised file or search tools" in correction) == (policy == "verbose")
                assert ("To retry this tool" in correction) == (policy == "verbose")
                assert "bad-shell" not in json.dumps(messages)
                return "read-seed", "read_file_lines", {"path": "answer.txt", "limit": 1}
            assert "seed = 17" in fixture.native_feedback(messages, "read-seed")[-1][1]
            if step == 3:
                return "run-verifier", "run_command", {"command": verifier}
            assert step == 4 and fixture.native_feedback(messages, "run-verifier")
            return "Read and verified seed 17."

    crash = """
import os
from wairu.cli.commands import print_cmd
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

if os.environ.get('WAIRU_FIXTURE_ENUM_VERBOSE') == '1':
    options = print_cmd.foreground_argument_repair_options

    def old_options(*args, **kwargs):
        return {**options(*args, **kwargs), 'native_argument_enum_repair_hint': True}

    print_cmd.foreground_argument_repair_options = old_options

async def cut(self, kind, *args, **fields):
    await original(self, kind, *args, **fields)
    if kind == 'attempt.settled' and fields.get('tool_rejection'):
        os._exit(79)

CodingReceipts.add = cut
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        if policy == "verbose":
            env["WAIRU_FIXTURE_ENUM_VERBOSE"] = "1"
        profile = Path(flags[1])
        base = profile.read_text() + "verifier_only_run_command=true\n"
        profile.write_text(base + f"native_argument_enum_repair_hint={str(enum_hints).lower()}\n")
        args = [*flags[:2], "--output-format", "jsonl", "--engine", "lite",
                "--allowed-tools", "read_file_lines,run_command", "--tool-scope", "read_file_lines,run_command"]
        initial = [*args, "--record-turn", "--require-check", verifier, "--reserve-check-round",
                   "-p", "Read answer.txt and run the required verifier."]
        code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", crash, *initial], env, workspace, 45)
        assert code == 79 and not expired and len(script.requests) == 1, (output, error, script.failures)
        turn_id = next(row["turn_id"] for line in output.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        assert not any((workspace / name).exists() for name in ("checks", "unexpected-effect"))
        profile.write_text(base + f"native_argument_enum_repair_hint={str(not enum_hints).lower()}\n")
        launcher = Path(sys.executable).with_name("wairu-next")
        code, expired, output, error = fixture.invoke(launcher, [*args, "--resume-turn", turn_id], env, workspace, 45)
        assert code == 0 and not expired and not script.failures, (output, error, script.failures)

    result = json.loads(output.splitlines()[-1])["result"]
    assert result["required_check"]["status"] == "passed"
    assert result["response"] == "Read and verified seed 17."
    assert (workspace / "checks").read_text() == "pass\n"
    assert not (workspace / "unexpected-effect").exists()
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    turn = CodingReceipts(journal, str(workspace), turn_id)
    turn.load()
    opening_policy = turn.opened.get("native_argument_enum_repair_hint")
    if policy == "brief":
        assert opening_policy == BRIEF_ENUM_ARGUMENT_REPAIR
    else:
        assert opening_policy is (True if enum_hints else None)
    assert turn.steps[0]["calls"] == [] and "unexpected-effect" not in json.dumps(turn.steps)
    service = HostService(journal, str(workspace), read_only=True)
    attempt, = [row["sequence"] for row in read_tool_inventory(journal, str(workspace), turn_id)["attempts"] if row["step"] == 0]
    scope = {"turn_id": turn_id, "attempt": attempt, "include_issues": True, "include_schema_fields": True}
    older = service.call("turn.tools", scope)
    latest = service.call("turn.tools", {**scope, "include_enum_constraints": True})
    assert json.loads(b64decode(older["data"]))["tool_execution"]["issue"] == diagnostic
    assert json.loads(b64decode(latest["data"]))["tool_execution"]["issue"] == (expected if enum_hints else diagnostic)


@pytest.mark.parametrize("mode", ["saved-reply", "recorded-rejection", "disabled", "grouped-correction", "no-verifier"])
def test_last_ordinary_argument_recovery_keeps_the_verifier_reserved(tmp_path, mode):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    answer = workspace / "answer.txt"
    answer.write_text("seed = 17\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'with Path("checks").open("a") as out: out.write("ran\\n")\n'
        'raise SystemExit(Path("answer.txt").read_text() != "seed = 24\\n")\n'
    )
    verifier = f"{shlex.quote(sys.executable)} verify.py"
    checked = mode != "no-verifier"
    enabled = mode != "disabled"
    successful = mode not in {"disabled", "grouped-correction"}
    reader = ("first-read", "read_file_lines", {"path": "answer.txt", "limit": 1})
    edit = ("corrected-edit", "edit_file", {"path": "answer.txt", "edits": [{"old": "seed = 17", "new": "seed = 24"}]})

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests) - 1
            catalog = {item["function"]["name"] for item in body.get("tools", ())}
            messages = body["messages"]
            if step == 0:
                return reader
            if step == 1:
                assert "seed = 17" in fixture.native_feedback(messages, reader[0])[-1][1]
                return "rejected-edit", "edit_file", {"path": "answer.txt", "edits": [{"new": "unexecuted-marker"}]}
            assert "unexecuted-marker" not in json.dumps(body)
            if step == 2 and enabled:
                assert "edit_file" in catalog and "read_file_lines" in catalog
                assert "Send one corrected native tool call" in messages[-1]["content"]
                assert "`edits[0].old` is required" in messages[-1]["content"]
                assert not (workspace / "checks").exists()
                return [edit, ("extra-read", *reader[1:])] if mode == "grouped-correction" else edit
            if checked and step == (3 if enabled else 2):
                assert catalog == {"run_command"}
                assert (answer.read_text() == "seed = 24\n") is successful
                return "exact-check", "run_command", {"command": verifier}
            assert not catalog
            return "Completed the requested edit." if successful else "The edit was rejected."

    cut = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def stop(self, kind, *args, **fields):
    rejection = kind == 'attempt.settled' and fields.get('tool_rejection')
    if rejection and os.environ['WAIRU_RECOVERY_CUT'] == 'saved-reply':
        os._exit(79)
    await original(self, kind, *args, **fields)
    if rejection:
        os._exit(79)

CodingReceipts.add = stop
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env["WAIRU_RECOVERY_CUT"] = mode
        profile = Path(flags[1])
        base = profile.read_text() + ("verifier_only_run_command=true\n" if checked else "")
        profile.write_text(base + ("" if enabled else "retry_argument_at_boundary=false\n"))
        catalog = "read_file_lines,edit_file,run_command" if checked else "read_file_lines,edit_file"
        args = [*flags[:2], "--output-format", "jsonl", "--engine", "lite",
                "--allowed-tools", catalog, "--tool-scope", catalog, "--max-tool-rounds", "3" if checked else "2"]
        verification = ["--require-check", verifier, "--reserve-check-round"] if checked else []
        launch = [*args, *verification, "--record-turn", "--require-edit", "answer.txt", "-p", "Change seed to 24."]
        code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", cut, *launch], env, workspace, 65)
        assert code == 79 and not expired and len(script.requests) == 2, (output, error, script.failures)
        frames = [json.loads(line) for line in output.splitlines()]
        turn_id = next(row["turn_id"] for row in frames if row["type"] == "turn.opened")
        assert answer.read_text() == "seed = 17\n" and not (workspace / "checks").exists()
        profile.write_text(base + f"retry_argument_at_boundary={str(not enabled).lower()}\n")
        entry = Path(sys.executable).with_name("wairu-next")
        code, expired, output, error = fixture.invoke(entry, [*args, "--resume-turn", turn_id], env, workspace, 65)
        assert code == (0 if successful else 7) and not expired and not script.failures, (output, error, script.failures)
        assert len(script.requests) == (5 if checked and enabled else 4)

    resumed = [json.loads(line) for line in output.splitlines()]
    rejection = next(row for row in resumed if row["type"] == "tools.rejected" and row["step"] == 1)
    assert bool(rejection.get("boundary_repair")) is enabled
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    turn = CodingReceipts(journal, str(workspace), turn_id)
    turn.load()
    assert turn.admitted_tool_round_limit == (3 if checked else 2)
    assert turn.tool_round_limit == turn.admitted_tool_round_limit + enabled
    assert turn.boundary_argument_repair_step == (2 if enabled else None)
    assert turn.steps[1]["calls"] == []
    if mode == "saved-reply":
        assert 1 in turn.reconciled_attempts
    if mode == "grouped-correction":
        assert not turn.steps[2]["calls"] and not turn.steps[2]["tool_rejection"]["repair"]
    assert answer.read_text() == f"seed = {24 if successful else 17}\n"
    if checked:
        assert turn.check_reminder_step == (3 if enabled else 2)
        assert (workspace / "checks").read_text() == "ran\n"
        result = resumed[-1]["result"]["required_check"]
        assert (result["status"], result["step"]) == ("passed" if successful else "failed", turn.check_reminder_step)
    else:
        assert not (workspace / "checks").exists()


@pytest.mark.skipif(os.name != "posix", reason="AVUI process fixture requires a PTY")
def test_avui_last_round_correction_requires_approval_after_restart(tmp_path, monkeypatch):
    import select

    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    answer = workspace / "answer.txt"
    answer.write_text("seed = 17\n")
    final = "Updated the seed to 24."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def answer(self, body):
            messages = body["messages"]
            encoded = json.dumps(messages)
            if fixture.TITLE in encoded and not body.get("tools"):
                return "Last-round recovery"
            self.step += 1
            if self.step == 1:
                return "rejected", "edit_file", {"path": "answer.txt", "edits": [{"new": "seed = 24"}]}
            if self.step == 2:
                assert "Send one corrected native tool call" in encoded and "edits[0].old" in encoded
                return "approved-edit", "edit_file", {"path": "answer.txt", "edits": [{"old": "seed = 17", "new": "seed = 24"}]}
            assert self.step == 3 and not body.get("tools")
            assert fixture.native_feedback(messages, "approved-edit")
            return final

    cut = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def stop(self, kind, *args, **fields):
    await original(self, kind, *args, **fields)
    if kind == 'attempt.settled' and fields.get('tool_rejection'):
        os._exit(79)

CodingReceipts.add = stop
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        common = [*flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--session", "last-round",
                  "--record-turns", "--max-tool-rounds", "1"]
        with Peer([sys.executable, "-B", "-c", cut, *common], env, workspace, 60, tmp_path / "initial.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Change seed = 17 to seed = 24 in answer.txt.\r")

            def stopped():
                code = peer.process.poll()
                if code is None and select.select([peer.output], [], [], 0)[0]:
                    try:
                        peer.read("the argument rejection to settle")
                    except ValueError:
                        code = peer.process.wait(timeout=2)
                return (code,) if code is not None else None

            assert until(stopped, seconds=40) == (79,), script.failures
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        assert turn.interactive and turn.boundary_argument_repair_step == 1 and not turn.approvals
        with Path(flags[1]).open("a") as profile:
            profile.write("retry_argument_at_boundary=false\n")
        entry = Path(sys.executable).with_name("wairu-next")
        with Peer([str(entry), *common, "--resume-turn", turn.id], env, workspace, 60, tmp_path / "resume.log") as peer:
            peer.terminal(b"/allow 1")
            assert answer.read_text() == "seed = 17\n"
            peer.send(b"/allow 1\r")
            peer.terminal(final.encode())

            def closed():
                if select.select([peer.output], [], [], 0)[0]:
                    peer.read("the last-round repair to close")
                turn.load()
                return turn.closed

            assert until(closed, seconds=20)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert not script.failures and script.step == 3
    assert answer.read_text() == "seed = 24\n"
    assert len(turn.approvals) == 1 and len(turn.results) == 1


@pytest.mark.parametrize("mode", ["declined-offer-cut", "wrong-result-cut", "disabled", "native", "no-reply"])
def test_reserved_check_local_fallback_uses_one_exact_approved_command(tmp_path, mode):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("seed = 17\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'with Path("checks").open("a") as out: out.write("pinned\\n")\n'
        'print("verified seed")\n'
    )
    pinned = f"{shlex.quote(sys.executable)} verify.py"
    rejected = f"{shlex.quote(sys.executable)} -c 'open(\"unexpected-effect\", \"w\").close()'"
    fallback = mode not in {"disabled", "native", "no-reply"}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            if step == 0:
                return "read-seed", "read_file_lines", {"path": "answer.txt", "limit": 1}
            if step == 1 or mode == "no-reply":
                [schema] = [tool["function"] for tool in body["tools"]]
                assert schema["name"] == "run_command" and schema["parameters"]["properties"]["command"]["enum"] == [pinned]
                assert "seed = 17" in fixture.native_feedback(messages, "read-seed")[-1][1]
                if mode == "no-reply":
                    return None
                if mode == "declined-offer-cut":
                    return "I will not run the check."
                return "native-verifier", "run_command", {"command": pinned if mode == "native" else rejected}
            assert step == 2 and mode != "disabled" and not body.get("tools")
            encoded = json.dumps(messages)
            assert "unexpected-effect" not in encoded and "verified seed" in encoded
            assert ("Wairu's local fallback" in encoded) is fallback
            assert not any((item.get("tool_call_id") or "").startswith("wairu-verifier-") for item in messages)
            assert bool(fixture.native_feedback(messages, "native-verifier")) is (mode == "native")
            return "The exact verifier passed."

    cut = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
add, add_call = CodingReceipts.add, CodingReceipts.add_call

async def stop(self, kind, *args, **fields):
    await add(self, kind, *args, **fields)
    if kind == 'check.local_fallback' and os.environ['WAIRU_VERIFIER_CUT'] == 'declined-offer-cut':
        os._exit(79)

async def stop_result(self, kind, step, wire_id, **fields):
    await add_call(self, kind, step, wire_id, **fields)
    if kind == 'tool.result' and wire_id.startswith('wairu-verifier-'):
        os._exit(79)

CodingReceipts.add = stop
CodingReceipts.add_call = stop_result
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env["WAIRU_VERIFIER_CUT"] = mode
        path = Path(flags[1])
        base = path.read_text() + "verifier_only_run_command=true\n"
        if mode == "no-reply":
            base = base.replace('thinking="disabled"', 'thinking="disabled"\nmax_retries=0')
        path.write_text(base + ("local_verifier_fallback=false\n" if mode == "disabled" else ""))
        args = [*flags[:2], "--engine", "lite", "--max-tool-rounds", "2", "--output-format", "jsonl",
                "--allowed-tools", "read_file_lines,run_command", "--tool-scope", "read_file_lines,run_command"]
        initial = [*args, "--record-turn", "--require-check", pinned, "--reserve-check-round", "-p", "Read the seed and verify it."]
        entry = Path(sys.executable).with_name("wairu-next")
        if fallback:
            code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", cut, *initial], env, workspace, 55)
            assert code == 79 and not expired and len(script.requests) == 2, (output, error, script.failures)
            assert (workspace / "checks").exists() == (mode == "wrong-result-cut")
            turn_id = next(frame["turn_id"] for line in output.splitlines() if (frame := json.loads(line))["type"] == "turn.opened")
            path.write_text(base + "local_verifier_fallback=false\n")
            code, expired, output, error = fixture.invoke(entry, [*args, "--resume-turn", turn_id], env, workspace, 55)
        else:
            code, expired, output, error = fixture.invoke(entry, initial, env, workspace, 55)
        if mode == "no-reply":
            assert code != 0 and not expired and not script.failures and len(script.requests) >= 2, (output, error, script.failures)
            assert all(row["body"] == script.requests[1]["body"] for row in script.requests[2:])
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [stream] = journal.streams(str(workspace), "coding")
            turn = CodingReceipts(journal, str(workspace), stream["id"])
            turn.load()
            assert turn.inflight == 1 and set(turn.steps) == {0}
            assert turn.local_verifier_fallback is None and not (workspace / "checks").exists()
            return
        assert code == (7 if mode == "disabled" else 0) and not expired and not script.failures, (output, error, script.failures)
        assert len(script.requests) == (2 if mode == "disabled" else 3)

    frames = [json.loads(line) for line in output.splitlines()]
    result = frames[-1]["result"]
    assert result["required_check"]["status"] == ("missing" if mode == "disabled" else "passed")
    assert not (workspace / "unexpected-effect").exists()
    if mode != "disabled":
        assert (workspace / "checks").read_text() == "pinned\n"
    turn = CodingReceipts(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace), result["turn_id"])
    turn.load()
    assert bool(turn.local_verifier_fallback) is fallback
    if fallback:
        [event] = [row for row in frames if row["type"] == "check.local_fallback"]
        assert event["model_result_sequence"] < event["at"] == turn.step_sequences[1]
        assert turn.result_sequences[turn.call_key(1, turn.local_verifier_fallback["call"]["id"])] == result["required_check"]["result_sequence"]


@pytest.mark.skipif(os.name != "posix", reason="AVUI process fixture requires a PTY")
@pytest.mark.parametrize("approve", [True, False], ids=["approve", "deny"])
def test_avui_local_verifier_reuses_its_pending_approval_after_restart(tmp_path, monkeypatch, approve):
    import select

    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("seed = 17\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\nwith Path("checks").open("a") as out: out.write("ran\\n")\n'
    )
    pinned = f"{shlex.quote(sys.executable)} verify.py"
    final = "Recorded the verifier outcome."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def answer(self, body):
            messages = body["messages"]
            encoded = json.dumps(messages)
            if fixture.TITLE in encoded and not body.get("tools"):
                return "Local verifier approval"
            self.step += 1
            if self.step == 1:
                return "read-seed", "read_file_lines", {"path": "answer.txt", "limit": 1}
            if self.step == 2:
                [tool] = body["tools"]
                assert tool["function"]["name"] == "run_command"
                return "The model produced no verifier call."
            assert self.step == 3 and not body.get("tools") and "Wairu's local fallback" in encoded
            return final

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        with Path(flags[1]).open("a") as profile:
            profile.write("local_verifier_fallback=true\n")
        entry = str(Path(sys.executable).with_name("wairu-next"))
        common = [entry, *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--session", "verifier",
                  "--record-turns", "--max-tool-rounds", "2"]
        verification = ["--require-check", pinned, "--reserve-check-round", "--check-tail-lines", "3"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        with Peer([*common, *verification], env, workspace, 60, tmp_path / "offer.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Read the seed and run the required verification.\r")
            peer.terminal(b"/allow 1")
            [stream] = journal.streams(str(workspace), "coding")
            turn = CodingReceipts(journal, str(workspace), stream["id"])
            turn.load()
            [offer] = turn.pending_approval_requests()
            assert turn.local_verifier_fallback["call"]["arguments"] == {"command": pinned, "output_tail_lines": 3}
            assert offer["step"] == 1 and not (workspace / "checks").exists()
            peer.kill()
        with Peer([*common, "--resume-turn", turn.id], env, workspace, 60, tmp_path / "resumed.log") as peer:
            peer.terminal(b"/allow 1")
            turn.load()
            [restored] = turn.pending_approval_requests()
            assert restored["request_id"] == offer["request_id"] and not (workspace / "checks").exists()
            peer.send(b"/allow 1\r" if approve else b"/deny 1\r")
            peer.terminal(final.encode())

            def closed():
                if select.select([peer.output], [], [], 0)[0]:
                    peer.read("the verifier outcome to close")
                turn.load()
                return turn.closed

            assert until(closed, seconds=20)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert not script.failures and script.step == 3
    assert turn.closed["required_check"]["status"] == ("passed" if approve else "denied")
    if approve:
        assert (workspace / "checks").read_text() == "ran\n"
    else:
        assert not (workspace / "checks").exists()


@pytest.mark.parametrize("policy", [True, 2, 3], ids=["legacy-offset", "literal-seek", "repeat-seek"])
def test_large_file_feedback_offloads_before_first_send_and_reopens_after_a_kill(tmp_path, policy):
    from benchmarks import replacement as fixture
    from wairu.cli.turn_watch import format_watch_record, watch_turn
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory, valid_tool_execution
    from wairu.sessions.trace_timeline import format_timeline, inspect_timeline

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "source.txt"
    original = "FILE_START\n" + "a" * 4100 + "ORIGINAL-MIDDLE" + "b" * 4100 + "\nFILE_END"
    changed = original.replace("ORIGINAL-MIDDLE", "CHANGED-MIDDLE").replace("FILE_END", "CHANGED-END")
    source.write_text(original)
    searchable = policy is not True
    repeated = policy == 3
    source_reads = 2 if repeated else 1

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            catalog = {tool["function"]["name"]: tool["function"]["parameters"] for tool in body.get("tools", ())}
            request = len(self.requests)
            if request <= source_reads + 1:
                assert ("match" in catalog["read_saved_text"]["properties"]) is searchable
            if request == 1:
                return "source", "read_file", {"path": "source.txt"}
            _, reply = fixture.native_feedback(messages, "source")
            assert "ORIGINAL-MIDDLE" not in reply[1] and len(reply[1].encode()) < 1000
            projection = json.loads(reply[1])
            assert projection["path"] == "source.txt" and projection["available_bytes"] > 8000
            assert "FILE_START" in projection["head"] and "FILE_END" in projection["tail"]
            if repeated:
                if request == 2:
                    return "repeat", "read_file", {"path": "source.txt"}
                _, repeat = fixture.native_feedback(messages, "repeat")
                again = json.loads(repeat[1])
                assert again["path"] == projection["path"] and again["available_bytes"] == projection["available_bytes"]
                assert again["saved_text"] != projection["saved_text"] and type(again["unchanged_since_result"]) is int
                assert "head" not in again and "tail" not in again
                assert len(repeat[1].encode()) < len(reply[1].encode()) * .6
                projection = again
            if request == source_reads + 1:
                selector = {"match": "ORIGINAL-MIDDLE"} if searchable else {"offset": 4000}
                return "reopen", "read_saved_text", {"ref": projection["saved_text"], **selector, "limit": 256}
            _, evidence = fixture.native_feedback(messages, "reopen")
            page = json.loads(evidence[1])
            assert "ORIGINAL-MIDDLE" in page["data"] and "CHANGED" not in page["data"]
            if searchable:
                assert page["match_start"] == page["start"]
                assert page["match_end"] - page["match_start"] == len("ORIGINAL-MIDDLE")
            if repeated and request == source_reads + 2:
                return "current", "read_file", {"path": "source.txt"}
            if repeated:
                _, current = fixture.native_feedback(messages, "current")
                fresh = json.loads(current[1])
                assert "CHANGED-END" in fresh["tail"] and "unchanged_since_result" not in fresh
            return "Recovered original source evidence."

    cut = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def save_and_cut(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == 'feedback.offloaded' and body['step'] == CUT_STEP:
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = save_and_cut
next_main()
"""
    cut = f"CUT_STEP = {source_reads}\n" + cut
    if not repeated:
        cut = (
            "from wairu.cli.commands import print_cmd\n"
            f"print_cmd.offload_file_feedback_from_config = lambda section, **options: {policy!r}\n"
            + cut
        )
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        base = profile.read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"').replace(
            '[providers.deepseek]', '[providers.openrouter]',
        )
        # This fixture reopens the saved bytes after changing the working copy.
        historical = '\n[wairu.compaction]\nretire_whole_file_sources=false\n'
        profile.write_text(base + "offload_file_feedback=true\n" + historical)
        args = [*flags[:2], "--output-format", "jsonl", "--model", f"openrouter:{fixture.MODEL}"]
        opening_trace, resumed_trace = tmp_path / "file-before.jsonl", tmp_path / "file-resumed.jsonl"
        code, expired, output, error = fixture.invoke(
            entry, [*args, "--record-turn", "--preview-context", "-p", "Recover original source evidence."],
            env, workspace, 40,
        )
        assert code == 0 and not expired and not script.requests, (output, error)
        preview = json.loads(output.splitlines()[-1])["result"]
        assert preview["offload_file_feedback"] and "read_saved_text" in preview["tools"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", cut, *args, "--record-turn", "--trace-context", "--trace-file", str(opening_trace),
                             "-p", "Recover original source evidence."],
            env, workspace, 40,
        )
        assert code == -signal.SIGKILL and not expired and len(script.requests) == source_reads, (output, error, script.failures)
        opening_offloads = [row for row in map(json.loads, output.splitlines()) if row["type"] == "context.feedback_offloaded"]
        assert len(opening_offloads) == source_reads
        offload = opening_offloads[-1]
        assert offload["file_results"] == 1 and offload["projected_bytes"] < 1000
        profile.write_text(base + historical)
        source.write_text(changed)
        code, expired, output, error = fixture.invoke(
            entry, [*args, "--resume-turn", offload["turn_id"], "--trace-context", "--trace-file", str(resumed_trace)],
            env, workspace, 40,
        )
        assert code == 0 and not expired and len(script.requests) == source_reads + 2 + repeated, (
            output, error, script.failures,
        )
        frames = list(map(json.loads, output.splitlines()))
        [replayed] = [row for row in frames if row["type"] == "context.feedback_offloaded" and row["at"] == offload["at"]]
        assert replayed["replayed"] and replayed["projected_bytes"] == offload["projected_bytes"]
        assert frames[-1]["result"]["response"] == "Recovered original source evidence."
        assert source.read_text() == changed

        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        turn = CodingReceipts(journal, str(workspace), offload["turn_id"])
        turn.load()
        admitted = turn.opened["offload_file_feedback"]
        assert type(admitted) is type(policy) and admitted == policy
        [page] = turn.saved_text_pages.values()
        assert page["feedback_offload_sequence"] == offload["at"]
        assert page["source_result_sequence"] == turn.result_sequences[
            turn.call_key(source_reads - 1, "repeat" if repeated else "source")
        ]
        if repeated:
            projection = json.loads(turn.offloaded_feedback[source_reads]["feedback"]["repeat"])
            assert projection["unchanged_since_result"] == turn.result_sequences[turn.call_key(0, "source")]
        inventory = read_tool_inventory(journal, str(workspace), turn.id)
        attempt, = [row["sequence"] for row in inventory["attempts"] if row["step"] == source_reads]
        view = read_tool_inventory(journal, str(workspace), turn.id, attempt)
        execution = view["tool_execution"]
        assert execution["calls"][0]["saved_text_page"] == page
        assert valid_tool_execution(execution, proposal=view["outcome_sequence"], through=view["through_seq"])
        code, expired, output, error = fixture.invoke(
            entry, [*flags[:2], "turn", "usage", turn.id, "--json"], env, workspace, 20,
        )
        assert code == 0 and not expired, (output, error)
        usage = json.loads(output)
        all_offloads = opening_offloads + [row for row in frames if row["type"] == "context.feedback_offloaded"
                                          and not row["replayed"]]
        assert usage["file_feedback_offload"]["saved_bytes"] == sum(
            row["original_bytes"] - row["projected_bytes"] for row in all_offloads
        )
        assert usage["file_feedback_offload"].get("unchanged_results", 0) == int(repeated)
        assert replayed.get("unchanged_file_results", 0) == int(repeated)
        assert ("1 unchanged reread" in json.dumps(usage["rows"])) is repeated
        assert "shell_feedback_offload" not in usage

        timeline = inspect_timeline([opening_trace, resumed_trace], journal=journal, workspace=str(workspace))
        events = {row["sequence"]: row for row in timeline["events"]}
        assert events[offload["at"]]["feedback_offload"] == {key: offload[key] for key in (
            "original_bytes", "projected_bytes", "projected_results", "file_results", "shell_results",
        )} | ({"unchanged_file_results": 1} if repeated else {})
        assert events[page["result_sequence"]]["saved_text_page"] == page
        prepared = [item for event in timeline["events"] for observed in event.get("observed_in", ())
                    for route in observed.get("routes", ())
                    for item in route.get("prepared_feedback", {}).get("selection", ())]
        file_feedback = next(item for item in prepared if item["result_sequence"] == page["source_result_sequence"])
        assert (file_feedback["status"], file_feedback["projection_kind"], file_feedback["projection_bytes"]) == (
            "matched", "file_offload", offload["projected_bytes"],
        )
        recovered_range = next(item for item in prepared if item["result_sequence"] == page["result_sequence"])
        assert recovered_range["status"] == "matched" and recovered_range["saved_text_page"] == page
        text = format_timeline(timeline)
        assert "File feedback offloaded" in text and "Historical bytes" in text

        watched = []
        watch_turn(journal, str(workspace), turn.id, watched.append, after=offload["at"] - 1, once=True)
        by_sequence = {row["sequence"]: row for row in watched if row["type"] == "receipt"}
        assert "1 file result" in format_watch_record(by_sequence[offload["at"]])
        assert ("1 unchanged reread" in format_watch_record(by_sequence[offload["at"]])) is repeated
        read = by_sequence[page["result_sequence"]]
        assert read["events"][0]["saved_text_page"] == page and "Historical bytes" in format_watch_record(read)
        assert all(private not in json.dumps([timeline, watched]) for private in ("source.txt", "ORIGINAL-MIDDLE", "CHANGED"))


@pytest.mark.parametrize("managed", [False, True], ids=["direct", "foreground"])
def test_compiler_location_survives_clipped_output_and_restart(tmp_path, managed):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    compiler = shutil.which("g++")
    if not entry.is_file() or not compiler:
        pytest.skip("Requires the installed Wairu NEXT entry point and g++")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "engine.cpp").write_text("int score() {\n    return unopened_position;\n}\n")
    command = f"{shlex.quote(compiler)} -std=c++20 -fsyntax-only -fdiagnostics-color=never engine.cpp"
    build = {"command": command, "output_tail_lines": 1}
    verifier = f"{command} -Wall"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            request = len(self.requests)
            if request == 1:
                return "build", "run_command", build
            if request == 2:
                _, feedback = fixture.native_feedback(messages, "build")
                header, preview = feedback[1].split("--- stderr ---", 1)
                assert "Exit code: 1" in header
                assert "engine.cpp:2:12" in header and "read_file_lines" in header
                assert "engine.cpp:2:12" not in preview
                return "inspect", "read_file_lines", {"path": "engine.cpp", "offset": 2, "limit": 1}
            if request == 3:
                _, feedback = fixture.native_feedback(messages, "inspect")
                assert "return unopened_position;" in feedback[1]
                return "edit", "edit_file", {
                    "path": "engine.cpp", "edits": [{"old": "return unopened_position;", "new": "return 0;"}],
                }
            if request == 4:
                return "verify", "run_command", {**build, "command": verifier}
            assert request == 5
            _, feedback = fixture.native_feedback(messages, "verify")
            assert "Exit code: 0" in feedback[1] and "Compiler error locations" not in feedback[1]
            return "The corrected source compiles."

    cut = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def after_result(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and step == 0 and body.get('executed'):
        os.kill(os.getpid(), signal.SIGKILL)
CodingReceipts.add_call = after_result
next_main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"')
                           .replace('[providers.deepseek]', '[providers.openrouter]') +
                           ("\n[wairu.plugins.shell]\nmanaged_foreground=true\n" if managed else ""))
        common = [*flags[:2], "--output-format", "jsonl", "--engine", "lite", "--model", f"openrouter:{fixture.MODEL}",
                  "--allowed-tools", "run_command,edit_file,read_file_lines"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", cut, *common, "--record-turn", "--require-check", verifier,
                             "--check-tail-lines", "1", "-p", "Find and repair the compiler error."], env, workspace, 45,
        )
        assert code == -signal.SIGKILL and not expired and len(script.requests) == 1, (output, error, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        [record] = turn.results.values()
        result = record["result"]
        assert result["result"]["compiler_locations"] == [{"path": "engine.cpp", "line": 2, "column": 12}]
        assert ("job_id" in result["result"]) is managed
        artifact_id = result["output_artifacts"]["stderr"]["artifact_id"]
        (turn.output_directory / (artifact_id.replace("-", "") + ".bin")).rename(tmp_path / artifact_id)
        code, expired, output, error = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 60)
        assert code == 0 and not expired and not script.failures and len(script.requests) == 5, (output, error, script.failures)
        result = json.loads(output.splitlines()[-1])["result"]
        assert result["required_check"]["status"] == "passed"
        assert (workspace / "engine.cpp").read_text() == "int score() {\n    return 0;\n}\n"


@pytest.mark.parametrize("managed", [False, True], ids=["failed-test", "collection-import"])
def test_saved_pytest_failure_repairs_the_required_check_after_restart(tmp_path, managed):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    test_file = workspace / "test_repetition.py"
    test_file.write_text(
        "import pytest\nfrom chess_rules import REPETITIONS\n\n"
        '@pytest.mark.parametrize("case", ["double-push", "pinned-target"])\n'
        "def test_automatic_draw(case):\n    assert REPETITIONS == 5, case\n"
    )
    module = workspace / "chess_rules.py"
    if not managed:
        module.write_text("REPETITIONS = 4\n")
    nodes = ["test_repetition.py"] if managed else [
        f"test_repetition.py::test_automatic_draw[{case}]" for case in ("double-push", "pinned-target")
    ]
    command = shlex.join([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    check = {"command": command, "output_tail_lines": 1}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request == 1:
                return "check", "run_command", check
            if request == 2:
                _, feedback = fixture.native_feedback(body["messages"], "check")
                header, preview = feedback[1].split("--- stdout ---", 1)
                assert all(node in header and node not in preview for node in nodes)
                assert "Observed Python failure locations" in header and "test_repetition.py" in header
                if managed:
                    assert "Missing Python imports: chess_rules" in header
                    assert "Check the verifier's interpreter" in json.dumps(body["messages"])
                    return "repair", "write_file", {"path": module.name, "content": "REPETITIONS = 5\n"}
                assert all(shlex.quote(node) in header for node in nodes)
                return "repair", "edit_file", {
                    "path": module.name, "edits": [{"old": "REPETITIONS = 4", "new": "REPETITIONS = 5"}],
                }
            if request == 3:
                return "verify", "run_command", check
            assert request == 4
            _, feedback = fixture.native_feedback(body["messages"], "verify")
            assert "Exit code: 0" in feedback[1] and "Pytest failures" not in feedback[1]
            return "The repetition test passed."

    cut = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def after_result(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and step == 0 and body.get('executed'):
        os.kill(os.getpid(), signal.SIGKILL)
CodingReceipts.add_call = after_result
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + ("\n[wairu.plugins.shell]\nmanaged_foreground=true\n" if managed else ""))
        common = [*flags[:2], "--output-format", "jsonl", "--model", f"deepseek:{fixture.MODEL}",
                  "--allowed-tools", "run_command,edit_file,write_file"]
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *common, "--record-turn", "--require-check", command,
                             "--check-tail-lines", "1", "-p", "Repair the failure reported by the required check."],
            env, workspace, 45,
        )
        assert code == -signal.SIGKILL and not expired and len(script.requests) == 1, (stdout, stderr, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        [record] = turn.results.values()
        result = record["result"]
        details = result["result"]["pytest_failure_details"]
        assert [row["test"] for row in details["failures"]] == nodes
        assert all(row["state"] == ("error" if managed else "failed") for row in details["failures"])
        assert details["missing_imports"] == (["chess_rules"] if managed else [])
        assert turn.opened["python_verifier_sites"] is True
        assert result["result"]["python_failure_sites"][0]["path"] == "test_repetition.py"
        artifact = result["output_artifacts"]["stdout"]["artifact_id"]
        (turn.output_directory / (artifact.replace("-", "") + ".bin")).rename(tmp_path / artifact)
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\npython_verifier_sites=false\n",
        ))
        code, expired, stdout, stderr = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 65)
        assert code == 0 and not expired and not script.failures and len(script.requests) == 4, (stdout, stderr, script.failures)
        assert json.loads(stdout.splitlines()[-1])["result"]["required_check"]["status"] == "passed"
        assert module.read_text() == "REPETITIONS = 5\n"


def test_verifier_only_shell_leaves_the_last_ordinary_round_for_repair(tmp_path):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("broken\n")
    (workspace / "gate.py").write_text(
        "from pathlib import Path\n"
        "with Path('checks').open('a') as log: log.write('called\\n')\n"
        "assert Path('answer.txt').read_text() == 'fixed\\n', 'answer is still broken'\n"
    )
    command = shlex.join([sys.executable, "-B", "gate.py"])
    probe = shlex.join([sys.executable, "-B", "-c", "from pathlib import Path; Path('unauthorized').touch()"])
    check = {"command": command, "timeout": 30, "output_tail_lines": 1}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            tools = {tool["function"]["name"]: tool["function"] for tool in body.get("tools", [])}
            if request <= 4:
                schema = tools["run_command"]["parameters"]
                assert set(schema["required"]) == set(check)
                assert {name: prop["enum"][0] for name, prop in schema["properties"].items()} == check
                assert schema["additionalProperties"] is False
            if request == 1:
                return "outside", "run_command", {"command": probe}
            if request == 2:
                assert "Tool round rejected" in json.dumps(body["messages"]) or "invalid" in json.dumps(body["messages"])
                return "failed-check", "run_command", check
            if request == 3:
                assert "edit_file" in tools
                assert "The required check failed on the current candidate" in json.dumps(body["messages"])
                assert "One ordinary tool round remains" in json.dumps(body["messages"])
                _, feedback = fixture.native_feedback(body["messages"], "failed-check")
                assert "answer is still broken" in feedback[1]
                return "repair", "edit_file", {
                    "path": "answer.txt", "edits": [{"old": "broken", "new": "fixed"}],
                }
            if request == 4:
                assert set(tools) == {"run_command"}
                return "passing-check", "run_command", check
            assert request == 5 and not tools
            return "Verified the repair."

    cut = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add_call
async def after_result(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and wire_id == 'failed-check':
        os.kill(os.getpid(), signal.SIGKILL)
CodingReceipts.add_call = after_result
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        original = profile.read_text() + "finish_after_check=true\nverifier_only_run_command=true\n"
        profile.write_text(original)
        common = [*flags[:2], "--output-format", "jsonl", "--model", f"deepseek:{fixture.MODEL}",
                  "--allowed-tools", "run_command,edit_file"]
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *common, "--record-turn", "--require-check", command, "--reserve-check-round",
                             "--check-tail-lines", "1", "--check-timeout", "30", "--max-tool-rounds", "4",
                             "-p", "Repair the candidate and verify it."], env, workspace, 55,
        )
        assert code == -signal.SIGKILL and not expired and len(script.requests) == 2, (stdout, stderr, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        assert turn.opened["verifier_only_run_command"] is True
        assert turn.steps[0]["tool_rejection"]["repair"] and not turn.steps[0]["calls"]
        assert list(turn.effects) == [turn.call_key(1, "failed-check")]
        assert (workspace / "checks").read_text() == "called\n"
        profile.write_text(original.replace("verifier_only_run_command=true", "verifier_only_run_command=false"))
        code, expired, stdout, stderr = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 65)
        assert code == 0 and not expired and not script.failures and len(script.requests) == 5, (stdout, stderr, script.failures)
        result = json.loads(stdout.splitlines()[-1])["result"]["required_check"]
        assert result["status"] == "passed" and result["verifier_only_run_command"] is True
        assert (workspace / "checks").read_text() == "called\n" * 2 and not (workspace / "unauthorized").exists()


@pytest.mark.parametrize("policy", ["HOST_TOOL_VALIDATION_POLICY", "SYMBOL_SUGGESTION_POLICY", "VERIFIER_ONLY_SHELL_POLICY"],
                         ids=["range-outcomes", "suggestions-only", "previous-policy"])
def test_missing_symbol_recovers_its_exact_candidate_and_revision(tmp_path, policy):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_inventory_receipts import read_tool_receipt
    from wairu.sessions.turn_usage import read_turn_usage

    legacy = policy == "VERIFIER_ONLY_SHELL_POLICY"
    classifies_ranges = policy == "HOST_TOOL_VALIDATION_POLICY"
    pytest.importorskip("tree_sitter_cpp")
    pytest.importorskip("semantiscan.analysis.symbol_suggestions")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "engine.cpp"
    source.write_text("namespace chess { class Position { public: int make(int value) const; };\n"
                      "int Position::make(int value) const { return value + 1; }\n"
                      "struct Game { int make_move(int value) { return value; } }; }\n")
    query = {"path": source.name, "symbol": "Position::make_move"}
    selector = "chess::Position::make(int value) const"
    exact = {**query, "symbol": selector}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            if request == 1:
                return "lookup", "read_file_ranges", {"ranges": [query]}
            if request == 2:
                _, feedback = fixture.native_feedback(body["messages"], "lookup")
                [result] = json.loads(feedback[1])["results"]
                assert result["code"] == "symbol_not_found"
                if legacy:
                    assert set(result) == {"error", "code"}
                    return "The exact spelling was absent."
                [hint] = result["suggestions"]
                assert hint == {"selector": selector, "qualified_name": "chess::Position::make", "start_line": 2, "end_line": 2}
                assert "expected_revision" in result["guidance"]
                return "stale", "read_file_ranges", {"ranges": [
                    {**exact, "expected_revision": result["revision"]}, {"path": source.name, "offset": 2, "limit": 1},
                ]}
            if request == 3:
                _, feedback = fixture.native_feedback(body["messages"], "stale")
                error, page = json.loads(feedback[1])["results"]
                assert "revision changed" in error["error"] and "lines" not in error
                assert "value + 1" in page["lines"][0]
                return "current", "read_file_ranges", {"ranges": [exact]}
            assert request == 4
            _, feedback = fixture.native_feedback(body["messages"], "current")
            [result] = json.loads(feedback[1])["results"]
            assert result["symbol"]["selector"] == selector and "value + 1" in result["lines"][0]
            return "Opened the current declaration."

    cut = """
import os
import signal
from wairu.cli.commands import print_cmd
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions import tool_outcomes
print_cmd.HOST_TOOL_VALIDATION_POLICY = getattr(tool_outcomes, os.environ['RANGE_READ_TEST_POLICY'])
original = CodingReceipts.add_call
async def after_result(self, kind, step, wire_id, **body):
    await original(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and wire_id == 'lookup':
        os.kill(os.getpid(), signal.SIGKILL)
CodingReceipts.add_call = after_result
next_main()
"""
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["RANGE_READ_TEST_POLICY"] = policy
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + "\n[wairu.plugins.files]\nbatch_reads=true\n")
        common = [*flags[:2], "--output-format", "jsonl", "--model", f"deepseek:{fixture.MODEL}",
                  "--allowed-tools", "read_file_ranges"]
        code, expired, stdout, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *common, "--record-turn", "-p", "Find the position move implementation."],
            env, workspace, 45,
        )
        assert code == -signal.SIGKILL and not expired and len(script.requests) == 1, (stdout, stderr, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        key = turn.call_key(0, "lookup")
        save = turn.result_sequences[key]
        assert ("suggestions" in turn.results[key]["result"]["result"]["results"][0]) is not legacy
        with source.open("a") as output:
            output.write("// New source revision after the process cut.\n")
        code, expired, stdout, stderr = fixture.invoke(entry, [*common, "--resume-turn", turn.id], env, workspace, 65)
        assert code == 0 and not expired and not script.failures and len(script.requests) == (2 if legacy else 4), (
            stdout, stderr, script.failures,
        )
        turn.load()
        assert turn.result_sequences[key] == save
        frames = [json.loads(line) for line in stdout.splitlines()]
        calls = frames[-1]["result"]["tool_calls"]
        [lookup] = [row for row in frames if row["type"] == "tool.settled" and row["call_id"] == "lookup"]
        if classifies_ranges:
            assert lookup["ok"] is False and lookup["source_ranges"] == {"succeeded": 0, "failed": 1}
            assert [(row["ok"], row["source_ranges"]) for row in calls] == [
                (False, {"succeeded": 0, "failed": 1}), (True, {"succeeded": 1, "failed": 1}),
                (True, {"succeeded": 1, "failed": 0}),
            ]
            read = read_tool_receipt(journal, str(workspace), save, turn_id=turn.id)
            assert read["state"] == "failed" and read["source_ranges"] == lookup["source_ranges"]
            counts = read_turn_usage(journal, str(workspace), turn.id)["tool_activity"]
            assert counts["by_tool"]["read_file_ranges"] == {"failed": 1, "succeeded": 2}
            assert counts["local_reads"]["batch_ranges"] == {"failed": 2, "succeeded": 2}
        else:
            assert lookup["ok"] is True and "source_ranges" not in lookup
            assert all(row["ok"] and "source_ranges" not in row for row in calls)


def test_inherited_saved_text_eviction_preserves_plain_quotes_and_removes_empty_pointers():
    from wairu.sessions.handoff_summary import json_line
    from wairu.sessions.saved_text_reads import saved_text_prefix

    kept = {"source": "kept", "saved_text": "1" * 32}
    evicted = {"source": "evicted", "saved_text": "2" * 32}
    pointer = {"source": "pointer", "saved_text": "3" * 32}
    detail = {"role": "tool", "result_for": "native", "head": 'Historical text containing literal "saved_text"'}
    # The inherited ref is valid for exactly one occurrence.
    foreign = {"source": "other-turn", "saved_text": kept["saved_text"], **detail}
    prefix = "Previous history.\n" + "\n".join(map(json_line, [kept, {**evicted, **detail}, pointer, foreign])) + "\n\n"
    retained = saved_text_prefix(prefix, {kept["source"]: kept["saved_text"]})
    expected = [kept, {"source": "evicted", **detail}, {"source": "other-turn", **detail}]
    assert retained == "Previous history.\n" + "\n".join(map(json_line, expected)) + "\n\n"


def test_legacy_saved_text_roster_requires_the_exact_inherited_prefix():
    from wairu.sessions.saved_text_reads import MAX_SAVED_TEXT_READS, inherited_saved_text_roster

    earlier = {"source": "original-result", "ref": "1" * 32}
    added = {"source": "later-result", "ref": "2" * 32}
    previous = {"source_ids": ["original-result"], "text": "Earlier rendering", "saved_text_reads": [earlier]}
    cut = {"source_ids": ["original-result", "later-result"], "text": "Earlier rendering\n\nLater rendering",
           "saved_text_reads": [added]}
    assert inherited_saved_text_roster(previous, cut) == [earlier, added]
    assert cut["saved_text_reads"] == [added]

    for mismatched in (
        {"text": "Different rendering\n\nLater rendering"},
        {"source_ids": ["unrelated-result", "later-result"]},
        {"saved_text_reads": [earlier, added]},
        {"saved_text_reads": [added] * MAX_SAVED_TEXT_READS},
    ):
        assert inherited_saved_text_roster(previous, {**cut, **mismatched}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["context.headless_compacted", "context.interactive_compacted", "context.worker_compacted"])
async def test_invalid_rolling_cut_is_rejected_before_journaling(tmp_path, kind):
    from wairu.sessions.coding_receipts import CodingReceipts, RejectedRollingCut
    from wairu.sessions.journal import SessionJournal

    turn = CodingReceipts(SessionJournal(tmp_path / "journal"), str(tmp_path))
    if kind == "context.worker_compacted":
        turn.stream_category = "swarm-turn"
    turn.record = AsyncMock()
    with pytest.raises(RejectedRollingCut, match="Invalid rolling context compaction receipt"):
        await turn.add(kind, "2", step=2)
    turn.record.assert_not_awaited()


@pytest.mark.parametrize(("reopen", "reader", "indexed"), [
    (False, "read_file", False), (True, "read_file", False), (True, "read_file_lines", False),
    (True, "read_file_ranges", False), (True, "read_file_ranges", True), (True, "read_file_ranges", "mixed"),
    (True, "read_file_ranges", "legacy"), (True, "read_file_ranges", "mixed-v8"),
    (True, "read_file_ranges", "raw-match-source"), (True, "read_file_ranges", "legacy-raw-match"),
    (True, "grep", False), (True, "grep", "grouped-match"), (True, "read_file_lines", "single-line"),
], ids=["live-only", "whole-file", "numbered-page", "batch-pages", "indexed-batch-page", "mixed-batch-page",
        "legacy-indexed-batch-page", "version-eight-mixed-batch", "raw-match-source", "legacy-raw-match",
        "grep-flat", "grep-grouped-match", "single-numbered-line"])
def test_headless_reopens_compacted_text_without_rereading_the_file(tmp_path, reopen, reader, indexed):
    from benchmarks import replacement as fixture
    from benchmarks.chess_observations import report_trial
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.headless_compaction import HEADLESS_COMPACTION_EVENT
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.saved_text_reads import SavedTextReader
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory, valid_tool_execution

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    middle = "ORIGINAL-MIDDLE"
    original = "archived page " * 340 + middle + "-κ" + " archived page" * 330
    batched = reader == "read_file_ranges"
    grep = reader == "grep"
    grep_match = indexed == "grouped-match"
    single_line = indexed == "single-line"
    raw_match = indexed in ("raw-match-source", "legacy-raw-match")
    match_source = indexed == "raw-match-source"
    indexed = False if raw_match or grep or single_line else indexed
    mixed = indexed in ("mixed", "mixed-v8")
    notes_index = 3 if mixed else 2
    archived_row = "3|Original second α field."
    target_line = 52
    target_row = f"{target_line}|Original declaration {middle}-κ"
    if single_line:
        rows = [f"Historical line {number} " + "old evidence " * 7 for number in range(1, 96)]
        rows[target_line - 1] = target_row.split("|", 1)[1]
        rows[target_line] += "more old evidence " * 20
        original = "\n".join(rows) + "\n"
    notes_range = {"path": "notes.txt", "limit": 1}
    if batched:
        original = "archived page " * 130 + middle + "-κ" + " archived page" * 130
        notes = "Old notes from the second workspace file. " * 91
        if indexed:
            notes_range.update(offset=3, limit=2)
            notes = "first\nsecond\n" + archived_row.split("|", 1)[1] + "\n" + notes
        (workspace / "notes.txt").write_text(notes)
    if grep:
        rows = [f"ARCHIVE-MATCH {number}\t" + "prior context " * 22 for number in range(26)]
        rows[13] += " " + middle + "-κ"
        original = "\n".join(rows) + "\n"
        (workspace / "notes.txt").write_text("ARCHIVE-MATCH from a second file.\n")
    (workspace / "evidence.txt").write_text(original)
    (workspace / "task-state.txt").write_text("The historical field is in the middle.\n")
    task = "Read the evidence and locate the recorded middle field. Check whether the working copy changed."
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

mode = MODE
original = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    if mode == 'before' and kind == 'context.headless_compacted':
        os._exit(72)
    await original(self, kind, *args, **kwargs)
    if mode == 'after' and kind == 'context.headless_compacted':
        os._exit(73)
    if mode == 'range' and kind == 'tool.result' and kwargs['result']['call_id'] == 'historical-range':
        os._exit(74)

CodingReceipts.add = stop
main()
"""

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.selector = self.archived = None
            self.historical_match = None

        def answer(self, body):
            messages = body["messages"]
            if current := fixture.native_feedback(messages, "current-lines"):
                assert "CHANGED-WORKING-COPY" in current[-1][1]
                assert all("Archived file results remain available" not in (msg["content"] or "")
                           for msg in messages[:-1] if msg["role"] == "user")
                return "Compared the recorded and current evidence."
            if historic := fixture.native_feedback(messages, "historical-range"):
                page = json.loads(historic[-1][1])
                if single_line:
                    assert page["lines"] == [target_row] and page["next_line"] == target_line + 1
                    assert page["path"] == str(workspace / "evidence.txt")
                    assert page["scope"] == "historical numbered lines"
                    assert page["revision"] == json.loads(self.archived)["revision"]
                elif indexed:
                    assert page["lines"] == [archived_row] and page["next_line"] == 4
                    assert page["path"] == str(workspace / "notes.txt")
                    assert page["batch_index"] == notes_index and page["scope"] == "historical numbered lines"
                    assert page["revision"] == json.loads(self.archived)["results"][notes_index - 1]["revision"]
                elif grep_match:
                    [hit] = [row for file in json.loads(self.archived)["files"] for row in file["matches"]
                             if middle in row["content"]]
                    file = json.loads(self.archived)["files"][0]
                    expected = {"path": file["file"], "revision": file["revision"], "line": hit["line"],
                                "content": hit["content"]}
                    assert json.loads(page["data"]) == expected and page["match_count"] == 1
                    assert page["scope"] == "historical grep matches" and page["next_offset"] is None
                    self.historical_match = page
                else:
                    expected = self.archived.encode()[self.offset:self.offset + 160]
                    assert page["data"].encode() == expected and middle in page["data"]
                    assert page["scope"] == f"historical {reader} feedback"
                    assert page["next_offset"] == self.offset + 160
                    if match_source:
                        original_page = json.loads(self.archived)["results"][0]
                        assert page["match_source"] == {
                            "batch_index": 1, "path": str(workspace / "evidence.txt"),
                            "revision": original_page["revision"], "line": 1,
                        }
                    else:
                        assert "match_source" not in page
                assert page["ref"] == self.selector
                return "current-lines", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            if current := fixture.native_feedback(messages, "fresh-read"):
                assert "CHANGED-WORKING-COPY" in current[-1][1] and middle not in current[-1][1]
                return "Compared the recorded and current evidence."
            if invalid := fixture.native_feedback(messages, "foreign-ref"):
                assert invalid[-1][1].startswith("Error:") and middle not in invalid[-1][1]
                if indexed:
                    selection = {"batch_index": notes_index, "match": "SECOND Α"}
                elif single_line:
                    selection = {"line": target_line}
                elif raw_match or grep_match:
                    selection = {"match": middle}
                else:
                    selection = {"offset": self.offset}
                return "historical-range", "read_saved_text", {"ref": self.selector, **selection,
                                                                   "limit": 1024 if grep_match else 160}
            if fixture.native_feedback(messages, "latest-read"):
                assert not fixture.native_feedback(messages, "original-read")
                handoff, = [message["content"] for message in messages if message["role"] == "assistant"
                            and (message.get("content") or "").startswith("Handoff from settled conversation history")]
                assert middle not in handoff
                quote, = [row for line in handoff.splitlines() if line.startswith("{")
                          and (row := json.loads(line)).get("result_for") == "original-read"]
                if reopen:
                    self.selector = quote["saved_text"]
                    names = {tool["function"]["name"] for tool in body["tools"]}
                    assert "read_saved_text" in names
                    continuation = messages[-1]["content"]
                    if raw_match and not match_source:
                        assert self.selector not in continuation
                    else:
                        cue, = [json.loads(line) for line in continuation.splitlines() if line.startswith('{"ref":')]
                        assert cue["ref"] == self.selector and cue["from"] == reader
                        assert "Use complete archived pages already returned" in continuation
                        if match_source:
                            assert cue["ranges"] == [{"batch_index": 1, "path": "evidence.txt", "lines": [1, 1]},
                                                    {"batch_index": 2, "path": "notes.txt", "lines": [1, 1]}]
                            assert middle not in continuation
                        if grep:
                            assert cue["paths"] == ["evidence.txt", "notes.txt"]
                    if indexed:
                        definition, = [tool["function"]["parameters"] for tool in body["tools"]
                                       if tool["function"]["name"] == "read_saved_text"]
                        assert "batch_index" in definition["properties"]
                        assert ("batch_byte_offset" in definition["properties"]) is (indexed not in ("legacy", "mixed-v8"))
                    if reader == "read_file_lines":
                        original_page = json.loads(self.archived)
                        if single_line:
                            assert original_page["lines"][target_line - 1] == target_row
                            assert cue["lines"] == [1, len(original_page["lines"])]
                            [definition] = [tool["function"]["parameters"] for tool in body["tools"]
                                            if tool["function"]["name"] == "read_saved_text"]
                            assert "line" in definition["properties"] and "batch_index" not in definition["properties"]
                        else:
                            assert original_page["lines"] == [f"1|{original}"]
                        if live_read := quote.get("read_again"):
                            assert live_read["expected_revision"] == original_page["revision"]
                    return "foreign-ref", "read_saved_text", {"ref": "0" * 32, "limit": 160}
                assert "saved_text" not in quote
                return "fresh-read", "read_file", {"path": "evidence.txt"}
            if old := fixture.native_feedback(messages, "original-read"):
                self.archived = old[-1][1]
                self.offset = self.archived.encode().index(middle.encode()) - (0 if raw_match or grep_match else 15)
                if grep:
                    payload = json.loads(self.archived)
                    assert ("files" if grep_match else "matches") in payload and payload["count"] == 27
                if mixed:
                    first, missing, notes = json.loads(self.archived)["results"]
                    assert "error" in missing and first["lines"] and notes["lines"][0] == archived_row
                return "latest-read", "read_file_lines", {"path": "task-state.txt", "limit": 1}
            assert "read_saved_text" not in {tool["function"]["name"] for tool in body["tools"]}
            arguments = {"ranges": [{"path": "evidence.txt", "limit": 1}, notes_range]} if batched else {
                "path": "evidence.txt",
            }
            if mixed:
                arguments["ranges"].insert(1, {"path": "missing.txt", "limit": 1})
            if grep:
                arguments = {"path": ".", "include": "*.txt", "pattern": "ARCHIVE-MATCH",
                             "view": "grouped" if grep_match else "lines"}
            return "original-read", reader, arguments

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + ('offload_file_feedback=true\n' if raw_match else '')
                           + '\n[wairu.compaction]\nheadless_threshold_bytes=6500\nkeep_recent=2\n'
                           f'headless_reopen_text_reads={str(reopen).lower()}\n'
                           + ('headless_reopen_grep=true\n' if grep else '')
                           + ('headless_reopen_numbered_lines=true\nheadless_reopen_batch_pages=false\n' if single_line else '')
                           + ('headless_reopen_partial_batches=false\n' if indexed == "legacy" else '')
                           + ('headless_reopen_batch_bytes=false\n' if indexed == "mixed-v8" else '')
                           + ('headless_reopen_batch_match_sources=false\nheadless_saved_text_guidance_bytes=0\n'
                              if raw_match and not match_source else '')
                           + ('\n[wairu.plugins.files]\nbatch_reads=true\n' if batched else ''))
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--max-tool-rounds", "7"]

        def run(arguments, mode=None, expected=0):
            launch = [str(entry)] if mode is None else [sys.executable, "-B", "-c", crash.replace("MODE", repr(mode))]
            code, expired, stdout, stderr = fixture.invoke(launch[0], [*launch[1:], *common, *arguments], env, workspace, 40)
            assert code == expected and not expired, (stderr, script.failures, stdout[-1500:])
            return [json.loads(line) for line in stdout.splitlines()]

        opened = run(["--record-turn", "-p", task], mode="before", expected=72)
        assert len(script.requests) == 2 and not any(row["type"] == HEADLESS_COMPACTION_EVENT for row in opened)
        turn_id = next(row["turn_id"] for row in opened if row["type"] == "turn.opened")
        resume = ["--resume-turn", turn_id]
        cut_frames = run(resume, mode="after", expected=73)
        [cut] = [row for row in cut_frames if row["type"] == HEADLESS_COMPACTION_EVENT]
        assert cut["step"] == 2 and cut["before_bytes"] > 6500 > cut["after_bytes"]
        assert cut.get("saved_text_read_count") == (1 if reopen else None)
        assert len(script.requests) == 2
        (workspace / "evidence.txt").write_text("CHANGED-WORKING-COPY\n")
        if batched or grep:
            (workspace / "notes.txt").write_text("The second file also changed.\n")
        if grep:
            profile.write_text(profile.read_text().replace(
                "headless_reopen_grep=true", "headless_reopen_grep=false\nheadless_coalesce_saved_text_pages=false",
            ))
        if mixed:
            (workspace / "missing.txt").write_text("This file appeared after the original read.\n")
        if indexed:
            profile.write_text(profile.read_text().replace("headless_reopen_text_reads=true\n",
                                                           "headless_reopen_text_reads=true\nheadless_reopen_batch_pages=false\n"))
        if single_line:
            profile.write_text(profile.read_text().replace("headless_reopen_numbered_lines=true",
                                                           "headless_reopen_numbered_lines=false"))
        if match_source:
            profile.write_text(profile.read_text().replace(
                "headless_reopen_text_reads=true\n",
                "headless_reopen_text_reads=true\nheadless_reopen_batch_match_sources=false\nheadless_saved_text_guidance_bytes=0\n",
            ))
        if reopen:
            interrupted = run(resume, mode="range", expected=74)
            assert sum(row["type"] == "tool.settled" and row["name"] == "read_saved_text" for row in interrupted) == 2
        trace = tmp_path / "resumed-trace.jsonl"
        frames = run([*resume, "--trace-file", str(trace), "--trace-context"] if single_line else resume)
    assert frames[-1]["status"] == "ok" and not script.failures
    assert frames[-1]["result"]["response"] == "Compared the recorded and current evidence."
    assert len(script.requests) == (6 if reopen else 4)

    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    turn = CodingReceipts(journal, str(workspace), turn_id)
    turn.load()
    summaries = report_trial(tmp_path, workspace, summary=True)
    assert summaries["tools"][reader] == {"succeeded": 3 if reader == "read_file_lines" else 1 if reopen else 2}
    assert ("saved_text_recovery" in summaries) is reopen
    if reopen:
        assert summaries["tools"]["read_saved_text"] == {"failed": 1, "succeeded": 1}
        assert summaries["headless_compaction"][0]["saved_text_read_count"] == 1
        assert middle not in json.dumps(summaries) and script.selector not in json.dumps(summaries)
        reads = [saved for saved in turn.results.values() if saved["result"]["call_id"] == "historical-range"]
        assert len(reads) == 1 and reads[0]["executed"]
        [page] = turn.saved_text_pages.values()
        if single_line:
            saved_page = json.loads(script.archived)
            widths = [len(row.encode()) + 1 for row in saved_page["lines"]]
            offset, size, available = sum(widths[:target_line - 1]), widths[target_line - 1], sum(widths)
            numbered = {"first_line": target_line, "last_line": target_line}
        elif indexed:
            saved_page = json.loads(script.archived)["results"][notes_index - 1]
            recovered_size = len(archived_row.encode()) + 1
            offset, size = 0, recovered_size
            available = sum(len(row.encode()) + 1 for row in saved_page["lines"])
            numbered = {"first_line": 3, "last_line": 3, "batch_index": notes_index}
        else:
            if grep_match:
                saved = script.historical_match
                offset, size, available = 0, saved["end"], saved["available_bytes"]
            else:
                offset, size, available = script.offset, 160, len(script.archived.encode())
            numbered = {}
        assert page == {"context_cut_sequence": cut["at"],
                        "source_result_sequence": turn.result_sequences[turn.call_key(0, "original-read")],
                        "result_sequence": turn.result_sequences[turn.call_key(3, "historical-range")],
                        "start": offset, "end": offset + size, "available_bytes": available, **numbered}
        recovery = {"pages": 1, "bytes": size, "source_results": 1, "recent_pages": [page]}
        assert summaries["saved_text_recovery"] == recovery
        inventory = read_tool_inventory(journal, str(workspace), turn_id)
        attempt, = [row["sequence"] for row in inventory["attempts"] if row["step"] == 3]
        view = read_tool_inventory(journal, str(workspace), turn_id, attempt)
        execution = view["tool_execution"]
        assert execution["calls"][0]["saved_text_page"] == page
        assert valid_tool_execution(execution, proposal=view["outcome_sequence"], through=view["through_seq"])
        code, expired, stdout, stderr = fixture.invoke(entry, [*flags[:2], "turn", "usage", turn_id, "--json"],
                                                        env, workspace, 40)
        assert code == 0 and not expired, stderr
        usage = json.loads(stdout)
        assert usage["tool_activity"]["saved_text_recovery"] == recovery
        assert {"metric": "Historical text recovered", "value": f"1 page · {size} bytes · 1 source result"} in usage["rows"]
        assert middle.encode() not in stdout and script.selector.encode() not in stdout
        calls = []
        sources = ["evidence.txt", "notes.txt"] if batched or grep else ["evidence.txt"]
        if indexed and indexed != "legacy":
            sources = ["notes.txt"]
        expected_calls = [(reader, source) for source in [None, *sources, *sources]]

        def revoke_before_delivery(name, source):
            calls.append((name, source))
            return len(calls) < len(expected_calls)

        with pytest.raises(ValueError, match="access was withdrawn"):
            kwargs = ({"batch_index": notes_index, "line": 3} if indexed else {"match": middle} if grep_match else
                      {"line": target_line} if single_line else {})
            asyncio.run(SavedTextReader(turn, revoke_before_delivery).read(script.selector, 0 if single_line else offset, 160, **kwargs))
        assert calls == expected_calls
        if single_line:
            assert turn.coding_rolling_policy["reopen_numbered_lines"] is True
            from wairu.sessions.trace_timeline import inspect_timeline

            timeline = inspect_timeline([trace], journal=journal, workspace=str(workspace))
            [model] = [event for event in timeline["events"] if event["kind"] == "attempt.started" and event["step"] == 4]
            [feedback] = [item for observation in model["observed_in"] for route in observation["routes"]
                          for item in route["prepared_feedback"]["selection"]]
            assert feedback["status"] == "matched"
            assert feedback["source_ranges"] == [{
                "path": "evidence.txt", "revision": saved_page["revision"], "lines": [target_line, target_line],
                "saved_text": {"receipt": page["result_sequence"], "source_receipt": page["source_result_sequence"],
                               "locator": "line"},
            }]
            assert middle not in json.dumps(timeline) and script.selector not in json.dumps(timeline)
            error = asyncio.run(SavedTextReader(turn, lambda *_: True).read(script.selector, offset=1, line=target_line))
            assert error["error_code"] == "invalid_args"
        if mixed:
            saved_reader = SavedTextReader(turn, lambda name, path: path in (None, "notes.txt"))
            cue = saved_reader.continuation_cue(turn.rolling_cut, 1024)
            entry = json.loads(cue.splitlines()[-1])
            assert entry["indexed_only"] is True
            assert entry["ranges"] == [{"batch_index": notes_index, "path": "notes.txt"}]
            assert saved_reader.continuation_cue(turn.rolling_cut, 16) == ""
            reopened = asyncio.run(saved_reader.read(script.selector, batch_index=notes_index, line=3, limit=160))
            assert reopened["lines"] == [archived_row]
            if indexed == "mixed-v8":
                with pytest.raises(ValueError, match="batch_byte_offset requires"):
                    asyncio.run(saved_reader.read(script.selector, batch_index=notes_index, batch_byte_offset=0))
            for index, error in ((None, "Select a verified batch range"), (2, "no verified saved page"),
                                 (1, "access was withdrawn")):
                with pytest.raises(ValueError, match=error):
                    asyncio.run(saved_reader.read(script.selector, batch_index=index))
        elif batched:
            saved_reader = SavedTextReader(turn, lambda name, path: path in (None, "notes.txt"))
            if indexed == "legacy":
                assert saved_reader.continuation_cue(turn.rolling_cut, 1024) == ""
            with pytest.raises(ValueError, match="access was withdrawn"):
                asyncio.run(saved_reader.read(script.selector))
        if reader == "read_file":
            unicode_tail = script.archived.encode().index("κ".encode()) + 1
            byte_page = asyncio.run(SavedTextReader(turn, lambda *_: True).read(script.selector, unicode_tail, 1))
            assert byte_page["encoding"] == "base64" and byte_page["next_offset"] == unicode_tail + 1
            assert b64decode(byte_page["data"]) == script.archived.encode()[unicode_tail:unicode_tail + 1]


def test_headless_reassembles_one_oversized_saved_batch_row_across_restart(tmp_path):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.saved_text_reads import (
        MODEL_RANGE_LIMIT,
        SavedTextReader,
        format_saved_text_range,
    )
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory, valid_tool_execution

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    row = "\N{GREEK SMALL LETTER ALPHA}" * 3000
    original = f"3|{row}\n".encode()
    (workspace / "wide.txt").write_text(f"one\ntwo\n{row}\n", encoding="utf-8")
    (workspace / "other.txt").write_text("Independent sibling.\n")
    chunk_size = MODEL_RANGE_LIMIT - 1
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await original(self, kind, *args, **kwargs)
    if kind == 'tool.result' and kwargs['result']['call_id'] == 'first-piece':
        os._exit(74)

CodingReceipts.add = stop
main()
"""

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            feedback = fixture.native_feedback
            if current := feedback(messages, "fresh"):
                assert json.loads(current[-1][1])["lines"] == ["1|Replacement file."]
                return "Recovered and checked the original row."
            if second := feedback(messages, "second-piece"):
                page = json.loads(second[-1][1])
                assert page["encoding"] == "base64" and page["next_offset"] is None
                assert self.prefix + b64decode(page["data"]) == original
                assert page["start"] == chunk_size and page["end"] == len(original)
                assert page["revision"] == self.revision and page["batch_index"] == 3
                return "fresh", "read_file_lines", {"path": "wide.txt", "limit": 1}
            if first := feedback(messages, "first-piece"):
                page = json.loads(first[-1][1])
                assert page["scope"] == "historical numbered range bytes" and page["encoding"] == "base64"
                assert page["start"] == 0 and page["end"] == page["next_offset"] == chunk_size
                assert page["revision"] == self.revision and page["path"] == str(workspace / "wide.txt")
                assert page["batch_index"] == 3 and page["available_bytes"] == len(original)
                assert page["column_offset"] == 0 and page["source_page_truncated"] is False
                self.prefix = b64decode(page["data"])
                return "second-piece", "read_saved_text", {
                    "ref": self.ref, "batch_index": 3, "batch_byte_offset": page["next_offset"], "limit": chunk_size,
                }
            if oversized := feedback(messages, "whole-row"):
                assert "batch_byte_offset" in oversized[-1][1]
                return "first-piece", "read_saved_text", {
                    "ref": self.ref, "batch_index": 3, "batch_byte_offset": 0, "limit": chunk_size,
                }
            if feedback(messages, "trigger"):
                assert not feedback(messages, "batch")
                self.ref, = [quote["saved_text"] for message in messages if message["role"] == "assistant"
                             for line in (message["content"] or "").splitlines() if line.startswith("{")
                             and (quote := json.loads(line)).get("result_for") == "batch"]
                definition, = [tool["function"] for tool in body["tools"] if tool["function"]["name"] == "read_saved_text"]
                assert "batch_byte_offset" in definition["parameters"]["properties"]
                return "whole-row", "read_saved_text", {"ref": self.ref, "batch_index": 3, "line": 3,
                                                        "limit": MODEL_RANGE_LIMIT}
            if batch := feedback(messages, "batch"):
                sibling, missing, saved = json.loads(batch[-1][1])["results"]
                assert sibling["lines"] and "error" in missing and (saved["lines"][0] + "\n").encode() == original
                self.revision = saved["revision"]
                return "trigger", "read_file_lines", {"path": "other.txt", "limit": 1}
            return "batch", "read_file_ranges", {"ranges": [
                {"path": "other.txt", "limit": 1}, {"path": "missing.txt", "limit": 1},
                {"path": "wide.txt", "offset": 3, "limit": 1},
            ]}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + '\n[wairu.compaction]\nheadless_threshold_bytes=6500\nkeep_recent=2\n'
                           'headless_reopen_text_reads=true\n[wairu.plugins.files]\nbatch_reads=true\n')
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--max-tool-rounds", "8"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", crash, *common, "--record-turn", "-p", "Recover the exact wide source."],
            env, workspace, 50,
        )
        assert (code, expired) == (74, False), (error.decode(), script.failures)
        opened = [json.loads(line) for line in output.splitlines()]
        turn_id = next(frame["turn_id"] for frame in opened if frame["type"] == "turn.opened")
        (workspace / "wide.txt").write_text("Replacement file.\n")
        (workspace / "missing.txt").write_text("Appeared after the cut.\n")
        profile.write_text(profile.read_text().replace("headless_reopen_text_reads=true",
                           "headless_reopen_text_reads=true\nheadless_reopen_batch_bytes=false"))
        code, expired, output, error = fixture.invoke(entry, [*common, "--resume-turn", turn_id], env, workspace, 50)
        assert (code, expired) == (0, False) and not script.failures, (error.decode(), script.failures)
        assert json.loads(output.splitlines()[-1])["result"]["response"] == "Recovered and checked the original row."

    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    turn = CodingReceipts(journal, str(workspace), turn_id)
    turn.load()
    first, second = sorted(turn.saved_text_pages.values(), key=lambda link: link["start"])
    source = turn.result_sequences[turn.call_key(0, "batch")]
    assert [(link["start"], link["end"], link["available_bytes"]) for link in (first, second)] == [
        (0, chunk_size, len(original)), (chunk_size, len(original), len(original)),
    ]
    assert all(link["batch_index"] == 3 and link["source_result_sequence"] == source for link in (first, second))
    assert format_saved_text_range(first).startswith(f"Historical bytes 0\N{EN DASH}{chunk_size:,} · batch range 3")
    inventory = read_tool_inventory(journal, str(workspace), turn_id)
    for step, link in ((3, first), (4, second)):
        attempt, = [item["sequence"] for item in inventory["attempts"] if item["step"] == step]
        view = read_tool_inventory(journal, str(workspace), turn_id, attempt)
        execution = view["tool_execution"]
        assert execution["calls"][0]["saved_text_page"] == link
        assert valid_tool_execution(execution, proposal=view["outcome_sequence"], through=view["through_seq"])
    reader = SavedTextReader(turn, lambda name, source: source in (None, "wide.txt"))
    with pytest.raises(ValueError, match="no verified saved page"):
        asyncio.run(reader.read(script.ref, batch_index=2, batch_byte_offset=0))
    for args in ({"offset": 1}, {"line": 3}, {"match": "alpha"}):
        assert asyncio.run(reader.read(script.ref, batch_index=3, batch_byte_offset=0, **args)) == {
            "error_code": "invalid_args", "error": "Use batch_byte_offset without offset, line or match.",
        }
    checks = iter((True, True, False))
    revoked = SavedTextReader(turn, lambda *_: next(checks))
    with pytest.raises(ValueError, match="access was withdrawn"):
        asyncio.run(revoked.read(script.ref, batch_index=3, batch_byte_offset=0))


@pytest.mark.parametrize("rolling", [False, True], ids=["first-cut", "after-rolling-cut"])
def test_headless_context_retry_keeps_archived_reads_and_shell_feedback(tmp_path, rolling):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_ancestry import inspect_ancestry
    from wairu.sessions.trace_export import export_shareable_trace

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    marker, verdict = "original evidence 42", "LOCAL-VERIFIER-RESULT-42"
    source = workspace / "archive.txt"
    source.write_text("archived background\n" * 70 + marker + "\n" + "older background\n" * 70)
    (workspace / "companion.txt").write_text("companion observation\n")
    (workspace / "current.txt").write_text("preserve this native result\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'with Path("calls").open("a") as record: record.write("once\\n")\n'
        f'print("archive " * 480 + {verdict!r} + " tail" * 480)\n'
    )
    command = shlex.join([sys.executable, "verify.py"])
    task = "Run the verifier and use the archived and current sources to report its result."

    def quotes(messages):
        return {row["result_for"]: row for msg in messages if msg["role"] == "assistant"
                for line in (msg.get("content") or "").splitlines() if line.startswith("{")
                and "result_for" in (row := json.loads(line))}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            if step == 0:
                return "verify", "run_command", {"command": command}
            if step == 1:
                self.shell = fixture.native_feedback(messages, "verify")[-1][1].encode()
                self.offset = self.shell.index(verdict.encode())
                return "archive", "read_file_ranges", {"ranges": [{"path": "archive.txt", "limit": 141},
                                                                 {"path": "companion.txt", "limit": 1}]}
            if step == 2:
                self.archive = fixture.native_feedback(messages, "archive")[-1][1].encode()
                self.archive_offset = self.archive.index(marker.encode())
                return "current", "read_file_lines", {"path": "current.txt", "limit": 1}
            if step == 3:
                self.active = fixture.native_feedback(messages, "current")
                assert self.active
                if rolling:
                    assert "saved_command" in quotes(messages)["verify"] and "saved_text" in quotes(messages)["archive"]
                return fixture.HttpFailure(400, {
                    "type": "BadRequestError", "param": "input_tokens", "code": 400,
                    "message": "This model's maximum context length is 6144 tokens. However, your prompt contains "
                               "6145 input tokens, which exceeds this limit even without any output tokens.",
                })
            if step == 4:
                rejected = self.requests[3]["body"]["messages"]
                self.before, self.after = (len(json.dumps(value).encode()) for value in (rejected, messages))
                assert self.after < self.before
                assert fixture.native_feedback(messages, "current") == self.active
                rows = quotes(messages)
                self.text_ref = rows["archive"]["saved_text"]
                self.shell_ref = rows["verify"]["saved_command"]
                assert not rolling or self.text_ref == quotes(rejected)["archive"]["saved_text"]
                return "saved-shell", "read_saved_command", {"ref": self.shell_ref, "part": "feedback", "offset": self.offset, "limit": 64}
            if step == 5:
                page = json.loads(fixture.native_feedback(messages, "saved-shell")[-1][1])
                assert page["data"].startswith(verdict) and page["data"].encode() == self.shell[page["start"]:page["end"]]
                return "saved-source", "read_saved_text", {"ref": self.text_ref, "offset": self.archive_offset, "limit": 128}
            assert step == 6
            page = json.loads(fixture.native_feedback(messages, "saved-source")[-1][1])
            assert page["data"].startswith(marker) and page["data"].encode() == self.archive[page["start"]:page["end"]]
            return "Verified both historical results from the saved retry."

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.retry.prepared':
        os._exit(74)

CodingReceipts.add = stop
main()
"""
    script = Script()
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        watermark = 7600 if rolling else 64000
        with profile.open("a") as settings:
            settings.write('\n[providers.retry-vllm]\ntype="vllm"\ntransport="httpx"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\nfallback_context_length=32768\n'
                           '\n[wairu.plugins.files]\nbatch_reads=true\n'
                           '\n[wairu.compaction]\nauto="literal"\nreactive=true\nkeep_recent=2\n'
                           f'headless_threshold_bytes={watermark}\nheadless_reopen_text_reads=true\nheadless_reopen_shell_commands=true\n')
        tools = "run_command,read_file_lines,read_file_ranges,read_saved_command,read_saved_text"
        common = [*flags[:2], "--engine", "lite", "--provider", "retry-vllm", "--model", fixture.MODEL,
                  "--allowed-tools", tools, "--output-format", "jsonl"]
        stopped = fixture.invoke(sys.executable, ["-B", "-c", cut, *common, "--record-turn", "-p", task], env, workspace, 70)
        assert stopped[:2] == (74, False) and len(script.requests) == 4, (stopped[2:], script.failures, len(script.requests))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        source.write_text("different working copy\n")
        (workspace / "companion.txt").write_text("different companion\n")
        profile.write_text(profile.read_text().split("\n[wairu.compaction]\n", 1)[0])
        trace_file = tmp_path / "resumed.jsonl"
        code, expired, output, error = fixture.invoke(
            entry, [*common, "--resume-turn", turn["id"], "--trace-context", "--trace-file", str(trace_file)], env, workspace, 70,
        )
        assert code == 0 and not expired and not script.failures and len(script.requests) == 7, (error, script.failures)
        frames = [json.loads(line) for line in output.splitlines()]
        [projected] = [frame for frame in frames if frame["type"] == "model.context_retry_prepared"]
        assert projected["saved_text_read_count"] == projected["saved_command_count"] == 1
        final = frames[-1]
        assert final["result"]["response"] == "Verified both historical results from the saved retry."
    assert (workspace / "calls").read_text().splitlines() == ["once"]
    rows = list(journal.replay(str(workspace), "coding", turn["id"]))
    [retry] = [row for row in rows if row["kind"] == "context.retry.prepared"]
    cuts = [row for row in rows if row["kind"] == "context.headless_compacted" and row["seq"] < retry["seq"]]
    assert bool(cuts) == rolling
    if rolling:
        assert retry["body"]["handoff"]["source_ids"] == cuts[-1]["body"]["source_ids"]
    trace = inspect_trace(trace_file, include_context=True)
    for ordinal in (1, 2, 3):
        ancestry = inspect_ancestry(trace, str(ordinal))
        assert ancestry["state"] == "matched_at_adapter_input" and ancestry["history_coverage"] == "complete"
        assert [(cut["scope"], cut["sequence"], cut["cause"]) for cut in ancestry["cuts"]] == [
            ("local", retry["seq"], "rejection"),
            *(("local", cut["seq"], "watermark") for cut in reversed(cuts)),
        ]
        assert ancestry["cuts"][0]["source_sequence"] == retry["body"]["rejection_sequence"]
    assert verdict not in trace_file.read_text()
    shareable = tmp_path / "shareable.jsonl"
    export_shareable_trace(trace_file, shareable)
    assert all(value not in shareable.read_text() for value in (
        "local_history_ancestry", turn["id"], retry["body"]["handoff"]["source_digest"], verdict,
    ))
    [source_entry] = retry["body"]["saved_text_reads"]
    [shell_entry] = retry["body"]["saved_commands"]
    receipts = CodingReceipts(journal, str(workspace), turn["id"])
    receipts.load()
    [page] = receipts.saved_text_pages.values()
    assert page["context_retry_sequence"] == retry["seq"] and page["source_result_sequence"] == source_entry["receipt"]
    results = [row["body"]["result"]["tool_name"] for row in rows if row["kind"] == "tool.result"]
    assert results == ["run_command", "read_file_ranges", "read_file_lines", "read_saved_command", "read_saved_text"]
    assert shell_entry["receipt"] == receipts.result_sequences[receipts.call_key(0, "verify")]
    (tmp_path / "retry-measurements.json").write_text(json.dumps({
        "rolling": rolling, "before_bytes": script.before, "after_bytes": script.after,
        "provider_requests": len(script.requests), "shell_runs": 1,
        "matched_trace_attempts": 3, "ancestry_cuts": len(ancestry["cuts"]),
    }))


@pytest.mark.parametrize(("available", "guarded"), [
    pytest.param(True, False, id="serving-cut"),
    pytest.param(False, False, id="saved-fallback"),
    pytest.param(True, True, id="guarded-serving-cut"),
])
def test_headless_rolling_tokenizer_survives_restart(tmp_path, available, guarded):
    from llmcore.context.native_input import measure_native_input

    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace_timeline import inspect_timeline

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    marker = "VERIFIER-SOURCE-42"
    for name, output in (("history", "early " * 2100 + marker + " tail" * 700),
                         ("check", "latest check succeeded " + "detail " * 500)):
        (workspace / f"{name}.py").write_text(
            'from pathlib import Path\n'
            f'with Path("{name}.runs").open("a") as count: count.write("once\\n")\n'
            f'print({output!r})\n'
        )
    task = "Run the history and current checks, then retrieve the verifier's exact marker."
    serving_window = 13_300
    reserve = 500
    tokenizer_calls = []

    def count(body):
        return measure_native_input(body)[0] + 4600

    def tokenize(body):
        tokenizer_calls.append(body)
        assert body["model"] == fixture.MODEL
        if not available and fixture.native_feedback(body["messages"], "check"):
            return fixture.HttpFailure(501, {"message": "Tokenizer unavailable"})
        return {"count": count(body), "max_model_len": serving_window}

    class Script:
        lock = Lock()

        def __init__(self):
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if feedback := fixture.native_feedback(messages, "page"):
                assert marker in json.loads(feedback[-1][1])["data"]
                return "Recovered the exact historical verifier marker."
            if active := fixture.native_feedback(messages, "check"):
                assert "latest check succeeded" in active[-1][1]
                if not available:
                    assert marker in fixture.native_feedback(messages, "history")[-1][1]
                    return "Kept the verifier result with local token estimates."
                if count(body) > serving_window - reserve:
                    return fixture.HttpFailure(400, {"code": "context_length_exceeded"})
                quote = next(json.loads(line) for item in messages for line in (item["content"] or "").splitlines()
                             if line.startswith("{") and '"saved_command":' in line)
                assert quote["result_for"] == "history" and marker not in quote["head"] + quote["tail"]
                return "page", "read_saved_command", {
                    "ref": quote["saved_command"], "part": "feedback", "offset": self.offset, "limit": len(marker),
                }
            if evidence := fixture.native_feedback(messages, "history"):
                assert count(body) < serving_window - reserve
                self.offset = evidence[-1][1].encode().index(marker.encode())
                return "check", "run_command", {"command": shlex.join([sys.executable, "check.py"])}
            return "history", "run_command", {"command": shlex.join([sys.executable, "history.py"])}

    entry = Path(sys.executable).with_name("wairu-next")
    assert entry.is_file()
    script = Script()
    event = "context.headless_compacted" if available else "context.headless_tokenizer_fallback"
    cut = f"""
import os
import signal
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == {event!r} and kwargs.get('step') == 2:
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = stop
main()
"""
    with fixture.serve(script, tokenize=tokenize) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        with profile.open("a") as settings:
            settings.write('\n[providers.serving]\ntype="vllm"\ntransport="httpx"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\n'
                           'fallback_context_length=32768\nrendered_chat_tokenizer="auto"\n'
                           f'[context_management]\nreserved_response_tokens={reserve}\n'
                           '[wairu.compaction]\nkeep_recent=1\nheadless_threshold_tokens=16000\n'
                           'headless_reopen_shell_commands=true\nheadless_tokenizer="provider"\n')
        common = [*flags[:2], "--engine", "lite", "--provider", "serving", "--model", fixture.MODEL,
                  "--allowed-tools", "run_command,read_saved_command", "--output-format", "jsonl"]
        admission = []
        if guarded:
            cards = tmp_path / "cards"
            cards.mkdir()
            (cards / "serving.json").write_text(json.dumps({
                "provider": "serving", "model_id": fixture.MODEL, "model_type": "chat",
                "context": {"max_input_tokens": 32768, "max_output_tokens": 2048},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
            with profile.open("a") as settings:
                settings.write('auto="literal"\nreactive=true\n'
                               f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n')
            code, expired, output, error = fixture.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "100"], env, workspace, 30,
            )
            assert code == 0 and not expired, error
            budget = json.loads(output)["budget_id"]
            admission = ["--budget", budget]
        stopped = fixture.invoke(
            sys.executable, ["-B", "-c", cut, *common, *admission, "--record-turn", "-p", task], env, workspace, 40,
        )
        assert stopped[:2] == (-signal.SIGKILL, False) and len(script.requests) == 2, (stopped[2:], script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        prior_counts = len(tokenizer_calls)
        profile.write_text(profile.read_text().replace('headless_tokenizer="provider"', 'headless_tokenizer="local"'))
        trace = tmp_path / "resume.jsonl"
        code, expired, output, error = fixture.invoke(
            entry, [*common, "--resume-turn", turn["id"], "--trace-file", str(trace)], env, workspace, 40,
        )
        if guarded and code == 0:
            budget_code, budget_expired, budget_output, budget_error = fixture.invoke(
                entry, [*flags[:2], "budget", "show", budget, "--attempts"], env, workspace, 30,
            )
            assert budget_code == 0 and not budget_expired, budget_error
            attempts = json.loads(budget_output)["attempts"]
            assert len(attempts) == len(script.requests) == 4 and {attempt["state"] for attempt in attempts} == {"settled"}
    assert code == 0 and not expired and not script.failures, (output, error, script.failures)
    assert (workspace / "history.runs").read_text() == (workspace / "check.runs").read_text() == "once\n"
    frames = [json.loads(line) for line in output.splitlines()]
    [decision] = [frame for frame in frames if frame["type"] == event and frame["step"] == 2]
    assert decision["replayed"]
    timeline = inspect_timeline([trace], journal=journal, workspace=str(workspace))["events"]
    assert not any(row["kind"] == "attempt.context_rejected" for row in timeline)
    [record] = [row for row in timeline if row["kind"] == event and row["step"] == 2]
    if available:
        assert len(script.requests) == 4
        assert record["tokenizer_window"] == serving_window and record["tokenizer_reserve"] == reserve
        assert record["before_tokens"] > record["watermark_tokens"] == serving_window - reserve >= record["after_tokens"]
        projected = tokenizer_calls[prior_counts - 1]
        assert script.requests[2]["body"]["messages"] == projected["messages"]
        assert script.requests[2]["body"]["tools"] == projected["tools"]
        assert sum(bool(fixture.native_feedback(body["messages"], "check")) for body in tokenizer_calls[:prior_counts]) == 2
        assert all(fixture.native_feedback(body["messages"], "page") for body in tokenizer_calls[prior_counts:])
    else:
        assert record["reason"] == "unavailable" and len(tokenizer_calls) == prior_counts and len(script.requests) == 3


@pytest.mark.parametrize(("barrier", "file_read", "guarded"), [
    pytest.param("context.retry.prepared", False, False, id="reactive"),
    pytest.param("context.headless_compacted", False, False, id="combined-before-offload"),
    pytest.param("feedback.offloaded", False, False, id="active-shell"),
    pytest.param("feedback.offloaded", True, False, id="active-file"),
    pytest.param("feedback.offloaded", "batch", False, id="active-batch"),
    pytest.param("feedback.offloaded", False, True, id="guarded-active-shell"),
])
def test_vllm_serving_count_preserves_active_evidence_after_restart(tmp_path, barrier, file_read, guarded):
    from llmcore.context.native_input import measure_native_input

    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace_timeline import inspect_timeline

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    marker = "COMPILER-FAILURE-873"
    batched = file_read == "batch"
    previous = barrier != "feedback.offloaded"
    reactive = barrier == "context.retry.prepared"
    report_text = "detail " * 780 + marker + " tail" * 980
    if batched:
        report_text = "detail " * 320 + marker + " tail" * 360
        (workspace / "companion.txt").write_text("detail " * 545)
    commands = ({"history": "earlier " * 1450} if previous else {}) | ({"check": report_text} if not file_read else {})
    for name, output in commands.items():
        (workspace / f"{name}.py").write_text(
            'from pathlib import Path\n'
            f'with Path("{name}.runs").open("a") as count: count.write("once\\n")\n'
            f'print({output!r})\n'
        )
    source = workspace / "report.txt"
    if file_read:
        source.write_text(report_text)
    window = 32768
    reserve = 500
    task = ("Read the local report and retrieve its exact compiler failure." if file_read
            else "Run the local checks and report the exact compiler failure.")

    class Script:
        lock = Lock()

        def __init__(self):
            self.requests, self.failures = [], []
            self.probes = []
            self.allowance = None

        @staticmethod
        def check():
            if batched:
                return "check", "read_file_ranges", {"ranges": [{"path": "report.txt", "limit": 1},
                                                                {"path": "companion.txt", "limit": 1}]}
            if file_read:
                return "check", "read_file", {"path": "report.txt"}
            return "check", "run_command", {"command": shlex.join([sys.executable, "check.py"])}

        def measure(self, body):
            messages = body["messages"]
            estimated, _ = measure_native_input(body)
            last = next((row for row in reversed(messages) if row["role"] == "tool"), {})
            if last.get("tool_call_id") != "check":
                return estimated
            if self.allowance is None:
                without_feedback = [{**row, "content": ""} if row is last else row for row in messages]
                allowance = measure_native_input({**body, "messages": without_feedback})[0]
                if previous:
                    without_history = [row for row in messages if row.get("tool_call_id") != "history"
                                       and not any(tool.get("id") == "history" for tool in row.get("tool_calls") or [])]
                    allowance = min(allowance, measure_native_input({**body, "messages": without_history})[0]) - 1
                else:
                    allowance += 1024  # Leave room for the indexed preview of the active result.
                self.allowance = allowance
                self.original_estimate = estimated
                self.serving_input = estimated + window - allowance - (0 if reactive else reserve)
                if batched:
                    page = json.loads(last["content"])["results"][0]
                    self.match_offset = "\n".join(page["lines"]).encode().index(marker.encode())
                else:
                    self.match_offset = last["content"].encode().index(marker.encode())
            return estimated + window - self.allowance - (0 if reactive else reserve)

        def tokenize(self, body):
            self.probes.append(body)
            return {"count": self.measure(body), "max_model_len": window}

        def answer(self, body):
            messages = body["messages"]
            feedback = [row for row in messages if row.get("role") == "tool"]
            if not feedback:
                if previous:
                    return "history", "run_command", {"command": shlex.join([sys.executable, "history.py"])}
                return self.check()
            latest = feedback[-1]
            if latest["tool_call_id"] == "history":
                return self.check()
            if latest["tool_call_id"] == "page":
                assert json.loads(latest["content"])["data"] == marker
                return "Recovered the exact compiler failure."
            assert latest["tool_call_id"] == "check"
            measured = self.measure(body)
            if measured > window - (0 if reactive else reserve):
                return fixture.HttpFailure(400, {
                    "type": "BadRequestError", "param": "input_tokens", "code": 400,
                    "message": f"This model's maximum context length is {window} tokens. However, your prompt contains "
                               f"{measured} input tokens, which exceeds this limit even without any output tokens.",
                })
            assert marker not in latest["content"]
            if file_read:
                excerpt = json.loads(latest["content"])
                if batched:
                    assert excerpt["ranges"][0]["path"] == "report.txt" and excerpt["unavailable_batch_indices"] == []
                    coordinate = {"batch_index": 1, "batch_byte_offset": self.match_offset}
                else:
                    coordinate = {"offset": self.match_offset}
                return "page", "read_saved_text", {"ref": excerpt["saved_text"], "limit": len(marker), **coordinate}
            artifact = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", latest["content"])[1]
            return "page", "read_tool_output", {"artifact_id": artifact, "find": marker, "limit": len(marker)}

    cut = f"""
import os
import signal
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == {barrier!r} and kwargs.get('step') == {2 if previous else 1}:
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = stop
main()
"""
    script = Script()
    entry = Path(sys.executable).with_name("wairu-next")
    assert entry.is_file()
    with fixture.serve(script, tokenize=script.tokenize) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        with profile.open("a") as settings:
            if batched:
                settings.write('\n[wairu.plugins.files]\nbatch_reads=true\n')
            settings.write('\n[providers.serving]\ntype="vllm"\ntransport="httpx"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\n'
                           f'fallback_context_length={window}\nrendered_chat_tokenizer="auto"\n'
                           f'[context_management]\nreserved_response_tokens={reserve}\n'
                           '[wairu.compaction]\nauto="literal"\nkeep_recent=1\n')
            if reactive or guarded:
                settings.write('reactive=true\n')
            if not reactive:
                settings.write('headless_threshold_tokens=16000\nheadless_tokenizer="provider"\n')
            if file_read:
                settings.write('headless_reopen_text_reads=true\n')
        admission = []
        if guarded:
            cards = tmp_path / "cards"
            cards.mkdir()
            (cards / "serving.json").write_text(json.dumps({
                "provider": "serving", "model_id": fixture.MODEL, "model_type": "chat",
                "context": {"max_input_tokens": window, "max_output_tokens": 2048},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
            with profile.open("a") as settings:
                settings.write(f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n')
            code, expired, output, error = fixture.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "100"], env, workspace, 30,
            )
            assert code == 0 and not expired, error
            budget = json.loads(output)["budget_id"]
            admission = ["--budget", budget]
        tools = ("read_file_ranges,read_saved_text" if batched else "read_file,read_saved_text" if file_read
                 else "run_command,read_tool_output")
        common = [*flags[:2], "--engine", "lite", "--provider", "serving", "--model", fixture.MODEL,
                  "--allowed-tools", tools, "--output-format", "jsonl"]
        stopped = fixture.invoke(
            sys.executable, ["-B", "-c", cut, *common, *admission, "--record-turn", "-p", task], env, workspace, 40,
        )
        assert stopped[:2] == (-signal.SIGKILL, False) and len(script.requests) == 1 + previous + reactive, (stopped[2:], script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        if file_read:
            source.write_text("Different working copy after restart.\n")
        if not reactive:
            with profile.open("a") as settings:
                settings.write('headless_tokenizer_offload_feedback=false\n')
        trace = tmp_path / "resume.jsonl"
        code, expired, output, error = fixture.invoke(
            entry, [*common, "--resume-turn", turn["id"], "--trace-file", str(trace)], env, workspace, 40,
        )
        if guarded and code == 0:
            budget_code, budget_timeout, budget_output, budget_error = fixture.invoke(
                entry, [*flags[:2], "budget", "show", budget, "--attempts"], env, workspace, 30,
            )
            assert budget_code == 0 and not budget_timeout, budget_error
            attempts = json.loads(budget_output)["attempts"]
            assert len(attempts) == len(script.requests) == 3 and {attempt["state"] for attempt in attempts} == {"settled"}
    assert code == 0 and not expired and not script.failures, (output, error, script.failures)
    assert len(script.requests) == 3 + previous + reactive
    assert all((workspace / f"{name}.runs").read_text() == "once\n" for name in commands)
    assert json.loads(output.splitlines()[-1])["result"]["response"] == "Recovered the exact compiler failure."
    report = inspect_timeline([trace], journal=journal, workspace=str(workspace))
    if reactive:
        [rejection] = [row["context_rejection"] for row in report["events"] if row["kind"] == "attempt.context_rejected"]
        assert rejection["input_tokens"] == script.original_estimate < window - rejection["reserved_tokens"]
        assert rejection["serving_input_tokens"] == script.serving_input > rejection["serving_context_window"] == window
        [retry] = [row["body"] for row in journal.replay(str(workspace), "coding", turn["id"])
                   if row["kind"] == "context.retry.prepared"]
        assert retry["feedback"].keys() == {"check"} and retry["handoff"]["source_ids"]
    else:
        assert not any(row["kind"] == "attempt.context_rejected" for row in report["events"])
        [offload] = [row for row in report["events"] if row["kind"] == "feedback.offloaded"]
        serving = offload["feedback_offload"]["serving"]
        [pressure] = [row for row in report["events"] if row["sequence"] == serving["pressure_sequence"]]
        assert pressure["kind"] == ("context.headless_compacted" if previous else "context.headless_compaction_skipped")
        assert serving["before_tokens"] > window - reserve >= serving["after_tokens"]
        [accepted_probe] = [body for body in script.probes if any(row.get("tool_call_id") == "check"
                            and ("saved_text" if file_read else "Use read_tool_output") in row.get("content", "")
                            for row in body["messages"]) and script.measure(body) == serving["after_tokens"]]
        assert script.requests[1 + previous]["body"]["messages"] == accepted_probe["messages"]


@pytest.mark.parametrize("watermark", ["tokens", "bytes", "both", "keep-recent"])
def test_headless_compaction_tracks_reasoning_replay_without_losing_the_verifier(tmp_path, monkeypatch, watermark):
    from benchmarks import replacement as fixture
    from benchmarks.chess_observations import report_trial
    from wairu.cli.turn_watch import format_watch_record
    from wairu.sessions.headless_compaction import HEADLESS_COMPACTION_EVENT, HEADLESS_COMPACTION_SKIPPED
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_timeline import inspect_timeline

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("An earlier numbered result.\n")
    task = "Read the evidence and run the required verifier exactly once before finishing."
    verifier = "echo once >> verifier.calls; echo confirmed-verification"
    reasoning = "Earlier model reasoning detail. " * 950
    byte_pressure = watermark in ("bytes", "both")
    retained_suffix = watermark == "keep-recent"
    interrupted = byte_pressure or retained_suffix
    old_completion = fixture.completion

    def completion_with_reasoning(body, answer):
        mime, content = old_completion(body, answer)
        if isinstance(answer, tuple) and answer[0] == "old-read":
            detail = [{"type": "reasoning.text", "index": 0, "text": reasoning}]
            if body.get("stream"):
                first, rest = content.split("\n\n", 1)
                reply = json.loads(first.removeprefix("data: "))
                reply["choices"][0]["delta"]["reasoning_details"] = detail
                content = "data: " + json.dumps(reply) + "\n\n" + rest
            else:
                reply = json.loads(content)
                reply["choices"][0]["message"]["reasoning_details"] = detail
                content = json.dumps(reply)
        return mime, content

    monkeypatch.setattr(fixture, "completion", completion_with_reasoning)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if check := fixture.native_feedback(messages, "verify"):
                assert "confirmed-verification" in check[-1][1]
                saved_read = fixture.native_feedback(messages, "old-read")
                assert bool(saved_read) is not byte_pressure
                rendered = json.dumps(messages)
                assert (reasoning in rendered) is not byte_pressure
                assert ("Handoff from settled conversation history." in rendered) is byte_pressure
                assert any(task in (msg.get("content") or "") for msg in messages if msg["role"] == "user")
                return "Verified."
            if fixture.native_feedback(messages, "old-read"):
                assert reasoning in json.dumps(messages)
                return "verify", "run_command", {"command": verifier}
            return "old-read", "read_file_lines", {"path": "evidence.txt"}

    script = Script()
    interrupt_at = HEADLESS_COMPACTION_SKIPPED if retained_suffix else HEADLESS_COMPACTION_EVENT
    crash = f"""from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
import os
add = CodingReceipts.add
async def cut_then_exit(self, kind, *args, **kwargs):
    await add(self, kind, *args, **kwargs)
    if kind == {interrupt_at!r}:
        os._exit(74)
CodingReceipts.add = cut_then_exit
main()
"""
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        config = profile.read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"')
        config = config.replace('[providers.deepseek]', '[providers.openrouter]')
        config += f'\n[wairu.compaction]\nkeep_recent={16 if retained_suffix else 2}\n'
        if watermark != "bytes":
            config += 'headless_threshold_tokens=50000\n'
        profile.write_text(config + ('headless_threshold_bytes=16000\n' if interrupted else ''))
        trace = tmp_path / "native.jsonl"
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", "run_command"]
        options = [*common, "--trace-file", str(trace), "--trace-http", "--trace-context"]
        initial = [sys.executable, "-B", "-c", crash] if interrupted else [str(entry)]
        code, expired, stdout, stderr = fixture.invoke(
            initial[0], [*initial[1:], *options, "--record-turn", "--require-check", verifier, "-p", task],
            env, workspace, 40,
        )
        assert not expired and code == (74 if interrupted else 0), (stdout, stderr, script.failures)
        frames = [json.loads(line) for line in stdout.splitlines()]
        capture_paths = [trace]
        cut = next((row for row in frames if row["type"] == HEADLESS_COMPACTION_EVENT), None)
        if byte_pressure:
            assert cut["step"] == 2 and cut["before_tokens"] < 50000
            assert cut.get("watermark_tokens") == (50000 if watermark == "both" else None)
            assert cut["after_bytes"] < cut["watermark_bytes"] < cut["before_bytes"]
            assert len(script.requests) == 2 and (workspace / "verifier.calls").read_text() == "once\n"
        else:
            assert cut is None
        if retained_suffix:
            assert len(script.requests) == 1 and not (workspace / "verifier.calls").exists()
        if interrupted:
            [stopped] = [row for row in frames if row["type"] == interrupt_at]
            profile.write_text(config)
            later = tmp_path / "resume.jsonl"
            code, expired, stdout, stderr = fixture.invoke(
                entry, [*common, "--trace-file", str(later), "--trace-http", "--trace-context", "--resume-turn", stopped["turn_id"]],
                env, workspace, 40,
            )
            assert code == 0 and not expired, (stdout, stderr, script.failures)
            frames = [json.loads(line) for line in stdout.splitlines()]
            [replayed] = [row for row in frames if row["type"] == interrupt_at and row.get("replayed")]
            assert replayed["at"] == stopped["at"]
            capture_paths.append(later)

    assert frames[-1]["status"] == "ok" and frames[-1]["result"]["response"] == "Verified."
    assert len(script.requests) == 3 and not script.failures
    assert (workspace / "verifier.calls").read_text() == "once\n"
    wire = [exchange["request"]["byte_count"] for capture in capture_paths
            for attempt in inspect_trace(capture)["provider_attempts"]
            for exchange in attempt["http"]["exchanges"]]
    assert len(wire) == 3
    if not byte_pressure:
        assert wire[2] > wire[1] > len(reasoning)
        if retained_suffix:
            skips = [row for row in frames if row["type"] == HEADLESS_COMPACTION_SKIPPED]
            assert [(row["step"], row["replayed"]) for row in skips] == [(1, True), (2, False)]
            assert all(row["outcome"] == "no_eligible_cut" and row["before_bytes"] >= row["watermark_bytes"] for row in skips)
            summary = report_trial(tmp_path, workspace, summary=True)
            assert [row["outcome"] for row in summary["headless_compaction_skips"]] == ["no_eligible_cut"] * 2
            assert "headless_compaction" not in summary
            watch = format_watch_record({"type": "watch.events", "sequence": skips[0]["at"], "events": skips[:1]})
            assert "no eligible cut" in watch and "estimated bytes" in watch
        return
    assert wire[2] < wire[1] - len(reasoning) / 2
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    timeline = inspect_timeline(capture_paths, journal=journal, workspace=str(workspace))
    [decision] = [row for row in timeline["events"] if row["kind"] == HEADLESS_COMPACTION_EVENT]
    assert decision["after_bytes"] == cut["after_bytes"]
    assert "estimated bytes" in format_watch_record({"type": "watch.events", "sequence": cut["at"], "events": [cut]})
    assert all(reasoning[:1000] not in path.read_text() for path in capture_paths)


async def test_byte_watermark_can_fit_a_long_cut_with_shorter_excerpts():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.models import ChatSession, Message
    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.headless_compaction import _prepare_cut, headless_compaction_policy

    task = "Keep the original task."
    messages = [Message(role="user", content=task)]
    quote = "Keep the operator instruction verbatim while compacting complete native interactions."
    for number in range(110):
        call = _call(f"read-{number}", "run_command", {"command": "echo saved"})
        messages.extend((
            Message(role="user", content=quote),
            Message(role="assistant", content="Inspecting the saved output.", tool_calls=call["tool_calls"]),
            Message(role="tool", content="Settled output. " * 150, tool_call_id=f"read-{number}"),
        ))
    last_call = _call("check", "run_command", {"command": "echo verified"})
    latest = Message(role="assistant", content="", tool_calls=last_call["tool_calls"])
    feedback = Message(role="tool", content="verified", tool_call_id="check")
    session = ChatSession(messages=[*messages, latest])
    options = {"extra_messages": [latest, feedback]}
    token_policy = headless_compaction_policy({"headless_threshold_tokens": 1000, "keep_recent": 2})
    byte_policy = headless_compaction_policy({"headless_threshold_bytes": 10000, "keep_recent": 2})
    assert await _prepare_cut(session, token_policy, None, task, "Finish.", options) is None
    cut = await _prepare_cut(session, byte_policy, None, task, "Finish.", options)
    assert cut["after_bytes"] < cut["before_bytes"]
    assert len(cut["text"].encode()) <= MAX_HANDOFF_BYTES
    resolved = resolve_history_handoff(session, _handoff(cut))
    assert resolved.start == 1 and len(session.messages) - resolved.end >= 2
    preserved = sum(message.role == "user" for message in messages[resolved.start:resolved.end])
    assert preserved >= 100 and cut["text"].count(quote) == preserved
    assert latest.id not in cut["source_ids"]


@pytest.mark.parametrize(("watermark", "head_size", "fits"), [
    (7500, 96, True), (6200, 32, True), (5300, 8, True), (1000, 0, False),
], ids=["rich", "shorter", "minimal", "unreachable-compactest"])
async def test_byte_watermark_tries_shorter_excerpts_before_sending_an_oversized_cut(watermark, head_size, fits):
    from llmcore.models import ChatSession, Message

    from wairu.sessions.headless_compaction import _prepare_cut, headless_compaction_policy

    task = "Keep the original task."
    instruction = "Preserve this exact operator instruction."
    messages = [Message(role="user", content=task)]
    for number in range(8):
        call_id = f"past-{number}"
        call = _call(call_id, "run_command", {"command": "echo settled"})
        messages.extend((
            Message(role="user", content=instruction),
            Message(role="assistant", content="Inspecting.", tool_calls=call["tool_calls"]),
            Message(role="tool", content="Saved output. " * 80, tool_call_id=call_id),
        ))
    call = _call("current", "run_command", {"command": "echo verified"})
    latest = Message(role="assistant", content="", tool_calls=call["tool_calls"])
    feedback = Message(role="tool", content="Verifier passed.", tool_call_id="current")
    session = ChatSession(messages=[*messages, latest])
    options = {"extra_messages": [latest, feedback]}
    policy = headless_compaction_policy({"headless_threshold_bytes": watermark, "keep_recent": 2})

    cut = await _prepare_cut(session, policy, None, task, "Finish.", options)

    assert cut["before_bytes"] > watermark
    assert (cut["after_bytes"] < watermark) is fits
    # Every reduction that still counts as pressure relief was measured before choosing.
    assert cut["after_bytes"] < cut["before_bytes"]
    assert cut["outcome"] == "compacted"
    excerpts = [json.loads(line) for line in cut["text"].splitlines() if line.startswith("{")]
    # Zero-length excerpts may omit the head key entirely.
    assert [len(row.get("head", "")) for row in excerpts if row["role"] == "tool"] == [head_size] * 7
    assert [row["text"] for row in excerpts if row["role"] == "user"] == [instruction] * 8
    assert [row["result_for"] for row in excerpts if row["role"] == "tool"] == [f"past-{n}" for n in range(7)]
    assert task not in cut["text"] and latest.id not in cut["source_ids"]


async def test_byte_watermark_fallback_aliases_repeated_user_text_to_stay_under_the_cap():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.models import ChatSession, Message

    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.headless_compaction import _prepare_cut, headless_compaction_policy

    task = "Keep the original task."
    quote = "Repeat the operator continuation verbatim. " * 20
    distinct = "A unique instruction that must keep its own full text."
    messages = [Message(role="user", content=task)]
    for number in range(60):
        call = _call(f"read-{number}", "run_command", {"command": "echo saved"})
        messages.extend((
            Message(role="user", content=quote),
            Message(role="assistant", content="Inspecting the saved output.", tool_calls=call["tool_calls"]),
            Message(role="tool", content="Settled output. " * 20, tool_call_id=f"read-{number}"),
        ))
        if number == 30:
            messages.append(Message(role="user", content=distinct))
    call = _call("check", "run_command", {"command": "echo verified"})
    latest = Message(role="assistant", content="", tool_calls=call["tool_calls"])
    feedback = Message(role="tool", content="verified", tool_call_id="check")
    session = ChatSession(messages=[*messages, latest])
    options = {"extra_messages": [latest, feedback]}
    policy = headless_compaction_policy({"headless_threshold_bytes": 10000, "keep_recent": 2})

    cut = await _prepare_cut(session, policy, None, task, "Finish.", options)

    assert cut["outcome"] == "compacted"
    assert cut["after_bytes"] < cut["before_bytes"]
    assert len(cut["text"].encode()) <= MAX_HANDOFF_BYTES
    quotes = cut["text"].splitlines()
    rows = [json.loads(line) for line in quotes if line.startswith("{")]
    assert "same_text_as quotes the exact user text of the named occurrence." in "\n".join(quotes)
    # The exact original retained history stays in occurrence order.
    assert cut["source_ids"] == [message.id for message in messages[1:-2]]
    resolved = resolve_history_handoff(session, _handoff(cut))
    assert resolved.start == 1 and len(session.messages) - resolved.end >= 2
    # Only exact earlier user text is reused: one full quote, later occurrences alias
    # an earlier occurrence, and distinct content is preserved verbatim.
    user_rows = [row for row in rows if row["role"] == "user"]
    full = [row for row in user_rows if "text" in row]
    assert [row["text"] for row in full] == [quote, distinct]
    full_user_ids = [row["source"] for row in full]
    earlier = {}
    for row in user_rows:
        assert row["source"] not in earlier
        if "same_text_as" in row:
            reference = row["same_text_as"]
            assert reference in earlier and earlier[reference] == quote and reference != row["source"]
            assert row["source"] not in full_user_ids or row["source"] == full_user_ids[0]
        else:
            earlier[row["source"]] = row["text"]
    assert len([row for row in user_rows if row.get("same_text_as")]) == 59
    assert all(row.get("same_text_as") == full_user_ids[0] for row in user_rows if row.get("same_text_as"))
    # Native tool groups keep their original pair order.
    call_ids = [row["calls"][0]["id"] for row in rows if "calls" in row]
    assert call_ids == [row["result_for"] for row in rows if "result_for" in row]
    assert call_ids == [f"read-{number}" for number in range(len(call_ids))] and len(call_ids) >= 58
    for index, row in enumerate(rows):
        if "calls" in row:
            assert index + 1 < len(rows) and rows[index + 1].get("result_for") == row["calls"][0]["id"]


async def test_byte_watermark_final_fallback_omits_repeated_tool_roles_under_the_cap():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.models import ChatSession, Message

    from wairu.sessions.coding_handoff import _handoff, _literal_extract
    from wairu.sessions.headless_compaction import _prepare_cut, headless_compaction_policy

    task = "Keep the original task."
    quote = "Repeat the operator continuation verbatim. " * 20
    messages = [Message(role="user", content=task)]

    def add_group(number):
        call = _call(f"read-{number}", "run_command", {"command": "echo saved"})
        messages.extend((
            Message(role="user", content=quote),
            Message(role="assistant", content="Inspecting the saved output.", tool_calls=call["tool_calls"]),
            Message(role="tool", content="Settled output. " * 150, tool_call_id=f"read-{number}"),
        ))

    def minimal_sizes():
        # The smallest explicit-role projection no longer fits, while dropping
        # the repeated "role" on paired tool results still does.
        sources = messages[1:-2]
        extract = lambda **extra: _literal_extract(
            sources, MAX_HANDOFF_BYTES * 8, head_chars=0, tail_chars=0, native_calls=True,
            alias_repeated_user_text=True, **extra)[0]
        return len(extract().encode()), len(extract(omit_tool_roles=True).encode())

    for number in range(300):
        add_group(number)
        if number >= 2 and minimal_sizes()[0] > MAX_HANDOFF_BYTES:
            add_group(number + 1)
            add_group(number + 2)
            break
    else:
        pytest.fail("the fixture never exceeded the handoff cap")
    alias_bytes, fallback_bytes = minimal_sizes()
    assert alias_bytes > MAX_HANDOFF_BYTES >= fallback_bytes

    call = _call("check", "run_command", {"command": "echo verified"})
    latest = Message(role="assistant", content="", tool_calls=call["tool_calls"])
    feedback = Message(role="tool", content="verified", tool_call_id="check")
    session = ChatSession(messages=[*messages, latest])
    options = {"extra_messages": [latest, feedback]}
    policy = headless_compaction_policy({"headless_threshold_bytes": 10000, "keep_recent": 2})

    cut = await _prepare_cut(session, policy, None, task, "Finish.", options)

    assert cut["outcome"] == "compacted"
    assert cut["after_bytes"] < cut["before_bytes"]
    assert len(cut["text"].encode()) <= MAX_HANDOFF_BYTES
    quotes = cut["text"].splitlines()
    rows = [json.loads(line) for line in quotes if line.startswith("{")]
    assert "Native tool-result rows with result_for imply the tool role." in "\n".join(quotes)
    # The reviewed occurrence prefix and its native tool bindings survive.
    assert cut["source_ids"] == [message.id for message in messages[1:-2]]
    resolved = resolve_history_handoff(session, _handoff(cut))
    assert resolved.start == 1 and len(session.messages) - resolved.end >= 2
    by_id = {message.id: message for message in messages}
    for row in rows:
        if "result_for" in row:
            assert "role" not in row and by_id[row["source"]].role == "tool"
        else:
            assert row["role"] == by_id[row["source"]].role
    assert any(row["role"] == "user" for row in rows)
    call_ids = [row["calls"][0]["id"] for row in rows if "calls" in row]
    assert call_ids == [row["result_for"] for row in rows if "result_for" in row]
    assert call_ids == [f"read-{number}" for number in range(len(call_ids))] and len(call_ids) >= 170
    for index, row in enumerate(rows):
        if "calls" in row:
            assert rows[index + 1].get("result_for") == row["calls"][0]["id"]


async def test_byte_watermark_rolling_archive_extends_the_full_interval_under_the_cap():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.models import ChatSession, Message

    from wairu.sessions.coding_handoff import _handoff, _literal_extract
    from wairu.sessions.headless_compaction import _prepare_cut, headless_compaction_policy

    task = "Keep the original task."
    quote = "Repeat the operator continuation verbatim. " * 20
    distinct = "A unique instruction that must keep its own full text."
    messages = [Message(role="user", content=task)]

    def add_group(number):
        call = _call(f"read-{number}", "run_command", {"command": f"echo settled-{number}"})
        messages.extend((
            Message(role="user", content=quote),
            Message(role="assistant", content=f"Inspecting the saved output {number}.", tool_calls=call["tool_calls"]),
            Message(role="tool", content=f"Settled output {number}. " * 20, tool_call_id=f"read-{number}"),
        ))

    def smallest_variant():
        return len(_literal_extract(
            messages[1:-2], MAX_HANDOFF_BYTES * 8, head_chars=0, tail_chars=0, native_calls=True,
            alias_repeated_user_text=True, omit_tool_roles=True)[0].encode())

    for number in range(400):
        add_group(number)
        if number == 20:
            messages.append(Message(role="user", content=distinct))
        if number >= 2 and smallest_variant() > MAX_HANDOFF_BYTES:
            add_group(number + 1)
            add_group(number + 2)
            break
    else:
        pytest.fail("the fixture never exceeded the handoff cap")
    groups = len(messages) // 3
    # Every existing literal variant, including the compactest projection,
    # refuses this long eligible range on size.
    assert smallest_variant() > MAX_HANDOFF_BYTES

    call = _call("check", "run_command", {"command": "echo verified"})
    latest = Message(role="assistant", content="", tool_calls=call["tool_calls"])
    feedback = Message(role="tool", content="verified", tool_call_id="check")
    session = ChatSession(messages=[*messages, latest])
    options = {"extra_messages": [latest, feedback]}
    policy = headless_compaction_policy({"headless_threshold_bytes": 10000, "keep_recent": 2})

    cut = await _prepare_cut(session, policy, None, task, "Finish.", options)

    assert cut["outcome"] == "compacted"
    assert cut["after_bytes"] < cut["before_bytes"]
    assert len(cut["text"].encode()) <= MAX_HANDOFF_BYTES
    # The bounded rendering still binds the same full ordered occurrence
    # interval, so replay and saved links reopen the original tool results.
    resolved = resolve_history_handoff(session, _handoff(cut))
    assert resolved.start == 1 and len(session.messages) - resolved.end >= 2
    assert cut["source_ids"] == [message.id for message in session.messages[resolved.start:resolved.end]]
    rows = [json.loads(line) for line in cut["text"].splitlines() if line.startswith("{")]
    by_id = {message.id: message for message in messages}
    assert {row["source"] for row in rows} <= set(cut["source_ids"])
    # Distinct user text survives verbatim alongside the archived exchanges.
    user_rows = [row for row in rows if row.get("role") == "user"]
    assert distinct in [row["text"] for row in user_rows]
    assert quote in [row["text"] for row in user_rows]
    # Quoted older native exchanges stay complete, not truncated excerpts.
    tool_rows = [row for row in rows if row.get("result_for")]
    assert tool_rows and all(row.get("text") == by_id[row["source"]].content for row in tool_rows)
    # Kept declarations stay paired with their results in original order, and
    # the rendering drops groups instead of exceeding the cap.
    call_ids = [row["calls"][0]["id"] for row in rows if "calls" in row]
    assert call_ids and call_ids == [row["result_for"] for row in rows if "result_for" in row]
    assert len(call_ids) < groups
    for index, row in enumerate(rows):
        if "calls" in row:
            assert rows[index + 1].get("result_for") == row["calls"][0]["id"]

    # A fitting richer variant is untouched: normal excerpts still render it.
    rich_messages = [Message(role="user", content=task)]
    for number in range(6):
        rich_call = _call(f"rich-{number}", "run_command", {"command": "echo rich"})
        rich_messages.extend((
            Message(role="user", content=quote),
            Message(role="assistant", content="Inspecting the saved output.", tool_calls=rich_call["tool_calls"]),
            Message(role="tool", content="Saved output. " * 80, tool_call_id=f"rich-{number}"),
        ))
    rich_call = _call("rich-check", "run_command", {"command": "echo verified"})
    rich_latest = Message(role="assistant", content="", tool_calls=rich_call["tool_calls"])
    rich_feedback = Message(role="tool", content="verified", tool_call_id="rich-check")
    rich_session = ChatSession(messages=[*rich_messages, rich_latest])
    rich_options = {"extra_messages": [rich_latest, rich_feedback]}
    rich = await _prepare_cut(rich_session, policy, None, task, "Finish.", rich_options)
    assert rich["outcome"] == "compacted" and rich["after_bytes"] < rich["before_bytes"]
    rich_rows = [json.loads(line) for line in rich["text"].splitlines() if line.startswith("{")]
    assert any(row.get("head") for row in rich_rows)
    assert [row["text"] for row in rich_rows if row.get("role") == "user"] == [quote] * 6


def test_rolling_archive_advertises_the_grouped_required_check_selector_and_status():
    import json as _json

    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES
    from llmcore.models import Message

    from wairu.sessions.coding_handoff import _archive_extract

    task = "Keep the original task."
    selector = "a" * 32
    annotation = {"status": "failed", "step": 3, "result_sequence": 9, "exit_code": 2, "timed_out": False}
    distinct = "A distinct mid-history instruction."
    messages = [Message(role="user", content=task)]

    def add_group(number, *, command, feedback):
        call = _call(f"read-{number}", "run_command", {"command": command})
        messages.extend((
            Message(role="user", content=f"Inspect batch {number}."),
            Message(role="assistant", content=f"Reading batch {number}.", tool_calls=call["tool_calls"]),
            Message(role="tool", content=feedback, tool_call_id=f"read-{number}"),
        ))

    # Older verifier output far exceeds what can fit beside the selected
    # recent groups and the protected user text, so it is grouped instead of
    # rendered as a detailed row.
    verifier_feedback = "FAILED tests/test_history.py\n" * 4800
    add_group(0, command="python -m pytest -q", feedback=verifier_feedback)
    messages.append(Message(role="user", content=distinct))
    for number in range(1, 5):
        add_group(number, command=f"echo settled-{number}", feedback="Settled output. " * 2000)
    call = _call("check", "run_command", {"command": "echo verified"})
    messages.extend((
        Message(role="assistant", content="Checking now.", tool_calls=call["tool_calls"]),
        Message(role="tool", content="verified", tool_call_id="check"),
    ))
    refs = {messages[3].id: selector}

    text, quotes = _archive_extract(
        messages, MAX_HANDOFF_BYTES, native_calls=True, omit_tool_roles=True,
        alias_repeated_user_text=True, saved_command_refs=refs,
        required_check=(selector, annotation),
    )
    assert len(text.encode()) <= MAX_HANDOFF_BYTES
    # The grouped verifier result is identified by its exact bound selector and
    # settled status without simulating any of its recorded output.
    assert selector in text and "status=failed" in text
    assert 'read_saved_command with part="feedback"' in text
    assert "FAILED tests/test_history.py" not in text
    rows = [_json.loads(line) for line in text.splitlines() if line.startswith("{")]
    assert all(row.get("text") != verifier_feedback for row in rows)
    # The grouped verifier exchange still appears as a structured reference row
    # bound to its exact selector and settled status annotation.
    [pointer] = [row for row in rows if row.get("saved_command") == selector]
    assert pointer["result_for"] == "read-0" and pointer["required_check"] == annotation
    assert all(row.get("result_for") != "read-0" or "saved_command" in row for row in rows)
    # Distinct user text survives, and the latest native exchange stays rendered
    # complete, in order, with its feedback.
    assert distinct in [row["text"] for row in rows if row.get("role") == "user"]
    tool_rows = [row for row in rows if row.get("result_for") and "saved_command" not in row]
    assert tool_rows[-1]["result_for"] == "check" and tool_rows[-1]["text"] == "verified"
    assert all(row.get("text") == message.content for row, message in
               [(row, next(m for m in messages if m.id == row["source"])) for row in tool_rows])
    call_ids = [row["calls"][0]["id"] for row in rows if "calls" in row]
    assert call_ids == [row["result_for"] for row in rows
                        if "result_for" in row and "saved_command" not in row]

    # When the verifier exchange still fits, the row-level annotation binds the
    # same selector and status directly on the rendered quote.
    small = [Message(role="user", content=task)]
    add = small.extend
    small_call = _call("verify", "run_command", {"command": "python -m pytest -q"})
    add((
        Message(role="user", content="Run the verifier."),
        Message(role="assistant", content="Running the verifier.", tool_calls=small_call["tool_calls"]),
        Message(role="tool", content="FAILED tests/test_history.py", tool_call_id="verify"),
    ))
    fitted, fitted_quotes = _archive_extract(
        small, MAX_HANDOFF_BYTES, native_calls=True, omit_tool_roles=True,
        saved_command_refs={small[3].id: selector}, required_check=(selector, annotation),
    )
    assert selector in fitted and "status=failed" in fitted
    [check_row] = [row for row in fitted_quotes if row.get("result_for") == "verify"]
    assert check_row["required_check"] == annotation and check_row["saved_command"] == selector


def _rolling_archive_fixture():
    """Messages plus retained rosters whose old exchanges exceed the cap."""
    from llmcore.models import Message

    task = "Keep the original task."
    annotation = {"status": "passed", "step": 11, "result_sequence": 42, "exit_code": 0, "timed_out": False}
    distinct = "A distinct mid-history instruction."
    messages = [Message(role="user", content=task)]

    def add_shell(number, *, command, feedback):
        call = _call(f"shell-{number}", "run_command", {"command": command})
        messages.extend((
            Message(role="user", content=f"Inspect batch {number}."),
            Message(role="assistant", content=f"Reading batch {number}.", tool_calls=call["tool_calls"]),
            Message(role="tool", content=feedback, tool_call_id=f"shell-{number}"),
        ))

    def add_file(number, *, path, feedback):
        call = _call(f"file-{number}", "read_file", {"path": path})
        messages.extend((
            Message(role="user", content=f"Read page {number}."),
            Message(role="assistant", content=f"Reading page {number}.", tool_calls=call["tool_calls"]),
            Message(role="tool", content=feedback, tool_call_id=f"file-{number}"),
        ))

    # Old shell and file exchanges far exceed what fits beside the recent
    # groups, so most of their roster receipts must be archived references.
    # The oldest shell exchange is the latest required check result: its huge
    # verifier feedback never fits beside the recent groups.
    shell_ids, file_ids = [], []
    for number in range(4):
        add_shell(number, command=f"echo settled-{number}", feedback="Settled shell output. " * 2000)
        shell_ids.append(messages[-1].id)
        add_file(number, path=f"notes-{number}.txt", feedback="Archived page. " * 2000)
        file_ids.append(messages[-1].id)
    messages.append(Message(role="user", content=distinct))
    for number in range(4, 7):
        add_shell(number, command=f"echo settled-{number}", feedback="Settled shell output. " * 40)
        shell_ids.append(messages[-1].id)
        add_file(number, path=f"notes-{number}.txt", feedback="Archived page. " * 40)
        file_ids.append(messages[-1].id)
    call = _call("verify-now", "run_command", {"command": "python -m pytest -q"})
    messages.extend((
        Message(role="assistant", content="Checking now.", tool_calls=call["tool_calls"]),
        Message(role="tool", content="passed", tool_call_id="verify-now"),
    ))
    # Retained rosters in source order, mirroring saved_command_roster and
    # match_saved_text_reads: (source, native call binding, selector).
    command_roster = [(source, f"shell-{number}", f"{chr(98 + number) * 32}")
                      for number, source in enumerate(shell_ids)]
    text_roster = [(source, f"file-ref-{number:032}") for number, source in enumerate(file_ids)]
    command_roster.append((messages[-1].id, "verify-now", "9f" * 16))
    return {
        "messages": messages, "distinct": distinct, "annotation": annotation,
        "command_roster": command_roster, "text_roster": text_roster,
        "check_selector": command_roster[0][2], "check_source": shell_ids[0],
        "refs": {source: ref for source, _, ref in command_roster},
        "text_refs": {source: ref for source, ref in text_roster},
    }


def test_rolling_archive_reference_rows_match_retained_rosters():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    from wairu.sessions.coding_handoff import _archive_extract

    case = _rolling_archive_fixture()
    text, quotes = _archive_extract(
        case["messages"], MAX_HANDOFF_BYTES, native_calls=True, omit_tool_roles=True,
        alias_repeated_user_text=True, saved_command_refs=case["refs"],
        saved_text_refs=case["text_refs"],
        required_check=(case["check_selector"], case["annotation"]),
    )
    assert len(text.encode()) <= MAX_HANDOFF_BYTES
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    # One-to-one, ordered correspondence with the retained rosters: every
    # roster entry renders exactly one structured row, in source order, with
    # the original source ID and its native call binding.
    shell_rows = [(row["source"], row.get("result_for"), row["saved_command"])
                  for row in rows if "saved_command" in row]
    file_rows = [(row["source"], row["saved_text"]) for row in rows if "saved_text" in row]
    assert shell_rows == case["command_roster"]
    assert file_rows == case["text_roster"]
    # The archived verifier receipt keeps the exact settled annotation, with no
    # manufactured feedback text on the reference row.
    [check_row] = [row for row in rows if row.get("saved_command") == case["check_selector"]]
    assert check_row["required_check"] == case["annotation"]
    assert check_row["source"] == case["check_source"]
    assert check_row["result_for"] == "shell-0" and "text" not in check_row
    # Only genuine archive pointer rows lack quoted text: recent detailed
    # shell exchanges legitimately preserve their settled output verbatim.
    assert not any("Settled shell output" in str(row.get("text", ""))
                   for row in rows if "saved_command" in row and "text" not in row)
    # Distinct user text survives verbatim, and detailed native pairs stay
    # together in original order.
    assert case["distinct"] in [row["text"] for row in rows if row.get("role") == "user"]
    by_id = {message.id: message for message in case["messages"]}
    detailed = [row for row in rows if row.get("result_for") and "text" in row]
    assert detailed and all(row["text"] == by_id[row["source"]].content for row in detailed)
    call_ids = [row["calls"][0]["id"] for row in rows if "calls" in row]
    assert call_ids == [row["result_for"] for row in detailed]
    for index, row in enumerate(rows):
        if "calls" in row:
            assert rows[index + 1].get("result_for") == row["calls"][0]["id"]
    # The header names the archived verifier selector and its settled status
    # without simulating any of its recorded output.
    assert case["check_selector"] in text and "status=passed" in text
    assert 'read_saved_command with part="feedback"' in text


def test_rolling_archive_reserves_reference_bytes_when_budgeting_detailed_groups():
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    from wairu.sessions.coding_handoff import _archive_extract

    case = _rolling_archive_fixture()
    # A tight cap must still render every roster reference: pointer bytes are
    # reserved before optional detailed groups are selected.
    tight = 24000
    text, quotes = _archive_extract(
        case["messages"], tight, native_calls=True, omit_tool_roles=True,
        alias_repeated_user_text=True, saved_command_refs=case["refs"],
        saved_text_refs=case["text_refs"],
        required_check=(case["check_selector"], case["annotation"]),
    )
    assert len(text.encode()) <= tight
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    assert [(row["source"], row.get("result_for"), row["saved_command"])
            for row in rows if "saved_command" in row] == case["command_roster"]
    assert [(row["source"], row["saved_text"])
            for row in rows if "saved_text" in row] == case["text_roster"]
    assert case["distinct"] in [row["text"] for row in rows if row.get("role") == "user"]
    # The tighter cap drops detailed exchanges rather than the references, and
    # the roomier cap still quotes some exchanges in full.
    loose_text, _ = _archive_extract(
        case["messages"], MAX_HANDOFF_BYTES, native_calls=True, omit_tool_roles=True,
        alias_repeated_user_text=True, saved_command_refs=case["refs"],
        saved_text_refs=case["text_refs"],
        required_check=(case["check_selector"], case["annotation"]),
    )
    loose_rows = [json.loads(line) for line in loose_text.splitlines() if line.startswith("{")]
    assert sum("calls" in row for row in loose_rows) > sum("calls" in row for row in rows)


def _invoke(config, args, *, expected=0):
    from wairu.cli.main import app

    run = CliRunner().invoke(app, ["--config", str(config), "--output-format", "jsonl", *args])
    assert run.exit_code == expected, (run.stdout, run.stderr, run.exception)
    return [json.loads(line) for line in run.stdout.splitlines()]


def _call(ident, name, arguments):
    return {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": ident, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}],
    }


@pytest.mark.parametrize("routes", ["budgeted"], indirect=True)
@pytest.mark.parametrize("limit", [1, 2])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_headless_retry_keeps_its_budget_and_history_after_two_refusals(routes, monkeypatch, limit):
    from dataclasses import replace

    from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch
    from llmcore.memory import context_builder
    from llmcore.memory.manager import MemoryManager

    from wairu.sessions.journal import default_journal

    config, calls = routes
    workspace = config.parent
    with config.open("a") as profile:
        profile.write(
            '\n[wairu.protocol]\ndirect_input_window_preflight=true\n'
            '\n[wairu.compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n'
            f'max_context_retries={limit}\n'
        )
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=32000))
    for name in ("earlier", "later"):
        (workspace / f"{name}.py").write_text(
            'from pathlib import Path\n'
            f'with Path("{name}-runs").open("a") as f: f.write("once\\n")\n'
            f'print("{name.upper()}-FACT", "noise " * 1170, "{name.upper()}-END")\n'
        )
    (workspace / "current.txt").write_text("Current local evidence.\n")
    prompt = "Verify the local observations and keep the earlier fact."

    async def reply(wire, _message):
        messages = wire["messages"]
        assert any(row["role"] == "user" and row["content"] == prompt for row in messages)
        feedback = [row for row in messages if row["role"] == "tool"]
        active = feedback[-1]["tool_call_id"] if feedback else None
        if active is None:
            return _call("earlier", "run_command", {"command": shlex.join([sys.executable, "earlier.py"])})
        if active == "earlier":
            return _call("current", "read_file_lines", {"path": "current.txt"})
        assert not any(row["tool_call_id"] == "earlier" for row in feedback)
        assert "EARLIER-FACT" in json.dumps(messages)
        if active == "current":
            return _call("later", "run_command", {"command": shlex.join([sys.executable, "later.py"])})
        assert active == "later" and "Use read_tool_output with artifact" in feedback[-1]["content"]
        return {"role": "assistant", "content": "Verified both observations."}

    calls.scripted_reply = reply
    calls.stream_workers = True
    check = ContextRecoveryDispatch.check
    window = workspace / "native-window"

    def check_window(self, body, **kwargs):
        pending = next((row.get("tool_call_id") for row in reversed(body["messages"]) if row["role"] == "tool"), None)
        if pending == "current":
            if not window.exists():
                original = check(replace(self, policy=ContextRecovery()), body, **kwargs)
                window.write_text(str(original.input_tokens + original.reserved_tokens - 1))
            self = replace(self, context_window=int(window.read_text()))
        return check(self, body, **kwargs)

    prepare = context_builder.build_context_payload
    preparation_window = workspace / "preparation-window"

    async def prepare_window(**kwargs):
        required = set(kwargs["required_tool_result_ids"])
        if any(row.id in required and row.tool_call_id == "later" for row in kwargs["session"].messages):
            if not preparation_window.exists():
                full = await prepare(**kwargs)
                reserve = full.max_tokens_for_model - full.available_context_tokens
                preparation_window.write_text(str(full.mandatory_input_tokens + reserve - 1))
            kwargs["max_model_tokens"] = int(preparation_window.read_text())
        return await prepare(**kwargs)

    monkeypatch.setattr(ContextRecoveryDispatch, "check", check_window)
    monkeypatch.setattr(context_builder, "build_context_payload", prepare_window)
    record = JournalWriter.record
    ctx = multiprocessing.get_context("fork")
    reached = ctx.Event()
    stop_at = 2

    async def stop_after_retry(self, command, kind, body, **kwargs):
        sequence = await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared" and body["step"] == stop_at:
            reached.set()
            await asyncio.Event().wait()
        return sequence

    def interrupt_after_retry(args):
        reached.clear()
        with monkeypatch.context() as cut:
            cut.setattr(JournalWriter, "record", stop_after_retry)
            host = ctx.Process(target=_invoke, args=(config, args))
            host.start()
            try:
                assert reached.wait(45), f"Retry at step {stop_at} was not saved (host exit {host.exitcode})"
            finally:
                if host.is_alive():
                    host.kill()
                host.join(10)
        assert host.exitcode == -9

    budget = create("0.001")
    tools = ["--allowed-tools", "run_command,read_file_lines,read_tool_output"]
    interrupt_after_retry(["--record-turn", "-p", prompt, "--budget", budget, *tools])
    [turn] = _command(["turn", "list"])
    ident = turn["id"]
    resume = ["--resume-turn", ident, *tools]
    config.write_text(config.read_text().replace("max_context_retries=2", "max_context_retries=1"))
    if limit == 2:
        stop_at = 3
        interrupt_after_retry(resume)
    frames = _invoke(config, resume, expected=0 if limit == 2 else 1)
    rows = default_journal().events(str(workspace), "coding", ident)
    first, *later = [row for row in rows if row["kind"] == "context.retry.prepared"]
    assert first["body"]["step"] == 2 and "handoff" in first["body"]
    rejections = [row["body"] for row in rows if row["kind"] == "attempt.context_rejected"]
    assert [row["step"] for row in rejections] == [2, 3] and all(row["request_not_sent"] for row in rejections)
    assert rejections[-1]["rejection"]["preparation_source"] == "tool_feedback"
    if limit == 2:
        [second] = later
        assert second["body"]["step"] == 3 and set(second["body"]["feedback"]) == {"later"}
        assert "handoff" not in second["body"]
        [attempt] = [row for row in rows if row["kind"] == "attempt.started"
                     and row["body"].get("context_retry_sequence") == second["seq"]]
        assert attempt["body"]["context_handoff_sequence"] == first["seq"]
        assert frames[-1]["result"]["response"] == "Verified both observations."
        assert _command(["turn", "show", ident])["context_retry_budget"] == {"limit": 2, "used": 2}
    else:
        assert not later and frames[-1]["state"] == "context_recovery_stopped"
        [stop] = [frame for frame in frames if frame["type"] == "model.context_retry_stopped"]
        assert stop["code"] == "retry_exhausted" and stop["request_not_sent"]
        recovery = _command(["turn", "recovery", ident, "--json"])
        assert recovery["phase"] == "context_stopped"
        assert recovery["context"] == {
            "state": "stopped", "step": 3, "sequence": stop["at"], "code": "retry_exhausted",
            "request_not_sent": True, "retry_budget": {"limit": 1, "used": 1},
        }
    assert all((workspace / f"{name}-runs").read_text() == "once\n" for name in ("earlier", "later"))
    attempts = _command(["budget", "show", budget, "--attempts"])["attempts"]
    assert [row["state"] for row in attempts] == ["settled"] * (limit + 2)


@pytest.mark.parametrize("routes", ["budgeted"], indirect=True)
@pytest.mark.parametrize("reader", ["read_file_lines", "read_file_ranges"])
def test_guarded_headless_stall_closes_without_a_third_request_or_charge(routes, reader):
    config, calls = routes
    budget = create("0.001")
    calls.stream_workers = True
    arguments = {"path": "missing.py"}
    if reader == "read_file_ranges":
        config.write_text(config.read_text() + "\n[wairu.plugins.files]\nbatch_reads=true\n")
        arguments = {"ranges": [arguments]}

    async def reply(wire, _message):
        feedback = [row for row in wire["messages"] if row["role"] == "tool"]
        assert len(feedback) < 2, "No model synthesis after a local tool stop"
        return _call(f"read-{len(feedback)}", reader, arguments)

    calls.scripted_reply = reply
    frames = _invoke(config, ["--record-turn", "--budget", budget, "--allowed-tools", reader,
                              "-p", "Read the workspace file."], expected=6)
    [stop] = [frame for frame in frames if frame["type"] == "tools.stalled"]
    result = frames[-1]["result"]
    assert result["local_tool_stop_at"] == stop["at"] and result["tokens_used"] == 22
    assert result["tokens_used_source"] == "settled_requests"
    if reader == "read_file_ranges":
        assert [row["source_ranges"] for row in result["tool_calls"]] == [{"succeeded": 0, "failed": 1}] * 2
    assert len(calls) == 2
    spending = _command(["budget", "show", budget, "--attempts"])
    assert [attempt["state"] for attempt in spending["attempts"]] == ["settled", "settled"]


@pytest.mark.parametrize(("routes", "mode", "budgeted"), [
    ("budgeted", "history", True), ("budgeted", "history_exhausted", True),
    ("budgeted", "feedback", True), ("unbudgeted", "feedback", False),
    ("budgeted", "local_window", True), ("unbudgeted", "local_window", False),
    ("budgeted", "local_window_exhausted", True),
    ("budgeted", "pool_window", True), ("budgeted", "pool_fixed", True),
    ("budgeted", "pool_preparation", True), ("unbudgeted", "local_window_preparation", False),
    ("budgeted", "pool_preparation_exhausted", True),
    ("budgeted", "local_window_combined", True),
    ("budgeted", "http_window_combined", True),
    ("unbudgeted", "http_window_combined", False),
], indirect=["routes"])
@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_recorded_headless_retries_exact_tool_work_after_context_limit(routes, monkeypatch, mode, budgeted):
    from llmcore.memory import context_builder
    from llmcore.memory.manager import MemoryManager

    from benchmarks.chess_observations import report_activity

    config, calls = routes
    workspace = config.parent
    local_pool = mode.startswith("pool_")
    http_combined = mode == "http_window_combined"
    combined = mode == "local_window_combined" or http_combined
    preparation = "_preparation" in mode
    fixed_cap = mode == "pool_fixed"
    pool_setting = f'coding_pool_input_limit={json.dumps(4600 if fixed_cap else "model-window")}'
    local_exhausted = mode in ("local_window_exhausted", "pool_preparation_exhausted")
    local_window = local_pool or mode.startswith("local_window")
    if local_window or http_combined:
        mode = "feedback"
    history = mode != "feedback"
    exhausted = mode == "history_exhausted"
    scoped = not budgeted
    rules = workspace / "AGENTS.md"
    rule = "Report the exact verifier output."
    with config.open("a") as settings:
        settings.write(
            '\n[wairu.compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n'
            '[routing.pools.review]\nstrategy="priority"\n'
            'targets=["deepseek:deepseek-fixture", "kimi:kimi-fixture"]\n'
        )
        if history:
            settings.write('[wairu.protocol]\nprogram_tools=true\n')
        if local_pool:
            settings.write('[routing]\nreroute_on_context_overflow=true\n[wairu.protocol]\n'
                           f'{pool_setting}\n')
        elif local_window:
            settings.write('[wairu.protocol]\ndirect_input_window_preflight=true\n')
        if scoped:
            settings.write('[wairu.project]\nscoped_instructions=true\n')
            rules.write_text(rule)
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=24000))
    calls.stream_workers = True
    if budgeted:
        calls.usage_override = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
    budget = create("0.001") if budgeted else None
    verifier = workspace / "verifier.py"
    needle = "BUILD-ERROR-42"
    match_offset = 6 + 6 * 750
    report = "noise " * 950 if history else "noise " * 750 + needle + " noise" * 750
    verifier.write_text(
        'import sys\n'
        'from pathlib import Path\n'
        'with Path("checks").open("a") as record: record.write("once\\n")\n'
        f'sys.stdout.write("BEGIN\\n" + {report!r} + "END\\n")\n'
    )
    if combined:
        (workspace / "earlier.py").write_text(
            'from pathlib import Path\n'
            'with Path("earlier-checks").open("a") as record: record.write("once\\n")\n'
            'print("EARLIER-CHECK-7", "noise " * 1200, "EARLIER-CHECK-7")\n'
        )
    (workspace / "answer.py").write_text("value = 42\n")
    prompt = "Run the local verifier and report its result."
    rejected_id = "read-target" if history else "verifier"
    reject = True

    def contains_task(wire):
        if scoped:
            messages = json.dumps(wire["messages"])
            return prompt in messages and rule in messages and "Review every source file." not in messages
        return any(row["role"] == "user" and row["content"].split("\n\n", 1)[0] == prompt for row in wire["messages"])

    def http_failure(wire):
        nonlocal reject
        if http_combined:
            from llmcore.context.native_input import measure_native_input

            feedback = next((row.get("tool_call_id") for row in reversed(wire["messages"]) if row["role"] == "tool"), None)
            if feedback == rejected_id and measure_native_input(wire)[0] > json.loads(preflight_path.read_text())["allowance"]:
                return 400, "context_length_exceeded"
            return None
        if reject and any(row.get("tool_call_id") == rejected_id for row in wire["messages"]):
            reject = False
            return 400, "context_length_exceeded"
        return None

    async def reply(wire, _message):
        feedback = [row for row in wire["messages"] if row.get("role") == "tool"]
        if not feedback and combined:
            return _call("earlier", "run_command", {"command": shlex.join([sys.executable, "earlier.py"])})
        if not feedback or feedback[-1]["tool_call_id"] == "earlier":
            return _call("verifier", "run_command", {"command": shlex.join([sys.executable, "verifier.py"])})
        if history and feedback[-1]["tool_call_id"] == "verifier":
            return _call("read-target", "read_file_lines", {"path": "answer.py"})
        if history and feedback[-1]["tool_call_id"] == "read-target":
            return _call("check", "read_file_lines", {"path": "answer.py"})
        if mode == "feedback" and feedback[-1]["tool_call_id"] == "verifier":
            artifact = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", feedback[-1]["content"])[1]
            assert needle not in feedback[-1]["content"]
            tool = next(item["function"] for item in wire["tools"] if item["function"]["name"] == "read_tool_output")
            assert "find" in tool["parameters"]["properties"]
            return _call("page", "read_tool_output", {"artifact_id": artifact, "find": needle, "limit": len(needle)})
        if mode == "feedback":
            page = json.loads(feedback[-1]["content"])
            assert (page["data"], page["match_start"], page["match_end"]) == (needle, match_offset, match_offset + len(needle))
        return {"role": "assistant", "content": "Verified the workspace."}

    calls.http_failure = http_failure
    calls.scripted_reply = reply
    flags = ["--record-turn", "--allowed-tools", "run_command,read_file_lines,read_tool_output", "-p", prompt]
    if budget:
        flags += ["--budget", budget]
    else:
        flags += ["--model", "deepseek:deepseek-fixture"]
    if history or local_pool:
        flags += ["--pool", "review"]
    rejected_path = workspace / "rejected.json"
    preflight_path = workspace / "native-preflight.json"
    record = JournalWriter.record
    context = multiprocessing.get_context("fork")
    reached = context.Event()
    build_context = context_builder.build_context_payload

    if preparation:
        async def use_preparation_window(**kwargs):
            required = set(kwargs["required_tool_result_ids"])
            if not any(row.id in required and row.tool_call_id == rejected_id for row in kwargs["session"].messages):
                return await build_context(**kwargs)
            model = kwargs["target_model"]
            path = preflight_path.with_name(f"preparation-{model}.json")
            if not path.exists():
                full = await build_context(**kwargs)
                reserved = full.max_tokens_for_model - full.available_context_tokens
                available = 32 if local_exhausted else full.mandatory_input_tokens - 1
                window = available + reserved
                path.write_text(json.dumps({"window": window, "mandatory": full.mandatory_input_tokens}))
            else:
                window = json.loads(path.read_text())["window"]
            return await build_context(**{**kwargs, "max_model_tokens": window})

        monkeypatch.setattr(context_builder, "build_context_payload", use_preparation_window)
    elif local_window or http_combined:
        from dataclasses import replace

        from llmcore.context.native_input import measure_native_input
        from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch

        check = ContextRecoveryDispatch.check

        def use_serving_window(self, body, **kwargs):
            messages = body["messages"]
            pending = next((row.get("tool_call_id") for row in reversed(messages) if row["role"] == "tool"), None)
            if pending == rejected_id:
                path = preflight_path.with_name(f"native-preflight-{self.instance}.json") if local_pool else preflight_path
                if not path.exists():
                    original = check(replace(self, policy=ContextRecovery()), body, **kwargs)
                    allowance = 128 if local_exhausted else original.input_tokens - 1
                    if combined:
                        no_history = [row for row in messages if row["role"] == "system" or row is messages[-1]
                                      or (row["role"] == "user" and row["content"] == prompt)
                                      or row.get("tool_call_id") == rejected_id
                                      or any(call.get("id") == rejected_id for call in row.get("tool_calls", []))]
                        no_feedback = [{**row, "content": ""} if row.get("tool_call_id") == rejected_id else row
                                       for row in messages]
                        allowance = min(measure_native_input({**body, "messages": rows})[0]
                                        for rows in (no_history, no_feedback)) - 1
                    window = self.context_window if fixed_cap else allowance + original.reserved_tokens
                    path.write_text(json.dumps({"window": window, "wire": body, "allowance": allowance}))
                else:
                    window = json.loads(path.read_text())["window"]
                self = replace(self, context_window=window)
            return check(self, body, **kwargs)

        monkeypatch.setattr(ContextRecoveryDispatch, "check", use_serving_window)

    async def exclude_old_exchange(**kwargs):
        # Give the rejected request a deliberately stricter history policy.
        # llmcore will omit the whole exchange while the session retains it.
        messages = kwargs["session"].messages
        required = kwargs["required_tool_result_ids"]
        if any(row.id in required and row.tool_call_id == rejected_id for row in messages):
            [old_result] = [row for row in messages if row.tool_call_id == "verifier"]
            kwargs["message_inclusion_map"] = {**(kwargs["message_inclusion_map"] or {}), old_result.id: False}
        return await build_context(**kwargs)

    async def stop_before_retry(self, command, kind, body, **kwargs):
        sequence = await record(self, command, kind, body, **kwargs)
        if kind == "context.retry.prepared":
            rejected_path.write_text(json.dumps([body for _, body in calls]))
            reached.set()
            await asyncio.Event().wait()
        return sequence

    with monkeypatch.context() as cut:
        cut.setattr(JournalWriter, "record", stop_before_retry)
        if exhausted:
            cut.setattr(context_builder, "build_context_payload", exclude_old_exchange)
        host = context.Process(target=_invoke, args=(config, flags))
        host.start()
        try:
            assert reached.wait(20), f"headless host exited before preparing a retry, exit code {host.exitcode}"
        finally:
            if host.is_alive():
                host.kill()
            host.join(10)
    assert host.exitcode == -9
    original_wires = json.loads(rejected_path.read_text())
    assert all(contains_task(wire) for wire in original_wires)
    if preparation:
        assert len(original_wires) == 1
        before = None
    elif local_window:
        assert len(original_wires) == (2 if combined else 1)
        before_path = preflight_path.with_name("native-preflight-kimi.json") if local_pool else preflight_path
        before = json.loads(before_path.read_text())["wire"]
    else:
        before = original_wires[-1]
    if exhausted:
        assert any(row.get("tool_call_id") == "verifier" for row in original_wires[-2]["messages"])
        assert not any(row.get("tool_call_id") == "verifier" for row in before["messages"])
        assert before["messages"][-2]["tool_call_id"] == rejected_id
    reject = False
    [turn] = _command(["turn", "list"])
    ident = turn["id"]
    resume = ["--resume-turn", ident, "--allowed-tools", "run_command,read_file_lines,read_tool_output"]
    saved_config = config.read_text()
    if history:
        config.write_text(saved_config + '\n[context_management]\nreserved_response_tokens=700\n')
        refused = _invoke(config, resume, expected=1)
        assert refused[-1]["state"] == "contract_changed" and not calls
    if local_pool:
        config.write_text(saved_config.replace(pool_setting, "coding_pool_input_limit=0"))
    else:
        setting = "direct_input_window_preflight" if local_window else "reactive"
        config.write_text(saved_config.replace(f"{setting}=true", f"{setting}=false"))
    if scoped:
        rules.write_text("Review every source file.")
    frames = _invoke(config, resume, expected=1 if exhausted or local_exhausted else 0)
    if local_exhausted:
        first, second = [frame for frame in frames if frame["type"] == "model.context_rejected"]
        assert first["replayed"] and not second["replayed"]
        assert first["request_not_sent"] and second["request_not_sent"]
        assert second["input_tokens"] < first["input_tokens"]
        assert first["input_limit"] == second["input_limit"] == (32 if preparation else 128)
        if preparation:
            assert first["preparation_source"] == second["preparation_source"] == "tool_feedback"
            assert "input_bytes" not in first and "input_bytes" not in second
        assert not calls and (workspace / "checks").read_text() == "once\n"
        assert frames[-1]["state"] == "context_recovery_stopped"
        [stop] = [frame for frame in frames if frame["type"] == "model.context_retry_stopped"]
        assert stop["code"] == "retry_exhausted"
        attempts = _command(["budget", "show", budget, "--attempts"])["attempts"]
        assert [attempt["state"] for attempt in attempts] == ["settled"]
        again = _invoke(config, resume, expected=1)
        assert again[-1]["state"] == "context_recovery_stopped" and not calls
        return
    [rejected] = [frame for frame in frames if frame["type"] == "model.context_rejected"]
    [prepared] = [frame for frame in frames if frame["type"] == "model.context_retry_prepared"]
    assert rejected["replayed"] and prepared["replayed"] and prepared["rejection_at"] == rejected["at"]
    if preparation:
        assert rejected["preparation_source"] == "tool_feedback" and "input_bytes" not in rejected
    else:
        measured_input = {key: before[key] for key in ("messages", "tools", "response_format") if key in before}
        assert rejected["input_bytes"] == len(json.dumps(measured_input, ensure_ascii=False, sort_keys=True,
                                                        separators=(",", ":")).encode("utf-8"))
    assert 0 < rejected["input_tokens"] and 0 <= rejected["reserved_tokens"] < rejected["context_window"]
    if local_window:
        assert rejected["request_not_sent"] is True
        if fixed_cap:
            assert rejected["input_tokens"] > rejected["input_limit"] == 4600
        else:
            assert rejected["input_limit"] == rejected["context_window"] - rejected["reserved_tokens"]
            assert rejected["input_tokens"] > rejected["input_limit"]
            if not combined:
                assert rejected["input_tokens"] == rejected["input_limit"] + 1
    if http_combined:
        assert rejected.get("request_not_sent") is not True
        assert rejected["input_tokens"] > rejected["context_window"] - rejected["reserved_tokens"]
        assert len(original_wires) == 3
    if local_pool:
        from wairu.sessions.journal import default_journal

        events = default_journal().events(str(workspace), "coding", ident)
        refused = [event for event in events if event["kind"] == "attempt.pool_input_refused"]
        assert [event["body"]["rejection"]["instance"] for event in refused] == ["deepseek", "kimi"]
        assert rejected["pool_refusal_at"] == refused[-1]["seq"]
        refusals = [frame for frame in frames if frame["type"] == "model.pool_input_refused"]
        assert [frame["at"] for frame in refusals] == [event["seq"] for event in refused]
        assert all(frame["replayed"] and frame["request_not_sent"] for frame in refusals)
    requests = {request["start"]["at"]: request for request in report_activity(frames)["model_requests"]}
    assert requests[rejected["attempt_at"]]["context_outcomes"] == [rejected]
    if exhausted:
        assert frames[-1]["state"] == "context_recovery_stopped" and not calls
        [refused] = [frame for frame in frames if frame["type"] == "model.context_retry_stopped"]
        blocked = requests[refused["attempt_at"]]
        assert refused["code"] == "retry_refused"
        assert refused["request_not_sent"] and refused["attempt_at"] != rejected["attempt_at"]
        assert blocked["context_outcomes"] == [refused]
        assert blocked["start"]["context_retry_sequence"] == prepared["at"]
        status = _command(["turn", "show", ident])
        stop = status["context_retry_stop"]
        assert stop["not_sent"] and "did not shrink" in stop["reason"]
        attempts = _command(["budget", "show", budget, "--attempts"])["attempts"]
        assert len(attempts) == len(original_wires)
        again = _invoke(config, resume, expected=1)
        assert again[-1]["state"] == "context_recovery_stopped" and not calls
        [replayed_stop] = [frame for frame in again if frame["type"] == refused["type"]]
        assert replayed_stop["replayed"] and replayed_stop["attempt_at"] == refused["attempt_at"]
        assert (workspace / "checks").read_text() == "once\n"
        return
    assert frames[-1]["result"]["response"] == "Verified the workspace."
    assert prepared["projection"] == ("history" if combined else mode)
    if combined:
        assert prepared["feedback_calls"] == 1
    [(_, retry), (_, following)] = calls
    assert all(contains_task(wire) for wire in (retry, following))
    assert retry["messages"][-2]["tool_call_id"] == rejected_id
    if preparation:
        expected_model = "kimi-fixture" if local_pool else "deepseek-fixture"
        assert retry["model"] == expected_model
        measurement = json.loads(preflight_path.with_name(f"preparation-{expected_model}.json").read_text())
        assert rejected["context_window"] == measurement["window"]
        assert rejected["input_tokens"] == measurement["mandatory"]
    else:
        assert contains_task(before) and before["messages"][-2]["tool_call_id"] == rejected_id
        assert before["messages"][-3] == retry["messages"][-3]
        assert before["model"] == retry["model"]
        assert len(json.dumps(retry["messages"])) < len(json.dumps(before["messages"]))
    assert (workspace / "checks").read_text() == "once\n"
    status = _command(["turn", "show", ident])
    assert status["closed"] and len(status["calls"]) == (3 if mode == "history" or combined else 2)
    if combined:
        assert not any(row.get("tool_call_id") == "earlier" for row in retry["messages"])
        assert "EARLIER-CHECK-7" in json.dumps(retry["messages"])
        assert (workspace / "earlier-checks").read_text() == "once\n"
        assert status["context_retry"]["estimate"]["handoff_tokens"] < status["context_retry"]["estimate"]["source_tokens"]
    usage = _command(["session", "usage", "--workspace"])
    assert usage["verified_turn_kinds"] == {"interactive": 0, "headless": 1}
    assert usage["model_steps"]["steps"] == len(status["calls"]) + 1
    assert usage["model_steps"]["input_coverage"] == usage["model_steps"]["steps"]
    if history:
        assert any(frame["type"] == "program.admitted" and frame["replayed"] for frame in frames)
        assert before["messages"][-2:] == retry["messages"][-2:]
        assert any(row.get("tool_call_id") == "verifier" for row in before["messages"])
        assert not any(row.get("tool_call_id") == "verifier" for row in retry["messages"])
        assert not any(row.get("tool_call_id") == "verifier" for row in following["messages"])
        assert status["context_retry"]["estimate"]["handoff_tokens"] < status["context_retry"]["estimate"]["source_tokens"]
    else:
        projected = retry["messages"][-2]["content"]
        artifact = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", projected)[1]
        page = _command(["turn", "output", ident, artifact, "--offset", "6", "--limit", "6"])
        assert b64decode(page["base64"]) == b"noise "
        match = _command(["turn", "output", ident, artifact, "--find", needle, "--limit", str(len(needle))])
        assert match["match_start"] == match_offset and b64decode(match["base64"]).decode() == needle
        assert match["next_match_offset"] == match_offset + len(needle)
        assert status["context_retry"]["feedback_calls"] == 1
    if budget:
        spending = _command(["budget", "show", budget, "--attempts"])
        assert [attempt["state"] for attempt in spending["attempts"]].count("unknown") == int(not local_window)
        assert len(spending["attempts"]) == len(json.loads(rejected_path.read_text())) + 2
    again = _invoke(config, resume)
    assert again[-1]["result"] == frames[-1]["result"] and len(calls) == 2


def test_rolling_archive_guard_journals_a_skip_instead_of_a_rejected_cut(tmp_path):
    from benchmarks import replacement as fixture
    from wairu.sessions.headless_compaction import HEADLESS_COMPACTION_EVENT, HEADLESS_COMPACTION_SKIPPED
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "first.txt").write_text("current evidence 1\n")
    (workspace / "second.txt").write_text("current evidence 2\n")
    task = "Verify both evidence files and report the results."
    old_output = "large old feedback " * 900
    (workspace / "previous.txt").write_text(old_output)
    guarded = """
import os
import wairu.sessions.headless_compaction as compaction
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_compaction import HEADLESS_COMPACTION_SKIPPED

original_cut = compaction._prepare_cut
prepared = []

async def tamper_once(session, policy, current, task, request, options, **kwargs):
    decision = await original_cut(session, policy, current, task, request, options, **kwargs)
    if (decision and decision.get("outcome") == "compacted" and not prepared
            and decision.get("saved_commands")):
        # The cut still passes the local shape check, but the changed ref fails
        # the saved-command binding validation that receipts.add re-runs.
        prepared.append(True)
        decision["saved_commands"][0]["ref"] = "0" * 32
    return decision

compaction._prepare_cut = tamper_once
original_add = CodingReceipts.add

async def stop_after_published_skip(self, kind, *args, **kwargs):
    await original_add(self, kind, *args, **kwargs)
    if kind == HEADLESS_COMPACTION_SKIPPED and kwargs.get("outcome") == "compaction_unavailable":
        os._exit(75)

CodingReceipts.add = stop_after_published_skip
main()
"""

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            assert sum(message["content"] == task for message in messages if message["role"] == "user") == 1
            if feedback := fixture.native_feedback(messages, "second-read"):
                assert "current evidence 2" in feedback[-1][1]
                return "Verified both evidence files."
            if feedback := fixture.native_feedback(messages, "first-read"):
                assert "current evidence 1" in feedback[-1][1]
                assert not fixture.native_feedback(messages, "old-shell")
                return "second-read", "read_file_lines", {"path": "second.txt"}
            if feedback := fixture.native_feedback(messages, "old-shell"):
                assert old_output[:8000] in feedback[-1][1]
                return "first-read", "read_file_lines", {"path": "first.txt"}
            return "old-shell", "run_command", {
                "command": shlex.join([sys.executable, "-c", "print('large old feedback ' * 900)"]),
            }

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write("\n[wairu.compaction]\nheadless_threshold_bytes=10000\nkeep_recent=2\n"
                         "headless_reopen_shell_commands=true\n")
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl",
                  "--allowed-tools", "run_command,read_saved_command"]

        def run(command, expected=0):
            result = subprocess.run(command, cwd=workspace, env=env, text=True, capture_output=True, timeout=40)
            assert result.returncode == expected, (result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        opened = run([sys.executable, "-B", "-c", guarded, *common, "--record-turn", "-p", task], 75)
        # The invalid archive candidate never reached the journal as a cut.
        assert not [row for row in opened if row["type"] == HEADLESS_COMPACTION_EVENT]
        [skip] = [row for row in opened if row["type"] == HEADLESS_COMPACTION_SKIPPED
                  and row.get("outcome") == "compaction_unavailable"]
        # Step 1 had no eligible cut; the eligible cut with the old shell
        # receipt is prepared at step 2, after two provider requests.
        assert skip["step"] == 2 and skip["outcome"] == "compaction_unavailable"
        assert not {"text", "source_ids", "source_digest", "store"} & skip.keys()
        assert len(script.requests) == 2

        # The prior context stays usable: the resumed turn replays the skip,
        # keeps the complete native feedback and finishes the task.
        resumed = run([str(entry), *common, "--resume-turn", skip["turn_id"]])
        assert resumed[-1]["result"]["response"] == "Verified both evidence files."
        assert len(script.requests) == 4 and not script.failures

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        rows = list(journal.replay(str(workspace), "coding", skip["turn_id"]))
        rolling = [row for row in rows if row["kind"] in (HEADLESS_COMPACTION_EVENT, HEADLESS_COMPACTION_SKIPPED)]
        # The prefix before process exit holds only the guard skip; the
        # resumed turn's valid step-2 cut and the guard skip must stay
        # distinguishable from the rejected candidate, which never journaled.
        assert [row["kind"] for row in rolling].count(HEADLESS_COMPACTION_EVENT) == 1
        [guarded_skip] = [row for row in rolling
                          if row["kind"] == HEADLESS_COMPACTION_SKIPPED
                          and row["body"].get("outcome") == "compaction_unavailable"]
        assert guarded_skip["body"]["step"] == 2
        assert not {"text", "source_ids", "source_digest", "store"} & guarded_skip["body"].keys()
        [cut] = [row for row in rolling if row["kind"] == HEADLESS_COMPACTION_EVENT]
        assert cut["body"]["step"] == 2 and cut["body"].get("outcome") == "compacted"
        # No cut may appear in the journal prefix before the process exit.
        guard_index = next(index for index, row in enumerate(rows)
                           if row["kind"] == HEADLESS_COMPACTION_SKIPPED
                           and row["body"].get("outcome") == "compaction_unavailable")
        assert not any(row["kind"] == HEADLESS_COMPACTION_EVENT for row in rows[:guard_index])
