"""Exercise a saved Command Code completion across a recorded Lite restart."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest

from benchmarks import replacement
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal

MODEL = "deepseek/deepseek-v4-flash"
DETAIL = {"type": "reasoning.text", "text": "Inspect the fixture.", "format": "unknown", "index": 0}
FINAL = "The saved fixture proves the read."

CUT_AFTER_SAVE = """
import os
import runpy
import sys
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def cut_after_provider_save(self, kind, key, **body):
    if kind == 'attempt.settled' and body.get('step') == 1:
        os._exit(77)
    return await add(self, kind, key, **body)
CodingReceipts.add = cut_after_provider_save
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""


@pytest.mark.parametrize("missing_done", [False, True], ids=["saved-feedback", "missing-terminator"])
def test_installed_commandcode_saved_tool_feedback(tmp_path, monkeypatch, missing_done):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")

    completion = replacement.completion

    def respond(body, answer):
        mime, raw = completion(body, answer)
        if not body.get("stream"):
            return mime, raw
        if not isinstance(answer, str):
            reasoning = {"id": "q01", "model": MODEL, "choices": [
                {"index": 0, "delta": {"reasoning_details": [DETAIL]}, "finish_reason": None},
            ]}
            raw = f"data: {json.dumps(reasoning)}\n\n" + raw
        elif missing_done:
            raw = raw.removesuffix("data: [DONE]\n\n")
        return mime, raw

    monkeypatch.setattr(replacement, "completion", respond)

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if body.get("stream") is not True or body.get("model") != MODEL:
                raise ValueError("Expected the selected native streaming route")
            if len(self.requests) == 1:
                return "read-fixture", "read_file_lines", {"path": "sample.py", "limit": 1}
            messages = body["messages"]
            [assistant] = [row for row in messages if row.get("tool_calls")]
            pair = replacement.native_feedback(messages, "read-fixture")
            if assistant.get("reasoning_details") != [DETAIL] or "saved_fixture_value" not in json.dumps(pair):
                raise ValueError("Expected the original tool call, reasoning and result")
            return FINAL

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "sample.py").write_text("saved_fixture_value = 73\n")
    catalog = [
        {"id": MODEL, "supported_endpoints": ["/chat/completions"], "context_length": 65536},
        {"id": "gpt-6-luna", "supported_endpoints": ["/responses"], "context_length": 65536},
    ]
    script = Script()
    with replacement.serve(script, catalog=catalog) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(
            profile.read_text().replace('default_provider="deepseek"', 'default_provider="commandcode"')
            .replace("[providers.deepseek]", "[providers.commandcode]")
            .replace('thinking="disabled"', 'max_retries=0')
            .replace(f'default_model="{replacement.MODEL}"', 'default_model="gpt-6-luna"')
            .replace('tool_loop="coding"', 'tool_loop="coding"\nstream_tools=true')
        )
        launch = [
            *flags[:2], "--engine", "lite", "--model", f"commandcode:{MODEL}",
            "--allowed-tools", "read_file_lines", "--output-format", "jsonl",
        ]

        def cli(args, expected):
            result = subprocess.run(args, cwd=workspace, env=env, text=True, capture_output=True, timeout=45)
            assert result.returncode == expected, (result.stdout, result.stderr, script.failures)
            return [json.loads(line) for line in result.stdout.splitlines()]

        cli([sys.executable, "-B", "-c", CUT_AFTER_SAVE, str(entry), *launch,
             "--record-turn", "-p", "Read the fixture."], expected=1 if missing_done else 77)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        assert turn.closed is None and len(turn.results) == 1
        assert turn.provider_attempt["completion"]["stream"] is True
        assert len(script.requests) == 2

        frames = cli([str(entry), *launch, "--resume-turn", turn.id], expected=1 if missing_done else 0)
        turn.load()
        assert len(turn.results) == 1
        if missing_done:
            assert turn.blocked["state"] == "provider_outcome_unknown"
            assert turn.closed is None
        else:
            [settled] = [frame for frame in frames if frame["type"] == "model.settled" and frame.get("recovered")]
            assert settled["step"] == 1 and turn.closed is not None
            assert frames[-1]["result"]["response"] == FINAL
    assert len(script.requests) == 2 and not script.failures
