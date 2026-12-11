"""Installed CLI qualification for recorded headless operator questions."""

import asyncio
import json
import subprocess
import sys
import time
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Lock
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_openrouter_stream_recovery import MODEL, configure, stream_response
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.sessions.journal import SessionJournal, UninitializedJournal


@pytest.mark.parametrize("case", ["live-choice", "cold-form", "paused-form"])
def test_installed_headless_question_retains_one_native_interaction(tmp_path, monkeypatch, case):
    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires installed Wairu")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    private_prompt, private_answer = "private design decision", "private owner instruction"
    item = {"question": private_prompt, "choices": [{"id": "3d", "label": "Three.js"}, {"id": "2d", "label": "2D"}]}
    form = case != "live-choice"
    if form:
        tool = "ask_user_questions"
        arguments = {"questions": [
            {"id": "view", **item, "multi_select": True},
            {"id": "note", "question": "What should the move history show?", "allow_text": True},
        ], "timeout_seconds": 120}
        expected = {"answers": [
            {"id": "view", "answer": {"choice_ids": ["3d", "2d"]}},
            {"id": "note", "answer": {"text": private_answer}},
        ]}
        prefix = "question.form"
    else:
        tool, arguments = "ask_user_question", {**item, "timeout_seconds": 120}
        expected, prefix = {"choice_id": "3d"}, "question"

    class Script:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []

        def answer(self, body):
            if len(self.requests) == 1:
                if tool not in {entry["function"]["name"] for entry in body["tools"]}:
                    raise ValueError("Missing the opted-in native question tool")
                return "exact-question", tool, arguments
            if len(self.requests) == 2:
                exchange = replacement.native_feedback(body["messages"], "exact-question")
                if len(exchange) != 2 or exchange[0] != ("call", tool) or exchange[1][0] != "reply":
                    raise ValueError("Missing the exact native question exchange")
                feedback = json.loads(exchange[1][1])
                accepted = ([{key: entry[key] for key in ("id", "answer")} for entry in feedback["questions"]]
                            if form else feedback["answer"])
                if feedback["state"] != "answered" or accepted != (expected["answers"] if form else expected):
                    raise ValueError("The native feedback changed the validated answer")
                return "Answer received."
            raise ValueError("Duplicate provider request")

    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        base = [str(entry), "--config", str(profile)]
        opts = ["--engine", "lite", "--provider", "openrouter", "--model", MODEL, "--output-format", "jsonl"]

        def cli(*args, jsonl=False, error=None, data=None):
            result = subprocess.run([*base, *args], cwd=workspace, env=env, capture_output=True,
                                    text=True, input=data, timeout=25)
            if error:
                assert result.returncode != 0 and error in result.stderr, result.stderr
                return None
            assert result.returncode == 0, result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()] if jsonl else json.loads(result.stdout)

        with subprocess.Popen([*base, *opts, "-p", "Ask a decision about the board.", "--allow-questions"],
                              cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner:
            try:
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                deadline = time.monotonic() + 20
                while True:
                    with suppress(FileNotFoundError, UninitializedJournal):
                        if streams := journal.streams(str(workspace), "coding"):
                            identifier = streams[0]["id"]
                            events = list(journal.replay(str(workspace), "coding", identifier))
                            if events[-1]["kind"] == f"{prefix}.requested":
                                break
                    if owner.poll() is not None:
                        pytest.fail(owner.communicate()[1])
                    assert time.monotonic() < deadline
                    time.sleep(.03)
                pending = cli("turn", "question", identifier)
                question_id, revision = pending["question_id"], str(pending["at"])
                assert private_prompt in json.dumps(pending) and pending["state"] == "pending"
                watch = cli("turn", "watch", identifier, "--once", "--json", jsonl=True)
                [checkpoint] = [row["pending"][0] for row in watch if row["type"] == "watch.tools"]
                assert checkpoint["question_id"] == question_id and checkpoint["stage"] == "awaiting_answer"
                assert checkpoint["deadline_ms"] == pending["deadline_ms"]
                assert private_prompt not in json.dumps(watch) and len(script.requests) == 1

                if case == "cold-form":
                    owner.kill()
                    owner.communicate(timeout=10)
                elif case == "paused-form":
                    cli("turn", "pause", identifier, "--at", revision)
                    output, error = owner.communicate(timeout=12)
                    assert owner.returncode == 10, error
                    assert json.loads(output.splitlines()[-1])["status"] == "paused"
                answer = ("turn", "answer", identifier, question_id)
                selection = ("--answer-file", "-") if form else ("--choice", "3d")
                data = json.dumps(expected) if form else None
                cli(*answer, *selection, "--at", str(pending["at"] - 1), data=data, error="Question revision changed")
                if form:
                    cli(*answer, "--at", revision, *selection, data='{"answers":[]}', error="Answer every question")
                else:
                    cli(*answer, "--at", revision, "--choice", "invalid", error="Choice ID is not among")
                command = uuid4().hex
                submit = (*answer, "--at", revision, *selection, "--command-id", command)
                if case == "paused-form":
                    async def answer_from_companion():
                        host = {"command": [*base, "host"], "env": env}
                        async with connect_host(workspace, read_only=True, **host) as viewer:
                            question = await viewer.pending_question(identifier, form=True)
                            assert question == pending
                            with pytest.raises(HostError, match="read-only"):
                                await viewer.answer_question(identifier, question_id, command, at=int(revision),
                                                             answer=expected, form=True)
                        async with connect_host(workspace, **host) as client:
                            return await client.answer_question(identifier, question_id, command, at=int(revision),
                                                                answer=expected, form=True)

                    receipt = asyncio.run(answer_from_companion())
                else:
                    receipt = cli(*submit, data=data)
                assert receipt["state"] == "answered" and "answer" not in receipt
                if case == "live-choice":
                    output, error = owner.communicate(timeout=20)
                    assert owner.returncode == 0, error
                    frames = [json.loads(line) for line in output.splitlines()]
                else:
                    frames = cli(*opts, "--resume-turn", identifier, jsonl=True)
                assert frames[-1]["result"]["response"] == "Answer received."
                [resolution] = [row for row in frames if row["type"] == f"{prefix}.resolved"]
                assert resolution["state"] == "answered" and resolution["question_wait_ms"] > 0
                assert private_prompt not in json.dumps(frames) and private_answer not in json.dumps(frames)
                assert cli(*submit, data=data) == receipt
                watch = cli("turn", "watch", identifier, "--once", "--json", jsonl=True)
                [resolution] = [event for row in watch for event in row.get("events", [])
                                if event["type"] == f"{prefix}.resolved"]
                assert resolution["state"] == "answered" and resolution["question_wait_ms"] > 0
                assert private_prompt not in json.dumps(watch) and private_answer not in json.dumps(watch)
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=10)

    assert len(script.requests) == 2 and not script.failures
