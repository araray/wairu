"""Exercise owner review and the recorded conversation through the shipped CLI."""

import asyncio
import json
import multiprocessing
import os
import re
import shlex
import subprocess
import sys
from base64 import b64decode
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from rich.text import Text
from typer.testing import CliRunner

from tests.integration.test_coding_recovery import install_coding_provider
from tests.integration.test_coding_recovery import workspace as coding_workspace
from tests.integration.test_interactive_coding import _eventually, _stop
from wairu.sessions.coding_receipts import CodingReceipts, history_receipt
from wairu.sessions.journal import default_journal

workspace = coding_workspace


@pytest.mark.parametrize("continuation", ["fresh", "resend", "changed-resend"])
def test_avui_rechecks_file_evidence_from_a_settled_turn(tmp_path, monkeypatch, continuation):
    import select
    from threading import Lock

    from benchmarks import replacement as fixture
    from tests.integration.test_process_jobs import until
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    root = tmp_path / "checkout"
    root.mkdir()
    source, neighbor = root / "choice.txt", root / "neighbor.txt"
    before, current, repaired = "choice = 'old'\n", "choice = 'current'\n", "choice = 'repaired'\n"
    source.write_text(before)
    neighbor.write_text("unchanged constraint\n")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "Source continuity"
            self.step += 1
            if self.step == 1:
                return [("prior", "read_file_lines", {"path": source.name}),
                        ("stable", "read_file_lines", {"path": neighbor.name})]
            prior = json.loads(fixture.native_feedback(messages, "prior")[-1][1])
            assert "unchanged constraint" in fixture.native_feedback(messages, "stable")[-1][1]
            if self.step == 2:
                assert prior["revision"] == byte_revision(before.encode())
                return "Initial source inspected."
            expected = repaired if self.step == 5 else current
            assert prior == {"source_revision_superseded": True, "read_current": {
                "path": str(source), "expected_revision": byte_revision(expected.encode()),
            }}
            if self.step == 3:
                return "fresh", "read_file_lines", prior["read_current"]
            if self.step == 4:
                selected = json.loads(fixture.native_feedback(messages, "fresh")[-1][1])
                assert selected["revision"] == byte_revision(current.encode())
                return "repair", "patch_file", {"path": source.name, "old_string": current.strip(),
                                                "new_string": repaired.strip()}
            assert self.step == 5 and source.read_text() == repaired
            assert json.loads(fixture.native_feedback(messages, "repair")[-1][1])["revision"] == byte_revision(repaired.encode())
            return "Verified the repaired choice."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        terminal = [str(Path(sys.executable).with_name("wairu-next")), *flags[:2], "run", "--engine", "lite",
                    "--tui-backend", "avui", "--record-turns", "--session", "owner"]

        def closed(peer, count):
            def probe():
                if select.select([peer.output], [], [], 0)[0]:
                    peer.read("the source turn to close")
                turns = []
                for stream in journal.streams(str(root), "coding"):
                    row = CodingReceipts(journal, str(root), stream["id"], parent=stream["parent"])
                    row.load()
                    if row.closed:
                        turns.append(row)
                return turns if len(turns) == count else None

            return until(probe)

        with Peer(terminal, env, root, 40, tmp_path / "prior-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Inspect the choice and the neighboring constraint.\r")
            peer.terminal(b"Initial source inspected.")
            [origin] = closed(peer, 1)
            peer.kill()
        sequence = origin.result_sequences[origin.call_key(0, "prior")]
        prior_proof = [{"turn_id": origin.id, "read_results": [sequence]}]
        source.write_text(current)
        if continuation != "fresh":
            cut = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop_after_pin(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if kind == 'attempt.started' and body['step'] == 0 and body.get('prior_live_source_retirement'):
        os._exit(74)

CodingReceipts.add = stop_after_pin
next_main()
"""
            with Peer([sys.executable, "-B", "-c", cut, *terminal[1:]], env, root, 30,
                      tmp_path / "cut-terminal.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Recheck the current choice, then repair it.\r")
                assert peer.process.wait(timeout=15) == 74 and script.step == 2
            cut_id = journal.streams(str(root), "coding")[0]["id"]
            interrupted = CodingReceipts(journal, str(root), cut_id, parent=origin.parent)
            interrupted.load()
            pin = interrupted.provider_attempt["replay_pin"]
            assert interrupted.provider_attempt["prior_live_source_retirement"] == prior_proof
            code, expired, output, error = fixture.invoke(terminal[0], [*flags[:2], "turn", "retry-provider", cut_id,
                                                                       "--at", str(interrupted.tail)], env, root, 15)
            assert (code, expired) == (0, False), (output.decode(), error.decode())
            with Path(flags[1]).open("a") as profile:
                profile.write("\n[wairu.compaction]\nprior_live_max_turns=0\n")
            terminal = [*terminal[:-2], "--resume-turn", cut_id]
            if continuation == "changed-resend":
                changed = "choice = 'changed again'\n"
                source.write_text(changed)
                with Peer(terminal, env, root, 30, tmp_path / "refused-terminal.log") as peer:
                    peer.terminal(b"provider_retry_changed")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=8) == 0
                interrupted.load()
                assert script.step == 2 and not script.failures
                assert interrupted.provider_attempt["replay_pin"] == pin and not interrupted.closed
                assert source.read_text() == changed
                return
        with Peer(terminal, env, root, 30, tmp_path / "current-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            if continuation == "fresh":
                peer.send(b"Recheck the current choice, then repair it.\r")
            def pending_edit():
                assert not script.failures, script.failures
                if select.select([peer.output], [], [], 0)[0]:
                    peer.read("the reviewed edit")
                return b"/allow 1" in peer.buffer

            until(pending_edit)
            peer.send(b"/allow 1\r")
            peer.terminal(b"Verified the repaired choice.")
            current_turn, original_turn = closed(peer, 2)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=8) == 0
    assert not script.failures and script.step == 5
    assert original_turn.id == origin.id
    assert original_turn.results[origin.call_key(0, "prior")] == origin.results[origin.call_key(0, "prior")]
    session = json.loads((tmp_path / "sessions" / f"{origin.opened['llmcore_session_id']}.json").read_text())
    [stored] = [row for row in session["messages"] if row.get("tool_call_id") == "prior"]
    assert json.loads(stored["content"])["revision"] == byte_revision(before.encode())
    assert current_turn.closed["response"] == "Verified the repaired choice."
    assert source.read_text() == repaired
    attempts = [row["body"] for row in journal.replay(str(root), "coding", current_turn.id) if row["kind"] == "attempt.started"]
    assert len(attempts) == (3 if continuation == "fresh" else 4)
    if continuation == "resend":
        assert attempts[0]["replay_pin"] == attempts[1]["replay_pin"] == pin
    assert all(attempt["prior_live_source_retirement"] == prior_proof for attempt in attempts)


def conversation():
    from llmcore.models import ChatSession, Message

    return ChatSession(id="owner", messages=[
        Message(id="system", role="system", content="Workspace rules."),
        Message(id="constraint", role="user", content="Keep the verified behavior. 🧪\nDo not run a deployment."),
        Message(id="request", role="assistant", content="", tool_calls=[{
            "id": "reusable", "type": "function", "function": {"name": "run_command", "arguments": "{}"},
        }]),
        Message(
            id="result", role="tool", tool_call_id="reusable",
            content="VERIFIER START\n" + "larger log payload\n" * 2500 + "VERIFIED RESULT",
        ),
        Message(id="older", role="assistant", content="The verification finished.\n" + "Details. " * 250),
        Message(id="recent", role="user", content="Keep this recent question."),
        Message(id="answer", role="assistant", content="This answer settled."),
    ])


def _closed_turn(root, messages, parent="owner", provider="fixture", model="fixture-model", *, recovery=False):
    async def record():
        turn = CodingReceipts(default_journal(), str(root), parent=parent)
        await turn.open_interactive(
            llmcore_session_id=parent, provider=provider, model=model,
            history=history_receipt(messages[:1]),
            archive_history_digest=history_receipt(messages[:1], exclude_tokens=True)["digest"],
            **({"task_policy": {"version": 1, "max_items": 10}} if recovery else {}),
        )
        if recovery:
            with turn.claim():
                await _record_recovery_state(turn)
        step = 2 if recovery else 0
        await turn.add("attempt.settled", str(step), step=step, text=messages[-1].content, calls=[])
        await turn.add("turn.closed", "", response=messages[-1].content, session_id=parent)
        return turn

    return asyncio.run(record())


async def _record_recovery_state(turn):
    from hashlib import sha256
    from time import time
    from uuid import uuid4

    from wairu.sessions.session_tasks import TASK_WRITE, record_task_call
    from wairu.sessions.tool_artifacts import RETENTION_SECONDS, WorkspaceOutputQuota, publish_snapshot

    call = {"id": "tasks", "name": "todo_write", "arguments": {"expected_at": 0, "todos": [
        {"id": "recheck", "status": "in_progress", "content": "Recheck the saved calibration output."},
    ]}}
    await turn.add("attempt.settled", "0", step=0, text="", calls=[call])
    await record_task_call(turn, 0, call, TASK_WRITE)
    payload = b"private calibration from a settled shell receipt\n"
    locator = {"artifact_id": uuid4().hex, "retained_bytes": len(payload), "observed_bytes": len(payload),
               "sha256": sha256(payload).hexdigest(), "expires_at": int(time()) + RETENTION_SECONDS}
    publish_snapshot(turn.output_directory, locator, payload, WorkspaceOutputQuota(turn.journal, turn.workspace))
    call = {"id": "verify-calibration", "name": "run_command", "arguments": {"command": "verify calibration"}}
    await turn.add("attempt.settled", "1", step=1, text="", calls=[call])
    await turn.add_call("tool.result", 1, call["id"], executed=True, pending=None, result={
        "tool_name": call["name"], "call_id": call["id"], "success": True, "result": {"returncode": 7},
        "output_artifacts": {"stdout": locator, "stderr": {"gap": "quota", "retained_bytes": 0}},
    })


def _command(args, *, error=None):
    from wairu.cli.main import app

    result = CliRunner().invoke(app, args)
    if error:
        diagnostic = " ".join(Text.from_ansi(result.output).plain.replace("│", " ").split())
        assert result.exit_code == 2 and error in diagnostic, (diagnostic, result.exception)
        return
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


def test_interactive_trace_options_require_a_recorded_turn_and_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _command(["run", "--trace-context"], error="--trace-context requires --trace-dir")
    _command(["run", "--trace-workers"], error="--trace-workers requires --trace-dir")
    _command(["acp", "--trace-context"], error="--trace-context requires --trace-dir")
    _command(["acp", "--trace-workers"], error="--trace-workers requires --trace-dir")
    _command(["acp", "--trace-http"], error="--trace-http requires --trace-dir")
    _command(["acp", "--trace-http-bodies", "5"], error="--trace-http-bodies requires --trace-dir")
    for command in ("run", "acp"):
        _command([command, "--trace-worker-http-bodies", "5"], error="--trace-worker-http-bodies requires --trace-dir")
    _command(["workflow", "run", "example", "--trace-worker-http-bodies", "5"],
             error="--trace-worker-http-bodies requires --worker-trace-dir")
    _command(["workflow", "schedule", "worker", "--once", "--trace-worker-http-bodies", "5"],
             error="--trace-worker-http-bodies requires --worker-trace-dir")
    _command(["run", "--trace-dir", "."], error="--trace-dir requires")
    _command(
        ["run", "--record-turns", "--trace-dir", "missing/captures"],
        error="Cannot use",
    )
    assert not (tmp_path / "missing").exists()


def test_handoff_command_needs_current_owner_review_and_extends_the_cut(tmp_path, monkeypatch):
    from llmcore.api import LLMCore

    from wairu.sessions.coding_handoff import CATEGORY, KIND, supports_handoff

    if not supports_handoff(LLMCore):
        pytest.skip("installed llmcore predates verified handoffs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    source = conversation()
    client = SimpleNamespace(
        chat=LLMCore.chat, chat_with_usage=LLMCore.chat_with_usage,
        get_session=AsyncMock(return_value=source), close=AsyncMock(),
        get_runtime_config=lambda _: {"type": "json", "path": str(tmp_path / "sessions")},
    )
    monkeypatch.setattr(LLMCore, "create", AsyncMock(return_value=client))
    turn = _closed_turn(tmp_path, source.messages)
    base = ["turn", "handoff", turn.id, "--session", "owner"]
    args = [*base, "--keep-recent", "3"]
    _command(["turn", "handoff", turn.id, "--session", "different"], error="named parent")
    review = _command(args)
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    assert review["source_ids"] == ["constraint", "request", "result"]
    assert review["retained_messages"] == 3
    assert review["estimate"]["source_tokens"] > review["estimate"]["handoff_tokens"]
    [constraint, request, result] = map(json.loads, review["text"].splitlines()[2:])
    assert constraint["text"] == source.messages[1].content
    assert request["source"] == "request"
    assert result["head"].startswith("VERIFIER START") and result["tail"].endswith("VERIFIED RESULT")
    assert result["omitted_chars"] > 40000

    source.messages[2].content = "Updated saved source."
    _command([*args, "--commit", review["proposal"]], error="Stale handoff preview")
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    source.messages[2].content = ""

    async def open_pending():
        pending = CodingReceipts(turn.journal, turn.workspace, parent=turn.parent)
        await pending.open_interactive(llmcore_session_id="owner")
        return pending

    async def open_while_loading(_):
        nonlocal pending
        pending = await open_pending()
        return source

    pending = None
    client.get_session.side_effect = open_while_loading
    _command([*args, "--commit", review["proposal"]], error="pending turn")
    client.get_session.side_effect = None
    assert pending is not None and turn.journal.streams(turn.workspace, CATEGORY) == []
    asyncio.run(pending.add("turn.closed", "", session_id="owner"))
    _command([*args, "--commit", review["proposal"]], error="latest closed turn")

    turn = _closed_turn(tmp_path, source.messages)
    base[2] = turn.id
    args = [*base, "--keep-recent", "3"]
    review = _command(args)
    accepted = _command([*args, "--commit", review["proposal"]])
    assert accepted == {"sequence": 1, **review}
    assert accepted == _command([*args, "--commit", review["proposal"]])
    stream, = turn.journal.streams(turn.workspace, CATEGORY)
    [event] = list(turn.journal.replay(turn.workspace, CATEGORY, stream["id"]))
    assert event["kind"] == KIND and event["body"]["text"] == review["text"]

    _command(args, error="must extend")
    extended_args = [*base, "--keep-recent", "1"]
    extended = _command(extended_args)
    assert extended["previous"] == review["proposal"] and extended["previous_sequence"] == 1
    assert extended["source_ids"] == [*review["source_ids"], "older", "recent"]
    configured_store = client.get_runtime_config
    client.get_runtime_config = lambda _: {"type": "json", "path": str(tmp_path / "other-store")}
    _command([*extended_args, "--commit", extended["proposal"]], error="previous handoff belongs")
    client.get_runtime_config = configured_store
    assert _command([*extended_args, "--commit", extended["proposal"]])["sequence"] == 2


def _install_handoff_provider(root, cut=None, reached=None):
    from wairu.sessions.handoff_summary import QUERY
    from wairu.sessions.tool_dispatch import ToolDispatcher

    provider = install_coding_provider(root, cut if cut == "feedback.compacted" else None, reached)
    if (root / "vision-card").exists():
        from llmcore.api import LLMCore
        from llmcore.model_cards.schema import ModelCard

        provider.supports_inline_chat_image_data = True
        LLMCore.get_chat_model_card = lambda self, adapter, model: ModelCard(
            provider=adapter.get_name(), model_id=model, model_type="chat", capabilities={"vision": True},
        )
    original = ToolDispatcher.run_turn
    scoped_output = (root / "handoff-artifact").exists()
    previous_output = root / "historical-output"
    summary_configured = "[wairu.compaction]" in (root / "fixture.toml").read_text()
    if summary_configured:
        provider.get_supported_parameters.return_value = {"max_tokens": int}

    def propose(wire_id, name, arguments):
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "id": wire_id, "type": "function", "function": {
                "name": name, "arguments": json.dumps(arguments),
            },
        }]}}

    if cut == "admitted":
        async def run_turn(self, *args, receipts=None, **kwargs):
            assert receipts and receipts.opened["history_handoff"]["sequence"] > 0
            reached.set()
            await asyncio.Event().wait()
            return await original(self, *args, receipts=receipts, **kwargs)

        ToolDispatcher.run_turn = run_turn

    if cut == "feedback":
        original_chat = ToolDispatcher._chat_recorded

        async def chat_recorded(self, receipts, step, *args, **kwargs):
            if step == 1:
                assert receipts.inflight is None
                assert receipts.results["0/reusable"]["executed"]
                reached.set()
                await asyncio.Event().wait()
            return await original_chat(self, receipts, step, *args, **kwargs)

        ToolDispatcher._chat_recorded = chat_recorded

    if cut == "historical-result":
        add = CodingReceipts.add

        async def record_output(self, kind, *args, **kwargs):
            await add(self, kind, *args, **kwargs)
            if kind == "tool.result" and kwargs["result"]["tool_name"] == "read_tool_output":
                reached.set()
                await asyncio.Event().wait()

        CodingReceipts.add = record_output

    async def response(*, context, **kwargs):
        if context[-1].content.endswith(QUERY):
            assert summary_configured
            assert not (root / "summary-offline").exists()
            assert "Context recovery snapshot" not in context[-1].content
            assert "Saved images were omitted" not in context[-1].content
            assert not kwargs.get("tools")
            return {"message": {"role": "assistant", "content": json.dumps({"entries": [{
                "kind": "verification", "text": "The earlier verifier reported a result.",
                "citations": [{"source": "result", "quote": "VERIFIED RESULT"}],
            }]})}}
        with (root / "normalized.jsonl").open("a") as stream:
            stream.write(json.dumps([
                message.model_dump(mode="json", exclude={"tokens"}) for message in context
            ]) + "\n")
        if cut == "inflight":
            reached.set()
            await asyncio.Event().wait()
        feedback = [message for message in context if message.role == "tool"]
        if previous_output.exists():
            if feedback and feedback[-1].tool_call_id == "previous-output":
                page = json.loads(feedback[-1].content)
                assert (page["data"], page["match_start"], page["match_end"]) == ("calibration", 8, 19)
                return {"message": {"role": "assistant", "content": "Verified the earlier output page."}}
            artifact_id = previous_output.read_text()
            assert any(artifact_id in (message.content or "") for message in context)
            return propose("previous-output", "read_tool_output", {"artifact_id": artifact_id, "find": "calibration", "limit": 11})
        if scoped_output:
            if not feedback:
                return propose("shell", "run_command", {"command": shlex.join([sys.executable, "verifier.py"])})
            if feedback[-1].tool_call_id == "shell":
                compact = feedback[-1].content
                assert len(compact) < 1000 and "tail" in compact and "MID" not in compact
                identifier = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", compact)[1]
                return propose("range", "read_tool_output", {
                    "artifact_id": identifier, "offset": 30000, "limit": 4,
                })
            if (root / "missing-artifact").exists():
                assert feedback[-1].content == "Error: [unavailable] Stored tool output is unavailable"
                return {"message": {"role": "assistant", "content": "The retained range is unavailable."}}
            exact = json.loads(feedback[-1].content)
            assert exact["start"] == 30000 and b64decode(exact["data"]) == b"\xffMID"
            return {"message": {"role": "assistant", "content": "Verified the retained bytes."}}
        if feedback:
            assert feedback[-1].tool_call_id == "reusable"
            assert "value = 1" in feedback[-1].content
            return {"message": {"role": "assistant", "content": "Verified across the handoff."}}
        return propose("reusable", "read_file_lines", {"path": "answer.py"})

    provider.chat_completion.side_effect = response

    if cut == "legacy":
        from llmcore.api import LLMCore

        async def legacy_chat(*args, **kwargs):
            raise AssertionError("An unsupported producer must stop before chat")

        LLMCore.chat = legacy_chat

    if cut == "narrow":
        from llmcore.memory.manager import MemoryManager

        async def window(*args):
            return 64

        MemoryManager._get_precise_context_length = window


def _interactive_host(root, command, prompt, cut, reached, output):
    from wairu.cli.main import app
    from wairu.repl import session

    _install_handoff_provider(root, cut, reached)
    scoped_output = (root / "handoff-artifact").exists()

    class Prompt:
        def __init__(self, **kwargs):
            self.prompts = iter((prompt, "/quit") if prompt else ("/quit",))

        async def prompt_async(self, label):
            if scoped_output and label.startswith("Approve run_command"):
                if cut == "approval":
                    reached.set()
                    await asyncio.Event().wait()
                return "yes"
            return next(self.prompts)

    session.PromptSession = Prompt
    result = CliRunner().invoke(app, ["--config", "fixture.toml", *command])
    output.put((result.exit_code, result.output, repr(result.exception)))


def _start(root, command, *, prompt=None, cut=None):
    context = multiprocessing.get_context("spawn")
    reached, output = context.Event(), context.Queue()
    process = context.Process(target=_interactive_host, args=(root, command, prompt, cut, reached, output))
    process.start()
    return process, reached, output


def _complete(root, command, *, cut=None, prompt=None):
    process, _, output = _start(root, command, cut=cut, prompt=prompt)
    try:
        code, text, exception = output.get(timeout=50)
        assert code == 0, (text, exception)
        return text
    finally:
        _stop(process, output)


@pytest.mark.parametrize(("client", "summarize"), [("classic", False), ("avui", False), ("classic", True)])
def test_admitted_handoff_replays_after_process_death_and_fences_a_changed_source(
    workspace, monkeypatch, client, summarize,
):
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession, Message
    from llmcore.routing import context_manifest

    from wairu.sessions.coding_handoff import supports_handoff
    from wairu.sessions.trace import inspect_trace

    if not supports_handoff(LLMCore):
        pytest.skip("installed llmcore predates verified handoffs")
    ranges_supported = hasattr(context_manifest, "handoff_context_identity")
    if summarize:
        from inspect import signature

        if "request_guidance" not in signature(LLMCore.chat_with_usage).parameters:
            pytest.skip("installed llmcore predates required draft input")
    if client == "avui":
        pytest.importorskip("avui")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    source = conversation()
    earlier = [
        message
        for index in range(40)
        for message in (
            Message(id=f"question-{index}", role="user", content=f"Review case {index}."),
            Message(
                id=f"answer-{index}", role="assistant",
                content="Reviewed. " + "Evidence details. " * (32 if summarize else 60),
            ),
        )
    ]
    source.messages[-2:-2] = earlier
    source.messages.insert(-2, Message(
        id="attachment", role="user", content="See the diagram.",
        metadata={"inline_images": [{"url": "https://fixture.invalid/diagram.png"}]},
    ))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index, message in enumerate(source.messages):
        message.timestamp = start + timedelta(seconds=index)
    (workspace / "sessions").mkdir()
    path = workspace / "sessions/owner.json"
    path.write_text(source.model_dump_json())
    closed = _closed_turn(workspace, source.messages)
    review_args = ["turn", "handoff", closed.id, "--session", "owner", "--keep-recent", "2"]
    earlier_cut = None
    if summarize:
        first_args = [*review_args[:-1], "7"]
        first_preview = json.loads(_complete(workspace, first_args))
        earlier_cut = json.loads(_complete(workspace, [*first_args, "--commit", first_preview["proposal"]]))
        config_path = workspace / "fixture.toml"
        config = config_path.read_text()
        config_path.write_text(config + '\n[wairu.compaction]\nsummary_route="fixture:fixture-model"\n')
        preview = json.loads(_complete(workspace, [*review_args, "--summarize"]))
        assert preview["summary"]["projection"] == "model", preview["summary"]["outcome"]
        config_path.write_text(config)
    else:
        preview = json.loads(_complete(workspace, review_args))
    committed = json.loads(_complete(workspace, [*review_args, "--commit", preview["proposal"]]))
    assert committed["source_ids"] == ["constraint", "request", "result", "older", *(m.id for m in earlier)]
    assert committed["retained_messages"] == 3

    captures = workspace / "private traces [owner]"
    captures.mkdir()
    trace_flags = ["--trace-dir", str(captures), "--trace-context"]
    profile = ["run", "--engine", "lite", "--no-tui", *trace_flags]
    process, reached, output = _start(
        workspace, [*profile, "--record-turns", "--session", "owner"],
        prompt="Read and verify the current file.", cut="admitted",
    )
    try:
        _eventually(process, output, reached.is_set)
    finally:
        _stop(process, output)
    head, _ = closed.journal.streams(closed.workspace, "coding")
    [first_capture] = captures.glob("*.jsonl")
    partial = inspect_trace(first_capture)
    assert partial["turn_id"] == head["id"] and not partial["closed"]
    assert partial["counts"] == {"run.started": 1}
    pinned = _command(["turn", "show", head["id"]])["history_handoff"]
    assert pinned == {"sequence": 2 if earlier_cut else 1, "proposal": preview["proposal"]}
    assert not (workspace / "normalized.jsonl").exists()

    resume = [*profile, "--resume-turn", head["id"]]
    assert "handoff_unavailable" in _complete(workspace, resume, cut="legacy")
    assert not (workspace / "normalized.jsonl").exists()
    changed = source.model_copy(deep=True)
    changed.messages[3].content = "Tampered source"
    path.write_text(changed.model_dump_json())
    assert "handoff_changed" in _complete(workspace, resume)
    assert not (workspace / "normalized.jsonl").exists()
    events = _command(["turn", "show", head["id"], "--events"])
    assert [event["kind"] for event in events] == ["turn.opened", "recovery.blocked", "recovery.blocked"]

    path.write_text(source.model_dump_json())
    known = set(captures.glob("*.jsonl"))
    assert "context_handoff_overflow" in _complete(workspace, resume, cut="narrow")
    [refusal_capture] = set(captures.glob("*.jsonl")) - known
    refusal = inspect_trace(refusal_capture)
    assert refusal["closed"] and refusal["counts"]["turn.suspended"] == 1
    [denied] = refusal["provider_attempts"]
    assert denied["required_context_source"] == "history_handoff"
    assert denied["required_input_tokens"] > denied["available_input_tokens"]
    preflight = _command(["trace", "ancestry", str(refusal_capture), "1"])
    assert preflight["state"] == "refused_before_adapter" and preflight["adapter_input"] is None
    status = _command(["turn", "show", head["id"]])
    assert status["last_context_preflight"]["context_source"] == "history_handoff"
    assert status["unsettled_model_step"] is None
    assert not (workspace / "normalized.jsonl").exists()

    known = set(captures.glob("*.jsonl"))
    process, reached, output = _start(workspace, resume, cut="feedback")
    try:
        _eventually(process, output, reached.is_set)
        [feedback_capture] = set(captures.glob("*.jsonl")) - known
        _eventually(
            process, output, lambda: inspect_trace(feedback_capture)["counts"].get("effect.succeeded") == 1,
        )
    finally:
        _stop(process, output)
    status = _command(["turn", "show", head["id"]])
    assert status["calls"] == [{"id": "reusable", "name": "read_file_lines", "state": "settled", "step": 0}]
    assert status["unsettled_model_step"] is None

    known = set(captures.glob("*.jsonl"))
    if client == "classic":
        assert "Verified across the handoff." in _complete(workspace, resume)
    else:
        from tests.unit.test_avui_app import run_terminal_case

        def inspect_from_composer():
            [produced] = set(captures.glob("*.jsonl")) - known
            return f'/trace ancestry "{produced.relative_to(workspace)}" 1'.encode()

        run_terminal_case(
            [sys.executable, "-m", __name__, str(workspace), "--config", "fixture.toml", "run",
             "--engine", "lite", "--tui-backend", "avui", *trace_flags, "--resume-turn", head["id"]],
            {**os.environ, "TERM": "xterm-256color"},
            [(b"Verified across the handoff.", inspect_from_composer),
             (b"Receipt chain", b"/quit")],
            cwd=Path(__file__).resolve().parents[2], dimensions=(26, 98),
        )
    [resumed_capture] = set(captures.glob("*.jsonl")) - known
    interrupted, resumed = map(inspect_trace, (feedback_capture, resumed_capture))
    assert interrupted["turn_id"] == resumed["turn_id"] == head["id"]
    assert interrupted["run"] != resumed["run"]
    assert not interrupted["closed"] and resumed["closed"]
    [returned] = resumed["provider_attempts"]
    assert returned["outcome"] == "returned"
    assert returned["context"]["native_pairs_observed"] == 1
    assert returned["context"]["preparation"]["source_counts"]["compacted_history"] == 1

    outside = workspace / "offline-inspector"
    outside.mkdir()
    with monkeypatch.context() as offline:
        offline.chdir(outside)
        offline.setenv("HOME", str(outside))
        ancestry = _command(["trace", "ancestry", str(resumed_capture), returned["provider_attempt"]])
    assert ancestry["history_coverage"] == "complete"
    assert ancestry["state"] == ("matched_at_adapter_input" if ranges_supported else "producer_range_unavailable")
    current, *ancestors = ancestry["cuts"]
    assert current["covered_messages"] == len(committed["source_ids"])
    assert current["scope"] == "handoff" and current["source_turn"] == closed.id
    assert current["sequence"] == pinned["sequence"] and current["source_sequence"] == closed.tail
    assert current["projection"] == ("model" if summarize else "literal")
    if earlier_cut:
        assert [(row["sequence"], row["covered_messages"]) for row in ancestors] == [
            (1, len(earlier_cut["source_ids"])),
        ]
    else:
        assert not ancestors

    for index, capture in enumerate((feedback_capture, resumed_capture)):
        assert capture.stat().st_mode & 0o777 == 0o600
        portable = workspace / f"portable-{index}.jsonl"
        _command(["trace", "export", str(capture), "--profile", "shareable", "--output", str(portable)])
        report = _command(["trace", "show", str(portable)])
        assert report["closed"] == bool(index)
        assert len(report["attempts"]) == 1
        private_values = (
            head["id"], pinned["proposal"], preview["source_digest"], "Do not run a deployment",
            "VERIFIED RESULT", str(workspace), "answer.py", "reusable", "context_manifest",
            "history_ancestry", "history_handoff", closed.id,
        )
        assert all(value not in portable.read_text() for value in private_values)
    initial, follow_up = [
        json.loads(raw) for raw in (workspace / "normalized.jsonl").read_text().splitlines()
    ]
    for message_list in (initial, follow_up):
        matching = [m for m in message_list if m["content"] == preview["text"]]
        assert len(matching) == 1 and matching[0]["role"] == "assistant"
        assert not set(committed["source_ids"]).intersection(m["id"] for m in message_list)
        attachment = next(m for m in message_list if m["id"] == "attachment")
        assert attachment["metadata"] == source.messages[-3].metadata
    if ranges_supported:
        position = next(index for index, row in enumerate(follow_up, 1) if row["content"] == preview["text"])
        assert ancestry["adapter_input"] == {"start": 1, "end": 1 + len(committed["source_ids"]), "position": position}
    assert [m["tool_call_id"] for m in follow_up if m["role"] == "tool"] == ["reusable"]
    persisted = ChatSession.model_validate_json(path.read_text())
    assert persisted.messages[:len(source.messages)] == source.messages
    assert all(message.content != preview["text"] for message in persisted.messages)
    events = _command(["turn", "show", head["id"], "--events"])
    assert sum(event["kind"] == "tool.result" for event in events) == 1
    known = set(captures.glob("*.jsonl"))
    assert "Verified across the handoff." in _complete(workspace, resume)
    [reopened_capture] = set(captures.glob("*.jsonl")) - known
    reopened = inspect_trace(reopened_capture)
    assert reopened["counts"]["turn.replayed"] == 1 and reopened["provider_attempts"] == []
    assert len((workspace / "normalized.jsonl").read_text().splitlines()) == 2


def test_interactive_trace_keeps_an_unconfirmed_dispatch_across_restart(workspace, monkeypatch):
    from inspect import signature

    from llmcore.api import LLMCore

    from wairu.sessions.trace import inspect_trace

    if "attempt_observer" not in signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires the llmcore attempt boundary")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    captures = workspace / "captures"
    captures.mkdir()
    profile = ["run", "--engine", "lite", "--no-tui", "--trace-dir", str(captures)]
    process, reached, output = _start(
        workspace, [*profile, "--record-turns", "--session", "owner"],
        prompt="Check the current file.", cut="inflight",
    )
    try:
        _eventually(process, output, reached.is_set)
        [first] = captures.glob("*.jsonl")
        partial = _eventually(
            process, output,
            lambda: next((attempt for attempt in inspect_trace(first)["provider_attempts"]
                          if "adapter_entered" in attempt["phases"]), None),
        )
    finally:
        _stop(process, output)
    original = inspect_trace(first)
    assert partial["outcome"] == "unconfirmed" and not original["closed"]
    turn_id = original["turn_id"]
    assert "provider_outcome_unknown" in _complete(workspace, [*profile, "--resume-turn", turn_id])
    [second] = set(captures.glob("*.jsonl")) - {first}
    retry = inspect_trace(second)
    assert retry["closed"] and retry["turn_id"] == turn_id
    assert retry["counts"]["turn.suspended"] == 1 and retry["provider_attempts"] == []
    rows = [json.loads(line) for line in second.read_text().splitlines()]
    event = next(row for row in rows if row["kind"] == "turn.suspended")
    journal = _command(["turn", "show", turn_id, "--events"])
    diagnostic = next(row for row in journal if row["seq"] == event["journal_seq"])
    assert diagnostic["kind"] == "recovery.blocked"
    assert diagnostic["body"]["state"] == "provider_outcome_unknown"
    assert len((workspace / "normalized.jsonl").read_text().splitlines()) == 1


def test_only_the_next_turn_refreshes_admitted_workspace_guidance(workspace, monkeypatch):
    from inspect import signature

    from llmcore.api import LLMCore

    from wairu.sessions.trace import format_trace, inspect_trace

    if "request_guidance" not in signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore mandatory request guidance")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.project]\nscoped_instructions=true\n")
    source = workspace / "AGENTS.md"
    source.write_text("Keep the original local rule.")
    captures = workspace / "captures"
    captures.mkdir()
    profile = ["run", "--engine", "lite", "--no-tui", "--trace-dir", str(captures)]
    new = [*profile, "--record-turns", "--session", "owner"]
    text = _complete(workspace, new, cut="narrow", prompt="Check the file.")
    assert "context_instructions_overflow" in text
    [first] = captures.glob("*.jsonl")
    trace = inspect_trace(first)
    assert trace["counts"]["turn.suspended"] == 1
    assert trace["provider_attempts"][0]["required_context_source"] == "request_guidance"
    assert "Workspace guidance preflight" in format_trace(trace)
    assert '"required_context_source_v2":"request_guidance"' in first.read_text()
    turn_id = trace["turn_id"]
    assert _command(["turn", "show", turn_id])["last_context_preflight"]["context_source"] == "request_guidance"
    assert not (workspace / "normalized.jsonl").exists()

    source.write_text("Apply the newer local rule.")
    assert "Verified across the handoff." in _complete(workspace, [*profile, "--resume-turn", turn_id])
    assert "Verified across the handoff." in _complete(workspace, new, prompt="Verify again.")
    sent = [json.loads(line) for line in (workspace / "normalized.jsonl").read_text().splitlines()]
    assert len(sent) == 3
    assert all("original local rule" in request[-1]["content"] for request in sent[:2])
    assert all("original local rule" not in row["content"] for row in sent[-1])
    assert "newer local rule" in sent[-1][-1]["content"]


@pytest.mark.parametrize(
    ("artifact_available", "automatic", "pending_approval"), [
        (True, False, False), (False, False, False), (True, True, False), (False, True, False),
        (True, True, True),
    ],
)
def test_history_handoff_and_scoped_output_replay_together(
    workspace, monkeypatch, artifact_available, automatic, pending_approval,
):
    from inspect import signature

    from llmcore.api import LLMCore
    from llmcore.models import ChatSession, Message

    from wairu.sessions.coding_handoff import CATEGORY
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.trace import inspect_trace

    if "request_guidance" not in signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore mandatory request guidance")
    outer = workspace
    repo = outer / "checkout"
    workspace = repo / "packages" / "client"
    workspace.mkdir(parents=True)

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=Wairu fixture", "-c", "user.email=fixture@example.invalid", *args],
            check=True, capture_output=True, text=True,
        ).stdout.strip()

    if pending_approval:
        git("init", "-q")
    else:
        (repo / ".git").mkdir()
    (outer / "AGENTS.md").write_text("Outside the checkout boundary.")
    (repo / "AGENTS.md").write_text("Root rule: retain verified results.")
    (workspace.parent / "AGENTS.md").write_text("Package rule: retain the verifier log.")
    (workspace / "AGENTS.md").write_bytes(b"Client rule: check the exact bytes.\r\n")
    refinement = workspace / "WAIRU.md"
    refinement.write_text("Client refinement: keep the original byte encoding.")
    cfg = (outer / "fixture.toml").read_text()
    cfg = cfg.replace(json.dumps(str(outer / "sessions")), json.dumps(str(workspace / "sessions")))
    cfg += "\n[wairu.project]\nscoped_instructions=true\n"
    if automatic:
        cfg += ('\n[wairu.compaction]\nauto="model"\nkeep_recent=2\nthreshold=0.7\n'
                'summary_route="fixture:fixture-model"\n')
    (workspace / "fixture.toml").write_text(cfg)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    (workspace / "handoff-artifact").touch()
    (workspace / "feedback-spill").touch()
    (workspace / "verifier.py").write_text(
        'import sys\n'
        'from pathlib import Path\n'
        'with Path("checks").open("a") as record: record.write("verifier ran\\n")\n'
        'sys.stdout.buffer.write(b"x " * 15000 + b"\\xffMID" + b"x " * 15000 + b"tail\\n")\n'
    )
    source = conversation()
    source.messages[-2:-2] = [
        message
        for index in range(40)
        for message in (
            Message(id=f"mixed-question-{index}", role="user", content=f"Review {index}."),
            Message(id=f"mixed-reply-{index}", role="assistant", content=f"Verified {index}."),
        )
    ]
    source.messages.insert(-2, Message(
        id="mixed-image", role="user", content="Retain the diagram.",
        metadata={"inline_images": [{"url": "https://fixture.invalid/inspection.png"}]},
    ))
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index, message in enumerate(source.messages):
        message.timestamp = timestamp + timedelta(seconds=index)
    (workspace / "sessions").mkdir()
    store = workspace / "sessions/owner.json"
    store.write_text(source.model_dump_json())
    closed = _closed_turn(workspace, source.messages, recovery=True)
    sequence, historical_output = next(closed.output_receipts())
    historical_path = closed.output_directory / f"{historical_output['artifact_id']}.bin"
    preview = None
    if not automatic:
        args = ["turn", "handoff", closed.id, "--session", "owner", "--keep-recent", "2"]
        preview = json.loads(_complete(workspace, args))
        _complete(workspace, [*args, "--commit", preview["proposal"]])
    captures = workspace / "captures"
    captures.mkdir()
    profile = ["run", "--engine", "lite", "--no-tui", "--trace-dir", str(captures), "--trace-context"]
    prompt = "Verify the output and recover the exact bytes."
    start = [*profile, "--record-turns", "--session", "owner"]
    approval_turn, prior_captures = None, set()
    if pending_approval:
        git("add", "AGENTS.md", "packages/AGENTS.md", "packages/client/AGENTS.md", "packages/client/WAIRU.md")
        git("commit", "-qm", "Original workspace guidance")
        original_revision = git("rev-parse", "HEAD")
        process, reached, output = _start(workspace, start, prompt=prompt, cut="approval")
        try:
            _eventually(process, output, reached.is_set)
        finally:
            _stop(process, output)
        prior_captures = set(captures.glob("*.jsonl"))
        [approval_capture] = prior_captures
        approval_turn = inspect_trace(approval_capture)["turn_id"]
        [pending] = _command(["turn", "show", approval_turn])["pending_approvals"]
        assert pending["tool"] == "run_command" and pending["step"] == 0
        assert not (workspace / "checks").exists() and not (workspace / "handlers").exists()
        refinement.write_text("A newer client rule for the next prompt.")
        git("commit", "-qam", "Update workspace guidance")
        assert git("rev-parse", "HEAD^") == original_revision
        decision = _command([
            "turn", "decide", approval_turn, pending["request_id"], "allow", "--session", "owner",
            "--at", str(pending["sequence"]),
        ])
        assert decision["reviewed_at"] == pending["sequence"]
        start, prompt = [*profile, "--resume-turn", approval_turn], None
    process, reached, output = _start(
        workspace, start, prompt=prompt, cut="feedback.compacted",
    )
    try:
        _eventually(process, output, reached.is_set, timeout=75)
    finally:
        _stop(process, output)
    [first] = set(captures.glob("*.jsonl")) - prior_captures
    interrupted = inspect_trace(first)
    turn_id = interrupted["turn_id"]
    assert not interrupted["closed"]
    if pending_approval:
        assert turn_id == approval_turn
        events = _command(["turn", "show", turn_id, "--events"])
        requested, approved = [row for row in events if row["kind"].startswith("approval.")]
        assert requested["seq"] == pending["sequence"] and approved["seq"] == decision["sequence"]
        assert requested["body"]["request_id"] == approved["body"]["request_id"]
        assert requested["body"]["arguments_sha256"] == contract_digest({
            "command": shlex.join([sys.executable, "verifier.py"]),
        })
    status = _command(["turn", "show", turn_id])
    assert status["last_context_preflight"]["compacted_feedback"]
    from wairu.repl.context_recovery import inspect_context_recovery

    report = inspect_context_recovery(closed.journal, closed.workspace, closed.parent, "owner", turn_id)
    assert "Local preflight" in report and "request not sent" in report
    assert "Shortened tool feedback recorded" in report
    refused = status["last_context_preflight"]
    assert f"Required {refused['required_input_tokens']:,} tokens" in report
    assert f"available {refused['available_input_tokens']:,} tokens" in report
    assert f"--resume-turn {turn_id}" in report
    if automatic:
        pressure = status["context_pressure"]
        assert pressure["outcome"] == "compacted" and pressure["summary_outcome"] == "validated"
        assert pressure["before_tokens"] > pressure["watermark_tokens"] > pressure["after_tokens"]
        assert pressure["media_tokens"] > 0
        stream, = closed.journal.streams(closed.workspace, CATEGORY)
        [saved] = closed.journal.events(closed.workspace, CATEGORY, stream["id"])
        preview = {"proposal": contract_digest(saved["body"]), **saved["body"]}
        (workspace / "summary-offline").touch()
    footer = preview["recovery_footer"]
    assert footer["task_revision"] == 1 and footer["tasks"] == [
        {"id": "recheck", "status": "in_progress", "content": "Recheck the saved calibration output."},
    ]
    assert footer["output"] == [{"turn_id": closed.id, "sequence": sequence, **{
        key: historical_output[key] for key in ("artifact_id", "stream", "retained_bytes", "sha256", "expires_at")
    }}]
    assert "private calibration" not in preview["text"]
    historical_path.unlink()
    assert status["unsettled_model_step"] is None and status["history_handoff"]["proposal"] == preview["proposal"]
    instructions = status["workspace_instructions"]
    assert instructions["scope"] == "packages/client"
    assert [entry["path"] for entry in instructions["sources"]] == [
        "AGENTS.md", "packages/AGENTS.md", "packages/client/AGENTS.md", "packages/client/WAIRU.md",
    ]
    replay = CodingReceipts(closed.journal, closed.workspace, turn_id, parent=closed.parent)
    replay.load()
    replay.load()
    assert replay.rejections == {1: 1} and len(replay.compact_feedback) == 1
    admitted = replay.opened["workspace_instructions"]["text"]
    persisted = ChatSession.model_validate_json(store.read_text())
    assert persisted.messages[-1].tool_calls[0]["id"] == "shell"
    refinement.write_text("A newer client rule for the next prompt.")
    overflow = workspace / "reject-compact"
    overflow.touch()
    assert "context_feedback_overflow" in _complete(workspace, [*profile, "--resume-turn", turn_id])
    assert len((workspace / "normalized.jsonl").read_text().splitlines()) == 1
    replay.load()
    recovery = replay.status()["tool_schema_recovery"]
    assert recovery["step"] == 1 and recovery["preflight_sequence"] < recovery["sequence"]
    overflow.unlink()
    [locator] = replay.status()["tool_output"]
    expected = "Verified the retained bytes."
    if not artifact_available:
        (workspace / "missing-artifact").touch()
        (replay.output_directory / f"{locator['artifact_id']}.bin").unlink()
        expected = "The retained range is unavailable."
    previous_captures = set(captures.glob("*.jsonl"))
    assert expected in _complete(workspace, [*profile, "--resume-turn", turn_id])
    assert (workspace / "checks").read_text() == "verifier ran\n"
    assert (workspace / "handlers").read_text().splitlines() == ["run_command", "read_tool_output"]
    events = closed.journal.events(closed.workspace, "coding", turn_id, after=recovery["sequence"])
    assert all(event["body"]["tool_schema_sequence"] == recovery["sequence"]
               for event in events if event["kind"] == "attempt.started")
    wire = [json.loads(line) for line in (workspace / "normalized.jsonl").read_text().splitlines()]
    assert len(wire) == 3
    for messages in wire:
        assert messages[-1]["role"] == "user" and messages[-1]["content"].startswith(admitted + "\n\n")
        assert "A newer client rule" not in messages[-1]["content"]
        assert "Outside the checkout" not in messages[-1]["content"]
        assert any(row["content"] == preview["text"] for row in messages)
        image = next(row for row in messages if row["id"] == "mixed-image")
        assert image["metadata"] == source.messages[-3].metadata
    assert [row["tool_call_id"] for row in wire[1] if row["role"] == "tool"] == ["shell"]
    assert [row["tool_call_id"] for row in wire[2] if row["role"] == "tool"] == ["shell", "range"]

    [second] = set(captures.glob("*.jsonl")) - previous_captures
    reopened = inspect_trace(second, include_context=True)
    assert reopened["turn_id"] == turn_id and reopened["closed"]
    if automatic:
        assert reopened["pressure_bindings"] == [
            {"attempt": number, "journal_seq": status["context_pressure"]["sequence"]} for number in (1, 2)
        ]
        ancestry = _command(["trace", "ancestry", str(second), "1"])
        cut, = ancestry["cuts"]
        assert ancestry["history_coverage"] == "complete"
        assert cut["cause"] == "watermark" and cut["projection"] == "model"
        assert cut["sequence"] == status["history_handoff"]["sequence"]
    assert reopened["counts"]["feedback.compacted"] == 1
    assert reopened["counts"]["feedback.tool_schemas_compacted"] == 2
    first_reply, final_reply = reopened["provider_attempts"]
    assert first_reply["context"]["native_pairs_observed"] == 1
    assert final_reply["context"]["native_pairs_observed"] == 2
    assert all(
        observation["context"]["preparation"]["source_counts"]["compacted_history"] == 1
        for observation in reopened["provider_attempts"]
    )
    assert reopened["counts"].get("effect.failed", 0) == int(not artifact_available)
    portable = workspace / "portable-output.jsonl"
    _command(["trace", "export", str(second), "--output", str(portable)])
    assert locator["artifact_id"] not in second.read_text()
    assert locator["artifact_id"] not in portable.read_text()
    assert historical_output["artifact_id"] not in portable.read_text()
    assert footer["tasks"][0]["content"] not in portable.read_text()
    persisted = ChatSession.model_validate_json(store.read_text())
    assert persisted.messages[:len(source.messages)] == source.messages
    assert all("Client refinement:" not in message.content for message in persisted.messages)


def test_historical_output_page_survives_a_kill_after_its_read_receipt(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    session = conversation()
    (workspace / "sessions").mkdir()
    (workspace / "sessions/owner.json").write_text(session.model_dump_json())
    source = _closed_turn(workspace, session.messages, recovery=True)
    sequence, artifact = next(source.output_receipts())
    identifier = artifact["artifact_id"]
    (workspace / "historical-output").write_text(identifier)
    review = ["turn", "handoff", source.id, "--session", "owner", "--keep-recent", "2"]
    preview = json.loads(_complete(workspace, review))
    _complete(workspace, [*review, "--commit", preview["proposal"]])
    profile = ["run", "--engine", "lite", "--no-tui"]
    process, reached, output = _start(
        workspace, [*profile, "--record-turns", "--session", "owner"],
        prompt="Verify the earlier output.", cut="historical-result",
    )
    try:
        _eventually(process, output, reached.is_set)
    finally:
        _stop(process, output)
    [current, earlier] = source.journal.streams(source.workspace, "coding")
    assert earlier["id"] == source.id
    timeline = _command(["turn", "show", current["id"], "--events"])
    assert timeline[0]["body"]["output_reader"] == 4
    [receipt] = [row["body"]["result"] for row in timeline if row["kind"] == "tool.result"]
    assert receipt["result"]["source_turn"] == source.id and receipt["result"]["source_sequence"] == sequence
    (source.output_directory / f"{identifier}.bin").unlink()
    resume = [*profile, "--resume-turn", current["id"]]
    assert "Verified the earlier output page." in _complete(workspace, resume)
    assert (workspace / "handlers").read_text().splitlines() == ["read_tool_output"]
    [opening, continued] = [json.loads(line) for line in (workspace / "normalized.jsonl").read_text().splitlines()]
    assert "private calibration" not in json.dumps(opening)
    tool = next(row for row in continued if row.get("tool_call_id") == "previous-output")
    assert json.loads(tool["content"]) == receipt["result"]


@pytest.mark.parametrize("automatic", [False, True], ids=["owner-reviewed", "automatic-model"])
def test_offload_and_restore_the_exact_saved_image(workspace, monkeypatch, automatic):
    from inspect import signature

    from llmcore.api import LLMCore
    from llmcore.models import ChatSession, Message

    from wairu.sessions.coding_handoff import CATEGORY

    if "require_inline_images" not in signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required inline images")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    older = [{"data": data, "media_type": "image/png"} for data in ("b2xkIG9uZQ==", "b2xkIHR3bw==")]
    recent = {"data": "cmVjZW50", "media_type": "image/png"}
    source = conversation()
    source.messages[-2:-2] = [
        Message(id="earlier-attachments", role="user", content="Compare the two earlier screenshots.",
                metadata={"inline_images": older}),
        Message(id="recent-attachment", role="user", content="", metadata={"inline_images": [recent]}),
    ]
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index, message in enumerate(source.messages):
        message.timestamp = timestamp + timedelta(seconds=index)
    (workspace / "sessions").mkdir()
    store = workspace / "sessions/owner.json"
    store.write_text(source.model_dump_json())
    closed = _closed_turn(workspace, source.messages)
    start = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    marker = workspace / "vision-card"
    marker.touch()
    wire_path = workspace / "normalized.jsonl"
    if automatic:
        settings = workspace / "fixture.toml"
        baseline_config = settings.read_text()
        with settings.open("a") as config:
            config.write('\n[wairu.compaction]\nauto="model"\nkeep_recent=3\noffload_images=true\n'
                         'summary_route="fixture:fixture-model"\n')
        assert "Verified across the handoff." in _complete(workspace, start, prompt="Continue the coding session.")
        stream, = closed.journal.streams(closed.workspace, CATEGORY)
        record, = closed.journal.events(closed.workspace, CATEGORY, stream["id"])
        prepared = record["body"]
        assert prepared["automatic"]["pressure"]["media_tokens"] == 49_152
        assert prepared["automatic"]["pressure"]["after_tokens"] < 32_000
        first = json.loads(wire_path.read_text().splitlines()[0])
        assert [image for row in first for image in row["metadata"].get("inline_images", [])] == [recent]
        wire_path.unlink()
        settings.write_text(baseline_config)
    else:
        args = ["turn", "handoff", closed.id, "--session", "owner", "--keep-recent", "3"]
        assert "offloaded_images" not in json.loads(_complete(workspace, args))
        args += ["--offload-images"]
        prepared = json.loads(_complete(workspace, args))
        _complete(workspace, [*args, "--commit", prepared["proposal"]])

    refs = prepared["offloaded_images"]
    assert [(row["message_id"], row["index"]) for row in refs] == [
        ("earlier-attachments", 0), ("earlier-attachments", 1),
    ]
    assert len({row["ref"] for row in refs}) == 2
    assert all(image["data"] not in prepared["text"] for image in older)
    audit = " ".join(_complete(workspace, start, prompt="/compact audit").split())
    assert "2 image references" in audit and not wire_path.exists()
    assert all(image["data"] not in audit for image in older)
    reference = refs[1]["ref"]
    prompt = f"/image-ref {reference} Recheck the second screenshot."
    marker.unlink()
    refused = _complete(workspace, start, prompt=prompt)
    assert "known vision support" in " ".join(refused.split())
    assert not wire_path.exists()
    marker.touch()
    if not automatic:
        current = store.read_text()
        store.write_text(current.replace(older[1]["data"], "Y2hhbmdlZA=="))
        assert "could not be verified" in " ".join(_complete(workspace, start, prompt=prompt).split())
        assert not wire_path.exists()
        store.write_text(current)
    process, reached, output = _start(workspace, start, prompt=prompt, cut="admitted")
    try:
        _eventually(process, output, reached.is_set)
        active = _command(["turn", "list"])[0]["id"]
        [opening] = _command(["turn", "show", active, "--events"])
        assert opening["body"]["options"]["attachments"] == [{"saved_ref": reference}]
    finally:
        _stop(process, output)
    resume = ["run", "--engine", "lite", "--no-tui", "--resume-turn", active]
    assert "context_images_overflow" in _complete(workspace, resume, cut="narrow")
    status = _command(["turn", "show", active])["last_context_preflight"]
    assert status["context_source"] == "inline_images" and not wire_path.exists()
    assert "Verified across the handoff." in _complete(workspace, resume)
    first = json.loads(wire_path.read_text().splitlines()[0])
    assert all(row["id"] != "earlier-attachments" for row in first)
    assert any(row["content"] == prepared["text"] for row in first)
    assert [image for row in first for image in row["metadata"].get("inline_images", [])] == [recent, older[1]]
    stored = ChatSession.model_validate_json(store.read_text())
    assert stored.messages[:len(source.messages)] == source.messages


if __name__ == "__main__":
    from wairu.cli.main import app

    _install_handoff_provider(Path(sys.argv.pop(1)))
    app()
