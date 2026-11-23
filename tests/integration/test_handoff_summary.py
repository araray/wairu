"""Exercise the opt-in summary lane through the real CLI and SDK boundary."""

import asyncio
import inspect
import json
import multiprocessing
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from tests.integration.test_interactive_handoff import _closed_turn, _command, conversation
from tests.integration.test_shared_spending import create
from tests.integration.test_shared_spending import routes as sdk_routes
from wairu.sessions.coding_handoff import CATEGORY, REVIEW_CATEGORY
from wairu.sessions.handoff_summary import QUERY

routes = sdk_routes


@pytest.mark.parametrize(
    ("routes", "provider", "outcome"),
    [
        ("budgeted", "kimi", "validated"),
        ("unbudgeted", "deepseek", "validated"),
        ("budgeted", "deepseek", "invalid_citations_or_response"),
        ("unbudgeted", "kimi", "context_refused"),
    ],
    indirect=["routes"],
)
def test_model_handoff_keeps_exact_user_text_and_commits_without_the_summarizer(
    routes, monkeypatch, provider, outcome,
):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.kimi_provider import KimiProvider

    from wairu.cli.main import app
    from wairu.repl import session as repl

    if "request_guidance" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires llmcore mandatory request guidance")

    config, calls = routes
    root = config.parent
    base_config = config.read_text()
    model = f"{provider}-fixture"
    parent_provider = "deepseek" if provider == "kimi" else "kimi"
    parent_model = f"{parent_provider}-fixture"
    store = root / "sessions"
    store.mkdir()
    transcript = conversation()
    saved_result = transcript.messages[3]
    middle = len(saved_result.content) // 2
    omitted = "This evidence was omitted from the summary request."
    saved_result.content = saved_result.content[:middle] + omitted + saved_result.content[middle:]
    path = store / "owner.json"
    path.write_text(transcript.model_dump_json())
    turn = _closed_turn(root, transcript.messages, provider=parent_provider, model=parent_model)
    args = ["--config", str(config), "turn", "handoff", turn.id, "--session", "owner", "--keep-recent", "2"]
    adapter_limit = AsyncMock(return_value=800 if outcome == "context_refused" else 8192)
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", adapter_limit)
    monkeypatch.setattr(KimiProvider, "estimate_tokens", AsyncMock(return_value=None))
    baseline = _command(args)
    _command([*args, "--summarize"], error="Set wairu.compaction.summary_route")
    config.write_text(base_config + f'\n[wairu.compaction]\nsummary_route="{provider}:{model}"\n')
    budgeted = outcome in {"invalid_citations_or_response"} or (provider, outcome) == ("kimi", "validated")
    budget = create("0.01") if budgeted else None

    async def reply(payload, message):
        assert not payload.get("tools") and not payload.get("stream")
        query = payload["messages"][-1]["content"]
        assert query == f"{baseline['text']}\n\n{QUERY}"
        assert [m["role"] for m in payload["messages"]] == ["system", "user"]
        assert "Workspace rules." not in payload["messages"][0]["content"]
        assert "larger log payload" in query and "Keep this recent question." not in query
        # A citation into the omitted middle of the tool output must fail.
        assert omitted not in query
        quote = omitted if outcome == "invalid_citations_or_response" else "VERIFIED RESULT"
        message["content"] = json.dumps({"entries": [{
            "kind": "verification", "text": "The saved verifier reported completion.",
            "citations": [{"source": "result", "quote": quote}],
        }]})
        return message

    calls.scripted_reply = reply
    summary = [*args, "--summarize", *(["--budget", budget] if budget else [])]
    proposal = _command(summary)
    assert proposal["summary"]["outcome"] == outcome
    sends = 0 if outcome == "context_refused" else 1
    assert len(calls) == sends
    assert _command(summary) == proposal and len(calls) == sends
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    stream, = turn.journal.streams(turn.workspace, REVIEW_CATEGORY)
    started, proposed = list(turn.journal.replay(turn.workspace, REVIEW_CATEGORY, stream["id"]))
    assert started["kind"] == "summary.started" and proposed["kind"] == "context.proposed"
    assert "Keep the verified behavior." not in json.dumps(started)
    if budget:
        recorded = _command(["budget", "show", budget, "--attempts"])
        attempt, = recorded["attempts"]
        assert attempt["owner"] == f"handoff/{turn.id}" and attempt["state"] == "settled"
    if outcome == "validated":
        assert proposal["summary"]["projection"] == "model"
        assert proposal["summary"]["served"]["instance"] == provider
        assert proposal["estimate"]["handoff_tokens"] < baseline["estimate"]["handoff_tokens"]
        user, citation = map(json.loads, proposal["text"].splitlines()[2:])
        assert user["text"] == transcript.messages[1].content
        assert citation["citations"] == [{"source": "result", "quote": "VERIFIED RESULT"}]
    else:
        assert proposal["summary"]["projection"] == "literal"
        assert proposal["text"] == baseline["text"]

    # Reopen after removing the summary route. The commit and the next
    # interactive turn reuse the staged bytes with no summary dispatch.
    config.write_text(base_config)
    commit = [*args, "--commit", proposal["proposal"]]
    changed = transcript.model_copy(deep=True)
    changed.messages[-2].content += " Updated."
    path.write_text(changed.model_dump_json())
    _command(commit, error="Stale handoff preview")
    path.write_text(transcript.model_dump_json())
    result = _command(commit)
    assert result == {"sequence": 1, **proposal}
    assert _command(commit) == result and len(calls) == sends
    assert len(json.loads(path.read_text())["messages"]) == len(transcript.messages)
    if outcome != "validated":
        return

    class Prompts:
        def __init__(self, **kwargs):
            self.prompts = iter(("Continue from the reviewed evidence.", "/quit"))

        async def prompt_async(self, label):
            return next(self.prompts)

    if budget:
        # This SDK fixture asserts a 25-token cap for all transport calls when
        # budgeted. The next turn is an ordinary interactive call.
        return
    calls.scripted_reply = None
    monkeypatch.setattr(repl, "PromptSession", Prompts)
    continued = CliRunner().invoke(app, [
        "--config", str(config), "run", "--engine", "lite", "--no-tui", "--record-turns",
        "--session", "owner", "--provider", parent_provider, "--model", parent_model,
    ])
    assert continued.exit_code == 0 and "Checked." in continued.output, (continued.output, continued.exception)
    assert len(calls) == sends + 1
    assert calls[-1][1]["model"] == parent_model
    assert any(msg["content"] == proposal["text"] for msg in calls[-1][1]["messages"])
    head = _command(["turn", "list"])[0]
    assert _command(["turn", "show", head["id"]])["history_handoff"]["proposal"] == proposal["proposal"]


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
def test_killed_summary_leaves_guarded_hold_and_never_sends_again(routes, monkeypatch):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager

    if "request_guidance" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires llmcore mandatory request guidance")

    config, calls = routes
    root = config.parent
    with config.open("a") as stream:
        stream.write('\n[wairu.compaction]\nsummary_route="deepseek:deepseek-fixture"\n')
    store = root / "sessions"
    store.mkdir()
    transcript = conversation()
    (store / "owner.json").write_text(transcript.model_dump_json())
    turn = _closed_turn(root, transcript.messages, provider="deepseek", model="deepseek-fixture", recovery=True)
    output, = [record for record in turn.output_records() if record.get("artifact_id")]
    budget = create("0.01")
    base = ["--config", str(config), "turn", "handoff", turn.id, "--session", "owner", "--keep-recent", "2"]
    command = [*base, "--summarize", "--budget", budget]
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))

    context = multiprocessing.get_context("fork")
    reached = context.Event()

    async def stop_inside_transport(payload, message):
        query = payload["messages"][-1]["content"]
        assert output["artifact_id"] not in query and "Recheck the saved calibration output." not in query
        reached.set()
        await asyncio.Event().wait()

    calls.scripted_reply = stop_inside_transport
    process = context.Process(target=_command, args=(command,))
    process.start()
    try:
        assert reached.wait(15), f"summary process never reached the SDK, exit code {process.exitcode}"
        _command(command, error="Another coordinator owns this stream")
        stream, = turn.journal.streams(turn.workspace, REVIEW_CATEGORY)
        [started] = turn.journal.events(turn.workspace, REVIEW_CATEGORY, stream["id"])
        assert started["kind"] == "summary.started"
        assert turn.journal.streams(turn.workspace, CATEGORY) == []
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
    assert process.exitcode == -9
    (turn.output_directory / f"{output['artifact_id']}.bin").unlink()

    async def no_second_send(payload, message):
        pytest.fail("Restarting the preview repeated a guarded request")

    calls.scripted_reply = no_second_send
    recovered = _command(command)
    assert recovered["summary"]["outcome"] == "interrupted"
    assert recovered["recovery_footer"]["task_revision"] == 1 and recovered["recovery_footer"]["output"] == []
    assert recovered["text"] == _command(base)["text"]
    assert recovered == _command(command) and calls == []
    assert _command([*base, "--commit", recovered["proposal"]])["sequence"] == 1
    budget_status = _command(["budget", "show", budget, "--attempts"])
    [attempt] = budget_status["attempts"]
    assert attempt["state"] == "started" and budget_status["held"] == attempt["ceiling"] > 0


@pytest.mark.parametrize("routes", ["unbudgeted"], indirect=True)
@pytest.mark.parametrize("valid", [True, False])
def test_summary_can_shrink_short_messages_when_literal_notes_expand_them(routes, monkeypatch, valid):
    from llmcore.api import LLMCore
    from llmcore.memory.manager import MemoryManager
    from llmcore.models import Message

    if "request_guidance" not in inspect.signature(LLMCore.chat_with_usage).parameters:
        pytest.skip("requires llmcore mandatory request guidance")
    config, calls = routes
    monkeypatch.setattr(MemoryManager, "_get_precise_context_length", AsyncMock(return_value=8192))
    with config.open("a") as stream:
        stream.write('\n[wairu.compaction]\nsummary_route="deepseek:deepseek-fixture"\n')
    root = config.parent
    store = root / "sessions"
    store.mkdir()
    transcript = conversation()
    transcript.messages[2:-2] = [
        Message(id=f"short-{i:02d}-unique", role="assistant", content="Build succeeded.")
        for i in range(40)
    ]
    # Keep chronological storage order after replacing earlier occurrences.
    for message in transcript.messages[2:-2]:
        message.timestamp = transcript.messages[1].timestamp
    (store / "owner.json").write_text(transcript.model_dump_json())
    turn = _closed_turn(root, transcript.messages, provider="deepseek", model="deepseek-fixture")
    base = ["--config", str(config), "turn", "handoff", turn.id, "--session", "owner", "--keep-recent", "2"]
    _command(base, error="would not reduce the local token estimate")

    async def reply(payload, message):
        message["content"] = json.dumps({"entries": [{
            "kind": "verification", "text": "The conversation reports a successful build.",
            "citations": [{"source": "short-39-unique", "quote": "Build succeeded." if valid else "Tests passed."}],
        }]})
        return message

    calls.scripted_reply = reply
    reviewed = _command([*base, "--summarize"])
    assert _command([*base, "--summarize"]) == reviewed and len(calls) == 1
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    if valid:
        assert reviewed["summary"]["projection"] == "model"
        assert reviewed["estimate"]["handoff_tokens"] < reviewed["estimate"]["source_tokens"]
        assert _command([*base, "--commit", reviewed["proposal"]])["text"] == reviewed["text"]
    else:
        assert reviewed["proposal"] is None and reviewed["summary"]["projection"] is None
        assert reviewed["summary"]["outcome"] == "invalid_citations_or_response"
        assert "text" not in reviewed
