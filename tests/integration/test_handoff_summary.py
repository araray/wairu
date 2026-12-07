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
from wairu.sessions.coding_handoff import CATEGORY, REVIEW_CATEGORY, REVIEW_READY
from wairu.sessions.handoff_summary import QUERY
from wairu.sessions.journal import JournalWriter, contract_digest
from wairu.sessions.swarm_scheduling import RouteScheduler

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
    focus = "Preserve the verifier's café migration check." if (provider, outcome) == ("deepseek", "validated") else None
    requested_focus = focus
    scheduler = RouteScheduler(turn.journal, turn.workspace)
    shares_capacity = outcome == "validated"
    if shares_capacity and provider == "kimi":
        scheduler.set_capacity("team", 1, ["kimi", "kimi-secondary"])
    elif shares_capacity:
        scheduler.set_route_limit(provider, model, 1)

    async def reply(payload, message):
        if shares_capacity:
            [slot] = [slot for review in turn.journal.streams(turn.workspace, REVIEW_CATEGORY)
                      for slot in scheduler.snapshot(review["id"], 1) if slot["active"]]
            assert (slot["provider"], slot["model"], slot["active"]) == (provider, model, 1)
        assert not payload.get("tools") and not payload.get("stream")
        query = payload["messages"][-1]["content"]
        plain = f"{baseline['text']}\n\n{QUERY}"
        if requested_focus:
            assert query.startswith(plain + "\n") and json.loads(query.splitlines()[-1]) == {"focus": requested_focus}
        else:
            assert query == plain
        assert [m["role"] for m in payload["messages"]] == ["system", "user"]
        assert "Workspace rules." not in payload["messages"][0]["content"]
        assert "larger log payload" in query and "Keep this recent question." not in query
        # A citation into the omitted middle of the tool output must fail.
        assert omitted not in query
        quote = omitted if outcome == "invalid_citations_or_response" else "VERIFIED RESULT"
        if focus != requested_focus:
            quote = requested_focus  # User focus is an instruction, not source evidence.
        message["content"] = json.dumps({"entries": [{
            "kind": "verification", "text": "The saved verifier reported completion.",
            "citations": [{"source": "result", "quote": quote}],
        }]})
        return message

    calls.scripted_reply = reply
    summary = [*args, *(["--focus", focus] if focus else ["--summarize"]), *(["--budget", budget] if budget else [])]
    proposal = _command(summary)
    assert proposal["summary"]["outcome"] == outcome
    sends = 0 if outcome == "context_refused" else 1
    assert len(calls) == sends
    assert _command(summary) == proposal and len(calls) == sends
    assert turn.journal.streams(turn.workspace, CATEGORY) == []
    stream, = turn.journal.streams(turn.workspace, REVIEW_CATEGORY)
    started, finished, proposed = list(turn.journal.replay(turn.workspace, REVIEW_CATEGORY, stream["id"]))
    assert [e["kind"] for e in (started, finished, proposed)] == [
        "summary.started", "summary.finished", REVIEW_READY,
    ]
    assert finished["body"]["outcome"] == outcome
    if shares_capacity:
        [slot] = scheduler.snapshot(stream["id"], 1)
        assert (slot["provider"], slot["model"], slot["requests"], slot["active"]) == (provider, model, 1, 0)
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

    if focus:
        receipt = started["body"]["request"]
        assert receipt["focus_sha256"] == contract_digest({"focus": focus})
        assert receipt == proposal["summary"]["request"]
        assert receipt["input_bytes"] > len(baseline["text"].encode())
        assert focus not in json.dumps(started, ensure_ascii=False) and focus not in proposal["text"]
        requested_focus = "An alternate focus requests the failed check."
        alternate = _command([*args, "--focus", requested_focus])
        assert alternate["proposal"] != proposal["proposal"]
        assert alternate["summary"]["outcome"] == "invalid_citations_or_response"
        assert alternate["summary"]["projection"] == "literal" and alternate["text"] == baseline["text"]
        sends += 1
        assert len(calls) == sends and _command(summary) == proposal
        assert len(calls) == sends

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
            self.prompts = iter(("/compact audit 1", "Continue from the reviewed evidence.", "/quit"))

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
    assert "Message #3 · assistant · Omitted text" in continued.output
    assert "Message #4 · tool · Cited by summary · 1 summary entry" in continued.output
    assert "VERIFIED RESULT" not in continued.output
    assert len(calls) == sends + 1
    assert calls[-1][1]["model"] == parent_model
    assert any(msg["content"] == proposal["text"] for msg in calls[-1][1]["messages"])
    head = _command(["turn", "list"])[0]
    assert _command(["turn", "show", head["id"]])["history_handoff"]["proposal"] == proposal["proposal"]


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires POSIX process kill")
@pytest.mark.parametrize("cut", ["queued", "transport", "before_proposal"])
def test_killed_summary_recovers_without_another_send(routes, monkeypatch, cut):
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
    scheduler = RouteScheduler(turn.journal, turn.workspace)
    scheduler.set_capacity("team", 1, ["deepseek", "review-alias"])
    peer = JournalWriter(turn.journal, turn.workspace, "peer", "swarm")

    async def reply(payload, message):
        query = payload["messages"][-1]["content"]
        assert output["artifact_id"] not in query and "Recheck the saved calibration output." not in query
        if cut == "transport":
            reached.set()
            await asyncio.Event().wait()
        assert cut == "before_proposal"
        message["content"] = json.dumps({"entries": [{
            "kind": "verification", "text": "The earlier verifier reported a result.",
            "citations": [{"source": "result", "quote": "VERIFIED RESULT"}],
        }]})
        return message

    calls.scripted_reply = reply
    if cut == "queued":
        poll = RouteScheduler.poll

        def observe_queue(self, token, owner, provider, model):
            delay = poll(self, token, owner, provider, model)
            if delay and delay > 0:
                reached.set()
            return delay

        monkeypatch.setattr(RouteScheduler, "poll", observe_queue)
    elif cut == "before_proposal":
        record = JournalWriter.record

        async def stop_before_proposal(self, command, kind, body, **kwargs):
            if kind == REVIEW_READY and multiprocessing.parent_process() is not None:
                (root / "proposal-before-kill").write_text(body["text"])
                reached.set()
                await asyncio.Event().wait()
            return await record(self, command, kind, body, **kwargs)

        monkeypatch.setattr(JournalWriter, "record", stop_before_proposal)

    process = context.Process(target=_command, args=(command,))
    with peer.claim():
        if cut == "queued":
            scheduler.start_generation(peer.id, 1)
            holder = scheduler.bind(peer.id, 1, 1, float("inf"))
            assert scheduler.poll("occupied", holder, "review-alias", "other-model") == 0
        process.start()
        try:
            assert reached.wait(15), f"summary process never reached {cut}, exit code {process.exitcode}"
            _command(command, error="Another coordinator owns this stream")
            stream, = turn.journal.streams(turn.workspace, REVIEW_CATEGORY)
            events = turn.journal.events(turn.workspace, REVIEW_CATEGORY, stream["id"])
            expected_events = ["summary.started"]
            if cut == "before_proposal":
                expected_events.append("summary.finished")
            assert [e["kind"] for e in events] == expected_events
            assert turn.journal.streams(turn.workspace, CATEGORY) == []
            with turn.journal.transaction() as db:
                [slot] = db.execute("SELECT state FROM swarm_slots WHERE batch=?", (stream["id"],))
                assert slot["state"] == {"queued": "queued", "transport": "active", "before_proposal": "completed"}[cut]
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
        if cut == "queued":
            scheduler.finish("occupied", "completed")
            assert scheduler.remove_capacity("team")
    assert process.exitcode == -9
    (turn.output_directory / f"{output['artifact_id']}.bin").unlink()

    async def no_second_send(payload, message):
        pytest.fail("Restarting the preview repeated a guarded request")

    calls.scripted_reply = no_second_send
    recovered = _command(command)
    finished = cut == "before_proposal"
    assert recovered["summary"]["outcome"] == ("validated" if finished else "interrupted")
    with turn.journal.transaction() as db:
        [slot] = db.execute("SELECT state FROM swarm_slots WHERE batch=?", (stream["id"],))
        assert slot["state"] == ("completed" if finished else "abandoned")
    assert recovered["recovery_footer"]["task_revision"] == 1 and recovered["recovery_footer"]["output"] == []
    if finished:
        assert recovered["summary"]["projection"] == "model"
        assert recovered["summary"]["entries"] == events[-1]["body"]["entries"]
        assert "The earlier verifier reported a result." in recovered["text"]
        assert output["artifact_id"] not in recovered["text"]
        before = (root / "proposal-before-kill").read_text()
        assert before.split("\n\nContext recovery snapshot.")[0] == recovered["text"].split(
            "\n\nContext recovery snapshot."
        )[0]
    else:
        assert recovered["text"] == _command(base)["text"]
    assert recovered == _command(command) and calls == []
    assert _command([*base, "--commit", recovered["proposal"]])["sequence"] == 1
    budget_status = _command(["budget", "show", budget, "--attempts"])
    if cut == "queued":
        assert budget_status["attempts"] == [] and budget_status["held"] == 0
    elif finished:
        [attempt] = budget_status["attempts"]
        assert attempt["state"] == "settled" and budget_status["held"] == 0
        assert budget_status["settled"] == attempt["settled"] > 0
    else:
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
