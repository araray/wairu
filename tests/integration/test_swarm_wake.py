"""Cold activation preserves its first provider input across real process death."""

import asyncio
import json
import multiprocessing
import os

import pytest
from typer.testing import CliRunner

from tests.integration.test_shared_spending import (
    DEEP,
    KIMI,
    _create_llmcore,
    cli,
    create,
    make_guarded_swarm,
    routes,  # noqa: F401 - fixture dependency
)
from tests.integration.test_shared_spending import (
    pinned_routes as _pinned_routes,
)
from tests.integration.test_swarm_continuation_recovery import open_swarm
from tests.integration.test_swarm_steering import require_steering
from wairu.cli.main import app
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_wake import read_wake, request_wake

pinned_routes = _pinned_routes

FIRST = "Inspect the queued change"
SECOND = "Retain the verified reading"


def wake_host(root, request, phase, reached):
    os.chdir(root)

    async def run():
        async def generate(*, context, tools=None, **kwargs):
            text = context[-1].content
            assert FIRST in text and text.endswith(SECOND)
            wire = {
                "messages": [m.model_dump(mode="json", include={"role", "content", "tool_calls", "tool_call_id"})
                             for m in context],
                "tools": [tool.name for tool in tools or []],
            }
            with (root / "cold-sends").open("a") as out:
                out.write(json.dumps(wire) + "\n")
            assert phase == "during-provider"
            reached.set()
            await asyncio.Event().wait()

        client, swarm = await open_swarm(root, generate_override=generate)
        swarm.journal = default_journal()

        async def pause(*args, **kwargs):
            reached.set()
            await asyncio.Event().wait()

        try:
            if phase == "before-admission":
                swarm._continuations = pause
            elif phase == "after-admission":
                swarm._launch = pause
            if phase == "during-provider":
                wake = read_wake(swarm.journal, str(root), "parent", request)
                await swarm.resume(wake["destination"], members=[1])
            else:
                await swarm.accept_wake(request)
        finally:
            await client.close()

    asyncio.run(run())


async def test_wake_offline_creator_coalesces_two_messages_and_recovers_first_request(tmp_path, monkeypatch):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "evidence.txt").write_text("Immutable source evidence\n")
    workspace, journal = str(tmp_path), default_journal()
    complete = {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    async def original_response(*, context, **kwargs):
        if context[-1].content == "Task: Review beta":
            return {"content": "", "model": "review", "message": {"content": "", "tool_calls": [{
                "id": "initial-evidence", "type": "function", "function": {
                    "name": "read_file_lines", "arguments": json.dumps({
                        "path": str(tmp_path / "evidence.txt"), "limit": 1,
                    }),
                },
            }]}}
        return complete

    client, creator = await open_swarm(tmp_path, generate_override=original_response)
    creator.journal = journal
    try:
        source = await creator.run("first review", "Review {{item}}", ["alpha", "beta"])
        assert source["ok"], source
    finally:
        await client.close()

    worker = source["members"][1]["agent_id"]

    def cli(*args, error=None):
        result = CliRunner().invoke(app, ["swarm", *args])
        if error:
            assert result.exit_code == 2 and error in result.output, result.output
            return None
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    address = cli("address", worker, "--parent", "parent")
    assert not address["accepts_messages"] and address["can_wake"]
    generation = str(address["wake_generation"])
    args = ("--target", address["target"], "--generation", generation, "--parent", "parent")
    cli("wake-worker", worker, FIRST, *args, "--parent", "other", error="Unknown worker")
    cli("wake-worker", worker, FIRST, *args, "--generation", "2", error="Stale wake generation")
    first = cli("wake-worker", worker, FIRST, *args, "--message-id", "first")
    second = cli("wake-worker", worker, SECOND, *args, "--message-id", "second")
    assert first == cli("wake-worker", worker, FIRST, *args, "--message-id", "first")
    assert first["sequence"] < second["sequence"]
    assert [r["id"] for r in cli("wakes", "--parent", "parent")] == [second["id"], first["id"]]
    assert not (tmp_path / "cold-sends").exists()

    context = multiprocessing.get_context("spawn")

    async def kill_at(phase):
        entered = context.Event()
        child = context.Process(target=wake_host, args=(tmp_path, first["id"], phase, entered))
        child.start()
        try:
            async with asyncio.timeout(25):
                while not entered.is_set():
                    assert child.is_alive(), child.exitcode
                    await asyncio.sleep(0.025)
        finally:
            if child.is_alive():
                child.kill()
            child.join(10)

    await kill_at("before-admission")
    assert read_wake(journal, workspace, "parent", first["id"])["state"] == "queued"
    assert len(journal.streams(workspace, "swarm")) == 1
    await kill_at("after-admission")
    admitted = read_wake(journal, workspace, "parent", first["id"])
    destination = admitted["destination"]
    assert admitted["state"] == "admitted" and admitted["delivery"] == "queued"
    assert read_wake(journal, workspace, "parent", second["id"])["destination"] == destination
    assert not (tmp_path / "cold-sends").exists()

    await kill_at("during-provider")
    assert all(read_wake(journal, workspace, "parent", wake["id"])["delivery"] == "unconfirmed"
               for wake in (first, second))
    [frozen] = [json.loads(line) for line in (tmp_path / "cold-sends").read_text().splitlines()]
    text = frozen["messages"][-1]["content"]
    assert text.count(FIRST) == text.count(SECOND) == 1 and text.index(FIRST) < text.index(SECOND)
    paired = next(i for i, message in enumerate(frozen["messages"]) if message.get("tool_call_id"))
    assert frozen["messages"][paired - 1]["tool_calls"][0]["id"] == "initial-evidence"
    assert "Immutable source evidence" in frozen["messages"][paired]["content"]

    async def recovered_response(*, context, tools=None, **kwargs):
        assert frozen == {
            "messages": [m.model_dump(mode="json", include={"role", "content", "tool_calls", "tool_call_id"})
                         for m in context],
            "tools": [tool.name for tool in tools or []],
        }
        return complete

    client, recovered = await open_swarm(tmp_path, generate_override=recovered_response)
    recovered.journal = journal
    try:
        assert (await recovered.accept_wake(second["id"]))["wake"]["destination"] == destination
        refused = await recovered.resume(destination, members=[1])
        assert not refused["ok"] and "Ineligible" in refused["error"]
        result = await recovered.resume(destination, members=[1], retry_unknown=True)
        assert result["ok"], result
        for wake in (first, second):
            settled = cli("wake-status", wake["id"], "--parent", "parent")
            assert settled["delivery"] == "delivered"
            assert settled["attempts"] == [
                {"generation": 2, "state": "unconfirmed"}, {"generation": 3, "state": "delivered"},
            ]
        assert len(journal.streams(workspace, "swarm")) == 2
        original = read_swarm(journal, workspace, source["batch_id"])
        assert original["members"][0]["state"] == "completed"
        assert original["members"][1]["continued_as"] == f"{destination}/1"
    finally:
        await client.close()


async def test_wake_requires_a_host_that_can_deliver_the_saved_input(tmp_path, monkeypatch):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace, journal = str(tmp_path), default_journal()
    sends = []

    async def scripted_review(*, context, **kwargs):
        sends.append(context[-1].content)
        return {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    client, swarm = await open_swarm(tmp_path, generate_override=scripted_review)
    swarm.journal = journal
    try:
        source = await swarm.run("first review", "Review {{item}}", ["alpha", "beta"])
        assert source["ok"], source
        worker = source["members"][0]["agent_id"]
        wake = request_wake(journal, workspace, "parent", worker, worker, 1, "first", FIRST)
        with monkeypatch.context() as older:
            older.setattr(swarm.plugin, "supports_steering", lambda: False)
            with pytest.raises(ValueError, match="Worker wakes require native steering"):
                swarm.set_enabled(True, accept_worker_wakes=True)
            refused = await swarm.accept_wake(wake["id"])
            assert not refused["ok"] and "Worker wakes require native steering" in refused["error"]
            assert refused["wake"]["state"] == "blocked"
            assert len(sends) == 2
            assert len(journal.streams(workspace, "swarm")) == 1
        activated = await swarm.accept_wake(wake["id"])
        assert activated["ok"] and activated["wake"]["delivery"] == "delivered"
        assert len(sends) == 3 and FIRST in sends[-1]
    finally:
        await client.close()


@pytest.mark.parametrize("guarded", [False, True], ids=["buffered", "guarded"])
async def test_wake_blocks_changed_history_and_preserves_budget_denial(pinned_routes, guarded):
    from llmcore.api import LLMCore
    from llmcore.routing.reservations import SpendQuote

    from wairu.sessions.spending import BudgetLedger

    config, calls = pinned_routes
    if guarded and not getattr(LLMCore, "supports_saved_stream_tool_results", False):
        pytest.skip("requires saved guarded tool-result observations")
    calls.stream_workers = guarded
    workspace, parent, journal = str(config.parent), "owner", default_journal()
    budget = create("0.000016450")
    ledger = BudgetLedger(journal, workspace)
    client = await _create_llmcore(config, "kimi", "kimi-fixture")
    try:
        swarm = await make_guarded_swarm(config, client, journal, budget, parent, "kimi")
        swarm.dispatcher.coding_loop = True
        swarm.set_enabled(True, budget_id=budget, routes=[KIMI], guarded_streams=guarded)
        result = await swarm.run("source review", "Check {{item}}", ["alpha", "beta"], model=KIMI)
        assert result["ok"] and len(calls) == 2
        source = result["members"][0]
        worker = source["agent_id"]
        posted = request_wake(journal, workspace, parent, worker, worker, 1, "guarded", FIRST)

        saved = await client.get_session(source["session_id"])
        await client.delete_messages(saved.id, [saved.messages[-1].id])
        changed = await swarm.accept_wake(posted["id"])
        assert not changed["ok"] and changed["wake"]["state"] == "blocked"
        assert changed["wake"]["destination"] is None and len(calls) == 2
        assert "conversation" in changed["error"] or "history" in changed["error"]
        await client._session_manager.save_session(saved)

        ledger.reserve(
            budget, "other", "reserved", SpendQuote("fixture", "model", "rev", 8192, 25, 1, 1),
            dispatch=True,
        )
        denied = await swarm.accept_wake(posted["id"])
        assert not denied["ok"] and denied["wake"]["delivery"] == "budget_denied"
        assert denied["wake"]["attempts"] == [{"generation": 1, "state": "budget_denied"}]
        assert len(calls) == 2
        ledger.finish(budget, "other", "reserved",
                      usage={"prompt_tokens": 0, "completion_tokens": 0}, model="model")
        recovered = await swarm.resume(denied["wake"]["destination"], members=[1])
        assert recovered["ok"], recovered
        assert len(calls) == 3 and FIRST in calls[-1][1]["messages"][-1]["content"]
        delivery = read_wake(journal, workspace, parent, posted["id"])
        assert delivery["attempts"] == [
            {"generation": 1, "state": "budget_denied"}, {"generation": 2, "state": "delivered"},
        ]
        assert ledger.status(budget)["held"] == 0
    finally:
        await client.close()


@pytest.mark.parametrize("retain", [True, False], ids=["default", "opt-out"])
async def test_guarded_wake_retains_opening_instructions_in_worker_followup(pinned_routes, monkeypatch, retain):
    from llmcore.memory.manager import MemoryManager

    config, calls = pinned_routes
    workspace, parent, journal = str(config.parent), "owner", default_journal()
    evidence = "The release manifest identifies revision cobalt."
    (config.parent / "evidence.txt").write_text(evidence + "\n")
    if not retain:
        with config.open("a") as stream:
            stream.write("\n[wairu.protocol]\nretain_delivered_worker_steering=false\n")
    calls.stream_workers = True
    calls.usage_override = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}

    def worker_wires():
        return [body["messages"] for _, body in calls if body["model"] == "kimi-fixture"]

    def mandatory(messages):
        return "\n".join([m["content"] for m in messages if m["role"] == "system"] + [messages[-1]["content"]])

    prepare = MemoryManager.prepare_context
    trimmed = set()

    async def omit_optional_wake(manager, session, *args, **kwargs):
        if len(worker_wires()) >= 2:
            omitted = {message.id: False for message in session.messages if message.role == "user"
                       and (FIRST in message.content or SECOND in message.content)}
            trimmed.update(omitted)
            kwargs["message_inclusion_map"] = {**(kwargs.get("message_inclusion_map") or {}), **omitted}
        return await prepare(manager, session, *args, **kwargs)

    monkeypatch.setattr(MemoryManager, "prepare_context", omit_optional_wake)

    async def respond(payload, _default):
        if payload["model"] == "kimi-fixture" and len(worker_wires()) == 2:
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "wake-source", "type": "function", "function": {
                    "name": "read_file_lines", "arguments": '{"path":"evidence.txt"}',
                },
            }]}
        return {"role": "assistant", "content": "Reviewed. GOAL_COMPLETE"}

    calls.scripted_reply = respond
    budget = create("0.001")
    client = await _create_llmcore(config, "kimi", "kimi-fixture")
    try:
        swarm = await make_guarded_swarm(config, client, journal, budget, parent, "kimi")
        swarm.dispatcher.coding_loop = True
        swarm.set_enabled(True, budget_id=budget, routes=[KIMI, DEEP], guarded_streams=True)
        original = await swarm.run("source review", "Check {{item}}", ["alpha", "beta"], member_models=[KIMI, DEEP])
        assert original["ok"], original
        worker = original["members"][0]["agent_id"]
        posted = [request_wake(journal, workspace, parent, worker, worker, 1, label, instruction)
                  for label, instruction in (("first", FIRST), ("second", SECOND))]
        woke = await swarm.accept_wake(posted[0]["id"])
        assert woke["ok"], woke
        assert all(read_wake(journal, workspace, parent, request["id"])["delivery"] == "delivered"
                   for request in posted)
        assert len(worker_wires()) == 3 and trimmed
        for opening in worker_wires()[1:]:
            assert mandatory(opening).count(FIRST) == mandatory(opening).count(SECOND) == 1
        assert any(row["role"] == "tool" and evidence in row["content"] for row in worker_wires()[-1])

        followup = "Verify the earlier reading against the next revision."
        continued = await swarm.run(
            "follow-up", "Check {{item}}", ["unrelated fresh review"], member_models=[DEEP],
            resume_agent_ids={worker: followup},
        )
        assert continued["ok"], continued
        assert continued["members"][0]["agent_id"] == worker
        assert len(worker_wires()) == 4 and trimmed
        wire = worker_wires()[-1]
        optional = "\n".join(row["content"] or "" for row in wire[:-1] if row["role"] != "system")
        assert FIRST not in optional and SECOND not in optional
        guidance = mandatory(wire)
        assert followup in guidance
        assert guidance.count(FIRST) == guidance.count(SECOND) == int(retain)
        if retain:
            assert guidance.index(FIRST) < guidance.index(SECOND) < guidance.index(followup)
        fresh = [body for _, body in calls if body["model"] == "deepseek-fixture"]
        assert len(fresh) == 2 and "unrelated fresh review" in json.dumps(fresh[-1])
        assert FIRST not in json.dumps(fresh[-1]) and SECOND not in json.dumps(fresh[-1])
        timeline = cli(["swarm", "timeline", continued["batch_id"], "--member", "1"])
        assert [row["inherited_operator_instruction_count"] for row in timeline["worker_events"]
                if "inherited_operator_instruction_count" in row] == ([2] if retain else [])
        assert FIRST not in json.dumps(timeline) and SECOND not in json.dumps(timeline)
    finally:
        await client.close()


async def test_wake_leaves_an_active_sibling_in_the_original_batch(tmp_path, monkeypatch):
    require_steering()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    sibling, release = asyncio.Event(), asyncio.Event()
    workspace, journal = str(tmp_path), default_journal()
    complete = {"content": "Reviewed. GOAL_COMPLETE", "model": "review"}

    async def original(*, context, **kwargs):
        if context[-1].content == "Task: Review beta":
            sibling.set()
            await release.wait()
        return complete

    async def activated(*, context, **kwargs):
        assert any(message.content == "Task: Review alpha" for message in context)
        assert all(message.content != "Task: Review beta" for message in context)
        assert context[-1].content.endswith(FIRST)
        return complete

    first_client, first_host = await open_swarm(tmp_path, generate_override=original)
    second_client, second_host = await open_swarm(tmp_path, generate_override=activated)
    first_host.journal = second_host.journal = journal
    task = asyncio.create_task(first_host.run("source", "Review {{item}}", ["alpha", "beta"]))
    try:
        await asyncio.wait_for(sibling.wait(), 10)
        [batch] = journal.streams(workspace, "swarm")
        origin = read_swarm(journal, workspace, batch["id"])
        first, second = origin["members"]
        assert first["state"] == "completed" and second["state"] == "started"
        worker = first["agent_id"]
        request = request_wake(journal, workspace, "parent", worker, worker, 1, "parallel", FIRST)
        accepted = await second_host.accept_wake(request["id"])
        assert accepted["ok"] and accepted["wake"]["delivery"] == "delivered"
        source = read_swarm(journal, workspace, batch["id"])
        assert source["members"][1]["state"] == "started" and not task.done()
        release.set()
        assert (await asyncio.wait_for(task, 10))["ok"]
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await second_client.close()
        await first_client.close()
