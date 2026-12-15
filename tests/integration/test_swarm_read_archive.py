"""Continue a settled Swarm review with verified source pages after an edit."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from tests.integration.test_shared_spending import (
    DEEP,
    KIMI,
    _create_llmcore,
    cli,
    create,
    make_guarded_swarm,
    routes,  # noqa: F401 - fixture for pinned_routes
)
from tests.integration.test_shared_spending import pinned_routes as _pinned_routes
from wairu.plugins.text_edits import file_revision
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_reads import read_receipts
from wairu.sessions.swarm_streams import RecordedWorkerTurn

pinned_routes = _pinned_routes


async def test_worker_recalls_confirmed_source_in_an_approved_continuation(pinned_routes):
    config, calls = pinned_routes
    workspace, parent, journal = str(config.parent), "review-owner", default_journal()
    original = "Original release floor is 42."
    revised = "Current release floor is 99."
    release = config.parent / "release.txt"
    release.write_text("background information for release preparation\n" * 45 + original + "\n"
                       + "later release checklist details\n" * 45)
    old_revision = file_revision(release)
    outside = config.parent.parent / "outside-release.txt"
    outside.write_text("Outside the reviewer's scope.\n")
    other = config.parent / "sibling.txt"
    other.write_text("Independent review marker.\n")
    budget = create("0.001")
    calls.stream_workers = True
    policy = {"auto": "literal", "keep_recent": 1, "opening_threshold_bytes": 1200, "recall_source_reads": True}
    owner_read, other_read = None, None

    async def coordinator(client):
        swarm = await make_guarded_swarm(config, client, journal, budget, parent, "kimi", worker_compaction_config=policy)
        swarm.dispatcher.coding_loop = True
        swarm.set_enabled(True, budget_id=budget, routes=[KIMI, DEEP], guarded_streams=True)
        return swarm

    def native(call_id, name, **arguments):
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}

    def saved_feedback(messages, call_id):
        return next((row["content"] for row in messages if row.get("tool_call_id") == call_id), None)

    async def respond(payload, default):
        messages = payload["messages"]
        tools = {tool["function"]["name"] for tool in payload.get("tools", ())}
        review = payload["model"] == "kimi-fixture"
        if owner_read is None:
            if saved_feedback(messages, "initial-read") is None:
                return native("initial-read", "read_file_lines", path="release.txt" if review else "sibling.txt", limit=100)
            return default
        if not review:
            assert "read_worker_history" not in tools
            assert original not in json.dumps(messages)
            return default
        if current := saved_feedback(messages, "current"):
            assert revised in current and file_revision(release) in current and old_revision not in current
            return {"role": "assistant", "content": "The recorded floor was 42. The current floor is 99. GOAL_COMPLETE"}
        if page := saved_feedback(messages, "historical"):
            assert original in page and revised not in page and old_revision in page
            assert json.loads(page)["lines"][0] == f"46|{original}"
            return native("current", "read_file_lines", path="release.txt", limit=1)
        if withdrawn := saved_feedback(messages, "withdrawn"):
            assert "failed while executing" in withdrawn and "Outside the reviewer" not in withdrawn
            release.unlink()
            release.write_text(revised + "\n")
            return native("historical", "read_worker_history", receipt=owner_read, line=46, limit=80)
        if foreign := saved_feedback(messages, "foreign"):
            assert "failed while executing" in foreign and "Independent review marker" not in foreign
            release.unlink()
            release.symlink_to(outside)
            return native("withdrawn", "read_worker_history", receipt=owner_read)
        if listing := saved_feedback(messages, "archive-list"):
            [saved] = json.loads(listing)["reads"]
            assert (saved["receipt"], saved["path"], saved["revision"]) == (owner_read, "release.txt", old_revision)
            return native("foreign", "read_worker_history", receipt=other_read)
        assert "read_worker_history" in tools
        assert saved_feedback(messages, "initial-read") is None
        assert any("Handoff from settled conversation history" in (row["content"] or "") for row in messages)
        return native("archive-list", "read_worker_history")

    calls.scripted_reply = respond
    client = await _create_llmcore(config, "kimi", "kimi-fixture")
    try:
        swarm = await coordinator(client)
        result = await swarm.run("source review", "Check {{item}}", ["release", "sibling"], member_models=[KIMI, DEEP])
        assert result["ok"], result
        worker = result["members"][0]["agent_id"]
        reads = read_receipts(journal, workspace, result["batch_id"])
        assert {row["source"] for row in reads} == {"release.txt", "sibling.txt"}
        assert all(row["confirmation"] for row in reads)
        owner_read, other_read = [next(row["sequence"] for row in reads if row["member"] == member) for member in (1, 2)]
    finally:
        await client.close()

    release.write_text(revised + "\n")
    client = await _create_llmcore(config, "kimi", "kimi-fixture")
    try:
        swarm = await coordinator(client)
        continued = await swarm.run(
            "follow-up", "Check {{item}}", ["new independent question"], member_models=[DEEP],
            resume_agent_ids={worker: "Compare the original verified release floor with the current file."},
        )
        assert continued["ok"], continued
        assert continued["members"][0]["agent_id"] == worker
        assert "recorded floor was 42" in continued["members"][0]["summary"]
        assert len(calls) == 11
    finally:
        await client.close()


@pytest.mark.parametrize("changed", [False, True], ids=["same-revision", "changed-revision"])
async def test_guarded_read_round_is_saved_before_the_next_send(pinned_routes, monkeypatch, changed):
    config, calls = pinned_routes
    journal, parent = default_journal(), "read-owner"
    calls.stream_workers = True
    paths = ("one.txt", "two.txt")
    for path in paths:
        (config.parent / path).write_text(f"Original {path}\n")

    async def respond(wire, default):
        if wire["model"] != "kimi-fixture":
            return default
        results = [message for message in wire["messages"] if message["role"] == "tool"]
        if results:
            assert [json.loads(row["content"])["lines"] for row in results] == [[f"1|Original {name}"] for name in paths]
            return default
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": path, "type": "function", "function": {"name": "read_file_lines", "arguments": json.dumps({"path": path})}}
            for path in paths
        ]}

    calls.scripted_reply = respond
    budget = create("0.001")
    client = await _create_llmcore(config, "kimi", "kimi-fixture")
    feedback_saved = asyncio.Event()
    add = RecordedWorkerTurn.add

    async def cut_after_reads(self, kind, key, **body):
        await add(self, kind, key, **body)
        if kind == "tool.result" and self.worker.member == 1 and len(self.results) == 2:
            feedback_saved.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(RecordedWorkerTurn, "add", cut_after_reads)
    try:
        swarm = await make_guarded_swarm(config, client, journal, budget, parent, "kimi", 2)
        swarm.dispatcher.coding_loop = True
        swarm.set_enabled(True, budget_id=budget, routes=[KIMI, DEEP], guarded_streams=True)
        task = asyncio.create_task(swarm.run("source review", "Inspect {{item}}", ["both files", "another item"],
                                             member_models=[KIMI, DEEP]))
        try:
            await asyncio.wait_for(feedback_saved.wait(), timeout=15)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        [batch] = journal.streams(str(config.parent), "swarm")
        status = cli(["swarm", "status", batch["id"]])
        assert status["members"][0]["dispatch_state"] == "saved_read_feedback"
        recovery = cli(["swarm", "recovery", batch["id"], "--member", "1"])
        assert recovery["workers"][0]["retry_unknown"] is False
        sends = len([wire for _, wire in calls if wire["model"] == "kimi-fixture"])
        assert sends == 1
        if changed:
            (config.parent / paths[1]).write_text("Replacement after the read round\n")
        monkeypatch.setattr(RecordedWorkerTurn, "add", add)
        resumed = await swarm.resume(batch["id"], members=[1], generation=1)
        member = resumed["members"][0]
        assert member["ok"] is not changed
        if changed:
            assert "worker_source_changed" in member["error"]
        assert len([wire for _, wire in calls if wire["model"] == "kimi-fixture"]) == sends + int(not changed)
    finally:
        await client.close()


@pytest.mark.parametrize("guarded", [False, True], ids=["buffered", "guarded"])
def test_worker_recalls_an_original_range_in_its_mounted_worktree(tmp_path, guarded):
    from benchmarks import replacement
    from tests.integration.test_operator_swarm import DirectReviews

    workspace = tmp_path / "workspace"
    checkout = tmp_path / "mounted"
    workspace.mkdir()
    source = workspace / "engine.txt"
    source.write_text("engine preamble\n" * 54 + "The original second range.\n")
    revision = file_revision(source)
    replacement.git(workspace, "init", "-b", "fixture-base")
    replacement.git(workspace, "add", ".")
    replacement.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-m", "Seed numbered fixture")

    class Review(DirectReviews):
        following = False

        def answer(self, body):
            messages = body["messages"]
            assert body["stream"] is guarded
            if not self.following:
                if delivered := replacement.native_feedback(messages, "ranges"):
                    assert json.loads(delivered[-1][1])["results"][1]["lines"] == ["55|The original second range."]
                    return "Recorded the evidence. GOAL_COMPLETE"
                return "ranges", "read_file_ranges", {"ranges": [{"path": "engine.txt", "limit": 52},
                                                                   {"path": "engine.txt", "offset": 55, "limit": 1}]}
            if delivered := replacement.native_feedback(messages, "reopen"):
                page = json.loads(delivered[-1][1])
                assert page["data"] == "55|The original second range.\n"
                assert page["revision"] == revision and page["batch_index"] == 2
                return "Reopened the second range from the original worker. GOAL_COMPLETE"
            if archived := replacement.native_feedback(messages, "archive"):
                reads = json.loads(archived[-1][1])["reads"]
                assert sorted(row["batch_index"] for row in reads) == [1, 2]
                second = next(row for row in reads if row["batch_index"] == 2)
                return "reopen", "read_worker_history", {"receipt": second["receipt"], "byte_offset": 0}
            assert not replacement.native_feedback(messages, "ranges")
            return "archive", "read_worker_history", {"path": "engine.txt"}

    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        with profile.open("a") as out:
            out.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\nbatch_reads=true\n'
                      '[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\n'
                      'opening_threshold_bytes=900\nrecall_source_reads=true\n')
        entry = Path(sys.executable).with_name("wairu")

        def cli(*arguments):
            code, expired, out, err = replacement.invoke(entry, [*flags[:2], *arguments], env, workspace, 70)
            assert code == 0 and not expired and not script.failures, (out.decode(), err.decode(), script.failures)
            return json.loads(out)

        registered = cli("worktree", "create", str(checkout), "--target", "fixture-base", "--owns", "engine.txt")
        spending = []
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
            spending = ["--budget", budget]
        batch = cli("swarm", "run", "--task", "Read the two engine ranges.", "--require-complete",
                    "--worktree", "1=" + registered["assignment"], "--model", f"deepseek:{replacement.MODEL}", *spending)
        [member] = batch["members"]
        assert member["file_reads"] == {"confirmed": 2, "unconfirmed": 0}
        script.following = True
        cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add
async def stop_after_reopen(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'tool.result' and body['result']['call_id'] == 'reopen' and body['result']['success']:
        os._exit(74)

RecordedWorkerTurn.add = stop_after_reopen
main()
"""
        follow_args = [*flags[:2], "swarm", "follow", member["agent_id"], "Recover the saved second engine range."]
        code, expired, out, err = replacement.invoke(sys.executable, ["-B", "-c", cut, *follow_args], env, workspace, 70)
        assert code == 74 and not expired and not script.failures and len(script.requests) == 4, (out, err, script.failures)
        [pending] = [row for row in cli("swarm", "list") if row["id"] != batch["batch_id"]]
        recovery = cli("swarm", "recovery", pending["id"])
        assert recovery["workers"][0]["retry_unknown"] is False
        assert "remains unsent" in recovery["workers"][0]["reason"]
        follow = cli("swarm", "resume", pending["id"], "--generation", "1", "--member", "1")
        assert follow["members"][0]["result"]["summary"].startswith("Reopened the second range")
        assert len(script.requests) == 5
