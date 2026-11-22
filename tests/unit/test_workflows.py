import asyncio
import sys
from pathlib import Path

import pytest
from grimoire.rituals.parser import parse_ritual

from wairu.sessions.journal import SessionJournal
from wairu.sessions.workflow_plan import PATCH, READ, compile_workflow
from wairu.sessions.workflows import Workflows, WorkflowTools


def plan(host, steps, inputs=None, *, jobs=1):
    ritual = parse_ritual({"id": "fixture/graph", "steps": steps})
    result = compile_workflow(
        ritual, inputs or {}, host.tools, layer="fixture", runtime=host.digest, jobs=jobs
    )
    host.validate_static_paths(result)
    return result


def step(name, tool, arguments, **options):
    return {"id": name, "wairu": {"tool": tool, "arguments": arguments, **options}}


@pytest.mark.asyncio
async def test_workflow_rejects_graph_cycles_hidden_references_and_invalid_types(tmp_path):
    host = await WorkflowTools.load(tmp_path, {})
    with pytest.raises(ValueError, match="cycle"):
        plan(
            host,
            [
                step("a", READ, {"path": "file"}, needs=["b"]),
                step("b", READ, {"path": "file"}, needs=["a"]),
            ],
        )
    with pytest.raises(ValueError, match="explicitly exported"):
        plan(
            host,
            [
                step("a", READ, {"path": "file"}),
                step("b", READ, {"path": {"step": "a", "output": "path"}}),
            ],
        )
    with pytest.raises(ValueError, match="invalid type for limit"):
        plan(host, [step("a", READ, {"path": "file", "limit": {"input": "size"}})], {"size": True})
    with pytest.raises(PermissionError, match="outside allowed directories"):
        plan(host, [step("a", READ, {"path": "../outside"})])


@pytest.mark.asyncio
async def test_unobserved_patch_is_never_reissued_after_a_claim(tmp_path, monkeypatch):
    target = tmp_path / "note.txt"
    target.write_text("before\n")
    host = await WorkflowTools.load(tmp_path, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    definition = plan(
        host,
        [
            step(
                "patch", PATCH, {"path": target.name, "old_string": "before", "new_string": "after"}
            )
        ],
    )
    run_id = store.open(definition)["id"]
    pending = await store.run(run_id, host)
    await store.decide(run_id, pending["steps"]["patch"]["approval"], True)

    async def interrupted(*args):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(host, "invoke", interrupted)
        with pytest.raises(asyncio.CancelledError):
            await store.run(run_id, host)
    result = await store.run(run_id, host)
    assert result["state"] == "failed" and result["steps"]["patch"]["state"] == "unconfirmed"
    assert target.read_text() == "before\n"


@pytest.mark.asyncio
async def test_conflicting_revision_and_pre_tool_veto_prevent_approved_writes(tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("before\n")
    options = [
        step("patch", PATCH, {"path": target.name, "old_string": "before", "new_string": "after"})
    ]
    config = {"wairu": {"hooks": {"pre_tool": [sys.executable, "-c", "raise SystemExit(17)"]}}}
    host = await WorkflowTools.load(tmp_path, config)
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    run_id = store.open(plan(host, options))["id"]
    awaiting = await store.run(run_id, host)
    await store.decide(run_id, awaiting["steps"]["patch"]["approval"], True)
    without_hook = await WorkflowTools.load(tmp_path, {})
    with pytest.raises(ValueError, match="tool policy changed"):
        await store.run(run_id, without_hook)
    result = await store.run(run_id, host)
    assert result["state"] == "failed" and "hook" in result["steps"]["patch"]["reason"]
    assert target.read_text() == "before\n"

    stale_id = store.open(plan(without_hook, options))["id"]
    offered = await store.run(stale_id, without_hook)
    await store.decide(stale_id, offered["steps"]["patch"]["approval"], True)
    target.write_text("before… altered\n")
    result = await store.run(stale_id, without_hook)
    assert result["steps"]["patch"]["reason"] == "approved_request_changed"
    assert target.read_text() == "before… altered\n"


@pytest.mark.asyncio
async def test_parallel_workflow_drains_started_siblings_before_reporting_internal_failure(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "project"
    workspace.mkdir()
    files = ("problem", "inflight", "queued")
    for name in files:
        (workspace / name).write_text(name + "\n")
    host = await WorkflowTools.load(workspace, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), workspace)
    definition = plan(
        host, [step(name, READ, {"path": name}, exports=["text"]) for name in files], jobs=2
    )
    run = store.open(definition)["id"]
    real_invoke = host.invoke
    sibling_started = asyncio.Event()
    failed = asyncio.Event()
    calls = []

    async def invoke(tool, arguments):
        name = Path(arguments["path"]).name
        calls.append(name)
        if name == "problem":
            await sibling_started.wait()
            failed.set()
            raise RuntimeError("fixture execution error")
        assert name == "inflight"
        sibling_started.set()
        await failed.wait()
        return await real_invoke(tool, arguments)

    with monkeypatch.context() as patch:
        patch.setattr(host, "invoke", invoke)
        async with asyncio.timeout(5):
            with pytest.raises(RuntimeError, match="fixture execution error"):
                await store.run(run, host)
    assert set(calls) == {"problem", "inflight"}
    interrupted = store.show(run)["steps"]
    assert interrupted["problem"]["state"] == "running"
    assert interrupted["inflight"]["state"] == "succeeded"
    assert interrupted["queued"]["state"] == "pending"
    finished = await store.run(run, host)
    assert finished["state"] == "completed"
    assert finished["steps"]["problem"]["recovery"] == "read_replayed"
    assert finished["steps"]["inflight"] == interrupted["inflight"]
