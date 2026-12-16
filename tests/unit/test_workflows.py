import asyncio
import json
import sys
from pathlib import Path
from threading import Event

import pytest
from grimoire.rituals.parser import parse_ritual

from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal
from wairu.sessions.workflow_plan import (
    GLOB,
    PATCH,
    PRESENT,
    READ,
    REVIEW,
    SWARM_BUDGET_WAIT_PLAN_VERSION,
    SWARM_PROFILE_PLAN_VERSION,
    compile_workflow,
)
from wairu.sessions.workflow_swarms import prepare_review
from wairu.sessions.workflows import Workflows, WorkflowTools


def plan(host, steps, inputs=None, *, jobs=1, model=None, swarm_review=None):
    ritual = parse_ritual({"id": "fixture/graph", "steps": steps})
    result = compile_workflow(
        ritual,
        inputs or {},
        host.tools,
        layer="fixture",
        runtime=host.digest,
        jobs=jobs,
        model=model,
        swarm_review=swarm_review,
        discovery_runtime=host.discovery_digest,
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
async def test_discovery_exports_only_a_complete_workspace_roster(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    (root / "src" / "deep").mkdir(parents=True)
    (root / "src" / "z.txt").write_text("top")
    (root / "src" / "deep" / "b.txt").write_text("nested")
    (root / "src" / "deep" / "b.py").write_text("ignore by pattern")
    (root / "src" / ".secret.txt").write_text("hidden")
    (tmp_path / "out.txt").write_text("outside")
    (root / "src" / "linked.txt").symlink_to(tmp_path / "out.txt")
    (root / "src" / "linked-dir").symlink_to(root / "src" / "deep", target_is_directory=True)
    host = await WorkflowTools.load(root, {})
    step_spec = step(
        "find", GLOB, {"path": "src", "pattern": "**/*.txt"}, exports=["files", "count"]
    )
    definition = plan(host, [step_spec], jobs=2)
    assert definition["version"] == 7 and definition["jobs"] == 2
    assert definition["discovery_runtime"] == host.discovery_digest
    store = Workflows(SessionJournal(tmp_path / "journal"), root)
    run_id = store.open(definition)["id"]
    limited = await WorkflowTools.load(
        root, {"wairu": {"plugins": {"files": {"max_glob_results": 1}}}}
    )
    with pytest.raises(ValueError, match="tool policy changed"):
        await store.run(run_id, limited)
    report = await store.run(run_id, host)
    assert report["state"] == "completed"
    assert report["steps"]["find"]["outputs"] == {
        "files": ["src/deep/b.txt", "src/z.txt"],
        "count": 2,
    }

    trailing = await host.invoke(GLOB, {"path": str(root), "pattern": "src/**"})
    assert trailing["result"]["files"] == ["src/deep/b.py", "src/deep/b.txt", "src/z.txt"]
    non_directory = await host.invoke(GLOB, {"path": str(root), "pattern": "src/z.txt/**"})
    assert non_directory["result"] == {"files": [], "count": 0}

    limited_run = store.open(plan(limited, [step_spec]))["id"]
    overflow = (await store.run(limited_run, limited))["steps"]["find"]
    assert overflow["state"] == "failed" and "roster limit" in overflow["reason"]
    assert "outputs" not in overflow

    monkeypatch.setattr("wairu.sessions.workflow_discovery.MAX_SCAN_ENTRIES", 1)
    scan_run = store.open(definition)["id"]
    too_many = (await store.run(scan_run, host))["steps"]["find"]
    assert too_many["state"] == "failed" and "exceeded 1 entries" in too_many["reason"]


@pytest.mark.asyncio
async def test_dynamic_roster_types_and_empty_set(tmp_path):
    host = await WorkflowTools.load(tmp_path, {})
    find = step("find", GLOB, {"pattern": {"input": "pattern"}}, exports=["files", "count"])

    def review(items):
        return step(
            "review",
            REVIEW,
            {
                "description": "Review source files",
                "prompt_template": "Read {{item}}",
                "items": items,
            },
        )

    with pytest.raises(ValueError, match=r"exported files\.glob list"):
        plan(
            host, [find, review({"step": "find", "output": "count"})], {"pattern": "*.md"}, model={}
        )
    with pytest.raises(ValueError, match="fixed review roster"):
        plan(host, [review(["one.md"])], model={})
    with pytest.raises(ValueError, match="Use a relative workflow glob"):
        plan(host, [find], {"pattern": "../*.md"})

    definition = plan(
        host, [review({"step": "find", "output": "files"}), find], {"pattern": "*.md"}, model={}
    )
    assert definition["steps"][1]["needs"] == ["find"]
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)

    def unexpected_model(*args):
        pytest.fail("An empty discovery may not create a swarm client")

    report = await store.run(store.open(definition)["id"], host, model_client=unexpected_model)
    assert report["state"] == "completed"
    assert report["steps"]["find"]["outputs"] == {"files": [], "count": 0}
    assert report["steps"]["review"] == {"state": "skipped", "reason": "no_discovered_files"}


@pytest.mark.asyncio
async def test_fixed_workflow_roster_uses_the_pinned_profile_and_checks_report_capacity(tmp_path):
    host = await WorkflowTools.load(tmp_path, {"wairu": {"subagents": {
        "max_parallel": "60", "workflow_max_members": 60, "workflow_report_bytes": 8192,
    }}})
    profile = host.swarm_review_profile
    assert profile["max_parallel"] == 60 and profile["max_members"] == 60
    items = [f"src/item-{i}.txt" for i in range(60)]

    def review(paths):
        return step("review", REVIEW, {"description": "Review", "prompt_template": "Read {{item}}", "items": paths})

    with pytest.raises(ValueError, match="2 to 16"):
        plan(host, [review(items)], model={})
    with pytest.raises(ValueError, match="2 to 60"):
        plan(host, [review([*items, "extra.txt"])], model={}, swarm_review=profile)
    scoped = host.for_review(profile)
    definition = plan(scoped, [review(items)], model={}, swarm_review=profile)
    assert definition["version"] == SWARM_BUDGET_WAIT_PLAN_VERSION
    assert (scoped.discovery_limit, host.discovery_limit) == (60, 16)
    older = plan(host, [review(items[:2])], model={})
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    assert store.open(older)["plan"]["version"] == 3
    previous = {key: value for key, value in profile.items() if key != "wait_for_peer_reservations"}
    assert store.open(plan(scoped, [review(items)], model={}, swarm_review=previous))["plan"]["version"] == (
        SWARM_PROFILE_PLAN_VERSION
    )
    assert store.open(definition)["plan"]["swarm_review"] == profile
    with pytest.raises(ValueError, match="Increase workflow_report_bytes"):
        prepare_review(scoped, definition["steps"][0]["arguments"], {}, profile=profile)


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
async def test_repeated_workflow_cancellation_holds_the_lease_until_publication(tmp_path, monkeypatch):
    from wairu.sessions import workflow_artifacts

    source = tmp_path / "report.md"
    payload = b"Approved report\n"
    source.write_bytes(payload)
    host = await WorkflowTools.load(tmp_path, {})
    journal = SessionJournal(tmp_path / "journal")
    store = Workflows(journal, tmp_path)
    definition = plan(host, [step("report", PRESENT, {"path": source.name})])
    run_id = store.open(definition)["id"]
    offer = (await store.run(run_id, host))["steps"]["report"]
    await store.decide(run_id, offer["approval"], True)

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = Event()
    publish = workflow_artifacts.publish_snapshot

    def held_publish(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(10), "test did not release artifact publication"
            publish(*args, **kwargs)
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(workflow_artifacts, "publish_snapshot", held_publish)
    worker = asyncio.create_task(store.run(run_id, host))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        worker.cancel()
        await asyncio.sleep(0)
        worker.cancel()
        await asyncio.wait({worker}, timeout=1)

        observer = JournalWriter(journal, str(tmp_path), "", "workflow", run_id)
        with pytest.raises(CoordinatorBusy), observer.claim():
            pass
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await worker
        await asyncio.wait_for(finished.wait(), timeout=5)

    assert store.show(run_id)["steps"]["report"]["state"] == "running"
    source.write_text("Changed after the approved snapshot.\n")
    outcome = await store.run(run_id, host)
    assert outcome["state"] == "completed"
    assert outcome["steps"]["report"]["recovery"] == "snapshot_observed"
    [retained] = journal.path.parent.rglob("*.bin")
    assert retained.read_bytes() == payload


async def test_workflow_watch_observes_approval_then_active_tool_and_exits_on_settlement(tmp_path, monkeypatch):
    from wairu.sessions.workflow_watch import watch_workflow

    root = tmp_path / "workspace"
    root.mkdir()
    path = root / "note.txt"
    path.write_text("private-old-value\n")
    host = await WorkflowTools.load(root, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), root)
    run_id = store.open(plan(host, [step(
        "patch", PATCH, {"path": path.name, "old_string": "private-old-value", "new_string": "private-new-value"},
    )]))["id"]
    offer = await store.run(run_id, host)
    approval = offer["steps"]["patch"]["approval"]
    loop = asyncio.get_running_loop()
    reports = asyncio.Queue()
    release = asyncio.Event()
    invoke = host.invoke

    async def wait_for_release(*args, **kwargs):
        await release.wait()
        return await invoke(*args, **kwargs)

    monkeypatch.setattr(host, "invoke", wait_for_release)

    def emit(row):
        loop.call_soon_threadsafe(reports.put_nowait, row)

    watcher = asyncio.create_task(asyncio.to_thread(watch_workflow, store, run_id, emit))
    try:
        pending = await asyncio.wait_for(reports.get(), 5)
        patch = dict(pending["steps"][0])
        assert patch.pop("approval_requested_at")
        assert patch == {"step": "patch", "tool": PATCH, "state": "awaiting_approval", "approval": approval}
        assert not pending["coordinator_active"]
        await store.decide(run_id, approval, True)
        runner = asyncio.create_task(store.run(run_id, host))
        try:
            while True:
                running = await asyncio.wait_for(reports.get(), 5)
                if running["steps"][0]["state"] == "running":
                    break
            assert running["coordinator_active"] and path.read_text() == "private-old-value\n"
        finally:
            release.set()
            await runner
        finished = await asyncio.wait_for(reports.get(), 5)
        assert finished["state"] == "completed" and finished["steps"][0]["state"] == "succeeded"
        assert finished["steps"][0]["approval_wait_ms"] >= 0
        assert finished["steps"][0]["step_wall_ms"] >= 0
        assert pending["through_seq"] < running["through_seq"] < finished["through_seq"]
        assert "private-old-value" not in json.dumps([pending, running, finished])
        await asyncio.wait_for(watcher, 5)
    finally:
        if not watcher.done():
            await store.cancel(run_id)
            await asyncio.wait_for(watcher, 5)
    with pytest.raises(ValueError, match="workspace"):
        watch_workflow(Workflows(store.journal, tmp_path), run_id, pytest.fail, once=True)


@pytest.mark.asyncio
async def test_conflicting_revision_and_pre_tool_veto_prevent_approved_writes(tmp_path, monkeypatch):
    target = tmp_path / "note.txt"
    target.write_text("before\n")
    options = [
        step("patch", PATCH, {"path": target.name, "old_string": "before", "new_string": "after"})
    ]
    monkeypatch.setenv("WORKFLOW_FIXTURE_PRIVATE", "fixture-provider-key")
    guard = 'import os; raise SystemExit(0 if "WORKFLOW_FIXTURE_PRIVATE" in os.environ else 17)'
    config = {
        "wairu": {"hooks": {"pre_tool": [sys.executable, "-c", guard]}},
        "providers": {"fixture": {"api_key_env_var": "WORKFLOW_FIXTURE_PRIVATE"}},
    }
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
