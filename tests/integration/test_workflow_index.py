"""Drive local exact Semantiscan results through ranked workflow admission."""

import asyncio
import json
import os
import signal
import socket
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

import wairu
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit.test_avui_app import run_terminal_case
from tests.unit.test_workflows import plan, step
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.council_index import register_index
from wairu.sessions.council_search import revoke_search, search_index
from wairu.sessions.journal import JournalWriter, default_journal
from wairu.sessions.schedule_rules import ScheduleRule
from wairu.sessions.workflow_plan import ASK, INDEX_RANKED, PATCH, READ, REVIEW
from wairu.sessions.workflow_schedules import WorkflowSchedules
from wairu.sessions.workflows import Workflows, WorkflowTools

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
WAIRU_IMPORT_ROOT = Path(wairu.__file__).resolve().parents[1]
SOURCE = {"step": "ranked", "output": "files"}
MODEL_AUTHORITY = {
    "instance": "fixture",
    "provider": "fixture",
    "model": "review-model",
    "destination_revision": "a" * 64,
    "budget": "budget",
    "target": "fixture:review-model#fixture",
    "store": "store",
    "output_limit": 40,
}
RITUAL = """\
id: team/ranked
steps:
  - id: ranked
    wairu:
      tool: index.ranked_files
      arguments: {search_id: {input: search}, path: docs}
      exports: [files, count, omitted]
  - id: pages
    wairu:
      tool: files.read_file_lines
      for_each: {step: ranked, output: files}
      arguments: {path: {item: true}}
      exports: [text]
      collect: [items]
"""
CLI = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

write = JournalWriter.record
async def record(self, command, kind, body, **kwargs):
    sequence = await write(self, command, kind, body, **kwargs)
    if (kind == "step.finished" and body.get("step") == "ranked"
        and body.get("state") == "succeeded" and os.getenv("CUT_RANKING")):
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

JournalWriter.record = record
main()
"""


@pytest.fixture
async def ranked_workspace(tmp_path, monkeypatch):
    chromadb = pytest.importorskip("chromadb")
    semantiscan = pytest.importorskip("semantiscan")
    if not hasattr(semantiscan, "search_exact_chunks"):
        pytest.skip("requires the Semantiscan exact search build")
    from chromadb.config import Settings
    from semantiscan.adapters import open_local_chroma

    root, home = tmp_path / "project", tmp_path / "owner"
    (root / "docs").mkdir(parents=True)
    (root / "private").mkdir()
    home.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(home))
    sources = {
        "docs/z.md": "Draft first document.\nMore from first document.\n",
        "docs/a.md": "Draft second document.\n",
        "private/notes.md": "Private selection.\n",
        "docs/legacy.md": "Publisher revision only.\n",
        "docs/conflict.md": "Two versions entered.\n",
    }
    for path, text in sources.items():
        (root / path).write_bytes(text.encode())
    rows = [
        ("lead", "Draft first document.\n", "docs/z.md", None),
        ("repeat", "More from first document.\n", "docs/z.md", None),
        ("second", sources["docs/a.md"], "docs/a.md", None),
        ("outside", sources["private/notes.md"], "private/notes.md", None),
        ("opaque", sources["docs/legacy.md"], "docs/legacy.md", "publisher/1"),
        ("conflict1", sources["docs/conflict.md"], "docs/conflict.md", None),
        ("conflict2", "Earlier version.\n", "docs/conflict.md", "sha256:" + "a" * 64),
    ]
    vectors = {text: [1.0, float(rank)] for rank, (_, text, _, _) in enumerate(rows)}

    class FixtureEmbedder:
        dimension = 2

        async def embed(self, documents):
            return [vectors[document] for document in documents]

    generation = semantiscan.ExactIndexGeneration(tuple(
        semantiscan.ExactIndexChunk(identifier, text, {
            "source": path, "source_revision": revision or byte_revision(sources[path].encode()),
        })
        for identifier, text, path, revision in rows
    ))
    store_path = tmp_path / "vectors"
    chroma = chromadb.PersistentClient(path=str(store_path), settings=Settings(anonymized_telemetry=False))
    native = open_local_chroma(store_path)
    receipt = await semantiscan.index_exact_generation(
        "ranked-workflow", generation, storage=native, embedder=FixtureEmbedder(),
    )
    export = tmp_path / "generation.json"
    export.write_text(json.dumps({"receipt": asdict(receipt), "manifest": generation.manifest}))
    index_id = (await asyncio.to_thread(register_index, export, store_path))["index_id"]
    query = tmp_path / "vector.json"
    query.write_text("[1,0]")
    search = await search_index(
        index_id, allow_source=list(sources), top_k=len(rows), query=None, vector_file=query, embedding_model=None,
    )
    assert [row["chunk_id"] for row in search["candidates"]] == [row[0] for row in rows]
    return SimpleNamespace(
        root=root, home=home, store=store_path, search=search, chroma=chroma.get_collection(receipt.collection),
        workflows=Workflows(default_journal(), root), host=await WorkflowTools.load(root, {}),
    )


def ranked_step(fixture, **extra):
    return step("ranked", INDEX_RANKED, {"search_id": fixture.search["search_id"], "path": "docs", **extra},
                exports=["files", "count", "omitted"])


def mapped_reader():
    return step("pages", READ, {"path": {"item": True}}, for_each=SOURCE, exports=["text"], collect=["items"])


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="requires the Linux socket and process cuts")
async def test_ranked_workflow_resumes_saved_order_after_index_retirement(tmp_path, monkeypatch, ranked_workspace):
    fixture = ranked_workspace
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    from replacement import invoke

    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "ranked.ritual.yaml").write_text(RITUAL)
    config, inputs, harness = (tmp_path / name for name in ("config.toml", "inputs.json", "wairu"))
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    inputs.write_text(json.dumps({"search": fixture.search["search_id"]}))
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    command = [str(harness), "--config", str(config), "workflow"]
    env = {**os.environ, "TERM": "xterm-256color", "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(WAIRU_IMPORT_ROOT)}

    async def cli(*args, status=0, cut=False):
        child = {**env, "CUT_RANKING": "1" if cut else ""}
        code, expired, stdout, stderr = await asyncio.to_thread(
            invoke, harness, [*command[1:], *args], child, fixture.root, 35,
        )
        assert not expired and code == status, (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    preview = await cli("plan", "team/ranked", "--inputs", str(inputs))
    assert preview["version"] == 10
    run = (await cli("open", "team/ranked", "--inputs", str(inputs), "--expect", preview["sha256"]))["id"]
    await cli("run", run, cut=True, status=-signal.SIGKILL)
    frozen = (await cli("show", run))["steps"]["ranked"]
    assert frozen["outputs"] == {"files": ["docs/z.md", "docs/a.md"], "count": 2, "omitted": 5}
    assert [row["rank"] for row in frozen["collection"]["items"]] == [1, 3]
    assert frozen["collection"]["omitted"] == {
        "outside_scope": 1, "duplicate_source": 1, "incompatible_revision": 1, "conflicting_revision": 2, "limit": 0,
    }
    assert "Draft first document" not in json.dumps(frozen)
    fixture.store.rename(tmp_path / "retired")
    (fixture.root / "docs/a.md").write_text("Changed after the roster was sealed.\n")
    recovered = await cli("run", run, status=1)
    assert recovered["steps"]["ranked"] == frozen
    assert recovered["steps"]["pages:1"]["path"] == "docs/z.md"
    assert recovered["steps"]["pages:1"]["outputs"]["text"].startswith("Draft first document.")
    assert recovered["steps"]["pages:2"]["reason"] == "mapped_revision_differs_from_ranked_search"

    viewer = tmp_path / "viewer"
    viewer.mkdir()
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(fixture.root, fixture.home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, fixture.root) as client:
                graph = await client.workflow_view(run)
                summary = graph["steps"]["ranked"]["index_roster"]
                assert summary["ranking_sha256"] == fixture.search["ranking_sha256"]
                assert summary["items"] == [{"rank": 1, "path": "docs/z.md"}, {"rank": 3, "path": "docs/a.md"}]
                assert graph["steps"]["pages"]["map_source"]["index"]["sha256"] == summary["sha256"]
                await asyncio.to_thread(
                    run_terminal_case, [*command, "attach", run, "--socket", str(endpoint)], {**env, "HOME": str(viewer)},
                    [(b"Ranked search", b"\x11")], cwd=fixture.root, dimensions=(27, 110), line_input=False,
                )


async def test_ranked_roster_rechecks_exact_bytes_before_new_admission(ranked_workspace):
    fixture = ranked_workspace
    fixture.chroma.update(
        ids=["lead"], documents=["Edited directly behind the exact manifest.\n"], embeddings=[[1.0, 0.0]],
    )
    definition = plan(fixture.host, [ranked_step(fixture), mapped_reader()])
    run = fixture.workflows.open(definition)["id"]
    outcome = await fixture.workflows.run(run, fixture.host)
    source = outcome["steps"]["ranked"]
    assert source["state"] == "failed" and "unverifiable" in source["reason"]
    assert "collection" not in source and outcome["steps"]["pages"]["reason"] == "dependency_unsatisfied"


@pytest.mark.parametrize("cut", ["roster_finished", "child_started", "child_admitted"])
async def test_ranked_workflow_revocation_claims_the_exact_admission_boundary(ranked_workspace, monkeypatch, cut):
    fixture = ranked_workspace
    store, host = fixture.workflows, fixture.host
    search_id = fixture.search["search_id"]
    definition = plan(host, [ranked_step(fixture), mapped_reader()])
    run = store.open(definition)["id"]
    write = JournalWriter.record

    async def record(self, command, kind, body, **kwargs):
        target = {"roster_finished": ("step.finished", "ranked"), "child_started": ("step.started", "pages:1")}
        is_boundary = (kind, body.get("step")) == target.get(cut)
        if is_boundary and body.get("state") in ("succeeded", "running"):
            await asyncio.to_thread(revoke_search, search_id)
        sequence = await write(self, command, kind, body, **kwargs)
        if cut == "child_admitted" and (kind, body.get("step")) == ("step.started", "pages:1"):
            await asyncio.to_thread(revoke_search, search_id)
        return sequence

    monkeypatch.setattr(JournalWriter, "record", record)
    report = await store.run(run, host)
    steps = report["steps"]
    if cut == "roster_finished":
        assert steps["ranked"]["reason"] == "ranked_search_revoked"
        assert "collection" not in steps["ranked"] and "pages:1" not in steps
    else:
        assert steps["ranked"]["state"] == "succeeded"
        assert steps["pages:2"]["reason"] == "ranked_search_revoked"
        if cut == "child_started":
            assert steps["pages:1"]["reason"] == "ranked_search_revoked"
            assert "call_id" not in steps["pages:1"]
        else:
            assert steps["pages:1"]["outputs"]["text"].startswith("Draft first document.")


async def test_scheduled_ranked_workflow_wakes_on_revocation_before_expiry(ranked_workspace, monkeypatch):
    fixture = ranked_workspace
    clock = SimpleNamespace(time=lambda: 100)
    monkeypatch.setattr("wairu.sessions.workflows.time", clock)
    monkeypatch.setattr("wairu.sessions.workflow_schedules.time", clock)
    host, store = fixture.host, fixture.workflows
    schedule = WorkflowSchedules(store)
    definition = plan(host, [ranked_step(fixture, limit=1), step(
        "patch", PATCH, {"path": {"item": True}, "old_string": "Draft", "new_string": "Approved"},
        for_each=SOURCE,
    )])
    schedule.create(definition, ScheduleRule(anchor_utc=100), 60)

    async def drive(run, cursor):
        return await store.run(run, host, worker_cursor=cursor)

    (waiting,) = [report async for report in schedule.run_due(drive)]
    assert waiting["yielded"]["approval_expiry"] == 160
    assert waiting["steps"]["patch:1"]["state"] == "awaiting_approval"
    assert waiting["steps"]["ranked"]["collection"]["omitted"]["limit"] == 1
    assert [report async for report in schedule.run_due(drive)] == []
    revoke_search(fixture.search["search_id"])
    (settled,) = [report async for report in schedule.run_due(drive)]
    assert settled["steps"]["patch:1"]["reason"] == "ranked_search_revoked"
    assert (fixture.root / "docs/z.md").read_text().startswith("Draft")


@pytest.mark.parametrize("phase", ["evidence_started", "approval_requested", "started"])
async def test_ranked_model_map_checks_revocation_before_each_admission(ranked_workspace, monkeypatch, phase):
    fixture = ranked_workspace
    host, store = fixture.host, fixture.workflows
    definition = plan(host, [ranked_step(fixture, limit=1), step(
        "ask", ASK, {"instruction": "Summarize this file.", "evidence": {"item": True}},
        for_each=SOURCE, item_budget_nusd=1000,
    )], model=MODEL_AUTHORITY)
    run = store.open(definition)["id"]
    writer, invoke = JournalWriter.record, host.invoke
    reads = []

    def no_model(*args):
        pytest.fail("A revoked item reached the model provider")

    async def observe_read(tool, arguments, **kwargs):
        if tool == READ:
            reads.append(arguments["path"])
        return await invoke(tool, arguments, **kwargs)

    async def revoke_at_boundary(self, command, kind, body, **kwargs):
        if kind == f"step.{phase}" and body["step"] == "ask:1":
            await asyncio.to_thread(revoke_search, fixture.search["search_id"])
        return await writer(self, command, kind, body, **kwargs)

    monkeypatch.setattr(host, "invoke", observe_read)
    monkeypatch.setattr(JournalWriter, "record", revoke_at_boundary)
    report = await store.run(run, host, model_client=no_model)
    if phase == "started":
        await store.decide(run, report["steps"]["ask:1"]["approval"], True)
        report = await store.run(run, host, model_client=no_model)
    assert reads == ([] if phase == "evidence_started" else [str(fixture.root / "docs/z.md")])
    assert report["steps"]["ask:1"]["reason"] == "ranked_search_revoked"
    assert report["steps"]["ranked"]["state"] == "succeeded"


async def test_native_review_retains_search_rank_and_fences_an_approved_offer(ranked_workspace):
    fixture = ranked_workspace
    store, host = fixture.workflows, fixture.host
    definition = plan(host, [ranked_step(fixture), step("review", REVIEW, {
        "description": "Review the exact indexed files", "prompt_template": "Read {{item}}", "items": SOURCE,
    })], model=MODEL_AUTHORITY)
    run = store.open(definition)["id"]

    def provider_not_called(*args):
        pytest.fail("An offer or revoked review must not contact the model provider")

    waiting = await store.run(run, host, model_client=provider_not_called)
    offered = waiting["steps"]["review"]
    request = offered["request"]["review"]
    assert [Path(file["path"]).name for file in request["files"]] == ["z.md", "a.md"]
    assert request["discovery"]["index"]["ranking_sha256"] == fixture.search["ranking_sha256"]
    assert request["discovery"]["index"]["sha256"] == waiting["steps"]["ranked"]["collection"]["sha256"]
    await store.decide(run, offered["approval"], True)
    revoke_search(fixture.search["search_id"])
    report = await store.run(run, host, model_client=provider_not_called)
    assert report["steps"]["review"]["reason"] == "ranked_search_revoked"
    assert report["steps"]["review"]["decision"] == "approved"
