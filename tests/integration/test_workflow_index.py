"""Drive local exact Semantiscan results through ranked workflow admission."""

import asyncio
import json
import os
import signal
import socket
import sys
import threading
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from grimoire.rituals.parser import parse_ritual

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


@pytest.mark.parametrize("mode", ["budget-wait", "unknown-provider", "saved-reply", "resend-budget"])
async def test_scheduled_ranked_model_recovers_after_grant_revocation(ranked_workspace, tmp_path, monkeypatch, mode):
    from benchmarks import replacement as native
    from llmcore.routing.reservations import SpendQuote
    from wairu.cli.commands.workflow import _model_client
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.workflow_models import enroll_model
    from wairu.sessions.workflow_watch import format_workflow_watch, watch_workflow

    fixture = ranked_workspace
    store, host = fixture.workflows, fixture.host
    ledger = BudgetLedger(store.journal, store.workspace)
    admitted = mode != "budget-wait"
    budget = ledger.create(10**9 if admitted else 1_000, 80)
    schedule = WorkflowSchedules(store)
    grant = fixture.search["search_id"]

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert any("Draft first document." in (row.get("content") or "") for row in body["messages"])
            if mode == "saved-reply":
                return "Verified ranked draft."
            # The provider received the request but supplies no usage or verified reply.
            return None

    script = Script()
    provider = tmp_path / "provider"
    provider.mkdir()
    with native.serve(script) as endpoint:
        _, flags = native.configure("wairu", provider, endpoint)
        model_client = partial(_model_client, Path(flags[1]))
        async with model_client("deepseek", native.MODEL) as client:
            authority = enroll_model(client, ledger, f"deepseek:{native.MODEL}", budget, 80, scheduled=True)
        definition = plan(host, [ranked_step(fixture, limit=1), step(
            "ask", ASK, {"instruction": "Summarize this file.", "evidence": {"item": True}},
            for_each=SOURCE, item_budget_nusd=10**9, exports=["text"],
        )], model=authority)
        schedule.create(definition, ScheduleRule(anchor_utc=int(time.time()) - 1), 120)

        async def drive(run, cursor):
            return await store.run(run, host, model_client=model_client, worker_cursor=cursor)

        (offer,) = [report async for report in schedule.run_due(drive)]
        approval = offer["steps"]["ask:1"]["approval"]
        await store.decide(offer["id"], approval, True)
        if mode == "saved-reply":
            record = JournalWriter.record

            async def lose_worker(self, command, kind, body, **kwargs):
                if kind == "step.finished" and body.get("step") == "ask:1":
                    assert body["state"] == "succeeded"
                    raise RuntimeError("worker interrupted before workflow settlement")
                return await record(self, command, kind, body, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(JournalWriter, "record", lose_worker)
                with pytest.raises(RuntimeError, match="worker interrupted"):
                    _ = [report async for report in schedule.run_due(drive)]
            revoke_search(grant)
            (resolved,) = [report async for report in schedule.run_due(drive)]
            reply = resolved["steps"]["ask:1"]
            assert reply["outputs"]["text"] == "Verified ranked draft." and reply["recovery"] == "saved_completion"
            assert reply["approval"] == approval and len(script.requests) == 1 and not script.failures
            (attempt,) = ledger.status(budget, attempts=True)["attempts"]
            assert attempt["state"] == "settled"
            return
        (parked,) = [report async for report in schedule.run_due(drive)]
        waiting = parked["steps"]["ask:1"]
        assert waiting["recovery_pending"]
        assert waiting["reason"] == ("budget_unconfirmed" if admitted else "model_budget_wait")
        assert parked["yielded"]["waiting_search_grants"] == [grant]
        assert [report async for report in schedule.run_due(drive)] == []
        attempts = ledger.status(budget, attempts=True)["attempts"]
        assert len(script.requests) == len(attempts) == int(admitted) and not script.failures
        original = waiting["service"]
        if mode == "resend-budget":
            amount = ledger.status(budget)["available"] - 1_000
            ledger.reserve(budget, "other-work", "hold", SpendQuote("fixture", "background", "fixture", amount, 1, 1, 0))
            parked = await store.run(offer["id"], host, model_client=model_client, model_retry=("ask:1", 1))
            waiting = parked["steps"]["ask:1"]
            assert waiting["reason"] == "model_budget_wait"
            assert waiting["service"]["attempt_number"] == 2 and waiting["service"]["spend_state"] is None
            assert parked["yielded"]["waiting_budget_funds"] == {budget: waiting["service"]["budget_denial"]["required_nusd"]}
            assert [report async for report in schedule.run_due(drive)] == []
            attempts = ledger.status(budget, attempts=True)["attempts"]

        revoke_search(grant)
        (resolved,) = [report async for report in schedule.run_due(drive)]
        result = resolved["steps"]["ask:1"]
        assert resolved["id"] == parked["id"] and result["approval"] == approval
        assert result["reason"] == "ranked_search_revoked"
        assert result["state"] == ("unconfirmed" if admitted else "failed")
        assert result["service"]["attempt"] == waiting["service"]["attempt"]
        assert result["service"]["spend_state"] == waiting["service"]["spend_state"]
        if mode == "resend-budget":
            assert result["service"]["prior_unconfirmed"] == [{
                "attempt": original["attempt"], "attempt_number": 1, "spend_state": original["spend_state"],
            }]
        assert "retry_number" not in result["service"] and "recovery_pending" not in result
        assert resolved["steps"]["ranked"]["collection"] == offer["steps"]["ranked"]["collection"]
        assert ledger.status(budget, attempts=True)["attempts"] == attempts
        assert len(script.requests) == int(admitted) and not script.failures
        assert [report async for report in schedule.run_due(drive)] == []
        snapshots = []
        watch_workflow(store, resolved["id"], snapshots.append, step="ask:1", once=True)
        snapshot = next(row for row in snapshots if row["type"] == "watch.workflow")
        assert snapshot["steps"][0]["reason"] == "ranked_search_revoked"
        assert "Further provider requests are blocked" in format_workflow_watch(snapshot)
        if mode == "resend-budget":
            assert "Earlier model attempt 1" in format_workflow_watch(snapshot)
        assert "--retry-model" not in format_workflow_watch(snapshot)


@pytest.mark.parametrize(("service", "resend_budget"), [
    ("council", None), ("swarm-lite", None), ("swarm-darwin", None),
    ("council", "waiting"), ("swarm-lite", "waiting"), ("swarm-darwin", "waiting"), ("swarm-lite", "funded"),
], ids=("council", "swarm-lite", "swarm-darwin", "council-resend", "swarm-lite-resend", "swarm-darwin-resend",
        "swarm-lite-resend-funded"))
async def test_native_ranked_workflow_checks_grant_on_followup(ranked_workspace, tmp_path, service, resend_budget):
    from benchmarks import replacement as native
    from llmcore.routing.reservations import SpendQuote
    from wairu.cli.commands.workflow import _model_client
    from wairu.config import load_default_config
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.council_presets import resolve_preset
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_darwin import admit_workflow_darwin_binding
    from wairu.sessions.workflow_councils import enroll_council
    from wairu.sessions.workflow_models import enroll_model
    from wairu.sessions.workflow_plan import COUNCIL, compile_workflow
    from wairu.sessions.workflow_watch import format_workflow_watch, watch_workflow

    fixture = ranked_workspace
    store, host = fixture.workflows, fixture.host
    ledger = BudgetLedger(store.journal, store.workspace)
    budget = ledger.create(10**9, 200)
    grant = fixture.search["search_id"]
    route = f"deepseek:{native.MODEL}"
    darwin = service == "swarm-darwin"
    release = threading.Event()

    def stall():
        assert release.wait(45)
        return None

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            count = len(self.requests)
            assert count <= 1 + int(darwin) + int(bool(resend_budget)), "Revoked ranked evidence reached the provider"
            if service.startswith("swarm"):
                assert any("docs/z.md" in (row.get("content") or "") for row in body["messages"])
                if darwin and count == 1:
                    assert not body.get("tools")
                    return "Plan:\n1. Read the assigned file.\n2. Report its first line.\nReasoning:\nUse the scoped reader."
                if resend_budget and count == 2 + int(darwin):
                    assert any("Draft first document." in row["content"] for row in body["messages"] if row["role"] == "tool")
                    return stall
                reply = ("read", "read_file_lines", {"path": "docs/z.md"})
            else:
                assert any("Draft first document." in (row.get("content") or "") for row in body["messages"])
                if resend_budget and count == 1:
                    return stall
                reply = json.dumps({"choice": "accept", "rationale": "The file confirms the draft.",
                                    "strongest_objection": "Check the second line.", "verification": "Read the file."})
            if not resend_budget:
                revoke_search(grant)
            return reply

    script = Script()
    provider = tmp_path / "provider"
    provider.mkdir()
    with native.serve(script) as endpoint:
        _, flags = native.configure("wairu", provider, endpoint)
        model_client = partial(_model_client, Path(flags[1]))
        runtime_factory = partial(build_grimoire_runtime, {}, overlay_writable=False)
        if service == "council":
            preset = resolve_preset({"presets": {"ranked": {
                "revision": 1, "seats": [f"first={route}", f"second={route}"], "order": "fixed", "max_rounds": 3,
            }}}, "ranked")
            async with model_client("deepseek", native.MODEL) as client:
                authority = enroll_council(
                    client, ledger, preset, runtime_factory(), budget, max_output_tokens=200,
                    settings={"workflow_seat_seconds": 4} if resend_budget else None,
                )
            ritual = parse_ritual({"id": "fixture/ranked", "steps": [ranked_step(fixture, limit=1), step(
                "review", COUNCIL, {"question": "Accept the draft?", "options": ["accept", "reject"],
                                    "evidence": {"item": True}}, for_each=SOURCE, item_budget_nusd=10**9,
            )]})
            definition = compile_workflow(ritual, {}, host.tools, layer="fixture", runtime=host.digest,
                                          council=authority, discovery_runtime=host.discovery_digest)
            review_step = "review:1"
        else:
            async with model_client("deepseek", native.MODEL) as client:
                authority = enroll_model(client, ledger, route, budget, 200)
                arguments = {"description": "Review the exact ranked file", "prompt_template": "Read {{item}}", "items": SOURCE}
                if darwin:
                    arguments["engine"] = "darwin"
                ritual = parse_ritual({"id": "fixture/ranked", "steps": [
                    ranked_step(fixture, limit=1), step("review", REVIEW, arguments),
                ]})
                enroll_engine = partial(
                    admit_workflow_darwin_binding, client, load_default_config()["wairu"]["swarm_darwin"], runtime_factory(),
                ) if darwin else None
                definition = compile_workflow(ritual, {}, host.tools, layer="fixture", runtime=host.digest,
                                              model=authority, discovery_runtime=host.discovery_digest,
                                              swarm_review={**host.swarm_review_profile, "stream_idle_seconds": 3}
                                              if resend_budget else None,
                                              enroll_review_engines=enroll_engine)
            review_step = "review"
        if resend_budget:
            scheduler = WorkflowSchedules(store)
            scheduler.create(definition, ScheduleRule(anchor_utc=int(time.time()) - 1), 120)

            async def scheduled(run, cursor):
                return await store.run(run, host, model_client=model_client, grimoire_runtime=runtime_factory,
                                       worker_cursor=cursor)

            (opened,) = [report async for report in scheduler.run_due(scheduled)]
            run = opened["id"]
            approval = opened["steps"][review_step]["approval"]
            await store.decide(run, approval, True)
            try:
                (parked,) = [report async for report in scheduler.run_due(scheduled)]
            finally:
                release.set()
            old = parked["steps"][review_step]["service"]
            if service == "council":
                (original,) = old["unconfirmed"]
                options = {"council_retry": (review_step, original["started_seq"])}
            else:
                assert old["pending_reviewers"] == [{"ordinal": 1, "state": "provider_outcome_unknown"}]
                options = {"review_retry": (review_step, 1)}
            amount = ledger.status(budget)["available"] - 1_000
            ledger.reserve(budget, "other-work", "hold", SpendQuote("fixture", "background", "fixture", amount, 1, 1, 0))
            count = len(script.requests)
            waiting = await store.run(run, host, model_client=model_client, grimoire_runtime=runtime_factory, **options)
            (waiter,) = waiting["steps"][review_step]["service"]["budget_waiting"]
            denial = waiter["denial"]
            assert denial["available_nusd"] == 1_000 and len(script.requests) == count
            assert waiting["yielded"]["waiting_budget_funds"] == {budget: denial["required_nusd"]}
            assert [report async for report in scheduler.run_due(scheduled)] == []

            revoke_search(grant)
            if resend_budget == "funded":
                ledger.transition_reserved(budget, "other-work", "hold", release=True)
            attempts = ledger.status(budget, attempts=True)["attempts"]
            assert len(attempts) == count + 1 and sum(row["state"] == "unknown" for row in attempts) == 1
            (resolved,) = [report async for report in scheduler.run_due(scheduled)]
            step_blocked = resolved["steps"][review_step]
            assert step_blocked["reason"] == "ranked_search_revoked" and step_blocked["state"] == "unconfirmed"
            assert step_blocked["approval"] == approval and not step_blocked.get("recovery_pending")
            assert not resolved["yielded"].get("waiting_budget_funds")
            assert ledger.status(budget, attempts=True)["attempts"] == attempts and len(script.requests) == count
            assert not script.failures and [report async for report in scheduler.run_due(scheduled)] == []
            if service == "council":
                assert step_blocked["service"]["unconfirmed"] == [original]
            else:
                (earlier,) = step_blocked["service"]["prior_unconfirmed"]
                assert earlier["ordinal"] == 1 and earlier["turn_id"] == waiter["turn_id"]
                assert earlier["attempt_sequence"] < waiter["attempt_sequence"]
                snapshots = []
                watch_workflow(store, run, snapshots.append, step=review_step, once=True)
                snapshot = next(row for row in snapshots if row["type"] == "watch.workflow")
                assert snapshot["steps"][0]["prior_unconfirmed"] == [earlier]
                assert f"earlier unconfirmed request #{earlier['attempt_sequence']}" in format_workflow_watch(snapshot)
                if service == "swarm-lite" and resend_budget == "waiting" and os.name == "posix":
                    await asyncio.to_thread(
                        run_terminal_case,
                        [sys.executable, "-B", "-m", "wairu.cli.main", *flags[:2], "workflow", "attach", run],
                        {**os.environ, "PYTHONPATH": str(WAIRU_IMPORT_ROOT), "TERM": "xterm-256color"},
                        [(b"Ranked search", b"\x1b[B"), ((b"Further provider requests are blocked", b"earlier unconfirmed request"), b"\x11")],
                        cwd=fixture.root, dimensions=(33, 126), line_input=False, visible=True,
                    )
            return

        run = store.open(definition)["id"]
        drive = partial(store.run, run, host, model_client=model_client, grimoire_runtime=runtime_factory)
        waiting = (await drive())["steps"][review_step]
        await store.decide(run, waiting["approval"], True)
        settled = (await drive())["steps"][review_step]

    assert len(script.requests) == (2 if darwin else 1) and not script.failures
    assert settled["state"] == "failed" and settled["reason"] == "ranked_search_revoked"
    assert settled["approval"] == waiting["approval"]
    attempts = ledger.status(budget, attempts=True)["attempts"]
    assert len(attempts) == len(script.requests) and all(attempt["state"] == "settled" for attempt in attempts)
    if service == "council":
        assert settled["service"]["rounds"] == 1 and settled["service"]["votes"] == {"accept": 1, "reject": 0}
    else:
        from wairu.sessions.swarm_reads import read_receipts

        assert not settled["service"]["members"][0]["read_receipts"]
        (read,) = read_receipts(store.journal, store.workspace, settled["service"]["batch"], member=1, limit=2)
        assert read["source"] == "docs/z.md" and read["confirmation"] is None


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
