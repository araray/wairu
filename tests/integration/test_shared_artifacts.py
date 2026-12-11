"""Read native workflow and research publications across companion connections."""

import asyncio
import json
import os
import re
import socket
import stat
import subprocess
import sys
import threading
from base64 import b64decode, b64encode
from contextlib import ExitStack
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlencode
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.fixtures.artifact_media import TWO_TONE_PNG
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_repl_route_picker import Script, setup_workspace
from tests.unit.test_workflows import plan, step
from wairu.host.artifact_access import ArtifactAccess
from wairu.host.protocol import HostError
from wairu.repl.session import REPLSession
from wairu.repl.usage_stats import status_rows, usage_rows
from wairu.router import RouteDecision
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn
from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch
from wairu.sessions.provider_tool_usage import saved_provider_usage, tool_usage_observations
from wairu.sessions.research_receipt import verify_research_receipt
from wairu.sessions.tool_artifacts import TRANSFER_CHUNK, artifact_directory
from wairu.sessions.workflow_plan import PRESENT
from wairu.sessions.workflows import Workflows, WorkflowTools

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")


async def test_readonly_artifact_pages_are_scoped_and_survive_host_restart(tmp_path):
    root, home, viewer = (tmp_path / name for name in ("workspace", "owner", "viewer"))
    for path in (root, home, viewer):
        path.mkdir()
    prefix = b"First verified page\n"
    original = prefix + b"x" * (4095 - len(prefix)) + "é second verified page\n".encode()
    (root / "report.txt").write_bytes(original)
    (root / "empty.txt").touch()
    tools = await WorkflowTools.load(root, {})
    store = Workflows(SessionJournal(home / ".local/share/wairu/journal"), root)
    captures = [
        step("empty", PRESENT, {"path": "empty.txt"}),
        step("report", PRESENT, {"path": "report.txt", "label": "Reviewed report"}),
    ]
    run = store.open(plan(tools, captures))["id"]
    pending = (await store.run(run, tools))["steps"]
    report_id = pending["report"]["call_id"]
    await store.decide(run, pending["report"]["approval"], True)
    await store.run(run, tools)
    env = {**os.environ, "HOME": str(viewer), "TERM": "xterm-256color"}
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        flags = ["--socket", str(endpoint)]
        with local_host(root, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, root, request_timeout=10) as host:
                index = await host.artifacts("workflow", run, limit=1)
                (row,) = index["artifacts"]
                assert row["artifact_id"] == report_id and row["state"] == "available"
                assert index["next_after"] is None
                assert {"path", "base64", "head", "tail"}.isdisjoint(row)
                with pytest.raises(HostError) as unsettled:
                    await host.open_artifact("workflow", run, pending["empty"]["call_id"])
                assert unsettled.value.error["code"] == "not_found"
                with pytest.raises(HostError) as unsettled_search:
                    await host.find_artifact("workflow", run, pending["empty"]["call_id"], "report")
                assert unsettled_search.value.error["code"] == "not_found"
                await store.decide(run, pending["empty"]["approval"], True)
                await store.run(run, tools)
                assert await host.artifacts("workflow", run, through=index["through_seq"], limit=1) == index
                first = await host.artifacts("workflow", run, limit=1)
                second = await host.artifacts("workflow", run, after=first["next_after"], through=first["through_seq"])
                (empty,) = second["artifacts"]
                assert empty["step"] == "empty" and empty["sequence"] > row["sequence"]
                page, raw = await host.open_artifact("workflow", run, empty["artifact_id"])
                assert raw == b"" and page["end"] == page["start"] == 0 and page["next_offset"] is None
                with pytest.raises(HostError) as mismatch:
                    await host.open_artifact("workflow", run, report_id, expected="0" * 64)
                assert mismatch.value.error["code"] == "conflict"
                (root / "report.txt").write_text("Changed source")
                page, payload = await host.open_artifact("workflow", run, report_id, expected=row["sha256"])
                assert payload == original[:4096] and page["next_offset"] == 4096
                literal = "é second"
                match, excerpt = await host.find_artifact("workflow", run, report_id, literal, limit=len(literal.encode()),
                                                          expected=row["sha256"])
                assert excerpt == literal.encode() and (match["match_start"], match["match_end"]) == (4095, 4104)
                absent, data = await host.find_artifact("workflow", run, report_id, literal, offset=match["next_match_offset"])
                assert absent["match_start"] is None and not data

        with ExitStack() as listeners:
            process = listeners.enter_context(local_host(root, home, endpoint, "--read-only"))
            async with ready_socket(process, endpoint, root, request_timeout=10) as host:
                assert (await host.open_artifact("workflow", run, report_id, offset=4096))[1] == original[4096:]
                output = await asyncio.to_thread(
                    subprocess.run,
                    [*CLI, "workflow", "output", run, report_id, "--limit", "8", *flags],
                    cwd=root, env=env, capture_output=True, check=True, timeout=20,
                )
                assert json.loads(output.stdout)["sha256"] == row["sha256"]
                output = await asyncio.to_thread(
                    subprocess.run,
                    [*CLI, "artifact", "open", "workflow", run, report_id, "--find", "é second", "--limit", "9",
                     "--expected", row["sha256"], *flags],
                    cwd=root, env=env, capture_output=True, check=True, timeout=20,
                )
                result = json.loads(output.stdout)
                assert result["match_start"] == 4095 and b64decode(result["base64"]).decode() == "é second"

            replacement = None

            async def restart():
                nonlocal replacement
                listeners.close()
                replacement = listeners.enter_context(local_host(root, home, endpoint, "--read-only"))
                async with ready_socket(replacement, endpoint, root):
                    pass

            if find_spec("avui") is None:
                await restart()
            else:
                from tests.unit.test_avui_app import run_terminal_case

                loop = asyncio.get_running_loop()

                def search_after_restart():
                    asyncio.run_coroutine_threadsafe(restart(), loop).result(timeout=15)
                    return b"\x06"

                await asyncio.to_thread(
                    run_terminal_case,
                    [*CLI, "workflow", "artifacts", run, *flags, "--tui"],
                    env,
                    [(b"Reviewed report", b"\r"), (b"First verified page", search_after_restart),
                     (b"Enter finds", "é second\r".encode()), ("é second verified page".encode(), b"\x1b")],
                    cwd=root, dimensions=(24, 80), line_input=False,
                )
            async with ready_socket(replacement, endpoint, root, request_timeout=10) as host:
                _, excerpt = await host.find_artifact("workflow", run, report_id, literal, limit=len(literal.encode()),
                                                      expected=row["sha256"])
                assert excerpt == literal.encode()
                [retained] = home.rglob(f"{report_id}.bin")
                retained.write_bytes(b"!" + original[1:])
                with pytest.raises(HostError) as corrupt:
                    await host.open_artifact("workflow", run, report_id, offset=4096)
                assert corrupt.value.error["code"] == "artifact_invalid"
                with pytest.raises(HostError) as corrupt_search:
                    await host.find_artifact("workflow", run, report_id, "é second")
                assert corrupt_search.value.error["code"] == "artifact_invalid"
                retained.unlink()
                with pytest.raises(HostError) as missing:
                    await host.open_artifact("workflow", run, report_id)
                assert missing.value.error["code"] == "artifact_missing"
        with local_host(viewer, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, viewer, request_timeout=10) as host:
                with pytest.raises(HostError) as foreign:
                    await host.open_artifact("workflow", run, report_id)
                assert foreign.value.error["code"] == "not_found"
                with pytest.raises(HostError) as foreign_search:
                    await host.find_artifact("workflow", run, report_id, "é second")
                assert foreign_search.value.error["code"] == "not_found"
    assert not (viewer / ".local/share/wairu/journal").exists()


async def test_research_command_retains_exact_exports_for_cli_and_companion(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(NO_PROXY="127.0.0.1", LC_ALL="C", TERM="xterm-256color")
        report_path = root / "report.md"
        evidence_path = root / "evidence.json"
        run = await asyncio.to_thread(
            subprocess.run,
            [*CLI, "--config", str(tmp_path / "wairu.toml"), "research", "Check retained research",
             "--depth", "shallow", "--engine", "lite", "--max-iterations", "1", "--output", str(report_path),
             "--evidence-output", str(evidence_path), "--retain-artifacts"],
            cwd=root, env=env, capture_output=True, text=True, timeout=45,
        )
    assert run.returncode == 0, run.stdout + run.stderr
    assert fixture.requests and not fixture.failures
    match = re.search(r"Retained research artifacts · ([a-f0-9]{32})", run.stdout)
    assert match is not None, run.stdout
    handle = match[1]
    report, evidence = report_path.read_bytes(), evidence_path.read_bytes()
    seal = verify_research_receipt(evidence_path)["sha256"]
    assert seal.encode() in report
    report_path.unlink()
    evidence_path.unlink()

    def cli_json(*args):
        result = subprocess.run([*CLI, "artifact", *args], cwd=root, env=env, capture_output=True, timeout=20)
        assert result.returncode == 0, result.stderr.decode(errors="replace")
        return json.loads(result.stdout)

    catalog = await asyncio.to_thread(cli_json, "list", "research", handle)
    report_row, evidence_row = catalog["artifacts"]
    assert report_row["state"] == evidence_row["state"] == "available"
    assert report_row["sequence"] == evidence_row["sequence"] == catalog["through_seq"]
    assert report_row["media_type"] == "text/markdown" and evidence_row["media_type"] == "application/json"
    page = await asyncio.to_thread(
        cli_json, "open", "research", handle, report_row["artifact_id"], "--limit", "23",
        "--expected", report_row["sha256"],
    )
    assert b64decode(page["base64"]) == report[:23] and page["next_offset"] == 23

    home = Path(env["HOME"])
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(root, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, root) as host:
                assert await host.artifacts("research", handle) == catalog
                _, raw = await host.open_artifact("research", handle, evidence_row["artifact_id"],
                                                  expected=evidence_row["sha256"])
                assert raw == evidence
            if find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                await asyncio.to_thread(
                    run_terminal_case,
                    [*CLI, "artifact", "list", "research", handle, "--socket", str(endpoint), "--tui"],
                    env, [(b"Cited research report", b"\r"), (b"Research Report", b"\x1b")],
                    cwd=root, dimensions=(24, 100), line_input=False,
                )


@pytest.mark.parametrize("boundary", ["evidence", "artifact", "catalog"])
def test_installed_research_resumes_exact_delivery_after_process_loss(tmp_path, boundary):
    root = tmp_path / "workspace"
    root.mkdir()
    topic = "Check publication recovery"
    answer = "The recovered research conclusion."
    fixture = Script()
    fixture.answer = lambda _body: f"Final Answer: {answer}"
    report_path, evidence_path = root / "report.md", root / "evidence.json"
    original = b"An earlier report.\n"
    report_path.write_bytes(original)
    cut = """
import os
import sys
from wairu.plugins import workspace
from wairu.sessions import produced_artifacts

boundary = sys.argv.pop(1)
def stop_after(function):
    def run(*args, **kwargs):
        function(*args, **kwargs)
        os._exit(86)
    return run

if boundary == "evidence":
    workspace.write_new_private_file = stop_after(workspace.write_new_private_file)
elif boundary == "artifact":
    produced_artifacts.publish_snapshot = stop_after(produced_artifacts.publish_snapshot)
else:
    produced_artifacts.publish_artifact_batch = stop_after(produced_artifacts.publish_artifact_batch)

from wairu.cli.main import main
main()
"""
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(
            replacement.MODEL, "gpt-4.1-mini",
        ).replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace(
            '[providers.deepseek]', '[providers.openai]\ntransport="httpx"',
        ).replace('thinking="disabled"', 'responses_api="never"'))
        global_options = ["--config", str(profile)]
        engine = "darwin" if boundary == "catalog" else "lite"
        options = [
            *global_options, "research", topic, "--depth", "shallow", "--engine", engine,
            "--max-iterations", "1", "--output", str(report_path), "--evidence-output", str(evidence_path),
            "--retain-artifacts",
        ]

        def invoke(*args):
            return subprocess.run(args, cwd=root, env=env, capture_output=True, text=True, timeout=35)

        crashed = invoke(sys.executable, "-c", cut, boundary, *options)
        assert crashed.returncode == 86, crashed.stdout + crashed.stderr
        requests = len(fixture.requests)
        assert requests > 0 and not fixture.failures
        data_home = Path(env["XDG_DATA_HOME"], "wairu")
        checkpoints = list((data_home / "state").rglob("*.json"))
        [checkpoint] = checkpoints
        before = checkpoint.read_bytes()
        saved = json.loads(before)
        assert saved["phase"] == "research_delivery_ready"
        delivery = saved["extra"]["research_delivery"]
        assert evidence_path.read_bytes() == delivery["evidence"].encode()
        assert stat.S_IMODE(checkpoint.stat().st_mode) == 0o600
        delivered_evidence = evidence_path.stat()
        journal = SessionJournal(data_home / "journal")
        catalog = delivery["catalog"]
        snapshots = artifact_directory(journal.path, catalog)
        previous = {item.name: item.stat().st_ino for item in snapshots.glob("*.bin")}
        assert len(previous) == {"evidence": 0, "artifact": 1, "catalog": 2}[boundary]

        resume = [*CLI, *global_options, "research", topic, "--resume"]
        if boundary == "evidence":
            assert report_path.read_bytes() == original
            changed = invoke(*CLI, *global_options, "research", "A different subject", "--resume")
            assert changed.returncode != 0 and "original topic" in changed.stdout
            different = invoke(*resume, "--output", str(root / "different.md"))
            assert different.returncode != 0 and "original output choices" in different.stdout
            report_path.write_bytes(b"Operator changed the report.")
            conflict = invoke(*resume)
            assert conflict.returncode != 0 and "Stale file revision" in conflict.stdout
            assert report_path.read_bytes() == b"Operator changed the report."
            assert checkpoint.read_bytes() == before and not snapshots.exists()
            assert len(fixture.requests) == requests
            report_path.write_bytes(original)
        else:
            assert report_path.read_bytes() == delivery["report"].encode()

        profile.write_text(profile.read_text().replace("api_key=", "unused_key="))
        recovered = invoke(*resume)
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        assert "Recovered the saved research delivery" in recovered.stdout
        assert f"Retained research artifacts · {catalog}" in recovered.stdout
        assert len(fixture.requests) == requests
        assert evidence_path.stat().st_ino == delivered_evidence.st_ino
        assert report_path.read_bytes() == delivery["report"].encode()
        assert verify_research_receipt(evidence_path)["sha256"].encode() in report_path.read_bytes()
        assert [row["id"] for row in journal.streams(str(root), "research")] == [catalog]
        opened, published = journal.events(str(root), "research", catalog)
        assert opened["kind"] == "research.opened" and published["kind"] == "research.artifacts_published"
        records = published["body"]["artifacts"]
        assert {item.name: item.stat().st_ino for item in snapshots.glob("*.bin")}.items() >= previous.items()
        for record, local in zip(records, (report_path, evidence_path), strict=True):
            assert (snapshots / f"{record['artifact_id']}.bin").read_bytes() == local.read_bytes()
        if delivery["stop_reason"] == "goal_complete":
            assert not checkpoint.exists()
        else:
            assert json.loads(checkpoint.read_bytes())["phase"] == "stopped"


@pytest.mark.parametrize("trim", [False, True], ids=["full-brief", "budgeted-brief"])
def test_installed_research_resumes_with_evidence_captured_before_iteration_commit(tmp_path, trim):
    from threading import Event

    root = tmp_path / "workspace"
    root.mkdir()
    source = root / "edition.pdf"
    source.write_bytes(b"Imported edition fixture")
    excerpt = "The measured yield was 317 kilograms."
    archive_marker = "Archived results outside the new measurement."
    old_excerpt = archive_marker + " unrelated" * 4200 if trim else ""
    topic = "Report the figure in the imported edition."
    held, release = Event(), Event()
    script = Script()

    def answer(body):
        if len(script.requests) == 1:
            assert any(tool["function"]["name"] == "research_search" for tool in body["tools"])
            return "study-search", "research_search", {"query": "measured yield", "top_k": 2 if trim else 1}
        if len(script.requests) == 2:
            assert any(
                message["role"] == "tool" and excerpt in message["content"] for message in body["messages"]
            )

            def block():
                held.set()
                release.wait(40)
                return "The provider was interrupted."

            return block
        wire = json.dumps(body)
        assert "Recovered research passages" in wire and excerpt in wire
        assert archive_marker not in wire
        return f"Final Answer: {excerpt}"

    script.answer = answer
    corpus_fixture = """
import sys
from hashlib import sha256
from pathlib import Path
from wairu.plugins.builtin.research import ResearchPlugin

path = Path(sys.argv.pop(1))
excerpt = sys.argv.pop(1)
old_excerpt = sys.argv.pop(1)
original = ResearchPlugin.initialize

class Corpus:
    def __init__(self, collection):
        self.collection = collection
    async def create(self):
        pass
    async def retrieve(self, **kwargs):
        return [object()]

async def initialize(self):
    await original(self)
    self._corpus_override = Corpus("wairu-research-" + self.config.get("run_id", "fixture"))

async def ensure(self):
    return self._corpus_override

def project(self, hits):
    recent = {
        "source_id": "src-edition",
        "url": str(path),
        "chunk_id": "edition:p3:1",
        "content": excerpt,
        "provenance": {
            "status": "current", "source_sha256": sha256(path.read_bytes()).hexdigest(),
            "source_bytes": path.stat().st_size, "document_id": "pdf:edition",
            "format": "pdf", "observed_at": "2026-11-24T12:00:00+00:00", "pages": [3, 3],
            "excerpt_sha256": sha256(excerpt.encode()).hexdigest(), "retrieval_method": "hybrid",
        },
    }
    if not old_excerpt:
        return [recent], 0
    older = dict(recent, chunk_id="edition:p2:1", content=old_excerpt,
                 provenance=dict(recent["provenance"], pages=[2, 2],
                                 excerpt_sha256=sha256(old_excerpt.encode()).hexdigest()))
    return [older, recent], 0

ResearchPlugin.initialize = initialize
ResearchPlugin._ensure_corpus = ensure
ResearchPlugin._project_corpus_hits = project
from wairu.cli.main import main
main()
"""
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + "\n[wairu.research]\ningest=true\nrecovered_evidence_excerpt_chars=50000\n")
        evidence, report = root / "evidence.json", root / "report.md"
        options = ["--config", str(profile), "research"]

        def invoke(*arguments):
            return subprocess.run(
                [*CLI, *options, *arguments], cwd=root, env=env, capture_output=True, text=True, timeout=35,
            )

        with subprocess.Popen(
            [sys.executable, "-c", corpus_fixture, str(source), excerpt, old_excerpt, *options, topic,
             "--depth", "shallow", "--engine", "lite", "--max-iterations", "1",
             "--evidence-output", str(evidence), "--output", str(report)],
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as process:
            try:
                assert held.wait(20) and process.poll() is None
                process.kill()
                process.communicate(timeout=10)
            finally:
                release.set()
                if process.poll() is None:
                    process.kill()

        [state] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
        before = state.read_bytes()
        checkpoint = json.loads(before)
        assert checkpoint["iteration"] == 0
        passages = checkpoint["extra"]["research_evidence"]["passages"]
        assert len(passages) == (2 if trim else 1)
        passage = passages[-1]
        assert passage["excerpt"] == excerpt and passage["pages"] == [3, 3]
        assert not report.exists() and not evidence.exists()
        refused = invoke("A different topic", "--resume")
        assert refused.returncode != 0 and "original topic" in refused.stdout
        refused = invoke(topic, "--resume", "--evidence-output", str(root / "different.json"))
        assert refused.returncode != 0 and "original evidence destination" in refused.stdout
        limited = invoke(topic, "--resume", "--max-cost", "0")
        assert limited.returncode == 0 and "Cost limit reached" in limited.stdout
        assert len(script.requests) == 2 and state.read_bytes() == before
        source.unlink()
        if trim:
            profile.write_text(profile.read_text() + "\n[wairu.context]\nmax_context_tokens=4800\n")
        result = invoke(topic, "--resume")
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(script.requests) == 3 and not script.failures
        receipt = verify_research_receipt(evidence)
        assert receipt["passages"] == passages
        if trim:
            assert "includes 1 of 2 passages" in result.stdout
        assert excerpt in report.read_text() and receipt["sha256"] in report.read_text()
        assert json.loads(state.read_bytes())["phase"] == "stopped"
        earlier_receipt = evidence.read_bytes()
        continued_evidence = root / "continued-evidence.json"
        continued = invoke(topic, "--resume", "--max-iterations", "2", "--evidence-output", str(continued_evidence))
        assert continued.returncode == 0, continued.stdout + continued.stderr
        assert len(script.requests) == 4 and not script.failures
        assert evidence.read_bytes() == earlier_receipt
        assert verify_research_receipt(continued_evidence)["passages"] == passages


def test_installed_research_reopens_a_persistent_document_corpus(tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("bs4")
    from threading import Event

    root = tmp_path / "workspace"
    root.mkdir()
    source = root / "field-notes.html"
    excerpt = "The coastal station recorded eight bars of pressure."
    source.write_text(
        "<html><body><article><h1>Coastal observations</h1>"
        f"<p>{excerpt} Engineers checked the instrument every day of the survey.</p></article></body></html>"
    )
    source_digest = sha256(source.read_bytes()).hexdigest()
    provider = Script()
    held, released = Event(), Event()

    def answer(body):
        count = len(provider.requests)
        if count == 1:
            return "first-ingest", "research_ingest", {"source": str(source)}
        if count == 2:
            feedback = next(message for message in body["messages"] if message["role"] == "tool")
            assert source_digest in feedback["content"]

            def interruptible():
                held.set()
                released.wait(45)
                return "Interrupted"

            return interruptible
        if count in (3, 5):
            return f"study-search-{count}", "research_search", {"query": "coastal station pressure", "top_k": 1}
        if count in (4, 6):
            feedback = [message for message in body["messages"] if message["role"] == "tool"][-1]
            if count == 4:
                assert excerpt in feedback["content"] and source_digest in feedback["content"]
            else:
                assert '"stale"' in feedback["content"] and excerpt not in feedback["content"]
            return "The station reading is documented in the archived evidence."
        raise AssertionError("Unexpected research request")

    provider.answer = answer
    launcher = """
import sys
import chromadb
from chromadb.config import Settings
from semantiscan.adapters import llmcore_adapter
from semantiscan.adapters._chromadb_store import ChromaDBVectorStore
from semantiscan.adapters.standalone import SimpleEmbedder

path, mode = sys.argv.pop(1), sys.argv.pop(1)
def adapters(core):
    return {
        "storage": ChromaDBVectorStore(chromadb.PersistentClient(path, settings=Settings(anonymized_telemetry=False))),
        "embedder": SimpleEmbedder(dim=32),
    }
llmcore_adapter.create_adapters_from_llmcore = adapters
if mode == "resume":
    from semantiscan.ingestion import RichDocumentIngestor

    async def no_reindex(*args, **kwargs):
        raise AssertionError("The original collection should be reopened without re-indexing")
    RichDocumentIngestor.ingest = no_reindex

from wairu.cli.main import main
main()
"""
    topic = "Summarize the station pressure observations."
    storage = root / "vectors"
    evidence = root / "evidence.json"
    second_receipt = root / "later-evidence.json"
    report = root / "report.md"
    with replacement.serve(provider) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + "\n[wairu.research]\ningest = true\n")

        def research(mode, *args):
            return [sys.executable, "-c", launcher, str(storage), mode, "--config", str(profile),
                    "research", topic, *args]

        with subprocess.Popen(
            research("start", "--depth", "shallow", "--engine", "lite", "--max-iterations", "1",
                     "--evidence-output", str(evidence), "--output", str(report)),
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as process:
            try:
                assert held.wait(26) and process.poll() is None
                process.kill()
                process.communicate(timeout=10)
            finally:
                released.set()
                if process.poll() is None:
                    process.kill()

        [checkpoint] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
        state = json.loads(checkpoint.read_bytes())
        assert state["iteration"] == 0
        manifest = state["extra"]["research_corpus"]
        [document] = manifest["documents"]
        assert document["document"]["source_sha256"] == source_digest
        assert not Path(document["document"]["indexed_path"]).exists()
        reopened = subprocess.run(
            research("resume", "--resume"), cwd=root, env=env, capture_output=True, text=True, timeout=45,
        )
        assert reopened.returncode == 0, reopened.stdout + reopened.stderr
        receipt = verify_research_receipt(evidence)
        assert len(receipt["passages"]) == 1 and excerpt in receipt["passages"][0]["excerpt"]
        assert receipt["passages"][0]["source_sha256"] == source_digest
        assert "field-notes.html" in report.read_text()
        assert len(provider.requests) == 4 and not provider.failures

        source.write_text("<html><body>The operator replaced the source document.</body></html>")
        continued = subprocess.run(
            research("resume", "--resume", "--max-iterations", "2", "--evidence-output", str(second_receipt)),
            cwd=root, env=env, capture_output=True, text=True, timeout=45,
        )
        assert continued.returncode == 0, continued.stdout + continued.stderr
        assert len(provider.requests) == 6 and not provider.failures
        assert verify_research_receipt(second_receipt)["passages"] == receipt["passages"]


@pytest.fixture
def research_pgvector():
    dsn_file = os.environ.get("WAIRU_TEST_PGVECTOR_DSN_FILE")
    if not dsn_file:
        pytest.skip("Set WAIRU_TEST_PGVECTOR_DSN_FILE for the disposable PostgreSQL fixture")
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("pgvector")
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict

    namespace = "wairu_" + uuid4().hex
    ident = sql.Identifier(namespace)
    initial_password = uuid4().hex
    admin_url = Path(dsn_file).read_text().strip()
    route = conninfo_to_dict(admin_url)
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
        admin.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        admin.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(ident, sql.Literal(initial_password)))
        try:
            admin.execute(sql.SQL("CREATE SCHEMA {} AUTHORIZATION {}").format(ident, ident))

            def url(password):
                options = urlencode({"options": f"-c search_path={namespace},public"}, quote_via=quote)
                return (f"postgresql://{namespace}:{password}@{route['host']}:{route['port']}/"
                        f"{quote(route['dbname'], safe='')}?{options}")

            def names():
                return {row[0] for row in admin.execute(sql.SQL("SELECT name FROM {}.vector_collections").format(ident))}

            def count(collection):
                cursor = admin.execute(sql.SQL("SELECT count(*) FROM {}.vectors WHERE collection_name = %s").format(ident),
                                       (collection,))
                return cursor.fetchone()[0]

            def rotate():
                password = uuid4().hex
                admin.execute(sql.SQL("ALTER ROLE {} PASSWORD {}").format(ident, sql.Literal(password)))
                with pytest.raises(psycopg.OperationalError):
                    psycopg.connect(url(initial_password))
                return url(password)

            yield url(initial_password), names, count, rotate
        finally:
            admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(ident))
            admin.execute(sql.SQL("DROP ROLE {}").format(ident))


@pytest.mark.parametrize("boundary", ["sealed", "deleted", "keep", "pgvector"])
def test_research_retires_only_its_completed_corpus_without_a_provider(tmp_path, boundary, request):
    pytest.importorskip("bs4")

    root = tmp_path / "workspace"
    root.mkdir()
    source = root / "field-notes.html"
    source.write_text("<html><body><article><h1>Station notes</h1>"
                      "<p>The coastal station recorded a reading of eight bars of pressure.</p>"
                      "</article></body></html>")
    if boundary == "pgvector":
        dsn, collection_names, document_count, rotate = request.getfixturevalue("research_pgvector")
        vector_config = ('type="pgvector"\ndefault_vector_dimension=32\nmin_pool_size=1\nmax_pool_size=2\n'
                         f'default_collection="unrelated-study"\ndb_url={json.dumps(dsn)}')
    else:
        chromadb = pytest.importorskip("chromadb")
        from chromadb.config import Settings

        storage = root / "vectors"
        client = chromadb.PersistentClient(str(storage), settings=Settings(anonymized_telemetry=False))
        client.create_collection("unrelated-study")
        vector_config = f'type="chromadb"\npath={json.dumps(str(storage))}'

        def names(store):
            return {getattr(item, "name", str(item)) for item in store.list_collections()}

        def collection_names():
            return names(client)

        def document_count(collection):
            return client.get_collection(collection).count()

    provider = Script()
    ingest_calls = 0

    def answer(body):
        nonlocal ingest_calls
        tools = {tool["function"]["name"] for tool in body.get("tools", [])}
        if not ingest_calls and "research_ingest" not in tools:
            return "Plan:\n1. Import the station notes.\n2. Summarize the documented reading."
        if not ingest_calls:
            ingest_calls += 1
            return "ingest-document", "research_ingest", {"source": str(source)}
        return "Final Answer: The coastal station recorded eight bars of pressure. GOAL_COMPLETE"

    provider.answer = answer
    launcher = """
import os
import sys
from semantiscan.adapters import llmcore_adapter
from semantiscan.adapters.standalone import SimpleEmbedder
from wairu.cli.commands import fly
from wairu.sessions import research_retirement

boundary = sys.argv.pop(1)
def adapters(core):
    return {"storage": llmcore_adapter.LLMCoreVectorStoreAdapter(core), "embedder": SimpleEmbedder(dim=32)}
llmcore_adapter.create_adapters_from_llmcore = adapters

if boundary == "deleted":
    retire = research_retirement.retire_research_corpus
    async def cut(*args, **kwargs):
        await retire(*args, **kwargs)
        os._exit(86)
    research_retirement.retire_research_corpus = cut
else:
    async def cut(*args, **kwargs):
        os._exit(86)
    fly._finish_research_delivery = cut

from wairu.cli.main import main
main()
"""
    topic = "Summarize the imported station reading."
    report = root / "report.md"
    with replacement.serve(provider) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.chmod(0o600)
        profile.write_text(profile.read_text().replace(
            replacement.MODEL, "gpt-4.1-mini",
        ).replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace(
            '[providers.deepseek]', '[providers.openai]\ntransport="httpx"',
        ).replace('thinking="disabled"', 'responses_api="never"').replace(
            '[storage.vector]\ntype=""', f'[storage.vector]\n{vector_config}',
        ) + f"\n[wairu.research]\ningest = true\nkeep_collection = {str(boundary == 'keep').lower()}\n")
        base = ["--config", str(profile), "research", topic]

        def invoke(*args):
            return subprocess.run(args, cwd=root, env=env, capture_output=True, text=True, timeout=45)

        killed = invoke(sys.executable, "-c", launcher, boundary, *base,
                        "--depth", "shallow", "--engine", "darwin", "--max-iterations", "4", "--output", str(report))
        assert killed.returncode == 86, "\n".join([*provider.failures, killed.stdout, killed.stderr])
        requests = len(provider.requests)
        assert ingest_calls == 1 and requests >= 2 and not provider.failures, killed.stdout + killed.stderr
        [checkpoint] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
        checkpoint_bytes = checkpoint.read_bytes()
        extra = json.loads(checkpoint_bytes)["extra"]
        delivery = extra["research_delivery"]
        assert delivery["stop_reason"] == "goal_complete"
        collection = extra["research_corpus"]["collection"]
        assert (delivery.get("corpus_retirement") is None) == (boundary == "keep")
        assert delivery["version"] == (1 if boundary == "keep" else 2)

        if boundary == "deleted":
            assert collection not in collection_names()
        else:
            assert document_count(collection) > 0
        profile_text = profile.read_text().replace("api_key=", "unused_key=")
        resume = [*CLI, *base, "--resume"]
        if boundary == "sealed":
            alternate_path = root / "alternate"
            alternate = chromadb.PersistentClient(str(alternate_path), settings=Settings(anonymized_telemetry=False))
            alternate.create_collection(collection)
            profile.write_text(profile_text.replace(json.dumps(str(storage)), json.dumps(str(alternate_path))))
            pending = invoke(*resume)
            assert pending.returncode == 0 and "Corpus cleanup is pending" in pending.stdout
            assert names(alternate) == {collection} and collection in collection_names()
            assert checkpoint.exists() and "eight bars" in report.read_text()
        if boundary == "pgvector":
            from psycopg.conninfo import conninfo_to_dict

            assert conninfo_to_dict(dsn)["password"].encode() not in checkpoint_bytes
            profile_text = profile_text.replace(json.dumps(dsn), json.dumps(rotate()))
        profile.write_text(profile_text)
        recovered = invoke(*resume)
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        assert "Recovered the saved research delivery" in recovered.stdout
        assert not checkpoint.exists() and "eight bars" in report.read_text()
        assert len(provider.requests) == requests and not provider.failures
        assert collection_names() == ({"unrelated-study", collection} if boundary == "keep" else {"unrelated-study"})


def test_research_quota_rejection_publishes_no_partial_catalog(tmp_path, monkeypatch):
    from wairu.host.service import HostService
    from wairu.sessions import tool_artifacts

    monkeypatch.setattr(tool_artifacts, "WORKSPACE_LIMIT", 9)
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    with pytest.raises(ValueError, match="available output quota"):
        publish_artifact_batch(journal, workspace, "run-session", kind="research", outputs=(
            ProducedArtifact("Report", "text/markdown", b"report"),
            ProducedArtifact("Receipt", "application/json", b"receipt"),
        ))
    [stream] = journal.streams(workspace, "research")
    service = HostService(journal, workspace, read_only=True)
    result = service.call("artifact.list", {"kind": "research", "stream_id": stream["id"]})
    assert result["artifacts"] == []
    assert tool_artifacts.WorkspaceOutputQuota(journal, workspace).reclaim()["used_or_reserved_bytes"] == 0


async def test_artifact_export_recovers_multichunk_binary_from_companion(tmp_path):
    from wairu.host.client import attach_host

    root, home, viewer = (tmp_path / name for name in ("workspace", "owner", "viewer"))
    for directory in (root, home, viewer):
        directory.mkdir()
    original = bytes(range(256)) * (TRANSFER_CHUNK // 128) + b"verified tail"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    catalog, (record,) = publish_artifact_batch(
        journal, str(root), "media-session", kind="media",
        outputs=(ProducedArtifact("Binary fixture", "application/octet-stream", original),),
    )
    artifact = record["artifact_id"]
    expected = sha256(original).hexdigest()
    retained = artifact_directory(journal.path, catalog) / f"{artifact}.bin"
    request = {"kind": "media", "stream_id": catalog, "artifact_id": artifact, "expected": expected}
    destination = root / "recovered.bin"

    def cli_export(output, env, *flags):
        run = subprocess.run(
            [*CLI, "artifact", "export", "media", catalog, artifact, "--output", str(output),
             "--expected", expected, *flags], cwd=root, env=env, capture_output=True, timeout=20,
        )
        assert run.returncode == 0, run.stderr.decode(errors="replace")
        assert json.loads(run.stdout)["artifact"]["sha256"] == expected
        assert output.read_bytes() == original
        assert stat.S_IMODE(output.stat().st_mode) == 0o600

    await asyncio.to_thread(cli_export, root / "local-copy.bin", {**os.environ, "HOME": str(home)})

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        access = ArtifactAccess(str(root), "media", catalog, socket_path=endpoint)
        with local_host(root, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, root) as host:
                header = await host.call("artifact.transfer", **request)
                transfer = header["transfer_id"]
                assert header["chunk_bytes"] == TRANSFER_CHUNK
                async with attach_host(endpoint, workspace=root) as unrelated:
                    with pytest.raises(HostError) as foreign:
                        await unrelated.call("artifact.transfer.page", transfer_id=transfer, offset=0)
                    assert foreign.value.error["code"] == "snapshot_gone"
                with pytest.raises(HostError) as misaligned:
                    await host.call("artifact.transfer.page", transfer_id=transfer, offset=1)
                assert misaligned.value.error["code"] == "invalid_params"
                await asyncio.to_thread(retained.write_bytes, original[:TRANSFER_CHUNK] + b"!" + original[TRANSFER_CHUNK + 1:])
                first = await host.call("artifact.transfer.page", transfer_id=transfer, offset=0)
                assert b64decode(first["base64"]) == original[:TRANSFER_CHUNK]
                with pytest.raises(HostError) as altered:
                    await host.call("artifact.transfer.page", transfer_id=transfer, offset=TRANSFER_CHUNK)
                assert altered.value.error["code"] == "artifact_invalid"
                with pytest.raises(HostError, match="could not be verified"):
                    await access.export(artifact, destination, expected=expected)
                assert not destination.exists()
                await asyncio.to_thread(retained.write_bytes, original)

            with pytest.raises(HostError) as mismatch:
                await access.export(artifact, destination, expected="0" * 64)
            assert mismatch.value.error["code"] == "conflict"
            await asyncio.to_thread(cli_export, destination, {**os.environ, "HOME": str(viewer)}, "--socket", str(endpoint))
            with pytest.raises(FileExistsError):
                await access.export(artifact, destination, expected=expected)
            assert await asyncio.to_thread(destination.read_bytes) == original
            assert not list(root.glob(".wairu-*"))


@pytest.mark.parametrize("kind", ["media", "research"])
async def test_avui_opens_a_verified_preview_on_a_companion_socket(tmp_path, kind):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    workspace, home, viewer = (tmp_path / name for name in ("workspace", "owner", "viewer"))
    for directory in (workspace, home, viewer):
        directory.mkdir()
    if kind == "media":
        pytest.importorskip("PIL.Image")
        media_type, data = "image/png", TWO_TONE_PNG
        checkpoints = [(b"verified image", b"\r"), (b"SHA-256", b"\x1b")]
    else:
        media_type = "text/markdown"
        data = b"# Verified heading\n\n**Deployment findings**\n\n- Cited source\n"
        checkpoints = [
            ((b"View verified bytes", "• Cited source".encode()), b"\r"),
            (b"**Deployment findings**", b"\x1b"),
        ]
    catalog, _ = publish_artifact_batch(
        SessionJournal(home / ".local/share/wairu/journal"), str(workspace), "preview-fixture", kind=kind,
        outputs=(ProducedArtifact("Preview fixture", media_type, data),),
    )
    env = {**os.environ, "HOME": str(viewer), "TERM": "xterm-256color", "COLORTERM": "truecolor"}
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace):
                pass
            await asyncio.to_thread(
                run_terminal_case,
                [*CLI, "artifact", "list", kind, catalog, "--socket", str(endpoint), "--tui"],
                env, [(b"Preview fixture", b"\r"), *checkpoints],
                cwd=workspace, dimensions=(24, 90), line_input=False,
            )


@pytest.mark.parametrize("shareable", [False, True], ids=["private", "shareable"])
async def test_retained_council_memo_reopens_with_exact_bytes_on_a_companion_socket(tmp_path, shareable):
    from tests.unit.test_council_memo import decision
    from wairu.sessions.council_memo import format_council_memo
    from wairu.sessions.journal import JournalWriter

    workspace, home = tmp_path / "workspace", tmp_path / "home"
    workspace.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    writer = JournalWriter(journal, str(workspace), "owner", "council")
    sealed = decision("Private deployment question", 1)
    await writer.record("open", "council.opened", {})
    await writer.record("seal", "round.sealed", {"round": 1, "decision": sealed})
    await writer.record("memo", "council.closed", {**sealed, "council_id": writer.id, "rounds": [sealed]})
    args = [*CLI, "council", "memo", writer.id, "--format", "json"]
    if shareable:
        args.append("--shareable")
    env = {**os.environ, "HOME": str(home)}

    plain = await asyncio.to_thread(subprocess.run, args, cwd=workspace, env=env, capture_output=True, check=True)
    retained = await asyncio.to_thread(
        subprocess.run, [*args, "--retain-artifacts"], cwd=workspace, env=env, capture_output=True, check=True,
    )
    assert plain.stdout == retained.stdout
    assert b"/artifacts decision" in retained.stderr
    catalog = retained.stderr.decode().split()[-1]
    report = json.loads(retained.stdout)
    assert report["profile"] == ("shareable" if shareable else "private")
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace):
                pass
            access = ArtifactAccess(str(workspace), "decision", catalog, socket_path=endpoint)
            saved = await access.catalog()
            assert [item["media_type"] for item in saved["artifacts"]] == ["text/markdown", "application/json"]
            for record, expected in zip(saved["artifacts"], (
                (format_council_memo(report) + "\n").encode(), retained.stdout,
            ), strict=True):
                _, payload = await access.read_full(record["artifact_id"], expected=record["sha256"], max_bytes=65536)
                assert payload == expected and record["sha256"] == sha256(payload).hexdigest()
                assert (writer.id.encode() in payload) is not shareable
                assert (b"Private deployment question" in payload) is not shareable


@pytest.mark.parametrize("record", [False, True])
async def test_approved_media_tools_publish_exact_inline_bytes(tmp_path, monkeypatch, record):
    image = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0yYAAAAASUVORK5CYII=")
    audio = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"fixture audio"
    requests = []
    credentials = set()
    vision_models = []
    replies = iter([
        ("denied", "generate_image", {"prompt": "skip", "out_path": "denied.png"}),
        ("approved-image", "generate_image", {"prompt": "pixel", "out_path": "picture.dat"}),
        ("approved-speech", "generate_speech", {"text": "hello", "out_path": "speech.dat"}),
        ("describe", "describe_image", {"path": "picture.dat"}),
        "Media dispatch completed.",
    ])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(self.path)
            credentials.add(self.headers.get("Authorization"))
            if self.path == "/v1/chat/completions":
                inline = any(
                    isinstance(message.get("content"), list)
                    and any(part.get("type") == "image_url" for part in message["content"])
                    for message in request["messages"]
                )
                if inline:
                    vision_models.append(request["model"])
                answer = "Verified the inline image." if inline else next(replies)
                mime, reply = replacement.completion(request, answer)
                payload = reply.encode()
            elif self.path == "/v1/images/generations":
                mime = "application/json"
                payload = json.dumps({"created": 0, "data": [{"b64_json": b64encode(image).decode()}]}).encode()
            elif self.path == "/v1/audio/speech":
                mime, payload = "audio/mpeg", audio
            else:
                self.send_error(404, "Unexpected provider route")
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    approvals = []
    interrupted = False

    async def approve(tool, arguments, _context):
        nonlocal interrupted
        if record and not interrupted and arguments["out_path"] == "picture.dat":
            interrupted = True
            raise UnsettledTurn("approval_pending", "Fixture interrupted before image approval")
        approvals.append((tool.name, arguments["out_path"]))
        return arguments["out_path"] != "denied.png"

    async def check_usage(session, primary_calls):
        breakdown = "describe_image 1 · generate_image 1 · generate_speech 1"
        calls = f"{primary_calls + 1} (+2 unmetered)"
        tally = session._tool_dispatcher.usage_tally
        prompt_tokens, completion_tokens = tally.input_tokens, tally.output_tokens
        run = dict(await usage_rows(session, "run"))
        assert run["This run · Lite calls"] == calls
        assert run["This run · input / output"] == f"{prompt_tokens:,} / {completion_tokens:,} tokens"
        assert run["This run · provider tools"] == breakdown
        last = dict(await usage_rows(session, "last"))
        if record:
            assert last["Recorded input / output"] == "100 / 25 tokens · 125 total"
            assert last["Saved provider tools"] == breakdown
            assert last["Saved provider tool tokens"] == "20 in / 5 out · 1/3 complete"
        else:
            assert last["Last turn · Lite"] == f"in {prompt_tokens:,} / out {completion_tokens:,} · {calls} calls"
            assert last["Last turn · provider tools"] == breakdown
        status = dict(await status_rows(session))
        assert status["This run · Lite"] == f"{prompt_tokens + completion_tokens:,} tokens · {calls} calls"
        assert status["This run · provider tools"] == breakdown
        saved = await session._llmcore.get_session(session.llmcore_session_id)
        assistant = [message for message in saved.messages if message.role == "assistant"]
        assert len(assistant) == 5
        assert all(message.content != "Verified the inline image." for message in assistant)
        observed = assistant[-primary_calls:]
        counts = [saved_provider_usage(message.metadata) for message in observed]
        assert counts == [{"prompt_tokens": 20, "completion_tokens": 5}] * primary_calls
        assert (prompt_tokens, completion_tokens) == (20 * (primary_calls + 1), 5 * (primary_calls + 1))
        assert tally.token_sources == {"provider": primary_calls + 1}

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            config = setup_workspace(tmp_path, monkeypatch, endpoint + "/unselected",
                                     startup="openai", name="openai", adapter="openai", model="gpt-4.1-mini")
            monkeypatch.setenv("WAIRU_OPERATOR_MEDIA_KEY", "test-operator-media-loopback-only")
            config.write_text(config.read_text() + (
                '\n[providers.operator-media]\ntype="openai"\ndefault_model="gpt-3.5-turbo"\n'
                f'base_url="{endpoint}/v1"\napi_key_env_var="WAIRU_OPERATOR_MEDIA_KEY"\n'
                "\n[wairu.plugins.media]\nretain_artifacts=true\n"
            ))
            session = REPLSession(config_path=config, provider="openai", enable_tui=False, record_turns=record)
            monkeypatch.setattr(session, "_repl_approve_tool", approve)
            await session.initialize()
            try:
                prompt = "Generate the approved fixture assets."
                if record:
                    route = RouteDecision("simple", "balanced", "operator-media", "gpt-4.1-mini")
                    with pytest.raises(UnsettledTurn, match="Fixture interrupted"):
                        await session._run_cognitive_cycle(prompt, route=route)
                    assert "/v1/images/generations" not in requests
                else:
                    await session.process_input("/model operator-media:gpt-4.1-mini")
                    assert session.provider == "operator-media"
                    assert await session._run_cognitive_cycle(prompt) == "Media dispatch completed."
                    await check_usage(session, primary_calls=5)
            finally:
                await session.cleanup()
            if record:
                journal = default_journal()
                [row] = journal.streams(str(tmp_path), "coding")
                saved = CodingReceipts(journal, str(tmp_path), row["id"], parent=session.session_id)
                saved.load()
                assert saved.opened["options"].get("manual_route") is None
                assert saved.steps[1]["tool_route"] == {"instance": "operator-media", "model": "gpt-4.1-mini"}
                successor = REPLSession(config_path=config, provider=saved.opened["provider"], model=saved.opened["model"],
                                        session_id=saved.parent, resume_turn=saved, enable_tui=False)
                monkeypatch.setattr(successor, "_repl_approve_tool", approve)
                await successor.initialize()
                try:
                    assert await successor.resume_recorded_turn()
                    await check_usage(successor, primary_calls=3)
                finally:
                    await successor.cleanup()
                saved.load()
                assert saved.closed["response"] == "Media dispatch completed."
                [vision] = [usage for tool, usage in tool_usage_observations(saved.results.values())
                            if tool == "describe_image"]
                assert (vision["prompt_tokens"], vision["completion_tokens"]) == (20, 5)
        finally:
            server.shutdown()
            thread.join()

    assert approvals == [("generate_image", "denied.png"), ("generate_image", "picture.dat"),
                         ("generate_speech", "speech.dat")]
    assert requests.count("/v1/images/generations") == requests.count("/v1/audio/speech") == 1
    assert all(path.startswith("/v1/") for path in requests)
    assert credentials == {"Bearer test-operator-media-loopback-only"}
    assert vision_models == ["gpt-4.1-mini"]
    if record:
        journal = default_journal()
        [turn] = journal.streams(str(tmp_path), "coding")
        rounds = [event["body"] for event in journal.events(str(tmp_path), "coding", turn["id"])
                  if event["kind"] == "attempt.settled" and event["body"]["calls"]]
        assert len(rounds) == 4
        assert all(step["tool_route"] == {"instance": "operator-media", "model": "gpt-4.1-mini"} for step in rounds)

    def replace_originals():
        assert not (tmp_path / "denied.png").exists()
        picture, speech = tmp_path / "picture.dat", tmp_path / "speech.dat"
        assert picture.read_bytes() == image and speech.read_bytes() == audio
        picture.write_bytes(b"a later edit")
        speech.unlink()

    await asyncio.to_thread(replace_originals)

    recent = await asyncio.to_thread(
        subprocess.run, [*CLI, "artifact", "recent", "media"], capture_output=True, check=True, timeout=20,
    )
    catalogs = json.loads(recent.stdout)["catalogs"]
    assert len(catalogs) == 2
    retained = {}
    for catalog in catalogs:
        access = ArtifactAccess(str(tmp_path), "media", catalog["catalog_id"])
        [row] = (await access.catalog())["artifacts"]
        assert row["state"] == "available"
        _, raw = await access.open(row["artifact_id"], expected=row["sha256"])
        retained[row["media_type"]] = raw
        foreign = ArtifactAccess(str(tmp_path.parent), "media", catalog["catalog_id"])
        with pytest.raises(HostError, match="Unknown stream"):
            await foreign.catalog()
    assert retained == {"image/png": image, "audio/mpeg": audio}
