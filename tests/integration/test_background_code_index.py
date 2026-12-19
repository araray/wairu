"""Exercise the index's operator entry points with a real supervised worker."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.mark.parametrize("query, strategy", [("justAdded", "lexical"), ("Where is the just added function?", "live-keyword")])
def test_cli_finds_new_code_with_no_configured_backend(tmp_path, query, strategy):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    (workspace / "untracked.py").write_text("def justAdded(): return True\n")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WAIRU_", "LLMCORE_", "SEMANTISCAN_", "XDG_"))
    }
    env["HOME"] = str(home)
    result = subprocess.run(
        [sys.executable, "-P", "-m", "wairu.cli.main", "index", "search", query],
        cwd=workspace, env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert (report["strategy_selected"], report["generation"]) == (strategy, None)
    assert [(row["file_path"], row["start_line"]) for row in report["results"]] == [("untracked.py", 1)]
    assert not (home / ".local/share/wairu/journal").exists()


@pytest.mark.parametrize("typescript", [False, True], ids=["python", "typescript"])
def test_cli_answers_import_questions_without_a_model_or_published_index(tmp_path, typescript):
    pytest.importorskip("semantiscan.analysis")
    if typescript:
        pytest.importorskip("tree_sitter_typescript")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    source, consumer, statement, query = (("store.ts", "service.ts", "import './store.js';", "what imports store.ts?")
                                          if typescript else ("store.py", "service.py", "from store import Store", "what imports store?"))
    (workspace / source).write_text("export class Store {}\n" if typescript else "class Store: pass\n")
    (workspace / consumer).write_text(statement + "\n")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WAIRU_", "LLMCORE_", "SEMANTISCAN_", "XDG_"))
    }
    env["HOME"] = str(home)
    def cli(*args):
        return subprocess.run([sys.executable, "-P", "-m", "wairu.cli.main", "index", *args],
                              cwd=workspace, env=env, capture_output=True, text=True, timeout=20)

    receipt = tmp_path / "imports.json"
    result = cli("search", query, "--receipt", str(receipt))
    assert result.returncode == 0, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert report["strategy_selected"] == "dependency" and report["generation"] is None
    hit, = report["results"]
    assert hit["content"] == statement and hit["relationships"][0]["imported"] == source
    if typescript:
        (workspace / "store.js").write_text("export class Store {}\n")
        refused = cli("verify", str(receipt), "--checkout", str(workspace))
        assert refused.returncode == 1, refused.stderr
        verification = json.loads(refused.stdout)
        assert verification["status"] == "source_mismatch"
        [checked] = verification["source_checks"]
        assert checked["status"] == "current"
        assert checked["imported_sources"] == [{"path": source, "status": "resolution_changed"}]
    assert not (home / ".local/share/wairu/journal").exists()


async def test_local_search_refreshes_stale_files_alongside_verified_index_hits(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.retrieval.keyword_snapshot")
    pytest.importorskip("avui")
    from types import SimpleNamespace

    from wairu.plugins.code_index import LOCAL_STALE_OVERLAY
    from wairu.repl.code_search import search_summary, search_workspace
    from wairu.sessions import code_index_job
    from wairu.sessions.code_search_receipt import MIXED_SCHEMA, verify_code_search_receipt
    from wairu.tui.file_picker import DraftFiles

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    await asyncio.to_thread(subprocess.run, ["git", "init", "--quiet", str(workspace)], check=True)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for filename in ("parser.py", "store.py", "changed.py", "hidden.py"):
        (workspace / filename).write_text(f"# durable receipt originally indexed in {filename}\n")
    introduced = workspace / "introduced.py"
    introduced.write_text("# this file used to contain unrelated source\n")
    await asyncio.to_thread(subprocess.run, ["git", "add", "."], check=True)
    await asyncio.to_thread(subprocess.run, [
        "git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "initial",
    ], check=True)

    async def unexpected_provider(*_args):
        pytest.fail("Local search initialized a provider")

    monkeypatch.setattr(code_index_job, "_client", unexpected_provider)
    build = await code_index_job.run_index_build(code_index_job.prepare_index_request(None, keyword_only=True))
    assert build["chunks_stored"] == 5
    generation = build["generation"]
    changed = workspace / "changed.py"
    changed.write_bytes(b"# inserted line\r\n# durable receipt verified in the current file\r\n")
    (workspace / "hidden.py").write_text("# durable receipt suppressed by a new ignore rule\n")
    (workspace / ".gitignore").write_text("hidden.py\nignored_new.py\n")

    report = await search_workspace(SimpleNamespace(config_path=None), "durable receipt --top 3")
    assert report["strategy_selected"] == LOCAL_STALE_OVERLAY and report["generation"] == generation
    assert report["retrieval_components"] == ["bm25", "stale_keyword_scan", "working_tree_keyword_scan"]
    assert {row["file_path"] for row in report["results"]} == {"parser.py", "store.py", "changed.py"}
    assert {row["file_path"] for row in report["withheld"] if row["status"] == "stale"} == {"changed.py", "hidden.py"}
    assert "Live matches from 1 changed file" in search_summary(report)
    _, current, _ = report["results"]
    assert current["file_path"] == "changed.py" and "chunk_id" not in current
    assert current["start_line"] == 2 and current["content"] == "# durable receipt verified in the current file"
    quote = DraftFiles(workspace, [workspace]).quote_search_hit(current)
    assert "lines 2-2" in quote and current["file_revision"] in quote and current["content"] in quote

    introduced.write_text("# newly introduced durable receipt in a tracked file\n")
    (workspace / "new review.py").write_text("# durable receipt in a new file\n")
    (workspace / "ignored_new.py").write_text("# durable receipt in an ignored file\n")
    report = await search_workspace(SimpleNamespace(config_path=None), "durable receipt --top 5")
    assert report["strategy_selected"] == LOCAL_STALE_OVERLAY and report["generation"] == generation
    assert {row["file_path"] for row in report["results"]} == {
        "parser.py", "store.py", "changed.py", "introduced.py", "new review.py",
    }
    for path in ("introduced.py", "new review.py"):
        hit = next(row for row in report["results"] if row["file_path"] == path)
        assert hit["strategy"] == "live-keyword" and "chunk_id" not in hit
        assert (workspace / path).read_text().strip() in DraftFiles(workspace, [workspace]).quote_search_hit(hit)

    retained = await code_index_job.run_index_search(None, "durable receipt", generation=generation, top_k=3)
    assert {row["file_path"] for row in retained["results"]} == {"parser.py", "store.py"}

    receipt = tmp_path / "mixed.json"
    saved = await code_index_job.run_index_search(None, "durable receipt", strategy="local", top_k=5, receipt=receipt)
    assert saved["receipt"]["schema"] == MIXED_SCHEMA
    verified = verify_code_search_receipt(receipt, expect=saved["receipt"]["sha256"], source_root=workspace)
    assert verified["source_verified"] is True
    assert [hit["locator"]["normalization"] for hit in verified["hits"]] == [
        "indexed-lines-v1", "numbered-lines-v1", "indexed-lines-v1", "numbered-lines-v1", "numbered-lines-v1",
    ]
    changed.write_text("# later edit\n")
    checked = verify_code_search_receipt(receipt, source_root=workspace)
    assert checked["status"] == "source_mismatch"
    assert [row["status"] for row in checked["source_checks"]] == ["current", "stale", "current", "current", "current"]


async def test_keyword_only_build_search_and_prune_stay_local(tmp_path, monkeypatch, capsys):
    pytest.importorskip("semantiscan.retrieval.keyword_snapshot")
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.plugins.code_index import WorkspaceCodeIndex
    from wairu.repl.code_search import search_summary, search_workspace
    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions import code_index_job
    from wairu.sessions.journal import default_journal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    await asyncio.to_thread(subprocess.run, ["git", "init", "--quiet", str(workspace)], check=True)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    source = workspace / "store.py"
    source.write_text("def durableReceipt(): return 17\n")
    (workspace / ".gitignore").write_text("ignored.py\n")
    (workspace / "ignored.py").write_text("def durableReceipt(): return 99\n")
    (workspace / "alias.py").symlink_to(source)

    async def unexpected(*args):
        pytest.fail("A keyword-only operation initialized a provider")

    monkeypatch.setattr(code_index_job, "_client", unexpected)
    request = code_index_job.prepare_index_request(None, keyword_only=True)
    original = await code_index_job.run_index_build(request)
    assert original["status"] == "success" and original["keyword_index"] and not original["vector_index"]
    assert original["chunks_stored"] == 1 and original["chunks_embedded"] == 0
    argv = code_index_job.IndexLaunch(request, 1800).argv
    assert json.loads(argv[-1])["keyword_only"] is True

    report = await code_index_job.run_index_search(None, "durable receipt")
    assert report["retrieval_components"] == ["bm25"] and report["degradation"] == ["vector_not_indexed"]
    [hit] = report["results"]
    assert hit["file_path"] == "store.py" and hit["content"] == "def durableReceipt(): return 17"
    dense = await code_index_job.run_index_search(None, "durable receipt", strategy="dense")
    assert dense["status"] == "error" and dense["degradation"] == ["vector_not_indexed"]

    source.write_text("def durableReceipt(): return 29\n")
    stale = await code_index_job.run_index_search(None, "durable receipt", strategy="sparse")
    assert not stale["results"] and stale["withheld"][0]["status"] == "stale"
    current = await search_workspace(SimpleNamespace(config_path=None), "Where is the durable receipt?")
    assert (current["strategy_selected"], current["generation"]) == ("live-keyword", None)
    assert current["withheld"][0]["status"] == "stale"
    assert "no_verified_index_hits" in current["degradation"]
    assert current["results"][0]["content"] == "def durableReceipt(): return 29"

    journal = default_journal()
    directory = journal.path.parent / "keyword-index"
    abandoned = "f" * 32
    (directory / f"{abandoned}.sqlite3").touch()
    index = WorkspaceCodeIndex(workspace, workspace, ())
    with journal.transaction(write=True) as db:
        db.execute("INSERT INTO code_index_keyword_staging VALUES (?, ?)",
                   (index.collection_stream(request.collection), abandoned))
    latest = await code_index_job.run_index_build(request)
    assert latest["staging_reclaimed"] == 1 and not (directory / f"{abandoned}.sqlite3").exists()
    older = original["generation"]
    listed = await asyncio.to_thread(CliRunner().invoke, app, ["index", "list", "--limit", "1"])
    assert listed.exit_code == 0, listed.output
    inventory = json.loads(listed.stdout)
    [active] = inventory["generations"]
    assert active["generation"] == inventory["active_generation"] == latest["generation"]
    assert active["active"] and active["keyword_available"] and not active["vector_index"]
    assert active["source_root"] == "." and active["chunks"] == 1
    assert inventory["next_before"] == active["sequence"]
    previous = code_index_job.run_index_list(None, before=inventory["next_before"], limit=1)
    [retained_row] = previous["generations"]
    assert retained_row["generation"] == older and not retained_row["active"]
    assert previous["next_before"] is None
    assert code_index_job.run_index_list(None, collection="other")["generations"] == []
    assert [(row["generation"], row["active"]) for row in index.list_keyword_generations(journal)["generations"]] == [
        (latest["generation"], True), (older, False),
    ]
    restricted = WorkspaceCodeIndex(workspace, workspace, (str(workspace / "other"),))
    assert restricted.list_keyword_generations(journal)["generations"] == []

    session = SimpleNamespace(config_path=None, _config={})
    handler = REPLCommandHandler(session)
    complete = handler.registry.complete
    launch = "/swarm launch --code-index"
    assert complete(f"{launch} def") == [
        (f"{launch} default@{latest['generation']}", "Active keyword index"),
        (f"{launch} default@{older}", "Retained keyword index"),
    ]
    assert complete(f"{launch}=default@{older}") == [
        (f"{launch}=default@{older}", "Retained keyword index"),
    ]
    session._config = {"wairu": {"plugins": {"files": {"allowed_dirs": [str(workspace / "other")]}}}}
    assert not complete(f"{launch} def")
    session._config = {}
    assert await handler.handle("/index list --limit 1")
    rendered = capsys.readouterr().out
    assert latest["generation"] in rendered and "--before" in rendered

    retained = await search_workspace(SimpleNamespace(config_path=None), f"durableReceipt --generation {older}")
    assert retained["generation"] == older and retained["strategy_requested"] == "sparse"
    assert not retained["results"] and retained["withheld"][0]["status"] == "stale"
    assert f"Index generation {older}" in search_summary(retained)
    assert (await code_index_job.run_index_search(None, "durable receipt", generation=older, collection="other"))[
        "status"
    ] == "generation_unavailable"

    source.write_text("def durableReceipt(): return 17\n")
    cli = await asyncio.to_thread(CliRunner().invoke, app, ["index", "search", "durable receipt", "--generation", older])
    assert cli.exit_code == 0, cli.output
    exact = json.loads(cli.stdout)
    assert exact["generation"] == older and exact["results"] == report["results"]
    preview = await asyncio.to_thread(
        CliRunner().invoke, app, ["index", "prune", "--keep", "1", "--dry-run", "--discard-closed-swarm-retries"],
    )
    assert preview.exit_code == 0, preview.output
    assert json.loads(preview.stdout)["generations"] == [
        {"generation": older, "vector_index": False, "status": "eligible"},
    ]
    pruned = await code_index_job.run_index_prune(None, collection="", keep=1, dry_run=False)
    assert pruned["active_generation"] == latest["generation"] and pruned["status"] == "success"
    assert not (directory / f"{original['generation']}.sqlite3").exists()
    assert (directory / f"{latest['generation']}.sqlite3").is_file()
    inventory = code_index_job.run_index_list(None)
    assert [row["generation"] for row in inventory["generations"]] == [latest["generation"]]
    assert [row["generation"] for row in index.list_keyword_generations(journal)["generations"]] == [latest["generation"]]
    assert complete(f"{launch} default@{older}") == []
    missing = await code_index_job.run_index_search(None, "durable receipt", generation=older)
    assert missing["status"] == "generation_unavailable" and missing["generation"] == older
    assert missing["results"] == []


@pytest.mark.parametrize("flags", [("--keyword-only",), ("--foreground",)], ids=["background", "foreground"])
def test_index_build_reports_missing_semantiscan_before_admitting_work(tmp_path, monkeypatch, flags):
    from unittest.mock import Mock

    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.journal import default_journal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    (workspace / "sample.py").write_text("def publishedIndex(): return 101\n")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setitem(sys.modules, "semantiscan.retrieval.keyword_snapshot", None)
    start_job = Mock(return_value={"job_id": "unexpected"})
    monkeypatch.setattr("wairu.sessions.code_index_job.IndexLaunch.start", start_job)

    cli = CliRunner()
    refused = cli.invoke(app, ["index", "build", *flags])
    assert refused.exit_code == 1 and "wairu[rag]" in refused.stderr, refused.output
    assert "--strategy live-keyword" in refused.stderr and not refused.stdout
    start_job.assert_not_called()

    search = cli.invoke(app, ["index", "search", "publishedIndex", "--strategy", "live-keyword"])
    assert search.exit_code == 0, search.output
    [hit] = json.loads(search.stdout)["results"]
    assert (hit["file_path"], hit["start_line"]) == ("sample.py", 1)
    assert not default_journal().path.exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX local jobs")
def test_keyword_only_background_cli_publishes_a_searchable_generation(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = tmp_path / "profile.toml"
    config.write_text('[embedding]\nenabled=false\n[storage.vector]\ntype=""\n')
    (workspace / "sample.py").write_text("def publishedIndex(): return 101\n")
    runner = CliRunner()
    launch = runner.invoke(app, ["--config", str(config), "index", "build", "--keyword-only", "--session", "owner"])
    assert launch.exit_code == 0, launch.output
    job = json.loads(launch.stdout)["job_id"]
    jobs = ProcessJobs(default_journal(), workspace, "owner")
    deadline = time.monotonic() + 25
    while (row := jobs.inspect(job))["state"] in {"queued", "running", "stopping"} and time.monotonic() < deadline:
        time.sleep(0.05)
    assert row["returncode"] == 0, jobs.read(job, "stderr", 0, 8192)
    result = runner.invoke(app, ["--config", str(config), "index", "search", "published index"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["vector_index"] is False and report["retrieval_components"] == ["bm25"]
    assert [hit["file_path"] for hit in report["results"]] == ["sample.py"]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX local jobs")
def test_background_index_can_be_observed_stopped_and_rebuilt(tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("semantiscan.api")
    pytest.importorskip("openai")

    entered = threading.Event()
    release = threading.Event()
    release.set()

    class Embeddings(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/embeddings"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            entered.set()
            if not release.wait(45):
                self.send_error(504)
                return
            response = json.dumps(
                {
                    "object": "list",
                    "model": body["model"],
                    "data": [
                        {"object": "embedding", "index": i, "embedding": [0.3, 0.6, 0.1]}
                        for i, _ in enumerate(body["input"])
                    ],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }
            ).encode()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        def log_message(self, *args):
            pass

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    (workspace / "first.py").write_text("def stableSymbol(): return 1\n")
    config = tmp_path / "fixture.toml"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WAIRU_", "LLMCORE_", "SEMANTISCAN_"))
    }
    env.update(HOME=str(home), NO_PROXY="localhost,127.0.0.1", ANONYMIZED_TELEMETRY="False")
    command = [sys.executable, "-P", "-m", "wairu.cli.main", "--config", str(config)]

    def invoke(*args):
        return subprocess.run(
            [*command, *args],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def cli(*args):
        finished = invoke(*args)
        assert finished.returncode == 0, (finished.stdout, finished.stderr)
        return json.loads(finished.stdout)

    def settle(job_id):
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            row = cli("jobs", "show", job_id, "--session", "dev")
            if row["state"] not in {"queued", "running", "stopping"}:
                return row
            time.sleep(0.05)
        pytest.fail("Code index job did not settle")

    with ThreadingHTTPServer(("127.0.0.1", 0), Embeddings) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        config.write_text(
            '[llmcore]\ndefault_provider="openai"\ndefault_model="gpt-4o-mini"\n'
            'default_embedding_model="openai:text-embedding-3-small"\n'
            f'[providers.openai]\nenabled=true\napi_key="fixture"\nbase_url="{base_url}"\n'
            f'[embedding.openai]\napi_key="fixture"\nbase_url="{base_url}"\n'
            "[embedding.cache]\nenabled=false\n"
            '[storage.vector]\ntype="chromadb"\n'
            f"path={json.dumps(str(tmp_path / 'chroma'))}\n"
        )
        try:
            foreground = cli("index", "build", "--foreground", "--collection", "review")
            assert foreground["chunks_stored"] == 1 and foreground["keyword_index"]
            original = foreground["generation"]
            (workspace / "second.py").write_text("def addedSymbol(): return 2\n")
            entered.clear()
            release.clear()
            job = cli("index", "build", "--collection", "review", "--session", "dev")
            job_id = job["job_id"]
            try:
                assert entered.wait(25), cli("jobs", "read", job_id, "--stream", "stderr")
                first_page = cli("jobs", "read", job_id, "--wait", "3")
                assert any(
                    json.loads(line)["event"] == "index.progress"
                    for line in first_page["text"].splitlines()
                )
                old = cli(
                    "index",
                    "search",
                    "stableSymbol",
                    "--strategy",
                    "sparse",
                    "--collection",
                    "review",
                    "--receipt",
                    str(tmp_path / "original-search.json"),
                )
                assert (
                    old["generation"] == original and old["results"][0]["file_path"] == "first.py"
                )
                assert invoke("jobs", "show", job_id, "--session", "other").returncode == 1
            finally:
                cli("jobs", "stop", job_id, "--session", "dev")
                state = settle(job_id)
                release.set()
            assert state["state"] == "cancelled", state
            after_stop = cli(
                "index", "search", "stableSymbol", "--strategy", "sparse", "--collection", "review"
            )
            assert after_stop["generation"] == original

            next_job = cli("index", "build", "--collection", "review", "--session", "dev")["job_id"]
            assert settle(next_job)["returncode"] == 0
            records = cli("jobs", "read", next_job, "--limit", "10000")
            result = json.loads(records["text"].splitlines()[-1])
            assert result["event"] == "index.finished" and result["status"] == "success"
            hits = cli(
                "index", "search", "addedSymbol", "--strategy", "sparse", "--collection", "review"
            )
            assert hits["generation"] == result["generation"] != original
            ranked = hits["results"][0]
            assert ranked["file_path"] == "second.py"
            assert ranked["next_read"]["path"] == str(workspace / "second.py")
            assert ranked["next_read"]["expected_revision"] == ranked["file_revision"]

            assert cli("index", "prune", "--collection", "review", "--dry-run")["generations"] == []
            preview = cli("index", "prune", "--collection", "review", "--keep", "1", "--dry-run")
            archived = home / ".local/share/wairu/journal/keyword-index" / f"{original}.sqlite3"
            assert preview["generations"] == [{"generation": original, "status": "eligible"}]
            assert archived.is_file()
            pruned = cli("index", "prune", "--collection", "review", "--keep", "1")
            assert pruned["generations"] == [
                {
                    "generation": original,
                    "status": "pruned",
                    "keyword_removed": True,
                }
            ]
            assert not archived.exists()
            receipt = tmp_path / "original-search.json"
            old_digest = old["receipt"]["sha256"]
            confirmed = cli("index", "verify", str(receipt), "--expect", old_digest, "--checkout", ".")
            assert confirmed["source_verified"] and confirmed["scope"]["generation"] == original
            hit, = confirmed["hits"]
            assert hit["candidate_rank"] == 1 and hit["path"] == "first.py"
            assert hit["excerpt"] == "def stableSymbol(): return 1"
            assert "next_read" not in hit
            (workspace / "first.py").write_text("def stableSymbol(): return 9\n")
            elsewhere = tmp_path / "isolated"
            elsewhere.mkdir()
            portable = subprocess.run(
                [sys.executable, "-P", "-m", "wairu.cli.main", "index", "verify", str(receipt), "--expect", old_digest],
                cwd=elsewhere, env={**env, "HOME": str(elsewhere)}, capture_output=True, text=True, timeout=30,
            )
            assert portable.returncode == 0, (portable.stdout, portable.stderr)
            historical = json.loads(portable.stdout)
            assert historical["source_verified"] is None and historical["hits"] == [hit]
            stale = invoke("index", "verify", str(receipt), "--checkout", ".")
            assert stale.returncode == 1 and json.loads(stale.stdout)["status"] == "source_mismatch"
            assert (
                cli("index", "prune", "--collection", "review", "--keep", "1")["generations"] == []
            )
        finally:
            release.set()
            server.shutdown()
            thread.join(timeout=5)


async def test_changed_index_profile_is_rejected_before_connecting(tmp_path, monkeypatch):
    from wairu.sessions import code_index_job

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    await asyncio.to_thread(subprocess.run, ["git", "init", "--quiet", str(workspace)], check=True)
    monkeypatch.chdir(workspace)
    config = tmp_path / "profile.toml"
    config.write_text('[wairu.plugins.semantiscan]\ncollection="before"\n')
    request = code_index_job.prepare_index_request(config)
    config.write_text('[wairu.plugins.semantiscan]\ncollection="after"\n')

    async def unexpected(*args):
        pytest.fail("A changed profile reached the client")

    monkeypatch.setattr(code_index_job, "_client", unexpected)
    with pytest.raises(code_index_job.IndexRequestError, match="profile changed"):
        await code_index_job.run_index_build(request)


async def test_approved_keyword_index_accepts_identical_reinstalled_defaults(tmp_path, monkeypatch):
    import wairu.config
    from wairu.sessions import code_index_job

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    await asyncio.to_thread(subprocess.run, ["git", "init", "--quiet", str(workspace)], check=True)
    (workspace / "sample.py").write_text("def durable_job(): return 1\n")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    defaults = wairu.config.get_default_config_path().read_bytes()
    first, reinstalled = tmp_path / "original.toml", tmp_path / "reinstalled.toml"
    first.write_bytes(defaults)
    reinstalled.write_bytes(defaults)
    profile = tmp_path / "profile.toml"
    profile.write_text('[wairu.plugins.semantiscan]\ncollection="portable_defaults"\n')
    monkeypatch.setattr(wairu.config, "get_default_config_path", lambda: first)
    request = code_index_job.prepare_index_request(profile, keyword_only=True)
    monkeypatch.setattr(wairu.config, "get_default_config_path", lambda: reinstalled)
    report = await code_index_job.run_index_build(request)
    assert report["status"] == "success" and report["chunks_stored"] == 1 and report["vector_index"] is False

    reinstalled.write_bytes(defaults + b"\n# Package defaults changed.\n")
    with pytest.raises(code_index_job.IndexRequestError, match="profile changed"):
        await code_index_job.run_index_build(request)


async def test_session_index_worker_rejects_a_different_backend(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from wairu.plugins.registry import workspace_semantiscan_config
    from wairu.sessions import code_index_job
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / ".git").mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(
        code_index_job, "default_journal", lambda: SessionJournal(tmp_path / "journal")
    )
    config = tmp_path / "profile.toml"
    config.write_text('[wairu.plugins.semantiscan]\ncollection="review"\n')
    settings = workspace_semantiscan_config({"semantiscan": {"collection": "review"}})
    client = SimpleNamespace(
        get_config_file_path=lambda: str(config),
        get_runtime_config=lambda: {
            "storage": {"vector": {"path": "approved"}},
            "embedding": {"openai": {"api_key": "fixture-private-key"}},
        },
    )
    launch = code_index_job.prepare_session_index(client, settings, {}, scope="runtime")
    assert "fixture-private-key" not in " ".join(launch.argv)
    changed = SimpleNamespace(
        get_runtime_config=lambda: {"storage": {"vector": {"path": "changed"}}}, close=AsyncMock()
    )
    monkeypatch.setattr(code_index_job, "_client", AsyncMock(return_value=changed))
    with pytest.raises(code_index_job.IndexRequestError, match="background backend differs"):
        await code_index_job.run_index_build(launch.request)
    changed.close.assert_awaited_once()
