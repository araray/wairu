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


def test_cli_finds_new_identifier_with_no_configured_backend(tmp_path):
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
        [sys.executable, "-P", "-m", "wairu.cli.main", "index", "search", "justAdded"],
        cwd=workspace, env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert (report["strategy_selected"], report["generation"]) == ("lexical", None)
    assert [(row["file_path"], row["start_line"]) for row in report["results"]] == [("untracked.py", 1)]
    assert not (home / ".local/share/wairu/journal").exists()


def test_cli_answers_import_questions_without_a_model_or_published_index(tmp_path):
    pytest.importorskip("semantiscan.analysis")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    (workspace / "store.py").write_text("class Store: pass\n")
    (workspace / "service.py").write_text("from store import Store\n")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WAIRU_", "LLMCORE_", "SEMANTISCAN_", "XDG_"))
    }
    env["HOME"] = str(home)
    result = subprocess.run(
        [sys.executable, "-P", "-m", "wairu.cli.main", "index", "search", "what imports store?"],
        cwd=workspace, env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert report["strategy_selected"] == "dependency" and report["generation"] is None
    hit, = report["results"]
    assert hit["content"] == "from store import Store"
    assert hit["relationships"][0]["imported"] == "store.py"
    assert not (home / ".local/share/wairu/journal").exists()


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
