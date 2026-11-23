"""Recover an interrupted semantic build across real process death."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

_WORKER = """
import asyncio
import json
import sys
from pathlib import Path

from chromadb import PersistentClient
from semantiscan.adapters._chromadb_store import ChromaDBVectorStore
from semantiscan.adapters.standalone import SimpleEmbedder
from semantiscan.api import SemantiscanAPI

from wairu.plugins import code_index
from wairu.sessions.journal import SessionJournal

root, store, journal, staged = map(Path, sys.argv[1:5])
mode = sys.argv[5]
code_index.default_journal = lambda: SessionJournal(journal)

async def main():
    api = SemantiscanAPI(
        storage=ChromaDBVectorStore(client=PersistentClient(path=str(store))),
        embedder=SimpleEmbedder(dim=16),
    )
    index = code_index.WorkspaceCodeIndex(root, root, ())
    if mode == "interrupt":
        ingest = api.index_codebase

        async def park_after_write(path, *, collection, **kwargs):
            stats = await ingest(path, collection=collection, **kwargs)
            assert stats.chunks_embedded > 0 and not stats.has_errors
            temporary = staged.with_suffix(".tmp")
            temporary.write_text(collection)
            temporary.replace(staged)
            await asyncio.Event().wait()

        api.index_codebase = park_after_write
    if mode == "observe":
        result = await index.search(api, "example", "default", top_k=1,
                                    strategy="hybrid", retrieval_config=None)
    else:
        result = await index.build(api, ".", "default", {})
    print(json.dumps({"result": result, "stored": await api.list_collections()}), flush=True)

asyncio.run(main())
"""


@pytest.mark.skipif(os.name != "posix", reason="requires SIGKILL")
def test_interrupted_build_is_reclaimed_and_the_old_index_remains_searchable(tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("semantiscan.api")
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    (root / "sample.py").write_text("def example(): return 1\n")
    staged = tmp_path / "staged"
    argv = [
        sys.executable,
        "-c",
        _WORKER,
        str(root),
        str(tmp_path / "chroma"),
        str(tmp_path / "journal"),
        str(staged),
    ]

    def run(mode, *, command=argv):
        process = subprocess.run([*command, mode], capture_output=True, text=True, timeout=30)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    original = run("build")
    active = original["result"]["generation"]
    assert original["result"]["status"] == "success"
    (active_name,) = original["stored"]
    child = subprocess.Popen(
        [*argv, "interrupt"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 30
        while not staged.is_file() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert staged.is_file(), "Indexing did not reach the acknowledged staging write"
        staged_name = staged.read_text()
        assert child.poll() is None and staged_name != active_name
    finally:
        if child.poll() is None:
            child.kill()
        _, stderr = child.communicate(timeout=10)
    assert child.returncode == -signal.SIGKILL, stderr

    observed = run("observe")
    assert observed["result"]["generation"] == active
    assert observed["result"]["retrieval_components"] == ["bm25", "vector"]
    assert observed["result"]["results"][0]["file_path"] == "sample.py"
    assert set(observed["stored"]) == {active_name, staged_name}

    other_store = [*argv]
    other_store[4] = str(tmp_path / "other-chroma")
    elsewhere = run("build", command=other_store)
    assert elsewhere["result"]["staging_reclaimed"] == 0
    keywords = tmp_path / "journal" / "keyword-index"
    assert not (keywords / f"{staged_name.removeprefix('wairu-code-')}.sqlite3").exists()

    recovered = run("build")
    assert recovered["result"]["status"] == "success"
    assert recovered["result"]["staging_reclaimed"] == 1
    assert set(recovered["stored"]) == {
        active_name,
        f"wairu-code-{recovered['result']['generation']}",
    }
    assert run("observe")["result"]["generation"] == recovered["result"]["generation"]
