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
generation = sys.argv[6] if len(sys.argv) > 6 else None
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
    if mode == "pin":
        async def park_before_retrieval(query, *, collection, **kwargs):
            temporary = staged.with_suffix(".tmp")
            temporary.write_text(collection)
            temporary.replace(staged)
            await asyncio.Event().wait()

        api.retrieve = park_before_retrieval
    if mode in ("observe", "pin"):
        result = await index.search(api, "example", "default", top_k=1,
                                    strategy="hybrid", retrieval_config=None, generation=generation)
    elif mode == "prune":
        result = await index.prune(api, "default", keep=1)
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


@pytest.mark.skipif(os.name != "posix", reason="requires SIGKILL")
def test_prune_waits_for_a_retained_generation_search_in_another_process(tmp_path):
    pytest.importorskip("chromadb")
    pytest.importorskip("semantiscan.api")
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    (root / "sample.py").write_text("def example(): return 1\n")
    marker = tmp_path / "reader"
    argv = [
        sys.executable,
        "-c",
        _WORKER,
        str(root),
        str(tmp_path / "chroma"),
        str(tmp_path / "journal"),
        str(marker),
    ]

    def run(mode):
        completed = subprocess.run([*argv, mode], capture_output=True, text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    initial = run("build")
    older = initial["result"]["generation"]
    old_collection = f"wairu-code-{older}"
    current = run("build")["result"]["generation"]
    assert current != older
    reader = subprocess.Popen(
        [*argv, "pin", older], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 30
        while not marker.is_file() and reader.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.is_file() and marker.read_text() == old_collection
        blocked = run("prune")
        assert blocked["result"]["generations"] == [{"generation": older, "status": "in_use"}]
        assert old_collection in blocked["stored"] and reader.poll() is None
    finally:
        if reader.poll() is None:
            reader.kill()
        _, stderr = reader.communicate(timeout=10)
    assert reader.returncode == -signal.SIGKILL, stderr
    removed = run("prune")
    assert removed["result"]["generations"] == [
        {"generation": older, "status": "pruned", "keyword_removed": True}
    ]
    assert removed["stored"] == [f"wairu-code-{current}"]
    assert run("observe")["result"]["generation"] == current
