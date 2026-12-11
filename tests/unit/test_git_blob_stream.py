import asyncio
import hashlib
import os
import subprocess
import sys
import tracemalloc
from threading import Event

import pytest

from wairu.git_environment import git_blob_blocks, git_blob_hasher
from wairu.sessions import council_sources
from wairu.sessions.council_sources import scan_evidence_in_thread


def _oid(data, width=40):
    digest = git_blob_hasher("0" * width, len(data))
    digest.update(data)
    return digest.hexdigest()


@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
def test_stream_validates_exact_git_object_in_each_repository_format(tmp_path, object_format):
    data = (b"sample\r\n" * 10_000) + "fin😀".encode()
    subprocess.run(["git", "init", "-q", f"--object-format={object_format}"], cwd=tmp_path, check=True)
    identifier = subprocess.check_output(["git", "hash-object", "-w", "--stdin"], cwd=tmp_path, input=data).strip().decode()
    assert identifier == _oid(data, len(identifier))
    with git_blob_blocks(tmp_path, identifier, len(data)) as blocks:
        first, last = blocks
    assert len(first) == 65_536 and first + last == data


def _child(monkeypatch, script):
    launch = subprocess.Popen
    started = Event()
    processes = []

    def spawn(args, **kwargs):
        process = launch([sys.executable, "-u", "-c", script], **kwargs)
        processes.append(process)
        started.set()
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)
    return started, processes


@pytest.mark.parametrize(("sent", "diagnostic"), [
    (b"a", "blob identity"), (b"XYZ", "blob identity"), (b"abcd", "object length"),
])
def test_stream_rejects_short_corrupt_and_excess_output(tmp_path, monkeypatch, sent, diagnostic):
    _, processes = _child(monkeypatch, f"import sys; sys.stdout.buffer.write({sent!r})")
    with pytest.raises(ValueError, match=diagnostic):
        with git_blob_blocks(tmp_path, _oid(b"abc"), 3) as blocks:
            list(blocks)
    assert processes[0].returncode is not None


async def test_cancelled_evidence_task_kills_and_reaps_a_stalled_git_process(tmp_path, monkeypatch):
    started, processes = _child(monkeypatch, "import time; time.sleep(60)")
    closed = Event()

    def read(*, stop):
        try:
            with git_blob_blocks(tmp_path, _oid(b"abc"), 3, stop=stop) as blocks:
                list(blocks)
        finally:
            closed.set()

    task = asyncio.create_task(scan_evidence_in_thread(read))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(closed.wait, 3)
        assert processes[0].returncode is not None
    finally:
        if not task.done():
            task.cancel()


def test_stalled_git_process_hits_its_deadline(tmp_path, monkeypatch):
    _, processes = _child(monkeypatch, "import time; time.sleep(60)")
    with pytest.raises(ValueError, match="time limit"):
        with git_blob_blocks(tmp_path, _oid(b"abc"), 3, timeout=0.1) as blocks:
            list(blocks)
    assert processes[0].returncode is not None


def test_council_selects_the_end_of_an_exact_cap_blob_without_a_resident_copy(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    subprocess.run(["git", "init", "-q"], check=True)
    selected = "cité😀\r\n".encode()
    cap = 8 * 1024 * 1024
    prefix = cap - len(selected)
    target = tmp_path / "source.txt"
    target.write_bytes(b"x" * (prefix - 1) + b"\n" + selected)
    subprocess.run(["git", "add", "source.txt"], check=True)
    subprocess.run(["git", "-c", "user.email=fixture@example.invalid", "-c", "user.name=Fixture",
                    "commit", "-qm", "exact cap"], check=True)
    council_sources.passage_type()
    tracemalloc.start()
    try:
        packet = council_sources.freeze_sources(["lead=source.txt:2-2"], ["lead"], "HEAD")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    [entry] = packet["entries"].values()
    assert (entry["start"], entry["end"], entry["text"].encode()) == (prefix, cap, selected)
    assert peak < 2 * 1024 * 1024


@pytest.mark.parametrize("value", ["0", "65", "8.5", "true", '"32"'])
def test_configured_council_cap_requires_bounded_integer_mib(tmp_path, monkeypatch, value):
    monkeypatch.setenv("HOME", str(tmp_path))
    config = tmp_path / "trusted.toml"
    config.write_text(f"[wairu.council]\ngit_source_max_mib = {value}\n")
    with pytest.raises(ValueError, match="must be an integer from 1 to 64"):
        council_sources._source_max_mib(config)


def test_above_default_requires_streaming_producer_before_opening_blob(monkeypatch):
    monkeypatch.setitem(sys.modules, "semantiscan.indexing.passage_stream", None)

    def forbidden(*args, **kwargs):
        pytest.fail("A large object would be read with the resident producer")

    monkeypatch.setattr(council_sources, "git_blob_blocks", forbidden)
    with pytest.raises(council_sources.UnsupportedSource, match="above 8 MiB require Semantiscan"):
        council_sources._scan_blob("source.txt", "0" * 40, 8 * 1024 * 1024 + 1, [(1, 1)])


def test_workspace_citation_hashes_untracked_bytes_and_rejects_symlinks(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("requires no-follow workspace file opens")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "untracked.txt"
    content = "private prefix\r\ncité😀\r\n".encode()
    source.write_bytes(content)
    packet = council_sources.freeze_sources(["lead=untracked.txt:2-2"], ["lead", "peer"], "HEAD", workspace=True)
    assert packet["commit"] is None and not packet["seats"]["peer"]
    [entry] = packet["entries"].values()
    assert (entry["origin"], entry["text"]) == ("workspace", "cité😀\r\n")
    assert entry["revision"] == "sha256:" + hashlib.sha256(content).hexdigest()
    (tmp_path / "link.txt").symlink_to(source)
    with pytest.raises(ValueError, match="Cannot verify workspace text file"):
        council_sources.freeze_sources(["lead=link.txt:2-2"], ["lead"], "HEAD", workspace=True)


def test_workspace_citation_refuses_a_replacement_during_the_scan(tmp_path, monkeypatch):
    stream = pytest.importorskip("semantiscan.indexing.passage_stream")
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("requires no-follow workspace file opens")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.txt"
    source.write_bytes(b"old\n")
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(b"new\n")
    actual = stream.scan_source

    def replace_during_scan(name, revision, blocks, **kwargs):
        def changed():
            yield next(blocks)
            replacement.replace(source)
            yield from blocks

        return actual(name, revision, changed(), **kwargs)

    monkeypatch.setattr(stream, "scan_source", replace_during_scan)
    with pytest.raises(ValueError, match="Workspace file changed"):
        council_sources.freeze_sources(["lead=source.txt:1-1"], ["lead"], "HEAD", workspace=True)
