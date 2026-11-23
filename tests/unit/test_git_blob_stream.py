import asyncio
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
