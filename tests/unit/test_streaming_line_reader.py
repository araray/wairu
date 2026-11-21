"""File-tool page compatibility, bounded I/O and cancellation across byte boundaries."""

import asyncio
import hashlib
import io
import threading
import tracemalloc
from pathlib import Path

import pytest

from wairu.plugins import line_reader
from wairu.plugins.builtin.files import FilesPlugin


@pytest.fixture
async def reader(tmp_path):
    plugin = FilesPlugin({"allowed_dirs": [str(tmp_path)], "max_read_size": 8})
    await plugin.initialize()
    return plugin


@pytest.mark.parametrize("block_size", [1, 2, 3, 7, 31, 65536])
async def test_unicode_pages_match_full_decode_on_all_buffer_boundaries(
    reader, tmp_path, monkeypatch, block_size
):
    monkeypatch.setattr(line_reader, "_BLOCK_BYTES", block_size)
    path = tmp_path / "mixed"
    raw = (
        "é😀123456789\r\n\r\nv\vf\f\x1cr\x1ds\x1et\x85u\u2028v\u2029q\r\na\n\r漢字0123456789"
    ).encode() + b"\xff\xe2\x82"
    path.write_bytes(raw)
    original = raw.decode(errors="replace").splitlines()
    revision = "sha256:" + hashlib.sha256(raw).hexdigest()
    for first, column, last in [
        (1, 3, len(original)),
        (2, 0, 9),
        (len(original), 2, len(original)),
    ]:
        args = {
            "path": str(path),
            "offset": first,
            "limit": last - first + 1,
            "column_offset": column,
        }
        reconstructed = {}
        for _ in range(len(raw)):
            page = await reader.read_file_lines(**args)
            assert (page["revision"], page["total_lines"]) == (revision, len(original))
            assert page["offset"] == args["offset"] and page["limit"] == args["limit"]
            assert sum(map(len, page["lines"])) <= reader.max_read_size
            for line in page["lines"]:
                number, part = line.split("|", 1)
                reconstructed[int(number)] = reconstructed.get(int(number), "") + part
            if not page["truncated"]:
                break
            args = page["next_read"]
            assert args["offset"] + args["limit"] - 1 == last
            assert args["expected_revision"] == revision
        else:
            pytest.fail("Continuation did not finish")
        expected = {n: original[n - 1] for n in range(first, last + 1)}
        expected[first] = expected[first][column:]
        assert reconstructed == expected


async def test_revision_is_checked_before_column_or_budget_errors(reader, tmp_path, monkeypatch):
    monkeypatch.setattr(line_reader, "_BLOCK_BYTES", 1)
    path = tmp_path / "data"
    for data in [b"", b"\r\n", b"abc\r", b"abc", b"\xc2"]:
        path.write_bytes(data)
        result = await reader.read_file_lines(str(path), 0, -9)
        lines = data.decode(errors="replace").splitlines()
        expected = ["1|" + lines[0]] if lines else []
        assert result["lines"] == expected
        assert result["total_lines"] == len(lines)
        assert result["offset"] == 1 and result["limit"] == -9
        assert (
            "revision changed"
            in (
                await reader.read_file_lines(
                    str(path), 999, column_offset=777, expected_revision="stale"
                )
            )["error"]
        )
    reader.max_read_size = 1
    assert (
        "revision changed"
        in (await reader.read_file_lines(str(path), expected_revision="stale"))["error"]
    )


@pytest.mark.parametrize("shape", ["one_line", "short_lines"])
async def test_page_and_continuation_have_bounded_peak_memory(reader, tmp_path, shape):
    path = tmp_path / shape
    block = b"a" * 65536 if shape == "one_line" else (b"a" * 63 + b"\n") * 1024
    with path.open("wb") as output:
        for _ in range(128):
            output.write(block)
    reader.max_read_size = 256
    args = {"path": str(path)}
    # Warm up the executor before measuring allocations made during a single scan.
    await asyncio.to_thread(lambda: None)
    for _ in range(2):
        tracemalloc.start()
        try:
            page = await reader.read_file_lines(**args)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 2 * 1024 * 1024
        assert page["total_lines"] == (1 if shape == "one_line" else 128 * 1024)
        args = page["next_read"]


async def test_cancelled_scan_closes_file_without_reading_another_block(
    reader, tmp_path, monkeypatch
):
    path = tmp_path / "data"
    path.touch()
    started, release, closed = (threading.Event() for _ in range(3))
    sizes = []
    event_loop_thread = threading.get_ident()

    class PausedStream(io.BytesIO):
        def read(self, size=-1):
            assert threading.get_ident() != event_loop_thread
            sizes.append(size)
            started.set()
            assert release.wait(5)
            return super().read(size)

        def close(self):
            super().close()
            closed.set()

    monkeypatch.setattr(
        Path, "open", lambda *args: PausedStream(b"a" * (line_reader._BLOCK_BYTES + 1))
    )
    task = asyncio.create_task(reader.read_file_lines(str(path)))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 5)
    assert sizes == [line_reader._BLOCK_BYTES]


async def test_io_failure_after_selected_text_returns_no_partial_page(
    reader, tmp_path, monkeypatch
):
    path = tmp_path / "data"
    path.touch()

    class InterruptedStream(io.BytesIO):
        def read(self, size=-1):
            assert size == line_reader._BLOCK_BYTES
            if self.tell():
                raise OSError("fixture read interrupted")
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda *args: InterruptedStream(b"selected\n"))
    result = await reader.read_file_lines(str(path), limit=1)
    assert result == {"error": "Could not read file: fixture read interrupted"}
