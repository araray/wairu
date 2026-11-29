"""File-tool page compatibility, bounded I/O and cancellation across byte boundaries."""

import asyncio
import hashlib
import io
import json
import os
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


async def test_per_call_character_cap_carries_through_a_revision_bound_continuation(reader, tmp_path):
    path = tmp_path / "wide-line"
    path.write_text("a😀e\u0301zxy\r\nsecond", encoding="utf-8")
    name = str(path)
    page = await reader.read_file_lines(name, max_chars=5)
    assert page["lines"] == ["1|a😀e"]
    assert page["next_read"] == {
        "path": name, "offset": 1, "limit": 2, "column_offset": 3,
        "expected_revision": page["revision"], "max_chars": 5,
    }
    next_page = await reader.read_file_lines(**page["next_read"])
    assert next_page["lines"] == ["1|\u0301zx"]
    assert next_page["next_read"]["max_chars"] == 5
    assert (await reader.read_file_lines(name, max_chars=999))["lines"] == ["1|a😀e\u0301zx"]
    assert (await reader.read_file_lines(name, max_chars=0)) == (await reader.read_file_lines(name))
    assert (await reader.read_file_lines(name, max_chars=-1))["error"] == "max_chars must be a nonnegative integer."

    quote = line_reader.line_page_handoff(json.dumps(next_page))
    assert quote["read_again"]["column_offset"] == 3 and quote["read_again"]["max_chars"] == 5
    assert (await reader.read_file_lines(**quote["read_again"]))["lines"] == next_page["lines"]
    assert quote["next_read"] == next_page["next_read"]
    malformed = {**next_page, "next_read": {**next_page["next_read"], "expected_revision": "stale"}}
    assert line_reader.line_page_handoff(json.dumps(malformed)) is None

    path.write_text("replacement", encoding="utf-8")
    assert "revision changed" in (await reader.read_file_lines(**next_page["next_read"]))["error"]
    assert "revision changed" in (await reader.read_file_lines(**quote["read_again"]))["error"]


async def test_compact_file_page_preserves_row_and_original_clip_boundaries(reader, tmp_path):
    path = tmp_path / "rows"
    path.write_text("a" * 510 + "\n\nthird\n")
    reader.max_read_size = 1000
    original = await reader.read_file_lines(str(path), limit=3)
    smaller = line_reader.compact_line_page(original)
    assert smaller["lines"] == original["lines"][:1]
    assert smaller["next_read"]["offset"] == 2 and smaller["next_read"]["column_offset"] == 0
    rest = await reader.read_file_lines(**smaller["next_read"])
    assert rest["lines"] == original["lines"][1:]

    clipped = await reader.read_file_lines(str(path), max_chars=5)
    unchanged_cursor = line_reader.compact_line_page(clipped)
    assert unchanged_cursor["lines"] == clipped["lines"]
    assert unchanged_cursor["next_read"] == clipped["next_read"]


@pytest.mark.parametrize("block_size", [1, 2, 3, 7, 65536])
async def test_tail_rows_use_the_same_utf8_and_newline_boundaries_as_forward_reads(reader, tmp_path, monkeypatch, block_size):
    monkeypatch.setattr(line_reader, "_BLOCK_BYTES", block_size)
    path = tmp_path / "log"
    reader.max_read_size = 1000
    for raw in (b"", b"\r\n", b"a\r\nb\r\n", "a\rb\v漢字\x85é\u2028\u2029😀".encode() + b"\xe2\x82"):
        path.write_bytes(raw)
        rows = raw.decode(errors="replace").splitlines()
        for count in (1, 3, 10_000):
            page = await reader.read_file_lines(str(path), tail_lines=count)
            first = max(1, len(rows) - count + 1)
            assert page["lines"] == [f"{i}|{row}" for i, row in enumerate(rows[first - 1:], first)]
            assert (page["offset"], page["total_lines"], page["limit"]) == (first, len(rows), count)
            assert page["revision"] == "sha256:" + hashlib.sha256(raw).hexdigest()
            assert not page["truncated"] and "next_read" not in page


async def test_tail_delivers_newest_rows_then_recovers_omissions_in_forward_order(reader, tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b"first\na\nbbb\nc\n")
    page = await reader.read_file_lines(str(path), tail_lines=3, max_chars=6)
    assert page["lines"] == ["4|c"] and page["offset"] == 4
    assert page["next_read"] == {
        "path": str(path), "offset": 2, "limit": 2, "column_offset": 0,
        "expected_revision": page["revision"], "max_chars": 6,
    }
    old = await reader.read_file_lines(**page["next_read"])
    assert old["lines"] == ["2|a"] and old["next_read"]["offset"] == 3
    assert (await reader.read_file_lines(**old["next_read"]))["lines"] == ["3|bbb"]
    path.write_bytes(b"first\na\nbbb\nc\nappended\n")
    assert "revision changed" in (await reader.read_file_lines(**page["next_read"]))["error"]
    for kwargs in ({"tail_lines": -1}, {"tail_lines": 10_001}, {"tail_lines": True}, {"tail_lines": 2, "offset": 2},
                   {"tail_lines": 2, "limit": 1}, {"tail_lines": 2, "column_offset": 1}):
        assert "error" in await reader.read_file_lines(str(path), **kwargs)


async def test_tail_compaction_keeps_already_omitted_rows_in_the_recovery_range(reader, tmp_path):
    path = tmp_path / "log"
    lines = [str(n) * 300 for n in range(1, 6)]
    path.write_text("\n".join(lines))
    reader.max_read_size = 950
    page = await reader.read_file_lines(str(path), tail_lines=4)
    assert page["offset"] == 3 and page["next_read"]["limit"] == 1
    smaller = line_reader.compact_line_page(page)
    assert smaller["lines"] == [f"5|{lines[-1]}"] and smaller["offset"] == 5
    assert smaller["next_read"] == {
        "path": str(path), "offset": 2, "limit": 3, "column_offset": 0,
        "expected_revision": page["revision"], "max_chars": 512,
    }


@pytest.mark.parametrize("shape", ["one_line", "short_lines"])
@pytest.mark.parametrize("tail", [False, True], ids=["forward", "tail"])
async def test_page_and_continuation_have_bounded_peak_memory(reader, tmp_path, shape, tail):
    path = tmp_path / shape
    block = b"a" * 65536 if shape == "one_line" else (b"a" * 63 + b"\n") * 1024
    with path.open("wb") as output:
        for _ in range(128):
            output.write(block)
    reader.max_read_size = 256
    args = {"path": str(path), **({"tail_lines": 500} if tail else {})}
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
        if tail and "tail_lines" in args:
            if shape == "one_line":
                assert page["lines"] == [] and page["next_read"]["offset"] == 1
            else:
                assert page["lines"][-1] == f"{page['total_lines']}|" + "a" * 63
        args = page["next_read"]


async def test_cancelled_scan_closes_file_without_reading_another_block(
    reader, tmp_path, monkeypatch
):
    path = tmp_path / "data"
    path.write_bytes(b"a" * (line_reader._BLOCK_BYTES + 1))
    started, release, closed = (threading.Event() for _ in range(3))
    sizes = []
    event_loop_thread = threading.get_ident()

    class PausedStream(io.FileIO):
        def read(self, size=-1):
            assert threading.get_ident() != event_loop_thread
            sizes.append(size)
            started.set()
            assert release.wait(5)
            return super().read(size)

        def close(self):
            super().close()
            closed.set()

    monkeypatch.setattr(Path, "open", lambda *args: PausedStream(path, "rb"))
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
    path.write_bytes(b"selected\n")

    class InterruptedStream(io.FileIO):
        def read(self, size=-1):
            assert size == line_reader._BLOCK_BYTES
            if self.tell():
                raise OSError("fixture read interrupted")
            return super().read(size)

    monkeypatch.setattr(Path, "open", lambda *args: InterruptedStream(path, "rb"))
    result = await reader.read_file_lines(str(path), limit=1)
    assert result == {"error": "Could not read file: fixture read interrupted"}


@pytest.mark.parametrize("change", ["append", "truncate", "rewrite"])
async def test_file_changed_during_scan_never_returns_selected_bytes(
    reader, tmp_path, monkeypatch, change
):
    path = tmp_path / "shared"
    path.write_bytes(b"old\n" + b"x" * 96)
    original = path.stat()
    monkeypatch.setattr(line_reader, "_BLOCK_BYTES", 16)
    reads = []

    class ChangingStream(io.FileIO):
        def read(self, size=-1):
            block = super().read(size)
            reads.append(len(block))
            if change == "append":
                # A writer appends faster than the scanner can consume.
                assert len(reads) <= 8
                with io.FileIO(path, "ab") as writer:
                    writer.write(b"y" * 32)
            elif len(reads) == 1:
                with io.FileIO(path, "r+b") as writer:
                    if change == "truncate":
                        writer.truncate(5)
                    else:
                        writer.write(b"new\n")
                if change == "rewrite":
                    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns + 10**9))
            return block

    monkeypatch.setattr(Path, "open", lambda *args: ChangingStream(path, "rb"))
    result = await reader.read_file_lines(str(path), limit=1)
    assert result == {
        "error": "File changed during read. Start a new read to inspect the current file."
    }
    if change == "append":
        assert sum(reads) <= original.st_size + 16


async def test_readable_file_with_zero_reported_size_is_scanned(reader, tmp_path, monkeypatch):
    # procfs and other virtual files often report a size of zero.
    from types import SimpleNamespace

    path = tmp_path / "virtual"
    path.write_bytes(b"first\r\nsecond\n")
    monkeypatch.setattr(line_reader, "_BLOCK_BYTES", 1)
    fake_stat = SimpleNamespace(st_size=0, st_mtime_ns=1, st_ctime_ns=1)
    monkeypatch.setattr(line_reader, "fstat", lambda fd: fake_stat)
    page = await reader.read_file_lines(str(path), offset=2)
    assert page["lines"] == ["2|second"] and page["total_lines"] == 2
