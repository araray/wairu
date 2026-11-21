"""The plain read_file tool clips text without scanning large unselected suffixes."""

import asyncio
import io
import threading
from pathlib import Path

import pytest

from wairu.plugins.builtin.shell import ShellPlugin


@pytest.mark.parametrize("limit", [-3, -1, 0, 1, 7, 65535, 65536, 65537, 10**30])
async def test_prefix_matches_previous_text_and_size(tmp_path, limit):
    path = tmp_path / "data"
    plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)], "max_read_size": limit})
    await plugin.initialize()
    for raw in [
        b"", b"\r", b"\r\n", b"exactly", b"\xff\xe2\x82",
        b"x" * 65535 + "\r\n\r😀é\u2028end".encode() + b"\xff",
    ]:
        path.write_bytes(raw)
        content = path.read_text(encoding="utf-8", errors="replace")
        if len(content) > limit:
            content = content[:limit] + f"\n... (truncated at {limit} chars)"
        assert await plugin.read_file(str(path)) == {"content": content, "size": len(raw)}


async def test_short_preview_uses_only_a_prefix_and_reports_its_open_file_size(tmp_path, monkeypatch):
    path = tmp_path / "changing"
    total = 8 * 1024 * 1024
    with path.open("wb") as stream:
        stream.write("😀\r\nexample".encode())
        stream.truncate(total)
    replacement = tmp_path / "replacement"
    replacement.write_text("new file\n")
    reads = []

    class ReplacedFile(io.FileIO):
        def readinto(self, buffer):
            size = super().readinto(buffer)
            if not reads:
                replacement.replace(path)
            reads.append(size)
            return size

    def open_text(self, mode, **options):
        assert self == path and mode == "r"
        return io.TextIOWrapper(io.BufferedReader(ReplacedFile(self, "rb")), **options)

    plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)], "max_read_size": 2})
    await plugin.initialize()
    monkeypatch.setattr(Path, "open", open_text)
    assert await plugin.read_file(str(path)) == {
        "content": "😀\n\n... (truncated at 2 chars)", "size": total,
    }
    assert 0 < sum(reads) <= 64 * 1024
    assert path.stat().st_size == len(b"new file\n")


async def test_cancelled_preview_stops_before_another_chunk(tmp_path, monkeypatch):
    path = tmp_path / "blocked"
    with path.open("wb") as stream:
        stream.truncate(2 * 1024 * 1024)
    waiting, release, closed = (threading.Event() for _ in range(3))
    sizes = []
    event_thread = threading.get_ident()
    original_open = Path.open

    class BlockedText:
        def __enter__(self):
            self.stream = original_open(path, "r", encoding="utf-8", errors="replace")
            return self

        def read(self, size):
            assert threading.get_ident() != event_thread
            sizes.append(size)
            waiting.set()
            assert release.wait(5)
            return self.stream.read(size)

        def __exit__(self, *exc):
            self.stream.close()
            closed.set()

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: BlockedText())
    plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)], "max_read_size": 1_000_000})
    await plugin.initialize()
    task = asyncio.create_task(plugin.read_file(str(path)))
    try:
        assert await asyncio.to_thread(waiting.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 5)
    assert sizes == [65536]
