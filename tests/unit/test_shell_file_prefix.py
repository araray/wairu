"""The plain read_file tool clips text without scanning large unselected suffixes."""

import asyncio
import io
import json
import threading
from contextlib import contextmanager

import pytest

from wairu.plugins.builtin import shell
from wairu.plugins.builtin.shell import ShellPlugin
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.tool_dispatch import format_tool_result_content
from wairu.sessions.tool_outcomes import valid_local_text_result
from wairu.spec_scope import scope_for_admission, scoped_spec_turn


@pytest.mark.parametrize("profile", ["spec", "repair"])
async def test_read_supplies_exact_edit_revision_only_for_complete_editable_text(tmp_path, monkeypatch, profile):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "artifact"
    plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)], "max_read_size": 16})
    await plugin.initialize()
    scope = scope_for_admission({
        "framework": "speckit", "item": "specs/test", "purpose": "implementation", "root": str(tmp_path),
    })

    @scoped_spec_turn
    async def spec_read(plugin, *, spec_workflow_scope):
        return await plugin.read_file(str(path))

    async def read():
        if profile == "spec":
            return await spec_read(plugin, spec_workflow_scope=scope)
        with shell.track_text_read(source=False, revision=False, return_revision=True):
            return await plugin.read_file(str(path))

    original = "café\r\nend \r\n"
    raw = original.encode()
    path.write_bytes(raw)
    result = await read()
    assert valid_local_text_result(result)
    assert not valid_local_text_result({**result, "revision": byte_revision(b"other")})
    feedback = format_tool_result_content({"tool_name": "read_file", "success": True, "result": result})
    assert json.loads(feedback) == {
        "revision": byte_revision(raw), "revision_status": "complete", "size": len(raw), "content": original,
    }
    assert await spec_read(plugin, spec_workflow_scope={**scope, "version": 2}) == {
        "content": "café\nend \n", "size": len(raw),
    }
    for raw, status in [(b"x" * 17, "truncated"), (b"x" * 65, "truncated"), (b"\xff", "not_editable")]:
        path.write_bytes(raw)
        result = await read()
        assert valid_local_text_result(result)
        assert result["revision"] is None and result["revision_status"] == status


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
        expected = {"content": content, "size": len(raw)}
        assert await plugin.read_file(str(path)) == expected
        source_token = shell.observe_text_read_source.set(True)
        revision_token = shell.observe_text_read_revision.set(True)
        try:
            observed = await plugin.read_file(str(path))
        finally:
            shell.observe_text_read_revision.reset(revision_token)
            shell.observe_text_read_source.reset(source_token)
        assert observed == expected and observed.source == path
        assert observed.revision == (byte_revision(raw) if len(raw) <= 4 * limit else None)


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

    @contextmanager
    def open_canonical(target):
        assert target == path
        with io.BufferedReader(ReplacedFile(target, "rb")) as stream:
            yield stream

    plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)], "max_read_size": 2})
    await plugin.initialize()
    monkeypatch.setattr(shell, "open_canonical_file", open_canonical)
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

    class BlockedText:
        def __init__(self, binary, **options):
            self.stream = io.TextIOWrapper(binary, **options)

        def __enter__(self):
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

    monkeypatch.setattr(shell, "TextIOWrapper", BlockedText)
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
