from types import SimpleNamespace

import pytest

from wairu.sessions import swarm_opening_sources as sources


@pytest.mark.asyncio
async def test_oversize_opening_range_reports_bound_before_reading(monkeypatch):
    async def read(*args, **kwargs):
        pytest.fail("The range already exceeds the configured bound")

    monkeypatch.setattr(sources, "read_committed_blob", read)
    mount = SimpleNamespace(binding={"base": "a" * 40})
    with pytest.raises(ValueError, match=(
        r"fresh writer 1 through source.py:1-300 require at least 1,200 rendered bytes.*"
        r"writer limit is 1,000 bytes \(wairu.subagents.opening_source_max_bytes\)"
    )):
        await sources.capture_opening_sources(
            {1: [sources.OpeningRange("source.py", 1, 300)]}, {1: mount}, 0,
            {"opening_source_max_bytes": 1000}, [],
        )


@pytest.mark.asyncio
async def test_oversize_opening_batch_reports_rendered_bytes_and_remaining_limit(monkeypatch, tmp_path):
    commit, blob = "a" * 40, "b" * 40
    line = "evidence from approved source"

    async def read(*args, **kwargs):
        return commit, blob, (line + "\n").encode()

    monkeypatch.setattr(sources, "read_committed_blob", read)
    mount = SimpleNamespace(binding={"base": commit}, worktrees=SimpleNamespace(origin=tmp_path))
    size = len(sources.opening_source_prompt([{
        "path": "source.py", "commit": commit, "blob": blob, "first": 1, "last": 1, "lines": [line],
    }]).encode())
    selection = sources.OpeningRange("source.py", 1, 1)
    with pytest.raises(ValueError, match=(
        rf"fresh writer 2 through source.py:1-1 require {size:,} rendered bytes.*"
        rf"10 bytes remain in the {size + 10:,}-byte batch limit \(wairu.subagents.opening_source_batch_max_bytes\)"
    )):
        await sources.capture_opening_sources(
            {1: [selection], 2: [selection]}, {1: mount, 2: mount}, 0,
            {"opening_source_batch_max_bytes": size + 10}, [],
        )


@pytest.mark.asyncio
async def test_opening_redaction_reports_selected_range_without_its_content(monkeypatch, tmp_path):
    commit = "a" * 40
    placeholder = "planted-fixture-marker"

    async def read(*args, **kwargs):
        return commit, "b" * 40, f"unrelated line\ntoken = {placeholder!r}\n".encode()

    monkeypatch.setattr(sources, "read_committed_blob", read)
    mount = SimpleNamespace(binding={"base": commit}, worktrees=SimpleNamespace(origin=tmp_path))
    with pytest.raises(ValueError, match="redaction rejected opening source source.py:2-2 for fresh writer 1") as error:
        await sources.capture_opening_sources(
            {1: [sources.OpeningRange("source.py", 2, 2)]}, {1: mount}, 0, {}, [],
        )
    assert placeholder not in str(error.value)
