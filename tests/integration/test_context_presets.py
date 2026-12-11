"""Reuse a checkout's llmcore preset through both installed terminals."""

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script


@pytest.mark.parametrize("operation", ["save", "delete"])
async def test_repeated_interrupt_keeps_the_preset_write_exclusive(tmp_path, monkeypatch, operation):
    from llmcore.storage.json_session import JsonSessionStorage

    from wairu.repl.context_presets import context_preset_command

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (tmp_path / "note.md").write_text("Selected context\n")
    storage = JsonSessionStorage()
    await storage.initialize({"path": str(tmp_path / "sessions")})
    session = SimpleNamespace(_llmcore=storage, draft_file_roots=lambda: ())
    if operation == "delete":
        await context_preset_command(session, "save review note.md")
    method = f"{operation}_context_preset"
    write = getattr(storage, method)
    started, release = asyncio.Event(), asyncio.Event()

    async def staged_write(*args):
        started.set()
        await release.wait()
        return await write(*args)

    monkeypatch.setattr(storage, method, staged_write)
    command = "save review note.md" if operation == "save" else "delete review"
    task = asyncio.create_task(context_preset_command(session, command))
    try:
        await asyncio.wait_for(started.wait(), 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        with pytest.raises(ValueError, match="Another terminal is updating context presets"):
            await context_preset_command(session, "list")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        listed = await context_preset_command(session, "list")
        if operation == "save":
            assert listed == "review"
            [preset] = await storage.list_context_presets()
            saved = await storage.get_context_preset(preset["name"])
            assert [item.source_identifier for item in saved.items] == ["note.md"]
        else:
            assert listed == "No saved context presets for this checkout"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await storage.close()


def test_installed_context_preset_stages_live_files_without_sending(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    next_entry = Path(sys.executable).with_name("wairu-next")
    classic_entry = next_entry.with_name("wairu")
    if not next_entry.is_file() or not classic_entry.is_file():
        pytest.skip("Requires installed Wairu launchers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "project"
    workspace.mkdir()
    source = workspace / "notes v2.md"
    source.write_text("header\ninitial note\nend\n")
    relay = workspace / "parser.py"
    relay.write_text("value = 3\n")
    model = Script()
    with replacement.serve(model) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        config = ("--config", str(tmp_path / "wairu.toml"))

        with Peer([str(next_entry), *config], env, workspace, 45, tmp_path / "preset-avui.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b'/context preset save review "notes v2.md#L2" parser.py\r')
            peer.terminal(b"Saved context preset review")
            peer.send(b"/context preset show review\r")
            peer.terminal(b'"notes v2.md"')
            source.write_text("header\nupdated for AVUI\nend\n")
            avui_revision = hashlib.sha256(source.read_bytes()).hexdigest()
            peer.send(b"/context preset use review Check the parser.\r")
            peer.terminal(b"Context preset review added to draft")
            assert not model.requests
            source.write_text("header\nupdated for classic\nend\n")
            peer.send(b"\r")
            peer.terminal(b"Wairu route verified.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        [stored] = list(tmp_path.glob("**/context_presets/wairu-context-*.json"))
        data = json.loads(stored.read_text())
        assert [item["source_identifier"] for item in data["items"]] == ["notes v2.md", "parser.py"]
        assert all(item["content"] is None for item in data["items"])

        blocked = workspace / "blocked"
        blocked.mkdir()
        source.rename(blocked / source.name)
        source.symlink_to(blocked / source.name)
        with Peer(
            [str(classic_entry), *config, "run", "--engine", "lite"],
            env, workspace, 45, tmp_path / "preset-classic.log",
        ) as peer:
            peer.terminal(b"wairu [")
            peer.send(b"/context preset use review\r")
            peer.terminal(b"Saved context path changed its destination")
            peer.terminal(b"wairu [")
            assert len(model.requests) == 1
            source.unlink()
            (blocked / source.name).rename(source)
            classic_revision = hashlib.sha256(source.read_bytes()).hexdigest()
            peer.send(b"/context preset use review Check again.\r")
            peer.terminal(b"Context preset review added to the draft")
            peer.terminal(b"wairu [")
            assert len(model.requests) == 1
            peer.send(b"\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [")
            peer.send(b"/context preset delete review\r")
            peer.terminal(b"Deleted context preset review")
            peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not stored.exists()
    first, second = [request["body"]["messages"][-1]["content"] for request in model.requests]
    assert "2|updated for AVUI" in first and f"sha256:{avui_revision}" in first
    assert "2|updated for classic" in second and f"sha256:{classic_revision}" in second
    assert "updated for classic" not in first and "1|value = 3" in first and "1|value = 3" in second
    assert first.endswith("Check the parser.") and second.endswith("Check again.")
    assert not model.failures
