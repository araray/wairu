"""Live and recorded diff commands share the terminal without sharing evidence."""

import asyncio
import subprocess
from types import SimpleNamespace

import pytest

from wairu.sessions.workspace_diff import format_workspace_diff, workspace_diff_command


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "tracked.txt").write_text("Baseline line\n")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-qm", "baseline")
    (tmp_path / "tracked.txt").write_text("Staged line\n")
    git("add", "tracked.txt")
    (tmp_path / "tracked.txt").write_text("Baseline line\n")
    (tmp_path / "new file.txt").write_text("Untracked file body\n")
    (tmp_path / "ignored.txt").write_text("Ignored file body\n")
    git("config", "diff.external", "false")
    monkeypatch.chdir(tmp_path)
    return tmp_path


async def test_workspace_diff_distinguishes_index_and_worktree_and_excludes_ignored_files(repo, capsys):
    from wairu.repl.commands import REPLCommandHandler

    report, read = await workspace_diff_command("")
    assert [row["label"] for row in report["operations"]] == ["Staged changes", "Unstaged changes", "Untracked files"]
    assert "+Staged line" in format_workspace_diff(report)
    assert "-Staged line\n+Baseline line" in format_workspace_diff(read(operation=2))
    untracked = format_workspace_diff(read(operation=3))
    assert '"new file.txt"' in untracked and "Ignored file" not in untracked and "Untracked file body" not in untracked

    command = REPLCommandHandler(SimpleNamespace(session_id="owner")).handle
    assert await command('/diff workspace --unstaged --path "tracked.txt"')
    text = capsys.readouterr().out
    assert "Unstaged changes" in text and "-Staged line" in text and "Untracked files" not in text
    with pytest.raises(ValueError, match="relative to this workspace"):
        await workspace_diff_command("--path ../elsewhere")


async def test_avui_pages_an_unchanged_capture_after_a_later_workspace_edit(repo):
    pytest.importorskip("avui")
    from avui.backend import HeadlessBackend
    from avui.runtime import Event

    from tests.unit.test_avui_app import ReviewSession, wait_for
    from wairu.tui.avui_app import WairuAvui

    class Session(ReviewSession):
        session_id = "owner"

        async def _chat(self, prompt):
            pytest.fail("A workspace diff must not start a model turn")

    backend = HeadlessBackend()
    host = WairuAvui(Session(), backend)
    (repo / "tracked.txt").write_text("Baseline line\n" + "x" * 6500 + "\nCaptured second page\n")
    run = asyncio.create_task(host.run())
    try:
        await wait_for(lambda: host.composer.tree is not None)
        host.composer.set_text("/diff workspace")
        assert host.composer.submit()
        await wait_for(lambda: host.turn_diff_view is not None and "Staged line" in backend.plain_text())
        view = host.turn_diff_view
        (repo / "tracked.txt").write_text("A newer edit\n")
        assert view.list.move_cursor(1) and view.list.activate_cursor()
        await wait_for(lambda: view.report["selected"]["label"] == "Unstaged changes")
        assert "+Baseline line" in view.report["selected"]["reviewed_diff"]
        assert "A newer edit" not in view.report["selected"]["reviewed_diff"]
        host.surface.tree.router.dispatch_input(Event("input.key.pressed", source="test", payload={"key": "Right"}))
        await wait_for(lambda: view.report["selected"]["page"] == 2)
        assert "+Captured second page" in view.report["selected"]["reviewed_diff"]
        assert host.turn is None and view.undo is None
    finally:
        host.app.stop(reason="test complete")
        await run
