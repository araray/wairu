"""Keep graph focus and review authority while the board changes elsewhere."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("avui")

from avui.backend import HeadlessBackend, HeadlessConfig
from avui.core import Size

from tests.unit.test_avui_app import ReviewSession, wait_for
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_tasks import add_task, create_board, read_board, update_task
from wairu.tui.avui_app import WairuAvui


async def test_board_refresh_replaces_edges_and_preserves_selection_during_approval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    board = create_board(journal, workspace, parent)["id"]
    scope = journal, workspace, parent, board
    add_task(*scope, "first", "Inspect sources", "Check the fixture.", [])
    add_task(*scope, "second", "Check output", "Use the inspected sources.", ["first"])

    session = ReviewSession()
    session._swarm = SimpleNamespace(journal=journal, dispatcher=SimpleNamespace(session_id=parent))
    backend = HeadlessBackend(HeadlessConfig(Size(80, 24)))
    host = WairuAvui(session, backend)
    running = asyncio.create_task(host.run())

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("edit.py")
        await wait_for(lambda: "/allow 1" in backend.plain_text())
        await submit(f"/swarm board {board}")
        await wait_for(lambda: host.swarm_board is not None)
        view = host.swarm_board
        await wait_for(lambda: "Chat needs approval" in backend.plain_text())
        assert not host.pending.done()
        graph = view.graph
        assert graph.model.dependency_edges == 1
        assert graph.tree_view.move_cursor(1)
        selected = graph.selected_node.task_id
        assert selected == f"{board}/second"

        # The new graph reverses the edge. Installing it over the old edge
        # directly would briefly present a cycle.
        update_task(*scope, "second", 1, "dependencies", depends=[])
        update_task(*scope, "first", 1, "dependencies", depends=["second"])
        view.show(read_board(*scope))
        assert graph.model.node(f"{board}/first").dependencies == (selected,)
        assert graph.model.node(selected).dependencies == ()
        assert graph.selected_node.task_id == selected
        assert graph.model.dependency_edges == 1

        batch = "a" * 32
        journal.append(stream=batch, workspace=workspace, parent=parent, category="swarm",
                       expected_tail=0, command="open", kind="batch.opened",
                       body={"items": ["worker"], "task_board": {"id": board, "version": 1}})
        view._review(view._selected_task())
        await wait_for(lambda: "/offer WORKER_ID" in backend.plain_text())
        view.reason.set_text(f"/offer {batch}/1")
        assert view.reason.submit()
        await wait_for(lambda: "r3 offered" in backend.plain_text())
        assert f"Offered to · {batch}/1" in graph.model.node(selected).detail
        view._review(view._selected_task())
        await wait_for(lambda: "/withdraw" in backend.plain_text())
        view.reason.set_text("/withdraw")
        assert view.reason.submit()
        await wait_for(lambda: "r4 ready" in backend.plain_text())
        assert graph.selected_node.task_id == selected

        host._close_swarm_board()
        await wait_for(lambda: host.swarm_board is None)
        await submit("/deny 1")
        await wait_for(lambda: "Denied." in backend.plain_text())
    finally:
        host.app.stop(reason="test complete")
        await running
