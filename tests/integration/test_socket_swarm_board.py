"""Read-only hosts expose frozen history pages without decision authority."""

import socket
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.test_companion_socket import local_host, ready_socket
from wairu.host.protocol import HostError
from wairu.host.swarm_board_access import SocketBoardAccess
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_tasks import add_task, create_board, update_task


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
async def test_read_only_board_reconnects_to_the_same_history_cursor(tmp_path):
    workspace, home = tmp_path / "workspace", tmp_path / "host"
    workspace.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    parent = "owner"
    board = create_board(journal, str(workspace), parent)["id"]
    scope = journal, str(workspace), parent, board
    prerequisite = "baseline"
    add_task(*scope, prerequisite, "Read baseline", "Open the original fixture.", [])
    add_task(*scope, "work", "Inspect change", '"' * 4096, [prerequisite])
    for revision in range(1, 15):
        update_task(*scope, "work", revision, "dependencies", depends=[prerequisite] if revision % 2 == 0 else [])

    with TemporaryDirectory(prefix="wairu-board-") as directory:
        endpoint = Path(directory) / "board.sock"
        access = SocketBoardAccess(endpoint, str(workspace), parent, board)
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, str(workspace)) as client:
                assert "swarm.board.decide" not in client.hello["capabilities"]
                assert "swarm.board.assign" not in client.hello["capabilities"]
                first = await access.history("work")
                assert access.read_only and len(first["entries"]) == 12
                assert first["entries"][0]["task"]["revision"] == 15
                assert {entry["action"] for entry in first["entries"]} == {"dependencies"}
                with pytest.raises(HostError) as blocked:
                    await access.decide("work", 15, "accept", "Review approved.")
                assert blocked.value.error["code"] == "forbidden"
                with pytest.raises(HostError) as blocked:
                    await access.assign("work", 15, None)
                assert blocked.value.error["code"] == "forbidden"
                with pytest.raises(HostError):
                    await client.swarm_board_view("view", board_id=board, parent="other")

        update_task(*scope, "work", 15, "dependencies", depends=[])
        with local_host(workspace, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, str(workspace)):
                older = await access.history("work", before=first["older_before"], through=first["through"])
                assert older["through"] == first["through"] and older["older_before"] is None
                assert [entry["task"]["revision"] for entry in older["entries"]] == [3, 2, 1]
                snapshot = await access.snapshot()
                assert snapshot["at"] == first["through"] + 1 and snapshot["tasks"][-1]["ready"]
                unchanged = await access.snapshot(if_at=snapshot["at"])
                assert unchanged["unchanged"] and "tasks" not in unchanged
