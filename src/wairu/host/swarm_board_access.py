"""Access the task board locally or through an owner-scoped companion."""

import asyncio

from wairu.host.client import attach_host
from wairu.host.protocol import HostError
from wairu.sessions.swarm_task_views import task_history, task_worker_timeline
from wairu.sessions.swarm_tasks import read_board, update_task


class LocalBoardAccess:
    read_only = False

    def __init__(self, journal, workspace, parent, board):
        self.scope = journal, workspace, parent, board

    async def snapshot(self, *, if_at=None):
        return await asyncio.to_thread(read_board, *self.scope, if_at=if_at)

    async def history(self, task, *, before=None, through=None):
        return await asyncio.to_thread(task_history, *self.scope, task, before=before, through=through)

    async def timeline(self, task, sequence):
        return await asyncio.to_thread(task_worker_timeline, *self.scope, task, sequence)

    async def decide(self, task, revision, action, reason):
        return await asyncio.to_thread(update_task, *self.scope, task, revision, action, reason=reason)


class SocketBoardAccess:
    def __init__(self, path, workspace, parent, board):
        self.path, self.workspace = path, workspace
        self.scope = {"parent": parent, "board_id": board}
        self.read_only = True

    def _connect(self):
        return attach_host(self.path, workspace=self.workspace, request_timeout=3)

    async def _read(self, name, **params):
        async with self._connect() as client:
            method = f"swarm.board.{name}"
            if method not in client.hello["capabilities"]:
                raise HostError("unsupported", "This companion host does not offer task board inspection")
            result = await client.swarm_board_view(name, **self.scope, **params)
            self.read_only = "swarm.board.decide" not in client.hello["capabilities"]
            return result

    async def snapshot(self, *, if_at=None):
        return await self._read("view", **({"if_at": if_at} if if_at is not None else {}))

    async def history(self, task, *, before=None, through=None):
        return await self._read("history", task_id=task, **({"before": before} if before is not None else {}),
                                **({"through": through} if through is not None else {}))

    async def timeline(self, task, sequence):
        return await self._read("timeline", task_id=task, sequence=sequence)

    async def decide(self, task, revision, action, reason):
        async with self._connect() as client:
            return await client.call("swarm.board.decide", **self.scope, task_id=task, revision=revision,
                                     action=action, reason=reason)
