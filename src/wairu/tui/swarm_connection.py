"""Reconnecting socket transport for the swarm inspector."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack

from wairu.host.client import HostConnectionError, attach_host
from wairu.sessions.swarm_view import SWARM_VIEW


class SwarmConnection:
    def __init__(self, path, workspace):
        self.path = path
        self.workspace = workspace
        self._stack = AsyncExitStack()
        self._lock = asyncio.Lock()
        self._client = None

    def permits(self, method):
        return self._client is not None and method in self._client.hello["capabilities"]

    async def read(self, batch):
        async with self._lock:
            try:
                if self._client is None:
                    self._client = await self._stack.enter_async_context(
                        attach_host(self.path, workspace=self.workspace, request_timeout=3.0),
                    )
                view = await self._client.read_swarm_view(batch)
                if (
                    view.get("schema") != SWARM_VIEW or view.get("batch_id") != batch
                    or type(view.get("generation")) is not int or view["generation"] < 1
                    or type(view.get("through_seq")) is not int or view["through_seq"] < 1
                    or not isinstance(view.get("nodes"), list) or not 1 <= len(view["nodes"]) <= 769
                    or view.get("dispatch_action") not in (None, "pause", "continue")
                ):
                    raise HostConnectionError("The host returned a different swarm view")
                receipts = view.get("council_receipts", [])
                if (not isinstance(receipts, list) or len(receipts) >= len(view["nodes"])
                        or any(type(seq) is not int or not 0 < seq <= view["through_seq"] for seq in receipts)
                        or receipts != sorted(set(receipts))):
                    raise HostConnectionError("The host returned invalid council finding receipts")
                return view
            except OSError:
                await self._close()
                raise

    async def call(self, method, params):
        async with self._lock:
            if self._client is None:
                raise HostConnectionError("The host is disconnected")
            try:
                if method == "swarm.usage":
                    return await self._client.read_swarm_usage(**params)
                if method == "swarm.diff":
                    return await self._client.read_swarm_diff(**params)
                if method == "swarm.timeline":
                    return await self._client.read_swarm_timeline(**params)
                if method == "swarm.lineage":
                    return await self._client.read_swarm_lineage(**params)
                if method == "swarm.timeline.inbox":
                    return await self._client.read_swarm_timeline_inbox(**params)
                if method == "swarm.recovery":
                    return await self._client.read_swarm_recovery(**params)
                if method == "swarm.receipt":
                    return await self._client.read_swarm_tool_receipt(**params)
                return await self._client.call(method, **params)
            except OSError:
                await self._close()
                raise

    async def _close(self):
        self._client = None
        await self._stack.aclose()

    async def close(self):
        async with self._lock:
            await self._close()
