"""Read the same artifact view directly or through an authenticated local host."""

import asyncio
from uuid import UUID

from wairu.host.artifacts import CATALOG_LIMIT
from wairu.host.client import attach_host, decode_artifact_range, validate_artifact_catalog


class ArtifactAccess:
    def __init__(self, workspace, kind, stream_id, *, socket_path=None):
        self.workspace = workspace
        self.kind = kind
        self.stream_id = UUID(stream_id).hex
        self.socket_path = socket_path

    async def _call(self, method, params):
        scope = {"kind": self.kind, "stream_id": self.stream_id, **params}
        if self.socket_path is not None:
            async with attach_host(self.socket_path, workspace=self.workspace) as client:
                return await client.call(method, **scope)
        from wairu.host.service import HostService
        from wairu.sessions.journal import default_journal

        service = HostService(default_journal(), self.workspace, read_only=True)
        return await asyncio.to_thread(service.call, method, scope)

    async def catalog(self, *, after=0, through=None, limit=CATALOG_LIMIT):
        params = {"after": after, "limit": limit}
        if through is not None:
            params["through"] = through
        reply = await self._call("artifact.list", params)
        return validate_artifact_catalog(reply, self.kind, self.stream_id, after, through, limit)

    async def open(self, artifact_id, *, offset=0, limit=4096, expected=None):
        identifier = UUID(artifact_id).hex
        params = {"artifact_id": identifier, "offset": offset, "limit": limit}
        if expected is not None:
            params["expected"] = expected
        reply = await self._call("artifact.open", params)
        return decode_artifact_range(reply, self.kind, self.stream_id, identifier, offset, limit, expected)
