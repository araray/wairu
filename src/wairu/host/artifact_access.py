"""Read the same artifact view directly or through an authenticated local host."""

import asyncio
import codecs
import hashlib
import unicodedata
from contextlib import asynccontextmanager, nullcontext
from io import BytesIO
from pathlib import Path
from uuid import UUID

from wairu.host.artifacts import CATALOG_LIMIT
from wairu.host.client import (
    HostConnectionError,
    attach_host,
    decode_artifact_find,
    decode_artifact_range,
    decode_artifact_transfer_page,
    validate_artifact_catalog,
    validate_artifact_transfer,
)
from wairu.plugins.workspace import stage_new_private_file
from wairu.sessions.tool_artifacts import TRANSFER_CHUNK


def visible_artifact_text(text):
    return "".join(c if c in "\n\t" or unicodedata.category(c)[0] != "C" else repr(c)[1:-1] for c in text)


def is_text_artifact(record):
    media_type = record.get("media_type", "text/plain") if record else ""
    return media_type.startswith("text/") or media_type == "application/json"


def format_artifact_page(record, data, start, end):
    """Render a verified page and keep the next text byte offset on a UTF-8 boundary."""
    if is_text_artifact(record):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(data, final=end == record["retained_bytes"])
        return visible_artifact_text(text), end - len(decoder.getstate()[0])
    return "\n".join(f"{start + i:08x}  {data[i:i + 16].hex(' ')}" for i in range(0, len(data), 16)), end


class ArtifactAccess:
    def __init__(self, workspace, kind, stream_id, *, socket_path=None):
        self.workspace = workspace
        self.kind = kind
        self.stream_id = UUID(stream_id).hex
        self.socket_path = socket_path

    @asynccontextmanager
    async def _connection(self):
        if self.socket_path is not None:
            async with attach_host(self.socket_path, workspace=self.workspace) as client:
                yield client.call
        else:
            from wairu.host.service import HostService
            from wairu.sessions.journal import default_journal

            service = HostService(default_journal(), self.workspace, read_only=True)

            async def call(method, **params):
                return await asyncio.to_thread(service.call, method, params)

            yield call

    async def _call(self, method, params):
        async with self._connection() as call:
            return await call(method, kind=self.kind, stream_id=self.stream_id, **params)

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

    async def find(self, artifact_id, literal, *, offset=0, limit=4096, expected=None):
        identifier = UUID(artifact_id).hex
        params = {"artifact_id": identifier, "literal": literal, "offset": offset, "limit": limit}
        if expected is not None:
            params["expected"] = expected
        reply = await self._call("artifact.find", params)
        return decode_artifact_find(reply, self.kind, self.stream_id, identifier, literal, offset, limit, expected)

    async def export(self, artifact_id, destination: Path, *, expected=None) -> dict:
        """Publish a fresh file after checking the full retained digest."""
        return await self._receive(artifact_id, stage_new_private_file(destination), expected=expected)

    async def read_full(self, artifact_id, *, expected: str, max_bytes: int) -> tuple[dict, bytes]:
        """Return a complete verified payload under the caller's memory limit."""
        with BytesIO() as buffer:
            record = await self._receive(artifact_id, nullcontext(buffer), expected=expected, max_bytes=max_bytes)
            return record, buffer.getvalue()

    async def _receive(self, artifact_id, sink_context, *, expected, max_bytes=None):
        async with self.transfer(artifact_id, expected=expected, max_bytes=max_bytes) as (record, chunks):
            with sink_context as sink:
                async for data in chunks:
                    if sink.write(data) != len(data):
                        raise OSError("Short write to artifact destination")
        return record

    @asynccontextmanager
    async def transfer(self, artifact_id, *, expected, max_bytes=None):
        """Read a scoped retained transfer on one host connection."""
        identifier = UUID(artifact_id).hex
        params = {"expected": expected} if expected is not None else {}
        async with self._connection() as call:
            reply = await call("artifact.transfer", kind=self.kind, stream_id=self.stream_id,
                               artifact_id=identifier, **params)
            transfer, record = validate_artifact_transfer(reply, self.kind, self.stream_id, identifier, expected)
            size = record["retained_bytes"]
            if max_bytes is not None and size > max_bytes:
                raise ValueError("The retained artifact exceeds the read byte limit")
            async def chunks():
                digest = hashlib.sha256()
                if size == 0 and digest.hexdigest() != record["sha256"]:
                    raise HostConnectionError("Transferred artifact digest differs from its receipt")
                for offset in range(0, size, TRANSFER_CHUNK):
                    page = await call("artifact.transfer.page", transfer_id=transfer, offset=offset)
                    data = decode_artifact_transfer_page(page, transfer, offset, size)
                    digest.update(data)
                    if offset + len(data) == size and digest.hexdigest() != record["sha256"]:
                        raise HostConnectionError("Transferred artifact digest differs from its receipt")
                    yield data

            yield record, chunks()
