"""Exercise publication boundaries for complete retained artifact transfers."""

import asyncio
from base64 import b64encode
from contextlib import asynccontextmanager
from hashlib import sha256
from uuid import uuid4

import pytest

from wairu.host.artifact_access import ArtifactAccess
from wairu.host.artifacts import TRANSFER_PAGE_SCHEMA, TRANSFER_SCHEMA
from wairu.host.client import HostConnectionError
from wairu.sessions.tool_artifacts import TRANSFER_CHUNK


@pytest.mark.parametrize("state", ["empty", "cancelled", "wrong_digest"])
async def test_export_publishes_only_after_the_full_digest_matches(tmp_path, monkeypatch, state):
    stream, artifact, transfer = (uuid4().hex for _ in range(3))
    original = b"" if state == "empty" else b"o" * (TRANSFER_CHUNK + 1)
    expected = sha256(original).hexdigest()
    record = {"artifact_id": artifact, "sha256": expected, "retained_bytes": len(original), "sequence": 2}
    access = ArtifactAccess(str(tmp_path), "media", stream)
    visited = []

    async def call(method, **params):
        if method == "artifact.transfer":
            assert params == {"kind": "media", "stream_id": stream, "artifact_id": artifact, "expected": expected}
            return {"schema": TRANSFER_SCHEMA, "kind": "media", "stream_id": stream, "artifact": record,
                    "transfer_id": transfer, "chunk_bytes": TRANSFER_CHUNK}
        assert method == "artifact.transfer.page" and params["transfer_id"] == transfer
        offset = params["offset"]
        visited.append(offset)
        if offset and state == "cancelled":
            raise asyncio.CancelledError()
        data = b"x" if offset else original[:TRANSFER_CHUNK]
        return {"schema": TRANSFER_PAGE_SCHEMA, "transfer_id": transfer, "offset": offset,
                "base64": b64encode(data).decode()}

    @asynccontextmanager
    async def connect():
        yield call

    monkeypatch.setattr(access, "_connection", connect)
    output = tmp_path / "copy.bin"
    if state == "empty":
        assert await access.export(artifact, output, expected=expected) == record
        assert await asyncio.to_thread(output.read_bytes) == b""
        assert visited == []
    else:
        problem = asyncio.CancelledError if state == "cancelled" else HostConnectionError
        with pytest.raises(problem):
            await access.export(artifact, output, expected=expected)
        assert visited == [0, TRANSFER_CHUNK]
        assert not await asyncio.to_thread(output.exists)
    assert not list(tmp_path.glob(".wairu-*"))
