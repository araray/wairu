"""Scope retained output to the receipt that published it."""

import hashlib
from base64 import b64encode
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from wairu.host.protocol import HostError
from wairu.sessions.produced_artifacts import PRODUCED_KINDS
from wairu.sessions.tool_artifacts import (
    TRANSFER_CHUNK,
    ArtifactExpired,
    artifact_search_needle,
    find_artifact,
    output_match_fields,
    read_artifact,
    read_artifact_chunk,
    verify_artifact_chunks,
)
from wairu.sessions.workflow_artifacts import artifact_state

CATALOG_SCHEMA = "wairu.artifact.catalog.v1"
RANGE_SCHEMA = "wairu.artifact.range.v1"
FIND_SCHEMA = "wairu.artifact.find.v1"
TRANSFER_SCHEMA = "wairu.artifact.transfer.v1"
TRANSFER_PAGE_SCHEMA = "wairu.artifact.transfer.page.v1"
CATALOG_LIMIT = 8
_COMMON = ("artifact_id", "sha256", "retained_bytes", "expires_at", "step")
_FIELDS = {
    **dict.fromkeys(PRODUCED_KINDS, (*_COMMON, "label", "media_type")),
    "workflow": (*_COMMON, "label", "source", "media_type", "item", "map_step"),
    "turn": (*_COMMON, "stream", "observed_bytes", "gap", "call_id", "media_type", "label", "tool"),
}


def _public(kind, sequence, record):
    return {"sequence": sequence, **{key: record[key] for key in _FIELDS[kind] if key in record}}


def artifact_catalog(kind, stream, directory, tail, records, *, after, through, limit):
    through = tail if through is None else through
    if through > tail:
        raise HostError("cursor_ahead", "Artifact catalog cursor exceeds the committed stream")
    eligible = sorted(
        ((seq, record) for seq, record in records if seq <= through and record.get("artifact_id")),
        key=lambda row: row[0],
    )
    if after > len(eligible):
        raise HostError("cursor_ahead", "Artifact catalog offset exceeds the captured prefix")
    cursor = min(after + limit, len(eligible))
    return {
        "schema": CATALOG_SCHEMA, "kind": kind, "stream_id": stream,
        "through_seq": through, "after": after, "next_after": cursor if cursor < len(eligible) else None,
        "artifacts": [
            {**_public(kind, seq, record), "state": artifact_state(directory, record)}
            for seq, record in eligible[after:cursor]
        ],
    }


def _select_artifact(records, identifier, expected):
    match = next(((seq, row) for seq, row in records if row.get("artifact_id") == identifier), None)
    if match is None:
        raise HostError("not_found", "No settled artifact with that ID in this stream")
    sequence, record = match
    if expected is not None and record["sha256"] != expected:
        raise HostError("conflict", "The artifact differs from the reviewed digest")
    return sequence, record


@contextmanager
def _storage_errors():
    try:
        yield
    except ArtifactExpired as exc:
        raise HostError("artifact_expired", "The retained artifact expired") from exc
    except FileNotFoundError as exc:
        raise HostError("artifact_missing", "The retained artifact is missing") from exc
    except (OSError, ValueError) as exc:
        raise HostError("artifact_invalid", "The retained artifact could not be verified") from exc


def artifact_range(kind, stream, directory, records, identifier, *, offset, limit, expected):
    sequence, record = _select_artifact(records, identifier, expected)
    size = record["retained_bytes"]
    if not (0 <= offset < size or offset == size == 0):
        raise HostError("invalid_params", "Byte offset is outside the retained artifact")
    with _storage_errors():
        payload = read_artifact(directory, record, offset, limit)
    return _artifact_page(RANGE_SCHEMA, kind, stream, sequence, record, offset, payload)


def artifact_find(kind, stream, directory, records, identifier, *, literal, offset, limit, expected):
    sequence, record = _select_artifact(records, identifier, expected)
    size = record["retained_bytes"]
    if not 0 <= offset <= size:
        raise HostError("invalid_params", "Byte offset is outside the retained artifact")
    try:
        artifact_search_needle(literal, limit)
    except ValueError as exc:
        raise HostError("invalid_params", str(exc)) from exc
    with _storage_errors():
        match, start, payload = find_artifact(directory, record, offset, limit, literal)
    return {
        **_artifact_page(FIND_SCHEMA, kind, stream, sequence, record, start, payload),
        **output_match_fields(match, size),
    }


def _artifact_page(schema, kind, stream, sequence, record, offset, payload):
    end = offset + len(payload)
    return {
        "schema": schema, "kind": kind, "stream_id": stream,
        "artifact": _public(kind, sequence, record), "start": offset, "end": end,
        "next_offset": end if payload and end < record["retained_bytes"] else None,
        "page_sha256": hashlib.sha256(payload).hexdigest(),
        "base64": b64encode(payload).decode("ascii"),
    }


@dataclass(frozen=True)
class ArtifactTransfer:
    id: str
    directory: Path
    record: dict
    digests: tuple[bytes, ...]

    @classmethod
    def start(cls, kind, stream, directory, records, identifier, expected):
        sequence, record = _select_artifact(records, identifier, expected)
        with _storage_errors():
            digests = verify_artifact_chunks(directory, record)
        transfer = cls(uuid4().hex, directory, record, digests)
        return transfer, {
            "schema": TRANSFER_SCHEMA, "transfer_id": transfer.id, "kind": kind, "stream_id": stream,
            "artifact": _public(kind, sequence, record), "chunk_bytes": TRANSFER_CHUNK,
        }

    def page(self, offset: int) -> dict:
        index, remainder = divmod(offset, TRANSFER_CHUNK)
        if remainder or not 0 <= index < len(self.digests):
            raise HostError("invalid_params", "Offset is outside the transfer chunk boundaries")
        with _storage_errors():
            data = read_artifact_chunk(self.directory, self.record, offset, self.digests[index])
        return {
            "schema": TRANSFER_PAGE_SCHEMA, "transfer_id": self.id, "offset": offset,
            "base64": b64encode(data).decode("ascii"),
        }
