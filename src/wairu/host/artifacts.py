"""Scope retained output to the receipt that published it."""

import hashlib
from base64 import b64encode

from wairu.host.protocol import HostError
from wairu.sessions.produced_artifacts import PRODUCED_KINDS
from wairu.sessions.tool_artifacts import ArtifactExpired, read_artifact
from wairu.sessions.workflow_artifacts import artifact_state

CATALOG_SCHEMA = "wairu.artifact.catalog.v1"
RANGE_SCHEMA = "wairu.artifact.range.v1"
CATALOG_LIMIT = 8
_COMMON = ("artifact_id", "sha256", "retained_bytes", "expires_at", "step")
_FIELDS = {
    **dict.fromkeys(PRODUCED_KINDS, (*_COMMON, "label", "media_type")),
    "workflow": (*_COMMON, "label", "source", "media_type", "item", "map_step"),
    "turn": (*_COMMON, "stream", "observed_bytes", "gap", "call_id"),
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


def artifact_range(kind, stream, directory, records, identifier, *, offset, limit, expected):
    match = next(((seq, row) for seq, row in records if row.get("artifact_id") == identifier), None)
    if match is None:
        raise HostError("not_found", "No settled artifact with that ID in this stream")
    sequence, record = match
    if expected is not None and record["sha256"] != expected:
        raise HostError("conflict", "The artifact differs from the reviewed digest")
    size = record["retained_bytes"]
    if not (0 <= offset < size or offset == size == 0):
        raise HostError("invalid_params", "Byte offset is outside the retained artifact")
    try:
        payload = read_artifact(directory, record, offset, limit)
    except ArtifactExpired as exc:
        raise HostError("artifact_expired", "The retained artifact expired") from exc
    except FileNotFoundError as exc:
        raise HostError("artifact_missing", "The retained artifact is missing") from exc
    except (OSError, ValueError) as exc:
        raise HostError("artifact_invalid", "The retained artifact could not be verified") from exc
    end = offset + len(payload)
    return {
        "schema": RANGE_SCHEMA, "kind": kind, "stream_id": stream,
        "artifact": _public(kind, sequence, record), "start": offset, "end": end,
        "next_offset": end if end < size else None,
        "page_sha256": hashlib.sha256(payload).hexdigest(),
        "base64": b64encode(payload).decode("ascii"),
    }
