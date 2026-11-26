"""Bound recorded MCP feedback and retain exact normalized JSON for paging."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from base64 import b64encode
from hashlib import sha256
from uuid import uuid4

from wairu.plugins.base import ToolDefinition
from wairu.sessions.tool_artifacts import (
    MODEL_RANGE_LIMIT,
    RETENTION_SECONDS,
    WorkspaceOutputQuota,
    publish_snapshot,
)
from wairu.sessions.tool_outcomes import tool_outcome_ok

MCP_OUTPUT_VERSION = 1
READ_MCP_OUTPUT = "read_mcp_output"
MCP_INLINE_BYTES = 8192
MCP_ARTIFACT_BYTES = 16 * 1024 * 1024
MCP_FEEDBACK_RETAIN_BYTES = 4096
_EXCERPT_BYTES = 512
_HEX_32 = re.compile(r"[a-f0-9]{32}")
_DIGEST = re.compile(r"[a-f0-9]{64}")


def _json_capture(value):
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload: bytearray | None = bytearray()
    head, tail = bytearray(), b""
    observed = 0
    digest = sha256()
    for piece in encoder.iterencode(value):
        # A single JSON string may be large. Bound each UTF-8 encoding allocation.
        for offset in range(0, len(piece), 65536):
            data = piece[offset:offset + 65536].encode("utf-8", errors="backslashreplace")
            observed += len(data)
            digest.update(data)
            head.extend(data[:max(0, _EXCERPT_BYTES - len(head))])
            tail = (tail + data[-_EXCERPT_BYTES:])[-_EXCERPT_BYTES:]
            if observed > MCP_ARTIFACT_BYTES:
                payload = None
            if payload is not None:
                payload.extend(data)
    return payload, observed, digest.hexdigest(), head.decode(errors="replace"), tail.decode(errors="replace")


def retain_mcp_output(turn, tool, contract, execution, *, retain_inline=False):
    """Publish complete JSON or settle a bounded, explicitly incomplete result."""
    try:
        payload, observed, digest, head, tail = _json_capture(execution["result"])
    except (TypeError, ValueError, RecursionError):
        return {**execution, "result": {"error": "The MCP result could not be represented as JSON."}}
    inline = observed <= MCP_INLINE_BYTES
    ok = tool_outcome_ok(tool, execution)
    if inline and (not retain_inline or observed < MCP_FEEDBACK_RETAIN_BYTES or not ok):
        return execution
    summary = {
        "format": "application/json", "observed_bytes": observed, "head": head, "tail": tail,
        "retained_bytes": 0, "sha256": digest, "truncated": True,
    }
    if not ok:
        summary["error"] = "The MCP tool reported an error. Review the saved excerpts or retained result."
    if payload is None:
        return {**execution, "result": {**summary, "gap": "size_limit"}}
    artifact = {
        "artifact_id": uuid4().hex, "sha256": digest,
        "media_type": "application/json", "observed_bytes": observed, "retained_bytes": len(payload),
        "expires_at": int(time.time()) + RETENTION_SECONDS, "source_contract": contract,
    }
    try:
        publish_snapshot(turn.output_directory, artifact, payload, WorkspaceOutputQuota(turn.journal, turn.workspace))
    except (OSError, ValueError, sqlite3.Error):
        return execution if inline else {**execution, "result": {**summary, "gap": "storage_unavailable"}}
    if inline:
        return {**execution, "mcp_inline_output": artifact}
    return {
        **execution, "mcp_output": artifact,
        "result": {**summary, "artifact_id": artifact["artifact_id"], "retained_bytes": artifact["retained_bytes"],
                   "hint": "Use read_mcp_output with this artifact ID and a byte offset. "
                           "If the tool is deferred, search for read_mcp_output with find_tools."},
    }


def _valid_mcp_record(record, minimum, maximum):
    return (
        isinstance(record, dict) and record.keys() == {
            "artifact_id", "sha256", "media_type", "observed_bytes", "retained_bytes", "expires_at", "source_contract",
        }
        and isinstance(record["artifact_id"], str) and _HEX_32.fullmatch(record["artifact_id"]) is not None
        and all(isinstance(record[key], str) and _DIGEST.fullmatch(record[key]) is not None
                for key in ("sha256", "source_contract"))
        and record["media_type"] == "application/json"
        and type(record["retained_bytes"]) is int and minimum <= record["retained_bytes"] <= maximum
        and type(record["observed_bytes"]) is int and record["observed_bytes"] == record["retained_bytes"]
        and type(record["expires_at"]) is int and record["expires_at"] > 0
    )


def valid_mcp_output(record, summary):
    return (
        _valid_mcp_record(record, MCP_INLINE_BYTES + 1, MCP_ARTIFACT_BYTES)
        and isinstance(summary, dict) and summary.get("truncated") is True
        and summary.get("format") == record["media_type"]
        and all(summary.get(key) == record[key] for key in ("artifact_id", "observed_bytes", "retained_bytes", "sha256"))
        and all(isinstance(summary.get(key), str) and len(summary[key]) <= _EXCERPT_BYTES for key in ("head", "tail"))
    )


def _inline_json(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8", errors="backslashreplace")


def valid_mcp_inline_output(record, result):
    if not _valid_mcp_record(record, MCP_FEEDBACK_RETAIN_BYTES, MCP_INLINE_BYTES):
        return False
    try:
        payload = _inline_json(result)
    except (TypeError, ValueError, RecursionError):
        return False
    return record["retained_bytes"] == len(payload) and record["sha256"] == sha256(payload).hexdigest()


def compact_mcp_feedback(result):
    artifact = result.get("mcp_output") or result.get("mcp_inline_output")
    if not artifact or not tool_outcome_ok(result["tool_name"], result):
        return None
    identifier = artifact["artifact_id"]
    payload = result["result"]
    excerpt = payload["head"] if "mcp_output" in result else _inline_json(payload).decode("utf-8")
    compact = {
        "artifact_id": identifier, "format": "application/json", "retained_bytes": artifact["retained_bytes"],
        "sha256": artifact["sha256"], "context_compacted": True,
        "excerpt": excerpt[:128],
        "next_read": {"artifact_id": identifier, "offset": 0, "limit": 512},
        "hint": "Read the settled JSON with read_mcp_output.",
    }
    if result.get("recovery") == "mcp_operator_observation":
        compact["source"] = "operator_observation"
    return json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class RecordedMCPOutputReader:
    def __init__(self, turn, allowed):
        self.turn = turn
        self.allowed = allowed

    @staticmethod
    def tool_definition(handler):
        return ToolDefinition(
            name=READ_MCP_OUTPUT, handler=handler, idempotent=True,
            description="Read a page of retained JSON from a settled MCP result in this turn.",
            parameters={
                "type": "object", "additionalProperties": False, "required": ["artifact_id"],
                "properties": {
                    "artifact_id": {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT, "default": 1024},
                },
            },
        )

    async def read(self, artifact_id: str, offset: int = 0, limit: int = 1024) -> dict:
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MODEL_RANGE_LIMIT:
            raise ValueError("Invalid MCP output page size or offset")
        record = next((row for row in self.turn.output_records() if row["stream"] == "mcp"
                       and row["artifact_id"] == artifact_id), None)
        if record is None:
            raise ValueError("MCP output is not linked to a settled result in this turn")
        if not self.allowed(record):
            raise ValueError("MCP output access was withdrawn")
        try:
            _, data = await asyncio.to_thread(self.turn.read_output, artifact_id, offset, limit, streams=("mcp",))
        except OSError:
            raise ValueError("Stored MCP output is unavailable") from None
        if not self.allowed(record):
            raise ValueError("MCP output access was withdrawn")
        try:
            content, encoding = data.decode(), "utf-8"
        except UnicodeDecodeError:
            content, encoding = b64encode(data).decode("ascii"), "base64"
        end, size = offset + len(data), record["retained_bytes"]
        return {
            "artifact_id": artifact_id, "format": "application/json", "start": offset, "end": end,
            "encoding": encoding, "data": content, "retained_bytes": size, "next_offset": end if end < size else None,
        }
