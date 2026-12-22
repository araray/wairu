"""Async Python client for the local companion protocol."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from base64 import b64decode
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext, suppress
from itertools import pairwise
from pathlib import Path
from typing import Any
from uuid import UUID

from wairu.host.artifacts import (
    CATALOG_LIMIT,
    CATALOG_SCHEMA,
    FIND_SCHEMA,
    RANGE_SCHEMA,
    TRANSFER_PAGE_SCHEMA,
    TRANSFER_SCHEMA,
)
from wairu.host.protocol import (
    MAJOR,
    MAX_FRAME,
    MAX_VIEW_BYTES,
    MINOR,
    TRANSCRIPT_TEXT_LIMIT,
    TRANSCRIPT_WINDOW_LIMIT,
    TURN_CONTEXT_CHANGE,
    TURN_PROVIDER_BUDGET_ADMISSION,
    TURN_PROVIDER_CLIENT_TIMING,
    TURN_PROVIDER_PHASES,
    TURN_PROVIDER_STREAM_DRAIN,
    TURN_RECEIPT_DARWIN,
    TURN_RECEIPT_DARWIN_READ_OUTPUT,
    TURN_RECEIPT_TIMING,
    TURN_TOOLS_TRANSPORT,
    TURN_TOOL_PROPOSAL_ISSUES,
    TURN_TOOL_PROPOSAL_SCHEMA_FIELDS,
    TURN_TOOL_PROPOSAL_ENUM_CONSTRAINTS,
    TURN_TOOL_PROPOSAL_STRING_CONSTRAINTS,
    TURN_TOOL_PROPOSAL_SCHEMA_LIMITS,
    VIEW_CHUNK,
    HostError,
)
from wairu.sessions.conversation_goals import GOAL_ROUND_LABELS, MAX_OBJECTIVE_BYTES, MAX_UPCOMING_GOALS
from wairu.sessions.journal import contract_digest
from wairu.sessions.live_process_usage import valid_process_sample
from wairu.sessions.live_response import valid_mcp_progress
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, COMPLETION_LIMIT, STREAMS
from wairu.sessions.process_usage import valid_resource_usage
from wairu.sessions.produced_artifacts import PRODUCED_CATALOG_PAGE_SIZE, PRODUCED_KINDS
from wairu.sessions.swarm_job_notices import valid_review_completion
from wairu.sessions.swarm_tool_activity import (
    valid_swarm_proposal_rejections,
    valid_swarm_tool_results,
)
from wairu.sessions.swarm_usage import (
    SWARM_TREE_USAGE_CAPABILITY,
    SWARM_USAGE,
    valid_swarm_provider_requests,
    valid_swarm_tree_usage,
)
from wairu.sessions.tool_artifacts import TRANSFER_CHUNK, TURN_LIMIT, artifact_search_needle

_HANDLE = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TERMINAL_JOBS = frozenset(("exited", "cancelled", "timed_out", "failed"))
_CONVERSATION_STATES = frozenset(("pending", "settled", "archived", "forked", "migrated"))
_PROVIDER_RETRY_RECEIPT = "turn.provider_retry.receipt"
_RECEIPT_POLL_SECONDS = 0.25


class HostConnectionError(ConnectionError):
    """The connection lost framing, timed out, or stopped responding."""


def _history_cursor(view):
    token = view.get("next_cursor")
    return "next_cursor" in view and (token is None or isinstance(token, str) and 1 <= len(token) <= 512)


def _conversation_summary(row):
    return (isinstance(row, dict) and isinstance(row.get("state"), str) and row["state"] in _CONVERSATION_STATES
            and all(isinstance(row.get(key), str) for key in ("session_id", "updated_at", "title", "preview"))
            and 1 <= len(row["session_id"]) <= 512 and row["session_id"].isprintable()
            and type(row.get("settled_turns")) is int and row["settled_turns"] >= 0
            and all(key in row and (row[key] is None or isinstance(row[key], str) and _HANDLE.fullmatch(row[key]))
                    for key in ("latest_turn_id", "resume_turn_id")))


def _validate_job(row, identifier=None):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("id"), str) or not _HANDLE.fullmatch(row["id"])
        or (identifier is not None and row["id"] != identifier)
        or not isinstance(row.get("state"), str)
        or row["state"] not in (ACTIVE_JOB_STATES | _TERMINAL_JOBS | {"unknown"})
        or not isinstance(row.get("label"), str) or not isinstance(row.get("owner"), str)
        or any(type(row.get(key)) is not int or row[key] < 0 for key in ("stdout_bytes", "stderr_bytes"))
        or ("resource_usage" in row and (
            row["state"] not in _TERMINAL_JOBS or not valid_resource_usage(row["resource_usage"])
        ))
        or ("process_sample" in row and (
            row["state"] not in {"running", "stopping"} or not valid_process_sample(row["process_sample"])
        ))
        or (row.get("returncode") is not None and type(row["returncode"]) is not int)
        or ("swarm_batch" in row and (
            not isinstance(row["swarm_batch"], str) or not _HANDLE.fullmatch(row["swarm_batch"])
        ))
        or ("attachment" in row and (
            row["attachment"] not in ("foreground", "detached")
            or not isinstance(row.get("turn_id"), str) or not _HANDLE.fullmatch(row["turn_id"])
        ))
    ):
        raise HostConnectionError("Invalid local job result")
    return row


def _job_scope(turn, conversation):
    return {"anchor_turn_id" if conversation else "turn_id": UUID(turn).hex}


def _artifact_record(record):
    return (
        isinstance(record, dict) and isinstance(record.get("artifact_id"), str)
        and _HANDLE.fullmatch(record["artifact_id"]) is not None
        and isinstance(record.get("sha256"), str) and _SHA256.fullmatch(record["sha256"]) is not None
        and type(record.get("retained_bytes")) is int and record["retained_bytes"] >= 0
        and type(record.get("sequence")) is int and record["sequence"] >= 1
        and all(isinstance(record[key], str) for key in ("label", "media_type", "source") if key in record)
    )


def validate_artifact_catalog(reply, kind, stream, after, through, limit):
    tail, rows, next_after = reply.get("through_seq"), reply.get("artifacts"), reply.get("next_after")
    if (
        (reply.get("schema"), reply.get("kind"), reply.get("stream_id")) != (CATALOG_SCHEMA, kind, stream)
        or type(reply.get("after")) is not int or reply["after"] != after
        or type(tail) is not int or tail < 1 or (through is not None and tail != through)
        or not isinstance(rows, list) or len(rows) > limit
        or (next_after is not None and (type(next_after) is not int or len(rows) != limit or next_after != after + len(rows)))
        or not all(_artifact_record(row) and row["sequence"] <= tail
                   and row.get("state") in ("available", "missing", "expired", "invalid") for row in rows)
    ):
        raise HostConnectionError("Invalid retained artifact catalog page")
    if len({row["artifact_id"] for row in rows}) != len(rows) or any(
        prev["sequence"] > next_row["sequence"] for prev, next_row in pairwise(rows)
    ):
        raise HostConnectionError("Artifact receipts are out of order or repeated")
    return reply


def decode_artifact_range(reply, kind, stream, artifact_id, offset, limit, expected):
    record = reply.get("artifact")
    try:
        if (
            (reply.get("schema"), reply.get("kind"), reply.get("stream_id")) != (RANGE_SCHEMA, kind, stream)
            or not _artifact_record(record) or record["artifact_id"] != artifact_id
            or (expected is not None and record["sha256"] != expected)
            or type(reply.get("start")) is not int or reply["start"] != offset
            or type(reply.get("end")) is not int
        ):
            raise ValueError
        size, end, next_offset = record["retained_bytes"], reply["end"], reply["next_offset"]
        data = b64decode(reply["base64"], validate=True)
        if (
            not (0 <= offset < size or offset == size == 0)
            or end != min(size, offset + limit)
            or end - offset != len(data)
            or (next_offset is not None and type(next_offset) is not int)
            or next_offset != (end if end < size else None)
            or hashlib.sha256(data).hexdigest() != reply["page_sha256"]
            or (offset == 0 and end == size and reply["page_sha256"] != record["sha256"])
        ):
            raise ValueError
    except (TypeError, ValueError, KeyError) as exc:
        raise HostConnectionError("Retained artifact range or digest differs from the request") from exc
    return reply, data


def decode_artifact_find(reply, kind, stream, artifact_id, literal, offset, limit, expected):
    record = reply.get("artifact")
    try:
        needle = artifact_search_needle(literal, limit)
        if ((reply.get("schema"), reply.get("kind"), reply.get("stream_id")) != (FIND_SCHEMA, kind, stream)
                or not _artifact_record(record) or record["artifact_id"] != artifact_id
                or (expected is not None and record["sha256"] != expected)):
            raise ValueError
        size = record["retained_bytes"]
        start, end = reply["start"], reply["end"]
        match, match_end = reply["match_start"], reply["match_end"]
        next_match, next_offset = reply["next_match_offset"], reply["next_offset"]
        data = b64decode(reply["base64"], validate=True)
        if (type(start) is not int or type(end) is not int or not 0 <= offset <= start <= end <= size
                or end - start != len(data) or hashlib.sha256(data).hexdigest() != reply["page_sha256"]
                or (start == 0 and end == size and reply["page_sha256"] != record["sha256"])):
            raise ValueError
        if match is None:
            if start != offset or data or any(value is not None for value in (match_end, next_match, next_offset)):
                raise ValueError
        else:
            if (type(match) is not int or type(match_end) is not int or not start <= match < match_end <= end
                    or match_end - match != len(needle) or data[match - start:match_end - start] != needle
                    or end != min(size, start + limit)
                    or any(value is not None and type(value) is not int for value in (next_match, next_offset))
                    or next_match != (match_end if match_end < size else None)
                    or next_offset != (end if end < size else None)):
                raise ValueError
    except (TypeError, ValueError, KeyError) as exc:
        raise HostConnectionError("Retained artifact match or digest differs from the request") from exc
    return reply, data


def validate_artifact_transfer(reply, kind, stream, artifact_id, expected):
    record = reply.get("artifact")
    identifier = reply.get("transfer_id")
    if (
        (reply.get("schema"), reply.get("kind"), reply.get("stream_id")) != (TRANSFER_SCHEMA, kind, stream)
        or not isinstance(identifier, str) or not _HANDLE.fullmatch(identifier)
        or not _artifact_record(record) or record["artifact_id"] != artifact_id
        or (expected is not None and record["sha256"] != expected)
        or record["retained_bytes"] > TURN_LIMIT
        or type(reply.get("chunk_bytes")) is not int or reply["chunk_bytes"] != TRANSFER_CHUNK
    ):
        raise HostConnectionError("Invalid retained artifact transfer receipt")
    return identifier, record


def decode_artifact_transfer_page(reply, identifier, offset, size):
    try:
        if (
            (reply.get("schema"), reply.get("transfer_id")) != (TRANSFER_PAGE_SCHEMA, identifier)
            or type(reply.get("offset")) is not int or reply["offset"] != offset
        ):
            raise ValueError
        data = b64decode(reply["base64"], validate=True)
        if len(data) != min(TRANSFER_CHUNK, size - offset):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise HostConnectionError("Artifact transfer chunk differs from the request") from exc
    return data

def _submission_reply(reply, command_id, *, at=None, include_darwin=False):
    turn, position = reply.get("turn_id"), reply.get("at")
    digest = reply.get("response_schema_sha256")
    if (
        reply.get("command_id") != UUID(command_id).hex
        or not isinstance(turn, str) or not _HANDLE.fullmatch(turn)
        or type(position) is not int or position < 1
        or (at is not None and position != at)
        or reply.get("include_darwin", False) is not include_darwin
        or reply.get("state") not in ("queued", "admitted", "superseded")
        or ("response_schema_sha256" in reply and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)))
    ):
        raise HostConnectionError("Invalid submitted prompt receipt")
    return reply


def interaction_arguments(record: dict[str, Any]) -> Any:
    """Project the native review arguments for a recorded approval."""
    if managed := record.get("managed_job"):
        from wairu.sessions.managed_jobs import review_arguments

        return review_arguments(managed)
    if swarm := record.get("swarm_job"):
        from wairu.sessions.swarm_job_launch import review_arguments

        return review_arguments(swarm)
    if message := record.get("swarm_message"):
        from wairu.sessions.swarm_job_control import steering_preview

        return steering_preview(record["arguments"], message)
    return (record.get("index_job") or {}).get("arguments", record["arguments"])


class HostClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, timeout: float):
        self._reader = reader
        self._writer = writer
        self._timeout = timeout
        self._lock = asyncio.Lock()
        self._view_lock = asyncio.Lock()
        self._next = 0
        self._usable = True
        self.hello: dict[str, Any] = {}

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        """Send one request. Recover a lost receipt by reconnecting."""
        async with self._lock:
            if not self._usable:
                raise HostConnectionError("Open a new host connection")
            self._next += 1
            request_id = str(self._next)
            frame = json.dumps(
                {"v": MAJOR, "id": request_id, "method": method, "params": params},
                allow_nan=False, separators=(",", ":"),
            ).encode("ascii") + b"\n"
            if len(frame) > self.hello.get("max_frame", MAX_FRAME):
                raise ValueError("Request exceeds the negotiated host frame limit")

            try:
                async with asyncio.timeout(self._timeout):
                    self._writer.write(frame)
                    await self._writer.drain()
                    line = await self._reader.readline()
                    if len(line) > MAX_FRAME or not line.endswith(b"\n"):
                        raise ValueError("Missing response frame")
                    response = json.loads(line.decode("utf-8"))
                if (
                    not isinstance(response, dict)
                    or type(response.get("v")) is not int or response["v"] != MAJOR
                    or response.get("id") != request_id
                ):
                    raise ValueError("Response does not match the request")
                if response.keys() == {"v", "id", "result"} and isinstance(response["result"], dict):
                    return response["result"]
                error = response.get("error")
                if (
                    response.keys() != {"v", "id", "error"} or not isinstance(error, dict)
                    or not isinstance(error.get("code"), str) or not isinstance(error.get("message"), str)
                ):
                    raise ValueError("Malformed host error")
            except asyncio.CancelledError:
                self._usable = False
                raise
            except (OSError, ValueError, RecursionError) as exc:
                self._usable = False
                raise HostConnectionError("The host reply is unavailable. Reconnect and check its receipt.") from exc
            raise HostError(error["code"], error["message"],
                            **{k: v for k, v in error.items() if k not in ("code", "message")})

    async def negotiate(self) -> None:
        hello = await self.call("hello", min_minor=MINOR, max_minor=MINOR)
        if (
            type(hello.get("major")) is not int or hello["major"] != MAJOR
            or type(hello.get("minor")) is not int or hello["minor"] != MINOR
            or type(hello.get("max_frame")) is not int or not 1 <= hello["max_frame"] <= MAX_FRAME
            or not isinstance(hello.get("instance_id"), str)
            or not isinstance(hello.get("capabilities"), list)
            or not all(isinstance(method, str) for method in hello["capabilities"])
        ):
            raise HostConnectionError("The host hello has an incompatible shape")
        self.hello = hello

    def transcript_pages(
        self, turn_id: str, *, after_seq: int = 0, through_seq: int | None = None, limit: int = 50,
        follow: bool = False, include_tool_text: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Read an immutable committed prefix, optionally following later commits."""
        return self._transcript_pages(UUID(turn_id).hex, after_seq, through_seq, limit, follow,
                                      conversation=False, include_tool_text=include_tool_text)

    async def conversation_plan(self, anchor_turn_id: str) -> dict[str, Any]:
        anchor = UUID(anchor_turn_id).hex
        view = await self._read_view("conversation.plan", "coding.view.page", anchor_turn_id=anchor)
        if view.get("anchor_turn_id") != anchor or not isinstance(view.get("plan"), dict):
            raise HostConnectionError("Invalid recorded plan scope")
        return view["plan"]

    async def turn_transcript_snapshot(
        self, turn_id: str, *, after: int | None = None, through: int | None = None, limit: int = 60,
    ) -> dict[str, Any]:
        turn = UUID(turn_id).hex
        interval = {key: value for key, value in (("after_seq", after), ("through_seq", through)) if value is not None}
        view = await self._read_view(
            "session.transcript.snapshot", "coding.view.page", turn_id=turn, limit=limit, recent=not interval,
            include_headless=True, include_tool_text=True, **interval,
        )
        start, resume, end = (view.get(key) for key in ("after", "next_after", "through_seq"))
        if (
            view.get("turn_id") != turn or any(type(value) is not int for value in (start, resume, end))
            or not 0 <= start <= resume <= end or resume - start > limit
            or start != (max(0, end - limit) if not interval else after or 0)
            or (through is not None and end != through)
            or not isinstance(view.get("records"), list) or not isinstance(view.get("pending"), list)
        ):
            raise HostConnectionError("Invalid transcript snapshot scope")
        return view

    async def mixed_pending_approvals(self, anchor_turn_id: str) -> list[dict[str, Any]]:
        """Discover active shared reviews at mixed positions with exact source coordinates."""
        if "conversation.approvals" not in self.hello["capabilities"]:
            raise HostConnectionError("Mixed approvals are unavailable on this host")
        anchor = UUID(anchor_turn_id).hex
        view = await self._read_view("conversation.approvals", "coding.view.page", anchor_turn_id=anchor)
        through, approvals = view.get("through_position"), view.get("approvals")
        if (view.get("anchor_turn_id") != anchor or type(through) is not int or through < 0
                or not isinstance(approvals, list)):
            raise HostConnectionError("Invalid mixed approval snapshot")
        previous = 0
        for row in approvals:
            if not isinstance(row, dict):
                raise HostConnectionError("Invalid mixed approval header")
            position, sequence = row.get("position"), row.get("seq")
            turn, request, tool = row.get("turn_id"), row.get("request_id"), row.get("tool")
            if (type(position) is not int or not previous < position <= through
                    or type(sequence) is not int or not 0 < sequence <= position
                    or row.get("engine") not in ("lite", "darwin")
                    or not isinstance(turn, str) or not _HANDLE.fullmatch(turn)
                    or not isinstance(request, str) or not _SHA256.fullmatch(request)
                    or not isinstance(tool, str) or not 1 <= len(tool) <= 256):
                raise HostConnectionError("Invalid mixed approval header")
            previous = position
        return approvals

    async def turn_diff(self, turn_id: str, *, operation: int | None = None, page: int = 1) -> dict[str, Any]:
        turn = UUID(turn_id).hex
        selection = {"operation": operation} if operation is not None else {}
        view = await self._read_view("turn.diff", "coding.view.page", turn_id=turn, page=page, **selection)
        if view.get("turn_id") != turn or not isinstance(view.get("operations"), list):
            raise HostConnectionError("Invalid recorded diff scope")
        return view

    def _mixed_transcript(self, conversation: bool, include_darwin: bool) -> dict[str, bool]:
        if not include_darwin:
            return {}
        if not conversation:
            raise ValueError("Mixed transcript positions need a conversation anchor")
        if self.hello.get("transcript_mixed") != 1:
            raise HostConnectionError("Mixed conversation transcripts are unavailable on this host")
        return {"include_darwin": True}

    async def transcript_window(self, turn_id: str, *, conversation: bool = False, include_darwin: bool = False,
                                limit: int = TRANSCRIPT_WINDOW_LIMIT) -> dict[str, Any]:
        """Capture a recent interval and unresolved approval headers before it."""
        turn = UUID(turn_id).hex
        field = "anchor_turn_id" if conversation else "turn_id"
        mode = self._mixed_transcript(conversation, include_darwin)
        view = await self._read_view("transcript.window", "transcript.window.page", **{field: turn, "limit": limit}, **mode)
        after, through, pending = view.get("after"), view.get("through"), view.get("pending_approvals")
        if (view.get(field) != turn or type(after) is not int or type(through) is not int or through < 0
                or after != max(0, through - limit) or not isinstance(pending, list)
                or view.get("include_darwin", False) is not include_darwin):
            raise HostConnectionError("Invalid transcript window")
        previous = 0
        for row in pending:
            if not isinstance(row, dict):
                raise HostConnectionError("Invalid pending approval header")
            seq, request = row.get("seq"), row.get("request_id")
            ordinal = row.get("position") if conversation else seq
            if (type(seq) is not int or seq < 1 or type(ordinal) is not int or not previous < ordinal <= after
                    or not isinstance(request, str) or not _SHA256.fullmatch(request)
                    or row.get("kind") != "approval.requested"
                    or (conversation and (not isinstance(row.get("turn_id"), str) or not _HANDLE.fullmatch(row["turn_id"])))
                    or (not conversation and "turn_id" in row)):
                raise HostConnectionError("Invalid pending approval header")
            previous = ordinal
        return view

    async def transcript_text_range(
        self, turn_id: str, coordinate: int, *, conversation: bool = False, offset: int = 0,
        limit: int = TRANSCRIPT_TEXT_LIMIT, expected: Mapping[str, Any] | None = None,
        include_darwin: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        """Read visible journal text by turn sequence or conversation position."""
        selected = UUID(turn_id).hex
        if type(coordinate) is not int or not 1 <= coordinate < 2**63:
            raise ValueError("Transcript coordinate must be a positive journal cursor")
        if (type(offset) is not int or not 0 <= offset < 2**63
                or type(limit) is not int or not 1 <= limit <= TRANSCRIPT_TEXT_LIMIT):
            raise ValueError("Transcript byte range is outside the supported bounds")
        method, scope = "session.transcript.text", {"turn_id": selected, "seq": coordinate}
        capabilities = self.hello["capabilities"]
        mode = self._mixed_transcript(conversation, include_darwin)
        if conversation and "conversation.transcript.text" in capabilities:
            method = "conversation.transcript.text"
            scope = {"anchor_turn_id": selected, "position": coordinate, **mode}
        elif conversation:
            # An older host can resolve the conversation position through its
            # established replay method before opening that exact source row.
            records = [row async for page in self.conversation_pages(
                selected, after_position=coordinate - 1, through_position=coordinate, limit=1, include_tool_text=True,
                include_darwin=include_darwin,
            ) for row in page["records"]]
            if not records or "text_bytes" not in records[0]:
                raise HostError("not_found", "No transcript text at this conversation position")
            scope = {"turn_id": records[0]["turn_id"], "seq": records[0]["seq"]}
        if method not in capabilities:
            raise HostConnectionError("Transcript text is unavailable on this host")
        options = {"include_tool_text": True} if self.hello.get("transcript_tool_text") == 1 else {}
        page = await self.call(method, **scope, offset=offset, limit=limit, **options)
        try:
            data = b64decode(page["base64"], validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise HostConnectionError("Invalid transcript text bytes") from exc
        total, seq, source = page.get("text_bytes"), page.get("seq"), page.get("turn_id")
        next_offset = page.get("next_offset")
        if (any(page.get(field) != value for field, value in scope.items())
                or not isinstance(source, str) or not _HANDLE.fullmatch(source)
                or type(seq) is not int or seq < 1 or type(total) is not int or not 0 <= offset <= total
                or ("position" in scope and type(page.get("position")) is not int)
                or type(page.get("offset")) is not int or page["offset"] != offset
                or len(data) != min(limit, total - offset)
                or (next_offset is not None and type(next_offset) is not int)
                or next_offset != (offset + len(data) if offset + len(data) < total else None)):
            raise HostConnectionError("Invalid transcript text range")
        if self.hello.get("transcript_text_integrity") == 1:
            digest = page.get("text_sha256")
            page_digest = hashlib.sha256(data).hexdigest()
            if (not isinstance(digest, str) or not _SHA256.fullmatch(digest)
                    or page.get("page_sha256") != page_digest or (len(data) == total and digest != page_digest)):
                raise HostConnectionError("Transcript text checksum does not match")
        if expected is not None and any(page.get(field) != expected[field] for field in (
            "turn_id", "seq", "text_bytes", "text_sha256",
        ) if field in expected):
            raise HostConnectionError("Transcript text differs from the original receipt")
        return page, data

    async def transcript_text_chunks(
        self, turn_id: str, coordinate: int, *, conversation: bool = False, include_darwin: bool = False,
    ) -> AsyncIterator[bytes]:
        """Stream the complete visible UTF-8 bytes in order, checking the receipt between ranges."""
        offset, origin = 0, None
        digest = hashlib.sha256()
        while True:
            page, data = await self.transcript_text_range(
                turn_id, coordinate, conversation=conversation, offset=offset, expected=origin,
                include_darwin=include_darwin,
            )
            if origin is None:
                origin = page
            digest.update(data)
            offset = page["next_offset"]
            if offset is None and "text_sha256" in origin and digest.hexdigest() != origin["text_sha256"]:
                raise HostConnectionError("Complete transcript text checksum does not match")
            yield data
            if offset is None:
                return

    async def read_structured_response(
        self, turn_id: str, coordinate: int, *, conversation: bool = False,
        expected_schema_sha256: str | None = None, include_darwin: bool = False,
    ) -> dict[str, Any]:
        """Read a settled structured result at a transcript sequence or position."""
        selected = UUID(turn_id).hex
        if type(coordinate) is not int or not 1 <= coordinate < 2**63:
            raise ValueError("Transcript coordinate must be a positive journal cursor")
        if expected_schema_sha256 is not None and (
            not isinstance(expected_schema_sha256, str) or not _SHA256.fullmatch(expected_schema_sha256)
        ):
            raise ValueError("Expected schema digest must be a SHA-256 hex string")
        self._mixed_transcript(conversation, include_darwin)
        pages = (self.conversation_pages(selected, after_position=coordinate - 1,
                                         through_position=coordinate, limit=1, include_darwin=include_darwin)
                 if conversation else self.transcript_pages(selected, after_seq=coordinate - 1,
                                                            through_seq=coordinate, limit=1))
        try:
            records = [row async for page in pages for row in page["records"]]
        except HostError as exc:
            if conversation or exc.error["code"] != "not_found" or "darwin.response" not in self.hello["capabilities"]:
                raise
            return await self._read_darwin_response(selected, coordinate, expected_schema_sha256)
        if len(records) != 1 or records[0].get("kind") != "turn.closed" or "response_validation" not in records[0]:
            raise HostError("not_found", "No settled structured response at this transcript coordinate")
        record = records[0]
        if record.get("engine") == "darwin":
            return await self._read_darwin_response(record.get("turn_id", selected), record["seq"], expected_schema_sha256)
        validation = self._structured_validation(record, expected_schema_sha256)
        if validation["status"] == "invalid_response":
            return {"response_validation": validation}
        source, sequence, size = record.get("turn_id", selected), record["seq"], record.get("text_bytes")
        digest = record.get("text_sha256")
        if (
            not isinstance(source, str) or not _HANDLE.fullmatch(source)
            or type(size) is not int or not 0 < size <= MAX_VIEW_BYTES
            or ("text_sha256" in record and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)))
        ):
            raise HostConnectionError("Invalid structured response receipt")
        payload = bytearray()
        async for chunk in self.transcript_text_chunks(source, sequence):
            if len(payload) + len(chunk) > size:
                raise HostConnectionError("Structured response exceeds its recorded length")
            payload.extend(chunk)
        if len(payload) != size:
            raise HostConnectionError("Structured response length differs from its receipt")
        return self._decode_structured_response(payload, digest, validation)

    async def _read_darwin_response(self, turn, sequence, expected_schema_sha256):
        view = await self._read_view("darwin.response", "darwin.response.page", turn_id=turn, seq=sequence)
        if view.get("turn_id") != turn or type(view.get("seq")) is not int or view["seq"] != sequence:
            raise HostConnectionError("Structured response refers to a different transcript record")
        validation = self._structured_validation(view, expected_schema_sha256)
        if validation["status"] == "invalid_response":
            return {"response_validation": validation}
        text, digest = view.get("text"), view.get("text_sha256")
        if not isinstance(text, str) or not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise HostConnectionError("Invalid Darwin structured response receipt")
        try:
            body = text.encode("utf-8")
        except UnicodeError as exc:
            raise HostConnectionError("Invalid UTF-8 in the settled structured response") from exc
        return self._decode_structured_response(body, digest, validation)

    @staticmethod
    def _structured_validation(record, expected_schema_sha256):
        validation = record.get("response_validation")
        if (
            not isinstance(validation, dict)
            or not isinstance(validation.get("schema_sha256"), str) or not _SHA256.fullmatch(validation["schema_sha256"])
            or type(validation.get("repair_attempts")) is not int or validation["repair_attempts"] not in (0, 1)
        ):
            raise HostConnectionError("Invalid structured response receipt")
        status = validation.get("status")
        if not ((status == "valid" and "reason" not in validation)
                or (status == "invalid_response" and isinstance(validation.get("reason"), str))):
            raise HostConnectionError("Invalid structured response validation status")
        if expected_schema_sha256 is not None and validation["schema_sha256"] != expected_schema_sha256:
            raise HostConnectionError("Structured response differs from the expected schema")
        return validation

    @staticmethod
    def _decode_structured_response(payload, digest, validation):
        from wairu.sessions.response_schema import _json

        if digest is not None and hashlib.sha256(payload).hexdigest() != digest:
            raise HostConnectionError("Structured response checksum differs from its transcript receipt")
        try:
            value = _json(payload.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise HostConnectionError("Invalid JSON in the settled structured response") from exc
        return {"structured_response": value, "response_validation": validation}

    async def read_tool_receipt(
        self, turn_id: str, coordinate: int, *, conversation=False, include_darwin=False, output=False, offset=0,
        limit=None, expected: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read the verified receipt at one scoped turn sequence or conversation position."""
        selected = UUID(turn_id).hex
        if conversation:
            expected_scope = {"anchor_turn_id": selected, "position": coordinate}
            if include_darwin and TURN_RECEIPT_DARWIN not in self.hello["capabilities"]:
                raise HostConnectionError("Mixed conversation tool receipts are unavailable on this host")
            scope = {**expected_scope, **self._mixed_transcript(conversation, include_darwin)}
        else:
            scope = {"turn_id": selected, "seq": coordinate}
            expected_scope = {"turn_id": selected, "receipt": coordinate}
        return await self._read_tool_receipt("turn.receipt", scope, expected_scope, coordinate,
                                             output=output, offset=offset, limit=limit, expected=expected)

    async def _read_tool_receipt(self, method, scope, expected_scope, coordinate, *, output, offset, limit, expected):
        from wairu.sessions.tool_inventory_receipts import DARWIN_TOOL_RECEIPT, TOOL_OUTPUT_PAGE, TOOL_OUTPUT_PAGE_MAX

        if method not in self.hello["capabilities"]:
            raise HostConnectionError("Tool receipt inspection is unavailable on this host")
        if type(coordinate) is not int or not 1 <= coordinate < 2**63:
            raise ValueError("Tool receipt coordinate must be a positive journal cursor")
        if not output and (offset or limit is not None):
            raise ValueError("Select output before requesting a page")
        limit = TOOL_OUTPUT_PAGE if limit is None else limit
        if (type(offset) is not int or not 0 <= offset < 2**63
                or type(limit) is not int or not 1 <= limit <= TOOL_OUTPUT_PAGE_MAX):
            raise ValueError("Tool receipt output range is outside the supported bounds")
        page_options = {"output": True, "offset": offset, "limit": limit} if output else {}
        report = await self.call(method, **scope, **page_options)
        turn, receipt, links = report.get("turn_id"), report.get("receipt"), report.get("receipts")
        if (not isinstance(turn, str) or not _HANDLE.fullmatch(turn)
                or type(receipt) is not int or receipt < 1 or not isinstance(links, dict)
                or type(links.get("result")) is not int or links["result"] != receipt
                or any(not isinstance(report.get(key), str) for key in ("tool", "state"))
                or any(type(report.get(key)) is not type(value) or report[key] != value
                       for key, value in expected_scope.items())
                or ("output" in report) is not output):
            raise HostConnectionError("The host returned a different tool receipt")
        if report.get("schema") != "wairu.tool.result.v1":
            from wairu.sessions.darwin_tool_receipts import valid_darwin_tool_receipt

            if (method != "turn.receipt" or report.get("schema") != DARWIN_TOOL_RECEIPT
                    or (output and TURN_RECEIPT_DARWIN_READ_OUTPUT not in self.hello["capabilities"])
                    or TURN_RECEIPT_DARWIN not in self.hello["capabilities"] or not valid_darwin_tool_receipt(report)
                    or (expected is not None and any(report.get(key) != expected.get(key)
                         for key in ("schema", "turn_id", "receipt", "effect", "receipts", "tool", "state", "numbered_output")))):
                raise HostConnectionError("The host returned a different tool receipt")
        elif (type(report.get("proposal_sequence")) is not int or not 1 <= report["proposal_sequence"] < receipt
                or type(report.get("tool_call")) is not int or report["tool_call"] < 1):
            raise HostConnectionError("The host returned a different tool receipt")
        if output:
            page = report["output"]
            if not isinstance(page, dict):
                raise HostConnectionError("Invalid tool result output page")
            text, length, digest = page.get("text"), page.get("length"), page.get("text_sha256")
            if (not isinstance(text, str) or type(length) is not int or offset > length
                    or not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
                raise HostConnectionError("Invalid tool result output page")
            end = min(offset + limit, length)
            if (any(type(page.get(key)) is not int for key in ("offset", "end", "limit"))
                    or (page["offset"], page["end"], page["limit"]) != (offset, end, limit)
                    or len(text) != end - offset or page.get("next_offset") != (end if end < length else None)
                    or (len(text) == length and hashlib.sha256(text.encode()).hexdigest() != digest)):
                raise HostConnectionError("Invalid tool result output range")
        if expected is not None and ((turn, receipt) != (expected["turn_id"], expected["receipt"])
                                     or report.get("schema") != expected.get("schema")
                                     or report.get("worker") != expected.get("worker")
                                     or report.get("research") != expected.get("research")
                                     or (output and "output" in expected and
                                         expected["output"]["text_sha256"] != report["output"]["text_sha256"])):
            raise HostConnectionError("Tool result differs from the original receipt")
        return report

    async def turn_tools(self, turn_id: str, *, attempt: int | None = None) -> dict[str, Any]:
        """Read prepared tool definitions and source readiness for a saved model attempt."""
        from wairu.sessions.recorded_provider import valid_provider_outcome
        from wairu.sessions.tool_inventory_receipts import ATTEMPT_OUTCOMES, valid_tool_execution, valid_tool_inventory

        turn = UUID(turn_id).hex
        scope = {"turn_id": turn, **({"attempt": attempt} if attempt is not None else {})}
        capabilities = self.hello.get("capabilities", ())
        if TURN_RECEIPT_TIMING in capabilities:
            scope["include_timing"] = True
        if TURN_PROVIDER_PHASES in capabilities:
            scope["include_phases"] = True
        if TURN_PROVIDER_CLIENT_TIMING in capabilities:
            scope["include_client_timing"] = True
        if TURN_PROVIDER_BUDGET_ADMISSION in capabilities:
            scope["include_budget_admission"] = True
        if TURN_PROVIDER_STREAM_DRAIN in capabilities:
            scope["include_stream_drain"] = True
        if TURN_TOOL_PROPOSAL_ISSUES in capabilities:
            scope["include_issues"] = True
        if TURN_TOOL_PROPOSAL_SCHEMA_LIMITS in capabilities:
            scope["include_schema_limits"] = True
        if TURN_TOOL_PROPOSAL_SCHEMA_FIELDS in capabilities:
            scope["include_schema_fields"] = True
        if TURN_TOOL_PROPOSAL_STRING_CONSTRAINTS in capabilities:
            scope["include_string_constraints"] = True
        if TURN_TOOL_PROPOSAL_ENUM_CONSTRAINTS in capabilities:
            scope["include_enum_constraints"] = True
        method = TURN_TOOLS_TRANSPORT if TURN_TOOLS_TRANSPORT in capabilities else "turn.tools"
        view = await self._read_view(method, "turn.tools.page", **scope)
        tail, sequence = view.get("through_seq"), view.get("selected_attempt")
        state, inventory = view.get("state"), view.get("inventory")
        outcome, result_sequence = view.get("outcome"), view.get("outcome_sequence")
        if (
            view.get("turn_id") != turn or type(tail) is not int or tail < 1
            or (attempt is not None and sequence != attempt)
            or (sequence is not None and (type(sequence) is not int or not 1 < sequence <= tail))
            or state not in ("captured", "unobserved") or (state == "captured" and sequence is None)
            or (state == "captured" and not valid_tool_inventory(inventory))
            or (state == "unobserved" and inventory is not None)
            or not isinstance(outcome, str) or outcome not in ATTEMPT_OUTCOMES
            or ("provider_outcome" in view and (
                type(view.get("selected_step")) is not int
                or not valid_provider_outcome(view["provider_outcome"], attempt_sequence=sequence, step=view["selected_step"])
            ))
            or (outcome == "unconfirmed" and result_sequence is not None)
            or (outcome != "unconfirmed" and (
                sequence is None or type(result_sequence) is not int or not sequence < result_sequence <= tail
            ))
            or ("tool_execution" in view and (outcome != "reply recorded" or not valid_tool_execution(
                view["tool_execution"], proposal=result_sequence, through=tail,
            )))
        ):
            raise HostConnectionError("Invalid tool-inventory view")
        return view

    async def read_turn_attempts(self, turn_id: str, *, anchor_turn_id=None, limit=12, before=None) -> dict[str, Any]:
        """Read one page of recorded request boundaries and provider observations."""
        from wairu.sessions.recorded_provider import valid_turn_attempts

        if "turn.attempts" not in self.hello["capabilities"]:
            raise HostConnectionError("Request history is unavailable on this host")
        turn = UUID(turn_id).hex
        scope = {"turn_id": turn, "limit": limit}
        if TURN_RECEIPT_TIMING in self.hello["capabilities"]:
            scope["include_timing"] = True
        if TURN_PROVIDER_PHASES in self.hello["capabilities"]:
            scope["include_phases"] = True
        if TURN_PROVIDER_CLIENT_TIMING in self.hello["capabilities"]:
            scope["include_client_timing"] = True
        if TURN_PROVIDER_BUDGET_ADMISSION in self.hello["capabilities"]:
            scope["include_budget_admission"] = True
        if TURN_PROVIDER_STREAM_DRAIN in self.hello["capabilities"]:
            scope["include_stream_drain"] = True
        if TURN_CONTEXT_CHANGE in self.hello["capabilities"]:
            scope["include_context_change"] = True
        if anchor_turn_id is not None:
            scope["anchor_turn_id"] = UUID(anchor_turn_id).hex
        if before is not None:
            scope["before"] = before
        report = await self._read_view("turn.attempts", "turn.attempts.page", **scope)
        if not valid_turn_attempts(report, turn, before=before, limit=limit):
            raise HostConnectionError("Invalid request history snapshot")
        return report

    def conversation_pages(
        self, anchor_turn_id: str, *, after_position: int = 0, through_position: int | None = None,
        limit: int = 50, follow: bool = False,
        include_tool_text: bool = False, include_darwin: bool = False, include_controls: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Read or follow a recorded conversation across turn boundaries."""
        return self._transcript_pages(UUID(anchor_turn_id).hex, after_position, through_position, limit, follow,
                                      conversation=True, include_tool_text=include_tool_text, include_darwin=include_darwin,
                                      include_controls=include_controls)

    async def read_conversation_usage(self, anchor_turn_id: str) -> dict[str, Any]:
        """Read journaled usage for the conversation containing this interactive turn."""
        if "conversation.usage" not in self.hello["capabilities"]:
            raise HostConnectionError("Conversation usage is unavailable on this host")
        anchor = UUID(anchor_turn_id).hex
        view = await self._read_view("conversation.usage", "conversation.usage.page", anchor_turn_id=anchor)
        usage = view.get("usage")
        if (view.get("anchor_turn_id") != anchor or not isinstance(usage, dict)
                or usage.get("schema") != "wairu.conversation.usage.v1"):
            raise HostConnectionError("Invalid conversation usage snapshot")
        return usage

    async def browse_conversations(
        self, *, query: str | None = None, role: str = "any", since: str | None = None,
        before: str | None = None, cursor: str | None = None, limit: int = 20,
        by_turn: bool = False, pending_only: bool = False,
    ) -> dict[str, Any]:
        """List or search workspace conversations at a journaled history boundary."""
        method = "conversation.history.list"
        if method not in self.hello["capabilities"]:
            raise HostConnectionError("Conversation search is unavailable on this host")
        scope = {field: value for field, value in (
            ("query", query), ("role", role), ("since", since), ("before", before), ("cursor", cursor),
            ("limit", limit), ("by_turn", by_turn), ("pending_only", pending_only),
        ) if value is not None}
        view = await self._read_view(method, "conversation.history.page", **scope)
        sessions = view.get("sessions")
        if (not _history_cursor(view) or not isinstance(sessions, list) or len(sessions) > limit
                or not all(_conversation_summary(row) for row in sessions)):
            raise HostConnectionError("Invalid conversation history page")
        if by_turn and any(not isinstance(row.get("match_turn_id"), str) or not _HANDLE.fullmatch(row["match_turn_id"])
                           for row in sessions):
            raise HostConnectionError("Invalid matching turn in conversation search")
        return view

    async def read_conversation_history(
        self, session_id: str, *, limit: int = 8, cursor: str | None = None, at_turn: str | None = None,
    ) -> dict[str, Any]:
        """Open a settled transcript page and its current or pinned attach target."""
        method = "conversation.history.show"
        if method not in self.hello["capabilities"]:
            raise HostConnectionError("Conversation history is unavailable on this host")
        scope = {"session_id": session_id, "limit": limit}
        if cursor is not None:
            scope["cursor"] = cursor
        if at_turn is not None:
            scope["at_turn"] = UUID(at_turn).hex
        view = await self._read_view(method, "conversation.history.page", **scope)
        turns = view.get("turns")
        if (not _conversation_summary(view) or view["session_id"] != session_id or not _history_cursor(view)
                or not isinstance(turns, list) or len(turns) > limit
                or not all(isinstance(row, dict) and isinstance(row.get("turn_id"), str)
                           and _HANDLE.fullmatch(row["turn_id"]) for row in turns)
                or (at_turn is not None and (not turns or turns[-1]["turn_id"] != scope["at_turn"]))):
            raise HostConnectionError("Invalid settled conversation transcript")
        return view

    async def read_live_response(self, turn_id: str, *, conversation: bool = False,
                                 include_darwin: bool = False) -> dict[str, Any]:
        """Inspect transient response text or tool progress separately from the committed cursor."""
        identity = "anchor_turn_id" if conversation else "turn_id"
        turn = UUID(turn_id).hex
        options = {}
        if include_darwin:
            if self.hello.get("darwin_live") != 1 or "session.live" not in self.hello["capabilities"]:
                raise HostConnectionError("Mixed live activity is unavailable on this host")
            options["include_darwin"] = True
        reply = await self.call("session.live", **{identity: turn}, **options)
        state, attempt, source = reply.get("state"), reply.get("attempt_seq"), reply.get("turn_id")
        darwin = include_darwin and reply.get("engine") == "darwin"
        allowed = ("idle", "unavailable", "running") if darwin else ("idle", "unavailable", "streaming")
        if (
            (not conversation and source != turn)
            or (source is not None and (not isinstance(source, str) or not _HANDLE.fullmatch(source)))
            or state not in allowed
            or (state == "idle" and attempt is not None)
            or (state != "idle" and (source is None or type(attempt) is not int or attempt < 1))
            or (state == "streaming" and (
                not isinstance(reply.get("text"), str)
                or type(reply.get("offset")) is not int or reply["offset"] < 0
            ))
        ):
            raise HostConnectionError("Invalid live response snapshot")
        if include_darwin:
            engine, position = reply.get("engine"), reply.get("position")
            active = state != "idle" or "tool_progress" in reply
            if (engine not in (("lite", "darwin") if source is not None else (None,))
                    or (conversation and reply.get("anchor_turn_id") != turn)
                    or (conversation and active and (type(position) is not int or position < (attempt or 1)))
                    or (conversation and not active and position is not None)):
                raise HostConnectionError("Invalid live activity scope")
        if darwin:
            phase, frames = reply.get("phase"), reply.get("frames")
            if ({"text", "offset", "tool_progress"} & reply.keys()
                    or (state != "idle" and (not isinstance(phase, str) or not re.fullmatch("[a-z_]{1,40}", phase)))
                    or (state == "running" and (type(frames) is not int or not 0 <= frames < 2**63))
                    or (state != "running" and "frames" in reply)):
                raise HostConnectionError("Invalid Darwin model activity")
        if "tool_progress" in reply:
            progress = reply["tool_progress"]
            if (
                state != "idle" or source is None or not isinstance(progress, dict)
                or type(progress.get("effect_at")) is not int or progress["effect_at"] < 1
                or not valid_mcp_progress({key: value for key, value in progress.items() if key != "effect_at"})
            ):
                raise HostConnectionError("Invalid live tool progress snapshot")
        return reply

    async def artifact_catalogs(self, *, kind=None, before=None):
        params = {key: value for key, value in (("kind", kind), ("before", before)) if value is not None}
        reply = await self.call("artifact.catalogs", **params)
        rows, next_before = reply.get("catalogs"), reply.get("next_before")
        if (
            not isinstance(rows, list) or len(rows) > PRODUCED_CATALOG_PAGE_SIZE
            or not all(isinstance(row, dict) and isinstance(row.get("catalog_id"), str) and _HANDLE.fullmatch(row["catalog_id"])
                       and row.get("kind") in PRODUCED_KINDS and (kind is None or row["kind"] == kind)
                       and isinstance(row.get("label"), str) and isinstance(row.get("published_at"), str)
                       and type(row.get("count")) is int and row["count"] > 0
                       and type(row.get("cursor")) is int and 0 < row["cursor"] and (before is None or row["cursor"] < before)
                       for row in rows)
            or any(a["cursor"] <= b["cursor"] for a, b in pairwise(rows))
            or (next_before is not None and (len(rows) != PRODUCED_CATALOG_PAGE_SIZE or next_before != rows[-1]["cursor"]))
        ):
            raise HostConnectionError("Invalid artifact catalog discovery page")
        return reply

    async def artifacts(self, kind, stream_id, *, after=0, through=None, limit=CATALOG_LIMIT):
        stream = UUID(stream_id).hex
        params = {"kind": kind, "stream_id": stream, "after": after, "limit": limit}
        if through is not None:
            params["through"] = through
        reply = await self.call("artifact.list", **params)
        return validate_artifact_catalog(reply, kind, stream, after, through, limit)

    async def open_artifact(self, kind, stream_id, artifact_id, *, offset=0, limit=4096, expected=None):
        stream, identifier = UUID(stream_id).hex, UUID(artifact_id).hex
        params = {"kind": kind, "stream_id": stream, "artifact_id": identifier, "offset": offset, "limit": limit}
        if expected is not None:
            params["expected"] = expected
        reply = await self.call("artifact.open", **params)
        return decode_artifact_range(reply, kind, stream, identifier, offset, limit, expected)

    async def find_artifact(self, kind, stream_id, artifact_id, literal, *, offset=0, limit=4096, expected=None):
        stream, identifier = UUID(stream_id).hex, UUID(artifact_id).hex
        params = {"kind": kind, "stream_id": stream, "artifact_id": identifier, "literal": literal,
                  "offset": offset, "limit": limit}
        if expected is not None:
            params["expected"] = expected
        reply = await self.call("artifact.find", **params)
        return decode_artifact_find(reply, kind, stream, identifier, literal, offset, limit, expected)

    async def list_jobs(self, turn_id, *, conversation=False):
        reply = await self.call("job.list", **_job_scope(turn_id, conversation))
        rows = reply.get("jobs")
        if not isinstance(rows, list) or len(rows) > 50:
            raise HostConnectionError("Invalid local job list")
        return [_validate_job(row) for row in rows]

    async def read_job(self, turn_id, job_id, *, conversation=False, stream="stdout", offset=0, limit=4096):
        identifier = UUID(job_id).hex
        reply = await self.call(
            "job.read", **_job_scope(turn_id, conversation), job_id=identifier, stream=stream, offset=offset, limit=limit,
        )
        row = _validate_job(reply.get("job"), identifier)
        start, end, total = (reply.get(key) for key in ("offset", "next_offset", "total_bytes"))
        if (
            reply.get("stream") != stream or stream not in STREAMS
            or any(type(value) is not int for value in (start, end, total))
            or not offset <= start <= end <= total or end - start > limit
            or total != row[f"{stream}_bytes"]
            or reply.get("gap") != ([offset, start] if start > offset else None)
        ):
            raise HostConnectionError("Invalid job output range")
        raw = reply.pop("base64", None)
        try:
            if not isinstance(raw, str):
                raise ValueError("Missing output bytes")
            data = b64decode(raw, validate=True)
        except ValueError as exc:
            raise HostConnectionError("Invalid job output bytes") from exc
        if len(data) != end - start:
            raise HostConnectionError("Incorrect job output length")
        return reply, data

    async def stop_job(self, turn_id, job_id, *, conversation=False):
        identifier = UUID(job_id).hex
        reply = await self.call("job.stop", **_job_scope(turn_id, conversation), job_id=identifier)
        return _validate_job(reply.get("job"), identifier)

    async def detach_job(self, turn_id, job_id, *, conversation=False):
        identifier = UUID(job_id).hex
        reply = await self.call("job.detach", **_job_scope(turn_id, conversation), job_id=identifier)
        row = _validate_job(reply.get("job"), identifier)
        if "attachment" not in row:
            raise HostConnectionError("Missing shell attachment state")
        return row

    async def job_completions(self, turn_id, *, conversation=False, after=None, limit=COMPLETION_LIMIT):
        args = _job_scope(turn_id, conversation)
        if after is not None:
            args["after"] = after
        reply = await self.call("job.completions", **args, limit=limit)
        rows, cursor, through = (reply.get(key) for key in ("records", "next_after", "through"))
        baseline = through if after is None else after
        if (
            type(cursor) is not int or type(through) is not int or not 0 <= baseline <= cursor <= through
            or not isinstance(rows, list) or len(rows) > limit or cursor != baseline + len(rows)
            or reply.get("has_more") is not (cursor < through)
        ):
            raise HostConnectionError("Invalid job completion cursor")
        for sequence, row in enumerate(rows, baseline + 1):
            _validate_job(row)
            if row["state"] not in _TERMINAL_JOBS or row.get("sequence") != sequence:
                raise HostConnectionError("Invalid job completion order")
        return reply

    async def review_completions(self, turn_id, *, conversation=False, after=None, limit=COMPLETION_LIMIT):
        args = _job_scope(turn_id, conversation)
        if after is not None:
            args["after"] = after
        reply = await self.call("job.review-completions", **args, limit=limit)
        rows, cursor, through = (reply.get(key) for key in ("records", "next_after", "through"))
        baseline = through if after is None else after
        if (type(cursor) is not int or type(through) is not int or not 0 <= baseline <= cursor <= through
                or not isinstance(rows, list) or len(rows) > limit or reply.get("has_more") is not (cursor < through)
                or (after is None and rows) or (not rows and cursor != through)):
            raise HostConnectionError("Invalid reviewer completion cursor")
        position = baseline
        for row in rows:
            if not valid_review_completion(row) or not position < row["sequence"] <= cursor:
                raise HostConnectionError("Invalid reviewer completion receipt")
            position = row["sequence"]
        if position != cursor:
            raise HostConnectionError("Invalid reviewer completion page boundary")
        return reply

    async def turn_submission_target(self, anchor_turn_id: str) -> dict[str, Any]:
        """Read the current submission cursor and most recently admitted turn."""
        anchor = UUID(anchor_turn_id).hex
        reply = await self.call("turn.submit.target", anchor_turn_id=anchor)
        latest, at, seq = reply.get("turn_id"), reply.get("at"), reply.get("seq")
        if (reply.get("anchor_turn_id") != anchor or not isinstance(latest, str) or not _HANDLE.fullmatch(latest)
                or type(at) is not int or type(seq) is not int or not 0 < seq <= at < 2**63
                or reply.get("state") not in ("busy", "queued", "ready")):
            raise HostConnectionError("Invalid prompt submission target")
        return reply

    async def submit_turn(self, anchor_turn_id: str, command_id: str, *, at: int, text: str,
                          response_schema: bool | dict | None = None, include_darwin: bool = False) -> dict[str, Any]:
        """Queue text at a settled conversation cursor using a caller-owned command ID."""
        from wairu.sessions.response_schema import ResponseSchema

        schema = ResponseSchema(response_schema) if response_schema is not None else None
        if schema is not None and self.hello.get("response_schema") != 1:
            raise ValueError("This host does not accept response schemas for companion prompts")
        mode = self._submission_mode(include_darwin)
        reply = await self.call(
            "turn.submit", anchor_turn_id=anchor_turn_id, command_id=command_id, at=at, text=text,
            **({"response_schema": schema.document} if schema is not None else {}),
            **mode,
        )
        receipt = _submission_reply(reply, command_id, at=at, include_darwin=include_darwin)
        if receipt.get("response_schema_sha256") != (schema.digest if schema else None):
            raise HostConnectionError("The submitted response schema differs from the receipt")
        return receipt

    def _submission_mode(self, include_darwin: bool) -> dict[str, bool]:
        if not include_darwin:
            return {}
        if self.hello.get("mixed_turn_submissions") != 1:
            raise HostConnectionError("Mixed prompt submission is unavailable on this host")
        return {"include_darwin": True}

    async def turn_submission(self, anchor_turn_id: str, command_id: str, *, include_darwin: bool = False,
                              digest: str | None = None) -> dict[str, Any]:
        """Read the durable prompt submission receipt without affecting execution."""
        mode = self._submission_mode(include_darwin)
        if digest is not None and self.hello.get("mixed_turn_submissions") != 1:
            raise HostConnectionError("Exact prompt receipts are unavailable on this host")
        reply = await self.call("turn.submit.status", anchor_turn_id=anchor_turn_id, command_id=command_id,
                                **mode, **({"digest": digest} if digest is not None else {}))
        return _submission_reply(reply, command_id, include_darwin=include_darwin)

    async def read_goal_queue(self, anchor_turn_id: str) -> dict[str, Any]:
        return await self._goal_queue("goal.queue.read", anchor_turn_id)

    async def change_goal_queue(self, anchor_turn_id: str, action: str, *, at: int,
                                identifier: str | None = None, value: str | None = None) -> dict[str, Any]:
        fields = {key: item for key, item in (("identifier", identifier), ("value", value)) if item is not None}
        return await self._goal_queue("goal.queue.change", anchor_turn_id, action=action, at=at, **fields)

    async def _goal_queue(self, method, anchor, **params):
        view = await self._read_view(method, "goal.queue.page", anchor_turn_id=anchor, **params)
        entries, goal = view.get("entries"), view.get("goal")

        def valid_entry(entry):
            return (isinstance(entry, dict) and isinstance(entry.get("id"), str) and _HANDLE.fullmatch(entry["id"])
                    and isinstance(entry.get("objective"), str)
                    and 1 <= len(entry["objective"].encode("utf-8", errors="replace")) <= MAX_OBJECTIVE_BYTES)

        def valid_round(last_round):
            return (isinstance(last_round, dict)
                    and isinstance(last_round.get("turn_id"), str) and _HANDLE.fullmatch(last_round["turn_id"])
                    and last_round["turn_id"] == goal.get("turn")
                    and type(last_round.get("ordinal")) is int and last_round["ordinal"] == goal["rounds"] > 0
                    and type(last_round.get("at")) is int and last_round["at"] > 0
                    and isinstance(last_round.get("outcome"), str) and last_round["outcome"] in GOAL_ROUND_LABELS)

        if (
            view.get("anchor_turn_id") != anchor or type(view.get("at")) is not int or view["at"] < 0
            or not isinstance(entries, list) or len(entries) > MAX_UPCOMING_GOALS
            or not all(valid_entry(entry) for entry in entries) or len({entry["id"] for entry in entries}) != len(entries)
            or type(view.get("start_requested")) is not bool or (view["start_requested"] and not entries)
            or "goal" not in view or (goal is not None and (
                not valid_entry(goal) or any(type(goal.get(key)) is not int or goal[key] < 0 for key in ("at", "rounds", "limit"))
                or not isinstance(goal.get("state"), str) or not isinstance(goal.get("phase"), str)
                or ("last_round" in goal and not valid_round(goal["last_round"]))
                or ("waiting_turn" in goal and (not isinstance(goal["waiting_turn"], str)
                                               or not _HANDLE.fullmatch(goal["waiting_turn"])))
            ))
        ):
            raise HostConnectionError("Invalid conversation goal queue snapshot")
        return view

    async def read_verified_goal(self, anchor_turn_id: str) -> dict[str, Any]:
        return await self._verified_goal("goal.verified.read", anchor_turn_id)

    async def verified_goal_history(self, anchor_turn_id: str, *, after=0) -> dict[str, Any]:
        return await self._verified_goal("goal.verified.history", anchor_turn_id, after=after)

    async def change_verified_goal(self, anchor_turn_id: str, action: str, *, at: int, **fields) -> dict[str, Any]:
        return await self._verified_goal("goal.verified.change", anchor_turn_id, action=action, at=at, **fields)

    async def _verified_goal(self, method, anchor, **params):
        result = await self._read_view(method, "goal.verified.page", anchor_turn_id=anchor, **params)
        view = result.get("view")
        if result.get("anchor_turn_id") != UUID(anchor).hex or not isinstance(view, dict):
            raise HostConnectionError("Invalid verified goal snapshot")
        if method == "goal.verified.history":
            if not isinstance(view.get("events"), list) or "next_after" not in view:
                raise HostConnectionError("Invalid verified goal history")
        elif type(view.get("at")) is not int or view.get("state") not in (
            "inactive", "active", "paused", "completed", "cancelled",
        ):
            raise HostConnectionError("Invalid verified goal status")
        return view

    async def submit_verified_goal_run(self, anchor_turn_id: str, command_id: str, *, at: int, **options):
        return await self._verified_goal_run("submit", anchor_turn_id, command_id, at=at,
                                             **{key: value for key, value in options.items() if value is not None})

    async def verified_goal_run_status(self, anchor_turn_id: str, command_id: str | None = None):
        return await self._verified_goal_run("status", anchor_turn_id, command_id)

    async def withdraw_verified_goal_run(self, anchor_turn_id: str, command_id: str):
        return await self._verified_goal_run("withdraw", anchor_turn_id, command_id)

    async def _verified_goal_run(self, action, anchor, command, **params):
        if command is not None:
            params["command_id"] = command
        reply = await self.call(f"goal.verified.run.{action}", anchor_turn_id=anchor, **params)
        if reply.get("anchor_turn_id") != UUID(anchor).hex or "request" not in reply:
            raise HostConnectionError("Invalid verified goal run response")
        receipt = reply["request"]
        if receipt is None and action == "status" and command is None:
            return None
        if (
            not isinstance(receipt, dict)
            or any(not isinstance(receipt.get(key), str) or not _HANDLE.fullmatch(receipt[key])
                   for key in ("command_id", "goal_id"))
            or (command is not None and receipt["command_id"] != UUID(command).hex)
            or type(receipt.get("at")) is not int or receipt["at"] < 1
            or ("at" in params and receipt["at"] != params["at"])
            or receipt.get("state") not in ("queued", "admitted", "withdrawn", "blocked", "superseded")
            or (receipt["state"] == "admitted" and (
                not isinstance(receipt.get("batch_id"), str) or not _HANDLE.fullmatch(receipt["batch_id"])
                or any(type(receipt.get(key)) is not int or receipt[key] < 1 for key in ("ordinal", "round_at"))
            ))
        ):
            raise HostConnectionError("Invalid verified goal run receipt")
        return receipt

    async def schedule_view(self, operation: str, **params) -> dict[str, Any]:
        """Inspect a schedule or apply an exact, journaled change."""
        if operation not in {"list", "show", "history", "notifications", "change"}:
            raise ValueError("Unknown schedule operation")
        scope = {key: value for key, value in params.items() if value is not None}
        if "schedule" in scope:
            scope["schedule_id"] = scope.pop("schedule")
        result = await self._read_view(f"schedule.{operation}", "schedule.page", **scope)
        view = result.get("view")
        if (result.get("workspace") != self.hello["workspace"] or result.get("operation") != operation
                or not isinstance(view, dict)):
            raise HostConnectionError("Invalid schedule snapshot")
        if operation == "list":
            if not isinstance(view.get("schedules"), list) or "next_before" not in view:
                raise HostConnectionError("Invalid schedule list")
        else:
            selected = view.get("schedule") if operation == "change" else view
            if not isinstance(selected, dict) or selected.get("id") != UUID(scope["schedule_id"]).hex:
                raise HostConnectionError("The result refers to a different schedule")
            if "kind" in scope and selected.get("kind") != scope["kind"]:
                raise HostConnectionError("The result refers to a different schedule registry")
            if operation == "change" and (
                view.get("command_id") != UUID(scope["command_id"]).hex or view.get("action") != scope["action"]
                or selected.get("revision") != scope["revision"] + 1
            ):
                raise HostConnectionError("The schedule change receipt differs from the request")
        return view

    async def cancellation_target(self, turn_id: str, *, conversation: bool = False) -> dict[str, Any]:
        """Read the active turn and exact reviewed sequence for cancellation."""
        key = "anchor_turn_id" if conversation else "turn_id"
        return await self.call("turn.cancel.target", **{key: turn_id})

    async def cancel_turn(self, turn_id: str, command_id: str, *, at: int) -> dict[str, Any]:
        """Queue cancellation of the reviewed recorded turn."""
        return await self.call("turn.cancel", turn_id=turn_id, command_id=command_id, at=at)

    async def turn_cancellation(self, turn_id: str, command_id: str) -> dict[str, Any]:
        """Read the committed disposition of a cancellation command."""
        return await self.call("turn.cancel.status", turn_id=turn_id, command_id=command_id)

    async def pause_target(self, turn_id: str) -> dict[str, Any]:
        """Read the current pause cursor for this recorded turn."""
        return await self.call("turn.pause.target", turn_id=turn_id)

    async def pause_turn(self, turn_id: str, command_id: str, *, at: int) -> dict[str, Any]:
        """Request a pause at the reviewed recorded turn boundary."""
        return await self.call("turn.pause", turn_id=turn_id, command_id=command_id, at=at)

    async def turn_pause(self, turn_id: str, command_id: str) -> dict[str, Any]:
        """Read the committed state of the same pause through resume or cancellation."""
        return await self.call("turn.pause.status", turn_id=turn_id, command_id=command_id)

    async def steer_turn(self, turn_id: str, command_id: str, *, at: int, text: str) -> dict[str, Any]:
        """Queue literal guidance at a reviewed turn sequence."""
        return await self.call("turn.steer", turn_id=turn_id, command_id=command_id, at=at, text=text)

    async def turn_steering(self, turn_id: str, command_id: str) -> dict[str, Any]:
        """Inspect admission and settlement of an existing steering command."""
        return await self.call("turn.steer.status", turn_id=turn_id, command_id=command_id)

    async def steering_receipt(self, turn_id: str, command_id: str, *, at: int, text_sha256: str) -> dict[str, Any]:
        """Recover a receipt only if its exact cursor and correction match."""
        return await self.call("turn.steer.receipt", turn_id=turn_id, command_id=command_id, at=at, text_sha256=text_sha256)

    async def darwin_activity(self, turn_id: str, *, after: int = 0, through: int | None = None) -> dict[str, Any]:
        scope = {} if through is None else {"through": through}
        page = await self.call("darwin.turn.follow", turn_id=turn_id, after=after, **scope)
        end, cursor, more = (page.get(key) for key in ("through_seq", "next_after", "has_more"))
        if (page.get("turn_id") != turn_id or type(end) is not int or type(cursor) is not int
                or (through is not None and through != end)
                or not after <= cursor <= end or type(more) is not bool or more != (cursor < end)
                or end > after and cursor == after or page.get("state") not in ("open", "closed", "abandoned")
                or not isinstance(page.get("records"), list) or type(page.get("local_review")) is not bool
                or type(page.get("steering_enabled", False)) is not bool):
            raise HostConnectionError("The host returned inconsistent Darwin activity coordinates")
        pause = page.get("pause_target")
        if pause is not None and (
            more or not isinstance(pause, dict)
            or pause.get("state") not in ("ready", "queued", "paused", "idle")
            or (pause["state"] == "idle" and (pause.get("turn_id") is not None or pause.get("at") is not None))
            or (pause["state"] != "idle" and (pause.get("turn_id") != turn_id or type(pause.get("at")) is not int
                                              or pause["at"] != end))
        ):
            raise HostConnectionError("The host returned invalid Darwin pause coordinates")
        position = after
        for row in page["records"]:
            if (not isinstance(row, dict) or type(row.get("seq")) is not int or not position < row["seq"] <= cursor
                    or not isinstance(row.get("at"), str) or not isinstance(row.get("events"), list)
                    or not all(isinstance(event, dict) and isinstance(event.get("type"), str) for event in row["events"])):
                raise HostConnectionError("The host returned an invalid Darwin activity receipt")
            position = row["seq"]
        review = page.get("review")
        if review is not None and (
                more or not isinstance(review, dict) or type(review.get("seq")) is not int or not 0 < review["seq"] <= cursor
                or not isinstance(review.get("request_id"), str) or not _SHA256.fullmatch(review["request_id"])
                or not isinstance(review.get("tool"), str)):
            raise HostConnectionError("The host returned invalid Darwin review coordinates")
        return page

    async def provider_recovery(self, turn_id: str) -> dict[str, Any]:
        """Inspect the reviewed cursor and unsettled attempt for a recorded Lite or Darwin turn."""
        return await self.call("turn.provider_retry.inspect", turn_id=turn_id)

    async def authorize_provider_retry(
        self, turn_id: str, *, at: int, http_read_timeout: int | None = None,
        reconnect: Callable[[], AbstractAsyncContextManager[HostClient]] | None = None,
    ) -> dict[str, Any]:
        """Authorize one resend. With reconnect, check the exact receipt after a lost reply."""
        options = {} if http_read_timeout is None else {"http_read_timeout": http_read_timeout}
        try:
            return await self.call("turn.provider_retry.authorize", turn_id=turn_id, at=at, **options)
        except HostConnectionError:
            if reconnect is not None and _PROVIDER_RETRY_RECEIPT in self.hello.get("capabilities", ()):
                try:
                    async with asyncio.timeout(self._timeout):
                        return await self._wait_for_provider_retry_receipt(reconnect, turn_id, at=at, **options)
                except TimeoutError:
                    pass
            raise

    @staticmethod
    async def _wait_for_provider_retry_receipt(reconnect, turn_id, *, at, http_read_timeout=None):
        while True:
            try:
                async with reconnect() as host:
                    while True:
                        try:
                            return await host.provider_retry_receipt(turn_id, at=at, http_read_timeout=http_read_timeout)
                        except HostError as exc:
                            if exc.error["code"] != "not_found":
                                raise
                        await asyncio.sleep(_RECEIPT_POLL_SECONDS)
            except OSError:
                await asyncio.sleep(_RECEIPT_POLL_SECONDS)

    async def provider_retry_receipt(
        self, turn_id: str, *, at: int, http_read_timeout: int | None = None,
    ) -> dict[str, Any]:
        """Read a saved resend authorization at its original review coordinates."""
        options = {} if http_read_timeout is None else {"http_read_timeout": http_read_timeout}
        return await self.call(_PROVIDER_RETRY_RECEIPT, turn_id=turn_id, at=at, **options)

    async def inspect_archive(self, turn_id: str, *, conversation: bool = False) -> dict[str, Any] | None:
        """Read a bounded archive review at the native turn cursor."""
        key = "anchor_turn_id" if conversation else "turn_id"
        return (await self.call("turn.archive.inspect", **{key: turn_id}))["archive"]

    async def archive_turn(self, turn_id: str, *, at: int) -> dict[str, Any]:
        """Archive the reviewed turn and bind its verified pre-turn history."""
        return (await self.call("turn.archive", turn_id=turn_id, at=at))["archive"]

    async def pending_question(
        self, turn_id: str, *, conversation: bool = False, form: bool = False, include_darwin: bool = False,
    ) -> dict[str, Any] | None:
        """Read the pending question in a turn or the active turn of a conversation."""
        key = "anchor_turn_id" if conversation else "turn_id"
        scope: dict[str, str | bool] = {key: turn_id}
        if include_darwin:
            if not conversation:
                raise ValueError("Mixed question discovery requires a conversation anchor")
            if self.hello.get("question_conversation_mixed") != 1:
                raise HostConnectionError("Mixed conversation questions are unavailable on this host")
            scope["include_darwin"] = True
        method = "question.form.pending" if form else "question.pending"
        return (await self.call(method, **scope))["question"]

    async def read_question(self, turn_id: str, question_id: str, *, form: bool = False) -> dict[str, Any]:
        """Read the question or its redacted resolution receipt."""
        method = "question.form.read" if form else "question.read"
        return await self.call(method, turn_id=turn_id, question_id=question_id)

    async def answer_question(
        self, turn_id: str, question_id: str, command_id: str, *, at: int, answer: dict[str, Any], form: bool = False,
    ) -> dict[str, Any]:
        """Answer the exact question revision using a caller-owned command ID."""
        method = "question.form.answer" if form else "question.answer"
        return await self.call(method, turn_id=turn_id, question_id=question_id, command_id=command_id, at=at, answer=answer)

    async def background_questions(self, turn_id: str, *, conversation=False) -> dict[str, Any]:
        key = "anchor_turn_id" if conversation else "turn_id"
        return await self.call("question.background.list", **{key: turn_id})

    async def background_question_page(
        self, turn_id: str, *, conversation=False, after=0, through=None, limit=16,
    ) -> dict[str, Any]:
        scope = {"anchor_turn_id" if conversation else "turn_id": turn_id}
        if through is not None:
            scope["through"] = through
        return await self.call("question.background.page", **scope, after=after, limit=limit)

    async def read_background_question(self, turn_id: str, question_id: str) -> dict[str, Any]:
        return await self.call("question.background.read", turn_id=turn_id, question_id=question_id)

    async def answer_background_question(self, turn_id, question_id, command_id, *, at, answer) -> dict[str, Any]:
        return await self.call("question.background.answer", turn_id=turn_id, question_id=question_id,
                               command_id=command_id, at=at, answer=answer)

    async def withdraw_background_question(self, turn_id, question_id, command_id, *, at) -> dict[str, Any]:
        return await self.call("question.background.withdraw", turn_id=turn_id, question_id=question_id,
                               command_id=command_id, at=at)

    async def _transcript_pages(self, turn, after, through, limit, follow, *, conversation, include_tool_text,
                                include_darwin=False, include_controls=False):
        method = "conversation.transcript" if conversation else "session.transcript"
        identity = "anchor_turn_id" if conversation else "turn_id"
        position = "position" if conversation else "seq"
        after_field, through_field = f"after_{position}", f"through_{position}"
        include_headless = not conversation and self.hello.get("transcript_headless") == 1
        terminal = ("archived", "closed", "cancelled") if include_headless else ("archived", "closed")
        states = (*terminal, "open", "archiving", "paused") if include_headless else (*terminal, "open", "archiving")
        mode = self._mixed_transcript(conversation, include_darwin)
        if include_controls:
            if not include_darwin or self.hello.get("mixed_turn_controls") != 1:
                raise HostConnectionError("Mixed turn controls are unavailable on this host")
            mode["include_controls"] = True
        while True:
            params = {identity: turn, after_field: after, "limit": limit, **mode}
            if include_tool_text and self.hello.get("transcript_tool_text") == 1:
                params["include_tool_text"] = True
            if include_headless:
                params["include_headless"] = True
            if through is not None:
                params[through_field] = through
            page = await self.call(method, **params)
            cursor, tail = page.get("next_after"), page.get(through_field)
            records, state = page.get("records"), page.get("turn_state")
            if (
                page.get(identity) != turn
                or page.get("include_darwin", False) is not include_darwin
                or type(cursor) is not int or type(tail) is not int
                or not after <= cursor <= tail or (cursor == after and cursor < tail)
                or (through is not None and tail != through)
                or page.get("has_more") is not (cursor < tail)
                or (not conversation and state not in states)
                or not isinstance(records, list)
            ):
                raise HostConnectionError("Invalid transcript page")
            if include_controls and (
                "controls" not in page or not self._valid_mixed_controls(page["controls"], cursor, tail)
            ):
                raise HostConnectionError("Invalid mixed turn controls")
            prev = after
            for record in records:
                if not isinstance(record, dict):
                    raise HostConnectionError("Invalid transcript record")
                ordinal = record.get(position)
                if type(ordinal) is not int or not prev < ordinal <= cursor:
                    raise HostConnectionError("Invalid transcript record sequence")
                if conversation and (
                    not isinstance(record.get("turn_id"), str) or len(record["turn_id"]) != 32
                    or type(record.get("seq")) is not int or record["seq"] < 1
                ):
                    raise HostConnectionError("Missing transcript source turn")
                prev = ordinal
            yield page
            after = cursor
            if cursor < tail:
                through = tail
            elif not follow or state in terminal:
                return
            else:
                through = None
                await asyncio.sleep(0.25)

    @staticmethod
    def _valid_mixed_controls(controls, cursor, tail):
        if controls is None:
            return True
        if (cursor != tail or not isinstance(controls, dict)
                or not isinstance(controls.get("turn_id"), str) or not _HANDLE.fullmatch(controls["turn_id"])
                or controls.get("engine") not in ("lite", "darwin")
                or controls.keys() != {"turn_id", "engine", "steering_at", "interrupt"}):
            return False
        steering, interrupt = controls["steering_at"], controls["interrupt"]
        if steering is not None and (type(steering) is not int or not 1 <= steering <= cursor):
            return False
        if interrupt is None:
            return steering is not None
        darwin = controls["engine"] == "darwin"
        states = ("ready", "queued", "paused") if darwin else ("ready", "queued")
        return (isinstance(interrupt, dict) and interrupt.keys() == {"action", "at", "state"}
                and interrupt["action"] == ("pause" if darwin else "cancel")
                and interrupt["state"] in states and type(interrupt["at"]) is int
                and 1 <= interrupt["at"] <= cursor and (steering is None or steering == interrupt["at"]))

    async def broadcast_swarm(self, batch_id: str, broadcast_id: str, generation: int, text: str) -> dict[str, Any]:
        return await self.call("swarm.broadcast", batch_id=batch_id, broadcast_id=broadcast_id,
                               generation=generation, text=text)

    async def swarm_broadcast(self, batch_id: str, broadcast_id: str) -> dict[str, Any]:
        return await self.call("swarm.broadcast.status", batch_id=batch_id, broadcast_id=broadcast_id)

    async def read_swarm_view(self, batch_id: str) -> dict[str, Any]:
        """Read one immutable presentation across bounded frames on this pipe."""
        return await self._read_view("swarm.view", "swarm.view.page", batch_id=batch_id)

    async def read_swarm_timeline(self, batch_id: str, *, member=None) -> dict[str, Any]:
        batch = UUID(batch_id).hex
        scope = {"member": member} if member is not None else {}
        report = await self._read_view("swarm.timeline", "swarm.timeline.page", batch_id=batch, **scope)
        if (report.get("schema") != "wairu.swarm.timeline.v1" or report.get("batch_id") != batch
                or report.get("member") != member or report.get("captures") != []
                or ("stop_requests" in report and not isinstance(report["stop_requests"], list))
                or any(not isinstance(report.get(key), list) for key in ("batch_events", "worker_events"))):
            raise HostConnectionError("The host returned a different swarm timeline")
        return report

    async def read_swarm_recovery(self, batch_id: str, *, members=()) -> dict[str, Any]:
        """Read one read-only recovery projection across bounded frames on this pipe."""
        try:
            batch = UUID(batch_id).hex
        except ValueError:
            raise ValueError("Use a complete swarm batch ID.") from None
        ordinals = list(members)
        if any(type(member) is not int or not 1 <= member <= 128 for member in ordinals) or (
                len(set(ordinals)) != len(ordinals)):
            raise ValueError("Select each existing worker ordinal at most once.")
        report = await self._read_view("swarm.recovery", "swarm.recovery.page", batch_id=batch,
                                       **({"members": ordinals} if ordinals else {}))
        workers = report.get("workers")
        seen: set[int] = set()
        reported: list[int] = []
        malformed = False
        if isinstance(workers, list):
            for worker in workers:
                if (not isinstance(worker, dict) or type(worker.get("ordinal")) is not int
                        or not 1 <= worker["ordinal"] <= 128 or worker["ordinal"] in seen):
                    malformed = True
                    break
                seen.add(worker["ordinal"])
                reported.append(worker["ordinal"])
        else:
            malformed = True
        if (report.get("schema") != "wairu.swarm.recovery.v1" or report.get("batch_id") != batch
                or type(report.get("generation")) is not int or report["generation"] < 1
                or type(report.get("through_seq")) is not int or report["through_seq"] < 1
                or not isinstance(report.get("blockers"), list) or not isinstance(report.get("choices"), list)
                or malformed
                or (ordinals and reported != sorted(ordinals))):
            raise HostConnectionError("The host returned a different swarm recovery")
        return report

    async def read_swarm_lineage(self, worker_id: str) -> dict[str, Any]:
        """Read one stable worker's admitted continuation chain across bounded frames."""
        from wairu.sessions.swarm_continuations import member_ref

        batch, ordinal = member_ref(worker_id)
        report = await self._read_view("swarm.lineage", "swarm.lineage.page", worker_id=worker_id)
        positions = report.get("positions")
        previous = None
        if (
            report.get("schema") != "wairu.swarm.lineage.v1" or report.get("worker_id") != worker_id
            or report.get("captures") != [] or not isinstance(positions, list) or not positions
        ):
            raise HostConnectionError("The host returned a different swarm lineage")
        for number, position in enumerate(positions, 1):
            if (
                not isinstance(position, dict) or type(position.get("number")) is not int or position["number"] != number
                or not isinstance(position.get("batch_id"), str) or type(position.get("member")) is not int
                or not isinstance(position.get("batch_events"), list) or not isinstance(position.get("worker_events"), list)
                or type(position.get("journal_tail")) is not int or position["journal_tail"] <= 0
                or "continued_from" not in position
                or (position["continued_from"] is not None) != (number > 1)
            ):
                raise HostConnectionError("The host returned a different swarm lineage")
            source = position["continued_from"]
            try:
                member_ref(f"{position['batch_id']}/{position['member']}")
                if source is not None and (
                    not isinstance(source, dict)
                    or type(source["through_seq"]) is not int or type(source["result_sequence"]) is not int
                    or type(source["generation"]) is not int or source["generation"] <= 0 or type(source["member"]) is not int
                    or not isinstance(source["batch_id"], str)
                    or source["batch_id"] != previous["batch_id"] or source["member"] != previous["member"]
                    or not 1 <= source["result_sequence"] <= source["through_seq"]
                    or not 1 <= source["through_seq"] <= previous["journal_tail"]
                ):
                    raise ValueError("Invalid source link")
            except (KeyError, TypeError, ValueError):
                raise HostConnectionError("The host returned a different swarm lineage")
            previous = position
        if (
            positions[0].get("batch_id") != batch or positions[0].get("member") != ordinal
            or not isinstance(report.get("head"), str)
            or f"{positions[-1]['batch_id']}/{positions[-1]['member']}" != report["head"]
        ):
            raise HostConnectionError("The host returned a different swarm lineage")
        return report

    async def read_swarm_tool_receipt(self, batch_id: str, turn_id: str, sequence: int, *, output=False, offset=0,
                                      limit=None, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Read one tool result in an admitted worker stream of this batch."""
        batch, turn = UUID(batch_id).hex, UUID(turn_id).hex
        report = await self._read_tool_receipt(
            "swarm.receipt", {"batch_id": batch, "turn_id": turn, "seq": sequence},
            {"turn_id": turn, "receipt": sequence}, sequence, output=output, offset=offset, limit=limit, expected=expected,
        )
        worker = report.get("worker")
        if (not isinstance(worker, dict) or worker.keys() != {"batch", "member", "origin", "iteration"}
                or worker["batch"] != batch or any(type(worker[key]) is not int for key in ("member", "origin", "iteration"))
                or worker["member"] < 1 or worker["origin"] < 1 or worker["iteration"] < 0):
            raise HostConnectionError("The host returned a different worker receipt")
        if "draft_check" in report:
            from wairu.sessions.swarm_draft_checks import valid_draft_check_summary

            if not valid_draft_check_summary(report["draft_check"]):
                raise HostConnectionError("Invalid draft check receipt from the host")
        if expected is not None and expected.get("draft_check") != report.get("draft_check"):
            raise HostConnectionError("The host returned a different draft check receipt")
        return report

    async def read_swarm_timeline_inbox(self, batch_id, event, receipt):
        from wairu.sessions.swarm_timeline import timeline_inbox_address

        reply = await self.call(
            "swarm.timeline.inbox", batch_id=batch_id, **timeline_inbox_address(event, receipt),
        )
        if reply.get("receipt") != receipt or not isinstance(reply.get("text"), str):
            raise HostConnectionError("The host returned a different inbox receipt")
        return reply["text"]

    read_swarm_archived_inbox = read_swarm_timeline_inbox

    async def read_swarm_diff(self, batch_id, member, generation, receipt, *, operation=None, page=1):
        from wairu.sessions.swarm_diff import SWARM_DIFF_PAGE, SWARM_DIFF_READ, decode_swarm_diff
        from wairu.sessions.swarm_view import WorkerResultRef

        ref = WorkerResultRef(UUID(batch_id).hex, member, generation, receipt)
        fields = {"operation": operation} if operation is not None else {}
        report = await self._read_view(SWARM_DIFF_READ, SWARM_DIFF_PAGE, **ref.coordinates(), page=page, **fields)
        return decode_swarm_diff(report, ref, operation=operation, page=page)

    async def read_swarm_usage(self, batch_id: str, *, member=None, generation=None, details=False, tree=False) -> dict[str, Any]:
        """Read one batch or its review tree at a consistent journal snapshot."""
        batch = UUID(batch_id).hex
        scope = {key: value for key, value in (("member", member), ("generation", generation)) if value is not None}
        if details and TURN_PROVIDER_PHASES in self.hello["capabilities"]:
            scope["include_phases"] = True
        if details and TURN_PROVIDER_CLIENT_TIMING in self.hello["capabilities"]:
            scope["include_client_timing"] = True
        if details and TURN_PROVIDER_BUDGET_ADMISSION in self.hello["capabilities"]:
            scope["include_budget_admission"] = True
        if details and TURN_PROVIDER_STREAM_DRAIN in self.hello["capabilities"]:
            scope["include_stream_drain"] = True
        if tree:
            if SWARM_TREE_USAGE_CAPABILITY not in self.hello["capabilities"]:
                raise HostConnectionError("Tree usage is unavailable on this host")
            scope["tree"] = True
        report = await self._read_view("swarm.usage", "swarm.usage.page", batch_id=batch, details=details, **scope)
        if tree:
            if (not valid_swarm_tree_usage(report, batch, details=details)
                    or not valid_swarm_tool_results(report.get("tool_results"))
                    or ("tool_proposal_rejections" in report and not valid_swarm_proposal_rejections(
                        report["tool_proposal_rejections"],
                    ))):
                raise HostConnectionError("The host returned a different swarm tree usage report")
            return report
        if (
            report.get("schema") != SWARM_USAGE or report.get("batch_id") != batch
            or report.get("member") != member or report.get("generation") != generation
            or type(report.get("through_seq")) is not int or report["through_seq"] < 1
            or not isinstance(report.get("members"), list)
            or (not isinstance(report.get("attempts"), list) if details else "attempts" in report)
            or ("tool_results" in report and not valid_swarm_tool_results(report["tool_results"]))
            or ("tool_proposal_rejections" in report and not valid_swarm_proposal_rejections(
                report["tool_proposal_rejections"],
            ))
            or ("provider_requests" in report and (
                not details or not valid_swarm_provider_requests(
                    report["provider_requests"], member, generation, report["through_seq"],
                )
            ))
        ):
            raise HostConnectionError("The host returned a different swarm usage report")
        return report

    async def list_swarm_reads(self, batch_id: str, member: int, *, before: int | None = None) -> dict[str, Any]:
        return await self.call("swarm.reads", batch_id=batch_id, member=member,
                               **({"before": before} if before is not None else {}))

    async def read_swarm_evidence(self, batch_id: str, member: int, read_id: str) -> dict[str, Any]:
        return await self.call("swarm.read.evidence", batch_id=batch_id, member=member, read_id=read_id)

    async def swarm_board_view(self, view: str, **scope) -> dict[str, Any]:
        if view not in {"view", "history", "timeline", "evidence", "proposals", "proposal"}:
            raise ValueError("Unknown task board view")
        return await self._read_view(f"swarm.board.{view}", "swarm.board.page", **scope)

    async def workflow_catalog(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """List workflows without opening their plans or inputs."""
        reply = await self.call("workflow.list", limit=limit)
        rows = reply.get("streams")
        if (
            not isinstance(rows, list) or len(rows) > limit
            or not all(isinstance(row, dict) and isinstance(row.get("id"), str) and _HANDLE.fullmatch(row["id"])
                       and isinstance(row.get("ritual"), str) and isinstance(row.get("created"), str)
                       and type(row.get("tail")) is int and row["tail"] >= 1 for row in rows)
            or len({row["id"] for row in rows}) != len(rows)
        ):
            raise HostConnectionError("Invalid workflow catalog")
        return rows

    async def workflow_view(self, run_id: str) -> dict[str, Any]:
        """Read the committed graph and current admitted child progress."""
        run = UUID(run_id).hex
        report = await self._read_view("workflow.view", "workflow.view.page", run_id=run)
        plan, records = report.get("plan"), report.get("steps")
        if (
            report.get("schema") != "wairu.workflow.view.v1" or report.get("id") != run
            or type(report.get("through_seq")) is not int or report["through_seq"] < 1
            or report.get("state") not in ("ready", "awaiting_approval", "completed", "partial", "failed", "cancelled")
            or not isinstance(plan, dict) or not isinstance(plan.get("ritual"), str)
            or not isinstance(specs := plan.get("steps"), list) or not isinstance(records, dict)
            or not all(
                isinstance(spec, dict) and isinstance(sid := spec.get("id"), str)
                and isinstance(spec.get("tool"), str) and isinstance(spec.get("needs"), list)
                and all(isinstance(dependency, str) and dependency in records for dependency in spec["needs"])
                and isinstance(records.get(sid), dict) and records[sid].get("state") in (
                    "pending", "awaiting_approval", "approved", "running", "succeeded", "failed",
                    "unconfirmed", "denied", "skipped",
                )
                for spec in specs
            )
            or len(specs) != len(records) or {spec["id"] for spec in specs} != set(records)
        ):
            raise HostConnectionError("Invalid workflow graph or cursor")
        return report

    async def workflow_approval(self, run_id, step, approval, *, review=False):
        scope = self._approval_scope(run_id, step, approval)
        if review:
            result = await self._read_view("workflow.approval.read", "workflow.view.page", **scope)
        else:
            result = await self.call("workflow.approval.status", **scope)
        self._check_workflow_approval(result, scope)
        if review and result["state"] == "pending":
            expected = {key: result.get(key) for key in ("call_id", "tool", "request")}
            if (
                not isinstance(expected["request"], dict) or not isinstance(expected["tool"], str)
                or not isinstance(expected["call_id"], str) or not _HANDLE.fullmatch(expected["call_id"])
                or contract_digest(expected) != approval
            ):
                raise HostConnectionError("The workflow offer differs from the reviewed digest")
        return result

    async def decide_workflow(self, run_id, step, approval, *, approved: bool):
        scope = self._approval_scope(run_id, step, approval)
        result = await self.call("workflow.approval.decide", **scope, approved=approved)
        self._check_workflow_approval(result, scope)
        if result["state"] != ("approved" if approved else "denied"):
            raise HostConnectionError("Workflow decision does not match the request")
        return result

    @staticmethod
    def _approval_scope(run_id, step, approval):
        return {"run_id": UUID(run_id).hex, "step": step, "approval": approval}

    @staticmethod
    def _check_workflow_approval(receipt, scope):
        state, tail, sequence = receipt.get("state"), receipt.get("through_seq"), receipt.get("decision_seq")
        if (
            any(receipt.get(key) != value for key, value in scope.items())
            or type(tail) is not int or tail < 1
            or state not in ("approved", "denied", "pending", "expired", "withdrawn")
            or (state in ("approved", "denied") and (type(sequence) is not int or not 1 < sequence <= tail))
        ):
            raise HostConnectionError("Invalid workflow approval receipt")

    async def workflow_timeline(self, run_id, step, child_id):
        scope = {"run_id": UUID(run_id).hex, "step": step, "child_id": UUID(child_id).hex}
        result = await self._read_view("workflow.timeline", "workflow.view.page", **scope)
        report = result.get("report")
        if any(result.get(key) != value for key, value in scope.items()) or not isinstance(report, dict):
            raise HostConnectionError("Invalid workflow child timeline")
        if result.get("kind") == "review":
            parent = report.get("parent") or {}
            matched = (
                report.get("batch_id") == scope["child_id"] and isinstance(parent, dict)
                and (parent.get("kind"), parent.get("run_id"), parent.get("step")) == ("workflow", scope["run_id"], step)
            )
        else:
            parent = report.get("workflow") or {}
            matched = (
                result.get("kind") == "council" and report.get("council_id") == scope["child_id"]
                and isinstance(parent, dict) and (parent.get("run"), parent.get("step")) == (scope["run_id"], step)
            )
        if not matched:
            raise HostConnectionError("The timeline belongs to another workflow step")
        return result

    async def _read_view(self, method, page_method, **scope):
        async with self._view_lock:
            page = await self.call(method, **scope)
            return await self._read_view_pages(page, page_method)

    async def _read_view_pages(self, page, page_method):
        snapshot, size = page.get("snapshot_id"), page.get("size")
        if not isinstance(snapshot, str) or type(size) is not int or not 0 < size <= MAX_VIEW_BYTES:
            raise HostConnectionError("Invalid snapshot envelope")
        data = bytearray()
        while True:
            try:
                chunk = b64decode(page["data"], validate=True)
                after = len(data) + len(chunk)
                next_offset = page["next_offset"]
                if (
                    page["snapshot_id"] != snapshot or page["size"] != size or page["offset"] != len(data)
                    or len(chunk) != min(VIEW_CHUNK, size - len(data))
                    or next_offset != (after if after < size else None)
                ):
                    raise ValueError("Invalid snapshot page")
                data.extend(chunk)
            except (KeyError, TypeError, ValueError) as exc:
                raise HostConnectionError("Invalid snapshot page") from exc
            if next_offset is None:
                break
            page = await self.call(page_method, snapshot_id=snapshot, offset=after)
        try:
            view = json.loads(data.decode("utf-8"))
            if not isinstance(view, dict):
                raise ValueError("Expected a view object")
        except (ValueError, RecursionError) as exc:
            raise HostConnectionError("Invalid snapshot contents") from exc
        return view


@asynccontextmanager
async def connect_host(
    workspace: str | Path, *, read_only: bool = False, request_timeout: float = 10.0,
    command: Sequence[str] = ("wairu", "host"), env: Mapping[str, str] | None = None,
) -> AsyncIterator[HostClient]:
    """Launch a host under the local user's authority in an exact workspace."""
    process = await asyncio.create_subprocess_exec(
        *command, *(("--read-only",) if read_only else ()), cwd=workspace, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=MAX_FRAME,
    )
    client = HostClient(process.stdout, process.stdin, request_timeout)
    try:
        await client.negotiate()
        yield client
    finally:
        client._usable = False
        try:
            await asyncio.wait_for(process.communicate(), timeout=2)
        except TimeoutError:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()


@asynccontextmanager
async def attach_host(
    socket_path: str | Path, *, workspace: str | Path | None = None, request_timeout: float = 10.0,
) -> AsyncIterator[HostClient]:
    """Attach to a running Unix socket host and optionally verify its workspace."""
    from wairu.host.local_socket import is_owner, local_socket_path, require_peer_credentials

    require_peer_credentials()
    address = str(socket_path)
    transport = nullcontext(address) if address.startswith("\0") else local_socket_path(Path(address))
    try:
        # Keep connect in the caller's task so cancellation reaches a closing view.
        async with asyncio.timeout(request_timeout):
            with transport as endpoint:
                reader, writer = await asyncio.open_unix_connection(endpoint, limit=MAX_FRAME)
    except ValueError as exc:
        raise HostConnectionError(str(exc)) from exc
    client = HostClient(reader, writer, request_timeout)
    try:
        if not is_owner(writer.get_extra_info("socket")):
            raise HostConnectionError("The local host socket belongs to a different OS user")
        await client.negotiate()
        if workspace is not None:
            expected = await asyncio.to_thread(Path(workspace).resolve)
            if client.hello.get("workspace") != str(expected):
                raise HostConnectionError("The host is bound to a different workspace")
        yield client
    finally:
        client._usable = False
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()
