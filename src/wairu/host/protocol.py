"""Bounded JSON lines for local companion connections."""

from __future__ import annotations

import json
import re
from typing import BinaryIO
from uuid import uuid4

MAJOR = 1
MINOR = 0
MAX_FRAME = 256 * 1024
TRANSCRIPT_WINDOW_LIMIT = 100
TRANSCRIPT_TEXT_LIMIT = 64 * 1024
MAX_VIEW_BYTES = 8 * 1024 * 1024
VIEW_CHUNK = 128 * 1024
TURN_TOOLS_TRANSPORT = "turn.tools.transport"
TURN_TOOL_PROPOSAL_ISSUES = "turn.tool_proposal_issues"
TURN_TOOL_PROPOSAL_SCHEMA_LIMITS = "turn.tool_proposal_schema_limits"
TURN_TOOL_PROPOSAL_SCHEMA_FIELDS = "turn.tool_proposal_schema_fields"
TURN_TOOL_PROPOSAL_STRING_CONSTRAINTS = "turn.tool_proposal_string_constraints"
TURN_TOOL_PROPOSAL_ENUM_CONSTRAINTS = "turn.tool_proposal_enum_constraints"
INTERACTION_DENIAL_REASON = "interaction.denial_reason"
TURN_RECEIPT_TIMING = "turn.receipt_timing"
TURN_RECEIPT_DARWIN = "turn.receipt_darwin"
TURN_RECEIPT_DARWIN_READ_OUTPUT = "turn.receipt_darwin_read_output"
TURN_PROVIDER_PHASES = "turn.provider_phases"
TURN_PROVIDER_CLIENT_TIMING = "turn.provider_client_timing"
TURN_PROVIDER_BUDGET_ADMISSION = "turn.provider_budget_admission"
TURN_PROVIDER_STREAM_DRAIN = "turn.provider_stream_drain"
TURN_CONTEXT_CHANGE = "turn.context_change"
_ID = re.compile(r"[A-Za-z0-9._:-]{1,64}")


class HostError(ValueError):
    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.error = {"code": code, "message": message, **details}


def require_fields(params, required=(), optional=()) -> None:
    if not set(required) <= params.keys() <= set(required).union(optional):
        raise HostError("invalid_params", "Missing or unexpected parameter")


def _unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def _reject_constant(value):
    raise ValueError("Non-finite JSON number")


def _request(frame: bytes):
    try:
        request = json.loads(
            frame.decode("utf-8"), object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise HostError("invalid_frame", "Expected one UTF-8 JSON object") from exc
    if not isinstance(request, dict):
        raise HostError("invalid_frame", "Expected a request object")
    return request


def _frame(response: dict) -> bytes:
    try:
        line = json.dumps(response, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"
    except (ValueError, TypeError, RecursionError):
        error = HostError("invalid_result", "Host could not encode the result")
    else:
        if len(line) <= MAX_FRAME:
            return line
        error = HostError("response_too_large", "Result exceeds the host frame limit")
    return json.dumps({"v": MAJOR, "id": response["id"], "error": error.error}).encode("ascii") + b"\n"


def invalid_length_reply() -> bytes:
    error = HostError("invalid_frame", "Frame requires a newline within the host byte limit")
    return _frame({"v": MAJOR, "id": None, "error": error.error})


class HostConnection:
    def __init__(self, service, instance: str):
        self.service = service.for_connection()
        self.instance = instance
        self.negotiated = False

    def reply(self, frame: bytes) -> bytes:
        """Handle one complete frame after the transport checks its length."""
        request_id = None
        try:
            request = _request(frame)
            candidate = request.get("id")
            if isinstance(candidate, str) and _ID.fullmatch(candidate):
                request_id = candidate
            if (
                request_id is None or request.keys() != {"v", "id", "method", "params"}
                or type(request["v"]) is not int or not isinstance(request["method"], str)
                or not isinstance(request["params"], dict)
            ):
                raise HostError("invalid_frame", "Expected v, id, method and object params")
            if request["v"] != MAJOR:
                raise HostError("unsupported_version", "Host requires protocol major version 1")
            method, params = request["method"], request["params"]
            if method == "hello":
                require_fields(params, ("min_minor", "max_minor"))
                low, high = params["min_minor"], params["max_minor"]
                if type(low) is not int or type(high) is not int or not 0 <= low <= MINOR <= high:
                    raise HostError("unsupported_version", "Host supports protocol minor version 0")
                result = {
                    "major": MAJOR, "minor": MINOR, "instance_id": self.instance,
                    "max_frame": MAX_FRAME, "capabilities": self.service.capabilities,
                    "workspace": self.service.workspace,
                    "transcript_tool_text": 1,
                    "transcript_text_integrity": 1,
                    "transcript_headless": 1,
                    "transcript_darwin": 1,
                    "browser_darwin": 1,
                    "darwin_provider_retry": 1,
                    "darwin_pause": 1,
                    "darwin_questions": 1,
                    "question_conversation_mixed": 1,
                    "transcript_mixed": 1,
                    "mixed_turn_controls": 1,
                    "mixed_turn_submissions": 1,
                    "darwin_live": 1,
                    "darwin_jobs": 1,
                    "response_schema": 1,
                }
                self.negotiated = True
            elif self.negotiated:
                result = self.service.call(method, params)
            else:
                raise HostError("hello_required", "Negotiate the protocol before calling a method")
        except HostError as exc:
            response = {"error": exc.error}
        else:
            response = {"result": result}
        return _frame({"v": MAJOR, "id": request_id, **response})


def serve_stdio(source: BinaryIO, sink: BinaryIO, service) -> None:
    """Serve one client per process over inherited pipes."""
    connection = HostConnection(service, uuid4().hex)
    while frame := source.readline(MAX_FRAME + 1):
        invalid = len(frame) > MAX_FRAME or not frame.endswith(b"\n")
        sink.write(invalid_length_reply() if invalid else connection.reply(frame))
        sink.flush()
        if invalid:
            return
