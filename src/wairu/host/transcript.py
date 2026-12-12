"""Bounded presentation of committed coding receipts for companion clients."""

import json
from base64 import b64encode
from hashlib import sha256

from wairu.host.protocol import MAX_FRAME, HostError
from wairu.sessions.coding_receipts import pending_interactive_in
from wairu.sessions.conversation_index import (
    INTERACTIVE_DARWIN_RECORDING,
    conversation_parent,
    conversation_positions,
    conversation_tail,
    pending_interactive_darwin_in,
)
from wairu.sessions.darwin_recording import DARWIN_RECORDING
from wairu.sessions.response_schema import response_failure_text
from wairu.sessions.tool_outcomes import (
    TOOL_STOP_DIAGNOSTICS,
    shell_detached,
    shell_exit_details,
    tool_error_summary,
    tool_outcome_ok,
)
from wairu.sessions.transcript_tool_text import (
    TOOL_TEXT_ATTEMPT,
    TOOL_TEXT_EVENT,
    TOOL_TEXT_KIND,
    visible_tool_text,
)
from wairu.sessions.turn_cancellation import cancel_target
from wairu.sessions.turn_pausing import pause_target
from wairu.sessions.turn_steering import attached_steering_at, delivered_steering
from wairu.spec_verification import spec_completion_summary

_PREVIEW_LIMIT = 8 * 1024
_PAGE_BUDGET = MAX_FRAME - 4096

_TURN_STATES = {
    "turn.cancelled": "archiving", "archive.requested": "archiving", "turn.archived": "archived",
    "turn.closed": "closed",
}
_HEADLESS_STATES = {"turn.paused": "paused", "turn.resumed": "open", "turn.cancelled": "cancelled"}
_DARWIN_CATEGORIES = (DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING)
_DARWIN_KIND = """CASE e.kind WHEN 'darwin.opened' THEN 'turn.opened'
                            WHEN 'darwin.completed' THEN 'turn.closed'
                            WHEN 'darwin.abandoned' THEN 'turn.archived'
                            ELSE 'darwin.private' END"""
_DIRECT_EVENTS = f"""
    SELECT e.stream, e.seq, e.at, e.body,
           CASE WHEN s.category IN (?,?) THEN {_DARWIN_KIND} ELSE e.kind END AS kind
    FROM events e JOIN streams s ON s.id=e.stream
"""
_TEXT_COLUMN = f"""
    CASE WHEN kind='turn.opened' THEN
        COALESCE(json_extract(body,'$.display_prompt'), json_extract(body,'$.prompt'))
        WHEN kind='turn.closed' THEN json_extract(body,'$.response')
        WHEN {TOOL_TEXT_EVENT} THEN json_extract(body,'$.text') END
"""
_RECORD_COLUMNS = f"""
    seq, at, kind, {_TEXT_COLUMN} AS text,
    CASE WHEN kind='turn.closed' THEN json_extract(body,'$.response_validation') END AS response_validation,
    CASE WHEN kind='turn.closed' THEN json_extract(body,'$.required_check') END AS required_check,
    CASE WHEN kind='turn.closed' AND json_type(body,'$.spec_verification')='object'
         THEN json_extract(body,'$.spec_verification') END AS spec_verification,
    CASE WHEN kind='turn.closed' THEN json_extract(body,'$.tool_stop') END AS tool_stop,
    CASE WHEN kind='turn.closed' THEN json_extract(body,'$.local_tool_stop_at') END AS local_tool_stop_at,
    CASE WHEN kind='turn.closed' THEN json_extract(body,'$.tool_round_limit_reached') END AS tool_round_limit_reached,
    CASE WHEN kind='turn.closed' THEN json_type(body,'$.output_truncated')='true' END AS output_truncated,
    CASE WHEN kind='turn.closed' THEN json_type(body,'$.truncated_tool_stream')='true' END AS truncated_tool_stream,
    CASE WHEN kind='turn.opened' THEN json_type(body,'$.background_reply')='object' END AS background_reply,
    CASE WHEN kind IN ('approval.requested','approval.decided')
         THEN json_extract(body,'$.request_id') END AS request_id,
    CASE WHEN kind='approval.requested' THEN json_extract(body,'$.tool') END AS tool,
    CASE WHEN kind='approval.decided' THEN json_extract(body,'$.approved') END AS approved,
    CASE WHEN kind IN ('approval.requested','approval.decided','tool.result') OR ({TOOL_TEXT_EVENT})
         THEN json_extract(body,'$.step') END AS step,
    CASE WHEN {TOOL_TEXT_EVENT} THEN ({TOOL_TEXT_ATTEMPT}) END AS attempt_seq,
    CASE WHEN kind IN ('approval.requested','approval.decided') THEN json_extract(body,'$.call_id')
         WHEN kind='tool.result' THEN json_extract(body,'$.result.call_id') END AS call_id,
    CASE WHEN kind='tool.result' THEN body END AS outcome,
    CASE WHEN kind='recovery.blocked' THEN json_extract(body,'$.state') END AS blocked
"""


def _display_text(row, validation):
    if validation and (reason := validation.get("reason")):
        return response_failure_text(reason)
    return row["text"]


def _record(row, *, include_headless=False):
    kind = row["kind"]
    record = {"seq": row["seq"], "at": row["at"], "kind": kind}
    if kind in ("turn.opened", "turn.closed"):
        validation = json.loads(row["response_validation"]) if row["response_validation"] else None
        text = _display_text(row, validation)
        raw = text.encode("utf-8") if isinstance(text, str) else b""
        record.update(
            text=raw[:_PREVIEW_LIMIT].decode("utf-8", errors="ignore"),
            text_bytes=len(raw),
        )
        if row["background_reply"]:
            record["background_reply"] = True
        if validation is not None:
            record["response_validation"] = validation
            if validation.get("status") == "valid":
                record["text_sha256"] = sha256(raw).hexdigest()
        if row["required_check"]:
            record["required_check"] = json.loads(row["required_check"])
        if row["spec_verification"] and (spec := spec_completion_summary(json.loads(row["spec_verification"]))):
            record["spec_verification"] = spec
        if row["tool_stop"] in TOOL_STOP_DIAGNOSTICS:
            record["tool_stop"] = row["tool_stop"]
        local_stop = row["local_tool_stop_at"]
        if type(local_stop) is int and 0 < local_stop < row["seq"]:
            record["local_tool_stop_at"] = local_stop
        if limit := row["tool_round_limit_reached"]:
            record["tool_round_limit_reached"] = limit
        if row["output_truncated"]:
            record["output_truncated"] = True
        if row["truncated_tool_stream"]:
            record["truncated_tool_stream"] = True
    elif kind in ("approval.requested", "approval.decided") and row["request_id"]:
        record["request_id"] = row["request_id"]
        if kind == "approval.requested":
            record["tool"] = row["tool"][:256]
        else:
            record["approved"] = bool(row["approved"])
    elif kind == "tool.result":
        receipt = json.loads(row["outcome"])
        result = receipt["result"]
        tool = result["tool_name"]
        record["tool"] = tool[:256]
        record.update(tool_error_summary(result))
        if receipt.get("executed") is True:
            record.update(shell_exit_details(tool, result))
        if receipt.get("pending") is not None:
            record["state"] = "pending"
        elif receipt.get("executed") is False:
            record["state"] = "stale target" if result.get("error_code") == "stale_target" else "skipped"
        elif shell_detached(tool, result):
            record["state"] = "detached"
        else:
            record["state"] = "succeeded" if tool_outcome_ok(tool, result) else "failed"
    elif kind == "recovery.blocked":
        if isinstance(row["blocked"], str):
            record["state"] = row["blocked"][:128]
    elif include_headless and kind in _HEADLESS_STATES:
        pass  # These transitions carry only the original sequence and time.
    elif kind == "turn.cancelled":
        # Wire v1 clients already understand a recovery block and the
        # archiving state. The native event remains visible in header replay.
        record.update(kind="recovery.blocked", state="turn_cancelled")
    elif kind not in _TURN_STATES:
        return None
    if row["step"] is not None:
        record["step"] = row["step"]
    if row["call_id"] is not None:
        record["call_id"] = row["call_id"][:512]
    return record


def direct_scope(db, workspace, turn):
    scope = db.execute(
        "SELECT parent, tail, category FROM streams WHERE workspace=? AND id=? AND category IN ('coding',?,?)",
        (workspace, turn, *_DARWIN_CATEGORIES),
    ).fetchone()
    if scope is None:
        raise HostError("not_found", "Unknown stream in this workspace")
    return scope


def read_page(db, workspace, turn, after, through, limit, *, include_tool_text=False, include_headless=False,
              darwin=False):
    """Project a contiguous journal interval inside the host's read transaction."""
    state = db.execute(
        f"SELECT kind FROM ({_DIRECT_EVENTS} WHERE e.stream=? AND e.seq<=?) "
        "WHERE (kind IN ('turn.cancelled','archive.requested','turn.archived','turn.closed') "
        "OR (? AND kind IN ('turn.paused','turn.resumed'))) ORDER BY seq DESC LIMIT 1",
        (*_DARWIN_CATEGORIES, turn, through, include_headless),
    ).fetchone()
    end = min(through, after + limit)
    rows = db.execute(
        f"SELECT {_RECORD_COLUMNS} FROM ({_DIRECT_EVENTS} WHERE e.stream=? AND e.seq>? AND e.seq<=?) e ORDER BY seq",
        (*_DARWIN_CATEGORIES, turn, after, end),
    )
    states = {**_TURN_STATES, **_HEADLESS_STATES} if include_headless else _TURN_STATES
    return {
        "turn_id": turn, "through_seq": through,
        "turn_state": states[state["kind"]] if state else "open",
        **_project(db, workspace, rows, after, end, through, turn=turn, include_tool_text=include_tool_text,
                   include_headless=include_headless, darwin=darwin),
    }


def _mixed_turn_controls(db, workspace, parent):
    if turn := pending_interactive_in(db, workspace, parent):
        engine, action, target = "lite", "cancel", cancel_target(db, workspace, turn)
    elif turn := pending_interactive_darwin_in(db, workspace, parent):
        engine, action, target = "darwin", "pause", pause_target(db, workspace, turn)
    else:
        return None
    interrupt = {"action": action, "at": target["at"], "state": target["state"]} if target["state"] != "idle" else None
    steering = attached_steering_at(db, workspace, turn)
    if interrupt is None and steering is None:
        return None
    return {"turn_id": turn, "engine": engine, "steering_at": steering, "interrupt": interrupt}


def read_conversation(db, workspace, anchor, after, through, limit, *, include_tool_text=False, include_darwin=False,
                      include_controls=False):
    """Follow a recorded parent across turns, including after an archive."""
    parent = conversation_parent(db, workspace, anchor, include_darwin=include_darwin)
    if parent is None:
        raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
    selection, scope = conversation_positions(db, workspace, parent, include_darwin=include_darwin)
    tail = conversation_tail(db, workspace, parent, include_darwin=include_darwin)
    if after > tail or (through is not None and through > tail):
        raise HostError("cursor_ahead", "Cursor is ahead of the committed conversation", through_position=tail)
    through = tail if through is None else through
    end = min(through, after + limit)
    kind, category, streams, bindings = "e.kind", "NULL", "", ()
    if include_darwin:
        kind = f"CASE WHEN e.kind IS NOT NULL AND s.category=? THEN {_DARWIN_KIND} ELSE e.kind END"
        category, streams, bindings = "s.category", "LEFT JOIN streams s ON s.id=p.stream", (INTERACTIVE_DARWIN_RECORDING,)
    rows = db.execute(
        f"""SELECT position,stream AS turn_id,category,{_RECORD_COLUMNS}
            FROM (
                SELECT p.position,p.stream,e.seq,e.at,{kind} AS kind,e.body,{category} AS category
                FROM ({selection}) p
                LEFT JOIN events e ON e.stream=p.stream AND e.seq=p.seq
                {streams}
                WHERE p.position>? AND p.position<=?
            ) e
            ORDER BY position""",
        (*bindings, *scope, after, end),
    )
    view = {
        "anchor_turn_id": anchor, "through_position": through,
        **({"include_darwin": True} if include_darwin else {}),
        **_project(db, workspace, rows, after, end, through, include_tool_text=include_tool_text),
    }
    if include_controls:
        view["controls"] = _mixed_turn_controls(db, workspace, parent) if view["next_after"] == tail else None
    return view


def window_approvals(db, workspace, turn, after, *, parent=None, include_darwin=False):
    """Recover unresolved approval headers whose request precedes the recent window."""
    if not turn or not after:
        return []
    # The journal's unique command index covers both the proposal prefix and
    # the result/decision for the same call, even when wire IDs repeat by step.
    requests = f"""
        SELECT {_RECORD_COLUMNS} FROM events e
        WHERE stream=? AND kind='approval.requested'
          AND command GLOB 'approval.requested/*'
          AND (SELECT coalesce(json_extract(opening.body,'$.parent_session'),'')<>''
                      OR json_type(opening.body,'$.headless_review')='true'
               FROM events opening WHERE opening.stream=? AND opening.seq=1)
          AND NOT EXISTS (SELECT 1 FROM events terminal WHERE terminal.stream=?
                          AND terminal.kind IN ('turn.closed','turn.cancelled','archive.requested','turn.archived'))
          AND NOT EXISTS (SELECT 1 FROM events settled WHERE settled.stream=e.stream
                          AND settled.kind IN ('approval.decided','tool.result')
                          AND settled.command IN ('approval.decided' || substr(e.command,length('approval.requested')+1),
                                                  'tool.result' || substr(e.command,length('approval.requested')+1)))
    """
    bindings = (turn, turn, turn)
    if parent is None:
        return [_record(row) for row in db.execute(
            f"SELECT * FROM ({requests}) WHERE seq<=? AND request_id IS NOT NULL ORDER BY seq", (*bindings, after),
        )]
    positions, scope = conversation_positions(db, workspace, parent, include_darwin=include_darwin)
    rows = db.execute(f"""SELECT p.position, r.* FROM ({requests}) r CROSS JOIN ({positions}) p ON p.seq=r.seq
                         WHERE p.stream=? AND p.position<=? AND r.request_id IS NOT NULL ORDER BY p.position""",
                      (*bindings, *scope, turn, after))
    return [dict(_record(row), position=row["position"], turn_id=turn) for row in rows]


def _tool_text_record(row):
    if row["attempt_seq"] is None or not (text := visible_tool_text(row["text"])):
        return None
    raw = text.encode("utf-8")
    return {"seq": row["seq"], "at": row["at"], "kind": TOOL_TEXT_KIND, "step": row["step"],
            "attempt_seq": row["attempt_seq"], "text": raw[:_PREVIEW_LIMIT].decode("utf-8", errors="ignore"),
            "text_bytes": len(raw)}


def _project(db, workspace, rows, cursor, end, through, *, turn=None, include_tool_text=False, include_headless=False,
             darwin=False):
    records, used = [], 0
    position_key = "seq" if turn is not None else "position"
    for row in rows:
        position = row[position_key]
        if position != cursor + 1 or row["kind"] is None:
            raise HostError("cursor_gone", "Committed events are missing from the requested range")
        turn_id = turn if turn is not None else row["turn_id"]
        record = _record(row, include_headless=include_headless)
        if include_tool_text and record is None:
            record = _tool_text_record(row)
        if record is not None:
            if turn is None:
                record.update(position=position, turn_id=turn_id)
            is_darwin = darwin or (turn is None and row["category"] == INTERACTIVE_DARWIN_RECORDING)
            if is_darwin:
                record["engine"] = "darwin"
            # A cancelled interactive turn remains provisional until its archive.
            if record["kind"] in {"turn.closed", "turn.archived", "turn.cancelled"}:
                if is_darwin:
                    from wairu.sessions.darwin_steering import delivered_darwin_steering

                    steering = delivered_darwin_steering(db, workspace, turn_id, before_seq=row["seq"])
                else:
                    steering = delivered_steering(db, workspace, [turn_id], before_seq=row["seq"]).get(turn_id)
                if steering:
                    record["steering"] = steering
            size = len(json.dumps(record, separators=(",", ":"))) + 1
            if used + size > _PAGE_BUDGET:
                break
            records.append(record)
            used += size
        cursor = position
    else:
        if cursor != end:
            raise HostError("cursor_gone", "Committed events are missing from the requested range")
    return {"next_after": cursor, "has_more": cursor < through, "records": records}


def text_source(db, workspace, selected, coordinate, *, conversation=False, include_darwin=False):
    """Resolve a display coordinate through the same scope as transcript replay."""
    if not conversation:
        direct_scope(db, workspace, selected)
        return selected, coordinate
    parent = conversation_parent(db, workspace, selected, include_darwin=include_darwin)
    if parent is None:
        raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
    positions, scope = conversation_positions(db, workspace, parent, include_darwin=include_darwin)
    row = db.execute(f"SELECT stream,seq FROM ({positions}) WHERE position=?", (*scope, coordinate)).fetchone()
    if row is None:
        raise HostError("not_found", "No transcript text at this conversation position")
    return row["stream"], row["seq"]


def text_bytes(db, turn, seq, *, include_tool_text=False):
    row = db.execute(
        f"SELECT {_RECORD_COLUMNS} FROM ({_DIRECT_EVENTS} WHERE e.stream=? AND e.seq=?) e WHERE "
        f"(kind IN ('turn.opened','turn.closed') OR (? AND ({TOOL_TEXT_EVENT})))",
        (*_DARWIN_CATEGORIES, turn, seq, include_tool_text),
    ).fetchone()
    if row is None:
        raise HostError("not_found", "No transcript text at this sequence")
    text = _display_text(row, json.loads(row["response_validation"]) if row["response_validation"] else None)
    if row["kind"] in ("attempt.settled", "attempt.reconciled"):
        text = visible_tool_text(text)
        if not text or row["attempt_seq"] is None:
            raise HostError("not_found", "No transcript text at this sequence")
    return text.encode("utf-8") if isinstance(text, str) else b""


def read_text(db, turn, seq, offset, limit, *, include_tool_text=False):
    raw = text_bytes(db, turn, seq, include_tool_text=include_tool_text)
    if offset > len(raw):
        raise HostError("invalid_params", "Offset exceeds transcript text length", text_bytes=len(raw))
    data = raw[offset:offset + limit]
    end = offset + len(data)
    return {
        "turn_id": turn, "seq": seq, "offset": offset, "text_bytes": len(raw),
        "text_sha256": sha256(raw).hexdigest(), "page_sha256": sha256(data).hexdigest(),
        "next_offset": end if end < len(raw) else None, "base64": b64encode(data).decode("ascii"),
    }
