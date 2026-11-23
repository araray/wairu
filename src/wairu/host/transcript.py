"""Bounded presentation of committed coding receipts for companion clients."""

import json
from base64 import b64encode

from wairu.host.protocol import MAX_FRAME, HostError
from wairu.sessions.conversation_index import (
    conversation_parent,
    conversation_positions,
    conversation_tail,
)
from wairu.sessions.tool_outcomes import (
    TOOL_REJECTED,
    TOOL_STALLED,
    shell_detached,
    tool_outcome_ok,
)
from wairu.sessions.turn_steering import delivered_steering

TEXT_RANGE_LIMIT = 64 * 1024
_PREVIEW_LIMIT = 8 * 1024
_PAGE_BUDGET = MAX_FRAME - 4096

_TURN_STATES = {
    "turn.cancelled": "archiving", "archive.requested": "archiving", "turn.archived": "archived",
    "turn.closed": "closed",
}
_TEXT_COLUMN = """
    CASE kind WHEN 'turn.opened' THEN
        COALESCE(json_extract(body,'$.display_prompt'), json_extract(body,'$.prompt'))
        WHEN 'turn.closed' THEN json_extract(body,'$.response') END
"""
_RECORD_COLUMNS = f"""
    seq, at, kind, {_TEXT_COLUMN} AS text,
    CASE WHEN kind='turn.closed' THEN json_extract(body,'$.tool_stop') END AS tool_stop,
    CASE WHEN kind='turn.opened' THEN json_type(body,'$.background_reply')='object' END AS background_reply,
    CASE WHEN kind IN ('approval.requested','approval.decided')
         THEN json_extract(body,'$.request_id') END AS request_id,
    CASE WHEN kind='approval.requested' THEN json_extract(body,'$.tool') END AS tool,
    CASE WHEN kind='approval.decided' THEN json_extract(body,'$.approved') END AS approved,
    CASE WHEN kind IN ('approval.requested','approval.decided','tool.result')
         THEN json_extract(body,'$.step') END AS step,
    CASE WHEN kind IN ('approval.requested','approval.decided') THEN json_extract(body,'$.call_id')
         WHEN kind='tool.result' THEN json_extract(body,'$.result.call_id') END AS call_id,
    CASE WHEN kind='tool.result' THEN body END AS outcome,
    CASE WHEN kind='recovery.blocked' THEN json_extract(body,'$.state') END AS blocked
"""


def _record(row):
    kind = row["kind"]
    record = {"seq": row["seq"], "at": row["at"], "kind": kind}
    if kind in ("turn.opened", "turn.closed"):
        raw = row["text"].encode("utf-8") if isinstance(row["text"], str) else b""
        record.update(
            text=raw[:_PREVIEW_LIMIT].decode("utf-8", errors="ignore"),
            text_bytes=len(raw),
        )
        if row["background_reply"]:
            record["background_reply"] = True
        if row["tool_stop"] in (TOOL_REJECTED, TOOL_STALLED):
            record["tool_stop"] = row["tool_stop"]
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
        if receipt.get("pending") is not None:
            record["state"] = "pending"
        elif receipt.get("executed") is False:
            record["state"] = "skipped"
        elif shell_detached(tool, result):
            record["state"] = "detached"
        else:
            record["state"] = "succeeded" if tool_outcome_ok(tool, result) else "failed"
    elif kind == "recovery.blocked":
        if isinstance(row["blocked"], str):
            record["state"] = row["blocked"][:128]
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


def read_page(db, workspace, turn, after, through, limit):
    """Project a contiguous journal interval inside the host's read transaction."""
    state = db.execute(
        "SELECT kind FROM events WHERE stream=? AND seq<=? "
        "AND kind IN ('turn.cancelled','archive.requested','turn.archived','turn.closed') ORDER BY seq DESC LIMIT 1",
        (turn, through),
    ).fetchone()
    end = min(through, after + limit)
    rows = db.execute(
        f"SELECT {_RECORD_COLUMNS} FROM events WHERE stream=? AND seq>? AND seq<=? ORDER BY seq",
        (turn, after, end),
    )
    return {
        "turn_id": turn, "through_seq": through,
        "turn_state": _TURN_STATES[state["kind"]] if state else "open",
        **_project(db, workspace, rows, after, end, through, turn=turn),
    }


def read_conversation(db, workspace, anchor, after, through, limit):
    """Follow a recorded parent across turns, including after an archive."""
    parent = conversation_parent(db, workspace, anchor)
    if parent is None:
        raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
    selection, scope = conversation_positions(db, workspace, parent)
    tail = conversation_tail(db, workspace, parent)
    if after > tail or (through is not None and through > tail):
        raise HostError("cursor_ahead", "Cursor is ahead of the committed conversation", through_position=tail)
    through = tail if through is None else through
    end = min(through, after + limit)
    rows = db.execute(
        f"""SELECT position,turn_id,{_RECORD_COLUMNS}
            FROM (
                SELECT p.position,p.stream AS turn_id,e.seq,e.at,e.kind,e.body
                FROM ({selection}) p
                LEFT JOIN events e ON e.stream=p.stream AND e.seq=p.seq
                WHERE p.position>? AND p.position<=?
            )
            ORDER BY position""",
        (*scope, after, end),
    )
    return {
        "anchor_turn_id": anchor, "through_position": through,
        **_project(db, workspace, rows, after, end, through),
    }


def _project(db, workspace, rows, cursor, end, through, *, turn=None):
    records, used = [], 0
    position_key = "seq" if turn is not None else "position"
    for row in rows:
        position = row[position_key]
        if position != cursor + 1 or row["kind"] is None:
            raise HostError("cursor_gone", "Committed events are missing from the requested range")
        record = _record(row)
        if record is not None:
            turn_id = turn if turn is not None else row["turn_id"]
            if turn is None:
                record.update(position=position, turn_id=turn_id)
            if record["kind"] == "turn.closed":
                if steering := delivered_steering(db, workspace, [turn_id]).get(turn_id):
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


def read_text(db, turn, seq, offset, limit):
    row = db.execute(
        f"SELECT {_TEXT_COLUMN} AS text FROM events WHERE stream=? AND seq=? "
        "AND kind IN ('turn.opened','turn.closed')", (turn, seq),
    ).fetchone()
    if row is None:
        raise HostError("not_found", "No transcript text at this sequence")
    raw = row["text"].encode("utf-8") if isinstance(row["text"], str) else b""
    if offset > len(raw):
        raise HostError("invalid_params", "Offset exceeds transcript text length", text_bytes=len(raw))
    data = raw[offset:offset + limit]
    end = offset + len(data)
    return {
        "turn_id": turn, "seq": seq, "offset": offset, "text_bytes": len(raw),
        "next_offset": end if end < len(raw) else None, "base64": b64encode(data).decode("ascii"),
    }
