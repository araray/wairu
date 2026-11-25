"""Visible model text from settled streamed tool rounds."""

import json

from wairu.sessions.live_response import VisibleResponse

TOOL_TEXT_KIND = "assistant.tool_text"
TOOL_TEXT_EVENT = """
    e.kind IN ('attempt.settled','attempt.reconciled')
    AND json_extract(e.body,'$.stream_finish_reason')='tool_calls'
    AND json_array_length(e.body,'$.calls')>0
    AND json_type(e.body,'$.text')='text'
    AND json_type(e.body,'$.step')='integer'
"""
TOOL_TEXT_ATTEMPT = """
    SELECT started.seq FROM events started
    WHERE started.stream=e.stream AND started.seq<e.seq AND started.kind='attempt.started'
      AND json_extract(started.body,'$.step')=json_extract(e.body,'$.step')
      AND (e.kind='attempt.settled' OR started.seq=json_extract(e.body,'$.attempt_sequence'))
    ORDER BY started.seq DESC LIMIT 1
"""


def visible_tool_text(text):
    if not isinstance(text, str):
        return ""
    visible = VisibleResponse().feed(text)
    return visible if visible.strip() else ""


def settled_tool_texts(db, workspace, turns):
    if not turns:
        return {}
    rows = db.execute(f"""
        SELECT e.stream,e.seq,e.at,json_extract(e.body,'$.text') AS text
        FROM events e JOIN streams s ON s.id=e.stream
        WHERE s.workspace=? AND s.category='coding' AND e.stream IN (SELECT value FROM json_each(?))
          AND ({TOOL_TEXT_EVENT}) AND EXISTS ({TOOL_TEXT_ATTEMPT})
        ORDER BY e.stream,e.seq
    """, (workspace, json.dumps(turns)))
    result = {}
    for row in rows:
        if text := visible_tool_text(row["text"]):
            result.setdefault(row["stream"], []).append({"seq": row["seq"], "at": row["at"], "text": text})
    return result
