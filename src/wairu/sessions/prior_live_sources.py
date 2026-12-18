"""Refresh native results still present from a recorded conversation's earlier turns."""

import json
import re
from collections import Counter

from wairu.sessions.live_native_sources import LiveNativeSources
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest

MAX_PRIOR_TURNS = 32
_TURN_ID = re.compile(r"[a-f0-9]{32}")
_SOURCE_TOOLS = {"read_file", "read_file_lines", "read_file_ranges", "grep", "search_code"}


def prior_live_turn_limit(settings):
    value = (settings or {}).get("prior_live_max_turns", 6)
    if type(value) is not int or not 0 <= value <= MAX_PRIOR_TURNS:
        raise ValueError(f"wairu.compaction.prior_live_max_turns must be an integer from 0 to {MAX_PRIOR_TURNS}")
    return value


def _prior_turns(db, turn):
    return db.execute("""
        SELECT origin.id, settled.seq AS through FROM streams origin
        JOIN events admitted ON admitted.stream=origin.id AND admitted.seq=1 AND admitted.kind='turn.opened'
        JOIN events settled ON settled.stream=origin.id AND settled.kind='turn.closed'
        JOIN events current ON current.stream=? AND current.seq=1
        WHERE origin.workspace=? AND origin.parent=? AND origin.category='coding'
          AND json_extract(admitted.body,'$.parent_session')=origin.parent
          AND json_extract(admitted.body,'$.llmcore_session_id')=?
          AND settled.rowid<current.rowid
        ORDER BY settled.rowid DESC LIMIT ?
    """, (turn.id, turn.workspace, turn.opened["parent_session"], turn.opened["llmcore_session_id"],
          turn.opened["prior_live_source_turns"])).fetchall()


def prior_source_turns(turn):
    with turn.journal.transaction() as db:
        return _prior_turns(db, turn)


def refresh_prior_native_sources(turn, session, options, live, candidates):
    from llmcore.context.messages import tool_exchange_spans

    from wairu.sessions.coding_receipts import CodingReceipts

    if session.id != turn.opened["llmcore_session_id"]:
        return options, []
    keys = ("history_handoff", "active_history_handoff")
    if turn.opened.get("live_rolling_source_history") is not True:
        keys = ("history_handoff",)
    handoffs = {key: options[key] for key in keys if options.get(key)}
    excluded = {source for key in ("history_handoff", "active_history_handoff")
                if (handoff := options.get(key)) and key not in handoffs for source in handoff.source_message_ids}
    exchanges = {session.messages[start].id: session.messages[start:end]
                 for start, end in tool_exchange_spans(session.messages)
                 if end > start + 1 and any(message.id not in excluded for message in session.messages[start + 1:end])}
    if not exchanges:
        return options, []

    origins = []
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        matches = db.execute("""
            SELECT stream, json_extract(body,'$.request_id') AS request_id FROM events
            WHERE kind='attempt.settled' AND stream IN (SELECT value FROM json_each(?))
              AND request_id IN (SELECT value FROM json_each(?))
            ORDER BY seq
        """, (json.dumps([row["id"] for row in candidates]), json.dumps(list(exchanges)))).fetchall()
        counts = Counter(match["request_id"] for match in matches)
        by_turn = {}
        for match in matches:
            if counts[match["request_id"]] == 1:
                by_turn.setdefault(match["stream"], []).extend(exchanges[match["request_id"]])
        for row in candidates:
            if messages := by_turn.get(row["id"]):
                origin = CodingReceipts(turn.journal, turn.workspace, row["id"], parent=turn.opened["parent_session"])
                origin.load_in(db, through=row["through"])
                origins.append((origin, messages))

    projected, retired = dict(options), []
    for origin, messages in origins:
        source = LiveNativeSources(origin, live.checks.allowed, checks=live.checks, current_opening=turn.opened)
        if projections := source.history(messages, projected):
            projected["tool_result_projections"] = projections
        for key, base in handoffs.items():
            handoff, proof = source.handoff(messages, projected[key], base)
            if proof:
                projected[key] = handoff
        if positions := sorted({int(key) for key in (*source.retired, *source.retired_edges)}):
            retired.append({"turn_id": origin.id, "read_results": positions})
    return projected, retired


def prior_handoff_projection(base, current):
    return {
        "base_sha256": handoff_projection_digest(base, base.text),
        "projection_sha256": handoff_projection_digest(current, current.text),
    }


def valid_prior_source_retirement(rows):
    return (
        isinstance(rows, list) and 0 < len(rows) <= MAX_PRIOR_TURNS
        and all(isinstance(row, dict) and row.keys() == {"turn_id", "read_results"}
                and isinstance(row["turn_id"], str) and _TURN_ID.fullmatch(row["turn_id"])
                and isinstance(results := row["read_results"], list) and bool(results)
                and all(type(seq) is int and 0 < seq < 2**63 for seq in results) and results == sorted(set(results))
                for row in rows)
        and len({row["turn_id"] for row in rows}) == len(rows)
    )


def verify_prior_source_retirement(db, turn, rows):
    if not (turn.opened.get("prior_live_source_turns") and valid_prior_source_retirement(rows)):
        raise ValueError("Invalid prior native source observations")
    origins = {row["id"]: row["through"] for row in _prior_turns(db, turn)}
    for row in rows:
        origin, results = row["turn_id"], row["read_results"]
        if origin not in origins or max(results) >= origins[origin]:
            raise ValueError("Prior native sources must belong to a settled turn in this conversation")
        reads = db.execute("""
            SELECT body FROM events WHERE stream=? AND kind='tool.result'
            AND seq IN (SELECT value FROM json_each(?))
        """, (origin, json.dumps(results))).fetchall()
        if len(reads) != len(results) or any(not _eligible_read(json.loads(read["body"])) for read in reads):
            raise ValueError("Prior native sources must refer to executed source results")


def _eligible_read(row):
    result = row["result"]
    return row.get("executed") is True and result.get("success") is True and result.get("tool_name") in _SOURCE_TOOLS
