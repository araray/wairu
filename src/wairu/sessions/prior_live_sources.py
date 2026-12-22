"""Refresh native results still present from a recorded conversation's earlier turns."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from wairu.sessions.live_native_sources import (
    WORKTREE_RETRY_SOURCES,
    LiveNativeSources,
    _source_read_revisions,
)
from wairu.sessions.saved_text_reads import saved_text_root
from wairu.sessions.summary_live_sources import _revision
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest

MAX_PRIOR_TURNS = 32
WORKTREE_PRIOR_LIVE_TURNS = "worktree_prior_live_max_turns"
_TURN_ID = re.compile(r"[a-f0-9]{32}")
_SOURCE_TOOLS = {"read_file", "read_file_lines", "read_file_ranges", "grep", "search_code"}


def prior_live_turn_limit(settings, *, worktree=False):
    section = "wairu.swarm_compaction" if worktree else "wairu.compaction"
    key = WORKTREE_PRIOR_LIVE_TURNS if worktree else "prior_live_max_turns"
    value = (settings or {}).get(key, 6)
    if type(value) is not int or not 0 <= value <= MAX_PRIOR_TURNS:
        raise ValueError(f"{section}.{key} must be an integer from 0 to {MAX_PRIOR_TURNS}")
    return value


def admitted_prior_live_turn_limit(opened):
    worker = opened.get("worker") or {}
    if worker.get("worktree") and not worker.get("engine"):
        return (opened.get("compaction") or {}).get(WORKTREE_PRIOR_LIVE_TURNS, 0)
    return opened.get("prior_live_source_turns", 0)


def _prior_turns(db, turn):
    from wairu.sessions.swarm_copied_sources import copied_source_turns

    limit = admitted_prior_live_turn_limit(turn.opened)
    worker = turn.opened.get("worker")
    if worker:
        scope = """
            AND json_remove(json_extract(admitted.body,'$.worker'),'$.iteration')
                = json_remove(json_extract(current.body,'$.worker'),'$.iteration')
            AND json_extract(admitted.body,'$.worker.iteration') < json_extract(current.body,'$.worker.iteration')
        """
        parent = turn.parent
    else:
        scope = "AND json_extract(admitted.body,'$.parent_session')=origin.parent"
        parent = turn.opened["parent_session"]
    recent = db.execute(f"""
        SELECT origin.id, settled.seq AS through, json_extract(admitted.body,'$.worker.iteration') AS iteration,
               NULL AS copied_history
        FROM streams origin
        JOIN events admitted ON admitted.stream=origin.id AND admitted.seq=1 AND admitted.kind='turn.opened'
        JOIN events settled ON settled.stream=origin.id AND settled.kind='turn.closed'
        JOIN events current ON current.stream=? AND current.seq=1
        WHERE origin.workspace=? AND origin.parent=? AND origin.category=?
          AND json_extract(admitted.body,'$.llmcore_session_id')=?
          AND settled.rowid<current.rowid
          {scope}
        ORDER BY settled.rowid DESC LIMIT ?
    """, (turn.id, turn.workspace, parent, turn.stream_category, turn.opened["llmcore_session_id"],
          limit)).fetchall()
    return recent + copied_source_turns(db, turn, limit - len(recent)) if worker else recent


def prior_source_turns(turn):
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        candidates = _prior_turns(db, turn)
        if not candidates:
            return []
        # A closed turn can have question or shell receipts without any
        # workspace source to refresh. Avoid requiring its native history.
        boundaries = {row["id"]: row["through"] for row in candidates}
        sources = {row["stream"] for row in db.execute("""
            SELECT DISTINCT result.stream FROM json_each(?) source
            JOIN events result ON result.stream=source.key AND result.seq<source.value
            WHERE result.kind='tool.result'
              AND json_extract(result.body,'$.result.tool_name') IN (SELECT value FROM json_each(?))
        """, (json.dumps(boundaries), json.dumps(sorted(_SOURCE_TOOLS))))}
        return [row for row in candidates if row["id"] in sources]


def refresh_prior_native_sources(turn, session, options, live, candidates, copied, *, bounded_handoff=None):
    from llmcore.context.messages import tool_exchange_spans

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.swarm_copied_sources import copied_worker_receipts

    if session.id != turn.opened["llmcore_session_id"]:
        return options, [], {}
    keys = ("history_handoff", "active_history_handoff")
    if turn.opened.get("live_rolling_source_history") is not True:
        keys = ("history_handoff",)
    handoffs = {key: options[key] for key in keys if options.get(key)}
    excluded = {source for key in ("history_handoff", "active_history_handoff")
                if (handoff := options.get(key)) and key not in handoffs for source in handoff.source_message_ids}
    exchanges = {session.messages[start].id: session.messages[start:end]
                 for start, end in tool_exchange_spans(session.messages)
                 if end > start + 1 and any(message.id not in excluded for message in session.messages[start + 1:end])}
    requests = set(exchanges).union(*(source.keys() for source in copied.values()))
    if not requests:
        return options, [], {}

    by_session = {session.id: exchanges, **copied}
    lookup = {
        row["id"]: by_session[json.loads(row["copied_history"])["session_id"]] if row["copied_history"] else exchanges
        for row in candidates
    }
    origins = []
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        matches = db.execute("""
            SELECT stream, json_extract(body,'$.request_id') AS request_id FROM events
            WHERE kind='attempt.settled' AND stream IN (SELECT value FROM json_each(?))
              AND request_id IN (SELECT value FROM json_each(?))
            ORDER BY seq
        """, (json.dumps(list(lookup)), json.dumps(sorted(requests)))).fetchall()
        counts = Counter(match["request_id"] for match in matches)
        by_turn = {}
        for match in matches:
            if counts[match["request_id"]] == 1 and (messages := lookup[match["stream"]].get(match["request_id"])):
                by_turn.setdefault(match["stream"], []).extend(messages)
        for row in candidates:
            if messages := by_turn.get(row["id"]):
                if row["copied_history"]:
                    origin = copied_worker_receipts(turn, row)
                elif turn.stream_category == "swarm-turn":
                    origin = turn.worker.turn(row["iteration"])
                    if origin.id != row["id"]:
                        raise ValueError("Prior source turn differs from its admitted worker iteration")
                else:
                    origin = CodingReceipts(turn.journal, turn.workspace, row["id"], parent=turn.opened["parent_session"])
                origin.load_in(db, through=row["through"])
                origins.append((origin, messages))

    projected, retired, bounded_observations = dict(options), [], {}
    for origin, messages in origins:
        source = LiveNativeSources(origin, live.checks.allowed, checks=live.checks, current_opening=turn.opened,
                                   sample_sources=live.sampled is not None, sample_prior=True)
        if projections := source.history(messages, projected):
            projected["tool_result_projections"] = projections
        for key, base in handoffs.items():
            handoff, proof = source.handoff(messages, projected[key], base, preserve_retry_size=key == bounded_handoff)
            if proof:
                projected[key] = handoff
                if key == bounded_handoff:
                    bounded_observations[origin.id] = {"revisions": source.retired, "edges": source.retired_edges}
        if positions := sorted({int(key) for key in (*source.retired, *source.retired_edges)}):
            retired.append({"turn_id": origin.id, "read_results": positions})
        if source.sampled:
            for path, sample in source.sampled.items():
                live.sampled.setdefault(path, sample)
    return projected, retired, bounded_observations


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


def prior_worktree_source_samples(record):
    if not isinstance(record, dict):
        return {}
    return {path: sample for path, sample in record.items() if isinstance(sample, dict) and "source_turn_id" in sample}


def verify_prior_source_evidence(db, turn, body):
    rows = body.get("prior_live_source_retirement")
    samples = prior_worktree_source_samples(body.get(WORKTREE_RETRY_SOURCES))
    if rows is None and not samples:
        return
    if not admitted_prior_live_turn_limit(turn.opened) or (rows is not None and not valid_prior_source_retirement(rows)):
        raise ValueError("Invalid prior native source observations")
    retired = {row["turn_id"]: set(row["read_results"]) for row in rows or ()}
    claimed = {origin: set(sequences) for origin, sequences in retired.items()}
    by_origin = defaultdict(list)
    for path, source in samples.items():
        origin, sequence = source["source_turn_id"], source.get("result_sequence")
        if (not isinstance(origin, str) or not _TURN_ID.fullmatch(origin) or type(sequence) is not int or sequence <= 0
                or not _revision(source.get("source_revision"))):
            raise ValueError("Invalid prior worktree source sample")
        claimed.setdefault(origin, set()).add(sequence)
        by_origin[origin].append((path, source))
    origins = {row["id"]: row["through"] for row in _prior_turns(db, turn)}
    root = Path(saved_text_root(turn))
    for origin, results in claimed.items():
        if origin not in origins or max(results) >= origins[origin]:
            raise ValueError("Prior native sources must belong to a settled turn in the admitted conversation lineage")
        reads = {row["seq"]: json.loads(row["body"]) for row in db.execute("""
            SELECT seq,body FROM events WHERE stream=? AND kind='tool.result'
            AND seq IN (SELECT value FROM json_each(?))
        """, (origin, json.dumps(sorted(results))))}
        if reads.keys() != results or any(not _eligible_read(read) for read in reads.values()):
            raise ValueError("Prior native sources must refer to executed source results")
        for path, source in by_origin[origin]:
            sequence = source["result_sequence"]
            revisions = _source_read_revisions(reads[sequence]["result"], source.get("tool"), path, root)
            if (source.get("source_revision") not in revisions
                    or (source.get("revision") != source["source_revision"] and sequence not in retired.get(origin, ()))):
                raise ValueError("The prior worktree source sample differs from its recorded read or projection")


def _eligible_read(row):
    result = row["result"]
    return row.get("executed") is True and result.get("success") is True and result.get("tool_name") in _SOURCE_TOOLS
