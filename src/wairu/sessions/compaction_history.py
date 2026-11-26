"""Inspect and restore committed handoffs for one saved conversation."""

import asyncio
import json

from wairu.sessions.coding_handoff import (
    CATEGORY,
    KIND,
    POLICY,
    _handoff,
    _local_review_state,
    handoff_stream,
    storage_binding,
    supports_handoff,
)
from wairu.sessions.journal import (
    JournalConflict,
    JournalWriter,
    UninitializedJournal,
    contract_digest,
)

_PAGE = 12


def _cuts(db, workspace, parent, session_id, *, sequence=None, before=None, limit=1):
    rows = db.execute("""
        SELECT e.seq, e.at, e.command, e.body FROM streams s JOIN events e ON s.id=e.stream
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
              AND (? IS NULL OR e.seq=?) AND (? IS NULL OR e.seq<?)
        ORDER BY e.seq DESC LIMIT ?
    """, (handoff_stream(workspace, parent, session_id), workspace, parent, CATEGORY, KIND,
          sequence, sequence, before, before, limit))
    cuts = []
    for row in rows:
        body = json.loads(row["body"])
        digest = contract_digest(body)
        if (body.get("policy") != POLICY or body.get("source_session") != session_id
                or row["command"] != f"handoff/{digest}"):
            raise ValueError("The saved handoff receipt could not be verified")
        cuts.append({"sequence": row["seq"], "at": row["at"], "proposal": digest, "body": body})
    return cuts


def _cut_label(cut, active):
    body = cut["body"]
    summary = body.get("summary") or {}
    projection = "model summary" if summary.get("projection") == "model" else "literal extract"
    origin = "manual" if "keep_recent" in body else "context retry"
    if body.get("automatic"):
        origin = "watermark"
    if restored := body.get("restored_from"):
        origin = f"restored from #{restored['sequence']}"
    tokens = body["estimate"]
    marker = " · latest" if cut["sequence"] == active else ""
    return (f"Handoff #{cut['sequence']}{marker} · {origin} · {projection} · {cut['at']}\n"
            f"{len(body['source_ids']):,} covered · local estimate "
            f"{tokens['source_tokens']:,} → {tokens['handoff_tokens']:,} tokens")


def inspect_compactions(journal, workspace, parent, session_id, *, show=False, sequence=None, before=None):
    """Render the committed receipts from a single local journal snapshot."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            latest = _cuts(db, workspace, parent, session_id)
            active = latest[0]["sequence"] if latest else None
            if show:
                cuts = latest if sequence is None else _cuts(db, workspace, parent, session_id, sequence=sequence)
            else:
                cuts = _cuts(db, workspace, parent, session_id, before=before, limit=_PAGE + 1)
    except (FileNotFoundError, UninitializedJournal):
        active, cuts = None, []
    if not cuts:
        if show and sequence is not None:
            raise ValueError(f"No committed handoff #{sequence} in this conversation")
        return "No committed handoffs in this conversation." if active is None else "No older handoffs."
    if not show:
        lines = ["Compaction history", *(_cut_label(cut, active) for cut in cuts[:_PAGE])]
        lines.append("Use /compact show SEQUENCE to open an extract.")
        if len(cuts) > _PAGE:
            lines.append(f"Older entries · /compact history --before {cuts[_PAGE - 1]['sequence']}")
        return "\n\n".join(lines)
    cut = cuts[0]
    body = cut["body"]
    lines = [_cut_label(cut, active), f"Proposal {cut['proposal']}"]
    if turn := body.get("source_turn"):
        lines.append(f"Source turn {turn} · receipt #{body['through_seq']}")
    if previous := body.get("previous_sequence"):
        lines.append(f"Source lineage · handoff #{previous}")
    if replaced := body.get("superseded"):
        lines.append(f"Replaced handoff #{replaced['sequence']}")
    return "\n".join([*lines, "", body["text"]])


async def restore_compaction(client, journal, workspace, parent, session_id, sequence):
    """Publish a verified older extract while preserving existing turn pins."""
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.exceptions import LLMCoreError

    if not supports_handoff(client):
        raise ValueError("Restoring a handoff requires a compatible Lite session store")

    def read():
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                head, active = _local_review_state(db, workspace, parent, session_id)
                if cuts := _cuts(db, workspace, parent, session_id, sequence=sequence):
                    return head, active, cuts[0]
        except (FileNotFoundError, UninitializedJournal):
            pass
        raise ValueError(f"No committed handoff #{sequence} in this conversation")

    head, active, saved = await asyncio.to_thread(read)
    store = storage_binding(client)
    target = saved["body"]
    if target["storage"] != store or active["storage"] != store:
        raise ValueError("The saved handoff belongs to a different llmcore session store")
    try:
        resolve_history_handoff(await client.get_session(session_id), _handoff(target))
    except (LLMCoreError, ValueError) as exc:
        raise ValueError("The saved handoff source no longer matches this conversation") from exc
    source = {"sequence": sequence, "proposal": saved["proposal"]}
    if head == sequence or active.get("restored_from") == source:
        return f"Handoff #{head} already uses the selected extract."
    if storage_binding(client) != store:
        raise JournalConflict("The selected llmcore session store changed")
    prior = {"sequence": head, "proposal": contract_digest(active)}
    # The previous link still describes the provenance of the restored text.
    body = {**target, "restored_from": source, "superseded": prior}

    def check(db):
        current, current_body = _local_review_state(db, workspace, parent, session_id)
        if current != head or contract_digest(current_body) != prior["proposal"]:
            raise JournalConflict("The conversation handoff changed. Run /compact history again.")

    writer = JournalWriter(journal, workspace, parent, CATEGORY, handoff_stream(workspace, parent, session_id))
    writer.tail = head
    published = await writer.record(f"handoff/{contract_digest(body)}", KIND, body, before_insert=check)
    return f"Restored handoff #{sequence} as #{published}."
