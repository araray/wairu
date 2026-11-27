"""Inspect and restore committed handoffs for one saved conversation."""

import asyncio
import json
from collections import Counter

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


async def audit_compactions(client, journal, workspace, parent, session_id, *, sequence=None, against=None,
                            start=1, limit=_PAGE, show_text=False):
    """Join the exact saved projections to a single verified transcript snapshot."""
    from llmcore.exceptions import LLMCoreError

    if type(start) is not int or start < 1 or type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Use a positive message position and a page limit from 1 to 50")

    def read():
        with journal.transaction() as db:
            db.execute("BEGIN")
            latest = _cuts(db, workspace, parent, session_id)
            selected = latest if sequence is None else _cuts(db, workspace, parent, session_id, sequence=sequence)
            baseline = _cuts(db, workspace, parent, session_id, sequence=against) if against is not None else []
            if not selected or (against is not None and not baseline):
                raise ValueError("Choose committed handoff revisions from /compact history")
            return selected[0], baseline[0] if baseline else None, latest[0]["sequence"]

    try:
        selected, baseline, active = await asyncio.to_thread(read)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No committed handoffs in this conversation") from None
    store = storage_binding(client)
    if any(cut["body"].get("storage") != store for cut in (selected, baseline) if cut is not None):
        raise ValueError("The saved handoff belongs to a different llmcore session store")
    try:
        session = await client.get_session(session_id)
    except LLMCoreError as exc:
        raise ValueError("The original handoff transcript is unavailable") from exc
    if session.id != session_id:
        raise ValueError("The saved transcript belongs to a different conversation")
    return await asyncio.to_thread(_audit_report, session, selected, baseline, active, start, limit, show_text)


def _source_coverage(session, cut):
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.handoff_summary import json_line, summary_entries

    body = cut["body"]
    try:
        interval = resolve_history_handoff(session, _handoff(body))
    except (LLMCoreError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Handoff #{cut['sequence']} no longer matches its saved source messages") from exc
    messages = session.messages[interval.start:interval.end]
    by_id = {message.id: message for message in messages}
    coverage = {message.id: {"quote": None, "entries": [], "images": []} for message in messages}
    entries = []
    # JSON records can carry Unicode line separators inside quoted content.
    for line in body["text"].split("\n"):
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if "source" in record and not isinstance(record["source"], str):
            raise ValueError(f"Handoff #{cut['sequence']} has an invalid source identifier")
        if "role" in record and "source" in record:
            message = by_id.get(record["source"])
            if message is None or coverage[message.id]["quote"] is not None or not _matches_extract(record, message):
                raise ValueError(f"Handoff #{cut['sequence']} has an invalid source excerpt")
            coverage[message.id]["quote"] = record
        elif "citations" in record:
            entries.append(record)
        elif record.keys() == {"ref", "source", "index", "media_type"}:
            if record["source"] not in coverage:
                raise ValueError(f"Handoff #{cut['sequence']} has an image outside its source interval")
            coverage[record["source"]]["images"].append(record)

    saved_summary = body.get("summary") or {}
    if saved_summary.get("projection") == "model" or entries:
        if entries != saved_summary.get("entries"):
            raise ValueError(f"Handoff #{cut['sequence']} has inconsistent summary entries")
        sources = [{"source": message.id, "text": message.content} for message in messages]
        for entry in summary_entries(json_line({"entries": entries}), sources):
            for source in dict.fromkeys(citation["source"] for citation in entry["citations"]):
                coverage[source]["entries"].append(entry)
    return {position: coverage[message.id] for position, message in enumerate(messages, interval.start + 1)}


def _matches_extract(record, message):
    if record["role"] != message.role:
        return False
    if record.keys() == {"source", "role", "text"}:
        return record["text"] == message.content
    if record.keys() != {"source", "role", "head", "tail", "omitted_chars"} or message.role == "user":
        return False
    head, tail, omitted = (record[key] for key in ("head", "tail", "omitted_chars"))
    return (isinstance(head, str) and isinstance(tail, str) and type(omitted) is int and omitted > 0
            and len(message.content) == len(head) + len(tail) + omitted
            and message.content.startswith(head) and message.content.endswith(tail))


def _coverage_kind(source):
    if quote := source["quote"]:
        if "text" in quote:
            return "Full text" if quote["text"] else "Empty text"
        return "Excerpt"
    return "Cited by summary" if source["entries"] else "Omitted text"


def _coverage_label(source):
    if source is None:
        return "Outside cut"
    details = [_coverage_kind(source)]
    if count := len(source["entries"]):
        details.append(f"{count:,} summary {'entry' if count == 1 else 'entries'}")
    if count := len(source["images"]):
        details.append(f"{count:,} image {'reference' if count == 1 else 'references'}")
    return " · ".join(details)


def _audit_report(session, selected, baseline, active, start, limit, show_text):
    after = _source_coverage(session, selected)
    counts = Counter(_coverage_kind(source) for source in after.values())
    first, last = min(after), max(after)
    lines = ["Compaction source audit", _cut_label(selected, active),
             f"Messages #{first}–#{last} · {len(session.messages) - last:,} later saved messages outside the cut",
             " · ".join(f"{label} {count:,}" for label, count in counts.items())]
    before = _source_coverage(session, baseline) if baseline else {}
    if baseline:
        changes = [position for position in sorted(before.keys() | after.keys()) if before.get(position) != after.get(position)]
        lines.extend((f"Compared with handoff #{baseline['sequence']}",
                      f"{len(after.keys() - before.keys()):,} newly covered · {len(before.keys() - after.keys()):,} released"
                      f" · {sum(position in before and position in after for position in changes):,} representations changed"))
        if selected["body"].get("recovery_footer") != baseline["body"].get("recovery_footer"):
            lines.append("Recovery footer changed")
    else:
        changes = list(after)
    if footer := selected["body"].get("recovery_footer"):
        lines.append(f"Recovery footer · {len(footer.get('tasks', ())):,} tasks · {len(footer.get('output', ())):,} output references")
    page = [position for position in changes if position >= start][:limit + 1]
    for position in page[:limit]:
        message = session.messages[position - 1]
        prior, current = before.get(position), after.get(position)
        coverage = _coverage_label(current)
        if baseline:
            coverage = f"{_coverage_label(prior)} → {coverage}"
            if prior is not None and current is not None:
                fields = (("quote", "extract"), ("entries", "citations"), ("images", "image references"))
                coverage += " · Changed " + ", ".join(label for key, label in fields if prior[key] != current[key])
        role = getattr(message.role, "value", message.role)
        calls = message.tool_calls or (message.metadata or {}).get("tool_calls", ())
        detail = f" · {len(calls):,} original tool {'call' if len(calls) == 1 else 'calls'}" if calls else ""
        lines.append(f"Message #{position} · {role} · {coverage}{detail}")
        if show_text:
            content = message.content
            excerpt = content if len(content) <= 360 else content[:180] + " … " + content[-180:]
            escaped = json.dumps(excerpt, ensure_ascii=False)
            lines.append("  " + "".join(char if char.isprintable() else json.dumps(char)[1:-1] for char in escaped))
    if not page:
        lines.append("No source rows in this page.")
    elif len(page) > limit:
        prior = f" --against {baseline['sequence']}" if baseline else ""
        text = " --text" if show_text else ""
        lines.append(f"Continue · /compact audit {selected['sequence']}{prior} --from {page[-1]} --limit {limit}{text}")
    return "\n".join(lines)
