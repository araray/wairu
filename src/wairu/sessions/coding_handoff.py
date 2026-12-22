"""Owner-reviewed, preparation-only handoffs for recorded interactive turns."""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
from contextlib import suppress
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.line_reader import line_page_handoff
from wairu.sessions.coding_archive import storage_binding, verified_prefix
from wairu.sessions.coding_receipts import UnsettledTurn, _archive_binding, pending_interactive_in
from wairu.sessions.saved_text_reads import SAVED_TEXT_NOTICE
from wairu.sessions.handoff_images import (
    IMAGE_TOKEN_ESTIMATE,
    MAX_BYTES,
    MAX_IMAGES,
    image_records,
    recover_images,
    render_images,
)
from wairu.sessions.handoff_recovery import capture_footer, render_footer, require_footer_revision
from wairu.sessions.handoff_summary import (
    INPUT_BYTES,
    SYSTEM,
    TIMEOUT_SECONDS,
    WORKER_EVIDENCE,
    WORKER_SYSTEM,
    WORKTREE_PAGE_NOTICE,
    ask_for_summary,
    json_line,
    render_summary,
    resolve_summary_route,
    summary_request,
)
from wairu.sessions.journal import (
    JournalConflict,
    JournalWriter,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.swarm_scheduling import shared_model_schedule

CATEGORY = "coding-context"
KIND = "context.compacted"
REVIEW_CATEGORY = "coding-context-review"
REVIEW_READY = "context.proposed"
REVIEW_REJECTED = "context.proposal_rejected"
SUMMARY_FINISHED = "summary.finished"
POLICY = 1
DEFAULT_KEEP_RECENT = 8


WORKTREE_ARCHIVE_NOTICE = (
    "Older native exchanges remain in the saved conversation. Reopen workspace evidence "
    "with the assigned read tools and verify the current file revision."
)
_BATCH_CURSOR_ALIAS_NOTICE = (
    "same_cursor_as copies read and continuation arguments from the earlier source occurrence and range."
)


class HandoffSizeExceeded(ValueError):
    def __init__(self, *, minimum_bytes=None):
        super().__init__("The extract exceeds the handoff limit. Keep more recent messages.")
        self.minimum_bytes = minimum_bytes


@dataclass(frozen=True)
class CompactionAnchor:
    workspace: str
    parent: str
    session_id: str
    sequence: int


def capture_compaction_anchor(journal, workspace, parent, session_id):
    sequence = 0
    with suppress(FileNotFoundError, UninitializedJournal), journal.transaction() as db:
        sequence, _ = _event(db, workspace, parent, session_id)
    return CompactionAnchor(workspace, parent, session_id, sequence)


def _require_expected_handoff(sequence, expected_sequence):
    if expected_sequence is not None and sequence != expected_sequence:
        raise JournalConflict("Skipped queued compaction because the conversation was already compacted.")


def supports_handoff(client):
    methods = (getattr(client, "chat", None), getattr(client, "chat_with_usage", None))
    try:
        return all(
            "history_handoff" in inspect.signature(method).parameters
            for method in methods if method is not None
        ) and methods[0] is not None
    except (TypeError, ValueError):
        return False


def handoff_stream(workspace, parent, session_id):
    scope = json.dumps([CATEGORY, workspace, parent, session_id], ensure_ascii=False)
    return uuid5(NAMESPACE_URL, scope).hex


def _event(db, workspace, parent, session_id, *, sequence=None, proposal=None):
    stream = handoff_stream(workspace, parent, session_id)
    statement = """
        SELECT e.seq, e.body FROM streams s JOIN events e ON s.id=e.stream
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
    """
    params = [stream, workspace, parent, CATEGORY, KIND]
    if sequence is not None:
        statement += " AND e.seq=?"
        params.append(sequence)
    if proposal is not None:
        statement += " AND e.command=?"
        params.append(f"handoff/{proposal}")
    row = db.execute(statement + " ORDER BY e.seq DESC LIMIT 1", params).fetchone()
    return (row["seq"], json.loads(row["body"])) if row else (0, None)


def handoff_pin(db, workspace, parent, session_id):
    seq, body = _event(db, workspace, parent, session_id)
    return {"sequence": seq, "proposal": contract_digest(body)} if body is not None else None


def _latest_closed(db, workspace, parent):
    return db.execute(
        """SELECT s.id, s.tail FROM streams s JOIN events e ON s.id=e.stream
           WHERE s.workspace=? AND s.parent=? AND s.category='coding' AND e.kind='turn.closed'
           ORDER BY e.rowid DESC LIMIT 1""",
        (workspace, parent),
    ).fetchone()


def _review_state(db, turn, *, admission=None):
    source_session = turn.opened["llmcore_session_id"]
    if turn.stream_category == "swarm-turn":
        turn.worker.require_current(db)
        active = db.execute("SELECT tail FROM streams WHERE id=? AND category='swarm-turn'", (turn.id,)).fetchone()
        if (
            admission is not turn or active is None or active["tail"] != turn.tail
            or turn.context_pressure is not None or turn.steps or turn.inflight is not None or turn.rejections
        ):
            raise JournalConflict("The recorded worker turn changed during compaction")
        return _event(db, turn.workspace, turn.parent, source_session)
    pending = pending_interactive_in(db, turn.workspace, turn.parent, include_darwin=True)
    if admission is not None:
        active = db.execute("SELECT tail FROM streams WHERE id=?", (pending,)).fetchone()
        if (
            pending != admission.id or active is None or active["tail"] != admission.tail
            or admission.opened["llmcore_session_id"] != source_session or admission.context_pressure is not None
            or admission.steps or admission.inflight is not None or admission.rejections
        ):
            raise JournalConflict("The recorded turn changed during automatic compaction")
    elif pending:
        raise JournalConflict(f"Settle or archive the pending turn {pending} before preparing a handoff")
    archive = _archive_binding(db, turn.workspace, turn.parent, source_session)
    if archive and archive["destination_session"] != source_session:
        raise JournalConflict("The conversation was archived. Use a closed turn in the current conversation.")
    closed = _latest_closed(db, turn.workspace, turn.parent)
    if closed is None or (closed["id"], closed["tail"]) != (turn.id, turn.tail):
        raise JournalConflict("Use the latest closed turn in the recorded conversation")
    return _event(db, turn.workspace, turn.parent, source_session)


def _literal_extract(sources, byte_limit, *, head_chars=256, tail_chars=512,
                     worker_evidence=False, native_calls=False, line_evidence=False, worktree_read_pages=None,
                     worktree_read_excerpts=None, worktree_read_ranges=None, coalesce_batch_cursors=False,
                     bounded_worktree_evidence=False,
                     saved_text_refs=None, saved_command_refs=None, coalesce_worktree_history=False, prior_sources=(),
                     required_check=None, alias_repeated_user_text=False, omit_tool_roles=False,
                     archived_notes=(), exact_tool_feedback=frozenset(), required_read_excerpts=None,
                     exact_numbered_feedback=frozenset()):
    lines = [
        "Handoff from settled conversation history.",
        "Each JSON line quotes a saved message by occurrence. Some assistant and tool text is abbreviated.",
    ]
    if worker_evidence:
        lines.append(WORKER_EVIDENCE)
    if worktree_read_pages:
        lines.append(WORKTREE_PAGE_NOTICE)
    if worktree_read_excerpts:
        lines.append("numbered_excerpt gives exact saved rows near the verifier location. "
                     "Its read_again fields reopen the original range at the saved revision.")
    if any("retained_numbered_ranges" in page for page in (worktree_read_excerpts or {}).values()) or any(
        "retained_numbered_ranges" in page for pages in (worktree_read_ranges or {}).values() for page in pages
    ):
        lines.append("retained_numbered_ranges gives the exact saved rows at separate verifier locations. "
                     "Their shared read_again fields reopen the original range at the saved revision.")
    if required_read_excerpts:
        lines.append("required_read_excerpts quotes confirmed source rows from the operator's required ranges. "
                     "The revision, columns and read_receipt identify the original observation.")
    alias_user_text = alias_repeated_user_text or coalesce_worktree_history
    covered_by, user_text_sources = {}, {}
    if alias_user_text:
        for message in prior_sources:
            if message.role == "user":
                user_text_sources.setdefault(message.content, message.id)
    if coalesce_worktree_history:
        from wairu.sessions.worktree_read_context import coalesce_worktree_read_pages

        worktree_read_pages, covered_by = coalesce_worktree_read_pages(worktree_read_pages or {})
        lines.append("same_text_as quotes the exact user text of the named occurrence. "
                     "numbered_read_from points to the full page containing the returned rows.")
    elif alias_repeated_user_text:
        lines.append("same_text_as quotes the exact user text of the named occurrence.")
    if omit_tool_roles:
        lines.append("Native tool-result rows with result_for imply the tool role.")
    if saved_text_refs:
        notice = SAVED_TEXT_NOTICE
        if worker_evidence:
            notice += " Give match to find a literal in the saved lines or line to start at an absolute file line."
        lines.append(notice)
    if saved_command_refs:
        lines.append("Use read_saved_command with a saved_command selector to read an earlier shell command or result.")
    if required_check is not None:
        lines.append(
            f'The saved_command {required_check[0]} quote is the latest required check result. '
            'Use read_saved_command with part="feedback" for that ref to reopen its diagnostics before repeating the verifier.'
        )
    lines.extend(archived_notes)
    excerpts = []
    calls_in_group = {}
    remaining = byte_limit - len("\n".join(lines).encode())
    if remaining < 0:
        raise HandoffSizeExceeded()
    included_read = False
    included_ranges = False
    included_cursor_aliases = False
    earlier_cursors = {}
    for message in sources:
        content = message.content
        quote = {"source": message.id, "role": message.role}
        original = message.id
        if alias_user_text and message.role == "user":
            original = user_text_sources.setdefault(content, message.id)
        read_page = None
        range_evidence = {}
        new_cursors = {}
        if native_calls:
            calls = message.tool_calls or message.metadata.get("tool_calls")
            if message.role == "assistant":
                calls_in_group = {}
                if calls:
                    from llmcore.context.tool_feedback import response_tool_calls

                    normalized = response_tool_calls({"message": {"tool_calls": calls}})
                    if normalized:
                        quote["calls"] = [{"id": call["id"], "name": call["function"]["name"]} for call in normalized]
                        if line_evidence:
                            calls_in_group = {call["id"]: call["name"] for call in quote["calls"]}
            elif message.role == "tool" and (call_id := message.tool_call_id or message.metadata.get("tool_call_id")):
                quote["result_for"] = call_id
                native_name = calls_in_group.pop(call_id, None)
                if native_name == "read_file_lines" and message.id not in exact_numbered_feedback and (
                    bounded_worktree_evidence or len(content) > head_chars + tail_chars
                ):
                    read_page = line_page_handoff(content)
                if native_name == "read_file_ranges" and worktree_read_ranges is not None:
                    from wairu.sessions.worktree_read_context import batch_read_cursors, coalesce_batch_read_cursors

                    retained = worktree_read_ranges.get(message.id, ())
                    if retained:
                        range_evidence["numbered_ranges"] = retained
                    if cursors := batch_read_cursors(content, retained):
                        if coalesce_batch_cursors:
                            cursors, new_cursors = coalesce_batch_read_cursors(message.id, cursors, earlier_cursors)
                        range_evidence["read_ranges_again"] = cursors
            else:
                calls_in_group = {}
        if original != message.id and len(content.encode()) > len(original.encode()) + len("same_text_as") - len("text"):
            quote["same_text_as"] = original
        elif message.id in covered_by:
            quote["numbered_read_from"] = covered_by[message.id]
            quote["read_again"] = (read_page or line_page_handoff(content))["read_again"]
        elif worktree_read_pages and message.id in worktree_read_pages:
            quote["numbered_read"] = worktree_read_pages[message.id]
        elif worktree_read_excerpts and message.id in worktree_read_excerpts:
            from wairu.sessions.worktree_read_context import numbered_excerpt_fields

            quote.update(numbered_excerpt_fields(worktree_read_excerpts[message.id]))
        elif required_read_excerpts and message.id in required_read_excerpts:
            quote["required_read_excerpts"] = required_read_excerpts[message.id]
        elif range_evidence and ("numbered_ranges" in range_evidence
                                 or len(json_line(range_evidence).encode()) < len(content.encode())):
            quote.update(range_evidence)
            included_ranges = True
            earlier_cursors.update(new_cursors)
            included_cursor_aliases |= any("same_cursor_as" in cursor for cursor in quote.get("read_ranges_again", ()))
        elif read_page and len(json_line(read_page).encode()) < len(content.encode()):
            quote.update(read_page)
            included_read = True
        elif (message.id not in exact_tool_feedback and message.id not in exact_numbered_feedback
              and message.role != "user" and len(content) > head_chars + tail_chars):
            if head_chars:
                quote["head"] = content[:head_chars]
            if tail_chars:
                quote["tail"] = content[-tail_chars:]
            quote["omitted_chars"] = len(content) - head_chars - tail_chars
        else:
            if message.role == "user" and len(content) > remaining:
                raise HandoffSizeExceeded()
            quote["text"] = content
        if saved_text_refs and message.id in saved_text_refs:
            quote["saved_text"] = saved_text_refs[message.id]
        if saved_command_refs and message.id in saved_command_refs:
            quote["saved_command"] = saved_command_refs[message.id]
            if required_check is not None and quote["saved_command"] == required_check[0]:
                quote["required_check"] = required_check[1]
        if omit_tool_roles and quote["role"] == "tool" and quote.get("result_for"):
            del quote["role"]
        line = json_line(quote)
        remaining -= 1 + len(line.encode())
        if remaining < 0:
            raise HandoffSizeExceeded()
        lines.append(line)
        excerpts.append(quote)
    if included_read:
        notice = (
            "read_again and next_read quote historical read_file_lines arguments. "
            "Use current tool grants and verify the expected revision before relying on the excerpts."
        )
        if remaining < 1 + len(notice.encode()):
            raise HandoffSizeExceeded()
        lines.insert(2 + worker_evidence, notice)
        remaining -= 1 + len(notice.encode())
    if included_ranges:
        notice = (
            "numbered_ranges quotes selected results of read_file_ranges by their one-based position. "
            "read_ranges_again lists other saved read_file_lines arguments and continuation cursors. "
            "Use current tool grants and verify the expected revision before relying on these observations."
        )
        if included_cursor_aliases:
            notice += "\n" + _BATCH_CURSOR_ALIAS_NOTICE
        if remaining < 1 + len(notice.encode()):
            raise HandoffSizeExceeded()
        lines.insert(2 + worker_evidence + included_read, notice)
    return "\n".join(lines), excerpts


def _bounded_literal_extract(sources, byte_limit, *, head_chars=256, tail_chars=512, **options):
    """Keep the reviewed interval and shrink optional excerpts when it is too large."""
    while True:
        try:
            return _literal_extract(sources, byte_limit, head_chars=head_chars, tail_chars=tail_chars, **options)
        except HandoffSizeExceeded:
            if not (head_chars or tail_chars):
                raise
            head_chars //= 2
            tail_chars //= 2


def _grouped_evidence_notes(options, grouped_refs):
    """Name grouped older evidence in the rendered header without quoting it."""
    notes = []
    if grouped_refs:
        notes.append(
            "Older native exchanges stay grouped in the archived history and are not quoted here; "
            "each retained shell receipt appears below as a compact saved_command reference "
            "row that read_saved_command reopens by selector."
        )
    required_check = options.get("required_check")
    if required_check is not None and required_check[0] not in grouped_refs:
        # The required check stays quoted in full: name its selector and
        # settled status in the header beside the detailed row.
        fields = ", ".join(f"{key}={value}" for key, value in sorted(required_check[1].items()))
        notes.append(
            f"The latest required check result stays quoted in full with saved_command "
            f"selector {required_check[0]} ({fields}).",
        )
    elif required_check is not None:
        fields = ", ".join(f"{key}={value}" for key, value in sorted(required_check[1].items()))
        notes.append(
            f"The latest required check result is archived with saved_command "
            f"selector {required_check[0]} ({fields}). Use read_saved_command with part=\"feedback\" "
            "for that ref to reopen its diagnostics before repeating the verifier."
        )
    return tuple(notes)


def _archive_extract(
    sources, byte_limit, *, head_chars=256, tail_chars=512, archive_notice=None,
    prioritize_worktree_reads=False, priority_sources=(), **options,
):
    """Bounded rendering for an interval no literal variant can render in full.

    Distinct user text stays exact, and complete native exchange groups are
    quoted newest-first while they still fit the handoff cap. Groups that no
    longer fit stay available in the intact archived history, which replay and
    saved links reopen by occurrence; the caller still binds the full ordered
    occurrence interval. Grouped saved shell results keep their selector and
    the latest required-check annotation rendered in the header instead of a
    hidden roster entry. Protected content alone that exceeds the cap still
    raises so the recorded skip outcome is preserved.
    """
    from llmcore.context.messages import tool_exchange_spans

    spans = [sources[first:last] for first, last in tool_exchange_spans(sources)]
    # Keep quoted groups complete: a bound at least as large as the longest
    # message disables the head/tail excerpting in the literal rendering.
    bound = max((len(message.content) for message in sources), default=0)
    # Price cursor rows with independent coordinates. If a predecessor is
    # archived, a later alias can expand to these full coordinates.
    slack = byte_limit + sum(len(message.content.encode()) for message in sources) + 512 * len(sources) + 4096
    pricing_options = {**options, "coalesce_batch_cursors": False}
    probe_text, excerpts = _literal_extract(sources, slack, head_chars=bound, tail_chars=bound, **pricing_options)
    row_bytes = {message.id: 1 + len(json_line(quote).encode()) for message, quote in zip(sources, excerpts)}
    header_bytes = len(probe_text.encode()) - sum(row_bytes.values())
    if options.get("coalesce_batch_cursors"):
        header_bytes += 1 + len(_BATCH_CURSOR_ALIAS_NOTICE.encode())
    saved_command_refs = options.get("saved_command_refs") or {}

    # Retained roster receipts whose native exchange no longer fits must still
    # appear as structured quote rows, because admission validates a one-to-one,
    # ordered correspondence between the roster and the rendered rows. Each
    # omitted entry gets a compact pointer row carrying the original source ID,
    # the native call binding and the exact selector (plus the exact verifier
    # annotation) instead of a prose-only mention, and the serialized bytes of
    # every pointer are reserved before any optional detailed group is chosen.
    saved_text_refs = options.get("saved_text_refs") or {}
    required_check = options.get("required_check")
    pointer_rows = []
    for message in sources:
        pointer = None
        if message.id in saved_command_refs:
            call_id = message.tool_call_id or message.metadata.get("tool_call_id")
            pointer = {"source": message.id, "result_for": call_id,
                       "saved_command": saved_command_refs[message.id]}
            if required_check is not None and pointer["saved_command"] == required_check[0]:
                pointer["required_check"] = required_check[1]
        elif message.id in saved_text_refs:
            pointer = {"source": message.id, "saved_text": saved_text_refs[message.id]}
        if pointer is not None:
            pointer_rows.append((message.id, pointer))
    pointer_bytes = sum(1 + len(json_line(pointer).encode()) for _, pointer in pointer_rows)

    # Protected text: the first occurrence of every distinct user instruction
    # keeps its exact serialized cost and quote before any optional exchange
    # group is considered, so repeated text stays interpretable through its
    # same_text_as alias while the rendering keeps source order.
    first_user = {}
    for message in sources:
        if message.role == "user":
            first_user.setdefault(message.content, message.id)
    reserved = set(first_user.values())
    exact_tool_feedback = set(options.get("exact_tool_feedback", ())) | set(options.get("exact_numbered_feedback", ()))
    for span in spans:
        if any(message.id in exact_tool_feedback for message in span):
            reserved.update(message.id for message in span)

    newest_first = list(reversed(spans))
    if prioritize_worktree_reads or priority_sources:
        preferred = set(priority_sources)
        if prioritize_worktree_reads:
            preferred.update(options.get("worktree_read_pages") or {})
        newest_first.sort(key=lambda span: not any(message.id in preferred for message in span))

    protected_bytes = sum(row_bytes[message.id] for message in sources if message.id in reserved)

    def fit(overhead):
        selected = set(reserved)
        remaining = byte_limit - overhead - protected_bytes
        if remaining < 0:
            raise HandoffSizeExceeded(minimum_bytes=overhead + protected_bytes)
        for span in newest_first:
            optional = sum(row_bytes[message.id] for message in span if message.id not in reserved)
            if optional <= remaining:
                remaining -= optional
                selected.update(message.id for message in span)
        return selected

    header_bytes += pointer_bytes
    prefix_notes = (archive_notice,) if archive_notice else ()
    prefix_bytes = sum(1 + len(note.encode()) for note in prefix_notes)
    if byte_limit < header_bytes + protected_bytes + prefix_bytes:
        raise HandoffSizeExceeded(minimum_bytes=header_bytes + protected_bytes + prefix_bytes)
    selected, note_bytes = set(), 0
    for _ in range(8):
        candidate = fit(header_bytes + note_bytes)
        grouped = [saved_command_refs[message.id] for message in sources
                   if message.id not in candidate and message.id in saved_command_refs]
        notes = (*prefix_notes, *_grouped_evidence_notes(options, grouped))
        updated = sum(1 + len(note.encode()) for note in notes)
        if candidate == selected and updated == note_bytes:
            break
        selected, note_bytes = candidate, updated
    else:
        # Keep the notices authoritative: budget them before the oldest group.
        selected, note_bytes = fit(header_bytes), 0
        grouped = [saved_command_refs[message.id] for message in sources
                   if message.id not in selected and message.id in saved_command_refs]
        notes = (*prefix_notes, *_grouped_evidence_notes(options, grouped))
        note_bytes = sum(1 + len(note.encode()) for note in notes)
        candidate = fit(header_bytes + note_bytes)
        if all(message.id in candidate for message in sources if message.id in selected):
            selected = candidate
    if not selected:
        raise HandoffSizeExceeded()
    archived_pointers = [pointer for source, pointer in pointer_rows if source not in selected]
    archived_bytes = sum(1 + len(json_line(pointer).encode()) for pointer in archived_pointers)
    text, excerpts = _literal_extract([m for m in sources if m.id in selected], byte_limit - archived_bytes,
                                      head_chars=bound, tail_chars=bound, archived_notes=notes, **options)
    if not archived_pointers:
        return text, excerpts
    # Splice the reference rows into the rendered history in source order, so
    # the quoted rows and the archived pointers together match the retained
    # rosters one-to-one and in order.
    lines = text.split("\n")
    first_row = next(index for index, line in enumerate(lines) if line.startswith("{"))
    positions = {message.id: index for index, message in enumerate(sources)}
    merged = sorted(
        [(positions[quote["source"]], 1, line) for quote, line in zip(excerpts, lines[first_row:])]
        + [(positions[pointer["source"]], 0, json_line(pointer)) for pointer in archived_pointers],
        key=lambda item: (item[0], item[1]),
    )
    return "\n".join([*lines[:first_row], *(line for _, _, line in merged)]), [*excerpts]


def _select_sources(messages, keep_recent, *, offload_images=False, through_images=frozenset()):
    from llmcore.context.messages import tool_exchange_spans

    # Skip initial authority. Only explicitly selected self-contained images
    # can cross a media boundary. Native tool groups still enter together.
    text_roles = {"user", "assistant", "tool"}
    start = next((i for i, message in enumerate(messages) if message.role in text_roles), len(messages))
    end = start
    images, image_bytes = [], 0
    seen_images = set()
    for first, last in tool_exchange_spans(messages):
        if first < start:
            continue
        group = messages[first:last]
        if last > len(messages) - keep_recent or any(message.role not in text_roles for message in group):
            break
        try:
            refs = [entry for message in group for entry in image_records(message, enabled=offload_images)]
        except ValueError:
            break
        image_bytes += sum(entry["bytes"] for entry in refs)
        if len(images) + len(refs) > MAX_IMAGES or image_bytes > MAX_BYTES:
            break
        images.extend(refs)
        end = last
        if through_images:
            seen_images.update(entry["message_id"] for entry in refs)
            if through_images <= seen_images:
                break
    return messages[start:end], len(messages) - end, images


async def _review_source(client, turn, keep_recent, head, previous, store, *, session=None, offload_images=False):
    from llmcore.context.messages import sanitize_tool_message_pairs
    from llmcore.models import Role

    source = turn.opened["llmcore_session_id"]
    if session is None:
        session = await client.get_session(source)
    messages = session.messages
    if (
        not messages or sanitize_tool_message_pairs(messages) != messages
        or (turn.steps and (
            messages[-1].role != Role.ASSISTANT
            or messages[-1].content != turn.steps[max(turn.steps)]["text"]
        ))
    ):
        raise ValueError("The saved history does not end at the reviewed settled turn")
    # Verify the historical prefix against the receipt rather than relying on
    # a matching session ID in the configured store.
    if turn.stream_category == "swarm-turn":
        verify_worker_source(turn, session, store)
        if session.context_items or messages[-1].role != Role.ASSISTANT or messages[-1].tool_calls:
            raise ValueError("The saved worker prefix does not end at a settled response")
    else:
        verified_prefix(messages, turn.opened)
    covered, interval = await _history_cut(session, keep_recent, previous, offload_images=offload_images)
    return session, covered, {
        "policy": POLICY, "source_turn": turn.id,
        "through_seq": 1 if turn.stream_category == "swarm-turn" else turn.tail, "source_session": source,
        "storage": store, "previous": contract_digest(previous) if previous else None,
        "previous_sequence": head, **interval,
    }


async def _history_cut(session, keep_recent, previous, *, offload_images=False):
    from llmcore.context import history_handoff_digest
    from llmcore.context.history_handoff import resolve_history_handoff

    messages = session.messages
    covered, retained, images = await asyncio.to_thread(
        _select_sources, messages, keep_recent, offload_images=offload_images,
    )
    if not covered:
        raise ValueError("No settled text precedes the retained history")
    ids = tuple(message.id for message in covered)
    if previous is not None:
        old = previous["source_ids"]
        if len(ids) <= len(old) or list(ids[:len(old)]) != old:
            raise ValueError("A new handoff must extend the previously reviewed cut")
        resolve_history_handoff(session, _handoff(previous))
    interval = {
        "reviewed_history": history_handoff_digest(messages),
        "source_ids": list(ids), "source_digest": history_handoff_digest(covered),
        "keep_recent": keep_recent, "retained_messages": retained,
    }
    if images:
        interval["offloaded_images"] = images
    return covered, interval


def verify_worker_source(turn, session, store):
    from llmcore.sessions import SessionInputPin

    pin = turn.opened["input_pin"]
    if (pin["store"] != store or SessionInputPin(**pin["session"]) != SessionInputPin.from_session(session.id, session)):
        raise JournalConflict("The admitted worker conversation changed during compaction")


async def _local_estimate(covered, text, *, source_tokens=None, images=0):
    from llmcore.models import Message, Role
    from llmcore.tokens import LocalMessageCounter

    counter = LocalMessageCounter()
    if source_tokens is None:
        source_tokens = await counter.count_message_tokens(covered) + images * IMAGE_TOKEN_ESTIMATE
    replacement = await counter.count_message_tokens([Message(role=Role.ASSISTANT, content=text)])
    return {"method": "local", "source_tokens": source_tokens, "handoff_tokens": replacement}


def _handoff(body):
    from llmcore.context import HistoryHandoff

    return HistoryHandoff(tuple(body["source_ids"]), body["source_digest"], body["text"])


def preview_handoff(client, journal, workspace, parent, session_id):
    """Read the latest published handoff for validation against the preview history."""
    try:
        with journal.transaction() as db:
            _, body = _event(db, workspace, parent, session_id)
    except (FileNotFoundError, UninitializedJournal):
        return None
    if body is None:
        return None
    if (
        body.get("source_session") != session_id or body.get("policy") != POLICY
        or body.get("storage") != storage_binding(client)
    ):
        raise ValueError("The saved handoff or session store changed")
    return _handoff(body)


def admitted_handoff_body(db, turn, session_id):
    pin = turn.active_handoff
    if pin is None or session_id != turn.opened["llmcore_session_id"]:
        raise ValueError("No admitted handoff for this conversation")
    parent = turn.parent or turn.opened["parent_session"]
    archive = _archive_binding(db, turn.workspace, parent, session_id)
    if archive and archive["destination_session"] != session_id:
        raise ValueError("The source conversation was archived")
    _, body = _event(db, turn.workspace, parent, session_id, sequence=pin["sequence"])
    if (body is None or body.get("source_session") != session_id or body.get("policy") != POLICY
        or contract_digest(body) != pin["proposal"]):
        raise ValueError("The saved handoff changed")
    return body


async def attached_handoff(client, turn, session_id):
    """Load the exact event admitted for this turn and verify against the current store."""
    from llmcore.exceptions import LLMCoreError

    if not supports_handoff(client):
        raise UnsettledTurn("handoff_unavailable", "The recorded handoff requires a compatible llmcore")
    from llmcore.context.history_handoff import resolve_history_handoff

    def read():
        with turn.journal.transaction() as db:
            db.execute("BEGIN")
            return admitted_handoff_body(db, turn, session_id)

    if session_id != turn.opened["llmcore_session_id"]:
        raise UnsettledTurn("handoff_changed", "The admitted handoff belongs to a different conversation")
    try:
        body = await asyncio.to_thread(read)
        if body.get("storage") != storage_binding(client):
            raise ValueError("The saved handoff or session store changed")
        prepared = _handoff(body)
        resolve_history_handoff(await client.get_session(session_id), prepared)
    except (LLMCoreError, KeyError, OSError, ValueError, sqlite3.Error) as exc:
        raise UnsettledTurn("handoff_changed", "The admitted handoff or its original source is unavailable") from exc
    return prepared


async def restore_offloaded_images(client, journal, workspace, parent, session_id, refs, *, pin=None):
    """Read only images named by a committed handoff in this exact conversation."""
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.exceptions import LLMCoreError

    def read():
        with journal.transaction() as db:
            db.execute("BEGIN")
            archive = _archive_binding(db, workspace, parent, session_id)
            if archive and archive["destination_session"] != session_id:
                raise ValueError("The source conversation was archived")
            _, body = _event(db, workspace, parent, session_id, sequence=pin["sequence"] if pin else None)
            if (
                body is None or body.get("source_session") != session_id or body.get("policy") != POLICY
                or not body.get("offloaded_images") or body.get("storage") != storage_binding(client)
                or (pin and contract_digest(body) != pin["proposal"])
            ):
                raise ValueError("The image reference is unavailable in this conversation")
            return body

    body = await asyncio.to_thread(read)
    try:
        session = await client.get_session(session_id)

        def resolve():
            source = resolve_history_handoff(session, _handoff(body))
            return recover_images(session.messages[source.start:source.end], body["offloaded_images"], refs)

        return await asyncio.to_thread(resolve)
    except LLMCoreError as exc:
        raise ValueError("The saved media source could not be verified") from exc


def _staged_review(db, turn, proposal):
    row = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON s.id=e.stream
           WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=? AND e.command=?""",
        (turn.workspace, turn.parent, REVIEW_CATEGORY, REVIEW_READY, f"review/{proposal}"),
    ).fetchone()
    return json.loads(row["body"]) if row else None


def _check_review(db, turn, review, *, admission=None):
    head, _ = _review_state(db, turn, admission=admission)
    if head != review["previous_sequence"]:
        raise JournalConflict("Stale handoff preview. Review the current conversation again.")
    require_footer_revision(db, turn, review)


async def _model_proposal(
    client, turn, session, covered, baseline, excerpts, route, budget, *, admission=None, binding=None,
    worker_evidence=False, summary_focus=None, research_footer="",
):
    from llmcore.context import history_handoff_digest
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff

    destinations = None
    if binding is None:
        target, cap, guard = resolve_summary_route(client, turn, route, budget)
    else:
        from llmcore.routing.models import Target

        from wairu.sessions.spending import BudgetLedger

        target, cap = Target.parse(binding["target"]), binding["cap"]
        guard = BudgetLedger(turn.journal, turn.workspace).bind(budget, f"handoff/{turn.id}", attempt_limit=1)
        destinations = {target.spec(): binding["destination"]}
    footer = baseline.get("recovery_footer")
    rendered_footer = render_footer(footer) + render_images(baseline.get("offloaded_images"))
    evidence = baseline["text"].removesuffix(research_footer) if research_footer else baseline["text"]
    scope_cut = baseline
    worktree_pages = [row for row in excerpts if "numbered_read" in row]
    if rendered_footer:
        # Use the original excerpts for the summary request and identity. A
        # log expiring while the host is down must not initiate another call.
        evidence, excerpts = await asyncio.to_thread(_bounded_literal_extract, covered, MAX_HANDOFF_BYTES)
        scope_cut = {key: value for key, value in baseline.items() if key != "recovery_footer"}
        scope_cut.update(text=evidence, estimate=await _local_estimate(
            covered, evidence, source_tokens=baseline["estimate"]["source_tokens"],
        ))
    elif worktree_pages:
        # The host attaches exact pages independently of the advisory summary.
        evidence, excerpts = await asyncio.to_thread(
            _bounded_literal_extract, covered, MAX_HANDOFF_BYTES, head_chars=96, tail_chars=192,
            worker_evidence=worker_evidence, native_calls=True, line_evidence=True,
        )
    system = WORKER_SYSTEM if worker_evidence else SYSTEM
    request = summary_request(target, cap, evidence, budget, system=system, focus=summary_focus)
    if admission is not None:
        request["automatic"] = True
    if destinations is not None:
        request["destinations"] = destinations
    key = contract_digest({
        "cut": contract_digest(scope_cut), "request": request,
        **({"research_footer": research_footer} if research_footer else {}),
    })
    scope = uuid5(NAMESPACE_URL, json_line([REVIEW_CATEGORY, turn.workspace, turn.parent, key])).hex
    writer = JournalWriter(turn.journal, turn.workspace, turn.parent, REVIEW_CATEGORY, scope)

    def check(db):
        _check_review(db, turn, baseline, admission=admission)

    def check_dispatch():
        with turn.journal.transaction() as db:
            db.execute("BEGIN")
            check(db)

    with writer.claim():
        with turn.journal.transaction() as db:
            db.execute("BEGIN")
            check(db)
            existing = db.execute(
                "SELECT seq, kind, body FROM events WHERE stream=? ORDER BY seq DESC LIMIT 1", (scope,),
            ).fetchone()
        if existing is not None:
            if existing["kind"] == REVIEW_READY:
                saved = json.loads(existing["body"])
                return {"proposal": contract_digest(saved), **saved}
            if existing["kind"] == REVIEW_REJECTED:
                return {"proposal": None, **json.loads(existing["body"])}
            writer.tail = existing["seq"]
            if existing["kind"] == SUMMARY_FINISHED and writer.tail == 2:
                result = json.loads(existing["body"])
            elif existing["kind"] == "summary.started" and writer.tail == 1:
                await shared_model_schedule(writer, target.instance, target.model, TIMEOUT_SECONDS, recovering=True)
                result = {"outcome": "interrupted"}
            else:
                raise ValueError("Invalid saved summary review")
        elif request["input_bytes"] > INPUT_BYTES:
            result = {"outcome": "input_limit_exceeded"}
        else:
            await writer.record("start", "summary.started", {
                "source_turn": turn.id, "source_digest": baseline["source_digest"], "request": request,
            }, before_insert=check)
            schedule = await shared_model_schedule(writer, target.instance, target.model, TIMEOUT_SECONDS)
            result = await ask_for_summary(
                client, target, cap, guard, evidence, excerpts, destinations=destinations,
                check_dispatch=check_dispatch if binding is not None or schedule is not None else None,
                system=system, schedule=schedule, focus=summary_focus,
            )
            # Keep the bounded outcome before rendering and rechecking the source.
            await writer.record("finish", SUMMARY_FINISHED, result, before_insert=check)

        candidate = baseline
        baseline_estimate = baseline["estimate"]
        original, literal = baseline_estimate["source_tokens"], baseline_estimate["handoff_tokens"]
        if result["outcome"] == "validated":
            text = render_summary(
                result["entries"], excerpts, automatic=admission is not None, worker_evidence=worker_evidence,
                worktree_pages=worktree_pages,
            ) + rendered_footer + research_footer
            if len(text.encode()) > MAX_HANDOFF_BYTES:
                result["outcome"] = "projection_limit_exceeded"
            else:
                estimate = await _local_estimate(covered, text, source_tokens=original)
                if estimate["handoff_tokens"] < min(original, literal):
                    candidate = {**baseline, "text": text, "estimate": estimate}
                else:
                    result["outcome"] = "no_additional_reduction"
            if result["outcome"] != "validated":
                result.pop("entries")
        accepted = candidate["estimate"]["handoff_tokens"] < original
        projection = None
        if accepted:
            projection = "model" if result["outcome"] == "validated" else "literal"
        body = {
            **candidate, "summary": {
                "request": request, **result, "literal_tokens": literal, "projection": projection,
            },
        }
        if accepted:
            resolve_history_handoff(session, _handoff(body))
        else:
            body.pop("text")
        if (
            baseline["storage"] != storage_binding(client)
            or baseline["reviewed_history"] != history_handoff_digest(
                (await client.get_session(baseline["source_session"])).messages
            )
        ):
            raise JournalConflict("The conversation changed during summary generation")
        if accepted:
            proposal = contract_digest(body)
            await writer.record(f"review/{proposal}", REVIEW_READY, body, before_insert=check)
            return {"proposal": proposal, **body}
        await writer.record("rejected", REVIEW_REJECTED, body, before_insert=check)
        return {"proposal": None, **body}


async def _literal_proposal(session, covered, review, *, coding_turn=None, worker_evidence=False,
                            compact_worker_reads=False, worktree_read_pages=None, coalesce_worktree_history=False,
                            worktree_read_excerpts=None, worktree_read_ranges=None, coalesce_batch_cursors=False,
                            bounded_worktree_evidence=False,
                            required_read_excerpts=None, archive_worker_history=False, handoff_byte_limit=None,
                            research_footer=""):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff

    footer = await asyncio.to_thread(capture_footer, coding_turn) if coding_turn is not None else None
    images = review.get("offloaded_images", ())
    suffix = render_footer(footer) + render_images(images)
    # Reserve space for the work snapshot from the optional assistant and
    # tool excerpts. User text keeps the same verbatim contract.
    excerpt_limits = {"head_chars": 160, "tail_chars": 256} if suffix else {}
    if compact_worker_reads:
        excerpt_limits = {"head_chars": 96, "tail_chars": 192, "native_calls": True, "line_evidence": True}
    if research_footer:
        excerpt_limits["native_calls"] = True
        suffix += research_footer
    budget = (MAX_HANDOFF_BYTES if handoff_byte_limit is None else handoff_byte_limit) - len(suffix.encode())
    try:
        literal, excerpts = await asyncio.to_thread(
            _bounded_literal_extract, covered, budget, worker_evidence=worker_evidence,
            worktree_read_pages=worktree_read_pages, coalesce_worktree_history=coalesce_worktree_history,
            worktree_read_excerpts=worktree_read_excerpts, worktree_read_ranges=worktree_read_ranges,
            coalesce_batch_cursors=coalesce_batch_cursors,
            bounded_worktree_evidence=bounded_worktree_evidence,
            required_read_excerpts=required_read_excerpts, **excerpt_limits,
        )
    except HandoffSizeExceeded:
        if not archive_worker_history:
            raise
        protected = (
            frozenset(required_read_excerpts or ()) | frozenset(worktree_read_excerpts or ())
            | frozenset(worktree_read_ranges or ())
        )
        if bounded_worktree_evidence and handoff_byte_limit is not None:
            protected |= frozenset(worktree_read_pages or ())
        # Render each retained worktree page independently so it cannot refer
        # to a page whose native group was archived.
        try:
            literal, excerpts = await asyncio.to_thread(
                _archive_extract, covered, budget, worker_evidence=worker_evidence,
                worktree_read_pages={source: page for source, page in (worktree_read_pages or {}).items()
                                     if source not in (required_read_excerpts or {})},
                worktree_read_excerpts=worktree_read_excerpts, worktree_read_ranges=worktree_read_ranges,
                coalesce_batch_cursors=coalesce_batch_cursors,
                bounded_worktree_evidence=bounded_worktree_evidence,
                alias_repeated_user_text=coalesce_worktree_history,
                required_read_excerpts=required_read_excerpts,
                exact_tool_feedback=protected,
                archive_notice=WORKTREE_ARCHIVE_NOTICE,
                prioritize_worktree_reads=handoff_byte_limit is not None,
                **excerpt_limits,
            )
        except HandoffSizeExceeded as exc:
            if exc.minimum_bytes is None or not suffix:
                raise
            raise HandoffSizeExceeded(minimum_bytes=exc.minimum_bytes + len(suffix.encode())) from exc
    literal += suffix
    estimate = await _local_estimate(covered, literal, images=len(images))
    body = {**review, "text": literal, "estimate": estimate}
    if footer is not None:
        body["recovery_footer"] = footer
    resolve_history_handoff(session, _handoff(body))
    return body, excerpts


async def _review(client, turn, keep_recent, commit, summary_route, budget, *,
                  offload_images=False, expected_sequence=None, summary_focus=None):
    from llmcore.context.history_handoff import resolve_history_handoff

    if not supports_handoff(client):
        raise ValueError("Update llmcore to a build that accepts a verified history handoff")
    if summary_focus is not None and (not summary_route or commit):
        raise ValueError("Use a summary focus when drafting a model handoff")
    journal, workspace, parent = turn.journal, turn.workspace, turn.parent
    session_id = turn.opened["llmcore_session_id"]
    store = storage_binding(client)
    staged = None
    with journal.transaction() as db:
        db.execute("BEGIN")
        if commit:
            if expected_sequence is None:
                seq, existing = _event(db, workspace, parent, session_id, proposal=commit)
                if existing is not None and existing["source_turn"] == turn.id and existing["keep_recent"] == keep_recent:
                    if existing["storage"] != store:
                        raise JournalConflict("The reviewed llmcore session store changed")
                    return {"sequence": seq, "proposal": commit, **existing}
            staged = _staged_review(db, turn, commit)
        head, previous = _review_state(db, turn)
        _require_expected_handoff(head, expected_sequence)
    if previous is not None and previous["storage"] != store:
        raise JournalConflict("The previous handoff belongs to a different llmcore session store")
    session, covered, review = await _review_source(
        client, turn, keep_recent, head, previous, store,
        offload_images=offload_images or bool(staged and staged.get("offloaded_images")),
    )
    if staged is not None:
        if any(staged.get(key) != value for key, value in review.items()):
            raise JournalConflict("Stale handoff preview. Review the current conversation again.")
        resolve_history_handoff(session, _handoff(staged))
        body = staged
    else:
        body, excerpts = await _literal_proposal(session, covered, review, coding_turn=turn)
        if summary_route:
            return await _model_proposal(
                client, turn, session, covered, body, excerpts, summary_route, budget, summary_focus=summary_focus,
            )
        estimate = body["estimate"]
        if estimate["handoff_tokens"] >= estimate["source_tokens"]:
            raise ValueError("This handoff would not reduce the local token estimate")
    proposal = contract_digest(body)
    if not commit:
        return {"proposal": proposal, **body}
    if commit != proposal:
        raise JournalConflict("Stale handoff preview. Review the current conversation again.")
    if store != storage_binding(client):
        raise JournalConflict("The reviewed llmcore session store changed")

    def check(db):
        _check_review(db, turn, body)

    writer = JournalWriter(journal, workspace, parent, CATEGORY, handoff_stream(workspace, parent, session_id))
    writer.tail = head
    await writer.record(f"handoff/{proposal}", KIND, body, before_insert=check)
    return {"sequence": writer.tail, "proposal": proposal, **body}


def _validate_closed(turn):
    if (
        not turn.interactive or turn.parent != turn.opened["parent_session"]
        or not turn.closed or turn.archived or turn.inflight is not None
        or turn.closed.get("session_id") != turn.opened["llmcore_session_id"]
    ):
        raise ValueError("Select a closed recorded interactive turn in the named parent session")


def _local_review_state(db, workspace, parent, session_id):
    if pending := pending_interactive_in(db, workspace, parent, include_darwin=True):
        raise JournalConflict(f"Settle or archive the pending turn {pending} before preparing a handoff")
    archive = _archive_binding(db, workspace, parent, session_id)
    if archive and archive["destination_session"] != session_id:
        raise JournalConflict("Reopen the archived continuation before preparing a handoff")
    return _event(db, workspace, parent, session_id)


async def _review_local(client, journal, workspace, parent, session_id, keep_recent, commit, *,
                        offload_images, expected_sequence=None):
    from llmcore.context.messages import sanitize_tool_message_pairs
    from llmcore.exceptions import SessionNotFoundError

    store = storage_binding(client)
    head, previous = 0, None
    with suppress(FileNotFoundError, UninitializedJournal), journal.transaction() as db:
        db.execute("BEGIN")
        head, previous = _local_review_state(db, workspace, parent, session_id)
        if commit and expected_sequence is None:
            seq, existing = _event(db, workspace, parent, session_id, proposal=commit)
            if (existing is not None and existing.get("source_turn") is None
                    and existing["keep_recent"] == keep_recent):
                if store != existing["storage"]:
                    raise JournalConflict("The reviewed llmcore session store changed")
                return {"sequence": seq, "proposal": commit, **existing}
    _require_expected_handoff(head, expected_sequence)
    if previous and previous["storage"] != store:
        raise JournalConflict("The previous handoff belongs to a different llmcore session store")
    try:
        session = await client.get_session(session_id)
    except SessionNotFoundError:
        raise ValueError("There is no saved conversation to compact") from None
    messages = session.messages
    if not messages or messages[-1].role != "assistant" or messages[-1].tool_calls:
        raise ValueError("The saved conversation must end at a settled assistant reply")
    if sanitize_tool_message_pairs(messages) != messages:
        raise ValueError("The saved conversation contains an incomplete native tool exchange")
    covered, interval = await _history_cut(session, keep_recent, previous, offload_images=offload_images)
    body, _ = await _literal_proposal(session, covered, {
        "policy": POLICY, "source_turn": None, "source_session": session_id, "storage": store,
        "previous": contract_digest(previous) if previous else None, "previous_sequence": head, **interval,
    })
    if previous:
        extension = await _local_estimate(covered[len(previous["source_ids"]):], previous["text"])
        body["estimate"]["source_tokens"] = extension["source_tokens"] + extension["handoff_tokens"]
    if body["estimate"]["handoff_tokens"] >= body["estimate"]["source_tokens"]:
        raise ValueError("This handoff would not reduce the local token estimate")
    proposal = contract_digest(body)
    if not commit:
        return {"proposal": proposal, **body}
    if commit != proposal or storage_binding(client) != store:
        raise JournalConflict("Stale handoff preview. Review the current conversation again.")

    def check(db):
        current, _ = _local_review_state(db, workspace, parent, session_id)
        if current != head:
            raise JournalConflict("Stale handoff preview. Review the current conversation again.")

    writer = JournalWriter(journal, workspace, parent, CATEGORY, handoff_stream(workspace, parent, session_id))
    writer.tail = head
    await writer.record(f"handoff/{proposal}", KIND, body, before_insert=check)
    return {"sequence": writer.tail, "proposal": proposal, **body}


async def review_live_handoff(client, journal, workspace, parent, session_id, keep_recent, commit, *,
                             recorded, summary_route=None, budget=None, offload_images=False, anchor=None,
                             summary_focus=None):
    """Review or publish from the existing Lite client and exact active conversation."""
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_receipts import CodingReceipts

    def latest():
        with suppress(FileNotFoundError, UninitializedJournal), journal.transaction() as db:
            db.execute("BEGIN")
            _local_review_state(db, workspace, parent, session_id)
            if row := _latest_closed(db, workspace, parent):
                return row["id"]
        return None

    if not supports_handoff(client):
        raise ValueError("Update llmcore to a build that accepts a verified history handoff")
    if anchor is not None and (workspace, parent, session_id) != (anchor.workspace, anchor.parent, anchor.session_id):
        raise JournalConflict("Skipped queued compaction because the active conversation changed.")
    expected = anchor.sequence if anchor is not None else None
    try:
        if recorded:
            ident = await asyncio.to_thread(latest)
            if not ident:
                raise ValueError("Complete a recorded Lite turn before compacting this conversation")
            turn = CodingReceipts(journal, workspace, ident, parent=parent)
            await asyncio.to_thread(turn.load)
            _validate_closed(turn)
            if turn.opened["llmcore_session_id"] != session_id:
                raise ValueError("Complete a recorded turn in the current conversation before compacting it")
            return await _review(
                client, turn, keep_recent, commit, summary_route, budget, offload_images=offload_images,
                expected_sequence=expected, summary_focus=summary_focus,
            )
        if summary_route is not None or summary_focus is not None:
            raise ValueError("Model summaries require recorded Lite turns. Use /compact for a local extract.")
        return await _review_local(
            client, journal, workspace, parent, session_id, keep_recent, commit, offload_images=offload_images,
            expected_sequence=expected,
        )
    except LLMCoreError as exc:
        raise ValueError("Could not verify the handoff in the configured llmcore store") from exc


async def review_handoff(turn, keep_recent, commit, config_path, *, summary_route=None, budget=None,
                         offload_images=False, summary_focus=None):
    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError

    from wairu.credentials import llmcore_credential_options

    await asyncio.to_thread(turn.load)
    _validate_closed(turn)
    try:
        client = await LLMCore.create(
            config_file_path=str(config_path) if config_path else None,
            **llmcore_credential_options(LLMCore.create),
            config_overrides={
                f"llmcore.default_{key}": turn.opened[key]
                for key in ("provider", "model") if turn.opened.get(key)
            } or None,
        )
        try:
            return await _review(
                client, turn, keep_recent, commit, summary_route, budget, offload_images=offload_images,
                summary_focus=summary_focus,
            )
        finally:
            await client.close()
    except LLMCoreError as exc:
        raise ValueError("Could not verify the handoff in the configured llmcore store") from exc
