"""Publish the settled public conversation of a recorded Darwin writer."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.base import ToolDefinition
from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT, numbered_page_handoff
from wairu.sessions.journal import contract_digest
from wairu.sessions.saved_text_reads import _numbered_window, saved_text_page, valid_saved_text_source
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_draft_checks import draft_check_at, draft_feedback
from wairu.sessions.swarm_history import publish_worker_transcript, read_review_prefix
from wairu.sessions.swarm_read_archive import READ_WORKER_HISTORY
from wairu.sessions.swarm_reads import READ_PAGE_SIZE
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT

_SCHEMA = "wairu.swarm.darwin-transcript.v1"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_FOLLOW_HISTORY_SPELL = "wairu/subagents/follow_history"
DEFAULT_FOLLOW_HISTORY_BYTES = 16_384


class DarwinReadArchive:
    """Open a prior numbered tool result independently of the hosted context window."""

    def __init__(self, turn, allowed, client):
        self.turn = turn
        self.allowed = allowed
        self.client = client
        self.recall_prior = (turn.worker.engine.get("follow_history") or {}).get("recall_source_reads") is True
        self.prior_reads = None

    def definition(self):
        return ToolDefinition(
            name=READ_WORKER_HISTORY,
            description=(
                "List earlier numbered reads from this Darwin assignment, including reads omitted from context. "
                "Choose an iteration (zero-based, default current) and optional path. Use older_iteration to look back. "
                "Use a listed receipt and batch_index to reopen its exact historical lines. Read the current file before editing."
                + (" Set prior=true to list or reopen reads from the pinned preceding assignments." if self.recall_prior else "")
            ),
            parameters={"type": "object", "properties": {
                "iteration": {"type": "integer", "minimum": 0},
                "path": {"type": "string", "description": "Exact path relative to your worktree."},
                "before": {"type": "integer", "minimum": 1, "description": "Use next_before to page this iteration."},
                "receipt": {"type": "integer", "minimum": 1, "description": "Receipt sequence from the listing."},
                "batch_index": {"type": "integer", "minimum": 1, "description": "Original range position, if listed."},
                "line": {"type": "integer", "minimum": 1},
                "byte_offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT},
                **({"prior": {"type": "boolean", "description": "Use the admitted transcript of earlier assignments."}}
                   if self.recall_prior else {}),
            }, "additionalProperties": False},
            handler=self.read, idempotent=True,
        )

    def _visible_pages(self, tool, sequence, pages, path):
        root = self.turn.worker.checkout.root
        rows = []
        for index, page in pages:
            if numbered_page_handoff(page) is None:
                continue
            target = Path(page["path"])
            if not target.is_relative_to(root):
                continue
            source = target.relative_to(root).as_posix()
            if (not valid_saved_text_source(source) or page["path"] != str(root / source)
                    or (path is not None and path != source) or not self.allowed(tool, source)):
                continue
            rows.append(({
                "receipt": sequence, "path": source, "revision": page["revision"],
                "first_line": page["offset"], "last_line": page["offset"] + len(page["lines"]) - 1,
                **({"batch_index": index} if index is not None else {}),
            }, page))
        return rows

    def _reads(self, turn, before, receipt, path, step):
        limit_step = step if turn is self.turn else len(turn.steps)
        for step, phase in reversed(turn.steps.items()):
            if step >= limit_step:
                continue
            for call in reversed(phase["calls"]):
                tool = call["name"]
                if tool not in {"read_file_lines", "read_file_ranges"}:
                    continue
                key = turn.call_key(step, call["id"])
                saved = turn.results.get(key)
                if not saved or not saved["executed"] or not saved["result"]["success"]:
                    continue
                sequence = turn.result_sequences[key]
                if (before is not None and sequence >= before) or (receipt is not None and sequence != receipt):
                    continue
                result = saved["result"]
                if tool == "read_file_lines" and result.get("file_page") is True:
                    pages = [(None, result["result"])]
                elif tool == "read_file_ranges" and turn.effects.get(key, {}).get("proof") == {"local_read": True}:
                    pages = enumerate(result["result"].get("results", ()), 1)
                else:
                    continue
                if rows := self._visible_pages(tool, sequence, pages, path):
                    yield rows

    def _follow_source(self):
        worker = self.turn.worker
        with worker.journal.transaction() as db:
            row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
                AND e.kind='batch.opened' WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'""",
                (worker.batch, worker.workspace, worker.parent)).fetchone()
        sources = continuation_records(json.loads(row["body"])) if row else []
        if worker.member > len(sources):
            raise ValueError("The worker has no admitted preceding assignment")
        history = sources[worker.member - 1]["history"]
        if history["digest"] != worker.engine["follow_history"]["source_digest"]:
            raise ValueError("The preceding assignment differs from the admitted source")
        return history

    async def _load_prior_reads(self):
        source = await asyncio.to_thread(self._follow_source)
        _, prefix = await read_review_prefix(self.client, source)
        return await asyncio.to_thread(_transcript_reads, prefix)

    def _follow_reads(self, before, receipt, path):
        for position, tool, pages in self.prior_reads:
            if (before is None or position < before) and (receipt is None or position == receipt):
                if rows := self._visible_pages(tool, position, pages, path):
                    yield rows

    def _read(self, iteration, path, before, receipt, batch_index, line, byte_offset, limit, step, prior):
        if prior:
            return self._select(self._follow_reads(before, receipt, path), {"prior": True}, receipt,
                                batch_index, line, byte_offset, limit)
        if iteration == self.turn.iteration:
            turn = self.turn
        else:
            turn = self.turn.worker.turn(iteration)
            if not turn.load_if_started() or not turn.closed:
                raise ValueError("Saved worker read is unavailable")
        scope = {"iteration": iteration, "older_iteration": iteration - 1 if iteration else None}
        return self._select(self._reads(turn, before, receipt, path, step), scope, receipt, batch_index,
                            line, byte_offset, limit)

    @staticmethod
    def _select(reads, scope, receipt, batch_index, line, byte_offset, limit):
        if receipt is None:
            listed = []
            listing = {**scope, "reads": listed}
            for rows in reads:
                if listed and len(listed) + len(rows) > READ_PAGE_SIZE:
                    return {**listing, "next_before": listed[-1]["receipt"]}
                listed.extend(public for public, _ in rows)
            return {**listing, "next_before": None}
        for rows in reads:
            for public, page in rows:
                if public.get("batch_index") != batch_index:
                    continue
                if byte_offset is None:
                    window = _numbered_window(page, public["first_line"] if line is None else line, limit, None)
                    if window.get("error"):
                        raise ValueError(window["error"].replace("byte paging", "byte_offset"))
                    window.pop("path")
                else:
                    window = {"column_offset": page.get("column_offset", 0),
                              "source_page_truncated": page["truncated"],
                              **saved_text_page(("\n".join(page["lines"]) + "\n").encode(), byte_offset, limit)}
                scope = {key: value for key, value in scope.items() if key != "older_iteration"}
                return {"scope": "historical worker source", **scope, **public, **window}
        raise ValueError("Saved worker read or batch range is unavailable")

    async def read(self, **arguments):
        return await self.read_before(max(self.turn.steps, default=-1), **arguments)

    async def read_before(self, step, *, iteration=None, path=None, before=None, receipt=None, batch_index=None,
                          line=None, byte_offset=None, limit=1024, prior=False):
        if type(prior) is not bool or (prior and (not self.recall_prior or iteration is not None)):
            raise ValueError("Choose either an admitted prior transcript or an iteration of this assignment")
        iteration = self.turn.iteration if iteration is None else iteration
        if type(iteration) is not int or not 0 <= iteration <= self.turn.iteration:
            raise ValueError("Choose an iteration from this worker's earlier history or current turn")
        if path is not None and not valid_saved_text_source(path):
            raise ValueError("Pass a path relative to the current worktree")
        if any(value is not None and (type(value) is not int or not 0 < value < 2**63)
               for value in (before, receipt, batch_index, line)):
            raise ValueError("Invalid worker history cursor or line")
        if receipt is not None and (path is not None or before is not None or (line is not None and byte_offset is not None)):
            raise ValueError("Choose a receipt with line or byte_offset, or list with path and before")
        if receipt is None and any(value is not None for value in (batch_index, line, byte_offset)):
            raise ValueError("Choose a saved read receipt before selecting a position")
        if prior and self.prior_reads is None:
            self.prior_reads = await self._load_prior_reads()
        return await asyncio.to_thread(
            self._read, iteration, path, before, receipt, batch_index, line, byte_offset, limit, step, prior,
        )


def _transcript_results(prefix, tools):
    """Locate paired, journal-backed tool results in the frozen worker transcript."""
    for index in range(len(prefix) - 1, 0, -1):
        message, proposal = prefix[index], prefix[index - 1]
        if (message.role != "tool" or proposal.role != "assistant" or len(proposal.tool_calls or ()) != 1
                or type(phase := (proposal.metadata or {}).get("phase")) is not int
                or type(sequence := (message.metadata or {}).get("result_sequence")) is not int
                or not 0 < phase < sequence
                or not isinstance(message.content, str)):
            continue
        [call] = proposal.tool_calls
        tool = call.get("function", {}).get("name")
        if call.get("id") != message.tool_call_id or tool not in tools:
            continue
        try:
            page = json.loads(message.content)
        except ValueError:
            continue
        if isinstance(page, dict):
            yield index + 1, tool, page


def _transcript_reads(prefix):
    reads = []
    for position, tool, page in _transcript_results(prefix, {"read_file_lines", "read_file_ranges"}):
        if tool == "read_file_lines":
            reads.append((position, tool, [(None, page)]))
        elif isinstance(pages := page.get("results"), list) and 1 <= len(pages) <= READ_FILE_RANGES_LIMIT:
            reads.append((position, tool, list(enumerate(pages, 1))))
    return reads


def darwin_transcript_id(source_session: str, terminal_turn: str | None = None) -> str:
    key = f"{_SCHEMA}:{source_session}"
    if terminal_turn is not None:
        key += f":{terminal_turn}"
    return str(uuid5(NAMESPACE_URL, key))


def _archived_worktree_reads(messages, checkout):
    for position, tool, pages in _transcript_reads(messages):
        paths = {}
        for _, page in pages:
            if (isinstance(page, dict) and isinstance(raw := page.get("path"), str)
                    and checkout.owns(path := Path(raw))):
                paths[path] = None
        if paths:
            yield position, tool, paths


def _snapshot_archived_sources(messages, checkout, limits, *, grep_reader=None, prefer_owned=False):
    from wairu.sessions.darwin_source_history import grep_source_cursors
    from wairu.sessions.summary_live_sources import LiveSourceChecks

    def allowed(tool, relative):
        path = checkout.root / relative
        try:
            if tool == "grep":
                return grep_reader._resolve(str(path)) == path
            return checkout.resolve(relative, [str(checkout.root)]) == path
        except (OSError, RuntimeError, ValueError):
            return False

    checks = LiveSourceChecks(checkout.root, limits, allowed)
    candidates = [(position, tool, path) for position, tool, paths in _archived_worktree_reads(messages, checkout)
                  for path in paths]
    if grep_reader is not None:
        candidates.extend((position, tool, Path(cursor["path"]))
                          for position, tool, result in _transcript_results(messages, {"grep"})
                          for cursor in grep_source_cursors(result, checkout.root))
        candidates.sort(key=lambda item: (prefer_owned and not checkout.owns(item[2]), -item[0]))
    for _, tool, path in candidates:
        checks.revision(tool, path.relative_to(checkout.root).as_posix())
    return {path: revision for path, revision in checks.revisions.items() if revision != "unavailable"}


def _project_archived_sources(messages, checkout, revisions):
    from wairu.sessions.handoff_summary import json_line
    from wairu.sessions.swarm_source_retirement import retire_native_read_payload

    projected = list(messages)
    changed = {}
    for position, tool, paths in _archived_worktree_reads(messages, checkout):
        current = {path: (revisions.get(path.relative_to(checkout.root).as_posix(), "unavailable"), True)
                   for path in paths}
        index = position - 1
        message = messages[index]
        payload, retired = retire_native_read_payload(tool, json.loads(message.content), current, live_cursor=True)
        if retired:
            projected[index] = message.model_copy(update={"content": json_line(payload)})
            changed[message.id] = payload
    return projected, changed


def _owned_read_ids(messages, checkout):
    return {messages[position - 1].id for position, _, _ in _archived_worktree_reads(messages, checkout)}


def _grep_read_ids(messages):
    return {messages[position - 1].id for position, _, _ in _transcript_results(messages, {"grep"})}


def _prepare_follow_sources(messages, checkout, limits):
    exact = _owned_read_ids(messages, checkout)
    revisions = _snapshot_archived_sources(messages, checkout, limits)
    projected, replaced = _project_archived_sources(messages, checkout, revisions)
    return projected, exact, replaced


def validate_follow_history_bytes(max_bytes):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_HANDOFF_BYTES:
        raise ValueError(f"Set wairu.swarm_darwin.follow_history_bytes from 1 through {MAX_HANDOFF_BYTES}")
    return max_bytes


async def darwin_follow_history(client, source, max_bytes, runtime=None, *, recall_source_reads=False,
                                checkout=None, source_limits=None, exact_grep=False):
    from wairu.integrations.grimoire_runtime import bundled_runtime
    from wairu.sessions.coding_handoff import (
        HandoffSizeExceeded,
        _archive_extract,
        _bounded_literal_extract,
    )
    validate_follow_history_bytes(max_bytes)
    _, messages = await read_review_prefix(client, source)
    options = {"native_calls": True, "worker_evidence": True, "line_evidence": True, "alias_repeated_user_text": True}
    replaced = ()
    exact = set()
    if checkout is not None and source_limits:
        messages, exact, replaced = await asyncio.to_thread(_prepare_follow_sources, messages, checkout, source_limits)
    if exact_grep:
        exact |= _grep_read_ids(messages)
    try:
        try:
            text, excerpts = await asyncio.to_thread(
                _bounded_literal_extract, messages, max_bytes, exact_tool_feedback=exact, **options,
            )
        except HandoffSizeExceeded:
            text, excerpts = await asyncio.to_thread(
                _archive_extract, messages, max_bytes, archive_notice="Some older exchanges remain in the source archive.",
                priority_sources=replaced, **options,
            )
    except HandoffSizeExceeded as exc:
        raise ValueError("The recorded instructions exceed wairu.swarm_darwin.follow_history_bytes") from exc
    guidance = (runtime or bundled_runtime()).capture_spell(_FOLLOW_HISTORY_SPELL, system=True)
    return {
        "source_digest": source["digest"], "text": text, "quoted_messages": len(excerpts),
        "max_bytes": max_bytes, "guidance": guidance,
        **({"recall_source_reads": True} if recall_source_reads else {}),
    }


def darwin_assignment(worker, question):
    first = worker.turn(0)
    if not first.load_if_started() or not first.closed:
        raise ValueError("Darwin continuation requires a settled original assignment")
    original = first.opened["prompt"]
    if question != original and not question.startswith(original + "\n\n"):
        return f"Original admitted assignment:\n{original}\n\nCurrent continuation:\n{question}"
    return question


def _settled_messages(worker, iteration, max_turns):
    from llmcore.models import Message

    openings = []
    rows, sources = _public_rows(worker, iteration, start=max(0, iteration - max_turns), turn_openings=openings)
    # Each opening task already has a current slot. Use turn-local row numbers
    # so a retained observation keeps its ID as the window advances.
    return [
        Message.model_validate({**rows[index], "id": f"{source['id']}:{index - opening + 1}"})
        for source, opening, end in zip(sources, openings, [*openings[1:], len(rows)], strict=True)
        for index in range(opening + 1, end)
    ]


def snapshot_darwin_turn_sources(worker, iteration, max_turns, limits, entries=()):
    """Capture worktree revisions once for a newly admitted Darwin iteration."""
    from wairu.sessions.swarm_darwin_live_sources import ARCHIVED_GREP_SOURCE_POLICY, LIVE_SOURCE_OWNED_FIRST
    from wairu.sessions.tool_dispatch import _is_builtin_grep

    grep_reader = None
    if worker.engine.get(ARCHIVED_GREP_SOURCE_POLICY):
        grep_reader = next((tool.handler.__self__ for tool, source in entries if source is None
                            and _is_builtin_grep(tool) and tool.idempotent and not tool.requires_approval
                            and tool.execution_target != "remote" and tool.handler.__self__.worker_checkout is worker.checkout),
                           None)
    return _snapshot_archived_sources(
        _settled_messages(worker, iteration, max_turns), worker.checkout, limits,
        grep_reader=grep_reader, prefer_owned=worker.engine.get(LIVE_SOURCE_OWNED_FIRST) is True,
    )


def darwin_turn_history(worker, iteration, question, max_bytes, *, max_turns, source_revisions=None, exact_numbered=False):
    """Recover the original assignment and project a bounded window of settled turns."""
    from wairu.sessions.coding_handoff import HandoffSizeExceeded, _archive_extract, _bounded_literal_extract
    from wairu.sessions.swarm_darwin_live_sources import ARCHIVED_GREP_SOURCE_POLICY
    from wairu.sessions.worktree_read_context import opening_worktree_read_evidence

    question = darwin_assignment(worker, question)
    messages = _settled_messages(worker, iteration, max_turns)
    if not messages:
        return question, "", False
    exact = _owned_read_ids(messages, worker.checkout) if exact_numbered else set()
    if worker.engine.get(ARCHIVED_GREP_SOURCE_POLICY):
        exact |= _grep_read_ids(messages)
    replaced = {}
    if source_revisions is not None:
        messages, replaced = _project_archived_sources(messages, worker.checkout, source_revisions)
    pages, excerpts, ranges = opening_worktree_read_evidence(
        worker.checkout, messages, messages, question, max_bytes // 2, batches=True,
    )
    for source, reply in replaced.items():
        if isinstance(results := reply.get("results"), list):
            markers = [{"range": index, **page} for index, page in enumerate(results, 1) if isinstance(page, dict)
                       and ("source_revision_superseded" in page or page.get("source_state") == "unavailable")]
            ranges[source] = sorted([*ranges.get(source, ()), *markers], key=lambda page: page["range"])
    options = {
        "native_calls": True, "worker_evidence": True, "line_evidence": True, "alias_repeated_user_text": True,
        "worktree_read_pages": pages, "worktree_read_excerpts": excerpts, "worktree_read_ranges": ranges,
    }
    try:
        history, retained = _bounded_literal_extract(messages, max_bytes, exact_tool_feedback=exact or replaced, **options)
    except HandoffSizeExceeded:
        try:
            history, retained = _archive_extract(
                messages, max_bytes, prioritize_worktree_reads=True,
                priority_sources=(*replaced, *ranges) if max_turns > 1 else replaced,
                archive_notice="Earlier observations may be omitted from this continuation.", **options,
            )
        except HandoffSizeExceeded:
            if min(iteration, max_turns) > 1:
                return darwin_turn_history(worker, iteration, question, max_bytes, max_turns=1,
                                           source_revisions=source_revisions, exact_numbered=exact_numbered)
            return question, "", False
    numbered_read = any("numbered_read" in quote or any("numbered_read" in item for item in quote.get("numbered_ranges", ()))
                        for quote in retained)
    return question, history, numbered_read and not replaced


def _public_rows(worker, iterations, prefix=(), *, start=0, turn_openings=None):
    from wairu.sessions.tool_dispatch import format_tool_result_content

    rows, turns = [], []

    def row(role, content, **fields):
        timestamp = (_EPOCH + timedelta(microseconds=len(rows))).isoformat()
        rows.append({"role": role, "content": content, "timestamp": timestamp, **fields})

    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        pending_repair = None
        for iteration in range(start, iterations):
            turn = worker.turn(iteration)
            turn.load_in(db)
            if not turn.closed:
                raise ValueError("Darwin transcript requires every worker turn to be settled")
            turns.append({"id": turn.id, "through_seq": turn.tail})
            system = turn.opened["system_prompt"]
            if not rows:
                row("system", system)
                for message in prefix:
                    fields = {"metadata": message.metadata} if message.metadata else {}
                    if message.tool_calls:
                        fields["tool_calls"] = message.tool_calls
                    if message.tool_call_id:
                        fields["tool_call_id"] = message.tool_call_id
                    row(message.role, message.content, **fields)
            elif rows[0]["content"] != system:
                raise ValueError("Darwin worker instruction changed between turns")
            if turn_openings is not None:
                turn_openings.append(len(rows))
            row("user", turn.opened["prompt"], **({"metadata": {"draft_repair": pending_repair}} if pending_repair else {}))
            pending_repair = None
            for step, reply in turn.steps.items():
                if steering := turn._step_inputs.get(step):
                    actual, instructions = turn._read_input(db, step, steering)
                    if actual != steering:
                        raise ValueError("Darwin transcript steering differs from its settled phase")
                    for message in instructions:
                        row("user", "Recorded operator instruction:\n" + json.dumps(message, ensure_ascii=False),
                            metadata={"steering_sequence": message["sequence"]})
                for call in reply["calls"]:
                    call_id = call["id"]
                    key = turn.call_key(step, call_id)
                    saved = turn.results[key]["result"]
                    if worker.draft_check and (check := draft_check_at(
                        db, worker.workspace, turn.id, step, call_id, worker.draft_check, output=True,
                    )):
                        saved = {**saved, "result": {**saved["result"], "draft_check": draft_feedback(check)}}
                    wire_call = {"id": call_id, "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(call["arguments"], sort_keys=True),
                    }}
                    row("assistant", "", tool_calls=[wire_call], metadata={"phase": turn.step_sequences[step]})
                    canonical = json.loads(json.dumps(saved, sort_keys=True, allow_nan=False))
                    row("tool", format_tool_result_content(canonical, include_error_code=True),
                        tool_call_id=call_id, metadata={"result_sequence": turn.result_sequences[key]})
            repair = turn.closed.get("draft_repair")
            if repair and (turn.closed.get("darwin_host_handoff") or turn.closed.get("output_truncated")):
                pending_repair = repair
                continue
            final = turn.steps[len(turn.steps) - 1]["worker_usage"]
            row("assistant", turn.closed["response"], metadata={
                **{key: final[key] for key in ("provider", "configured_instance", "model")},
                **({"host_verified_draft": True} if turn.closed.get("darwin_verified_draft_stop") else {}),
                "turn": turn.id, "through_seq": turn.tail,
            })
    return rows, turns


async def publish_darwin_transcript(client, worker, result, *, source=None, include_output_pin=False):
    """Import once at a reserved ID and verify the original projection on reopen."""
    from wairu.sessions.swarm_history import read_review_prefix

    prefix = ()
    if source is not None:
        _, prefix = await read_review_prefix(client, source)
    rows, turns = await asyncio.to_thread(_public_rows, worker, result.iterations, prefix)
    if not rows:
        raise ValueError("Darwin transcript has no settled turns")
    # Single-turn transcripts keep their existing ID. A resumed worker with a
    # longer settled prefix gets its own immutable destination.
    ident = darwin_transcript_id(worker.session, turns[-1]["id"] if len(turns) > 1 else None)
    metadata = {"schema": _SCHEMA, "source": worker.session, "turns": turns, "sha256": contract_digest({"rows": rows})}
    if source is not None:
        metadata["continued_from"] = source
    session = await publish_worker_transcript(client, ident, worker.session, metadata, rows)
    if include_output_pin:
        from dataclasses import asdict

        from llmcore.sessions.input_pin import SessionInputPin

        return ident, asdict(SessionInputPin.from_session(ident, session))
    return ident
