"""Keep verified native file feedback current without rewriting its receipt."""

import json
from dataclasses import replace
from pathlib import Path

from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.darwin_source_history import grep_source_cursors, project_grep_sources, saved_grep_payload
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.live_search_sources import LiveSearchUpdate, observe_live_search
from wairu.sessions.saved_text_reads import _saved_feedback, covered_tool_results, saved_text_root
from wairu.sessions.search_source_retirement import native_search_feedback, native_workspace_search
from wairu.sessions.summary_live_sources import (
    LiveSourceChecks,
    _relative_path,
    _revision,
    cursor_matches_observation,
)
from wairu.sessions.swarm_feedback_reuse import handoff_projection_digest
from wairu.sessions.swarm_source_retirement import (
    _DIGEST,
    _object,
    native_numbered_feedback,
    native_whole_file_feedback,
)

WORKTREE_RETRY_SOURCES = "worktree_retry_sources"


def live_native_source_limits(opened):
    from wairu.sessions.swarm_compaction import WORKTREE_LIVE_LIMITS

    if opened.get("worker", {}).get("worktree"):
        return (opened.get("compaction") or {}).get(WORKTREE_LIVE_LIMITS)
    return opened.get("recent_live_source_limits")


def _live_worktree_grep(opened):
    from wairu.sessions.swarm_compaction import WORKTREE_LIVE_GREP

    return bool(opened.get("worker", {}).get("worktree") and (opened.get("compaction") or {}).get(WORKTREE_LIVE_GREP))


def live_grep_enabled(opened):
    return opened.get("live_grep_source_history") is True or _live_worktree_grep(opened)


def _live_grep_payload(opened, saved):
    if _live_worktree_grep(opened) or (opened.get("live_grep_source_history") is True
                                     and saved.get("result", {}).get("local_grep_observation") is True):
        return saved_grep_payload(saved)
    return None


def pins_worktree_retry_sources(turn):
    from wairu.sessions.swarm_compaction import WORKTREE_VERIFY_RETRY_SOURCES

    return (turn.category == "swarm-turn" and bool(turn.opened.get("worker", {}).get("worktree"))
            and (turn.opened.get("compaction") or {}).get(WORKTREE_VERIFY_RETRY_SOURCES) is True)


class LiveNativeSources:
    def __init__(self, turn, allowed, *, replay_revisions=None, checks=None, current_opening=None, correction_source=None,
                 sample_sources=False, sample_prior=False):
        self.turn = turn
        self.root = Path(saved_text_root(turn))
        self.checks = checks if checks is not None else LiveSourceChecks(self.root, live_native_source_limits(turn.opened), allowed)
        self.current_opening = turn.opened if current_opening is None else current_opening
        self.replay_revisions = replay_revisions
        self.correction_source = correction_source
        self.correction_text_projected = False
        self.retired = {}
        self.retired_edges = {}
        self.sampled = {} if sample_sources else None
        self.sample_prior = sample_prior

    def _replace(self, tool, path, revision, sequence):
        if not _revision(revision):
            return None
        if self.replay_revisions is not None:
            observed = self.replay_revisions.get(str(sequence), {}).get(path, "unavailable")
            if observed != "unavailable" and not self.checks.allowed(tool, path):
                return None
        else:
            observed = self.checks.revision(tool, path)
            if self.sampled is not None and observed != "unavailable" and path.isprintable():
                sample = {"tool": tool, "revision": observed, "result_sequence": sequence}
                if self.sample_prior:
                    sample.update(source_turn_id=self.turn.id, source_revision=revision)
                self.sampled.setdefault(path, sample)
        if observed in (revision, "unavailable"):
            return None
        self.retired.setdefault(str(sequence), {})[path] = observed
        absolute = str(self.root / path)
        if observed == "missing":
            return {"source_revision_superseded": True, "source_state": "missing", "path": absolute}
        correction = self.correction_source
        if (correction and correction["path"] == path and correction["revision"] == observed
                and sequence < correction["edit_result_sequence"]):
            return {"source_revision_superseded": True, "superseded_by_applied_edit": correction}
        return {"source_revision_superseded": True,
                "read_current": {"path": absolute, "expected_revision": observed}}

    def _page(self, tool, page, sequence):
        if not isinstance(page, dict) or not isinstance(path := page.get("path"), str):
            return None
        target = Path(path)
        if target.is_relative_to(self.root):
            marker = self._replace(tool, target.relative_to(self.root).as_posix(), page.get("revision"), sequence)
            if marker and not self.correction_text_projected and (source := marker.get("superseded_by_applied_edit")):
                from wairu.sessions.repair_focus import focused_correction_text

                if (text := focused_correction_text(self.turn, page, source)) is not None:
                    self.correction_text_projected = True
                    marker["current_source"] = {"text": text, "read_result_sequence": sequence}
            return marker
        return None

    def _grep_updates(self, messages, selected, literal_quotes):
        for message, _, step, call in covered_tool_results(self.turn, messages, "grep"):
            if message.id not in selected:
                continue
            key = self.turn.call_key(step, call["id"])
            saved = self.turn.results.get(key, {})
            payload = _live_grep_payload(self.turn.opened, saved)
            if not payload or message.content != _saved_feedback(saved["result"]):
                continue
            sequence = self.turn.result_sequences[key]
            cursors = grep_source_cursors(payload, self.root)
            live = {}
            for cursor in cursors:
                path = Path(cursor["path"])
                relative = path.relative_to(self.root).as_posix()
                if self._replace("grep", relative, cursor["expected_revision"], sequence):
                    live[str(path)] = self.retired[str(sequence)][relative]
            if live:
                if literal_quotes is not None and literal_quotes[message.id][1].get("text") != message.content:
                    payload = None
                if update := project_grep_sources(cursors, payload, sequence, {}, live):
                    yield message, sequence, update

    def _updates(self, messages, selected, *, staged_at=None, literal_quotes=None):
        for message, tool, sequence in native_numbered_feedback(self.turn, messages):
            if message.id not in selected:
                continue
            payload = json.loads(message.content)
            if tool == "read_file_lines":
                if marker := self._page(tool, payload, sequence):
                    yield message, sequence, marker
                continue
            pages = payload.get("results")
            if not isinstance(pages, list):
                continue
            markers = [self._page(tool, page, sequence) for page in pages]
            if any(markers):
                yield message, sequence, markers
        if (self.current_opening.get("whole_file_source_history") is True
                and self.turn.opened.get("whole_file_source_history") is True):
            for message, source, sequence in native_whole_file_feedback(self.turn, messages):
                if message.id not in selected:
                    continue
                if marker := self._replace("read_file", source["path"], source["revision"], sequence):
                    yield message, sequence, marker
        if live_grep_enabled(self.current_opening) and live_grep_enabled(self.turn.opened):
            yield from self._grep_updates(messages, selected, literal_quotes)
        if (self.current_opening.get("live_search_source_history") is True
                and self.turn.opened.get("live_search_source_history") is True):
            for message, report, released, sequence in native_search_feedback(self.turn, messages, staged_at=staged_at):
                if message.id not in selected or not (update := observe_live_search(self.checks, report, released)):
                    continue
                if update.sources:
                    self.retired[str(sequence)] = update.sources
                if update.positions:
                    self.retired_edges[str(sequence)] = update.positions
                yield message, sequence, update

    def _projections(self, messages, selected, prior, session_id=None, *, staged_at=None):
        from llmcore.context import ToolResultProjection, history_handoff_digest

        projected = {row.message_id: row for row in prior}
        for message, _, update in self._updates(messages, set(selected), staged_at=staged_at):
            payload = update
            existing = projected.get(message.id)
            if isinstance(update, list):
                payload = json.loads(existing.text if existing else message.content)
                payload["results"] = [marker or page for marker, page in zip(update, payload["results"], strict=True)]
            elif isinstance(update, LiveSearchUpdate):
                payload = update.apply(json.loads(existing.text if existing else message.content))
            original = message if session_id is None else message.model_copy(update={"session_id": session_id})
            projected[message.id] = ToolResultProjection(message.id, history_handoff_digest((original,)), json_line(payload))
        return tuple(projected.values())

    def staged(self, step, options, session_id):
        """Pair the staged echo with the original proposal before matching receipts."""
        messages = options.get("extra_messages")
        required = options.get("required_tool_result_ids")
        prior = options.get("required_staged_tool_result_projections", ())
        if not messages or not required or not (request := self.turn.steps.get(step - 1, {}).get("request_id")):
            return prior
        assistant, *results = messages
        return self._projections([assistant.model_copy(update={"id": request}), *results], required, prior, session_id,
                                 staged_at=step)

    def history(self, messages, options):
        excluded = {message.id for message in options.get("extra_messages") or ()}
        excluded.update(options.get("required_tool_result_ids") or ())
        for key in ("history_handoff", "active_history_handoff"):
            if handoff := options.get(key):
                excluded.update(handoff.source_message_ids)
        selected = {message.id for message in messages if message.role == "tool"} - excluded
        return self._projections(messages, selected, options.get("tool_result_projections", ()))

    def handoff(self, messages, handoff, base, *, preserve_retry_size=False):
        """Retire only literal quotes backed by verified native result occurrences."""
        from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

        covered = set(handoff.source_message_ids)
        lines = handoff.text.split("\n")
        quotes = {row["source"]: (index, row) for index, line in enumerate(lines) if line.startswith("{")
                  and isinstance((row := _object(line)).get("source"), str) and row["source"] in covered
                  and (row.get("role") == "tool" or ("role" not in row and "result_for" in row))}
        selected = {message.id for message in messages if message.role == "tool" and message.id in quotes
                    and ("result_for" not in quotes[message.id][1] or
                         quotes[message.id][1]["result_for"] == (message.tool_call_id or message.metadata.get("tool_call_id")))}
        changed = {}
        for message, sequence, update in self._updates(messages, selected, literal_quotes=quotes):
            index, quote = quotes[message.id]
            envelope = {key: quote[key] for key in ("source", "role", "result_for", "saved_text") if key in quote}
            superseded = {**envelope, "source_revision_superseded": True}
            if isinstance(update, list):
                revised = _batch_quote(quote, envelope, update, message.content)
            elif isinstance(update, LiveSearchUpdate):
                revised = update.quote(quote, envelope)
                superseded = {**envelope, "search_evidence_superseded": True, "repeat_search": True}
            else:
                revised = {**envelope, **update}
                if update.get("rerun_search"):
                    superseded["rerun_search"] = True
            if preserve_retry_size:
                # The retry was sized before these live observations. Keep
                # its archived selector and fit the replacement into the
                # quoted row's serialized allowance.
                paths = sorted(self.retired.get(str(sequence), ()))
                compact = {**superseded, "reread_paths": paths} if paths else superseded
                variants = (revised, compact, superseded) if paths else (revised, superseded)
                if "saved_text" in envelope:
                    variants += ({"source": message.id, "saved_text": envelope["saved_text"]},)
                rendered = _fit_retry_quote(lines[index], *variants)
            else:
                rendered = json_line(revised)
            if rendered != lines[index]:
                changed[index] = (sequence, rendered, json_line(superseded))
        if not changed:
            return handoff, None
        for index, (_, rendered, _) in changed.items():
            lines[index] = rendered
        text = "\n".join(lines)
        if len(text.encode()) > MAX_HANDOFF_BYTES:
            # Keep the handoff admissible even if the new cursors are larger than the old excerpts.
            for index, (_, _, marker) in changed.items():
                lines[index] = marker
            text = "\n".join(lines)
            if len(text.encode()) > MAX_HANDOFF_BYTES:
                text = "\n".join(line for index, line in enumerate(lines) if index not in changed)
        return replace(handoff, text=text), {
            "base_sha256": handoff_projection_digest(base, base.text),
            "projection_sha256": handoff_projection_digest(handoff, text),
            "read_results": sorted({sequence for sequence, _, _ in changed.values()}),
        }


def _fit_retry_quote(original, *replacements):
    # A quote is embedded as a string in the native request. Escaping
    # affects both the token estimate and the bytes measured by llmcore.
    bound = json_line(original)
    for replacement in replacements:
        line = json_line(replacement)
        encoded = json_line(line)
        if len(encoded) <= len(bound) and len(encoded.encode()) <= len(bound.encode()):
            return line
    return ""


def _batch_quote(quote, envelope, markers, original):
    from wairu.sessions.worktree_read_context import batch_read_cursors

    payload = _object(quote.get("text"))
    if isinstance(pages := payload.get("results"), list) and len(pages) == len(markers):
        payload["results"] = [marker or page for marker, page in zip(markers, pages, strict=True)]
        return {**envelope, "text": json_line(payload)}
    replaced = {index: {"range": index, **marker} for index, marker in enumerate(markers, 1) if marker}
    ranges = {page["range"]: page for page in quote.get("numbered_ranges", ())} | replaced
    cursors = quote.get("read_ranges_again")
    if cursors is None:
        # A clipped JSON batch has no reliable boundaries in its text fragments.
        cursors = batch_read_cursors(original, ranges.values())
    unaffected = [entry for entry in cursors if entry["range"] not in replaced]
    return {**envelope, "numbered_ranges": [ranges[index] for index in sorted(ranges)],
            **({"read_ranges_again": unaffected} if unaffected else {})}


def valid_live_handoff_retirement(record, reads):
    return (isinstance(record, dict) and record.keys() == {"base_sha256", "projection_sha256", "read_results"}
            and all(isinstance(record[key], str) and _DIGEST.fullmatch(record[key]) for key in ("base_sha256", "projection_sha256"))
            and record["base_sha256"] != record["projection_sha256"]
            and isinstance(positions := record["read_results"], list) and bool(positions)
            and all(type(seq) is int and seq in reads for seq in positions) and positions == sorted(set(positions)))


def _source_read_revisions(execution, tool, path, root):
    if execution["tool_name"] != tool:
        return ()
    if tool == "read_file":
        source = execution.get("local_text_observation") or {}
        return (source.get("revision"),) if source.get("path") == path else ()
    absolute = str(root / path)
    payload = execution.get("result")
    if not isinstance(payload, dict):
        return ()
    if tool == "grep":
        return (cursor["expected_revision"] for cursor in grep_source_cursors(payload, root) if cursor["path"] == absolute)
    if tool == "read_file_lines" and execution.get("file_page") is True:
        pages = (payload,)
    elif (tool == "read_file_ranges" and execution.get("compact_range_feedback") is True
          and isinstance(payload.get("results"), list)):
        pages = payload["results"]
    else:
        return ()
    return (page.get("revision") for page in pages if isinstance(page, dict) and page.get("path") == absolute)


def valid_worktree_retry_sources(record, turn, step, retirement):
    limits = live_native_source_limits(turn.opened)
    if not limits or not isinstance(record, dict) or not isinstance(retirement, dict) or len(record) > limits["paths"]:
        return False
    if not record:
        return True
    reads = {turn.result_sequences[key]: row["result"] for key, row in turn.results.items()
             if row["step"] < step and row.get("executed") is True and row["result"].get("success") is True}
    root = Path(saved_text_root(turn))
    for path, source in record.items():
        if (not _relative_path(path) or not path.isprintable() or not isinstance(source, dict)
                or not isinstance(source.get("tool"), str)
                or type(sequence := source.get("result_sequence")) is not int or sequence < 1
                or not (source.get("revision") == "missing" or _revision(source.get("revision")))):
            return False
        fields = {"tool", "revision", "result_sequence"}
        if source.keys() == fields | {"source_turn_id", "source_revision"}:
            # The owning journal verifies lineage and the earlier result in its read snapshot.
            if not isinstance(source["source_turn_id"], str) or not _revision(source["source_revision"]):
                return False
            continue
        if source.keys() != fields or sequence not in reads:
            return False
        recorded = _source_read_revisions(reads[sequence], source["tool"], path, root)
        retired = retirement.get(str(sequence), {})
        if not isinstance(retired, dict) or not any(_revision(revision) and source["revision"] == retired.get(path, revision)
                   for revision in recorded):
            return False
    return True


def changed_worktree_retry_source(turn, sources, allowed):
    if not allowed:
        return sorted(sources)[0], "unavailable"
    checks = LiveSourceChecks(saved_text_root(turn), live_native_source_limits(turn.opened), allowed)
    for path, source in sorted(sources.items()):
        current = checks.revision(source["tool"], path)
        if current != source["revision"]:
            return path, current if current in {"missing", "unavailable"} else "changed"
    return None


def require_current_worktree_sample(check, *args):
    if changed := check(*args):
        raise WorktreeSourceChanged(*changed)


def format_worktree_source_refusal(refusal):
    path, state = refusal["path"], refusal["state"]
    target = "absence" if refusal.get("expected_revision") == "missing" else "revision"
    return f"Source {path!r} was {state} before provider dispatch. Restore its recorded {target} in the worktree."


class WorktreeSourceChanged(UnsettledTurn):
    def __init__(self, path, state):
        from wairu.sessions.swarm_retry import WORKER_RETRY_SOURCE_CHANGED

        self.refusal = {"path": path, "state": state}
        super().__init__(WORKER_RETRY_SOURCE_CHANGED, format_worktree_source_refusal(self.refusal))


def valid_live_retirement(record, turn, step):
    """Check the attribution against historical receipts without touching the current filesystem."""
    if not isinstance(record, dict) or not record:
        return False
    limits = live_native_source_limits(turn.opened)
    reads = {str(turn.result_sequences[key]): row["result"] for key, row in turn.results.items()
             if row["step"] < step and row.get("executed") is True and row["result"].get("success") is True
             and (row["result"].get("file_page") is True or row["result"].get("compact_range_feedback") is True
                  or (turn.opened.get("whole_file_source_history") and row["result"].get("local_text_observation"))
                  or _live_grep_payload(turn.opened, row)
                  or (turn.opened.get("live_search_source_history") and native_workspace_search(row)))}
    root, paths = Path(saved_text_root(turn)), set()
    for sequence, affected in record.items():
        if sequence not in reads or not isinstance(affected, dict) or not affected:
            return False
        execution = reads[sequence]
        if execution["tool_name"] == "grep":
            cursors = grep_source_cursors(execution["result"], root)
        for path, observed in affected.items():
            if not _relative_path(path) or not (observed == "missing" or _revision(observed)):
                return False
            if execution["tool_name"] == "grep":
                matches = any(cursor["path"] == str(root / path) and observed != cursor["expected_revision"] for cursor in cursors)
            else:
                matches = cursor_matches_observation(root, {"path": path, "expected_revision": observed}, execution)
            if not matches:
                return False
            paths.add(path)
    return len(paths) <= limits["paths"]
