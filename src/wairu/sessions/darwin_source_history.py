"""Project superseded native reads out of recorded foreground Darwin history."""

import asyncio
import json
import re
from ast import literal_eval
from pathlib import Path

from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT, numbered_page_handoff
from wairu.sessions.darwin_read_observation import SOURCE_READERS, is_observation_reader
from wairu.sessions.darwin_workspace_search import (
    SEARCH,
    SEARCH_POLICY,
    render_search_update,
    search_coordinates,
    validate_search_coordinates,
)
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest
from wairu.sessions.live_search_sources import observe_verified_search
from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.summary_live_sources import LiveSourceChecks, live_limits
from wairu.sessions.swarm_source_retirement import (
    latest_native_revisions,
    retire_whole_file_source,
)

SOURCE_HISTORY = "numbered_source_history"
SOURCE_POLICY = "retire_stale_tool_sources"
PLAIN_SOURCE_POLICY = "retire_whole_file_sources"
GREP_SOURCE_POLICY = "retire_grep_sources"
PLAIN_READER = "read_file"
_RESEND_READERS = SOURCE_READERS | {PLAIN_READER}
LIVE_SOURCE_LIMITS = "live_source_limits"
UNVERIFIED_HISTORY_POLICY = "withhold_unverified_restored_sources"
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CURSOR_INTS = {"offset": 1, "column_offset": 0, "limit": 1, "max_chars": 1}


def valid_resend_sources(rows, maximum):
    return (isinstance(rows, list) and len(rows) <= maximum
            and all(isinstance(row, dict) and row.keys() == {"tool", "path", "revision"}
                    and isinstance(row["tool"], str) and row["tool"] in _RESEND_READERS
                    and valid_saved_text_source(row["path"]) and row["path"].isprintable()
                    and "\\" not in row["path"] and ":" not in row["path"]
                    and isinstance(row["revision"], str) and _REVISION.fullmatch(row["revision"])
                    for row in rows)
            and [row["path"] for row in rows] == sorted({row["path"] for row in rows}))


def source_history_enabled(config, cycle, *, observe_edits):
    supported = callable(getattr(cycle, "with_history_summary_projection", None))
    enabled = config.get(SOURCE_POLICY, supported and observe_edits)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{SOURCE_POLICY} must be a boolean")
    if enabled and not supported:
        raise ValueError(f"[wairu.darwin].{SOURCE_POLICY} requires llmcore with Darwin history projection")
    if enabled and not observe_edits:
        raise ValueError(f"[wairu.darwin].{SOURCE_POLICY} requires Darwin file edit observation")
    return enabled


def plain_source_history_enabled(config, source_history):
    enabled = config.get(PLAIN_SOURCE_POLICY, source_history)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{PLAIN_SOURCE_POLICY} must be a boolean")
    if enabled and not source_history:
        raise ValueError(f"[wairu.darwin].{PLAIN_SOURCE_POLICY} requires {SOURCE_POLICY}")
    return enabled


def grep_source_history_enabled(config, source_history):
    enabled = config.get(GREP_SOURCE_POLICY, source_history)
    if type(enabled) is not bool or (enabled and not source_history):
        raise ValueError(f"[wairu.darwin].{GREP_SOURCE_POLICY} must be a boolean and requires {SOURCE_POLICY} when enabled")
    return enabled


def darwin_live_source_limits(config, cycle, source_history):
    if source_history and getattr(cycle, "supports_prompt_source_checks", False) is True:
        return live_limits(config, scope="source", section="wairu.darwin")
    return None


def withhold_unverified_history(config, *, live_checks):
    enabled = config.get(UNVERIFIED_HISTORY_POLICY, False)
    if type(enabled) is not bool or (enabled and not live_checks):
        raise ValueError(f"[wairu.darwin].{UNVERIFIED_HISTORY_POLICY} requires a boolean and live source checks.")
    return enabled


def decode_read_payload(text):
    """Decode the JSON or Python-literal representation of native read output."""
    try:
        payload = json.loads(text)
    except (RecursionError, ValueError):
        try:
            payload = literal_eval(text)
        except (RecursionError, SyntaxError, TypeError, ValueError):
            return None
    return payload if isinstance(payload, dict) else None


def _cursors(tool, payload):
    pages = [payload] if tool == "read_file_lines" else payload.get("results")
    if not isinstance(pages, list) or not 1 <= len(pages) <= READ_FILE_RANGES_LIMIT:
        return ()
    return tuple(proof["read_again"] if (proof := numbered_page_handoff(page)) else None for page in pages)


def _valid_cursor(cursor):
    return (
        isinstance(cursor, dict)
        and cursor.keys() == {"path", "expected_revision", *_CURSOR_INTS}
        and isinstance(path := cursor["path"], str) and path.isprintable() and Path(path).is_absolute()
        and isinstance(revision := cursor["expected_revision"], str) and _REVISION.fullmatch(revision)
        and all(type(cursor[key]) is int and lower <= cursor[key] < 2**53 for key, lower in _CURSOR_INTS.items())
    )


def _valid_plain_cursor(cursor, root):
    return (
        root is not None and isinstance(cursor, dict) and cursor.keys() == {"path", "expected_revision"}
        and isinstance(path := cursor["path"], str) and path.isprintable()
        and (target := Path(path)).is_absolute() and target.is_relative_to(root)
        and target != root and ".." not in target.parts
        and ((revision := cursor["expected_revision"]) is None
             or (isinstance(revision, str) and _REVISION.fullmatch(revision)))
    )


def _valid_grep_cursor(cursor, root):
    return _valid_plain_cursor(cursor, root) and cursor["expected_revision"] is not None


def _grep_rows(payload):
    field = "files" if "files" in payload else "matches"
    rows = payload.get(field)
    return field, rows if isinstance(rows, list) else ()


def grep_source_cursors(payload, root):
    _, rows = _grep_rows(payload)
    files = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cursor = {"path": row.get("file"), "expected_revision": row.get("revision")}
        if _valid_grep_cursor(cursor, root):
            files.setdefault((cursor["path"], cursor["expected_revision"]), cursor)
    return list(files.values())


def saved_grep_payload(saved):
    result = saved.get("result", {})
    payload = result.get("result")
    if (saved.get("executed") is True and result.get("success") is True and result.get("tool_name") == "grep"
            and isinstance(payload, dict) and "error" not in payload):
        return payload
    return None


def validate_source_history(rows, maximum, tail, *, plain_root=None, grep_root=None, search_root=None):
    readers = set(SOURCE_READERS)
    if plain_root is not None:
        readers.add(PLAIN_READER)
    if grep_root is not None:
        readers.add("grep")
    if search_root is not None:
        readers.add(SEARCH)
    if not isinstance(rows, list) or len(rows) > maximum:
        raise ValueError("Invalid Darwin source history")
    previous = 0
    for row in rows:
        if (not isinstance(row, dict)
                or row.keys() != ({"iteration", "call", "tool", "through", "digest", "cursors"}
                                  | ({"source_root"} if row.get("tool") == SEARCH else set()))
                or type(row["iteration"]) is not int or row["iteration"] <= previous
                or not isinstance(row["call"], str) or not row["call"]
                or not isinstance(row["tool"], str) or row["tool"] not in readers
                or type(row["through"]) is not int or not 0 < row["through"] <= tail
                or not isinstance(row["digest"], str) or not _DIGEST.fullmatch(row["digest"])
                or not isinstance(cursors := row["cursors"], list) or not cursors):
            raise ValueError("Invalid Darwin source occurrence")
        if row["tool"] == PLAIN_READER:
            if len(cursors) != 1 or not _valid_plain_cursor(cursors[0], plain_root):
                raise ValueError("Invalid Darwin whole-file source observation")
        elif row["tool"] == "grep":
            if not all(_valid_grep_cursor(cursor, grep_root) for cursor in cursors):
                raise ValueError("Invalid Darwin grep source observation")
        elif row["tool"] == SEARCH:
            validate_search_coordinates(cursors, row["source_root"], search_root)
        elif (len(cursors) > READ_FILE_RANGES_LIMIT or (row["tool"] == "read_file_lines" and len(cursors) != 1)
              or not any(cursors) or any(cursor is not None and not _valid_cursor(cursor) for cursor in cursors)):
            raise ValueError("Invalid Darwin numbered source observation")
        previous = row["iteration"]


class DarwinSourceHistory:
    def __init__(self, recording, tools, retained, *, live_readers=()):
        from wairu.sessions.darwin_source_guidance import workspace_read_resolver
        from wairu.sessions.tool_dispatch import _is_builtin_code_tool, _is_builtin_whole_file_reader

        self._recording = recording
        self._retained = retained
        self._root = Path(recording.writer.workspace)
        config = recording.opening["darwin_config"]
        grep_enabled = config.get(GREP_SOURCE_POLICY) is True
        self._readers = {
            tool.name for tool in tools if (tool.name in SOURCE_READERS or (grep_enabled and tool.name == "grep"))
            and is_observation_reader(tool, workspace_searches=grep_enabled)
        }
        self.plain_enabled = config.get(PLAIN_SOURCE_POLICY) is True and any(
            tool.name == PLAIN_READER and _is_builtin_whole_file_reader(tool) for tool in tools
        )
        if self.plain_enabled:
            self._readers.add(PLAIN_READER)
        live_readers = tuple(live_readers)
        self._limits = config.get(LIVE_SOURCE_LIMITS)
        self._resolvers = {
            tool.name: resolver for tool in live_readers
            if tool.name in self._readers and (resolver := workspace_read_resolver(tool)) is not None
        }
        self._workspace_search = next((
            tool.handler.__self__ for tool in live_readers
            if tool.name == SEARCH and tool.idempotent and not tool.requires_approval and tool.execution_target != "remote"
            and _is_builtin_code_tool(tool, SEARCH)
            and tool.handler.__self__.allows_saved_workspace_excerpt(self._root, None)
        ), None) if config.get(SEARCH_POLICY) is True and "read_file_lines" in self._resolvers else None
        if self._workspace_search is not None:
            self._readers.add(SEARCH)
        self._live_revisions = {}
        self._live_searches = {}
        self._superseded_edges = set()
        self._source_revisions = {}
        self._resend_sources = {}
        self.resend_source_drift = False
        rows = recording.extra.get(SOURCE_HISTORY, ())
        self._reads = {row["iteration"]: row for row in rows if row["tool"] in self._readers}
        withhold = withhold_unverified_history(config, live_checks=bool(self._limits))
        self._restored_reads = frozenset(self._reads) if withhold else frozenset()
        self._unverified_paths = set()
        # Filter a full saved page before applying the model's history excerpt limit.
        self._search_results = {}
        if self._readers & {"grep", SEARCH}:
            for summary in (recording.extra.get("state") or {}).get("iterations", ()):
                number = summary["iteration_number"]
                result = summary.get("tool_result") or {}
                if (self._reads.get(number, {}).get("tool") in {"grep", SEARCH} and not result.get("truncated")
                        and isinstance(content := result.get("content"), str)):
                    self._search_results[number] = content
        self._pending_plain = None
        self._cache_tail = None
        self._latest = {}

    @property
    def checks_live_sources(self):
        return bool(self._limits and (self._resolvers or self._restored_reads))

    def bind_plain(self, state, call, result, source):
        """Bind the local reader's bytes to the result returned by ToolManager."""
        iteration = state.current_iteration if state is not None else None
        action = iteration.think_output.proposed_action if iteration and iteration.think_output else None
        if (not self.plain_enabled or action != call or result.is_error or result.tool_call_id != call.id
                or not _valid_plain_cursor(source, self._root)):
            return None
        self._pending_plain = {
            "iteration": iteration.iteration_number, "call": call.id, "tool": PLAIN_READER,
            "through": self._recording.writer.tail, "digest": contract_digest(result.content), "cursors": [source],
        }
        return self._pending_plain

    def restore_plain(self, row):
        self._pending_plain = row

    def observe(self, state):
        """Record coordinates at the completed native iteration, without adding source text."""
        if not state.iterations:
            return {}
        iteration = state.iterations[-1]
        action = iteration.think_output.proposed_action if iteration.think_output else None
        output = iteration.act_output
        number = iteration.iteration_number
        if number in self._reads or output is None or not output.success:
            return {}
        result = output.tool_result
        row = self._read_receipt(number, action, result)
        if action is not None and action.name == PLAIN_READER:
            self._pending_plain = None
        if row is None:
            return {}
        self._reads[number] = row
        if action.name in {"grep", SEARCH}:
            self._search_results[number] = result.content
            if len(self._search_results) > self._retained:
                del self._search_results[next(iter(self._search_results))]
        # Live history can retain more turns than the configured snapshot.
        return {SOURCE_HISTORY: list(self._reads.values())[-self._retained:]}

    def _read_receipt(self, number, action, result):
        if action is None or action.name not in self._readers or result.is_error or result.tool_call_id != action.id:
            return None
        digest = contract_digest(result.content)
        if action.name == PLAIN_READER:
            row = self._pending_plain
            return row if row and (row["iteration"], row["call"], row["digest"]) == (number, action.id, digest) else None
        if (payload := decode_read_payload(result.content)) is None:
            return None
        search = {}
        if action.name == SEARCH:
            cursors, source = search_coordinates(payload, self._root)
            search["source_root"] = source
        elif action.name == "grep":
            cursors = grep_source_cursors(payload, self._root)
        else:
            cursors = _cursors(action.name, payload)
        if not any(cursors):
            return None
        return {"iteration": number, "call": action.id, "tool": action.name, "through": self._recording.writer.tail,
                "digest": digest, "cursors": list(cursors), **search}

    def _allowed_live_read(self, name, relative):
        if name == SEARCH:
            return (self._workspace_search is not None
                    and self._workspace_search.allows_saved_workspace_excerpt(self._root, relative)
                    and self._allowed_live_read("read_file_lines", relative))
        resolver = self._resolvers.get(name)
        target = self._root / relative
        try:
            return resolver is not None and Path.cwd().resolve() == self._root and resolver(str(target)) == target
        except (OSError, RuntimeError, ValueError):
            return False

    def _snapshot_sources(self, reads, *, restored=False):
        checks = LiveSourceChecks(self._root, self._limits, self._allowed_live_read)
        revisions, superseded, searches = {}, set(), {}
        for read in reads:
            observed = {}
            cursors = read["cursors"]
            if read["tool"] == SEARCH:
                hits = {hit["rank"]: hit for hit in cursors}
                if update := observe_verified_search(checks, hits, read["source_root"]):
                    searches[read["iteration"]] = update
                cursors = [hit["next_read"] for hit in cursors]
            for cursor in cursors:
                if not cursor or not _valid_grep_cursor({key: cursor[key] for key in ("path", "expected_revision")}, self._root):
                    continue
                path = Path(cursor["path"])
                revision = checks.revision(read["tool"], path.relative_to(self._root).as_posix())
                if revision == "unavailable":
                    if restored and read["iteration"] in self._restored_reads:
                        observed[cursor["path"]] = revision
                else:
                    observed[cursor["path"]] = revision
                    if revision != cursor["expected_revision"]:
                        superseded.add(cursor["path"])
            if observed:
                revisions[read["iteration"]] = observed
        return revisions, superseded, searches

    def _check_read_scope(self, state, revisions, superseded, searches, *, newly_unverified=False):
        current = {path: revision for row in revisions.values() for path, revision in row.items()
                   if revision != "unavailable"}
        edges = {(number, rank, position) for number, update in searches.items() for rank, position in update.positions}
        if newly_unverified or edges - self._superseded_edges or any(
            self._source_revisions.get(path) != revision for path, revision in current.items()
            if path in self._source_revisions or path in superseded
        ):
            state.invalidate_workspace_reads()
        self._superseded_edges.update(edges)
        return current

    async def prepare(self, state, iteration_numbers):
        self._resend_sources.clear()
        self.resend_source_drift = False
        reads = [self._reads[number] for number in reversed(iteration_numbers) if number in self._reads]
        if not reads:
            self._live_revisions = {}
            self._live_searches = {}
            self._source_revisions = {}
            self._unverified_paths.clear()
            return
        revisions, superseded, searches = await asyncio.to_thread(self._snapshot_sources, reads, restored=True)
        unverified = {(number, path) for number, row in revisions.items()
                      for path, revision in row.items() if revision == "unavailable"}
        newly_unverified = bool(unverified - self._unverified_paths)
        self._unverified_paths = unverified
        self._source_revisions = self._check_read_scope(
            state, revisions, superseded, searches, newly_unverified=newly_unverified,
        )
        self._live_revisions = revisions
        self._live_searches = searches

    def resend_sources(self):
        return [self._resend_sources[path] for path in sorted(self._resend_sources)]

    def check_resend_sources(self, sources):
        checks = LiveSourceChecks(self._root, self._limits, self._allowed_live_read)
        for source in sources:
            if (state := checks.state(source["tool"], source["path"], source["revision"])) != "current":
                return {"path": source["path"], "state": state}
        return None

    async def project_observation(self, state, iteration, bound):
        """Recheck the pending ACT result before its observation is reflected to the model."""
        action = iteration.think_output.proposed_action
        result = iteration.act_output.tool_result
        if (read := self._read_receipt(iteration.iteration_number, action, result)) is None:
            return None
        revisions, superseded, searches = await asyncio.to_thread(self._snapshot_sources, (read,))
        if not superseded and not searches:
            return None
        summary = {"tool_result": {"content": result.content}}
        projected = self._project_read(summary, summary["tool_result"], read, {}, revisions.get(read["iteration"], {}),
                                       bound, search=searches.get(read["iteration"]))
        if projected is not summary:
            self._source_revisions.update(self._check_read_scope(state, revisions, superseded, searches))
            return projected["tool_result"]["content"]
        return None

    def _confirmed_edits(self):
        recording = self._recording
        if recording.writer.tail != self._cache_tail:
            root = Path(recording.writer.workspace)
            sequences = recording.file_edit_sequences
            self._latest = latest_native_revisions(
                ({**image, "path": str(root / image["path"])}, sequences[effect], image.get("size"))
                for effect, (images, state) in sorted(recording.file_edit_receipts.items(), key=lambda row: sequences[row[0]])
                if state == "succeeded"
                for image in images
            )
            self._cache_tail = recording.writer.tail
        return self._latest

    def project(self, summary, bound):
        read = self._reads.get(summary.get("iteration_number"))
        action, result = summary.get("action") or {}, summary.get("tool_result") or {}
        if (not read or action.get("id") != read["call"] or result.get("tool_call_id") != read["call"]
                or action.get("name") != read["tool"] or not result.get("execution_success") or result.get("is_error")):
            return summary
        current = self._confirmed_edits()
        live = self._live_revisions.get(read["iteration"], {})
        if (read["tool"] in _RESEND_READERS and
                (self._recording.pins_plan_and_decision_requests or self._recording.pins_headless_stream_requests)):
            for cursor in read["cursors"]:
                if not cursor or (observed := live.get(cursor["path"])) is None:
                    continue
                if observed != cursor["expected_revision"]:
                    self.resend_source_drift = True
                else:
                    path = Path(cursor["path"]).relative_to(self._root).as_posix()
                    self._resend_sources[path] = {"tool": read["tool"], "path": path, "revision": observed}
        return self._project_read(summary, result, read, current, live, bound,
                                  search=self._live_searches.get(read["iteration"]))

    def _project_read(self, summary, result, read, current, live, bound, *, search=None):
        cursors, tool = read["cursors"], read["tool"]
        unverified = "unavailable" in live.values()
        if tool == "grep":
            raw = self._search_results.get(read["iteration"], result.get("content", ""))
            return _project_grep(summary, result, read, raw, current, bound, live=live)
        if tool == SEARCH:
            if search is None:
                return summary
            raw = self._search_results.get(read["iteration"], result.get("content", ""))
            report = decode_read_payload(raw) if contract_digest(raw) == read["digest"] else None
            return _project_summary(summary, result, render_search_update(search, report, bound), bound,
                                    source="workspace search")
        markers = [_cursor_marker(cursor, read["through"], current, live) if cursor else None for cursor in cursors]
        if not any(markers):
            return summary
        if tool != "read_file_ranges":
            return _project_summary(summary, result, json_line(markers[0]), bound, source="file",
                                    unverified=unverified)
        fallback = {"results": [marker or ({"read_again": cursor} if cursor else {"range_result_unavailable": True})
                                for cursor, marker in zip(cursors, markers, strict=True)]}
        text = json_line(fallback)
        raw = result.get("content", "")
        if contract_digest(raw) == read["digest"] and (payload := decode_read_payload(raw)) is not None:
            projected = {**payload, "results": [marker or page for page, marker in zip(payload["results"], markers, strict=True)]}
            if len(rendered := json_line(projected)) <= bound:
                text = rendered
        return _project_summary(summary, result, text, bound, source="numbered", unverified=unverified)


def _cursor_marker(cursor, through, current, live):
    path, revision = cursor["path"], cursor["expected_revision"]
    if path in live:
        observed = live[path]
        if observed == revision:
            return None
        if observed == "missing":
            return {"source_revision_superseded": True, "source_state": "missing", "path": path}
        if observed == "unavailable":
            return {"source_state": "unavailable", "path": path}
        return {"source_revision_superseded": True, "read_current": {"path": path, "expected_revision": observed}}
    retired = retire_whole_file_source(Path(path), revision, through, current)
    return retired[0] if retired else None


def _project_grep(summary, result, read, raw, current, bound, *, live=None):
    payload = decode_read_payload(raw) if contract_digest(raw) == read["digest"] else None
    live = live or {}
    unverified = "unavailable" in live.values()
    projected = project_grep_sources(read["cursors"], payload, read["through"], current, live, bound=bound,
                                     unverified=unverified)
    if projected is None:
        return summary
    return _project_summary(summary, result, json_line(projected), bound, source="grep", unverified=unverified)


def project_grep_sources(cursors, payload, through, current, live, *, bound=None, unverified=False):
    """Keep unchanged matches and drop the continuation of a superseded page."""
    superseded, retained = {}, []
    for cursor in cursors:
        path, revision = cursor["path"], cursor["expected_revision"]
        if marker := _cursor_marker(cursor, through, current, live):
            superseded[path, revision] = marker if "read_current" in marker else {"path": path, **marker}
        else:
            retained.append(cursor)
    if not superseded:
        return None

    # The old continuation depends on the original ordered match prefix.
    affected = list(superseded.values())
    if unverified:
        metadata = {"source_verification_incomplete": True, "unverified_or_superseded_files": affected,
                    "rerun_search": True}
    elif bound is not None:
        # Preserve the existing recorded foreground encoding on replay.
        metadata = {"superseded_files": affected, "rerun_search": True}
    else:
        metadata = {"rerun_search": True, "superseded_files": affected}
    if payload is not None:
        field, rows = _grep_rows(payload)
        kept = [row for row in rows if (row["file"], row["revision"]) not in superseded]
        count = sum(len(row["matches"]) for row in kept) if field == "files" else len(kept)
        projected = {**metadata, field: kept, "count": count}
        if "read_defaults" in payload:
            projected["read_defaults"] = payload["read_defaults"]
        if bound is None or len(json_line(projected)) <= bound:
            return projected
    fallback = metadata | {"read_again": retained}
    if bound is not None and len(json_line(fallback)) > bound:
        return _bounded_grep_coordinates(affected, retained, bound, unverified=unverified)
    return fallback


def _bounded_grep_coordinates(affected, retained, bound, *, unverified=False):
    state = "source_verification_incomplete" if unverified else "source_revision_superseded"
    files = "unverified_or_superseded_files" if unverified else "superseded_files"
    signal = {state: True, "rerun_search": True}
    summary = {**signal, files: [], "read_again": [], "omitted_file_coordinates": True}
    remaining = bound - len(json_line(summary))
    if remaining <= 0:
        return signal
    for field, candidates in ((files, affected), ("read_again", retained)):
        selected = summary[field]
        for cursor in candidates:
            size = len(json_line(cursor)) + bool(selected)
            if size <= remaining:
                selected.append(cursor)
                remaining -= size
    return summary


def _project_summary(summary, result, text, bound, *, source, unverified=False):
    truncated = len(text) > bound
    if unverified and truncated:
        # Keep a complete marker even when long paths cannot fit. The action still identifies the original tool.
        marker = json_line({"source_verification_incomplete": True})
        text = marker if len(marker) <= bound else ""
    observation = summary.get("observation")
    if observation is not None:
        note = f"The working copy superseded {source} evidence. The tool result carries the available read coordinates."
        if unverified:
            note = "Some source revisions could not be checked. Reopen the affected evidence before relying on it."
        observation = {**observation, "content": note[:bound], "truncated": len(note) > bound,
                       "matches_expectation": None, "insights": [], "follow_up_needed": True}
    reflection = summary.get("reflection")
    if reflection is not None:
        reflection = {**reflection, "next_focus": None}
    return {**summary, "tool_result": {**result, "content": text[:bound], "truncated": truncated},
            "observation": observation, "reflection": reflection}
