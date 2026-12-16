"""Project superseded native reads out of recorded foreground Darwin history."""

import json
import re
from ast import literal_eval
from pathlib import Path

from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT, numbered_page_handoff
from wairu.sessions.darwin_read_observation import SOURCE_READERS, is_observation_reader
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_source_retirement import (
    latest_native_revisions,
    retire_native_read_payload,
    retire_whole_file_source,
)

SOURCE_HISTORY = "numbered_source_history"
SOURCE_POLICY = "retire_stale_tool_sources"
PLAIN_SOURCE_POLICY = "retire_whole_file_sources"
GREP_SOURCE_POLICY = "retire_grep_sources"
PLAIN_READER = "read_file"
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CURSOR_INTS = {"offset": 1, "column_offset": 0, "limit": 1, "max_chars": 1}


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


def _decode(text):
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


def _grep_cursors(payload, root):
    _, rows = _grep_rows(payload)
    files = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cursor = {"path": row.get("file"), "expected_revision": row.get("revision")}
        if _valid_grep_cursor(cursor, root):
            files.setdefault((cursor["path"], cursor["expected_revision"]), cursor)
    return list(files.values())


def validate_source_history(rows, maximum, tail, *, plain_root=None, grep_root=None):
    readers = set(SOURCE_READERS)
    if plain_root is not None:
        readers.add(PLAIN_READER)
    if grep_root is not None:
        readers.add("grep")
    if not isinstance(rows, list) or len(rows) > maximum:
        raise ValueError("Invalid Darwin source history")
    previous = 0
    for row in rows:
        if (not isinstance(row, dict)
                or row.keys() != {"iteration", "call", "tool", "through", "digest", "cursors"}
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
        elif (len(cursors) > READ_FILE_RANGES_LIMIT or (row["tool"] == "read_file_lines" and len(cursors) != 1)
              or not any(cursors) or any(cursor is not None and not _valid_cursor(cursor) for cursor in cursors)):
            raise ValueError("Invalid Darwin numbered source observation")
        previous = row["iteration"]


class DarwinSourceHistory:
    def __init__(self, recording, tools, retained):
        from wairu.sessions.tool_dispatch import _is_builtin_whole_file_reader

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
        rows = recording.extra.get(SOURCE_HISTORY, ())
        self._reads = {row["iteration"]: row for row in rows if row["tool"] in self._readers}
        # Filter a full saved page before applying the model's history excerpt limit.
        self._grep_results = {}
        if "grep" in self._readers:
            for summary in (recording.extra.get("state") or {}).get("iterations", ()):
                number = summary["iteration_number"]
                result = summary.get("tool_result") or {}
                if (self._reads.get(number, {}).get("tool") == "grep" and not result.get("truncated")
                        and isinstance(content := result.get("content"), str)):
                    self._grep_results[number] = content
        self._pending_plain = None
        self._cache_tail = None
        self._latest = {}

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
        if (number in self._reads or action is None or action.name not in self._readers or output is None
                or not output.success or (result := output.tool_result).is_error or result.tool_call_id != action.id):
            return {}
        observed = contract_digest(result.content)
        if action.name == PLAIN_READER:
            row, self._pending_plain = self._pending_plain, None
            if not row or (row["iteration"], row["call"], row["digest"]) != (number, action.id, observed):
                return {}
        else:
            if (payload := _decode(result.content)) is None:
                return {}
            cursors = _grep_cursors(payload, self._root) if action.name == "grep" else _cursors(action.name, payload)
            if not any(cursors):
                return {}
            row = {"iteration": number, "call": action.id, "tool": action.name, "through": self._recording.writer.tail,
                   "digest": observed, "cursors": list(cursors)}
        self._reads[number] = row
        if action.name == "grep":
            self._grep_results[number] = result.content
            if len(self._grep_results) > self._retained:
                del self._grep_results[next(iter(self._grep_results))]
        # Live history can retain more turns than the configured snapshot.
        return {SOURCE_HISTORY: list(self._reads.values())[-self._retained:]}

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
        cursors, tool = read["cursors"], read["tool"]
        if tool == PLAIN_READER:
            source = cursors[0]
            replacement = retire_whole_file_source(Path(source["path"]), source["expected_revision"], read["through"], current)
            return _project_summary(summary, result, json_line(replacement[0]), bound, source="file") if replacement else summary
        current = {path: edit for path, edit in current.items() if edit[1] > read["through"]}
        if not current:
            return summary
        if tool == "grep":
            raw = self._grep_results.get(read["iteration"], result.get("content", ""))
            return _project_grep(summary, result, read, raw, current, bound)
        compact = cursors[0] if tool == "read_file_lines" else {"results": cursors}
        fallback, retired = retire_native_read_payload(tool, compact, current, live_cursor=True)
        if not retired:
            return summary
        if tool == "read_file_ranges":
            fallback = {"results": [
                {"read_again": page} if page and "expected_revision" in page else page or {"range_result_unavailable": True}
                for page in fallback["results"]
            ]}
        text = json_line(fallback)
        raw = result.get("content", "")
        if contract_digest(raw) == read["digest"] and (payload := _decode(raw)) is not None:
            projected, _ = retire_native_read_payload(tool, payload, current, live_cursor=True)
            if len(rendered := json_line(projected)) <= bound:
                text = rendered
        return _project_summary(summary, result, text, bound, source="numbered")


def _project_grep(summary, result, read, raw, current, bound):
    superseded, retained = {}, []
    for cursor in read["cursors"]:
        path, revision = cursor["path"], cursor["expected_revision"]
        replacement = retire_whole_file_source(Path(path), revision, read["through"], current)
        if replacement:
            marker, _ = replacement
            superseded[path, revision] = marker if "read_current" in marker else {"path": path, **marker}
        else:
            retained.append(cursor)
    if not superseded:
        return summary

    # The old continuation depends on the original ordered match prefix.
    affected = list(superseded.values())
    metadata = {"superseded_files": affected, "rerun_search": True}
    if contract_digest(raw) == read["digest"] and (payload := _decode(raw)) is not None:
        field, rows = _grep_rows(payload)
        kept = [row for row in rows if (row["file"], row["revision"]) not in superseded]
        count = sum(len(row["matches"]) for row in kept) if field == "files" else len(kept)
        projected = {**metadata, field: kept, "count": count}
        if "read_defaults" in payload:
            projected["read_defaults"] = payload["read_defaults"]
        if len(rendered := json_line(projected)) <= bound:
            return _project_summary(summary, result, rendered, bound, source="grep")
    fallback = json_line(metadata | {"read_again": retained})
    if len(fallback) > bound:
        fallback = _bounded_grep_coordinates(affected, retained, bound)
    return _project_summary(summary, result, fallback, bound, source="grep")


def _bounded_grep_coordinates(affected, retained, bound):
    signal = {"source_revision_superseded": True, "rerun_search": True}
    summary = {**signal, "superseded_files": [], "read_again": [], "omitted_file_coordinates": True}
    remaining = bound - len(json_line(summary))
    if remaining <= 0:
        return json_line(signal)
    for field, candidates in (("superseded_files", affected), ("read_again", retained)):
        selected = summary[field]
        for cursor in candidates:
            size = len(json_line(cursor)) + bool(selected)
            if size <= remaining:
                selected.append(cursor)
                remaining -= size
    return json_line(summary)


def _project_summary(summary, result, text, bound, *, source):
    observation = summary.get("observation")
    if observation is not None:
        note = f"A later approved edit superseded {source} source. The tool result carries the current read coordinates."
        observation = {**observation, "content": note[:bound], "truncated": len(note) > bound, "insights": []}
    return {**summary, "tool_result": {**result, "content": text[:bound], "truncated": len(text) > bound},
            "observation": observation}
