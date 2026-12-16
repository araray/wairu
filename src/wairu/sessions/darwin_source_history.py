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
)

SOURCE_HISTORY = "numbered_source_history"
SOURCE_POLICY = "retire_stale_tool_sources"
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CURSOR_INTS = {"offset": 1, "column_offset": 0, "limit": 1, "max_chars": 1}


def source_history_enabled(config, cycle):
    enabled = config.get(SOURCE_POLICY, True)
    if type(enabled) is not bool:
        raise ValueError(f"[wairu.darwin].{SOURCE_POLICY} must be a boolean")
    return enabled and callable(getattr(cycle, "with_history_summary_projection", None))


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


def validate_source_history(rows, maximum, tail):
    if not isinstance(rows, list) or len(rows) > maximum:
        raise ValueError("Invalid Darwin numbered source history")
    previous = 0
    for row in rows:
        if (not isinstance(row, dict)
                or row.keys() != {"iteration", "call", "tool", "through", "digest", "cursors"}
                or type(row["iteration"]) is not int or row["iteration"] <= previous
                or not isinstance(row["call"], str) or not row["call"]
                or not isinstance(row["tool"], str) or row["tool"] not in SOURCE_READERS
                or type(row["through"]) is not int or not 0 < row["through"] <= tail
                or not isinstance(row["digest"], str) or not _DIGEST.fullmatch(row["digest"])
                or not isinstance(cursors := row["cursors"], list) or not 1 <= len(cursors) <= READ_FILE_RANGES_LIMIT
                or (row["tool"] == "read_file_lines" and len(cursors) != 1)
                or not any(cursors) or any(cursor is not None and not _valid_cursor(cursor) for cursor in cursors)):
            raise ValueError("Invalid Darwin numbered source occurrence")
        previous = row["iteration"]


class DarwinSourceHistory:
    def __init__(self, recording, tools, retained):
        self._recording = recording
        self._retained = retained
        self._readers = {tool.name for tool in tools if tool.name in SOURCE_READERS and is_observation_reader(tool)}
        rows = recording.extra.get(SOURCE_HISTORY, ())
        self._reads = {row["iteration"]: row for row in rows if row["tool"] in self._readers}
        self._cache_tail = None
        self._latest = {}

    def observe(self, state):
        """Record coordinates at the completed native iteration, without adding source text."""
        if not state.iterations:
            return {}
        iteration = state.iterations[-1]
        action = iteration.think_output.proposed_action if iteration.think_output else None
        output = iteration.act_output
        number = iteration.iteration_number
        if (action is None or action.name not in self._readers or output is None or not output.success
                or (result := output.tool_result).is_error or result.tool_call_id != action.id
                or (payload := _decode(result.content)) is None
                or not any(cursors := _cursors(action.name, payload))):
            return {}
        self._reads[number] = {
            "iteration": number, "call": action.id, "tool": action.name,
            "through": self._recording.writer.tail, "digest": contract_digest(result.content), "cursors": list(cursors),
        }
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
        current = {path: edit for path, edit in self._confirmed_edits().items() if edit[1] > read["through"]}
        if not current:
            return summary
        cursors, tool = read["cursors"], read["tool"]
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
        observation = summary.get("observation")
        if observation is not None:
            note = "A later approved edit superseded numbered source. The tool result carries the current read coordinates."
            observation = {**observation, "content": note[:bound], "truncated": len(note) > bound, "insights": []}
        return {**summary, "tool_result": {**result, "content": text[:bound], "truncated": len(text) > bound},
                "observation": observation}
