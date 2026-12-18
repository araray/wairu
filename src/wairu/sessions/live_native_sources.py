"""Keep verified native file feedback current without rewriting its receipt."""

import json
from pathlib import Path

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.summary_live_sources import (
    LiveSourceChecks,
    _relative_path,
    _revision,
    cursor_matches_observation,
)
from wairu.sessions.swarm_source_retirement import (
    native_numbered_feedback,
    native_whole_file_feedback,
)


class LiveNativeSources:
    def __init__(self, turn, allowed):
        self.turn = turn
        self.root = Path(turn.workspace)
        self.checks = LiveSourceChecks(self.root, turn.opened["recent_live_source_limits"], allowed)
        self.retired = {}

    def _replace(self, tool, path, revision, sequence):
        if not _revision(revision):
            return None
        observed = self.checks.revision(tool, path)
        if observed in (revision, "unavailable"):
            return None
        self.retired.setdefault(str(sequence), {})[path] = observed
        absolute = str(self.root / path)
        if observed == "missing":
            return {"source_revision_superseded": True, "source_state": "missing", "path": absolute}
        return {"source_revision_superseded": True,
                "read_current": {"path": absolute, "expected_revision": observed}}

    def _page(self, tool, page, sequence):
        if not isinstance(page, dict) or not isinstance(path := page.get("path"), str):
            return None
        target = Path(path)
        if target.is_relative_to(self.root):
            return self._replace(tool, target.relative_to(self.root).as_posix(), page.get("revision"), sequence)
        return None

    def _projections(self, messages, selected, prior, session_id=None):
        from llmcore.context import ToolResultProjection, history_handoff_digest

        projected = {row.message_id: row for row in prior}
        selected = set(selected)

        def replace(message, payload):
            original = message if session_id is None else message.model_copy(update={"session_id": session_id})
            projected[message.id] = ToolResultProjection(message.id, history_handoff_digest((original,)), json_line(payload))

        for message, tool, sequence in native_numbered_feedback(self.turn, messages):
            if message.id not in selected:
                continue
            payload = json.loads(message.content)
            if tool == "read_file_lines":
                if marker := self._page(tool, payload, sequence):
                    replace(message, marker)
                continue
            pages = payload.get("results")
            if not isinstance(pages, list):
                continue
            markers = [self._page(tool, page, sequence) for page in pages]
            if any(markers):
                if existing := projected.get(message.id):
                    payload = json.loads(existing.text)
                replace(message, {**payload, "results": [marker or page for marker, page in
                                                         zip(markers, payload["results"], strict=True)]})
        if self.turn.opened.get("whole_file_source_history") is True:
            for message, source, sequence in native_whole_file_feedback(self.turn, messages):
                if message.id not in selected:
                    continue
                if marker := self._replace("read_file", source["path"], source["revision"], sequence):
                    replace(message, marker)
        return tuple(projected.values())

    def staged(self, step, options, session_id):
        """Pair the staged echo with the original proposal before matching receipts."""
        messages = options.get("extra_messages")
        required = options.get("required_tool_result_ids")
        prior = options.get("required_staged_tool_result_projections", ())
        if not messages or not required or not (request := self.turn.steps.get(step - 1, {}).get("request_id")):
            return prior
        assistant, *results = messages
        return self._projections([assistant.model_copy(update={"id": request}), *results], required, prior, session_id)

    def history(self, messages, options):
        excluded = {message.id for message in options.get("extra_messages") or ()}
        excluded.update(options.get("required_tool_result_ids") or ())
        for key in ("history_handoff", "active_history_handoff"):
            if handoff := options.get(key):
                excluded.update(handoff.source_message_ids)
        selected = {message.id for message in messages if message.role == "tool"} - excluded
        return self._projections(messages, selected, options.get("tool_result_projections", ()))


def valid_live_retirement(record, turn, step):
    """Check the attribution against historical receipts without touching the current filesystem."""
    if not isinstance(record, dict) or not record:
        return False
    limits = turn.opened["recent_live_source_limits"]
    reads = {str(turn.result_sequences[key]): row["result"] for key, row in turn.results.items()
             if row["step"] < step and row.get("executed") is True and row["result"].get("success") is True
             and (row["result"].get("file_page") is True or row["result"].get("compact_range_feedback") is True
                  or (turn.opened.get("whole_file_source_history") and row["result"].get("local_text_observation")))}
    root, paths = Path(turn.workspace), set()
    for sequence, affected in record.items():
        if sequence not in reads or not isinstance(affected, dict) or not affected:
            return False
        for path, observed in affected.items():
            if (not _relative_path(path) or not (observed == "missing" or _revision(observed))
                    or not cursor_matches_observation(root, {"path": path, "expected_revision": observed}, reads[sequence])):
                return False
            paths.add(path)
    return len(paths) <= limits["paths"]
