"""Prepare current worktree evidence without changing recorded model phases."""

import asyncio
import json
import re
from itertools import chain
from pathlib import Path

from wairu.sessions.darwin_source_history import (
    GREP_SOURCE_POLICY,
    grep_source_cursors,
    project_grep_sources,
    saved_grep_payload,
)
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_bytes
from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.summary_live_sources import LiveSourceChecks
from wairu.sessions.swarm_source_retirement import _archive_tool_quotes, _object, archived_numbered_source_paths
from wairu.sessions.worktree_read_context import native_numbered_pages

LIVE_SOURCE_LIMITS = "live_source_limits"
LIVE_SOURCE_OWNED_FIRST = "source_live_prefer_owned_paths"
LIVE_SOURCE_RECEIPT = "darwin_live_source_revisions"
VERIFY_RETRY_SOURCES = "verify_retry_source_revisions"
OPENING_SOURCE_REVISIONS = "darwin_opening_source_revisions"
ARCHIVE_SOURCE_REFRESH = "darwin_archive_source_refresh"
VERIFY_OPENING_ARCHIVES = "darwin_verify_opening_archives"
ARCHIVED_GREP_SOURCE_POLICY = "retire_archived_grep_sources"
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")


def _source_coordinates(saved, root, grep):
    for _, page in native_numbered_pages(saved):
        if isinstance(page, dict):
            yield page.get("path"), page.get("revision")
    if grep and (payload := saved_grep_payload(saved)):
        for cursor in grep_source_cursors(payload, root):
            yield cursor["path"], cursor["expected_revision"]


def _recorded_paths(turn, step):
    root = turn.worker.checkout.root
    grep = turn.worker.engine.get(GREP_SOURCE_POLICY, False)
    for saved in reversed(turn.results.values()):
        if saved["step"] >= step:
            continue
        for path, revision in _source_coordinates(saved, root, grep):
            if (not isinstance(path, str) or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
                    or not (target := Path(path)).is_relative_to(root)):
                continue
            relative = target.relative_to(root).as_posix()
            if (valid_saved_text_source(relative) and "\\" not in relative and ":" not in relative
                    and ".git" not in relative.lower().split("/")):
                yield saved["result"]["tool_name"], relative


def _owned_archive_paths(text, checkout):
    for reader, path in archived_numbered_source_paths(text):
        if checkout.owns(path):
            relative = path.relative_to(checkout.root).as_posix()
            if valid_saved_text_source(relative) and "\\" not in relative and ":" not in relative:
                yield reader, relative


def _archived_grep_quotes(lines, root):
    for position, tool, _, quote in _archive_tool_quotes(lines, None):
        if tool != "grep":
            continue
        payload = _object(quote.get("text"))
        if "error" in payload:
            continue
        cursors = [cursor for cursor in grep_source_cursors(payload, root)
                   if _valid_archive_path(Path(cursor["path"]).relative_to(root).as_posix())]
        if cursors:
            yield position, quote, payload, cursors


def _valid_archive_path(path):
    return valid_saved_text_source(path) and "\\" not in path and ":" not in path and ".git" not in path.lower().split("/")


def _archive_grep_paths(text, root):
    return tuple(dict.fromkeys(Path(cursor["path"]).relative_to(root).as_posix()
                               for _, _, _, cursors in _archived_grep_quotes(text.split("\n"), root)
                               for cursor in cursors))


def _follow_grep_paths(turn):
    engine = turn.worker.engine
    if engine.get(ARCHIVED_GREP_SOURCE_POLICY) and (history := engine.get("follow_history")):
        return _archive_grep_paths(history["text"], turn.worker.checkout.root)
    return ()


def _admitted_archive_paths(turn):
    opening = turn.opened or {}
    if not opening.get(ARCHIVE_SOURCE_REFRESH):
        return set()
    paths = set(opening.get(OPENING_SOURCE_REVISIONS, ()))
    if history := turn.worker.engine.get("follow_history"):
        paths.update(path for _, path in _owned_archive_paths(history["text"], turn.worker.checkout))
    paths.update(_follow_grep_paths(turn))
    return paths


def valid_live_source_receipt(turn, step, revisions, limits):
    if not isinstance(revisions, dict) or len(revisions) > limits["paths"]:
        return False
    if not revisions:
        return True
    if turn.worker.checkout is None:
        return False
    paths = {path for _, path in _recorded_paths(turn, step)}
    if step or turn.opened.get(VERIFY_OPENING_ARCHIVES):
        paths.update(_admitted_archive_paths(turn))
    else:
        paths.update(_follow_grep_paths(turn))
    return all(path in paths and isinstance(revision, str) and (revision == "missing" or _REVISION.fullmatch(revision))
               for path, revision in revisions.items())


def valid_opening_source_revisions(turn, revisions):
    worker = turn.worker
    engine = worker.engine or {}
    limits = engine.get(LIVE_SOURCE_LIMITS)
    return (
        turn.iteration > 0 and worker.checkout is not None and engine.get("turn_history") and limits
        and isinstance(revisions, dict) and len(revisions) <= limits["paths"]
        and all(_valid_archive_path(path)
                and (engine.get(ARCHIVED_GREP_SOURCE_POLICY) or worker.checkout.owns(worker.checkout.root / path))
                and isinstance(revision, str)
                and (revision == "missing" or _REVISION.fullmatch(revision)) for path, revision in revisions.items())
    )


def can_refresh_archives(worker, opening_revisions):
    engine = worker.engine or {}
    return bool(worker.checkout is not None and engine.get(LIVE_SOURCE_LIMITS)
                and (opening_revisions is not None or engine.get("follow_history")))


def can_verify_opening_archives(worker):
    engine = worker.engine or {}
    return bool(engine.get(VERIFY_RETRY_SOURCES) and engine["descriptor"].get("project_history_context"))


class WorktreeHistorySources:
    """Snapshot admitted readers in an executor, then render from a phase pin."""

    def __init__(self, turn, limits, tools):
        from wairu.sessions.tool_dispatch import _is_builtin_file_reader, _is_builtin_grep, _is_builtin_range_reader

        self._turn = turn
        self._limits = limits
        self._verify_archives_at_opening = turn.opened.get(VERIFY_OPENING_ARCHIVES) is True
        checkout = turn.worker.checkout
        self.root = checkout.root
        grep = turn.worker.engine.get(GREP_SOURCE_POLICY, False)
        self._readers = {
            tool.name: tool.handler.__self__
            for tool in tools
            if (tool.idempotent and not tool.requires_approval and tool.execution_target != "remote"
                and ((tool.name == "read_file_lines" and _is_builtin_file_reader(tool))
                     or _is_builtin_range_reader(tool) or (grep and _is_builtin_grep(tool)))
                and getattr(tool.handler.__self__, "worker_checkout", None) is checkout)
        }
        self._prepared_step = None
        self._prepared = {}
        self._archives = ()
        self._follow_grep = ()
        self._archived_grep = ()

    def attach_archives(self, archives):
        if not (self._turn.opened or {}).get(ARCHIVE_SOURCE_REFRESH):
            return
        checkout = self._turn.worker.checkout
        admitted = _admitted_archive_paths(self._turn)
        self._archives = tuple(dict.fromkeys((name, path) for text in archives
                                              for name, path in _owned_archive_paths(text, checkout) if path in admitted))
        if self._turn.worker.engine.get(ARCHIVED_GREP_SOURCE_POLICY):
            self._follow_grep = _follow_grep_paths(self._turn)
            self._archived_grep = tuple(dict.fromkeys(path for text in archives
                                                     for path in _archive_grep_paths(text, self.root)
                                                     if path in admitted))

    def archived_revisions(self, step):
        if not self._archives or not (step or self._verify_archives_at_opening):
            return {}
        revisions = self.revisions(step)
        return {self.root / path: (revisions.get(path, "unavailable"), True) for _, path in self._archives}

    def _allowed(self, name, relative):
        reader = self._readers.get(name)
        target = self.root / relative
        try:
            return reader is not None and reader._resolve(str(target)) == target
        except (OSError, RuntimeError, ValueError):
            return False

    def _check(self, step, paths=None):
        checks = LiveSourceChecks(self.root, self._limits, self._allowed)
        revisions = {}
        check_archives = step or self._verify_archives_at_opening
        grep_paths = self._archived_grep if check_archives else self._follow_grep
        sources = chain(_recorded_paths(self._turn, step), self._archives if check_archives else (),
                        (("grep", path) for path in grep_paths))
        worker = self._turn.worker
        if worker.engine.get(LIVE_SOURCE_OWNED_FIRST):
            sources = sorted(sources, key=lambda source: not worker.checkout.owns(self.root / source[1]))
        for name, path in sources:
            if (paths is None or path in paths) and path not in revisions and name in self._readers:
                revision = checks.revision(name, path)
                if revision != "unavailable":
                    revisions[path] = revision
        return revisions

    def changed_retry_source(self, step, saved):
        if not saved:
            return None
        current = self._check(step, paths=saved)
        for path, expected in sorted(saved.items()):
            observed = current.get(path, "unavailable")
            if observed != expected:
                return path, observed if observed in {"missing", "unavailable"} else "changed"
        return None

    async def prepare(self, ordinal):
        step = ordinal - 1
        if step in self._turn.darwin_live_source_revisions or (step == 0 and self._prepared_step == 0):
            return
        opening = self._turn.opened
        if not step and self._verify_archives_at_opening and opening.get("darwin_limit_edit_focus"):
            # The first edit-only decision has no reader. Keep its exact admitted
            # page and let the dispatch guard stop if that page changes.
            retained = {path for _, path in self._archives} | set(self._archived_grep)
            self._prepared = {path: revision for path, revision in opening.get(OPENING_SOURCE_REVISIONS, {}).items()
                              if path in retained}
        else:
            self._prepared = await asyncio.to_thread(self._check, step)
        self._prepared_step = step

    async def prepare_opening(self):
        if self._follow_grep or self._verify_archives_at_opening:
            await self.prepare(1)

    def revisions(self, step):
        return self._turn.darwin_live_source_revisions.get(
            step, self._prepared if step == self._prepared_step else {},
        )

    def project_archived_grep(self, step, text):
        if not self._turn.worker.engine.get(ARCHIVED_GREP_SOURCE_POLICY):
            return text
        revisions = self.revisions(step)
        if not step and not self._verify_archives_at_opening:
            revisions = (self._turn.opened or {}).get(OPENING_SOURCE_REVISIONS, {}) | revisions
        lines = text.split("\n")
        for position, quote, payload, cursors in _archived_grep_quotes(lines, self.root):
            live = {cursor["path"]: revisions.get(Path(cursor["path"]).relative_to(self.root).as_posix(), "unavailable")
                    for cursor in cursors}
            if update := project_grep_sources(cursors, payload, 0, {}, live):
                bound = len(lines[position].encode())
                rendered = json_line({**quote, "text": json_line(update)})
                if len(rendered.encode()) > bound:
                    compact = project_grep_sources(cursors, None, 0, {}, live, bound=len(quote["text"]))
                    rendered = json_line({**quote, "text": json_line(compact)})
                if len(rendered.encode()) > bound:
                    rendered = json_line({**quote, "text": json_line({"rerun_search": True})})
                lines[position] = rendered
        return "\n".join(lines)

    def project_grep(self, step, result, current):
        from wairu.sessions.tool_dispatch import format_tool_result_content

        if "grep" not in self._readers:
            return None
        identifier = result.tool_call_id
        parent, _, position = identifier.rpartition("/tool/")
        ordinal = position.partition("/")[0]
        if parent != self._turn.id or not ordinal.isascii() or not ordinal.isdecimal():
            return None
        source = int(ordinal) - 1
        if not 0 <= source < step:
            return None
        key = self._turn.call_key(source, identifier)
        saved = self._turn.results.get(key, {})
        if not (payload := saved_grep_payload(saved)):
            return None
        if result.content != format_tool_result_content(json.loads(contract_bytes(saved["result"])), include_error_code=True):
            return None
        cursors = grep_source_cursors(payload, self.root)
        live = {str(self.root / path): revision for path, revision in self.revisions(step).items()}
        projection = project_grep_sources(cursors, payload, self._turn.result_sequences[key], current, live)
        return json_line(projection) if projection else None
