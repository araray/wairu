"""Prepare current worktree evidence without changing recorded model phases."""

import asyncio
import re
from pathlib import Path

from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.summary_live_sources import LiveSourceChecks
from wairu.sessions.worktree_read_context import native_numbered_pages

LIVE_SOURCE_LIMITS = "live_source_limits"
LIVE_SOURCE_RECEIPT = "darwin_live_source_revisions"
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")


def _recorded_paths(turn, step):
    root = turn.worker.checkout.root
    for saved in reversed(turn.results.values()):
        if saved["step"] >= step:
            continue
        for _, page in native_numbered_pages(saved):
            if not isinstance(page, dict):
                continue
            path, revision = page.get("path"), page.get("revision")
            if (not isinstance(path, str) or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
                    or not (target := Path(path)).is_relative_to(root)):
                continue
            relative = target.relative_to(root).as_posix()
            if (valid_saved_text_source(relative) and "\\" not in relative and ":" not in relative
                    and ".git" not in relative.lower().split("/")):
                yield saved["result"]["tool_name"], relative


def valid_live_source_receipt(turn, step, revisions, limits):
    if not isinstance(revisions, dict) or len(revisions) > limits["paths"]:
        return False
    if not revisions:
        return True
    if turn.worker.checkout is None:
        return False
    paths = {path for _, path in _recorded_paths(turn, step)}
    return all(path in paths and isinstance(revision, str) and (revision == "missing" or _REVISION.fullmatch(revision))
               for path, revision in revisions.items())


class WorktreeHistorySources:
    """Snapshot admitted readers in an executor, then render from a phase pin."""

    def __init__(self, turn, limits, tools):
        from wairu.sessions.tool_dispatch import _is_builtin_file_reader, _is_builtin_range_reader

        self._turn = turn
        self._limits = limits
        checkout = turn.worker.checkout
        self.root = checkout.root
        self._readers = {
            tool.name: tool.handler.__self__
            for tool in tools
            if (tool.idempotent and not tool.requires_approval and tool.execution_target != "remote"
                and ((tool.name == "read_file_lines" and _is_builtin_file_reader(tool)) or _is_builtin_range_reader(tool))
                and getattr(tool.handler.__self__, "worker_checkout", None) is checkout)
        }
        self._prepared_step = None
        self._prepared = {}

    def _allowed(self, name, relative):
        reader = self._readers.get(name)
        target = self.root / relative
        try:
            return reader is not None and reader._resolve(str(target)) == target
        except (OSError, RuntimeError, ValueError):
            return False

    def _check(self, step):
        checks = LiveSourceChecks(self.root, self._limits, self._allowed)
        revisions = {}
        for name, path in _recorded_paths(self._turn, step):
            if path not in revisions and name in self._readers:
                revision = checks.revision(name, path)
                if revision != "unavailable":
                    revisions[path] = revision
        return revisions

    async def prepare(self, ordinal):
        step = ordinal - 1
        if step not in self._turn.darwin_live_source_revisions:
            self._prepared = await asyncio.to_thread(self._check, step)
            self._prepared_step = step

    def revisions(self, step):
        return self._turn.darwin_live_source_revisions.get(
            step, self._prepared if step == self._prepared_step else {},
        )
