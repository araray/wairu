"""Attach exact source from a failed verifier's checked Git snapshot."""

import os
import re
import stat
from itertools import zip_longest
from pathlib import Path, PureWindowsPath

from wairu.plugins.line_reader import LINE_BREAK_RE
from wairu.plugins.text_edits import byte_revision, decode_editable
from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.worktree_verifiers import (
    DEFAULT_DIAGNOSTIC_CONTEXT_LINES,
    MAX_DIAGNOSTIC_SOURCE_BYTES,
    failed_diagnostic_locations,
)

_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_MAX_FILE_BYTES = 512 * 1024
_MAX_EXCERPTS = 4


def _is_local_path(path):
    if not isinstance(path, str) or LINE_BREAK_RE.search(path) or "\x00" in path:
        return False
    target = Path(path)
    return (bool(target.parts) and not target.is_absolute() and target.as_posix() == path
            and not any(part.casefold() in {"..", ".git"} for part in target.parts))


def diagnostic_edit_revisions(checkout, images):
    """Select the latest approved revision for each owned file in receipt order."""
    revisions = {}
    for image, _, _ in images:
        path = Path(image["path"])
        if not checkout.owns(path):
            continue
        relative = path.relative_to(checkout.root).as_posix()
        revision = image["after"]
        if _is_local_path(relative) and _REVISION.fullmatch(revision):
            revisions[relative] = revision
        else:
            revisions.pop(relative, None)
    return revisions


def _checked_lines(path, revision):
    with open_canonical_file(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_FILE_BYTES:
            return []
        content = stream.read(_MAX_FILE_BYTES + 1)
    if len(content) > _MAX_FILE_BYTES or byte_revision(content) != revision:
        return []
    rows = LINE_BREAK_RE.split(decode_editable(content))
    if not rows[-1]:
        rows.pop()
    return rows


def _quote(path, revision, line, rows, radius, limit):
    if not 1 <= line <= len(rows):
        return None
    for surrounding in range(radius, -1, -1):
        first, last = max(1, line - surrounding), min(len(rows), line + surrounding)
        excerpt = {"path": path, "revision": revision, "line": line, "offset": first,
                   "lines": [f"{index}|{rows[index - 1]}" for index in range(first, last + 1)]}
        unescaped = "\n".join([path, *excerpt["lines"]])
        if diagnostic_source_size([excerpt]) <= limit and redact_known_secrets(unescaped) == unescaped:
            return excerpt
    return None


def _diagnostic_coordinates(checked_root, diagnostics, revisions):
    """Offer one distinct location per file before offering their later locations."""
    native_paths = {}
    for relative in revisions:
        path = Path(relative)
        native_paths[path] = None if path in native_paths else relative
    locations = {}
    for name, line in failed_diagnostic_locations(diagnostics, include_timeout=True):
        path = Path(name)
        if path.anchor:
            if not path.is_relative_to(checked_root):
                continue
            path = path.relative_to(checked_root)
        elif (windows := PureWindowsPath(name)).anchor:
            continue
        elif "\\" in name and path.as_posix() not in revisions:
            path = Path(windows.as_posix())
        relative = path.as_posix()
        if relative not in revisions:
            relative = native_paths.get(path)
        if relative is not None and (relative in locations or len(locations) < _MAX_EXCERPTS):
            locations.setdefault(relative, {})[line] = None
    for lines in zip_longest(*locations.values()):
        yield from ((path, line) for path, line in zip(locations, lines, strict=True) if line is not None)


def collect_diagnostic_source(checked_root, diagnostics, profile, revisions):
    """Resolve diagnostics only against exact approved postimages in the checked snapshot."""
    allowance = profile.get("diagnostic_source_bytes", 0)
    if not allowance:
        return []
    radius = profile.get("diagnostic_context_lines", DEFAULT_DIAGNOSTIC_CONTEXT_LINES)
    excerpts, checked_lines = [], {}
    for relative, line in _diagnostic_coordinates(checked_root, diagnostics, revisions):
        revision = revisions[relative]
        if relative not in checked_lines:
            try:
                checked_lines[relative] = _checked_lines(checked_root / relative, revision)
            except (OSError, ValueError):
                checked_lines[relative] = []
        if excerpt := _quote(relative, revision, line, checked_lines[relative], radius, allowance):
            excerpts.append(excerpt)
            if len(excerpts) == _MAX_EXCERPTS:
                break
    return fit_profile_source_excerpts([excerpts], allowance)[0]


def valid_diagnostic_source(excerpts):
    if not isinstance(excerpts, list) or not 1 <= len(excerpts) <= _MAX_EXCERPTS:
        return False
    for excerpt in excerpts:
        if not isinstance(excerpt, dict) or excerpt.keys() != {"path", "revision", "line", "offset", "lines"}:
            return False
        line, first, rows = excerpt["line"], excerpt["offset"], excerpt["lines"]
        if (not _is_local_path(excerpt["path"]) or not isinstance(excerpt["revision"], str)
                or not _REVISION.fullmatch(excerpt["revision"])
                or type(line) is not int or type(first) is not int or not isinstance(rows, list)
                or not 1 <= first <= line < first + len(rows) or not 1 <= len(rows) <= 41
                or any(not isinstance(row, str) or not row.startswith(f"{index}|") or LINE_BREAK_RE.search(row)
                       for index, row in enumerate(rows, start=first))):
            return False
    return diagnostic_source_size(excerpts) <= MAX_DIAGNOSTIC_SOURCE_BYTES


def diagnostic_source_size(excerpts):
    return len(json_line({"source_excerpts": excerpts}).encode())


def fit_profile_source_excerpts(groups, allowance):
    """Admit each check's focus lines before spending the remaining bytes on context."""
    if not any(groups) or diagnostic_source_size([excerpt for group in groups for excerpt in group]) <= allowance:
        return groups

    fitted = [[] for _ in groups]
    accepted = []
    used = diagnostic_source_size([])
    first = next(check for check, group in enumerate(groups) if group)
    for candidates in zip_longest(*groups):
        offers = []
        for check, excerpt in enumerate(candidates):
            if excerpt is not None:
                line = excerpt["line"]
                focus = {**excerpt, "offset": line, "lines": [excerpt["lines"][line - excerpt["offset"]]]}
                offers.append((len(json_line(focus).encode()), check, focus, excerpt))
        for size, check, focus, excerpt in sorted(offers, key=lambda row: (row[1] != first, row[0])):
            separator = 1 if accepted else 0
            cost = size + separator
            if used + cost <= allowance:
                accepted.append((check, len(fitted[check]), excerpt, size))
                fitted[check].append(focus)
                used += cost

    for check, index, excerpt, focus_size in accepted:
        extra = len(json_line(excerpt).encode()) - focus_size
        if used + extra <= allowance:
            fitted[check][index] = excerpt
            used += extra
    return fitted
