"""Attach exact source from a failed verifier's checked Git snapshot."""

import os
import re
import stat
from itertools import zip_longest
from pathlib import Path

from wairu.plugins.line_reader import LINE_BREAK_RE
from wairu.plugins.patch_files import PATCH_FILES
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


def _edited_revisions(checkout, edits):
    revisions = {}
    for edit in edits:
        payload = edit["result"]
        if edit["tool_name"] == PATCH_FILES:
            paths = ((item["path"], item["after"]) for item in payload.get("files", ()) if item["state"] == "after")
        else:
            paths = ((payload.get("path"), payload.get("revision")),)
        for path, revision in paths:
            if not isinstance(path, str):
                continue
            absolute = checkout.root / path
            if not checkout.owns(absolute):
                continue
            relative = absolute.relative_to(checkout.root).as_posix()
            if _is_local_path(relative) and isinstance(revision, str) and _REVISION.fullmatch(revision):
                revisions[relative] = revision
            else:
                revisions.pop(relative, None)
    return revisions


def _checked_text(path, revision):
    with open_canonical_file(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_FILE_BYTES:
            return None
        content = stream.read(_MAX_FILE_BYTES + 1)
    return decode_editable(content) if len(content) <= _MAX_FILE_BYTES and byte_revision(content) == revision else None


def _quote(path, revision, line, text, radius, existing, limit):
    rows = LINE_BREAK_RE.split(text)
    if rows and not rows[-1]:
        rows.pop()
    if not 1 <= line <= len(rows):
        return None
    for surrounding in range(radius, -1, -1):
        first, last = max(1, line - surrounding), min(len(rows), line + surrounding)
        excerpt = {"path": path, "revision": revision, "line": line, "offset": first,
                   "lines": [f"{index}|{rows[index - 1]}" for index in range(first, last + 1)]}
        unescaped = "\n".join([path, *excerpt["lines"]])
        if diagnostic_source_size([*existing, excerpt]) <= limit and redact_known_secrets(unescaped) == unescaped:
            return excerpt
    return None


def collect_diagnostic_source(checkout, checked_root, diagnostics, profile, edits):
    """Resolve diagnostics only against exact post-images from this tool round."""
    allowance = profile.get("diagnostic_source_bytes", 0)
    if not allowance:
        return []
    radius = profile.get("diagnostic_context_lines", DEFAULT_DIAGNOSTIC_CONTEXT_LINES)
    revisions = _edited_revisions(checkout, edits)
    excerpts, sampled = [], set()
    for name, line in failed_diagnostic_locations(diagnostics, include_timeout=True):
        path = Path(name)
        if path.is_absolute():
            if not path.is_relative_to(checked_root):
                continue
            path = path.relative_to(checked_root)
        relative = path.as_posix()
        if relative not in revisions or relative in sampled:
            continue
        sampled.add(relative)
        revision = revisions[relative]
        try:
            text = _checked_text(checked_root / relative, revision)
        except (OSError, ValueError):
            text = None
        if text is not None and (excerpt := _quote(relative, revision, line, text, radius, excerpts, allowance)):
            excerpts.append(excerpt)
        if len(sampled) >= _MAX_EXCERPTS:
            break
    return excerpts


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
