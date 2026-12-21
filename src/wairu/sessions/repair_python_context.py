"""Bounded numbered Python source for a recorded verifier failure."""

import json
import re
from pathlib import Path

from wairu.plugins.lexical_search import SearchBudget, SearchPageError, SearchSkip
from wairu.plugins.line_reader import LINE_BREAK_RE, reader_lines_for_ast_span
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.repair_callers import read_repair_source
from wairu.sessions.required_edits import latest_workspace_edit_images, native_edit_images, valid_edit_paths

PYTHON_REPAIR_READERS = frozenset({"read_file_lines"})
MAX_PYTHON_SOURCE_BYTES = 16_384


def python_repair_settings(protocol, *, byte_override=None):
    settings = protocol or {}
    limit = settings.get("repair_python_source_bytes", 4096) if byte_override is None else byte_override
    radius = settings.get("repair_python_source_radius", 3)
    if type(limit) is not int or not 0 <= limit <= MAX_PYTHON_SOURCE_BYTES:
        raise ValueError(f"[wairu.protocol].repair_python_source_bytes must be an integer from 0 to {MAX_PYTHON_SOURCE_BYTES}.")
    if type(radius) is not int or not 0 <= radius <= 12:
        raise ValueError("[wairu.protocol].repair_python_source_radius must be an integer from 0 to 12.")
    return limit, radius


def python_failure_revisions(turn, paths, result_at):
    """Find known edit images and identify the ones verified around the failed check."""
    images = latest_workspace_edit_images(turn.workspace, (
        entry for entry in native_edit_images(turn) if entry[1] < result_at
    ))
    check_key = next(key for key, sequence in turn.result_sequences.items() if sequence == result_at)
    saved = turn.results[check_key]
    phases = [turn.effects.get(check_key, {}).get("required_edit_inputs", ()), saved.get("required_edit_inputs", ())]
    if supervisor := saved.get("supervisor_edit_inputs"):
        phases.extend((supervisor["before"], supervisor["after"]))
    observed = [{(row["path"], row["result_sequence"]) for row in phase if row["state"] == "after"}
                for phase in phases if phase]
    confirmed = set.intersection(*observed) if len(observed) == len(phases) else set()
    revisions = {path: images[path][0]["after"] for path in paths if path in images}
    return revisions, {path for path in revisions if (path, images[path][1]) in confirmed}


def _declarations(source, path):
    try:
        from semantiscan.analysis import extract_python_structure

        symbols = extract_python_structure(source, path).symbols or ()
    except (ImportError, OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    return [symbol for symbol in symbols if symbol.kind in {"method", "function", "class"}]


def python_repair_context(workspace, sites, allowed_dirs, byte_limit, radius, *, postimages, confirmed, clean):
    """Prefer the smallest complete declaration, with a local window fallback."""
    if not byte_limit:
        return []
    root = Path(workspace)
    budget = SearchBudget(1.5)
    snapshots, evidence = {}, []
    for site in sites:
        path, physical_line = site["path"], site["line"]
        if not valid_edit_paths([path]) or clean(path) != path:
            continue
        try:
            if path not in snapshots:
                data = read_repair_source(root, path, allowed_dirs, budget)
                revision = byte_revision(data)
                if path in postimages and revision != postimages[path]:
                    continue
                source = data.decode("utf-8-sig")
                lines = LINE_BREAK_RE.split(source)
                if lines and not lines[-1]:
                    lines.pop()
                physical_lines = len(re.split(r"\r\n|\r|\n", source)) - int(source.endswith(("\r", "\n")))
                if not lines or not source.strip():
                    continue
                snapshots[path] = revision, source, lines, physical_lines, _declarations(source, path)
            revision, source, lines, physical_lines, declarations = snapshots[path]
            budget.check()
        except SearchPageError:
            break
        except (OSError, RuntimeError, UnicodeError, SearchSkip):
            continue
        if physical_line > physical_lines:
            continue
        first_row, last_row = reader_lines_for_ast_span(source, physical_line, physical_line)
        containing = [item for item in declarations if item.start_line <= physical_line <= item.end_line]
        spans = []
        if containing:
            symbol = min(containing, key=lambda item: (item.end_line - item.start_line, item.kind == "class"))
            if clean(symbol.qualified_name) == symbol.qualified_name:
                first, last = reader_lines_for_ast_span(source, symbol.start_line, symbol.end_line)
                spans.append((first, last, symbol.qualified_name))
        spans.append((max(1, first_row - radius), min(len(lines), last_row + radius), None))
        for first, last, declaration in spans:
            excerpt = lines[first - 1:last]
            text = "\n".join(excerpt)
            if not excerpt or clean(text) != text:
                continue
            row = {
                **site, "numbered_row": first_row, "first_line": first, "lines": excerpt, "revision": revision,
                **({"declaration": declaration} if declaration else {}),
                **({"verified_failure_revision": True} if path in confirmed else {}),
                "next_read": {"path": path, "offset": first, "limit": len(excerpt), "expected_revision": revision},
            }
            if len(json.dumps([*evidence, row], ensure_ascii=False).encode()) <= byte_limit:
                evidence.append(row)
                break
    return evidence
