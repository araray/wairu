"""Rank keyword matches in current files without building an index."""

from __future__ import annotations

import heapq
import re
from collections import Counter
from pathlib import Path

from wairu.plugins.lexical_search import (
    SearchBudget,
    SearchSkip,
    discover_files,
    display_lines,
    inherited_ignore_rules,
    line_match,
    snapshot_text,
)
from wairu.plugins.text_edits import byte_revision

_WORD = re.compile(r"[$\w]+")
_WORD_BOUNDARY = re.compile(r"[_$]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_STOP_WORDS = frozenset(
    "a an and are at be by can code does do find for from how i in is it me of on or please show that the this "
    "to was what when where which who why with would you".split()
)
_MAX_TERMS = 12
_MAX_QUERY = 4096
_MAX_FILES = 4096
_MAX_BYTES = 64 * 1024 * 1024
_MAX_FILE_BYTES = 4 * 1024 * 1024


def keyword_terms(query: str) -> frozenset[str]:
    terms = {}
    for word in _WORD.finditer(query[:_MAX_QUERY]):
        text = word[0]
        if text.casefold() in _STOP_WORDS:
            continue
        for term in (text, *_WORD_BOUNDARY.split(text)):
            folded = term.casefold()
            if 2 <= len(folded) <= 256:
                terms[folded] = None
                if len(terms) == _MAX_TERMS:
                    return frozenset(terms)
    return frozenset(terms)


def _match_line(line: str, terms: frozenset[str]):
    folded = line.casefold()
    if not any(term in folded for term in terms):
        return None
    matched, exact = set(), set()
    location = None
    for word in _WORD.finditer(line):
        if len(word[0]) > 256:
            continue
        original = word[0].casefold()
        if original in terms:
            exact.add(original)
        present = terms.intersection(part.casefold() for part in _WORD_BOUNDARY.split(word[0]))
        if original in terms or present:
            location = location or word.span()
            matched.update(present)
    return (len(exact | matched), len(exact), location) if location is not None else None


def _files(roots, grants, budget, skipped):
    for root in roots:
        try:
            canonical = root.resolve(strict=True)
        except (OSError, RuntimeError):
            canonical = None
        if canonical != root:
            skipped["search_root_changed"] += 1
            continue
        grant = next(path for path in grants if root.is_relative_to(path))
        rules = inherited_ignore_rules(grant, root, directory=True, budget=budget)
        if rules is not None:
            yield from discover_files(root, Path("*"), recursive=True, budget=budget, skipped=skipped, rules=rules)


def _selected_files(paths, grants, budget):
    for path in paths:
        budget.check()
        grant = next((root for root in grants if path.is_relative_to(root)), None)
        if grant is not None and inherited_ignore_rules(grant, path, directory=False, budget=budget) is not None:
            # snapshot_text opens the canonical ancestry and leaf without following links.
            yield path


def find_keywords(roots, grants, terms: frozenset[str], limit: int, budget: SearchBudget, *, selected=None) -> dict:
    """Scan within the file, byte and time limits and keep the best matching lines."""
    ranked = []
    degradation = []
    skipped: Counter[str] = Counter()
    scanned_bytes = matches = 0
    files = _files(roots, grants, budget, skipped) if selected is None else _selected_files(selected, grants, budget)
    for file_count, path in enumerate(files):
        if file_count == _MAX_FILES:
            degradation.append("keyword_file_limit")
            break
        try:
            str(path).encode("utf-8")
            payload = snapshot_text(path, _MAX_FILE_BYTES, budget.stop)
        except SearchSkip as exc:
            skipped[str(exc)] += 1
            continue
        except UnicodeEncodeError:
            skipped["invalid_path_encoding"] += 1
            continue
        except (OSError, RuntimeError):
            skipped["unavailable_file"] += 1
            continue
        scanned_bytes += len(payload)
        if scanned_bytes > _MAX_BYTES:
            degradation.append("keyword_byte_limit")
            break
        revision = None
        for number, line in enumerate(display_lines(payload), 1):
            budget.check()
            if (result := _match_line(line, terms)) is None:
                continue
            distinct, exact, (start, end) = result
            matches += 1
            rank = distinct, exact, -matches
            if len(ranked) < limit or rank > ranked[0][0]:
                revision = revision or byte_revision(payload)
                entry = rank, line_match(path, number, line, revision, start, end)
                if len(ranked) < limit:
                    heapq.heappush(ranked, entry)
                else:
                    heapq.heapreplace(ranked, entry)
    if matches > limit:
        degradation.append("result_limit")
    return {
        "matches": [(hit, distinct + exact / (len(terms) + 1))
                    for (distinct, exact, _), hit in sorted(ranked, reverse=True)],
        "skipped": dict(skipped), "degradation": degradation,
    }
