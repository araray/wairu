"""Resolve qualified C++ declarations in scoped, current file snapshots."""

from collections import Counter
from pathlib import Path

from wairu.plugins.lexical_search import (
    SearchSkip, discover_files, display_lines, inherited_ignore_rules, snapshot_text,
)
from wairu.plugins.text_edits import byte_revision


def cpp_symbol_name(query: str) -> str | None:
    name = query.strip()
    if len(name) <= 256 and "::" in name and all(part.isidentifier() for part in name.removeprefix("::").split("::")):
        return name
    return None


def _cpp_paths(roots, grants, budget, skipped, language):
    for root in roots:
        budget.check()
        if root.resolve() != root:
            skipped["search_root_changed"] += 1
            continue
        grant = next(path for path in grants if root.is_relative_to(path))
        directory = root.is_dir()
        rules = inherited_ignore_rules(grant, root, directory=directory, budget=budget)
        if rules is None:
            continue
        entries = discover_files(root, Path("*"), recursive=True, budget=budget, skipped=skipped, rules=rules)
        for path in entries if directory else (root,):
            if language(path) == "cpp":
                yield path


def find_cpp_symbols(name, roots, grants, limit, budget, settings):
    from semantiscan.analysis import cpp_language, extract_cpp_declarations

    from wairu.plugins.builtin.files import _reader_rows_for_byte_span

    configured = (
        settings.get("file_limit", 4096),
        settings.get("byte_limit", 64 * 1024 * 1024),
        settings.get("file_byte_limit", 4 * 1024 * 1024),
    )
    if any(type(value) is not int or value < 1 for value in configured):
        raise ValueError("C++ symbol search limits must be positive integers")
    max_files, max_bytes, file_bytes = configured
    exact, suffix = [], []
    skipped = Counter()
    degradation = []
    absolute = name.startswith("::")
    qualified = name.removeprefix("::")
    leaf = qualified.rsplit("::", 1)[-1].encode()
    scanned = matches = 0
    for index, path in enumerate(_cpp_paths(roots, grants, budget, skipped, cpp_language)):
        if index >= max_files or scanned >= max_bytes:
            degradation.append("cpp_symbol_scan_limit")
            break
        try:
            str(path).encode("utf-8")
            payload = snapshot_text(path, min(file_bytes, max_bytes - scanned), budget.stop)
        except (OSError, RuntimeError, UnicodeError, SearchSkip) as exc:
            skipped[str(exc) if isinstance(exc, SearchSkip) else "unavailable_source"] += 1
            continue
        scanned += len(payload)
        if leaf not in payload:
            continue
        try:
            declarations = extract_cpp_declarations(payload)
        except (ValueError, RecursionError):
            skipped["cpp_parse_failed"] += 1
            continue
        budget.check()
        revision, lines = None, None
        for declaration in declarations:
            current = declaration.qualified_name
            if current == qualified:
                bucket = exact
            elif not absolute and current.endswith("::" + qualified):
                bucket = suffix
            else:
                continue
            if len(current) > 256:
                skipped["cpp_qualified_name_too_long"] += 1
                continue
            matches += 1
            if len(bucket) >= limit:
                continue
            line, _ = _reader_rows_for_byte_span(payload, declaration.start_byte, declaration.end_byte)
            revision = revision or byte_revision(payload)
            if lines is None:
                lines = tuple(display_lines(payload))
            bucket.append((path, line, lines[line - 1], revision, declaration))
    if matches > limit:
        degradation.append("result_limit")
    if skipped:
        degradation.append("cpp_symbol_scan_incomplete")
    return (exact + suffix)[:limit], dict(skipped), degradation
