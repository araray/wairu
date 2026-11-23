"""Live Python import relationships and revision-bound source excerpts."""

from __future__ import annotations

import re
import tokenize
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath

from wairu.plugins.lexical_search import (
    SearchBudget,
    SearchSkip,
    discover_files,
    display_lines,
    inherited_ignore_rules,
    snapshot_text,
)
from wairu.plugins.text_edits import byte_revision

_MAX_FILES = 4096
_MAX_BYTES = 64 * 1024 * 1024
_MAX_FILE_BYTES = 4 * 1024 * 1024
_MAX_IMPORT_SITES = 40_000
_TRANSITIVE_DEPTH = 6
_WORD = r"(?P<target>\S+)"
_DEPTH = r"(?:(?P<depth>transitive(?:ly)?|direct(?:ly)?) )?"
_QUERIES = (
    ("importers", rf"(?:who|what|(?:which|what) (?:modules?|files?)) {_DEPTH}(?:imports?|depends? on) {_WORD}"),
    ("imports", rf"what (?:does|do) {_WORD} {_DEPTH}(?:import|depend on)"),
    ("importers", rf"(?:(?:list|show(?: me)?) (?:the )?)?{_DEPTH}(?:importers|dependents)(?: of| for)? {_WORD}"),
    ("imports", rf"(?:what are the |(?:list|show(?: me)?) (?:the )?)?{_DEPTH}(?:imports|dependencies)(?: of| for)? {_WORD}"),
)


@dataclass(frozen=True)
class DependencyQuery:
    target: str
    direction: str
    depth: int


def _module_target(value: str) -> str | None:
    name = value.strip("'\"\x60")
    if not name or len(name) > 256:
        return None
    if name.endswith(".py"):
        path = PurePosixPath(name)
        if not path.is_absolute() and ".." not in path.parts and all(
            part.isidentifier() for part in path.with_suffix("").parts
        ):
            return path.as_posix()
    return name if all(part.isidentifier() for part in name.split(".")) else None


def parse_dependency_query(query: str, *, explicit: bool = False) -> DependencyQuery | None:
    text = " ".join(query.strip().rstrip("?.").split())
    for direction, pattern in _QUERIES:
        if (match := re.fullmatch(pattern, text, re.IGNORECASE)) and (target := _module_target(match["target"])):
            depth = _TRANSITIVE_DEPTH if (match["depth"] or "").lower().startswith("transitive") else 1
            return DependencyQuery(target, direction, depth)
    if explicit and (target := _module_target(text)):
        return DependencyQuery(target, "both", 1)
    return None


def find_dependencies(
    checkout: Path,
    source: Path,
    roots: list[Path],
    grants: list[Path],
    request: DependencyQuery,
    limit: int,
    budget: SearchBudget,
) -> dict:
    """Build the graph from bounded working-tree reads and verify the traversed edges."""
    from semantiscan.analysis import (
        ModuleStructure,
        ProjectStructure,
        build_dependency_graph,
        extract_python_imports,
    )

    project = ProjectStructure(root_path=str(checkout))
    revisions: dict[str, str] = {}
    degraded: list[str] = []
    skipped: Counter[str] = Counter()
    total_bytes = 0
    import_sites = 0

    def candidates():
        for root in roots:
            try:
                canonical = root.resolve(strict=True)
            except (OSError, RuntimeError):
                canonical = None
            if canonical != root:
                skipped["search_root_changed"] += 1
                continue
            grant = next(item for item in grants if root.is_relative_to(item))
            rules = inherited_ignore_rules(grant, root, directory=True, budget=budget)
            if rules is not None:
                yield from discover_files(root, Path("*.py"), recursive=True, budget=budget, skipped=skipped, rules=rules)

    for index, path in enumerate(candidates()):
        if index >= _MAX_FILES:
            degraded.append("graph_file_limit")
            break
        try:
            data = snapshot_text(path, _MAX_FILE_BYTES, budget.stop)
            total_bytes += len(data)
            if total_bytes > _MAX_BYTES:
                degraded.append("graph_byte_limit")
                break
            encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
            if encoding not in {"utf-8", "utf-8-sig"}:
                skipped["unsupported_encoding"] += 1
                continue
            text = data.decode(encoding)
            native_lines = text.splitlines()
            python_lines = text.replace("\r\n", "\n").replace("\r", "\n").removesuffix("\n").split("\n")
            if text and native_lines != python_lines:
                skipped["unsupported_line_endings"] += 1
                continue
            label = str(path)
            imports = extract_python_imports(data, file_path=label)
        except SearchSkip as exc:
            skipped[str(exc)] += 1
            continue
        except (SyntaxError, UnicodeError, RecursionError, ValueError):
            skipped["unparseable_python"] += 1
            continue
        except OSError:
            skipped["unreadable_source"] += 1
            continue
        import_sites += len(imports)
        if import_sites > _MAX_IMPORT_SITES:
            degraded.append("graph_import_limit")
            break
        project.add_module(ModuleStructure(label, "python", import_sites=imports))
        revisions[label] = byte_revision(data)

    budget.check()
    graph = build_dependency_graph(project)
    if any(reason in skipped for reason in (
        "unparseable_python", "unreadable_source", "search_root_changed", "unsupported_encoding",
        "unsupported_line_endings", "changed_during_search", "too_large",
    )):
        degraded.append("partial_dependency_graph")
    detail = {
        "target": request.target, "direction": request.direction, "max_depth": request.depth,
        "language": "python", "files_parsed": len(project.modules),
    }
    report = {
        "status": "success",
        "dependency": detail,
        "retrieval_components": ["python_import_graph"] if project.modules else [],
        "degradation": degraded,
        "skipped": dict(skipped),
        "withheld": [],
        "results": [],
    }
    targets = graph.resolve_modules(request.target, match_basename=True)
    if not targets and request.target.endswith(".py") and source != checkout:
        relative = source.relative_to(checkout) / request.target
        targets = graph.resolve_modules(relative.as_posix())
    if not targets:
        degraded.append("dependency_target_missing" if project.modules else "dependency_graph_unavailable")
        return {**report, "status": "unavailable"}
    if len(targets) != 1:
        detail["candidates"] = sorted(
            Path(graph.get_dependency(node).file_path).relative_to(checkout).as_posix() for node in targets
        )[:limit]
        degraded.append("dependency_target_ambiguous")
        return {**report, "status": "ambiguous"}
    anchor, = targets
    @lru_cache(maxsize=16)
    def snapshot(label):
        budget.check()
        path = Path(label)
        try:
            if path.resolve(strict=True) != path:
                return "unverifiable", ()
            data = snapshot_text(path, _MAX_FILE_BYTES, budget.stop)
        except FileNotFoundError:
            return "missing", ()
        except (OSError, RuntimeError, SearchSkip):
            return "unverifiable", ()
        if byte_revision(data) != revisions[label]:
            return "stale", ()
        return "current", tuple(display_lines(data))

    anchor_path = graph.get_dependency(anchor).file_path
    detail["resolved_file"] = Path(anchor_path).relative_to(checkout).as_posix()
    status, _ = snapshot(anchor_path)
    if status != "current":
        report["withheld"].append({"file_path": detail["resolved_file"], "status": status})
        degraded.append("dependency_sources_changed")
        return {**report, "status": "unavailable"}
    detail["resolved_revision"] = revisions[anchor_path]

    directions = ("importers", "imports") if request.direction == "both" else (request.direction,)
    queue = deque((anchor, 0, direction) for direction in directions)
    visited = {(anchor, direction) for direction in directions}
    seen_edges: set[tuple[str, str]] = set()
    results: dict[tuple[str, str, int, int], dict] = {}
    confirmed = 0
    while queue:
        node, distance, direction = queue.popleft()
        inward = direction == "importers"
        neighbors = graph.get_importers(node) if inward else graph.get_imports(node)
        if distance == request.depth:
            if request.depth > 1 and any((other, direction) not in visited for other in neighbors):
                degraded.append("graph_depth_limit")
            continue
        for other in sorted(neighbors):
            budget.check()
            origin, destination = (other, node) if inward else (node, other)
            edge = (origin, destination)
            if edge in seen_edges:
                continue
            if confirmed >= limit:
                degraded.append("result_limit")
                queue.clear()
                break
            if len(seen_edges) >= max(50, 4 * limit):
                degraded.append("graph_candidate_limit")
                queue.clear()
                break
            seen_edges.add(edge)
            sites = graph.get_import_sites(origin, destination)
            if not sites:
                continue
            importer = graph.get_dependency(origin).file_path
            imported = graph.get_dependency(destination).file_path
            origin_path = Path(importer).relative_to(checkout).as_posix()
            destination_path = Path(imported).relative_to(checkout).as_posix()
            origin_status, lines = snapshot(importer)
            destination_status, _ = snapshot(imported)
            if origin_status != "current" or destination_status != "current":
                for path, status in ((origin_path, origin_status), (destination_path, destination_status)):
                    if status != "current":
                        report["withheld"].append({"file_path": path, "status": status})
                continue
            site = sites[0]
            if not 1 <= site.start_line <= site.end_line <= len(lines):
                report["withheld"].append({"file_path": origin_path, "status": "unverifiable", "reason": "invalid_span"})
                continue
            revision = revisions[importer]
            key = (origin_path, revision, site.start_line, site.end_line)
            if key not in results:
                preview_end = min(site.end_line, site.start_line + 11)
                preview = "\n".join(lines[site.start_line - 1:preview_end])
                excerpt = preview[:2048].removesuffix("\n") if len(preview) > 2048 else preview
                end = site.start_line + excerpt.count("\n")
                results[key] = {
                    "status": "current", "source_kind": "working_tree", "strategy": "dependency", "score": 1 / (distance + 1),
                    "file_path": origin_path, "file_revision": revision, "start_line": site.start_line, "end_line": end,
                    "content": excerpt, "excerpt_revision": byte_revision(excerpt.encode()),
                    "citation": {
                        "source": origin_path, "start_line": site.start_line, "end_line": end,
                        "provenance": {"file_revision": revision},
                    },
                    "next_read": {
                        "path": importer, "offset": site.start_line, "limit": site.end_line - site.start_line + 1,
                        "expected_revision": revision, "max_chars": 4096,
                    },
                    "relationships": [],
                    **({"excerpt_truncated": True} if end < site.end_line or excerpt != preview else {}),
                }
            results[key]["relationships"].append({
                "kind": "imports", "importer": origin_path, "imported": destination_path,
                "imported_revision": revisions[imported], "depth": distance + 1,
            })
            confirmed += 1
            if (other, direction) not in visited:
                visited.add((other, direction))
                queue.append((other, distance + 1, direction))
    if report["withheld"]:
        degraded.append("dependency_sources_changed")
    report["results"] = list(results.values())
    return report
