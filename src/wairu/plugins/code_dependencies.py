"""Live import relationships and revision-bound source excerpts."""

from __future__ import annotations

import re
import tokenize
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath

from wairu.plugins.cpp_compile_database import (
    CompilationDatabaseError, compilation_reference_is_current, read_cpp_compilation,
)
from wairu.plugins.cpp_includes import (
    CPP_COMPILE_RESOLUTION,
    CPP_HEADER_RESOLUTION,
    CPP_FILE_SUFFIXES,
    CPP_INCLUDE_RESOLUTION,
    build_cpp_include_graph,
    cpp_resolution_is_current,
    prepare_include_roots,
)
from wairu.plugins.ecmascript_imports import (
    ECMASCRIPT_EXTENSIONS,
    JAVASCRIPT_EXTENSIONS,
    RELATIVE_RESOLUTION,
    EcmascriptImport,
    build_ecmascript_graph,
    extract_ecmascript_imports,
    relative_candidates,
    relative_resolution_is_current,
)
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
    ("importers", rf"(?:who|what|(?:which|what) (?:modules?|files?)) {_DEPTH}(?:imports?|includes?|depends? on) {_WORD}"),
    ("imports", rf"what (?:does|do) {_WORD} {_DEPTH}(?:import|include|depend on)"),
    ("importers", rf"(?:(?:list|show(?: me)?) (?:the )?)?{_DEPTH}(?:importers|includers|dependents)(?: of| for)? {_WORD}"),
    ("imports", rf"(?:what are the |(?:list|show(?: me)?) (?:the )?)?{_DEPTH}(?:imports|includes|dependencies)(?: of| for)? {_WORD}"),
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
    path = PurePosixPath(name)
    if path.suffix in ECMASCRIPT_EXTENSIONS or path.suffix.lower() in CPP_FILE_SUFFIXES:
        if not path.is_absolute() and ".." not in path.parts and name.isprintable() and not any(
            char in name for char in "\\:*?\"<>|`"
        ):
            return path.as_posix()
        return None
    if path.suffix == ".py" and not path.is_absolute() and ".." not in path.parts and all(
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


def dependency_resolution_is_current(checkout: Path, edge: dict, roots: list[Path]) -> bool:
    if edge["kind"] == "includes":
        return cpp_resolution_is_current(checkout, edge, roots)
    return relative_resolution_is_current(checkout, edge, roots)


def _cpp_unit(checkout, source, target, modules):
    for root in (checkout, source):
        candidate = root / target
        if candidate in modules:
            return candidate
    if "/" not in target:
        candidates = [path for path in modules if path.name == target]
        if len(candidates) == 1:
            return candidates[0]
    return None


def find_dependencies(
    checkout: Path,
    source: Path,
    roots: list[Path],
    grants: list[Path],
    request: DependencyQuery,
    limit: int,
    budget: SearchBudget,
    *,
    python_only: bool = False,
    include_python_import_lines: bool = False,
    cpp_include_roots: list | None = None,
    cpp_quote_include_roots: list | None = None,
    cpp_compilation_database: str = "",
) -> dict:
    """Build the graph from bounded working-tree reads and verify the traversed edges."""
    from semantiscan.analysis import (
        ModuleStructure,
        ProjectStructure,
        build_dependency_graph,
        extract_python_imports,
    )

    suffix = PurePosixPath(request.target).suffix
    ecmascript = not python_only and suffix in ECMASCRIPT_EXTENSIONS
    cpp = not python_only and suffix.lower() in CPP_FILE_SUFFIXES
    file_graph = ecmascript or cpp
    project = ProjectStructure(root_path=str(checkout))
    modules: dict[Path, list[EcmascriptImport]] = {}
    cpp_modules = {}
    revisions: dict[str, str] = {}
    degraded: list[str] = []
    skipped: Counter[str] = Counter()
    total_bytes = 0
    import_sites = 0
    compilation = None
    seen_target_file = False
    if cpp:
        try:
            from semantiscan.analysis import extract_cpp_includes
        except ImportError:
            from semantiscan.analysis import extract_cpp_local_includes as extract_cpp_includes

            degraded.append("cpp_angle_include_reader_unavailable")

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
                paths = discover_files(
                    root, Path("*" if file_graph else "*.py"), recursive=True, budget=budget, skipped=skipped,
                    rules=rules, excluded_directories=frozenset({"node_modules"}) if ecmascript else frozenset(),
                )
                if cpp:
                    yield from (path for path in paths if path.suffix.lower() in CPP_FILE_SUFFIXES)
                elif ecmascript:
                    yield from (path for path in paths if path.suffix in ECMASCRIPT_EXTENSIONS)
                else:
                    yield from paths

    for index, path in enumerate(candidates()):
        seen_target_file |= file_graph and path.name == request.target
        if index >= _MAX_FILES:
            degraded.append("graph_file_limit")
            break
        try:
            data = snapshot_text(path, _MAX_FILE_BYTES, budget.stop)
            total_bytes += len(data)
            if total_bytes > _MAX_BYTES:
                degraded.append("graph_byte_limit")
                break
            label = str(path)
            if ecmascript:
                js_imports = extract_ecmascript_imports(path, data, budget, max_sites=_MAX_IMPORT_SITES - import_sites + 1)
                count = len(js_imports)
            elif cpp:
                text = data.decode("utf-8")
                if text and text.splitlines() != text.replace("\r\n", "\n").removesuffix("\n").split("\n"):
                    raise SearchSkip("unsupported_line_endings")
                cpp_includes = extract_cpp_includes(
                    data, max_sites=_MAX_IMPORT_SITES - import_sites + 1, check=budget.check,
                )
                count = len(cpp_includes)
            else:
                encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
                if encoding not in {"utf-8", "utf-8-sig"}:
                    raise SearchSkip("unsupported_encoding")
                text = data.decode(encoding)
                python_lines = text.replace("\r\n", "\n").replace("\r", "\n").removesuffix("\n").split("\n")
                if text and text.splitlines() != python_lines:
                    raise SearchSkip("unsupported_line_endings")
                python_imports = extract_python_imports(data, file_path=label)
                count = len(python_imports)
        except SearchSkip as exc:
            skipped[str(exc)] += 1
            continue
        except ImportError:
            skipped["cpp_parser_unavailable" if cpp else "ecmascript_parser_unavailable"] += 1
            continue
        except (SyntaxError, UnicodeError, RecursionError, ValueError):
            if cpp:
                skipped["unparseable_cpp"] += 1
            else:
                skipped["unparseable_ecmascript" if ecmascript else "unparseable_python"] += 1
            continue
        except OSError:
            skipped["unreadable_source"] += 1
            continue
        import_sites += count
        if import_sites > _MAX_IMPORT_SITES:
            degraded.append("graph_import_limit")
            break
        if ecmascript:
            modules[path] = js_imports
        elif cpp:
            cpp_modules[path] = cpp_includes
        else:
            project.add_module(ModuleStructure(label, "python", import_sites=python_imports))
        revisions[label] = byte_revision(data)

    budget.check()
    if ecmascript:
        graph, edge_sites, unresolved, ambiguous = build_ecmascript_graph(checkout, modules, budget)
        component = "ecmascript_import_graph"
        language = "javascript" if suffix in JAVASCRIPT_EXTENSIONS else "typescript"
        if skipped["ecmascript_parser_unavailable"]:
            degraded.append("ecmascript_parser_unavailable")
        if unresolved:
            skipped["unresolved_relative_import"] = unresolved
        if ambiguous:
            skipped["ambiguous_relative_import"] = ambiguous
            degraded.append("ambiguous_relative_import")
    elif cpp:
        if cpp_compilation_database and request.direction == "imports":
            if (unit := _cpp_unit(checkout, source, request.target, cpp_modules)) is not None:
                try:
                    compilation = read_cpp_compilation(checkout, cpp_compilation_database, unit, roots, budget)
                except CompilationDatabaseError as exc:
                    return {"status": "unavailable", "degradation": [str(exc)], "results": []}
        if compilation is not None:
            include_roots = compilation.include_roots
            quote_roots = compilation.quote_roots
        else:
            include_roots, excluded = prepare_include_roots(
                [] if cpp_include_roots is None else cpp_include_roots, checkout, roots,
            )
            quote_roots, quote_excluded = prepare_include_roots(
                [] if cpp_quote_include_roots is None else cpp_quote_include_roots, checkout, roots,
                name="cpp_quote_include_roots",
            )
            if outside := excluded + quote_excluded:
                degraded.append("cpp_include_root_outside_scope")
                skipped["cpp_include_root_outside_scope"] = outside
        relative_include_roots = [path.relative_to(checkout).as_posix() for path in include_roots]
        relative_quote_roots = [path.relative_to(checkout).as_posix() for path in quote_roots]
        graph, edge_sites, unresolved = build_cpp_include_graph(checkout, cpp_modules, include_roots, budget, quote_roots=quote_roots)
        component = "cpp_include_graph"
        language = "cpp"
        if skipped["cpp_parser_unavailable"]:
            degraded.append("cpp_parser_unavailable")
        skipped.update(unresolved)
    else:
        graph = build_dependency_graph(project)
        component = "python_import_graph"
        language = "python"
    if any(reason in skipped for reason in (
        "unparseable_python", "unparseable_ecmascript", "unparseable_cpp", "unreadable_source", "search_root_changed",
        "unsupported_encoding", "unsupported_line_endings", "changed_during_search", "too_large",
        "unavailable_directory", "ecmascript_parser_unavailable", "unresolved_relative_import", "ambiguous_relative_import",
        "cpp_parser_unavailable", "unresolved_quoted_include", "cpp_include_root_outside_scope",
    )):
        degraded.append("partial_dependency_graph")
    detail = {
        "target": request.target, "direction": request.direction, "max_depth": request.depth,
        "language": language, "files_parsed": len(revisions),
    }
    if ecmascript:
        detail["resolution"] = "workspace_relative_paths"
    elif cpp:
        detail["resolution"] = CPP_HEADER_RESOLUTION if (
            relative_quote_roots or "cpp_angle_include_reader_unavailable" not in degraded
        ) else CPP_INCLUDE_RESOLUTION
        detail["include_roots"] = relative_include_roots
        detail["quote_include_roots"] = relative_quote_roots
        if compilation is not None:
            detail.update(resolution=CPP_COMPILE_RESOLUTION, compilation=compilation.reference())
    report = {
        "status": "success",
        "dependency": detail,
        "retrieval_components": [component] if revisions else [],
        "degradation": degraded,
        "skipped": dict(skipped),
        "withheld": [],
        "results": [],
    }
    targets = {compilation.unit.as_posix()} if compilation else graph.resolve_modules(request.target, match_basename=True)
    if not targets and (file_graph or request.target.endswith(".py")) and source != checkout:
        relative = source.relative_to(checkout) / request.target
        targets = graph.resolve_modules(relative.as_posix())
    if file_graph and not targets and "/" not in request.target:
        targets = {
            path.relative_to(checkout).as_posix() for path in (cpp_modules if cpp else modules)
            if path.name == request.target
        }
    if not targets:
        # An existing Python module like acme.ts has the same spelling as a TypeScript filename.
        if file_graph and not seen_target_file and all(part.isidentifier() for part in request.target.split(".")):
            python_report = find_dependencies(checkout, source, roots, grants, request, limit, budget, python_only=True)
            if python_report["status"] != "unavailable":
                return python_report
        degraded.append("dependency_target_missing" if revisions else "dependency_graph_unavailable")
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
            sites = edge_sites.get(edge) if file_graph else graph.get_import_sites(origin, destination)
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
            relationship = {
                "kind": "includes" if cpp else "imports", "importer": origin_path, "imported": destination_path,
                "imported_revision": revisions[imported], "depth": distance + 1,
            }
            if ecmascript:
                exact = next((item for item in sites if relative_candidates(Path(importer), item.source)[0] == Path(imported)), None)
                if exact is not None:
                    site = exact
                else:
                    relationship["resolution"] = {"policy": RELATIVE_RESOLUTION, "specifier": site.source}
                    if not relative_resolution_is_current(checkout, relationship, roots):
                        report["withheld"].append({"file_path": origin_path, "status": "unverifiable",
                                                   "reason": "dependency_resolution_changed"})
                        continue
            elif cpp:
                for site in sorted(sites, key=lambda item: item.conditional):
                    form = getattr(site, "form", "quote")
                    quote_only = relative_quote_roots if form == "quote" else []
                    relationship["resolution"] = {
                        "policy": CPP_INCLUDE_RESOLUTION, "specifier": site.source,
                        "include_roots": relative_include_roots, "conditional": site.conditional,
                    }
                    if form == "angle" or quote_only:
                        relationship["resolution"].update(
                            policy=CPP_HEADER_RESOLUTION, form=form, quote_include_roots=quote_only,
                        )
                    if compilation is not None:
                        relationship["resolution"].update(
                            policy=CPP_COMPILE_RESOLUTION, form=form, quote_include_roots=quote_only,
                            compilation=compilation.reference(),
                        )
                    if cpp_resolution_is_current(checkout, relationship, roots, check_compilation=False):
                        break
                else:
                    report["withheld"].append({"file_path": origin_path, "status": "unverifiable",
                                               "reason": "dependency_resolution_changed"})
                    continue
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
            results[key]["relationships"].append(relationship)
            if include_python_import_lines and language == "python":
                rows = results[key].get("python_import_lines", ())
                results[key]["python_import_lines"] = sorted(set(rows).union(site.start_line for site in sites))[:32]
            confirmed += 1
            if (other, direction) not in visited:
                visited.add((other, direction))
                queue.append((other, distance + 1, direction))
    if report["withheld"]:
        degraded.append("dependency_sources_changed")
    if any(row.get("reason") == "dependency_resolution_changed" for row in report["withheld"]):
        degraded.append("dependency_resolution_unverified")
    if compilation is not None and not compilation_reference_is_current(
        checkout, compilation.reference(), roots, stop=budget.stop,
    ):
        degraded.append("cpp_compilation_database_changed")
        return {**report, "status": "unavailable"}
    report["results"] = list(results.values())
    return report
