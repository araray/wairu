"""Extract static ECMAScript dependencies using the JavaScript and TypeScript grammars."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from wairu.plugins.lexical_search import SearchBudget, SearchSkip
from wairu.plugins.workspace import open_canonical_directory

if TYPE_CHECKING:
    from semantiscan.analysis import DependencyGraph
    from tree_sitter import Language

JAVASCRIPT_EXTENSIONS = frozenset({".js", ".jsx", ".mjs", ".cjs"})
TYPESCRIPT_EXTENSIONS = frozenset({".ts", ".tsx", ".mts", ".cts"})
ECMASCRIPT_EXTENSIONS = JAVASCRIPT_EXTENSIONS | TYPESCRIPT_EXTENSIONS
RELATIVE_RESOLUTION = "ecmascript-relative-v1"
_EMITTED_EXTENSIONS = {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}
_UNSCANNED = frozenset({".git", ".hg", ".svn", "node_modules"})


@dataclass(frozen=True)
class EcmascriptImport:
    source: str
    start_line: int
    end_line: int


@lru_cache(maxsize=3)
def _language(grammar: str) -> Language:
    from tree_sitter import Language, Parser

    if grammar == "javascript":
        from tree_sitter_javascript import language as javascript_language

        capsule = javascript_language()
    else:
        from tree_sitter_typescript import language_tsx, language_typescript

        capsule = language_tsx() if grammar == "tsx" else language_typescript()
    try:
        language = Language(capsule)
        Parser(language)
    except ValueError as exc:
        raise ImportError(f"Incompatible Tree-sitter grammar: {grammar}") from exc
    return language


def extract_ecmascript_imports(
    path: Path, data: bytes, budget: SearchBudget, *, max_sites: int,
) -> list[EcmascriptImport]:
    from tree_sitter import Parser

    text = data.decode("utf-8")
    if text and text.splitlines() != text.replace("\r\n", "\n").removesuffix("\n").split("\n"):
        raise SearchSkip("unsupported_line_endings")
    grammar = "javascript" if path.suffix in JAVASCRIPT_EXTENSIONS else (
        "tsx" if path.suffix == ".tsx" else "typescript"
    )
    tree = Parser(_language(grammar)).parse(data)
    budget.check()
    root = tree.root_node
    if root.has_error:
        raise SearchSkip("unparseable_ecmascript")
    sites = []
    cursor = tree.walk()
    if cursor.goto_first_child():
        while True:
            budget.check()
            statement = cursor.node
            if statement.type in {"import_statement", "export_statement"}:
                source = statement.child_by_field_name("source")
                if source is not None and source.type == "string":
                    specifier = data[source.start_byte + 1:source.end_byte - 1].decode("utf-8")
                    if specifier.startswith(("./", "../")):
                        sites.append(EcmascriptImport(
                            specifier, statement.start_point.row + 1, statement.end_point.row + 1,
                        ))
                        if len(sites) == max_sites:
                            break
            if not cursor.goto_next_sibling():
                break
    return sites


def relative_candidates(importer: Path, specifier: str) -> tuple[Path, ...]:
    """List local source alternatives without executing a loader or build configuration."""
    if (not isinstance(specifier, str) or not 1 <= len(specifier) <= 1024
            or not specifier.startswith(("./", "../")) or specifier.endswith("/")
            or not specifier.isprintable() or any(char in specifier for char in "\\%?#:")):
        return ()
    base = Path(os.path.normpath(importer.parent / specifier))
    if not base.name or base.name == "..":
        return ()
    suffix = PurePosixPath(specifier).suffix
    if suffix in ECMASCRIPT_EXTENSIONS:
        extensions = _EMITTED_EXTENSIONS.get(suffix, ()) if importer.suffix in TYPESCRIPT_EXTENSIONS else ()
        return (base, *(base.with_suffix(extension) for extension in extensions))
    extensions = sorted(ECMASCRIPT_EXTENSIONS)
    return (base, *(base.with_name(base.name + extension) for extension in extensions),
            *(base / ("index" + extension) for extension in extensions))


def recorded_relative_candidates(importer: Path, imported: Path, resolution: dict) -> tuple[Path, ...]:
    if (not isinstance(resolution, dict) or resolution.keys() != {"policy", "specifier"}
            or resolution["policy"] != RELATIVE_RESOLUTION):
        return ()
    candidates = relative_candidates(importer, resolution["specifier"])
    return candidates if imported in candidates[1:] else ()


def relative_resolution_is_current(checkout: Path, edge: dict, roots: list[Path]) -> bool:
    importer, imported = (checkout / edge[key] for key in ("importer", "imported"))
    candidates = recorded_relative_candidates(importer, imported, edge["resolution"])
    if not candidates or any(
        not path.is_relative_to(checkout) or not any(path.is_relative_to(root) for root in roots)
        or _UNSCANNED.intersection(path.relative_to(checkout).parts) for path in candidates
    ):
        return False
    base = candidates[0]
    directory_lookup = PurePosixPath(edge["resolution"]["specifier"]).suffix not in ECMASCRIPT_EXTENSIONS
    for candidate in candidates:
        if candidate == imported:
            continue  # The caller verifies the selected file and its revision.
        try:
            with open_canonical_directory(candidate.parent) as parent:
                mode = (candidate.lstat().st_mode if parent is None else
                        os.stat(candidate.name, dir_fd=parent, follow_symlinks=False).st_mode)
        except FileNotFoundError:
            continue
        except OSError:
            return False
        if not (directory_lookup and candidate == base and stat.S_ISDIR(mode)):
            return False
    return True


def build_ecmascript_graph(
    checkout: Path,
    modules: dict[Path, list[EcmascriptImport]],
    budget: SearchBudget,
) -> tuple[DependencyGraph, dict[tuple[str, str], list[EcmascriptImport]], int, int]:
    from semantiscan.analysis import DependencyGraph, ModuleDependency

    graph = DependencyGraph()
    module_ids = {path: path.relative_to(checkout).as_posix() for path in modules}
    for path, module_id in module_ids.items():
        graph.add_module(ModuleDependency(str(path), module_id))

    edge_sites: dict[tuple[str, str], list[EcmascriptImport]] = {}
    unresolved = ambiguous = 0
    for path, imports in modules.items():
        importer = module_ids[path]
        for site in imports:
            budget.check()
            candidates = relative_candidates(path, site.source)
            exact = module_ids.get(candidates[0]) if candidates else None
            alternatives = [module_ids[target] for target in candidates[1:] if target in module_ids] if exact is None else []
            if len(alternatives) > 1:
                ambiguous += 1
                continue
            imported = exact or next(iter(alternatives), None)
            if imported is None:
                unresolved += 1
            elif importer != imported:
                graph.add_edge(importer, imported)
                edge_sites.setdefault((importer, imported), []).append(site)
    return graph, edge_sites, unresolved, ambiguous
