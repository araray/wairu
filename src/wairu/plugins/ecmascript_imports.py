"""Extract static ECMAScript dependencies using the JavaScript and TypeScript grammars."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from wairu.plugins.lexical_search import SearchBudget, SearchSkip

if TYPE_CHECKING:
    from semantiscan.analysis import DependencyGraph
    from tree_sitter import Language

JAVASCRIPT_EXTENSIONS = frozenset({".js", ".jsx", ".mjs", ".cjs"})
TYPESCRIPT_EXTENSIONS = frozenset({".ts", ".tsx", ".mts", ".cts"})
ECMASCRIPT_EXTENSIONS = JAVASCRIPT_EXTENSIONS | TYPESCRIPT_EXTENSIONS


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


def build_ecmascript_graph(
    checkout: Path,
    modules: dict[Path, list[EcmascriptImport]],
    budget: SearchBudget,
) -> tuple[DependencyGraph, dict[tuple[str, str], list[EcmascriptImport]], int]:
    from semantiscan.analysis import DependencyGraph, ModuleDependency

    graph = DependencyGraph()
    module_ids = {path: path.relative_to(checkout).as_posix() for path in modules}
    for path, module_id in module_ids.items():
        graph.add_module(ModuleDependency(str(path), module_id))

    edge_sites: dict[tuple[str, str], list[EcmascriptImport]] = {}
    unresolved = 0
    for path, imports in modules.items():
        importer = module_ids[path]
        for site in imports:
            budget.check()
            if (
                not site.source.isprintable() or any(char in site.source for char in "\\%?#")
                or PurePosixPath(site.source.rsplit("/", 1)[-1]).suffix not in ECMASCRIPT_EXTENSIONS
            ):
                unresolved += 1
                continue
            # Resolve only exact relative specifiers against the already discovered source files.
            destination = Path(os.path.normpath(path.parent / site.source))
            imported = module_ids.get(destination)
            if imported is None:
                unresolved += 1
            elif importer != imported:
                graph.add_edge(importer, imported)
                edge_sites.setdefault((importer, imported), []).append(site)
    return graph, edge_sites, unresolved
