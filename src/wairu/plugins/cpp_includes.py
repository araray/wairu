"""Resolve literal C++ includes against authorized workspace paths."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from wairu.plugins.workspace import open_canonical_directory

if TYPE_CHECKING:
    from semantiscan.analysis import CppIncludeSite, DependencyGraph

    from wairu.plugins.lexical_search import SearchBudget

CPP_FILE_SUFFIXES = frozenset({
    ".c++", ".cc", ".cpp", ".cxx", ".h", ".h++", ".hh", ".hpp", ".hxx",
    ".inl", ".ipp", ".tcc", ".tpp", ".txx",
})
CPP_INCLUDE_RESOLUTION = "cpp-quoted-workspace-v1"
_EXCLUDED_PARTS = frozenset({".git", ".hg", ".svn"})
_MAX_INCLUDE_ROOTS = 16


def _portable_path(value: str) -> PurePosixPath | None:
    if (not isinstance(value, str) or not 1 <= len(value.encode()) <= 1024
            or not value.isprintable() or any(char in value for char in '\\:*?"<>|')):
        return None
    path = PurePosixPath(value)
    return path if not path.is_absolute() else None


def include_root_paths(values) -> tuple[Path, ...]:
    """Accept bounded, checkout-relative include roots from the trusted profile."""
    if not isinstance(values, list) or len(values) > _MAX_INCLUDE_ROOTS:
        raise ValueError("cpp_include_roots must be a list of up to 16 checkout-relative directories")
    roots = []
    for value in values:
        path = _portable_path(value)
        if path is None or ".." in path.parts or _EXCLUDED_PARTS.intersection(path.parts):
            raise ValueError("cpp_include_roots must contain checkout-relative directories")
        roots.append(Path(path))
    return tuple(dict.fromkeys(roots))


def _include_candidates(importer: Path, specifier: str, include_roots: tuple[Path, ...]) -> tuple[Path, ...]:
    path = _portable_path(specifier)
    if path is None or not path.name or path.name == ".." or specifier.endswith("/"):
        return ()
    # Leading parents start from known directories. An interior parent may
    # traverse a missing directory or a symlink, which lexical normpath hides.
    first_local = next((index for index, part in enumerate(path.parts) if part != ".."), len(path.parts))
    if ".." in path.parts[first_local:]:
        return ()
    return tuple(dict.fromkeys(
        Path(os.path.normpath(root / path)) for root in (importer.parent, *include_roots)
    ))


def _within_scope(path: Path, checkout: Path, roots: list[Path]) -> bool:
    return (path.is_relative_to(checkout) and not _EXCLUDED_PARTS.intersection(path.relative_to(checkout).parts)
            and any(path.is_relative_to(root) for root in roots))


def prepare_include_roots(values, checkout: Path, roots: list[Path]) -> tuple[tuple[Path, ...], int]:
    include_roots = []
    excluded = 0
    for relative in include_root_paths(values):
        path = checkout / relative
        try:
            permitted = _within_scope(path, checkout, roots) and path.resolve() == path
        except (OSError, RuntimeError):
            permitted = False
        if permitted:
            include_roots.append(path)
        else:
            excluded += 1
    return tuple(include_roots), excluded


def recorded_include_candidates(importer: Path, imported: Path, resolution: dict) -> tuple[Path, ...]:
    """Reconstruct the search prefix ending at the recorded include target."""
    if (not isinstance(resolution, dict)
            or resolution.keys() != {"policy", "specifier", "include_roots", "conditional"}
            or resolution["policy"] != CPP_INCLUDE_RESOLUTION or type(resolution["conditional"]) is not bool):
        return ()
    try:
        roots = include_root_paths(resolution["include_roots"])
    except ValueError:
        return ()
    if [path.as_posix() for path in roots] != resolution["include_roots"]:
        return ()
    candidates = _include_candidates(importer, resolution["specifier"], roots)
    return candidates[:candidates.index(imported) + 1] if imported in candidates else ()


def cpp_resolution_is_current(checkout: Path, edge: dict, roots: list[Path]) -> bool:
    importer, imported = (Path(edge[key]) for key in ("importer", "imported"))
    candidates = recorded_include_candidates(importer, imported, edge["resolution"])
    if not candidates or any(not _within_scope(checkout / path, checkout, roots) for path in candidates):
        return False
    # The caller reads the selected regular file and verifies its revision.
    # An earlier entry, including a symlink, prevents this resolution.
    for candidate in candidates[:-1]:
        path = checkout / candidate
        try:
            with open_canonical_directory(path.parent) as parent:
                if parent is None:
                    path.lstat()
                else:
                    os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError:
            return False
        return False
    return True


def build_cpp_include_graph(
    checkout: Path, modules: dict[Path, tuple[CppIncludeSite, ...]], include_roots: tuple[Path, ...], budget: SearchBudget,
) -> tuple[DependencyGraph, dict[tuple[str, str], list[CppIncludeSite]], int]:
    from semantiscan.analysis import DependencyGraph, ModuleDependency

    graph = DependencyGraph()
    module_ids = {path: path.relative_to(checkout).as_posix() for path in modules}
    for path, module_id in module_ids.items():
        graph.add_module(ModuleDependency(str(path), module_id))
    edge_sites: dict[tuple[str, str], list[CppIncludeSite]] = {}
    unresolved = 0
    for path, sites in modules.items():
        origin = module_ids[path]
        for site in sites:
            budget.check()
            candidates = _include_candidates(path, site.source, include_roots)
            target = next((module_ids[candidate] for candidate in candidates if candidate in module_ids), None)
            if target is None:
                unresolved += 1
            elif origin != target:
                graph.add_edge(origin, target)
                edge_sites.setdefault((origin, target), []).append(site)
    return graph, edge_sites, unresolved
