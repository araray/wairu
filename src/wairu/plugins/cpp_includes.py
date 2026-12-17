"""Resolve literal C++ includes against authorized workspace paths."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from wairu.plugins.cpp_compile_database import compilation_reference_is_current, parse_compilation_reference
from wairu.plugins.workspace import open_canonical_directory

if TYPE_CHECKING:
    from semantiscan.analysis import CppIncludeSite, DependencyGraph

    from wairu.plugins.lexical_search import SearchBudget

CPP_FILE_SUFFIXES = frozenset({
    ".c++", ".cc", ".cpp", ".cxx", ".h", ".h++", ".hh", ".hpp", ".hxx",
    ".inl", ".ipp", ".tcc", ".tpp", ".txx",
})
CPP_INCLUDE_RESOLUTION = "cpp-quoted-workspace-v1"
CPP_HEADER_RESOLUTION = "cpp-header-workspace-v2"
CPP_COMPILE_RESOLUTION = "cpp-compile-command-v1"
_EXCLUDED_PARTS = frozenset({".git", ".hg", ".svn"})
_MAX_INCLUDE_ROOTS = 16


def _portable_path(value: str) -> PurePosixPath | None:
    if (not isinstance(value, str) or not 1 <= len(value.encode()) <= 1024
            or not value.isprintable() or any(char in value for char in '\\:*?"<>|')):
        return None
    path = PurePosixPath(value)
    return path if not path.is_absolute() else None


def include_root_paths(values, *, name="cpp_include_roots") -> tuple[Path, ...]:
    """Accept bounded, checkout-relative include roots from the trusted profile."""
    if not isinstance(values, list) or len(values) > _MAX_INCLUDE_ROOTS:
        raise ValueError(f"{name} must be a list of up to {_MAX_INCLUDE_ROOTS} checkout-relative directories")
    roots = []
    for value in values:
        path = _portable_path(value)
        if path is None or ".." in path.parts or _EXCLUDED_PARTS.intersection(path.parts):
            raise ValueError(f"{name} must contain checkout-relative directories")
        roots.append(Path(path))
    return tuple(dict.fromkeys(roots))


def _include_candidates(
    importer: Path, specifier: str, include_roots: tuple[Path, ...], *,
    form="quote", quote_roots: tuple[Path, ...] = (),
) -> tuple[Path, ...]:
    path = _portable_path(specifier)
    if path is None or not path.name or path.name == ".." or specifier.endswith("/"):
        return ()
    # Leading parents start from known directories. An interior parent may
    # traverse a missing directory or a symlink, which lexical normpath hides.
    first_local = next((index for index, part in enumerate(path.parts) if part != ".."), len(path.parts))
    if ".." in path.parts[first_local:]:
        return ()
    search = (importer.parent, *quote_roots, *include_roots) if form == "quote" else include_roots
    return tuple(dict.fromkeys(Path(os.path.normpath(root / path)) for root in search))


def _within_scope(path: Path, checkout: Path, roots: list[Path]) -> bool:
    return (path.is_relative_to(checkout) and not _EXCLUDED_PARTS.intersection(path.relative_to(checkout).parts)
            and any(path.is_relative_to(root) for root in roots))


def prepare_include_roots(values, checkout: Path, roots: list[Path], *, name="cpp_include_roots") -> tuple[tuple[Path, ...], int]:
    include_roots = []
    excluded = 0
    for relative in include_root_paths(values, name=name):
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
    if not isinstance(resolution, dict) or type(resolution.get("conditional")) is not bool:
        return ()
    common = {"policy", "specifier", "include_roots", "conditional"}
    policy = resolution.get("policy")
    if policy == CPP_INCLUDE_RESOLUTION and resolution.keys() == common:
        form, quote_values = "quote", []
    elif policy in (CPP_HEADER_RESOLUTION, CPP_COMPILE_RESOLUTION):
        fields = common | {"form", "quote_include_roots"}
        if policy == CPP_COMPILE_RESOLUTION:
            fields.add("compilation")
            if parse_compilation_reference(resolution.get("compilation")) is None:
                return ()
        if resolution.keys() != fields:
            return ()
        form, quote_values = resolution["form"], resolution["quote_include_roots"]
        if form not in ("quote", "angle") or (form == "angle" and quote_values != []):
            return ()
    else:
        return ()
    try:
        roots = include_root_paths(resolution["include_roots"])
        quote_roots = include_root_paths(quote_values, name="cpp_quote_include_roots")
    except ValueError:
        return ()
    if ([path.as_posix() for path in roots] != resolution["include_roots"]
            or [path.as_posix() for path in quote_roots] != quote_values):
        return ()
    candidates = _include_candidates(importer, resolution["specifier"], roots, form=form, quote_roots=quote_roots)
    return candidates[:candidates.index(imported) + 1] if imported in candidates else ()


def cpp_resolution_is_current(checkout: Path, edge: dict, roots: list[Path], *, check_compilation=True) -> bool:
    importer, imported = (Path(edge[key]) for key in ("importer", "imported"))
    candidates = recorded_include_candidates(importer, imported, edge["resolution"])
    if not candidates or any(not _within_scope(checkout / path, checkout, roots) for path in candidates):
        return False
    resolution = edge["resolution"]
    if check_compilation and resolution["policy"] == CPP_COMPILE_RESOLUTION:
        quote_roots = resolution["quote_include_roots"] if resolution["form"] == "quote" else None
        if not compilation_reference_is_current(
            checkout, resolution["compilation"], roots, include_roots=resolution["include_roots"], quote_roots=quote_roots,
        ):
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
    *, quote_roots: tuple[Path, ...] = (),
) -> tuple[DependencyGraph, dict[tuple[str, str], list[CppIncludeSite]], Counter[str]]:
    from semantiscan.analysis import DependencyGraph, ModuleDependency

    graph = DependencyGraph()
    module_ids = {path: path.relative_to(checkout).as_posix() for path in modules}
    for path, module_id in module_ids.items():
        graph.add_module(ModuleDependency(str(path), module_id))
    edge_sites: dict[tuple[str, str], list[CppIncludeSite]] = {}
    unresolved: Counter[str] = Counter()
    for path, sites in modules.items():
        origin = module_ids[path]
        for site in sites:
            budget.check()
            form = getattr(site, "form", "quote")
            candidates = _include_candidates(path, site.source, include_roots, form=form, quote_roots=quote_roots)
            target = next((module_ids[candidate] for candidate in candidates if candidate in module_ids), None)
            if target is None:
                unresolved["unresolved_angle_include" if form == "angle" else "unresolved_quoted_include"] += 1
            elif origin != target:
                graph.add_edge(origin, target)
                edge_sites.setdefault((origin, target), []).append(site)
    return graph, edge_sites, unresolved
