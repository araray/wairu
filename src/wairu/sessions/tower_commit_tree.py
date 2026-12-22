"""Represent a sealed checkout as Git objects without taking live index contents."""

import hashlib
import os
import stat
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from wairu.git_environment import git_blob_hasher
from wairu.sessions.worktrees import (
    _check_owned_paths,
    _checkout_entry,
    _checkout_line,
    _exact_oid,
    _file_identity,
    _git,
    _hash_file,
    _physical_entries,
    _tree_entries,
)


def _write_blob(checkout, file, info, mode, data, expected):
    args = ("hash-object", "-w", "--no-filters", "--stdin")
    if mode == "120000":
        written = _git(checkout, *args, input_data=data).stdout
    else:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(file, flags), "rb") as source:
            if _file_identity(os.fstat(source.fileno())) != _file_identity(info):
                raise ValueError("A sealed worker file changed while saving its Git object")
            written = _git(checkout, *args, input_file=source).stdout
            if _file_identity(os.fstat(source.fileno())) != _file_identity(info):
                raise ValueError("A sealed worker file changed while saving its Git object")
    if _exact_oid(written) != expected:
        raise ValueError("A sealed worker file changed while saving its Git object")


def _snapshot(checkout, parent):
    nodes, blobs = {}, {}
    seal = hashlib.sha256()
    root = checkout.lstat()
    for file, info in _physical_entries(checkout, skip_nested_git=False):
        relative = file.relative_to(checkout).as_posix()
        if file.name.casefold() == ".git" or info.st_dev != root.st_dev:
            raise ValueError(f"Cannot commit worktree entry {relative!r}")
        entry = _checkout_entry(file, info)
        seal.update(_checkout_line(relative, entry))
        if stat.S_ISDIR(info.st_mode):
            nodes[relative] = "040000", None
            continue
        if stat.S_ISLNK(info.st_mode):
            mode = "120000"
            data = os.fsencode(entry[1])
            digest = git_blob_hasher(parent, len(data))
            digest.update(data)
            oid = digest.hexdigest()
        elif stat.S_ISREG(info.st_mode):
            mode = "100755" if info.st_mode & stat.S_IXUSR else "100644"
            data = None
            oid = _hash_file(file, info, git_blob_hasher(parent, info.st_size))
        else:
            raise ValueError(f"Cannot commit worktree entry {relative!r}")
        nodes[relative] = mode, oid
        blobs[relative] = file, info, mode, data, oid
    return nodes, blobs, seal.hexdigest()


def _directory_entries(nodes):
    groups = defaultdict(dict)
    for name, value in nodes.items():
        directory, _, leaf = name.rpartition("/")
        groups[directory][leaf] = value
    return groups


def _write_tree(checkout, nodes, previous):
    groups, old_groups = _directory_entries(nodes), _directory_entries(previous)
    directories = [name for name, (mode, _) in nodes.items() if mode == "040000"]
    for directory in [*sorted(directories, key=lambda name: name.count("/"), reverse=True), ""]:
        entries = groups[directory]
        if directory and entries == old_groups.get(directory):
            oid = previous[directory][1]
        else:
            raw = bytearray()
            for leaf, (mode, identity) in entries.items():
                kind = "tree" if mode == "040000" else "blob"
                raw.extend(f"{mode} {kind} {identity}\t".encode("ascii") + os.fsencode(leaf) + b"\0")
            oid = _exact_oid(_git(checkout, "mktree", "-z", input_data=bytes(raw)).stdout)
        if not directory:
            return oid
        ancestor, _, leaf = directory.rpartition("/")
        groups[ancestor][leaf] = "040000", oid
    raise AssertionError("Missing root Git tree")


def replace_tree_entries(checkout: Path, revision: str, replacements: Mapping[str, tuple[str, str] | None]) -> str:
    """Apply exact regular-file Git entries to a retained tree without a checkout or index."""
    previous = _tree_entries(checkout, revision)
    files = {path: entry for path, entry in previous.items() if entry[0] != "040000"}
    for path, entry in replacements.items():
        if entry is None:
            files.pop(path, None)
        else:
            files[path] = entry
    nodes = dict(files)
    for path in files:
        for directory in PurePosixPath(path).parents:
            name = directory.as_posix()
            if name == ".":
                break
            if name in files:
                raise ValueError(f"An approved file conflicts with a retained directory at {name!r}")
            nodes[name] = "040000", None
    return _write_tree(checkout, nodes, previous)


def build_tree(checkout, parent, scopes, content_sha256, *, preview=False):
    previous = _tree_entries(checkout, parent)
    nodes, blobs, seal = _snapshot(checkout, parent)
    if seal != content_sha256:
        raise ValueError("The checkout differs from the settled worker's files")
    original_files = {name: entry for name, entry in previous.items() if entry[0] != "040000"}
    deleted = original_files.keys() - blobs.keys()
    modified = {name for name in blobs if nodes[name] != original_files.get(name)}
    changed = sorted(deleted | modified)
    if not changed:
        raise ValueError("The settled worker has no Git changes to commit")
    _check_owned_paths(scopes, changed)
    added = [name for name in blobs if name not in original_files]
    if added:
        ignored = _git(checkout, "ls-files", "--others", "--ignored", "--exclude-standard", "-z").stdout
        ignored_paths = set(os.fsdecode(ignored).split("\0"))
        if name := next((path for path in added if path in ignored_paths), None):
            raise ValueError(f"The worker's checkout includes an ignored path: {name!r}")
    groups = _directory_entries(nodes)
    directories = [name for name, (mode, _) in nodes.items() if mode == "040000"]
    if empty := next((name for name in directories if name not in groups), None):
        raise ValueError(f"The worker's checkout includes an empty directory: {empty!r}")
    if preview:
        return None, changed
    for name in changed:
        if name in blobs and nodes[name][1] != original_files.get(name, (None, None))[1]:
            _write_blob(checkout, *blobs[name])

    return _write_tree(checkout, nodes, previous), changed


def index_matches(checkout: Path, revision: str) -> bool:
    """Compare literal Git index entries, including staged modes and merges."""
    expected = {name: entry for name, entry in _tree_entries(checkout, revision).items() if entry[0] != "040000"}
    actual = {}
    for row in _git(checkout, "ls-files", "--stage", "-z").stdout.split(b"\0"):
        if row:
            fields, name = row.split(b"\t", 1)
            mode, oid, stage = fields.decode("ascii").split()
            if stage != "0":
                return False
            actual[os.fsdecode(name)] = mode, oid
    return actual == expected


def check_index_flags(checkout: Path) -> None:
    flags = _git(checkout, "ls-files", "-v", "-z").stdout.split(b"\0")
    if any(row[:1] == b"S" or row[:1].islower() for row in flags):
        raise ValueError("Clear skip-worktree and assume-unchanged flags before committing the worker files")
