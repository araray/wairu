"""Resolve immutable Git workspace files for managed execution and review."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
from dataclasses import asdict
from pathlib import Path

from wairu.git_environment import git_blob_hasher, read_git_output
from wairu.plugins.workspace import resolve_workspace_path

_GIT_ID = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_MAX_FILES = 4096
_MAX_BYTES = 32 * 1024 * 1024
_MAX_PAGE = 32 * 1024
_MODES = {"100644", "100755"}


def _valid_git_ref(ref):
    return isinstance(ref, str) and 0 < len(ref) <= 128 and ref.isprintable()


def valid_snapshot(source):
    return (
        isinstance(source, dict) and set(source) == {"revision", "sha256", "byte_count", "file_count"}
        and isinstance(source["revision"], str) and _GIT_ID.fullmatch(source["revision"]) is not None
        and isinstance(source["sha256"], str) and _SHA256.fullmatch(source["sha256"]) is not None
        and type(source["byte_count"]) is int and 1 <= source["byte_count"] <= _MAX_BYTES
        and type(source["file_count"]) is int and 1 <= source["file_count"] <= _MAX_FILES
    )


async def _tree(workspace, ref, chosen=None):
    from llmcore.agents.sandbox.managed_workspace import workspace_path

    if not _valid_git_ref(ref):
        raise ValueError("Use an explicit Git commit or ref for managed source.")
    if chosen is not None:
        workspace_path(chosen)
    commit, prefix = await asyncio.gather(
        read_git_output(workspace, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}", limit=128),
        read_git_output(workspace, "rev-parse", "--show-prefix", limit=8192),
    )
    revision = commit.decode("ascii").strip()
    if not _GIT_ID.fullmatch(revision):
        raise ValueError("Git did not resolve a complete commit ID.")
    base = prefix.decode("utf-8").removesuffix("\n")
    selector = base + (chosen or "")
    raw = await read_git_output(
        workspace, "ls-tree", "--full-tree", "-r", "-l", "-z", revision, "--",
        *((selector,) if selector else ()), limit=2 * 1024 * 1024,
    )
    entries = {}
    volume = 0
    for row in raw.split(b"\0"):
        if not row:
            continue
        metadata, name = row.split(b"\t", maxsplit=1)
        path = name.decode("utf-8")
        if not path.startswith(base):
            raise ValueError("Git returned a file outside the selected workspace.")
        if chosen is not None and path != selector:
            continue
        relative = workspace_path(path.removeprefix(base))
        mode, kind, oid, length = metadata.decode("ascii").split()
        if mode not in _MODES or kind != "blob":
            raise ValueError("Managed source requires regular Git files. A tracked entry uses another file type.")
        if not _GIT_ID.fullmatch(oid) or len(oid) != len(revision) or not length.isdecimal() or relative in entries:
            raise ValueError("Git returned invalid workspace metadata.")
        size = int(length)
        entries[relative] = oid, size, mode == "100755"
        volume += size
        if len(entries) > _MAX_FILES or volume > _MAX_BYTES:
            raise ValueError("Managed source exceeds 4096 files or 32 MiB.")
    if not entries:
        raise ValueError("No matching committed files in the selected Git workspace.")
    return revision, entries


async def _blobs(workspace, entries):
    objects = {}
    for oid, size, _ in entries.values():
        if objects.setdefault(oid, size) != size:
            raise ValueError("Git returned conflicting blob sizes.")
    data = await read_git_output(
        workspace, "cat-file", "--batch",
        input_bytes=("\n".join(objects) + "\n").encode("ascii"),
        limit=sum(objects.values()) + len(objects) * 128,
    )
    cursor = 0
    contents = {}
    for oid, size in objects.items():
        header = f"{oid} blob {size}\n".encode("ascii")
        if not data.startswith(header, cursor):
            raise ValueError("Git returned an unexpected workspace blob.")
        cursor += len(header)
        end = cursor + size
        content = data[cursor:end]
        hasher = git_blob_hasher(oid, size)
        hasher.update(content)
        if data[end:end + 1] != b"\n" or hasher.hexdigest() != oid:
            raise ValueError("Git workspace bytes differ from the selected blob.")
        contents[oid] = content
        cursor = end + 1
    if cursor != len(data):
        raise ValueError("Git returned extra workspace bytes.")
    return contents


def _check_paths(workspace, entries, allowed_dirs):
    for path in entries:
        resolve_workspace_path(str(workspace / path), allowed_dirs)


async def capture_source(workspace, ref, *, allowed_dirs=()):
    from llmcore.agents.sandbox.managed_workspace import pack_workspace

    workspace = Path(workspace)
    revision, entries = await _tree(workspace, ref)
    if allowed_dirs:
        await asyncio.to_thread(_check_paths, workspace, entries, allowed_dirs)
    contents = await _blobs(workspace, entries)
    files = [(path, executable, contents[oid]) for path, (oid, _, executable) in sorted(entries.items())]
    binding, archive = await asyncio.to_thread(pack_workspace, files, revision=revision)
    return {**asdict(binding), "file_count": len(files)}, archive


async def read_committed_blob(workspace, ref, path, *, allowed_dirs=(), max_bytes=_MAX_BYTES):
    """Read and verify one regular file from the specified Git revision."""
    workspace = Path(workspace)
    revision, entries = await _tree(workspace, ref, path)
    if allowed_dirs:
        await asyncio.to_thread(_check_paths, workspace, entries, allowed_dirs)
    (oid, size, _), = entries.values()
    if size > max_bytes:
        raise ValueError(f"The committed file exceeds the {max_bytes:,}-byte read limit.")
    return revision, oid, (await _blobs(workspace, entries))[oid]


async def read_source(workspace, ref, path, offset=0, limit=4096, encoding="text", *, allowed_dirs=()):
    if (
        type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= _MAX_PAGE
        or encoding not in ("text", "base64")
    ):
        raise ValueError("Use a nonnegative byte cursor, a page up to 32768 bytes and text or base64 encoding.")
    workspace = Path(workspace)
    revision, entries = await _tree(workspace, ref, path)
    if allowed_dirs:
        await asyncio.to_thread(_check_paths, workspace, entries, allowed_dirs)
    (oid, size, _), = entries.values()
    if offset > size:
        raise ValueError("Source byte cursor exceeds the committed file size.")
    content = (await _blobs(workspace, entries))[oid]
    end = min(offset + limit, size)
    chunk = content[offset:end]
    return {
        "revision": revision, "path": path, "blob": oid, "sha256": hashlib.sha256(content).hexdigest(),
        "offset": offset, "next_offset": end, "total_bytes": size, "eof": end == size,
        encoding: base64.b64encode(chunk).decode("ascii") if encoding == "base64" else chunk.decode("utf-8", "replace"),
    }
