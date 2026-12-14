"""Use a bounded, immutable Git comparison as a workflow file roster."""

import asyncio
import os
import re
from pathlib import Path

from wairu.git_environment import GitOutputLimit, git_blob_hasher, read_git_output
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import contract_digest
from wairu.sessions.workflow_artifacts import SOURCE_LIMIT
from wairu.sessions.workflow_discovery import MAX_ROSTER_BYTES, MAX_SCAN_ENTRIES, is_roster_path
from wairu.sessions.workflow_review_policy import DEFAULT_REVIEW_MEMBERS

GIT_ROSTER_SCHEMA = "wairu.workflow.git-roster.v1"
_RAW_DIFF_LIMIT = 2 * 1024 * 1024
_METADATA_LIMIT = 32 * 1024
_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_MODES = ("100644", "100755")
_OMISSIONS = ("deleted", "non_regular", "unsupported_path")


def git_arguments(host, arguments):
    base, head = arguments["base"], arguments["head"]
    if not all(isinstance(commit, str) and _OID.fullmatch(commit) for commit in (base, head)) or len(base) != len(head):
        raise ValueError("Git workflow comparisons require full base and head commit IDs in the same object format")
    return {"base": base, "head": head, "path": host.target(arguments.get("path", "."))}


async def _checkout(path):
    repo = await read_git_output(path, "rev-parse", "--show-toplevel", limit=_METADATA_LIMIT)
    git_dir = await read_git_output(path, "rev-parse", "--absolute-git-dir", limit=_METADATA_LIMIT)
    return {
        "repository": str(await asyncio.to_thread(Path(os.fsdecode(repo.removesuffix(b"\n"))).resolve)),
        "git_dir": str(await asyncio.to_thread(Path(os.fsdecode(git_dir.removesuffix(b"\n"))).resolve)),
    }


async def prepare_git_roster(host, arguments):
    """Save the checkout identity before executing any discovery."""
    args = await asyncio.to_thread(git_arguments, host, arguments)
    path = Path(args["path"])
    checkout = await _checkout(path)
    if not path.is_relative_to(checkout["repository"]):
        raise ValueError("The workflow path is outside the selected Git checkout")
    return {"arguments": {**args, **checkout}}


def _parse_diff(raw, *, repo, root, scope, oid_width, max_items):
    result = {}
    omitted = dict.fromkeys(_OMISSIONS, 0)
    if not raw:
        return result, omitted
    fields = raw.split(b"\0")
    if fields.pop() or len(fields) % 2 or len(fields) // 2 > MAX_SCAN_ENTRIES:
        raise ValueError("Git workflow comparison has invalid records or exceeded its change limit")
    size = 0
    for metadata, name in zip(fields[::2], fields[1::2], strict=True):
        header = metadata.decode("ascii").split()
        if len(header) != 5 or not header[0].startswith(":") or header[-1] not in ("A", "M", "T", "D"):
            raise ValueError("Invalid raw record in the Git workflow comparison")
        _, mode, _, blob, status = header
        if len(blob) != oid_width or not _OID.fullmatch(blob):
            raise ValueError("Invalid Git blob identity in workflow comparison")
        if status == "D":
            omitted["deleted"] += 1
            continue
        if mode not in _MODES:
            omitted["non_regular"] += 1
            continue
        try:
            item = name.decode("utf-8")
        except UnicodeDecodeError:
            omitted["unsupported_path"] += 1
            continue
        target = repo / item
        if not is_roster_path(item) or not target.is_relative_to(scope):
            raise ValueError("Git workflow comparison returned a path outside its literal scope")
        path = target.relative_to(root).as_posix()
        if path in result:
            raise ValueError("Git workflow comparison returned one path more than once")
        result[path] = {"path": path, "blob": blob, "mode": mode}
        size += len(path.encode())
        if len(result) > max_items or size > MAX_ROSTER_BYTES:
            raise ValueError("Git workflow comparison exceeded its roster limit")
    return result, omitted


def _blob_revision(blob, content):
    digest = git_blob_hasher(blob, len(content))
    digest.update(content)
    if digest.hexdigest() != blob:
        raise ValueError("Git returned bytes that differ from the selected blob identity")
    return byte_revision(content)


def bind_review_git_head(workspace, record):
    """Select exact Git blobs from the succeeded workflow roster."""
    collection = record.get("collection") or {}
    if record.get("state") != "succeeded" or collection.get("schema") != GIT_ROSTER_SCHEMA:
        raise ValueError("A git-head review requires a settled git.changed_files roster")
    arguments = record["request"]["arguments"]
    return [
        {
            "path": str(Path(workspace) / item["path"]), "revision": item["revision"],
            "git": {
                "repository": arguments["repository"], "git_dir": arguments["git_dir"],
                "head": collection["head"], "blob": item["blob"],
            },
        }
        for item in collection["items"]
    ]


async def read_review_git_blob(source, revision):
    """Verify the approved object without opening any working-tree file."""
    repo = Path(source["repository"])
    blob = source["blob"]
    if not _OID.fullmatch(blob):
        raise ValueError("Invalid approved Git blob identifier")
    try:
        content = await read_git_output(
            repo, "--git-dir", source["git_dir"], "cat-file", "blob", blob, limit=SOURCE_LIMIT,
        )
    except ValueError as exc:
        raise ValueError("The approved Git blob is unavailable") from exc
    if _blob_revision(blob, content) != revision:
        raise ValueError("The numbered read differs from the approved Git blob")
    return content


async def discover_git_files(host, *, path, base, head, repository, git_dir):
    """Project regular head blobs and pin their full byte revisions."""
    scope, repo = Path(path), Path(repository)
    try:
        async with asyncio.timeout(45):
            if not scope.is_relative_to(repo) or await _checkout(scope) != {
                "repository": repository, "git_dir": git_dir,
            }:
                raise ValueError("The Git workflow checkout changed after preparation")
            for commit in dict.fromkeys((base, head)):
                actual = await read_git_output(repo, "rev-parse", "--verify", "--end-of-options",
                                               f"{commit}^{{commit}}", limit=128)
                if actual != (commit + "\n").encode("ascii"):
                    raise ValueError("The selected Git object is not an exact commit")
            pathspec = () if scope == repo else (scope.relative_to(repo).as_posix(),)
            raw = await read_git_output(
                repo, "diff", "--raw", "--no-abbrev", "-z", "--no-renames", "--no-relative", "--no-ext-diff",
                "--no-textconv", "--no-color", "--submodule=short", "--ignore-submodules=none",
                base, head, "--", *pathspec,
                limit=_RAW_DIFF_LIMIT,
            )
            changes, omitted = _parse_diff(
                raw, repo=repo, root=host.root, scope=scope, oid_width=len(head), max_items=host.discovery_limit,
            )
            revisions = {}
            for item in changes.values():
                blob = item["blob"]
                if blob not in revisions:
                    content = await read_git_output(repo, "cat-file", "blob", blob, limit=SOURCE_LIMIT)
                    revisions[blob] = _blob_revision(blob, content)
                item["revision"] = revisions[blob]
    except GitOutputLimit as exc:
        raise ValueError("Git workflow comparison or committed blob exceeded its byte limit") from exc
    except TimeoutError as exc:
        raise ValueError("Git workflow comparison exceeded its time limit") from exc
    files = sorted(changes)
    collection = {
        "schema": GIT_ROSTER_SCHEMA, "scope": scope.relative_to(host.root).as_posix(), "base": base, "head": head,
        "items": [changes[item] for item in files], "omitted": omitted,
    }
    return {"files": files, "count": len(files), "base": base, "head": head, "omitted": sum(omitted.values()),
            "collection": {**collection, "sha256": contract_digest(collection)}}


def _valid_entry(entry, scope, width):
    return (
        isinstance(entry, dict) and is_roster_path(entry.get("path"))
        and Path(entry["path"]).is_relative_to(scope)
        and isinstance(entry.get("blob"), str) and len(entry["blob"]) == width and _OID.fullmatch(entry["blob"])
        and entry.get("mode") in _MODES
        and isinstance(entry.get("revision"), str) and _REVISION.fullmatch(entry["revision"])
    )


def validate_git_roster(collection, outputs, arguments, workspace, *, max_items=DEFAULT_REVIEW_MEMBERS):
    if not isinstance(collection, dict) or not isinstance(outputs, dict):
        raise ValueError("Invalid Git workflow roster receipt")
    scope = Path(arguments["path"]).relative_to(workspace)
    base, head = arguments["base"], arguments["head"]
    omitted, items = collection.get("omitted"), collection.get("items")
    if (
        collection.get("schema") != GIT_ROSTER_SCHEMA
        or (collection.get("base"), collection.get("head"), collection.get("scope")) != (base, head, scope.as_posix())
        or not isinstance(omitted, dict) or set(omitted) != set(_OMISSIONS)
        or any(type(value) is not int or value < 0 for value in omitted.values())
        or not isinstance(items, list) or len(items) > max_items
        or len(items) + sum(omitted.values()) > MAX_SCAN_ENTRIES
        or not all(_valid_entry(item, scope, len(head)) for item in items)
        or collection.get("sha256") != contract_digest({key: value for key, value in collection.items() if key != "sha256"})
    ):
        raise ValueError("Invalid Git workflow roster receipt")
    files = [entry["path"] for entry in items]
    expected = {"files": files, "count": len(files), "base": base, "head": head, "omitted": sum(omitted.values())}
    if (
        files != sorted(set(files)) or sum(len(path.encode()) for path in files) > MAX_ROSTER_BYTES
        or not set(outputs) <= expected.keys() or any(expected[key] != value for key, value in outputs.items())
    ):
        raise ValueError("Git workflow exports differ from the committed roster")


def git_roster_summary(collection):
    return {key: collection[key] for key in ("base", "head", "scope", "omitted", "sha256")}
