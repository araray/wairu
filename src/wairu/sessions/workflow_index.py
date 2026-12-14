"""Turn a recorded Semantiscan ranking into a scoped, revision-bound roster."""

import asyncio
import re
from collections import defaultdict
from pathlib import Path

from wairu.sessions.council_index import RegisteredIndex
from wairu.sessions.council_search import read_search_grant
from wairu.sessions.journal import contract_digest
from wairu.sessions.workflow_discovery import MAX_ROSTER_BYTES, is_roster_path
from wairu.sessions.workflow_review_policy import DEFAULT_REVIEW_MEMBERS

INDEX_ROSTER_SCHEMA = "wairu.workflow.index-roster.v1"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_OMISSIONS = ("outside_scope", "incompatible_revision", "conflicting_revision", "duplicate_source", "limit")
_MAX_RANKS = 24


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def index_arguments(host, arguments):
    search_id = arguments["search_id"]
    limit = arguments.get("limit", host.discovery_limit)
    if not _matches(_DIGEST, search_id):
        raise ValueError("Use a recorded Semantiscan search ID")
    if type(limit) is not int or not 1 <= limit <= host.discovery_limit:
        raise ValueError(f"Choose between 1 and {host.discovery_limit} ranked workflow files")
    return {"path": host.target(arguments.get("path", ".")), "search_id": search_id, "limit": limit}


def _select_hits(search, scope, limit):
    hits = search["candidates"]
    if len(hits) > _MAX_RANKS:
        raise ValueError("The ranked observation exceeds the workflow limit")
    scoped = []
    revisions = defaultdict(set)
    omitted = dict.fromkeys(_OMISSIONS, 0)
    for rank, hit in enumerate(hits, 1):
        path, revision = hit["source"], hit["revision"]
        if (
            hit["rank"] != rank or not is_roster_path(path)
            or path not in search["allowed_sources"] or not isinstance(revision, str)
        ):
            raise ValueError("Invalid source in the ranked workflow observation")
        if not Path(path).is_relative_to(scope):
            omitted["outside_scope"] += 1
            continue
        revisions[path].add(revision)
        scoped.append(hit)
    items = []
    seen = set()
    for hit in scoped:
        path, revision = hit["source"], hit["revision"]
        if len(revisions[path]) != 1:
            omitted["conflicting_revision"] += 1
        elif not _matches(_REVISION, revision):
            omitted["incompatible_revision"] += 1
        elif path in seen:
            omitted["duplicate_source"] += 1
        else:
            seen.add(path)
            if len(items) == limit:
                omitted["limit"] += 1
                continue
            items.append({
                "path": path, "revision": revision, "rank": hit["rank"], "chunk_id": hit["chunk_id"],
                "content_sha256": hit["content_sha256"], "bytes": hit["bytes"],
            })
    if sum(len(item["path"].encode()) for item in items) > MAX_ROSTER_BYTES:
        raise ValueError("Ranked workflow file paths exceed the roster byte limit")
    return items, omitted


async def discover_index_files(host, journal, *, path, search_id, limit):
    workspace = str(host.root)
    scope = Path(path).relative_to(host.root)
    search = await asyncio.to_thread(read_search_grant, journal, workspace, search_id)
    items, omitted = _select_hits(search, scope, limit)
    if items:
        index = await asyncio.to_thread(
            RegisteredIndex, search["index"]["id"], journal=journal, workspace=workspace,
        )
        if index.provenance() != search["index"]:
            raise ValueError("Ranked workflow observation differs from its registered index")
        selection = await asyncio.to_thread(index.read, [item["chunk_id"] for item in items])
        chunks = {chunk.chunk_id: chunk for chunk in selection.chunks}
        for item in items:
            chunk = chunks.get(item["chunk_id"])
            if (
                chunk is None or index.source(chunk.chunk_id) != (item["path"], item["revision"])
                or chunk.content_digest != item["content_sha256"] or len(chunk.content.encode()) != item["bytes"]
            ):
                raise ValueError("Ranked workflow evidence differs from the registered chunk")
    collection = {
        "schema": INDEX_ROSTER_SCHEMA, "scope": scope.as_posix(), "search_id": search_id,
        "index": search["index"], "ranking_sha256": search["ranking_sha256"],
        "items": items, "omitted": omitted,
    }
    return {**_exports(collection), "collection": {**collection, "sha256": contract_digest(collection)}}


def _exports(collection):
    return {
        "files": [entry["path"] for entry in collection["items"]],
        "count": len(collection["items"]),
        "search_id": collection["search_id"],
        "ranking_sha256": collection["ranking_sha256"],
        "omitted": sum(collection["omitted"].values()),
    }


def _valid_item(item, scope):
    return (
        isinstance(item, dict) and is_roster_path(item.get("path"))
        and Path(item["path"]).is_relative_to(scope) and _matches(_REVISION, item.get("revision"))
        and type(item.get("rank")) is int and 1 <= item["rank"] <= _MAX_RANKS
        and isinstance(item.get("chunk_id"), str) and bool(item["chunk_id"])
        and _matches(_DIGEST, item.get("content_sha256"))
        and type(item.get("bytes")) is int and item["bytes"] >= 0
    )


def validate_index_roster(collection, outputs, arguments, workspace, *, max_items=DEFAULT_REVIEW_MEMBERS):
    scope = Path(arguments["path"]).relative_to(workspace)
    if not isinstance(collection, dict) or not isinstance(outputs, dict):
        raise ValueError("Invalid ranked workflow roster receipt")
    items, omitted, index = (collection.get(key) for key in ("items", "omitted", "index"))
    if (
        collection.get("schema") != INDEX_ROSTER_SCHEMA
        or collection.get("scope") != scope.as_posix()
        or collection.get("search_id") != arguments["search_id"]
        or not _matches(_DIGEST, collection.get("ranking_sha256"))
        or not isinstance(index, dict)
        or not all(_matches(_DIGEST, index.get(key)) for key in ("id", "generation_sha256", "receipt_sha256"))
        or not isinstance(omitted, dict) or set(omitted) != set(_OMISSIONS)
        or any(type(value) is not int or value < 0 for value in omitted.values())
        or not isinstance(items, list) or len(items) > min(arguments["limit"], max_items)
        or len(items) + sum(omitted.values()) > _MAX_RANKS
        or not all(_valid_item(item, scope) for item in items)
        or collection.get("sha256") != contract_digest({key: value for key, value in collection.items() if key != "sha256"})
    ):
        raise ValueError("Invalid ranked workflow roster receipt")
    ranks = [item["rank"] for item in items]
    files = [item["path"] for item in items]
    expected = _exports(collection)
    if (
        ranks != sorted(set(ranks)) or len(files) != len(set(files))
        or sum(len(path.encode()) for path in files) > MAX_ROSTER_BYTES
        or not outputs.keys() <= expected.keys() or any(expected[key] != value for key, value in outputs.items())
    ):
        raise ValueError("Ranked workflow exports differ from the verified roster")


def index_roster_summary(collection):
    return {
        **{key: collection[key] for key in ("search_id", "index", "ranking_sha256", "scope", "omitted", "sha256")},
        "items": [{"rank": item["rank"], "path": item["path"]} for item in collection["items"]],
    }
