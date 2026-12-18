"""Portable evidence captured directly from a verified workspace search."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path, PurePosixPath
from threading import Event

from wairu.plugins.code_dependencies import dependency_resolution_is_current
from wairu.plugins.code_index import LOCAL_STALE_OVERLAY
from wairu.plugins.cpp_compile_database import parse_compilation_reference
from wairu.plugins.cpp_includes import (
    CPP_COMPILE_RESOLUTION, CPP_HEADER_RESOLUTION, CPP_INCLUDE_RESOLUTION, recorded_include_candidates,
)
from wairu.plugins.ecmascript_imports import recorded_relative_candidates
from wairu.plugins.lexical_search import SearchSkip, display_lines, indexed_lines, snapshot_text
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import write_new_private_file
from wairu.sessions.journal import contract_bytes

SCHEMA = "wairu.code-search-receipt.v1"
MIXED_SCHEMA = "wairu.code-search-receipt.v2"
RESOLUTION_SCHEMA = "wairu.code-search-receipt.v3"
CPP_INCLUDE_SCHEMA = "wairu.code-search-receipt.v4"
CPP_HEADER_SCHEMA = "wairu.code-search-receipt.v5"
CPP_COMPILATION_SCHEMA = "wairu.code-search-receipt.v6"
_MAX_BYTES = 128 * 1024
MAX_SEARCH_SOURCE_BYTES = 5_000_000
MAX_SEARCH_RECEIPT_HITS = 50
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_GENERATION = re.compile(r"[a-f0-9]{32}")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+:-]{0,127}")
_COLLECTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
_PATH_CONTROL = re.compile(r"[\x00-\x1f\x7f\\:]")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _matches(value, pattern) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _integer(value, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _path(value, *, root: bool = False) -> PurePosixPath:
    _check(isinstance(value, str) and 0 < len(value.encode()) <= 4096
           and _PATH_CONTROL.search(value) is None, "Invalid portable source path")
    result = PurePosixPath(value)
    _check(not result.is_absolute() and ".." not in result.parts and result.as_posix() == value
           and (root or bool(result.parts)), "Invalid portable source path")
    return result


def _fields(value, required: set[str], optional: frozenset[str] = frozenset()) -> bool:
    return isinstance(value, dict) and required <= value.keys() <= required | optional


def _portable_chunk_id(chunk_id: str, path: str, source: str) -> bool:
    relative = PurePosixPath(path).relative_to(PurePosixPath(source)).as_posix()
    prefix = relative + ":"
    return _matches(chunk_id, _LABEL) or (
        chunk_id.startswith(prefix) and _matches(chunk_id[len(prefix):].lstrip(":"), _LABEL)
    )


def search_hit_locator(row: dict, *, indexed: bool) -> dict:
    start = row.get("content_offset", 0)
    _check(_integer(start), "Invalid search excerpt column")
    end = len(row["content"].rsplit("\n", 1)[-1]) + (start if row["start_line"] == row["end_line"] else 0)
    return {
        "normalization": "indexed-lines-v1" if indexed else "numbered-lines-v1",
        "start_line": row["start_line"], "end_line": row["end_line"],
        "start_column": start, "end_column": end,
    }


def search_source_excerpt(data: bytes, span: dict) -> str:
    """Read exactly the recorded one-based lines and half-open Unicode columns."""
    first, last = span["start_line"], span["end_line"]
    start, end = span["start_column"], span["end_column"]
    _check(_integer(first, 1) and _integer(last, first) and _integer(start) and _integer(end),
           "Invalid search excerpt span")
    lines = indexed_lines(data) if span["normalization"] == "indexed-lines-v1" else list(display_lines(data))
    part = lines[first - 1:last]
    _check(len(part) == last - first + 1 and start <= len(part[0]) and end <= len(part[-1])
           and (first != last or start <= end), "Search excerpt span is outside the file")
    part[-1] = part[-1][:end]
    part[0] = part[0][start:]
    return "\n".join(part)


def _hit(row: dict, rank: int, *, indexed: bool, source: str) -> dict:
    _check(row["status"] == "current", "Only current search evidence can be saved")
    result = {
        "rank": rank,
        "path": row["file_path"],
        "file_revision": row["file_revision"],
        "excerpt_revision": row["excerpt_revision"],
        "excerpt": row["content"],
        "locator": search_hit_locator(row, indexed=indexed),
        "strategy": row["strategy"],
        "score": row["score"],
    }
    if "chunk_id" in row:
        chunk_id = row["chunk_id"]
        result["chunk_id_sha256"] = byte_revision(chunk_id.encode())
        if _portable_chunk_id(chunk_id, row["file_path"], source):
            result["chunk_id"] = chunk_id
    for key in ("candidate_rank", "excerpt_truncated"):
        if key in row:
            result[key] = row[key]
    if "column" in row and not (row["strategy"] == "regex" and row.get("excerpt_truncated")):
        result["match_columns"] = [row["column"], row["end_column"]]
    if "symbol" in row:
        symbol = row["symbol"]
        result["symbol"] = {
            "server_sha256": byte_revision(symbol["server"].encode()),
            "method": symbol["method"], "kind": symbol["kind"],
        }
    if "declaration" in row:
        result["declaration"] = row["declaration"]
    if "relationships" in row:
        result["relationships"] = [{key: edge[key] for key in (
            "kind", "importer", "imported", "imported_revision", "depth", "resolution",
        ) if key in edge} for edge in row["relationships"]]
    return result


def _validate_hit(
    hit, rank: int, source: PurePosixPath, *, indexed: bool, mixed: bool = False, resolved=False,
    cpp_policies: tuple[str, ...] = (),
) -> None:
    _check(_fields(
        hit, {"rank", "path", "file_revision", "excerpt_revision", "locator", "excerpt", "score", "strategy"},
        frozenset({"chunk_id", "chunk_id_sha256", "candidate_rank", "excerpt_truncated", "match_columns", "symbol",
                   "relationships", "declaration"}),
    ), "Invalid receipt hit")
    path = _path(hit["path"])
    score = hit["score"]
    _check(path.is_relative_to(source) and type(hit["rank"]) is int and hit["rank"] == rank
           and (type(score) is int or (type(score) is float and math.isfinite(score)))
           and _matches(hit["strategy"], _LABEL) and _matches(hit["file_revision"], _REVISION),
           "Invalid receipt hit provenance")
    text, span = hit["excerpt"], hit["locator"]
    _check(isinstance(text, str) and _matches(hit["excerpt_revision"], _REVISION)
           and byte_revision(text.encode()) == hit["excerpt_revision"], "Receipt excerpt checksum mismatch")
    _check(_fields(span, {"normalization", "start_line", "end_line", "start_column", "end_column"}),
           "Invalid receipt locator")
    _check(span["normalization"] == ("indexed-lines-v1" if indexed else "numbered-lines-v1")
           and _integer(span["start_line"], 1) and _integer(span["end_line"], span["start_line"])
           and _integer(span["start_column"]) and _integer(span["end_column"])
           and text.count("\n") == span["end_line"] - span["start_line"]
           and span["end_column"] == len(text.rsplit("\n", 1)[-1])
           + (span["start_column"] if span["start_line"] == span["end_line"] else 0), "Invalid receipt span")
    if "chunk_id" in hit:
        _check(indexed and isinstance(hit["chunk_id"], str) and _portable_chunk_id(hit["chunk_id"], hit["path"], str(source))
               and hit.get("chunk_id_sha256") == byte_revision(hit["chunk_id"].encode()),
               "Invalid receipt chunk ID")
    if "chunk_id_sha256" in hit:
        _check(indexed and _matches(hit["chunk_id_sha256"], _REVISION), "Invalid receipt chunk digest")
    if "candidate_rank" in hit:
        _check(indexed and _integer(hit["candidate_rank"], 1 if mixed else rank), "Invalid receipt candidate rank")
    if mixed and not indexed:
        _check(hit["strategy"] == "live-keyword", "Invalid live strategy in a mixed receipt")
    if "excerpt_truncated" in hit:
        _check(hit["excerpt_truncated"] is True, "Invalid receipt truncation marker")
    if "match_columns" in hit:
        match = hit["match_columns"]
        _check(span["start_line"] == span["end_line"] and isinstance(match, list) and len(match) == 2
               and _integer(match[0], span["start_column"])
               and _integer(match[1], match[0] + (hit["strategy"] != "regex"))
               and match[1] <= span["end_column"], "Invalid receipt match columns")
    if "symbol" in hit:
        symbol = hit["symbol"]
        _check(hit["strategy"] == "lsp" and _fields(symbol, {"server_sha256", "method", "kind"})
               and _matches(symbol["server_sha256"], _REVISION)
               and symbol["method"] in ("workspace_symbol", "definition")
               and (symbol["kind"] is None or (_integer(symbol["kind"], 1) and symbol["kind"] <= 26)),
               "Invalid receipt symbol")
    if "declaration" in hit:
        declaration = hit["declaration"]
        _check(hit["strategy"] == "cpp-symbol" and _fields(declaration, {"qualified_name"}, {"selector"})
               and all(isinstance(value, str) and 0 < len(value) <= 256 and value.splitlines() == [value]
                       for value in declaration.values()), "Invalid receipt C++ declaration")
    if cpp_policies:
        _check("relationships" in hit, "C++ receipt evidence requires an include relationship")
    if "relationships" in hit:
        edges = hit["relationships"]
        _check(hit["strategy"] == "dependency" and isinstance(edges, list) and 1 <= len(edges) <= MAX_SEARCH_RECEIPT_HITS,
               "Invalid receipt relationships")
        for edge in edges:
            _check(_fields(edge, {"kind", "importer", "imported", "imported_revision", "depth"},
                           frozenset({"resolution"}) if resolved else frozenset())
                   and edge["kind"] == ("includes" if cpp_policies else "imports") and edge["importer"] == hit["path"]
                   and _path(edge["imported"]).is_relative_to(source)
                   and _matches(edge["imported_revision"], _REVISION) and _integer(edge["depth"], 1),
                   "Invalid receipt relationship")
            if cpp_policies or "resolution" in edge:
                resolve = recorded_include_candidates if cpp_policies else recorded_relative_candidates
                candidates = resolve(Path(hit["path"]), Path(edge["imported"]), edge.get("resolution"))
                _check(bool(candidates) and all(".." not in path.parts and path.is_relative_to(Path(source))
                                               for path in candidates), "Invalid receipt import resolution")
                if cpp_policies:
                    resolution = edge["resolution"]
                    _check(resolution["policy"] in cpp_policies, "Invalid C++ resolution policy for this receipt version")
                    roots = resolution["include_roots"] + resolution.get("quote_include_roots", [])
                    _check(all(_path(root, root=True).is_relative_to(source) for root in roots),
                           "Invalid receipt include root")
                    if resolution["policy"] == CPP_COMPILE_RESOLUTION:
                        database, _, unit = parse_compilation_reference(resolution["compilation"])
                        _check(database.is_relative_to(Path(source)) and unit.is_relative_to(Path(source)),
                               "Invalid receipt compilation scope")


def _validate(payload: dict) -> None:
    _check(_fields(payload, {"schema", "scope", "search", "hits", "sha256"})
           and payload["schema"] in (SCHEMA, MIXED_SCHEMA, RESOLUTION_SCHEMA, CPP_INCLUDE_SCHEMA,
                                     CPP_HEADER_SCHEMA, CPP_COMPILATION_SCHEMA),
           "Unsupported code search receipt")
    mixed = payload["schema"] == MIXED_SCHEMA
    cpp_policies = {
        CPP_INCLUDE_SCHEMA: (CPP_INCLUDE_RESOLUTION,),
        CPP_HEADER_SCHEMA: (CPP_INCLUDE_RESOLUTION, CPP_HEADER_RESOLUTION),
        CPP_COMPILATION_SCHEMA: (CPP_COMPILE_RESOLUTION,),
    }.get(payload["schema"], ())
    resolved = bool(cpp_policies) or payload["schema"] == RESOLUTION_SCHEMA
    scope, search, hits = payload["scope"], payload["search"], payload["hits"]
    _check(_fields(scope, {"workspace_sha256", "source_root", "collection", "generation"})
           and _matches(scope["workspace_sha256"], _REVISION) and _matches(scope["collection"], _COLLECTION)
           and (scope["generation"] is None or _matches(scope["generation"], _GENERATION)),
           "Invalid receipt workspace or generation scope")
    source = _path(scope["source_root"], root=True)
    _check(_fields(search, {"query_sha256", "strategy_requested", "strategy_selected", "strategies_observed",
                           "retrieval_components", "degradation", "withheld", "observed_at", "elapsed_ms"})
           and all(_matches(search[field], _LABEL) for field in ("strategy_requested", "strategy_selected"))
           and _matches(search["query_sha256"], _REVISION) and _integer(search["elapsed_ms"]),
           "Invalid receipt search metadata")
    _check(isinstance(search["observed_at"], str) and len(search["observed_at"]) == 29
           and search["observed_at"].endswith("+00:00"), "Invalid receipt observation time")
    observed = datetime.fromisoformat(search["observed_at"])
    _check(observed.isoformat(timespec="milliseconds") == search["observed_at"], "Invalid receipt observation time")
    _check(isinstance(search["withheld"], dict) and len(search["withheld"]) <= 16
           and all(_matches(status, _LABEL) and _integer(count, 1) for status, count in search["withheld"].items()),
           "Invalid receipt withheld counts")
    for field in ("strategies_observed", "retrieval_components", "degradation"):
        values = search[field]
        _check(isinstance(values, list) and len(values) <= 64 and all(_matches(value, _LABEL) for value in values),
               "Invalid receipt retrieval components")
    _check(isinstance(hits, list) and len(hits) <= MAX_SEARCH_RECEIPT_HITS, "Invalid receipt result count")
    normalizations = set()
    for rank, hit in enumerate(hits, 1):
        from_index = ("chunk_id_sha256" in hit if isinstance(hit, dict) else False) if mixed else scope["generation"] is not None
        _validate_hit(hit, rank, source, indexed=from_index, mixed=mixed, resolved=resolved, cpp_policies=cpp_policies)
        normalizations.add(from_index)
    if mixed:
        _check(scope["generation"] is not None and normalizations == {True, False}
               and search["strategy_selected"] == LOCAL_STALE_OVERLAY, "Invalid mixed search provenance")
    if resolved:
        _check(scope["generation"] is None and search["strategy_selected"] == "dependency"
               and _has_relative_resolution(hits), "Invalid dependency resolution receipt")
    if payload["schema"] == CPP_HEADER_SCHEMA:
        _check(any(edge["resolution"]["policy"] == CPP_HEADER_RESOLUTION
                   for hit in hits for edge in hit["relationships"]), "Missing workspace header resolution")
    if payload["schema"] == CPP_COMPILATION_SCHEMA:
        contexts = {contract_bytes(edge["resolution"]["compilation"]) for hit in hits for edge in hit["relationships"]}
        _check(len(contexts) == 1, "A compilation receipt must bind a single translation unit")
    checksum = byte_revision(contract_bytes({key: value for key, value in payload.items() if key != "sha256"}))
    _check(payload["sha256"] == checksum, "Code search receipt checksum mismatch")


def _has_relative_resolution(hits):
    return any("resolution" in edge for hit in hits for edge in hit.get("relationships", ()))


def code_search_receipt(
    workspace: Path, report: dict, *, elapsed_ms: int, observed_at: datetime | None = None,
) -> dict:
    """Build the portable receipt independently of its destination."""
    _check(report["status"] == "success" and len(report["results"]) == report["count"],
           "A receipt requires a successful workspace search")
    scope = {
        "workspace_sha256": byte_revision(contract_bytes({"workspace": str(workspace)})),
        "source_root": report["source_root"], "collection": report["collection"], "generation": report["generation"],
    }
    search = {
        **{key: report[key] for key in ("strategy_requested", "strategies_observed", "retrieval_components", "degradation")},
        "strategy_selected": report.get("strategy_selected", report["strategy_requested"]),
        "query_sha256": byte_revision(report["query"].encode()),
        "withheld": dict(Counter(row["status"] for row in report["withheld"])),
        "observed_at": (observed_at or datetime.now(UTC)).isoformat(timespec="milliseconds"),
        "elapsed_ms": elapsed_ms,
    }
    schema = MIXED_SCHEMA if search["strategy_selected"] == LOCAL_STALE_OVERLAY else SCHEMA
    includes = [edge for hit in report["results"] for edge in hit.get("relationships", ()) if edge["kind"] == "includes"]
    if any(edge.get("resolution", {}).get("policy") == CPP_COMPILE_RESOLUTION for edge in includes):
        schema = CPP_COMPILATION_SCHEMA
    elif any(edge.get("resolution", {}).get("policy") == CPP_HEADER_RESOLUTION for edge in includes):
        schema = CPP_HEADER_SCHEMA
    elif includes:
        schema = CPP_INCLUDE_SCHEMA
    elif _has_relative_resolution(report["results"]):
        schema = RESOLUTION_SCHEMA
    payload = {
        "schema": schema, "scope": scope, "search": search,
        "hits": [_hit(row, rank, indexed=("chunk_id" in row if schema == MIXED_SCHEMA else scope["generation"] is not None),
                      source=scope["source_root"])
                 for rank, row in enumerate(report["results"], 1)],
    }
    payload["sha256"] = byte_revision(contract_bytes(payload))
    _validate(payload)
    return payload


def write_code_search_receipt(path: Path, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    _check(len(data) <= _MAX_BYTES, "Code search receipt exceeds 128 KiB")
    write_new_private_file(path, data)
    return {"schema": payload["schema"], "sha256": payload["sha256"], "count": len(payload["hits"])}


def save_code_search_receipt(
    path: Path, workspace: Path, report: dict, *, elapsed_ms: int, observed_at: datetime | None = None,
) -> dict:
    """Write verified evidence, retaining the observation time when exported later."""
    return write_code_search_receipt(
        path, code_search_receipt(workspace, report, elapsed_ms=elapsed_ms, observed_at=observed_at),
    )


def _unique_fields(pairs) -> dict:
    fields = dict(pairs)
    _check(len(fields) == len(pairs), "Duplicate receipt field")
    return fields


def _source_checks(root: Path, hits: list[dict], source: str, *, max_bytes=MAX_SEARCH_SOURCE_BYTES, stop=None) -> list[dict]:
    root = root.expanduser().resolve(strict=True)
    _check(root.is_dir(), "Choose a receipt source directory")
    stop = stop or Event()

    @lru_cache(maxsize=8)
    def snapshot(relative: str):
        path = root.joinpath(*PurePosixPath(relative).parts)
        try:
            if path.resolve(strict=True) != path:
                return "unverifiable", None, None
            data = snapshot_text(path, max_bytes, stop)
        except FileNotFoundError:
            return "missing", None, None
        except (OSError, RuntimeError, SearchSkip):
            return "unverifiable", None, None
        return "current", byte_revision(data), data

    def check(relative, revision):
        status, current, data = snapshot(relative)
        return ("stale" if status == "current" and current != revision else status), data

    results = []
    for hit in hits:
        status, data = check(hit["path"], hit["file_revision"])
        row = {"rank": hit["rank"], "path": hit["path"], "status": status}
        if status == "current":
            try:
                excerpt = search_source_excerpt(data, hit["locator"])
            except ValueError:
                row["status"] = "span_mismatch"
            else:
                if excerpt != hit["excerpt"]:
                    row["status"] = "span_mismatch"
        if "relationships" in hit:
            row["imported_sources"] = []
            for edge in hit["relationships"]:
                imported, _ = check(edge["imported"], edge["imported_revision"])
                if (imported == "current" and "resolution" in edge
                        and not dependency_resolution_is_current(root, edge, [root / source])):
                    imported = "resolution_changed"
                row["imported_sources"].append({"path": edge["imported"], "status": imported})
        results.append(row)
    return results


def verify_code_search_receipt(path: Path, *, expect: str = "", source_root: Path | None = None) -> dict:
    path = path.expanduser()
    canonical = path.parent.resolve(strict=True) / path.name
    try:
        raw = snapshot_text(canonical, _MAX_BYTES, Event())
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (SearchSkip, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Expected a regular code search receipt of at most 128 KiB") from exc
    _validate(payload)
    if expect:
        _check(_matches(expect, _REVISION), "Use a sha256 receipt digest from an earlier observation")
        _check(payload["sha256"] == expect, "Receipt differs from the expected digest")
    checks = _source_checks(source_root, payload["hits"], payload["scope"]["source_root"]) if source_root is not None else None
    verified = None if not checks else all(
        row["status"] == "current" and all(edge["status"] == "current" for edge in row.get("imported_sources", []))
        for row in checks
    )
    return {
        **payload, "status": "source_mismatch" if verified is False else "success",
        "receipt_verified": True, "expected_digest_matched": True if expect else None,
        "source_verified": verified, "source_checks": checks,
    }


def read_receipt_source_span(receipt, rank, checkout, *, directory=None, max_bytes=MAX_SEARCH_SOURCE_BYTES, stop=None):
    """Return exact source bytes for a portable hit whose current revision still matches."""
    hits = receipt["hits"]
    if not 1 <= rank <= len(hits):
        raise ValueError("Choose an existing hit rank from the code search receipt.")
    hit = hits[rank - 1]
    paths = [hit["path"], *(edge["imported"] for edge in hit.get("relationships", ()))]
    if directory is not None and any(not (checkout / path).is_relative_to(directory) for path in paths):
        raise ValueError("Choose search evidence within the current council workspace.")
    if stop is not None and stop.is_set():
        raise InterruptedError("Search receipt verification cancelled")
    max_bytes = min(max_bytes, MAX_SEARCH_SOURCE_BYTES)
    [check] = _source_checks(checkout, [hit], receipt["scope"]["source_root"], max_bytes=max_bytes, stop=stop)
    if check["status"] != "current" or any(row["status"] != "current" for row in check.get("imported_sources", ())):
        raise ValueError(f"Search receipt hit #{rank} or its dependency no longer matches the checkout.")
    try:
        data = snapshot_text(checkout / hit["path"], max_bytes, stop or Event())
    except SearchSkip as exc:
        raise ValueError(f"Could not verify search receipt hit #{rank} in the checkout.") from exc
    span = hit["locator"]
    if (byte_revision(data) != hit["file_revision"] or search_source_excerpt(data, span) != hit["excerpt"]):
        raise ValueError(f"Search receipt hit #{rank} changed during verification.")

    # The portable locator uses code points and normalized line separators.
    # A council passage binds the original UTF-8 bytes, including CRLFs.
    text = data.decode("utf-8")
    breaks = (
        r"\r\n|[\n\r]" if span["normalization"] == "indexed-lines-v1"
        else r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
    )
    ending = iter(re.finditer(breaks, text))
    row_start = first = last = 0
    for line in range(1, span["end_line"] + 1):
        boundary = next(ending, None)
        if line == span["start_line"]:
            first = row_start + span["start_column"]
        if line == span["end_line"]:
            last = row_start + span["end_column"]
        if boundary is not None:
            row_start = boundary.end()
    if first >= last:
        raise ValueError("Choose a search hit with a nonempty source span.")
    start = len(text[:first].encode("utf-8"))
    selected = text[first:last]
    return hit, start, start + len(selected.encode("utf-8")), selected
