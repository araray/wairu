"""Search verified workspace code from either interactive composer."""

import argparse
import asyncio
import json
import shlex
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from wairu.plugins.code_index import LOCAL_STALE_OVERLAY
from wairu.sessions.code_index_job import run_index_list, run_index_search, run_keyword_index_list
from wairu.sessions.code_search_receipt import verify_code_search_receipt
from wairu.sessions.tool_routes import provider_tool_scope

SEARCH_STRATEGIES = ("lexical", "regex", "cpp-symbol", "live-keyword", "dependency", "sparse", "dense", "hybrid", "local", "auto")
SEARCH_USAGE = "/search QUERY [--path PATH] [--strategy STRATEGY] [--collection NAME] [--generation ID] [--top N]"


async def list_workspace_indexes(session, args):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--collection", default="")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--before", type=int)
    usage = "Use /index list [--collection NAME] [--limit N] [--before SEQUENCE]."
    try:
        flags, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError(usage) from exc
    if unknown:
        raise ValueError(usage)
    report = await asyncio.to_thread(
        run_index_list, session.config_path, collection=flags.collection, before=flags.before, limit=flags.limit,
    )
    collection = report["collection"]
    lines = [f"Index generations · {collection}"]
    for row in report["generations"]:
        available = []
        if row["keyword_index"]:
            available.append("keyword" if row["keyword_available"] else "keyword snapshot missing")
        if row["vector_index"]:
            available.append("vector")
        state = "active" if row["active"] else "retained"
        source = json.dumps(row["source_root"], ensure_ascii=False)
        lines.append(f"{row['generation']} · {state} · {source} · {row['chunks']:,} chunks · {', '.join(available)}")
    if not report["generations"]:
        lines.append("No retained generations in this selection.")
    if cursor := report["next_before"]:
        lines.append(f"Older · /index list --collection {collection} --before {cursor} --limit {flags.limit}")
    return "\n".join(lines)


async def workspace_keyword_indexes(session, before):
    return await asyncio.to_thread(run_keyword_index_list, getattr(session, "config_path", None), before=before)


def _open_search_receipt(path, expect, verify_source):
    if not path or not path.isprintable():
        raise ValueError("Choose a receipt file path.")
    try:
        address = Path(path).expanduser()
    except RuntimeError as exc:
        raise ValueError("Could not expand the receipt path.") from exc
    receipt = verify_code_search_receipt(address, expect=expect)
    digest = receipt["sha256"]
    hits = []
    for row in receipt["hits"]:
        span = row["locator"]
        hit = {
            "file_path": row["path"], "file_revision": row["file_revision"],
            "excerpt_revision": row["excerpt_revision"], "content": row["excerpt"], "locator": span,
            "start_line": span["start_line"], "end_line": span["end_line"], "strategy": row["strategy"],
            "source_kind": "working_tree", "status": "unchecked", "receipt_sha256": digest, "receipt_rank": row["rank"],
            "relationships": row.get("relationships", ()), "excerpt_truncated": row.get("excerpt_truncated", False),
        }
        if verify_source is not None:
            hit["status"] = "current"
            try:
                verify_source(hit)
            except (OSError, ValueError) as exc:
                hit.update(status="historical", source_problem=str(exc))
        hits.append(hit)
    return {
        "status": "success", "results": hits, "receipt_sha256": digest,
        "generation": receipt["scope"]["generation"], "observed_at": receipt["search"]["observed_at"],
        "strategy_selected": receipt["search"]["strategy_selected"],
        "expected_digest_matched": receipt["expected_digest_matched"],
    }


async def search_workspace(session, args, *, keyword_scope=None, verify_source=None):
    if keyword_scope is not None:
        collection, generation = keyword_scope
        return await _search_workspace(session, args, collection, generation, "sparse", 12)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("query", nargs="*")
    parser.add_argument("--strategy", choices=SEARCH_STRATEGIES)
    parser.add_argument("--collection", default="")
    parser.add_argument("--generation")
    parser.add_argument("--path", default="")
    parser.add_argument("--top", type=int, default=12, dest="top_k")
    try:
        terms = shlex.split(args)
    except ValueError as exc:
        raise ValueError(f"Use {SEARCH_USAGE}") from exc
    if terms[:1] == ["--open-receipt"]:
        if len(terms) not in (2, 4) or (len(terms) == 4 and terms[2] != "--expect"):
            raise ValueError("Use /search --open-receipt PATH [--expect DIGEST]")
        return await asyncio.to_thread(_open_search_receipt, terms[1], terms[3] if len(terms) == 4 else "", verify_source)
    try:
        flags, unknown = parser.parse_known_intermixed_args(terms)
    except (argparse.ArgumentError, ValueError) as exc:
        raise ValueError(f"Use {SEARCH_USAGE}") from exc
    strategy = flags.strategy or ("local" if flags.generation is None and not flags.path else "")
    query = " ".join(flags.query)
    if strategy != "regex":
        query = query.strip()
    if unknown or not query or not 1 <= flags.top_k <= 50:
        raise ValueError(f"Use {SEARCH_USAGE} with 1 to 50 results")
    return await _search_workspace(
        session, query, flags.collection, flags.generation, strategy, flags.top_k, path=flags.path,
    )


async def _search_workspace(session, query, collection, generation, strategy, top_k, *, path=""):
    budgeted = bool(getattr(session, "_recorded_budget", None))
    with provider_tool_scope(None, guarded=True) if budgeted else nullcontext():
        return await run_index_search(
            getattr(session, "config_path", None), query, collection=collection, strategy=strategy,
            top_k=top_k, generation=generation, path=path,
        )


def search_hit_label(hit):
    first, last = hit["start_line"], hit["end_line"]
    span = str(first) if first == last else f"{first}-{last}"
    label = f"{hit['file_path']}:{span} · {hit['strategy']}"
    return f"{label} · {hit['status']}" if "receipt_sha256" in hit else label


def search_hit_relationships(hit):
    rows = []
    for edge in hit.get("relationships", ()):
        kind = "Includes" if edge.get("kind") == "includes" else "Imports"
        scope = " · conditional directive" if edge.get("resolution", {}).get("conditional") else ""
        hops = f"{edge['depth']} {'hop' if edge['depth'] == 1 else 'hops'}"
        rows.append(f"{kind} {edge['imported']} · {hops}{scope}")
    return tuple(rows)


def search_summary(report):
    count = len(report.get("results", ()))
    strategy = report.get("strategy_selected") or report.get("strategy_requested", "search")
    if digest := report.get("receipt_sha256"):
        states = Counter(row["status"] for row in report["results"])
        counts = " · ".join(f"{number} {state}" for state, number in sorted(states.items())) or "no hits"
        seal = " · expected digest matched" if report["expected_digest_matched"] else ""
        lines = [f"Saved search receipt · {counts}", f"{digest}{seal}", f"Observed {report['observed_at']} · {strategy}"]
    else:
        lines = [f"Code search · {count} {'match' if count == 1 else 'matches'} · {strategy}"]
    if search_path := report.get("search_path"):
        lines.append(f"Search path {json.dumps(search_path, ensure_ascii=False)}")
    if generation := report.get("generation"):
        lines.append(f"Index generation {generation}")
    if strategy == LOCAL_STALE_OVERLAY and "receipt_sha256" not in report:
        changed = {row["file_path"] for row in report["results"] if "chunk_id" not in row}
        lines.append(f"Live matches from {len(changed)} changed {'file' if len(changed) == 1 else 'files'}")
    if report.get("status") == "not_indexed":
        lines.append("No index for this collection. Use `--strategy lexical` for live text or run `wairu index build --keyword-only`.")
    elif problem := report.get("error"):
        lines.append(problem)
    elif report.get("status") != "success":
        lines.append(f"Search {report['status'].replace('_', ' ')}")
    withheld = Counter(row.get("status", "unverified") for row in report.get("withheld", ()))
    if withheld:
        lines.append("Withheld · " + ", ".join(f"{count} {state}" for state, count in sorted(withheld.items())))
    if limits := report.get("degradation"):
        lines.append("Coverage · " + ", ".join(reason.replace("_", " ") for reason in limits))
    return "\n".join(lines)


def format_workspace_search(report):
    lines = [search_summary(report)]
    for hit in report.get("results", ()):
        content = " ".join(hit["content"].split())
        preview = content if len(content) <= 140 else content[:139] + "…"
        lines.append(f"{search_hit_label(hit)}\n  {preview}")
        lines.extend(f"  {line}" for line in search_hit_relationships(hit))
    return "\n".join(lines)
