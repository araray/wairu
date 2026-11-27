"""Search verified workspace code from either interactive composer."""

import argparse
import asyncio
import json
import shlex
from collections import Counter
from contextlib import nullcontext

from wairu.plugins.code_index import LOCAL_STALE_OVERLAY
from wairu.sessions.code_index_job import run_index_list, run_index_search, run_keyword_index_list
from wairu.sessions.tool_routes import provider_tool_scope

SEARCH_STRATEGIES = ("lexical", "regex", "live-keyword", "dependency", "sparse", "dense", "hybrid", "local", "auto")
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


async def search_workspace(session, args, *, keyword_scope=None):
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
        flags, unknown = parser.parse_known_intermixed_args(shlex.split(args))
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
    return f"{hit['file_path']}:{span} · {hit['strategy']}"


def search_hit_relationships(hit):
    return tuple(
        f"Imports {edge['imported']} · {edge['depth']} {'hop' if edge['depth'] == 1 else 'hops'}"
        for edge in hit.get("relationships", ())
    )


def search_summary(report):
    count = len(report.get("results", ()))
    strategy = report.get("strategy_selected") or report.get("strategy_requested", "search")
    lines = [f"Code search · {count} {'match' if count == 1 else 'matches'} · {strategy}"]
    if search_path := report.get("search_path"):
        lines.append(f"Search path {json.dumps(search_path, ensure_ascii=False)}")
    if generation := report.get("generation"):
        lines.append(f"Index generation {generation}")
    if strategy == LOCAL_STALE_OVERLAY:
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
