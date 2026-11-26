"""Search verified workspace code from either interactive composer."""

import argparse
import shlex
from collections import Counter
from contextlib import nullcontext

from wairu.plugins.code_dependencies import parse_dependency_query
from wairu.plugins.code_index import is_code_identifier
from wairu.sessions.code_index_job import run_index_search
from wairu.sessions.tool_routes import provider_tool_scope

SEARCH_STRATEGIES = ("lexical", "dependency", "sparse", "dense", "hybrid", "auto")
SEARCH_USAGE = "/search QUERY [--strategy STRATEGY] [--collection NAME] [--generation ID] [--top N]"


async def search_workspace(session, args):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("query", nargs="*")
    parser.add_argument("--strategy", choices=SEARCH_STRATEGIES)
    parser.add_argument("--collection", default="")
    parser.add_argument("--generation")
    parser.add_argument("--top", type=int, default=12, dest="top_k")
    try:
        flags, unknown = parser.parse_known_intermixed_args(shlex.split(args))
    except (argparse.ArgumentError, ValueError) as exc:
        raise ValueError(f"Use {SEARCH_USAGE}") from exc
    query = " ".join(flags.query).strip()
    if unknown or not query or not 1 <= flags.top_k <= 50:
        raise ValueError(f"Use {SEARCH_USAGE} with 1 to 50 results")
    strategy = flags.strategy
    if strategy is None and flags.generation is None:
        if is_code_identifier(query):
            strategy = "auto"
        else:
            strategy = "dependency" if parse_dependency_query(query) is not None else "sparse"
    budgeted = bool(getattr(session, "_recorded_budget", None))
    with provider_tool_scope(None, guarded=True) if budgeted else nullcontext():
        return await run_index_search(
            getattr(session, "config_path", None), query, collection=flags.collection, strategy=strategy or "",
            top_k=flags.top_k, generation=flags.generation,
        )


def search_hit_label(hit):
    first, last = hit["start_line"], hit["end_line"]
    span = str(first) if first == last else f"{first}-{last}"
    return f"{hit['file_path']}:{span} · {hit['strategy']}"


def search_summary(report):
    count = len(report.get("results", ()))
    strategy = report.get("strategy_selected") or report.get("strategy_requested", "search")
    lines = [f"Code search · {count} {'match' if count == 1 else 'matches'} · {strategy}"]
    if generation := report.get("generation"):
        lines.append(f"Index generation {generation}")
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
    return "\n".join(lines)
