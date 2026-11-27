"""Run and present local language navigation from a terminal composer."""

import argparse
import asyncio
import shlex
from dataclasses import dataclass

from wairu.plugins.builtin.lsp import query_disk_lsp
from wairu.sessions.lsp_navigation import OPERATIONS

USAGE = "/lsp {definition|references|implementation|hover} PATH LINE CHARACTER\n/lsp {symbols|diagnostics} PATH"


async def navigate(session, args: str) -> dict:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("operation", choices=OPERATIONS, nargs="?")
    parser.add_argument("path", nargs="?")
    parser.add_argument("line", type=int, nargs="?")
    parser.add_argument("character", type=int, nargs="?")
    parser.add_argument("--expected-revision", default="")
    try:
        words = shlex.split(args)
        if len(words) < 2:
            raise ValueError(USAGE)
        flags, unknown = parser.parse_known_args(words)
        if unknown or not flags.operation or not flags.path:
            raise ValueError(USAGE)
        positions = flags.operation not in {"symbols", "diagnostics"}
        if positions and not (flags.line and flags.line > 0 and flags.character and flags.character > 0):
            raise ValueError(USAGE)
        if not positions and (flags.line is not None or flags.character is not None):
            raise ValueError(USAGE)
    except (ValueError, argparse.ArgumentError) as exc:
        raise ValueError(f"{USAGE}\nAdd --expected-revision REVISION to check the source before querying.") from exc
    request = (flags.operation, flags.path, flags.line, flags.character, flags.expected_revision)
    registry = getattr(session, "_plugin_registry", None)
    if registry is not None and registry.is_enabled("lsp") and (plugin := registry.get("lsp")) is not None:
        return await plugin.lsp(*request, source="disk")
    from wairu.config.resolver import resolve_config

    effective = await asyncio.to_thread(resolve_config, getattr(session, "config_path", None), scope="runtime")
    return await query_disk_lsp(effective.values.get("wairu", {}).get("plugins"), *request)


@dataclass(frozen=True)
class NavigationEntry:
    path: str
    first: int
    last: int
    character: int
    revision: str
    description: str

    @property
    def location(self) -> str:
        return f"{self.path}:{self.first}:{self.character}"

    @property
    def label(self) -> str:
        message = " ".join(self.description.split())
        return f"{self.location} · {message}" if message else self.location


def navigation_entries(report: dict) -> list[NavigationEntry]:
    document = report["document"]
    rows = []
    for result in report.get("locations", report.get("symbols", report.get("diagnostics", ()))):
        start, end = result["range"]["start"], result["range"]["end"]
        first = start["line"]
        last = end["line"] - int(end["character"] == 1 and end["line"] > first)
        description = result.get("name", "")
        if message := result.get("message"):
            severity = {1: "Error", 2: "Warning", 3: "Info", 4: "Hint"}.get(result.get("severity"), "Diagnostic")
            description = f"{severity} · {message}"
        rows.append(NavigationEntry(
            result.get("path", document["path"]), first, last, start["character"],
            result.get("observed_revision", document["revision"]), description,
        ))
    return rows


def navigation_summary(report: dict) -> str:
    if problem := report.get("error"):
        return problem + ("\nUse /search to look for the name or nearby text." if report.get("alternatives") else "")
    document = report["document"]
    return f"LSP {report['operation']} · {document['path']} · {report['server']}"


def format_navigation(report: dict) -> str:
    summary = navigation_summary(report)
    if "error" in report:
        return summary
    if "hover" in report:
        hover = report["hover"]
        return f"{summary}\n\n{hover['text'] if hover else 'No hover information.'}"
    rows = navigation_entries(report)
    lines = [summary, *(entry.label for entry in rows)] if rows else [summary, "No results."]
    if omitted := report.get("omitted"):
        lines.append(f"{omitted} locations withheld")
    if report.get("truncated"):
        lines.append("The result limit was reached")
    return "\n".join(lines)
