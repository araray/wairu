"""Read-only diagnostics for the configured route and session tool sources."""

from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from wairu.plugins.mcp_bridge import load_mcp_config, load_mcp_server_configs
from wairu.sessions.journal import default_journal
from wairu.sessions.recorded_provider import provider_outcome_lines
from wairu.sessions.tool_inventory_receipts import (
    TOOL_OUTPUT_PAGE,
    format_tool_receipt,
    read_tool_inventory,
    read_tool_receipt,
    tool_execution_lines,
)


@dataclass(frozen=True)
class SourceStatus:
    name: str
    build: str
    profile: str
    platform: str
    backend: str
    authentication: str = "not applicable"
    owner_grant: str = "session tool policy"


def describe_route(session) -> str:
    provider, model = getattr(session, "provider", None), getattr(session, "model", None)
    llmcore = getattr(session, "_llmcore", None)
    route = ":".join(part for part in (provider, model) if isinstance(part, str) and part)
    label = f"Session route · {route or 'default'}"
    if llmcore is None:
        return f"{label} · provider unavailable"
    if not provider or not model:
        return f"{label} · tool capability unknown"
    preview, card_for = getattr(llmcore, "preview_chat_target", None), getattr(llmcore, "get_model_card", None)
    if not callable(preview) or not callable(card_for):
        return f"{label} · tool capability unknown"
    try:
        target = preview(route)
        card = card_for(target.provider, target.model)
    except Exception:
        # An unresolved route or missing local model card remains unverified.
        return f"{label} · tool capability unknown"
    tool_support = getattr(getattr(card, "capabilities", None), "function_calling", None)
    if tool_support is True:
        return f"{label} · model card declares tool calling"
    if tool_support is False:
        return f"{label} · model card does not declare tool calling"
    return f"{label} · tool capability unknown"


def _mcp_status(session) -> list[SourceStatus]:
    configs = getattr(session, "_mcp_server_configs", None)
    if configs is None:
        configs = load_mcp_server_configs(load_mcp_config(getattr(session, "config_path", None)))
    live = {source.server.name: source for source in getattr(session, "_mcp_sources", ())}
    has_sdk = find_spec("mcp") is not None
    rows = []
    for config in configs:
        source = live.get(config.name)
        health = source.health() if source is not None else {}
        state, reason = health.get("state"), health.get("reason")
        executable = config.transport != "stdio" or bool(shutil.which(config.command, path=config.env.get("PATH")))
        build = "MCP SDK installed" if has_sdk and reason != "sdk_unavailable" else "MCP SDK unavailable"
        platform = (
            f"{config.transport} transport" if config.transport != "stdio"
            else "stdio executable found" if executable else "stdio executable missing"
        )
        if not config.enabled:
            backend = "off in profile"
        elif reason:
            backend = reason.replace("_", " ")
        elif not executable:
            backend = "executable unavailable"
        elif state is None:
            backend = "dispatcher unavailable"
        elif state == "new":
            backend = "not started"
        elif source.catalog_ready:
            backend = f"catalog ready · {health['tools']} tools"
        else:
            backend = "catalog pending" if state == "connected" else state
        authentication = "not observed"
        if reason == "authentication_required":
            authentication = "rejected by server"
        elif config.transport != "stdio" and state == "connected":
            authentication = "connection accepted"
        count = len(set(config.allow))
        grant = f"{count} configured approval exemptions" if config.enabled else "inactive"
        rows.append(SourceStatus(
            f"mcp:{config.name}", build, "enabled" if config.enabled else "disabled", platform,
            backend, authentication, grant,
        ))
    return rows


def _plugin_status(session, counts: Counter) -> list[SourceStatus]:
    from wairu.plugins.builtin import BUILTIN_PLUGINS

    registry = getattr(session, "_plugin_registry", None)
    loaded = {plugin.name: plugin for plugin in registry.get_all()} if registry is not None else {}
    unavailable_reason = getattr(registry, "unavailable_reason", None)
    bundled = {plugin.name for plugin in BUILTIN_PLUGINS}
    rows = []
    # These plugins gate their entire tool group. Other plugins can expose a
    # mix of always-on and conditional tools under one registry entry.
    switches = {"llmcore_sandbox", "research", "subagents", "media"}
    for name in sorted(bundled | loaded.keys()):
        plugin = loaded.get(name)
        build = "bundled" if name in bundled else "loaded extension"
        platform = "POSIX supported" if os.name == "posix" else "POSIX required"
        if name != "jobs":
            platform = "no separate platform check"
        failure = unavailable_reason(name) if callable(unavailable_reason) else None
        if failure is not None:
            rows.append(SourceStatus(name, build, "enabled", platform, failure, owner_grant="inactive"))
            continue
        if plugin is None:
            profile = "not loaded"
            backend = "dispatcher unavailable" if registry is None else "plugin unavailable"
        elif (not registry.is_enabled(name)
              or (name in switches and not plugin.config.get("enabled", name == "media"))
              or (name == "jobs" and not any(plugin.config.get(key) is True for key in ("enabled", "background_reviews")))
              or (name == "managed_jobs" and plugin.config.get("enabled") is not True)):
            profile, backend = "disabled", "off in profile"
        elif name == "managed_jobs" and plugin.config.get("native", True) is not True:
            profile, backend = "native tools disabled", "off in profile"
        else:
            profile = "review tools only" if name == "jobs" and plugin.config.get("enabled") is not True else "enabled"
            if name == "jobs" and os.name != "posix":
                backend = "unsupported platform"
            elif name == "llmcore_sandbox" and not counts[name]:
                backend = "sandbox unavailable"
            elif name == "lsp" and not counts[name]:
                backend = "no language server profile"
            else:
                backend = f"{counts[name]} registered tools" if counts[name] else "no registered tools"
        rows.append(SourceStatus(name, build, profile, platform, backend))
    return rows


def inspect_sources(session, tools: list[dict]) -> list[SourceStatus]:
    counts = Counter(tool["source"] for tool in tools)
    rows = [*_plugin_status(session, counts), *_mcp_status(session)]
    sources = getattr(session, "_grimoire_sources", ())
    grimoire = next((source for source in sources if source.name == "grimoire-skills"), None)
    get_section = getattr(session, "_wairu_config_section", None)
    config = get_section("grimoire") if callable(get_section) else {}
    enabled = config.get("skills", {}).get("enabled") is True if isinstance(config.get("skills"), dict) else False
    rows.append(SourceStatus(
        "grimoire-skills", "Grimoire installed" if find_spec("grimoire") is not None else "Grimoire unavailable",
        "enabled" if grimoire is not None or enabled else "disabled", "no separate platform check",
        grimoire.state if grimoire is not None else "dispatcher unavailable" if enabled else "off in profile",
    ))
    swarm = getattr(session, "_swarm", None)
    if swarm is not None:
        rows.append(SourceStatus(
            "swarm", "bundled", "available", "local workers", "armed" if swarm.enabled else "awaiting owner grant",
            owner_grant="active" if swarm.enabled else "inactive",
        ))
    return sorted(rows, key=lambda row: row.name)


def _saved_report(session, query: str) -> str:
    fields = query.split()
    if len(fields) > 2:
        raise ValueError("Usage: /tools saved [TURN [ATTEMPT_SEQUENCE]]")
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    attempt = int(fields[1]) if len(fields) == 2 else None
    if fields:
        turn = fields[0]
    else:
        with journal.transaction() as db:
            row = db.execute(
                "SELECT id FROM streams WHERE workspace=? AND category='coding' AND parent=? "
                "ORDER BY rowid DESC LIMIT 1", (workspace, session.session_id),
            ).fetchone()
        if row is None:
            return "No recorded turns in this conversation. Supply a turn ID to inspect another recorded turn."
        turn = row["id"]
    return format_saved_tool_inventory(read_tool_inventory(journal, workspace, turn, attempt))


def format_saved_tool_inventory(view: dict, *, include_attempts: bool = True) -> str:
    lines = [f"Saved tool inventory · {view['turn_id']}"]
    if include_attempts and view["attempts"]:
        attempts = " · ".join(f"{row['sequence']} (step {row['step']})" for row in view["attempts"])
        lines.append(f"Attempt receipts · {attempts}{' · …' if view['more_attempts'] else ''}")
    if view["selected_attempt"] is not None:
        lines.extend([f"Attempt receipt · {view['selected_attempt']}", f"Attempt outcome · {view['outcome']}"])
    observed = view.get("provider_outcome")
    outcomes = list(provider_outcome_lines(observed)) if observed else []
    if execution := view.get("tool_execution"):
        lines.extend(tool_execution_lines(execution))
    if view["state"] == "unobserved":
        return "\n".join([*lines, "No tool inventory was captured for this attempt.", *outcomes])
    inventory = view["inventory"]
    route = inventory["route"]
    lines.extend([
        f"Prepared route · {route['provider']}:{route['model']}",
        f"Prepared tools · {inventory['counts']['requested']}",
    ])
    lines.extend(f"  {tool['name']}" for tool in inventory["requested"])
    if extra := inventory["counts"]["requested"] - len(inventory["requested"]):
        lines.append(f"  … {extra} additional prepared tools")
    lines.append("Catalog policy")
    for row in inventory["catalog"]:
        lines.append(f"  {row['name']} · {row['source']} · {row['exposure']} · {row['risk']} risk · {row['approval']}")
    if extra := inventory["counts"]["catalog"] - len(inventory["catalog"]):
        lines.append(f"  … {extra} additional catalog entries")
    if inventory["sources_observed"]:
        lines.append("Source readiness")
        lines.extend(f"  {row['name']} · {row['profile']} · {row['backend']}" for row in inventory["sources"])
        if extra := inventory["counts"]["sources"] - len(inventory["sources"]):
            lines.append(f"  … {extra} additional sources")
    else:
        lines.append("Source readiness was unavailable at capture.")
    return "\n".join([*lines, *outcomes])


def parse_tool_receipt_options(query, *, attached=False):
    selector = "POSITION" if attached else "NUMBER [--turn TURN_ID]"
    usage = f"Use /tools receipt {selector} [--output [--offset N] [--limit N]]."
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("number", nargs="?")
    if not attached:
        parser.add_argument("--turn")
    parser.add_argument("--output", action="store_true")
    parser.add_argument("--offset", type=int)
    parser.add_argument("--limit", type=int)
    try:
        options, rest = parser.parse_known_args(query.split())
        sequence = int((options.number or "").removeprefix("#"))
    except (argparse.ArgumentError, ValueError) as exc:
        raise ValueError(usage) from exc
    if rest or (not options.output and (options.offset is not None or options.limit is not None)):
        raise ValueError(usage)
    return sequence, options


def _receipt_report(session, query):
    sequence, options = parse_tool_receipt_options(query)
    report = read_tool_receipt(
        default_journal(), str(Path.cwd().resolve()), sequence, parent=session.session_id, turn_id=options.turn,
        output=options.output, offset=options.offset if options.offset is not None else 0,
        limit=options.limit if options.limit is not None else TOOL_OUTPUT_PAGE,
    )
    return format_tool_receipt(report)


def inventory_report(session, arguments: str) -> str:
    parts = arguments.split(maxsplit=1)
    action = parts[0].lower() if parts else "list"
    query = parts[1].strip() if len(parts) > 1 else ""
    if action == "saved":
        return _saved_report(session, query)
    if action == "receipt":
        return _receipt_report(session, query)
    if action == "checks":
        from wairu.sessions.turn_checks import checks_report

        return checks_report(session.session_id, query)
    if (action not in {"list", "all", "search", "explain", "sources"}
            or (action in {"search", "explain"} and not query) or (action in {"list", "all"} and query)):
        raise ValueError("Use /help tools to see the available views.")
    dispatcher = getattr(session, "_tool_dispatcher", None)
    if dispatcher is None and action != "sources":
        return "Tool dispatcher not available. Use /tools sources to inspect configured integrations."
    tools, omissions = dispatcher.inspect_tool_catalog() if dispatcher is not None else ([], [])

    if action == "sources":
        lines = ["Tool source readiness", describe_route(session)]
        sources = inspect_sources(session, tools)
        if not query:
            lines.extend(f"  {row.name} · {row.profile} · {row.backend}" for row in sources)
            lines.append("/tools sources SOURCE · Show build, platform, authentication, and owner grants")
            return "\n".join(lines)
        row = next((source for source in sources if source.name == query), None)
        if row is None:
            return f"Unknown tool source {query!r}. Use /tools sources to list known sources."
        lines.extend([
            f"\n{row.name} · {row.profile} · {row.backend}",
            f"Build · {row.build}", f"Platform · {row.platform}",
            f"Authentication · {row.authentication}", f"Owner grants · {row.owner_grant}",
        ])
        return "\n".join(lines)

    if action == "explain":
        row = next((tool for tool in tools if tool["name"] == query), None)
        if row is None:
            return f"No known tool named {query!r}. Use /tools sources to inspect unobserved catalogs."
        lines = [
            f"Tool · {row['name']}", f"Source · {row['source']}", f"Catalog · {row['exposure']}",
            f"Risk · {row['risk']}", f"Approval policy · {row['approval']}",
            "Declared permissions · " + (", ".join(row["permissions"]) or "none declared"),
        ]
        if row["rune"]:
            lines.append(f"Grimoire rune · {row['rune']}")
        if row["execution_target"]:
            lines.append(f"Execution target · {row['execution_target']}")
        return "\n".join([*lines, "", row["description"]])

    visible = [row for row in tools if action in {"all", "search"} or row["exposure"] != "persona blocked"]
    if action == "search":
        terms = query.casefold().split()
        visible = [row for row in visible if all(
            term in f"{row['name']} {row['source']} {row['description']}".casefold() for term in terms
        )]
    lines = [f"Session tool inventory · {len(visible)} shown", describe_route(session)]
    lines += [f"  {row['name']} · {row['source']} · {row['exposure']} · {row['risk']} risk · {row['approval']}" for row in visible]
    if not visible:
        lines.append("  No matching tools in the local catalog.")
    blocked = len(tools) - sum(row["exposure"] != "persona blocked" for row in tools)
    if action == "list" and blocked:
        lines.append(f"{blocked} persona-blocked tools · /tools all")
    if omissions:
        lines.extend(["", *omissions, "Inspect configured integrations with /tools sources."])
    return "\n".join(lines)
