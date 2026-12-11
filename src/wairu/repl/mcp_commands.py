"""Manage and inspect the MCP capabilities of a conversation."""

import asyncio
import json
import shlex

from wairu.host.job_access import plain_output

_UPDATE_ACTIONS = {"enable", "disable", "reconnect"}
MCP_OPTIONS = ("list", "tools", "resources", "templates", "read", "prompts", "prompt", "reconnect", "enable", "disable")
MCP_HELP = (
    "Inspect the MCP servers enabled in this conversation.\n"
    "/mcp [list] · Show configured servers and connection status without connecting.\n"
    "/mcp {tools|resources|templates|prompts} SERVER · Discover the selected inventory.\n"
    "/mcp tools SERVER TOOL · Show the input schema for a tool.\n"
    "/mcp read SERVER URI · Preview a text resource.\n"
    "/mcp prompt SERVER NAME [KEY=VALUE ...] · Preview a rendered prompt.\n"
    "/mcp reconnect SERVER · Replace a connection between turns.\n"
    "/mcp {enable|disable} SERVER · Save the change to the active profile and apply it between Lite turns."
)


def is_mcp_update(command):
    parts = command.split(maxsplit=1)
    try:
        fields = shlex.split(parts[1]) if len(parts) == 2 else []
    except ValueError:
        return False
    return bool(fields) and fields[0].casefold() in _UPDATE_ACTIONS


async def mcp_report(session, args):
    try:
        action, *fields = shlex.split(args) or ["list"]
    except ValueError as exc:
        raise ValueError("Use /help mcp for command syntax.") from exc
    action = action.casefold()
    if action == "list" and not fields:
        return _server_status(session)
    if action == "reconnect" and len(fields) == 1:
        return await session.reconnect_mcp_server(fields[0])
    if action in {"enable", "disable"} and len(fields) == 1:
        from wairu.repl.config_reload import set_mcp_enabled

        async with session._config_reload_lock:
            return await set_mcp_enabled(session, fields[0], action == "enable")
    if not _valid_selection(action, fields):
        raise ValueError("Use /help mcp for command syntax.")
    server, *selection = fields
    async with session._config_reload_lock:
        source = next((item for item in session._mcp_sources if item.server.name == server), None)
        if source is None:
            raise ValueError("Choose an enabled server from /mcp.")
        return await _inspect(source, action, selection)


def _valid_selection(action, fields):
    if action == "tools":
        return len(fields) in (1, 2)
    if action in {"resources", "templates", "prompts"}:
        return len(fields) == 1
    if action == "read":
        return len(fields) == 2
    return action == "prompt" and 2 <= len(fields) <= 26


def _server_status(session):
    sources = getattr(session, "_mcp_sources", ())
    configs = getattr(session, "_mcp_server_configs", None) or ()
    if not sources and not configs:
        return "No MCP servers configured."
    lines = ["MCP servers"]
    for source in sources:
        health = source.health()
        line = f"{health['server']} · {health['transport']} · {health['state']} · {health['tools']} tools"
        if reason := health["reason"]:
            line += " · " + reason.replace("_", " ")
        if health["retry_in_seconds"] > 0:
            line += f" · retry in {health['retry_in_seconds']:.1f}s"
        lines.append(line)
    active = {source.server.name for source in sources}
    for config in configs:
        if config.name not in active:
            state = "not loaded" if config.enabled else "disabled in profile"
            lines.append(f"{config.name} · {config.transport} · {state}")
    return "\n".join(lines)


async def _inspect(source, action, selection):
    name = source.server.name
    if action == "tools":
        tools = await asyncio.to_thread(source.get_tool_definitions)
        if not source.catalog_ready:
            raise LookupError("The MCP tool inventory is unavailable.")
        if selection:
            requested = selection[0]
            by_name = {tool.name: tool for tool in tools}
            tool = by_name.get(requested) or by_name.get(f"{name}__{requested}")
            if tool is None:
                raise ValueError("Choose a tool from the server's current inventory.")
            schema = json.dumps(tool.parameters, ensure_ascii=False, indent=2)
            return f"MCP tool · {name} · {tool.name}\n{_inline(tool.description)}\nInput schema\n{_clip(schema)}"
        rows = [(tool.name, tool.description) for tool in tools]
    elif action == "resources":
        rows = [(row["uri"], row["name"], row["mimeType"], row["description"]) for row in await source.list_resources()]
    elif action == "templates":
        rows = [(row["uriTemplate"], row["name"], row["mimeType"], row["description"])
                for row in await source.list_resource_templates()]
    elif action == "prompts":
        rows = [(row["name"], _arguments_label(row["arguments"]), row["description"]) for row in await source.list_prompts()]
    elif action == "read":
        result = await source.read_resource(selection[0])
        if error := result.get("error"):
            raise LookupError(error)
        return _preview(f"MCP resource · {name} · {_inline(result['uri'], limit=4096)}", result, result["text"])
    else:
        prompt, *arguments = selection
        result = await source.get_prompt(prompt, _prompt_arguments(arguments))
        text = "\n\n".join(f"{item['role'].capitalize()}\n{item['text']}" for item in result["messages"])
        return _preview(f"MCP prompt · {name} · {_inline(prompt)}", result, text)
    if source.state != "connected":
        raise LookupError("The MCP server is unavailable. Check /mcp for its connection state.")
    lines = [f"MCP {action} · {name} · {len(rows)}"]
    lines.extend(" · ".join(_inline(field, limit=4096 if i == 0 else 240)
                            for i, field in enumerate(row) if field) for row in rows)
    return _clip("\n".join(lines))


def _arguments_label(arguments):
    return ", ".join(arg["name"] + ("*" if arg["required"] else "") for arg in arguments)


def _prompt_arguments(fields):
    if sum(map(len, fields)) > 4096:
        raise ValueError("Prompt arguments must fit within 4,096 characters.")
    result = {}
    for field in fields:
        key, separator, value = field.partition("=")
        if not key or not separator or key in result:
            raise ValueError("Supply distinct prompt arguments as KEY=VALUE.")
        result[key] = value
    return result


def _inline(value, *, limit=240):
    clean = " ".join(plain_output(value).split())
    return clean if len(clean) <= limit else f"{clean[:limit - 1]}…"


def _preview(label, result, text):
    lines = [label, text or "(No text)"]
    if result.get("unsupported_content"):
        lines.append("Unsupported content · " + ", ".join(result["unsupported_content"]))
    if result.get("truncated"):
        lines.append("Output truncated.")
    return "\n".join(lines)


def _clip(text):
    limit = 64 * 1024
    return text if len(text) <= limit else text[:limit] + "\nOutput truncated."
