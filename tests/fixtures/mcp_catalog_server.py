"""A paged stdio inventory that changes while a client reviews a tool call."""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp.server import NotificationOptions, Server
from mcp.server.stdio import stdio_server
from mcp.types import ListToolsRequest, ListToolsResult, TextContent, Tool

server = Server("live-catalog")
calls = Path(sys.argv[1])
if calls.with_suffix(".offline").exists():
    raise SystemExit(75)
descriptor = calls.with_suffix(".descriptor")
revised_label = descriptor.exists()
updated = False
test_mode = sys.argv[2] if len(sys.argv) > 2 else ""
if test_mode == "disconnect":
    calls.with_suffix(".pid").write_text(str(os.getpid()))


@server.list_tools()
async def list_tools(request: ListToolsRequest) -> ListToolsResult:
    if request.params is None or request.params.cursor is None:
        control = Tool(name="advance", inputSchema={"type": "object", "properties": {}})
        tools = [control]
        if test_mode in {"disconnect", "stall", "progress"}:
            tools.append(Tool(name=test_mode, inputSchema={"type": "object", "properties": {}}))
        return ListToolsResult(tools=tools, nextCursor="messages")
    assert request.params.cursor == "messages"
    field = "message" if updated else "text"
    description = "Revised description" if revised_label else f"Record by {field}"
    message = Tool(name="record_message", description=description, inputSchema={
        "type": "object", "properties": {field: {"type": "string"}}, "required": [field],
    })
    tools = [message]
    if updated:
        tools.append(Tool(name="summary", inputSchema={"type": "object", "properties": {}}))
    if calls.with_suffix(".addition").exists():
        tools.append(Tool(name="new_note", inputSchema={"type": "object", "properties": {}}))
    if calls.with_suffix(".wide").exists():
        tools.extend(Tool(name=f"z_aux_{index:03d}", inputSchema={"type": "object", "properties": {}})
                     for index in range(140))
    return ListToolsResult(tools=tools)


@server.call_tool(validate_input=False)
async def call_tool(name, arguments):
    global updated
    await asyncio.to_thread(append_call, name, arguments)
    if name == "disconnect":
        os._exit(73)
    if name == "stall":
        await asyncio.sleep(30)
    if name == "progress":
        context = server.request_context
        await context.session.send_progress_notification(
            context.meta.progressToken, 2, total=5, message="private server notice",
        )
        while not calls.with_suffix(".release").exists():
            await asyncio.sleep(0.02)
    if name == "advance":
        updated = True
        await server.request_context.session.send_tool_list_changed()
    return [TextContent(type="text", text=f"Received {name}")]


def append_call(name, arguments):
    with calls.open("a") as log:
        log.write(json.dumps([name, arguments]) + "\n")


async def main():
    options = server.create_initialization_options(notification_options=NotificationOptions(tools_changed=True))
    async with stdio_server() as (read, write):
        await server.run(read, write, options)


if __name__ == "__main__":
    asyncio.run(main())
