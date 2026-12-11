"""Resource-only MCP server with cursor pages and an inventory notification."""

import asyncio

from mcp import types
from mcp.server import NotificationOptions, Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.stdio import stdio_server

server = Server("paged-resources")
changed = False


@server.list_resources()
async def list_resources(request: types.ListResourcesRequest) -> types.ListResourcesResult:
    cursor = request.params.cursor if request.params else None
    if cursor is None:
        rows = [
            types.Resource(name=f"Item {index}", uri=f"memo://item/{index}", mimeType="text/plain")
            for index in range(21)
        ]
        return types.ListResourcesResult(resources=rows, nextCursor="remote-resources")
    assert cursor == "remote-resources"
    last = types.Resource(name="After change" if changed else "Before change", uri="memo://item/last")
    return types.ListResourcesResult(resources=[last])


async def list_templates(request: types.ListResourceTemplatesRequest):
    cursor = request.params.cursor if request.params else None
    if cursor is None:
        item = types.ResourceTemplate(name="Memo", uriTemplate="memo://record{/parts*}{?tag}")
        result = types.ListResourceTemplatesResult(resourceTemplates=[item], nextCursor="remote-templates")
    else:
        assert cursor == "remote-templates"
        item = types.ResourceTemplate(name="Report", uriTemplate="memo://report/{name}")
        result = types.ListResourceTemplatesResult(resourceTemplates=[item])
    return types.ServerResult(result)


server.request_handlers[types.ListResourceTemplatesRequest] = list_templates


@server.read_resource()
async def read_resource(uri):
    global changed
    handle = str(uri)
    if handle == "memo://item/0" and not changed:
        changed = True
        await server.request_context.session.send_resource_list_changed()
    if handle == "memo://item/last":
        return [ReadResourceContents(content="é" * 40_000, mime_type="text/plain")]
    return [ReadResourceContents(content=handle, mime_type="text/plain")]


async def main():
    options = server.create_initialization_options(notification_options=NotificationOptions(resources_changed=True))
    async with stdio_server() as (read, write):
        await server.run(read, write, options)


if __name__ == "__main__":
    asyncio.run(main())
