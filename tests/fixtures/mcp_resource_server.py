# tests/fixtures/mcp_resource_server.py
"""
FastMCP server exposing a tool, a resource, and a prompt for F1 integration
tests (resources/prompts consumption).

Launched as a stdio subprocess by tests/integration/test_mcp_integration.py:

    python tests/fixtures/mcp_resource_server.py
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

server = FastMCP("wairu-test-resources")


@server.tool()
def echo(text: str) -> str:
    """Echo the given text back."""
    return f"echo: {text}"


@server.resource(
    "mem://doc.txt", name="doc", description="A sample document", mime_type="text/plain"
)
def doc() -> str:
    """A sample resource."""
    return "the resource body"


@server.prompt(name="summarize", description="Summarize some text")
def summarize(text: str) -> str:
    """A sample prompt."""
    return f"Please summarize: {text}"


if __name__ == "__main__":
    server.run("stdio")
