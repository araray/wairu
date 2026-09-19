# tests/fixtures/mcp_echo_server.py
"""
Tiny FastMCP echo server for MCP bridge integration tests.

Launched as a stdio subprocess by tests/integration/test_mcp_integration.py:

    python tests/fixtures/mcp_echo_server.py

Tools:
- echo(text):  returns "echo: <text>"
- fail(text):  always raises (exercises MCP isError result mapping)
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

server = FastMCP("wairu-test-echo")


@server.tool()
def echo(text: str) -> str:
    """Echo the given text back."""
    return f"echo: {text}"


@server.tool()
def fail(text: str = "") -> str:
    """Always fails (for error-mapping tests)."""
    raise ValueError(f"intentional failure: {text}")


if __name__ == "__main__":
    server.run("stdio")
