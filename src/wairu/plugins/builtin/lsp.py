"""Live semantic navigation from the workspace's configured language servers."""

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool
from wairu.sessions.lsp_navigation import WorkspaceNavigator
from wairu.sessions.lsp_transport import LspError

Operation = Literal["definition", "references", "implementation", "hover", "symbols", "diagnostics"]


class LanguageNavigationPlugin(WairuPlugin):
    name = "lsp"
    version = "1.0.0"
    description = "Semantic navigation using configured local language servers"

    async def initialize(self) -> None:
        self.navigator = WorkspaceNavigator(
            Path.cwd(), self.config, allowed_dirs=self.config.get("files_allowed_dirs", ()),
        )
        self.read_buffer: Callable[[Path], Awaitable[str]] | None = None
        self._initialized = True

    async def shutdown(self) -> None:
        await self.navigator.close()

    def get_tools(self) -> list[ToolDefinition]:
        return super().get_tools() if self.navigator.profiles else []

    @tool(
        description="Query a local language server for definition, references, implementation, hover, "
        "document symbols, or diagnostics. For the first four operations use a one-based line and UTF-16 "
        "character. Auto uses the connected editor's current text when available, otherwise disk. "
        "Pass expected_revision from an earlier read when the position depends on that exact text.",
        permissions=["read_fs"],
        execution_target="local",
        idempotent=True,
    )
    async def lsp(
        self,
        operation: Operation,
        file_path: str,
        line: int | None = None,
        character: int | None = None,
        expected_revision: str = "",
        source: Literal["auto", "editor", "disk"] = "auto",
    ) -> dict:
        try:
            return await self.navigator.query(
                operation, file_path, line, character, expected_revision=expected_revision,
                source=source, read_buffer=self.read_buffer,
            )
        except LspError as exc:
            result = {"error": str(exc), "code": exc.code}
            if exc.code in {"unavailable", "unsupported", "timeout", "transport", "server_error"}:
                result["alternatives"] = {"lexical": "grep", "indexed": "search_code"}
            return result


async def query_disk_lsp(settings, operation, file_path, line=None, character=None, expected_revision=""):
    """Run a standalone query under the same file grants as the workspace tools."""
    from wairu.plugins.registry import workspace_plugin_config

    plugin = LanguageNavigationPlugin(workspace_plugin_config(settings).get("lsp"))
    await plugin.initialize()
    try:
        return await plugin.lsp(operation, file_path, line, character, expected_revision, "disk")
    finally:
        await plugin.shutdown()
