# src/wairu/plugins/builtin/sandbox.py
"""
LLMCore sandbox bridge plugin.

Bridges llmcore's Docker/VM sandbox execution tools (``execute_shell`` /
``execute_python`` from ``llmcore.agents.sandbox.tools``) into Wairu's plugin
tool surface so the agent can run code in isolation instead of on the host.

**Opt-in.** Disabled unless ``[wairu.plugins.llmcore_sandbox] enabled = true``
(and a working Docker/VM backend is available). When disabled or when the
sandbox backend can't be brought up, the plugin advertises **no tools** — the
agent keeps using the host ``shell`` plugin.

Config (``[wairu.plugins.llmcore_sandbox]``)::

    enabled = true            # opt in
    mode    = "docker"        # "docker" | "vm" | "hybrid"
    image   = "python:3.11-slim"
    timeout = 60              # default per-call timeout (seconds)

Note: end-to-end execution requires a running Docker/VM backend; the bridge
degrades gracefully when one is unavailable.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool

logger = logging.getLogger(__name__)


class LLMCoreSandboxPlugin(WairuPlugin):
    """Expose llmcore sandbox execution as Wairu tools (opt-in)."""

    name = "llmcore_sandbox"
    version = "1.0.0"
    description = "Run shell/python in an isolated llmcore Docker/VM sandbox"
    tags: ClassVar[list[str]] = ["sandbox", "execution"]

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self._active = False
        self._integration: Any | None = None
        self._default_timeout = 60

    async def initialize(self) -> None:
        """Bring up the sandbox backend if enabled; otherwise stay inert."""
        self._initialized = True
        if not bool(self.config.get("enabled", False)):
            logger.debug("llmcore_sandbox plugin disabled (enable via config)")
            return

        self._default_timeout = int(self.config.get("timeout", 60) or 60)
        mode = str(self.config.get("mode", "docker") or "docker")
        image = str(self.config.get("image", "python:3.11-slim") or "python:3.11-slim")

        try:
            from llmcore.agents.sandbox.tools import set_active_sandbox
            from llmcore.agents.sandbox_integration import SandboxIntegration

            integration = SandboxIntegration.from_dict({"mode": mode, "docker": {"image": image}})
            await integration.initialize()
            registry = getattr(integration, "_registry", None)
            if registry is None:
                raise RuntimeError("sandbox registry unavailable after initialize()")

            sandbox = await self._create_sandbox(registry, image)
            set_active_sandbox(sandbox, registry)

            self._integration = integration
            self._active = True
            logger.info("llmcore_sandbox active (mode=%s image=%s)", mode, image)
        except Exception as e:
            # No Docker/VM backend, or an API mismatch — degrade to no tools.
            logger.warning("llmcore_sandbox unavailable, tools disabled: %s", e)
            self._active = False
            self._integration = None

    @staticmethod
    async def _create_sandbox(registry: Any, image: str) -> Any:
        """Create a persistent sandbox from the registry (backend-dependent).

        ``SandboxConfig`` (re-exported from ``llmcore.agents.sandbox``) carries
        per-sandbox settings; the container image is a registry/provider concern
        passed via the ``docker_image`` override on ``create_sandbox`` — it is
        *not* a ``SandboxConfig`` field, and there is no ``SandboxConfig`` in
        ``llmcore.agents.sandbox.config`` at all.
        """
        from llmcore.agents.sandbox import SandboxConfig

        sandbox_config = SandboxConfig()
        try:
            return await registry.create_sandbox(sandbox_config, docker_image=image)
        except TypeError:
            # Older llmcore create_sandbox() lacks the docker_image override;
            # the registry already carries the configured image.
            return await registry.create_sandbox(sandbox_config)

    def get_tools(self) -> list[ToolDefinition]:
        """Advertise tools only when the sandbox backend is active."""
        if not self._active:
            return []
        return super().get_tools()

    @tool(
        description=(
            "Run a shell command inside the isolated sandbox (not the host). "
            "Use for building/running/testing untrusted code safely."
        ),
        requires_approval=True,
        risk_level="high",
        execution_target="sandbox",
        tags=["sandbox", "execution"],
    )
    async def sandbox_shell(
        self,
        command: str,
        timeout: int = 0,  # noqa: ASYNC109 - timeout is part of the tool schema
    ) -> dict[str, Any]:
        """Execute a shell command in the active sandbox."""
        if not self._active:
            return {"error": "sandbox is not active"}
        try:
            from llmcore.agents.sandbox.tools import execute_shell

            output = await execute_shell(command, timeout=timeout or self._default_timeout)
            return {"output": output, "success": True}
        except Exception as e:
            return {"error": f"sandbox_shell failed: {e}", "success": False}

    @tool(
        description="Run Python code inside the isolated sandbox (not the host).",
        requires_approval=True,
        risk_level="high",
        execution_target="sandbox",
        tags=["sandbox", "execution"],
    )
    async def sandbox_python(
        self,
        code: str,
        timeout: int = 0,  # noqa: ASYNC109 - timeout is part of the tool schema
    ) -> dict[str, Any]:
        """Execute Python code in the active sandbox."""
        if not self._active:
            return {"error": "sandbox is not active"}
        try:
            from llmcore.agents.sandbox.tools import execute_python

            output = await execute_python(code, timeout=timeout or self._default_timeout)
            return {"output": output, "success": True}
        except Exception as e:
            return {"error": f"sandbox_python failed: {e}", "success": False}

    async def shutdown(self) -> None:
        """Deactivate the sandbox and clean up the backend."""
        if not self._active:
            return
        try:
            from llmcore.agents.sandbox.tools import clear_active_sandbox

            clear_active_sandbox()
        except Exception as e:
            logger.debug("clear_active_sandbox failed: %s", e)
        if self._integration is not None:
            try:
                await self._integration.shutdown()
            except Exception as e:
                logger.debug("sandbox integration shutdown failed: %s", e)
        self._active = False
        self._integration = None


__all__ = ["LLMCoreSandboxPlugin"]
