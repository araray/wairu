# src/wairu/plugins/registry.py
"""
Plugin Registry — Discovers, loads, and manages plugins.

Plugins can come from three sources:

1. **Built-in plugins** — shipped with Wairu (``wairu.plugins.builtin``).
2. **User plugins** — dropped into ``~/.wairu/plugins/<name>/``.
3. **Installed packages** — any package registering the
   ``wairu.plugins`` entry-point group.

Lifecycle::

    registry = PluginRegistry()
    await registry.discover_and_load()

    tools = registry.get_all_tools()          # from enabled plugins
    registry.disable("shell")                 # disable at runtime
    await registry.shutdown()                 # cleanup on exit
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.metadata
import importlib.util
import logging
from pathlib import Path
from typing import Any, Type

from wairu.plugins.base import PluginMetadata, ToolDefinition, WairuPlugin

logger = logging.getLogger(__name__)


class PluginRegistry:
    """Registry for Wairu plugins.

    Manages the full plugin lifecycle: discovery → loading →
    initialisation → enable / disable → shutdown.

    Args:
        user_plugin_dir: Directory for user-installed plugins.
            Defaults to ``~/.wairu/plugins``.
        auto_enable_builtin: Whether built-in plugins are enabled
            automatically after loading.
        plugin_config: Mapping of plugin name → config dict, typically
            sourced from ``[wairu.plugins.<name>]`` TOML sections.
    """

    def __init__(
        self,
        user_plugin_dir: Path | None = None,
        auto_enable_builtin: bool = True,
        plugin_config: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.user_plugin_dir: Path = user_plugin_dir or (Path.home() / ".wairu" / "plugins")
        self.auto_enable_builtin: bool = auto_enable_builtin
        self._plugin_config: dict[str, dict[str, Any]] = plugin_config or {}

        # plugin name → live instance
        self._plugins: dict[str, WairuPlugin] = {}
        # plugin name → class (for potential re-instantiation)
        self._plugin_classes: dict[str, Type[WairuPlugin]] = {}
        # set of enabled plugin names
        self._enabled: set[str] = set()
        self._unavailable: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Discovery & loading
    # ------------------------------------------------------------------

    async def discover_and_load(self) -> None:
        """Discover and load all available plugins.

        Searches three sources in order:
        1. Built-in plugins (``wairu.plugins.builtin.BUILTIN_PLUGINS``).
        2. User plugins (``~/.wairu/plugins/``).
        3. Installed packages (``wairu.plugins`` entry-point group).
        """
        # 1. Built-in plugins
        await self._load_builtin_plugins()

        # 2. User plugins
        await self._load_user_plugins()

        # 3. Installed packages
        await self._load_installed_plugins()

        logger.info(
            "Loaded %d plugin(s): %s",
            len(self._plugins),
            ", ".join(sorted(self._plugins.keys())) or "(none)",
        )

    async def _load_builtin_plugins(self) -> None:
        """Load built-in plugins from ``wairu.plugins.builtin``."""
        try:
            from wairu.plugins.builtin import (
                BUILTIN_PLUGINS,
                LanguageNavigationPlugin,
                SemantiscanPlugin,
            )

            for plugin_class in BUILTIN_PLUGINS:
                config = None
                if plugin_class.name == "semantiscan":
                    config = workspace_semantiscan_config(self._plugin_config)
                if plugin_class.name == "jobs" and self._plugin_config.get("jobs", {}).get("enabled") is True:
                    config = {
                        **self._plugin_config["jobs"],
                        "_index_settings": workspace_semantiscan_config(self._plugin_config),
                    }
                await self._load_plugin_class(plugin_class, source="builtin", config=config)
                if self.auto_enable_builtin:
                    self.enable(plugin_class.name)

            search = self._plugins.get("semantiscan")
            navigation = self._plugins.get("lsp")
            if isinstance(search, SemantiscanPlugin) and isinstance(navigation, LanguageNavigationPlugin):
                search.set_navigator(lambda: navigation.navigator if self.is_enabled("lsp") else None)
        except ImportError:
            logger.debug("No built-in plugins found (wairu.plugins.builtin import failed)")
        except Exception as e:
            logger.warning("Failed to load built-in plugins: %s", e)

    async def _load_user_plugins(self) -> None:
        """Load plugins from the user plugin directory.

        Each sub-directory must contain an ``__init__.py`` that defines a
        :class:`WairuPlugin` subclass.
        """
        if not self.user_plugin_dir.exists():
            return

        for plugin_dir in sorted(self.user_plugin_dir.iterdir()):
            if not plugin_dir.is_dir():
                continue

            init_file = plugin_dir / "__init__.py"
            if not init_file.exists():
                continue

            try:
                spec = importlib.util.spec_from_file_location(
                    plugin_dir.name,
                    init_file,
                )
                if spec is None or spec.loader is None:
                    continue

                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)  # type: ignore[union-attr]

                # Find the first WairuPlugin subclass in the module.
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, WairuPlugin)
                        and attr is not WairuPlugin
                    ):
                        await self._load_plugin_class(attr, source=f"user:{plugin_dir.name}")
                        break

            except Exception as e:
                logger.error("Failed to load user plugin %s: %s", plugin_dir.name, e)

    async def _load_installed_plugins(self) -> None:
        """Load plugins from installed packages via entry-points.

        Packages register plugins using the ``wairu.plugins`` entry-point
        group in their ``pyproject.toml``::

            [project.entry-points."wairu.plugins"]
            moltbook = "wairu_plugin_moltbook:MoltbookPlugin"
        """
        try:
            entry_points = importlib.metadata.entry_points()

            # Python 3.12+ / 3.10+ with select()
            if hasattr(entry_points, "select"):
                wairu_plugins = entry_points.select(group="wairu.plugins")
            else:
                wairu_plugins = entry_points.get("wairu.plugins", [])  # type: ignore[assignment]

            for ep in wairu_plugins:
                try:
                    plugin_class = ep.load()
                    await self._load_plugin_class(plugin_class, source=f"entrypoint:{ep.name}")
                except Exception as e:
                    logger.error("Failed to load plugin entry-point %s: %s", ep.name, e)

        except Exception as e:
            logger.warning("Failed to discover installed plugins: %s", e)

    async def _load_plugin_class(
        self,
        plugin_class: Type[WairuPlugin],
        *,
        source: str = "unknown",
        config: dict[str, Any] | None = None,
    ) -> None:
        """Instantiate, initialise, and register a single plugin class.

        Args:
            plugin_class: The plugin class to load.
            source: Human-readable source label (for logging).
            config: Override config; falls back to ``_plugin_config[name]``.
        """
        plugin_name = getattr(plugin_class, "name", "unknown")

        if plugin_name in self._plugins:
            logger.debug(
                "Plugin %r already loaded — skipping duplicate from %s", plugin_name, source
            )
            return

        # Resolve config: explicit > registry-level > empty
        effective_config = config or self._plugin_config.get(plugin_name, {})

        try:
            plugin = plugin_class(effective_config)
            await plugin.initialize()
            plugin._initialized = True

            self._plugins[plugin.name] = plugin
            self._plugin_classes[plugin.name] = plugin_class

            logger.debug("Loaded plugin: %s v%s (source=%s)", plugin.name, plugin.version, source)

        except Exception as e:
            logger.error("Failed to initialise plugin %s: %s", plugin_name, e)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get(self, name: str) -> WairuPlugin | None:
        """Get a plugin by name, or ``None`` if not loaded."""
        return self._plugins.get(name)

    def get_enabled(self) -> list[WairuPlugin]:
        """Get all currently enabled plugins."""
        return [p for name, p in self._plugins.items() if name in self._enabled]

    def get_all(self) -> list[WairuPlugin]:
        """Get all loaded plugins (enabled and disabled)."""
        return list(self._plugins.values())

    def get_all_metadata(self) -> list[PluginMetadata]:
        """Get metadata for all loaded plugins."""
        return [p.get_metadata() for p in self._plugins.values()]

    # ------------------------------------------------------------------
    # Enable / disable
    # ------------------------------------------------------------------

    def enable(self, name: str) -> bool:
        """Enable a loaded plugin.

        Returns:
            ``True`` if the plugin was found and enabled.
        """
        if name in self._plugins and name not in self._unavailable:
            self._enabled.add(name)
            return True
        return False

    def disable(self, name: str, *, unavailable_reason: str | None = None) -> bool:
        """Disable a loaded plugin.

        A runtime failure reason keeps the plugin unavailable for this registry's lifetime.

        Returns:
            ``True`` if the plugin was previously enabled and is now disabled.
        """
        if name in self._enabled:
            self._enabled.discard(name)
            if unavailable_reason is not None:
                self._unavailable[name] = unavailable_reason
            return True
        return False

    def unavailable_reason(self, name: str) -> str | None:
        """Return a public reason when a runtime failure disabled a plugin."""
        return self._unavailable.get(name)

    def is_enabled(self, name: str) -> bool:
        """Check whether a plugin is currently enabled."""
        return name in self._enabled

    # ------------------------------------------------------------------
    # Tool aggregation
    # ------------------------------------------------------------------

    def get_all_tools(self) -> list[ToolDefinition]:
        """Collect tools from all *enabled* plugins.

        Returns:
            Flat list of :class:`ToolDefinition` objects.
        """
        tools: list[ToolDefinition] = []
        for plugin in self.get_enabled():
            try:
                tools.extend(plugin.get_tools())
            except Exception as e:
                logger.warning("Error getting tools from plugin %s: %s", plugin.name, e)
        return tools

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def notify_session_start(self, session_id: str) -> None:
        """Notify all enabled plugins that a session has started."""
        for plugin in self.get_enabled():
            try:
                await plugin.on_session_start(session_id)
            except Exception as e:
                logger.warning("Plugin %s on_session_start failed: %s", plugin.name, e)

    async def notify_session_end(self, session_id: str) -> None:
        """Notify all enabled plugins that a session has ended."""
        for plugin in self.get_enabled():
            try:
                await plugin.on_session_end(session_id)
            except Exception as e:
                logger.warning("Plugin %s on_session_end failed: %s", plugin.name, e)

    async def shutdown(self) -> None:
        """Shutdown all loaded plugins."""
        for plugin in self._plugins.values():
            try:
                await plugin.shutdown()
            except Exception as e:
                logger.error("Error shutting down plugin %s: %s", plugin.name, e)

        self._plugins.clear()
        self._plugin_classes.clear()
        self._enabled.clear()
        self._unavailable.clear()

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._plugins)

    def __contains__(self, name: str) -> bool:
        return name in self._plugins

    def __repr__(self) -> str:
        return f"<PluginRegistry loaded={len(self._plugins)} enabled={len(self._enabled)}>"


def workspace_plugin_config(
    section: Any, *, managed_execution=None, batch_reads_default: bool = False,
) -> dict[str, dict[str, Any]]:
    """Read filesystem and code-search settings from the effective plugins section."""
    if not isinstance(section, dict):
        section = {}
    config = {
        name: dict(section[name])
        for name in ("files", "shell", "semantiscan", "lsp", "jobs")
        if isinstance(section.get(name), dict)
    }
    if "lsp" in config:
        config["lsp"]["files_allowed_dirs"] = config.get("files", {}).get("allowed_dirs", ())
    if "jobs" in config and "blocked_commands" in config.get("shell", {}):
        config["jobs"]["blocked_commands"] = config["shell"]["blocked_commands"]
    if "jobs" in config and "isolation" in config.get("shell", {}):
        shell = config["shell"]
        config["jobs"]["_shell_isolation"] = {key: shell[key] for key in ("isolation", "runtime_read_only") if key in shell}
    if isinstance(managed_execution, dict) and managed_execution.get("enabled") is True:
        config["managed_jobs"] = dict(managed_execution)
        config["managed_jobs"]["files_allowed_dirs"] = config.get("files", {}).get("allowed_dirs", ())
        if "blocked_commands" in config.get("shell", {}):
            config["managed_jobs"]["blocked_commands"] = config["shell"]["blocked_commands"]
    if config.get("jobs", {}).get("enabled") is True and config["jobs"].get("foreground") is True:
        config.setdefault("shell", {}).update(
            managed_foreground=True, detach_after_seconds=config["jobs"].get("detach_after_seconds", 0),
        )
    for setting in ("startup_timeout_seconds", "foreground_start_retries"):
        if setting in config.get("jobs", {}):
            config.setdefault("shell", {})[f"job_{setting}"] = config["jobs"][setting]
    # Transient default for the wairu-next profile: opt the files plugin into
    # read_file_ranges unless the user set batch_reads explicitly.  Applied to
    # this in-memory copy only — never persisted back to the profile.
    if batch_reads_default:
        config = apply_batch_reads_default(config)
    return config


def apply_batch_reads_default(
    config: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Apply the transient ``batch_reads`` default to a plugins config mapping.

    Returns the same object when nothing changes.  When the default is added,
    a fresh top-level mapping and a fresh ``files`` mapping are returned so the
    caller's original mapping (and its hashes) stay untouched.  An explicit
    ``batch_reads`` setting — ``true``, ``false`` or an invalid value — is
    always respected and never overwritten.
    """
    files = config.get("files")
    if isinstance(files, dict) and "batch_reads" in files:
        return config
    config = dict(config)
    files = dict(files) if isinstance(files, dict) else {}
    files["batch_reads"] = True
    files["_implicit_batch_reads"] = True
    config["files"] = files
    return config


def workspace_semantiscan_config(plugins: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from wairu.workspace_instructions import instruction_scope

    cwd = Path.cwd().resolve()
    root, _ = instruction_scope(cwd)
    files = plugins.get("files", {})
    return {
        **plugins.get("semantiscan", {}),
        "_workspace_scope": (root, cwd, files.get("allowed_dirs") or ()),
        "_files_search": {
            key: files[key] for key in (
                "max_grep_results", "max_search_match_bytes", "search_timeout_seconds",
            ) if key in files
        },
    }


async def inject_llmcore_into_plugins(
    registry: "PluginRegistry", llmcore: Any, *, session_id: str | None = None, research_store_dir: str | None = None,
) -> int:
    """Hand the shared LLMCore instance to every plugin that accepts it.

    Some plugins (e.g. ``semantiscan``, ``web``) need the LLMCore instance to
    perform retrieval / generation or to reach the search-provider manager.
    Every enabled plugin exposing a ``set_llmcore`` method receives it.
    Non-fatal: a plugin without that hook simply keeps operating standalone.

    Shared by :class:`~wairu.sessions.manager.AutonomousSession` (fly) and
    :class:`~wairu.repl.session.REPLSession` (interactive).

    Args:
        registry: The plugin registry whose enabled plugins get the instance.
        llmcore: The shared ``LLMCore`` instance (may be ``None`` → no-op).
        research_store_dir: Archive directory from the effective Wairu profile.

    Returns:
        The number of plugins that accepted the instance.
    """
    if llmcore is None or registry is None:
        return 0
    injected = 0
    for plugin in registry.get_enabled():
        setter = getattr(plugin, "set_llmcore", None)
        if not callable(setter):
            continue
        try:
            setter(llmcore)
            injected += 1
        except Exception as exc:  # plugin is isolated
            logger.debug(
                "Plugin %s set_llmcore() failed (non-fatal): %s",
                getattr(plugin, "name", "?"),
                exc,
            )
    if injected:
        logger.debug("Injected LLMCore into %d plugin(s)", injected)
    if session_id is not None and registry.is_enabled("web"):
        try:
            await configure_host_research(
                registry.get("web"), getattr(llmcore, "config", None), session_id, store_dir=research_store_dir,
            )
        except Exception as exc:
            registry.disable("web", unavailable_reason="research setup failed")
            logger.warning(
                "Web tools disabled for this session. Research setup failed (%s). "
                "Check wairu.research.host_store_dir and the llmcore research settings.",
                type(exc).__name__,
            )
    return injected


async def _discard_research_open(opening: asyncio.Task[Any]) -> None:
    research = await opening
    await research.aclose()


async def configure_host_research(web: Any, config: Any, session_id: str, *, store_dir: str | None = None) -> bool:
    """Bind a built-in web plugin to a private llmcore research namespace."""
    if config is None or not callable(getattr(config, "get", None)):
        return False
    if store_dir is None:
        store_dir = config.get("wairu.research.host_store_dir", "")
        if not store_dir:
            store_dir = (config.get("wairu", {}).get("research", {}) or {}).get("host_store_dir", "")
    if not store_dir:
        return False
    setter = getattr(web, "set_host_research", None)
    if not callable(setter):
        return False
    from llmcore.research import ResearchClient

    namespace = hashlib.sha256(session_id.encode()).hexdigest()
    directory = Path(store_dir).expanduser() / namespace
    opening = asyncio.create_task(asyncio.to_thread(ResearchClient.from_config, directory, config))
    try:
        research = await asyncio.shield(opening)
    except asyncio.CancelledError:
        # SQLite may still be opening on the worker. Close the result on the
        # session loop before releasing the registry, even on repeated cancel.
        cleanup = asyncio.create_task(_discard_research_open(opening))
        while True:
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                if not cleanup.cancelled():
                    continue
            except Exception as exc:
                logger.debug("Cancelled research setup cleanup failed (%s)", type(exc).__name__)
            break
        raise
    setter(research, owns_store=True)
    web.host_research_fingerprint = research.admission_fingerprint
    return True


def inject_research_state_into_plugins(
    registry: "PluginRegistry",
    sources_getter: Any,
) -> int:
    """Hand a live research-sources accessor to plugins that accept it (F9).

    The research citation plugin reads the session's accumulated, deduped
    sources through ``sources_getter`` (a zero-arg callable). Only invoked by
    the session when the research preset is active, so plain fly / REPL never
    wire it. Non-fatal: a plugin without ``set_research_state`` is skipped.

    Args:
        registry: The plugin registry whose enabled plugins get the accessor.
        sources_getter: Zero-arg callable returning the current sources list.

    Returns:
        The number of plugins that accepted the accessor.
    """
    if sources_getter is None or registry is None:
        return 0
    injected = 0
    for plugin in registry.get_enabled():
        setter = getattr(plugin, "set_research_state", None)
        if not callable(setter):
            continue
        try:
            setter(sources_getter)
            injected += 1
        except Exception as exc:  # plugin is isolated
            logger.debug(
                "Plugin %s set_research_state() failed (non-fatal): %s",
                getattr(plugin, "name", "?"),
                exc,
            )
    return injected


def inject_research_run_into_plugins(registry: "PluginRegistry", run_id: str) -> int:
    """Hand the run identifier to research-aware plugins (F9 part B).

    The research plugin scopes its ephemeral per-run corpus collection to this
    id (``wairu-research-<run-id>``). Only invoked by the session under the
    research preset. Non-fatal: a plugin without ``set_run_id`` is skipped.

    Args:
        registry: The plugin registry whose enabled plugins get the run id.
        run_id: The session / run identifier.

    Returns:
        The number of plugins that accepted the run id.
    """
    if not run_id or registry is None:
        return 0
    injected = 0
    for plugin in registry.get_enabled():
        setter = getattr(plugin, "set_run_id", None)
        if not callable(setter):
            continue
        try:
            setter(run_id)
            injected += 1
        except Exception as exc:  # plugin is isolated
            logger.debug(
                "Plugin %s set_run_id() failed (non-fatal): %s",
                getattr(plugin, "name", "?"),
                exc,
            )
    return injected


def inject_research_memory_into_plugins(
    registry: "PluginRegistry",
    memory_getter: Any,
) -> int:
    """Hand a live research working-memory accessor to plugins that accept it (F9).

    The research plugin's ``research_verify`` tool reads the current
    ``synthesis_draft`` / ``findings`` through ``memory_getter`` to auto-extract
    claims. Only invoked by the session under the research preset. Non-fatal: a
    plugin without ``set_research_memory`` is skipped.

    Args:
        registry: The plugin registry whose enabled plugins get the accessor.
        memory_getter: Zero-arg callable returning the research working memory.

    Returns:
        The number of plugins that accepted the accessor.
    """
    if memory_getter is None or registry is None:
        return 0
    injected = 0
    for plugin in registry.get_enabled():
        setter = getattr(plugin, "set_research_memory", None)
        if not callable(setter):
            continue
        try:
            setter(memory_getter)
            injected += 1
        except Exception as exc:  # plugin is isolated
            logger.debug(
                "Plugin %s set_research_memory() failed (non-fatal): %s",
                getattr(plugin, "name", "?"),
                exc,
            )
    return injected


def format_tool_for_prompt(tool: ToolDefinition) -> str:
    """Render one tool's signature and policy as a line in the system prompt."""
    params = ", ".join(
        f"{k}: {v.get('type', 'string') if isinstance(v, dict) else 'string'}"
        for k, v in tool.parameters.items()
    )
    risk = f" [risk: {tool.risk_level}]" if tool.risk_level != "low" else ""
    return f"  - {tool.name}({params}){risk}: {tool.description}"


def format_tools_for_prompt(tools: list[ToolDefinition], *, native_runtime=None) -> str:
    """Guide tool use with native declarations or render the legacy catalog."""
    if not tools:
        return ""
    if native_runtime is not None:
        return native_runtime.render_system("wairu/tools/native_guidance")
    tool_lines = [format_tool_for_prompt(tool) for tool in tools]
    return (
        "--- Available Tools ---\n"
        + "\n".join(tool_lines)
        + "\n\nYou MUST call these tools to perform actions. "
        "Do NOT merely describe what you would do — invoke the "
        "appropriate tool function to execute the action."
    )


__all__ = [
    "PluginRegistry",
    "format_tools_for_prompt",
    "inject_llmcore_into_plugins",
    "inject_research_memory_into_plugins",
    "inject_research_run_into_plugins",
    "inject_research_state_into_plugins",
]
