# src/wairu/plugins/builtin/__init__.py
"""
Wairu Built-in Plugins.

Built-in plugins that ship with Wairu and are loaded automatically
by the :class:`~wairu.plugins.registry.PluginRegistry`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
from wairu.plugins.builtin.lsp import LanguageNavigationPlugin
from wairu.plugins.builtin.managed_jobs import ManagedJobsPlugin
from wairu.plugins.builtin.media import MediaPlugin
from wairu.plugins.builtin.memory import MemoryPlugin
from wairu.plugins.builtin.research import ResearchPlugin
from wairu.plugins.builtin.sandbox import LLMCoreSandboxPlugin
from wairu.plugins.builtin.semantiscan import SemantiscanPlugin
from wairu.plugins.builtin.shell import ShellPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.builtin.todos import TodosPlugin
from wairu.plugins.builtin.web import WebPlugin

if TYPE_CHECKING:
    from wairu.plugins.base import WairuPlugin

# All built-in plugin classes — loaded by PluginRegistry._load_builtin_plugins().
# LLMCoreSandboxPlugin is opt-in: it advertises no tools unless
# [wairu.plugins.llmcore_sandbox] enabled=true and a Docker/VM backend is up.
BUILTIN_PLUGINS: list[type[WairuPlugin]] = [
    ShellPlugin,
    FilesPlugin,
    WebPlugin,
    SemantiscanPlugin,
    LanguageNavigationPlugin,
    ProcessJobsPlugin,
    ManagedJobsPlugin,
    TodosPlugin,
    MemoryPlugin,
    MediaPlugin,
    SubagentsPlugin,
    ResearchPlugin,
    LLMCoreSandboxPlugin,
]

__all__ = [
    "BUILTIN_PLUGINS",
    "FilesPlugin",
    "LanguageNavigationPlugin",
    "LLMCoreSandboxPlugin",
    "MediaPlugin",
    "MemoryPlugin",
    "ProcessJobsPlugin",
    "ResearchPlugin",
    "SemantiscanPlugin",
    "ShellPlugin",
    "SubagentsPlugin",
    "TodosPlugin",
    "WebPlugin",
]
