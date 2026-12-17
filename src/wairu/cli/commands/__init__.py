# src/wairu/cli/commands/__init__.py
"""
Wairu CLI Commands Module

Contains implementations for all CLI commands:
- run: Interactive REPL mode
- fly: Autonomous operation mode
- status: System status display
- goal: Goal management
- config: Configuration management
- daemon: Background service management
- plugin: Plugin management
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wairu.cli.commands.config import config_command
    from wairu.cli.commands.fly import fly_command
    from wairu.cli.commands.goal import goal_command
    from wairu.cli.commands.plugin import plugin_command
    from wairu.cli.commands.run import run_command
    from wairu.cli.commands.status import status_command

__all__ = [
    "config_command",
    "fly_command",
    "goal_command",
    "plugin_command",
    "run_command",
    "status_command",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{name.removesuffix('_command')}", __name__)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
