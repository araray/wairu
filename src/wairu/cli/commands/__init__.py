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
