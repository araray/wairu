# src/wairu/__init__.py
"""
Wairu - Agentic CLI for AI-Assisted Development

Wairu provides an interactive and autonomous interface for AI agents powered by
llmcore's Darwin cognitive cycle. It supports:

- Interactive REPL mode (`wairu run`)
- Autonomous "fly solo" mode (`wairu fly`)
- Background daemon operation (`wairu daemon`)
- Plugin ecosystem for extensibility

Example usage:
    # Interactive mode
    $ wairu run

    # Autonomous mode with a goal
    $ wairu fly "Fix all failing tests in the project"

    # Check system status
    $ wairu status

For programmatic use:
    from wairu.repl import REPLSession
    from wairu.cli.commands import run_command
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("wairu")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0+unknown"

__author__ = "Wairu Team"
__license__ = "MIT"

# Package-level exports
from wairu.exceptions import (
    ConfigurationError,
    PluginError,
    SessionError,
    WairuError,
)

__all__ = [
    "ConfigurationError",
    "PluginError",
    "SessionError",
    "WairuError",
    "__author__",
    "__license__",
    "__version__",
]
