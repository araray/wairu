# src/wairu/repl/__init__.py
"""
Wairu REPL Module

Provides the interactive Read-Eval-Print Loop functionality.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wairu.repl.commands import REPLCommandHandler
    from wairu.repl.session import REPLSession

__all__ = ["REPLCommandHandler", "REPLSession"]


def __getattr__(name):
    if name == "REPLCommandHandler":
        from wairu.repl.commands import REPLCommandHandler

        return REPLCommandHandler
    if name == "REPLSession":
        from wairu.repl.session import REPLSession

        return REPLSession
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
