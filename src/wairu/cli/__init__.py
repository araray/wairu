# src/wairu/cli/__init__.py
"""
Wairu CLI Module

Provides the command-line interface for Wairu using Typer.
"""

from wairu.cli.main import app, main

__all__ = ["app", "main"]
