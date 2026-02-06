# src/wairu/tui/__init__.py
"""
Wairu TUI Module

Provides Rich-based terminal UI components for Wairu.
"""

from wairu.tui.components import (
    ThinkingSpinner,
    create_progress_panel,
    display_assistant_message,
    display_error,
    display_system_message,
    display_welcome,
)

__all__ = [
    "ThinkingSpinner",
    "create_progress_panel",
    "display_assistant_message",
    "display_error",
    "display_system_message",
    "display_welcome",
]
