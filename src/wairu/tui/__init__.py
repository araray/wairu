# src/wairu/tui/__init__.py
"""
Wairu TUI Module

Provides Rich-based terminal UI components for Wairu.
"""

from wairu.tui.components import (
    StreamRenderer,
    ThinkingSpinner,
    create_progress_panel,
    display_assistant_message,
    display_error,
    display_system_message,
    display_welcome,
    format_tool_activity_line,
)

__all__ = [
    "StreamRenderer",
    "ThinkingSpinner",
    "create_progress_panel",
    "display_assistant_message",
    "display_error",
    "display_system_message",
    "display_welcome",
    "format_tool_activity_line",
]
