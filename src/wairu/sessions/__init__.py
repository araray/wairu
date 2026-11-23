# src/wairu/sessions/__init__.py
"""
Wairu Sessions Module

Provides session management for both interactive and autonomous modes,
session recovery via checkpointing, transcript export, and tool
dispatch for autonomous agent tool-calling.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wairu.sessions.manager import SessionManager

# Lazy imports to avoid circular dependencies and keep startup fast.
# These are only needed when explicitly used.


def __getattr__(name: str):
    if name == "SessionManager":
        from wairu.sessions.manager import SessionManager

        return SessionManager

    if name in ("RecoveryManager", "SessionCheckpoint", "create_checkpoint_from_session"):
        from wairu.sessions.recovery import (
            RecoveryManager,
            SessionCheckpoint,
            create_checkpoint_from_session,
        )

        _map = {
            "RecoveryManager": RecoveryManager,
            "SessionCheckpoint": SessionCheckpoint,
            "create_checkpoint_from_session": create_checkpoint_from_session,
        }
        return _map[name]

    if name in (
        "SessionExporter",
        "SessionTranscript",
        "IterationRecord",
        "ExportFormat",
        "create_transcript_from_session",
    ):
        from wairu.sessions.export import (
            ExportFormat,
            IterationRecord,
            SessionExporter,
            SessionTranscript,
            create_transcript_from_session,
        )

        _map = {
            "SessionExporter": SessionExporter,
            "SessionTranscript": SessionTranscript,
            "IterationRecord": IterationRecord,
            "ExportFormat": ExportFormat,
            "create_transcript_from_session": create_transcript_from_session,
        }
        return _map[name]

    if name in (
        "convert_tools_to_llmcore",
        "extract_tool_calls",
        "find_tool_handler",
        "execute_tool",
        "execute_source_tool",
        "format_tool_results_as_message",
    ):
        from wairu.sessions.tool_dispatch import (
            convert_tools_to_llmcore,
            execute_source_tool,
            execute_tool,
            extract_tool_calls,
            find_tool_handler,
            format_tool_results_as_message,
        )

        _map = {
            "convert_tools_to_llmcore": convert_tools_to_llmcore,
            "extract_tool_calls": extract_tool_calls,
            "find_tool_handler": find_tool_handler,
            "execute_tool": execute_tool,
            "execute_source_tool": execute_source_tool,
            "format_tool_results_as_message": format_tool_results_as_message,
        }
        return _map[name]

    if name in ("ErrorClass", "RetryPolicy", "classify", "retry_call"):
        from wairu.sessions.resilience import ErrorClass, RetryPolicy, classify, retry_call

        _map = {
            "ErrorClass": ErrorClass,
            "RetryPolicy": RetryPolicy,
            "classify": classify,
            "retry_call": retry_call,
        }
        return _map[name]

    if name in ("ControlSignal", "parse_control_signal", "strip_think_blocks"):
        from wairu.sessions.signals import ControlSignal, parse_control_signal, strip_think_blocks

        _map = {
            "ControlSignal": ControlSignal,
            "parse_control_signal": parse_control_signal,
            "strip_think_blocks": strip_think_blocks,
        }
        return _map[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [  # noqa: RUF022 - keep grouped by sessions capability
    "SessionManager",
    # Recovery
    "RecoveryManager",
    "SessionCheckpoint",
    "create_checkpoint_from_session",
    # Export
    "SessionExporter",
    "SessionTranscript",
    "IterationRecord",
    "ExportFormat",
    "create_transcript_from_session",
    # Tool dispatch
    "convert_tools_to_llmcore",
    "extract_tool_calls",
    "find_tool_handler",
    "execute_tool",
    "execute_source_tool",
    "format_tool_results_as_message",
    # Resilience (R-1)
    "ErrorClass",
    "RetryPolicy",
    "classify",
    "retry_call",
    # Signals
    "ControlSignal",
    "parse_control_signal",
    "strip_think_blocks",
]
