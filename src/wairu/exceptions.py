# src/wairu/exceptions.py
"""
Wairu Exceptions Module

Defines the exception hierarchy for Wairu errors.
All Wairu exceptions inherit from WairuError for easy catching.
"""

from typing import Any, Optional


class WairuError(Exception):
    """
    Base exception for all Wairu errors.

    All Wairu-specific exceptions should inherit from this class
    to enable catching all Wairu errors with a single except clause.

    Args:
        message: Human-readable error description.
        details: Optional dictionary with additional context.
    """

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            detail_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({detail_str})"
        return self.message


class SessionError(WairuError):
    """
    Session-related errors.

    Raised when there are issues with session management,
    including loading, saving, or accessing sessions.
    """

    def __init__(
        self,
        message: str,
        session_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if session_id:
            details["session_id"] = session_id
        super().__init__(message, details)
        self.session_id = session_id


class ConfigurationError(WairuError):
    """
    Configuration-related errors.

    Raised when configuration is invalid, missing required values,
    or cannot be loaded.
    """

    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if config_key:
            details["config_key"] = config_key
        super().__init__(message, details)
        self.config_key = config_key


class GrimoireStartupError(ConfigurationError):
    """A control-plane admission failure whose diagnostic contains no prompt text."""

    def __init__(self, message: str, *, reason: str, layer: str | None = None, **location: str):
        config_key = (
            "wairu.grimoire.user_repo_path" if layer == "user" and reason != "required_spell_invalid"
            else "wairu.grimoire"
        )
        super().__init__(message, config_key=config_key)
        self.diagnostic = {"state": "startup_grimoire_invalid", "stage": "grimoire", "reason": reason,
                           "detail": message, "config_key": config_key, **location}
        if layer is not None:
            self.diagnostic["layer"] = layer


class PluginError(WairuError):
    """
    Plugin-related errors.

    Raised when there are issues loading, initializing,
    or executing plugins.
    """

    def __init__(
        self,
        message: str,
        plugin_name: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if plugin_name:
            details["plugin_name"] = plugin_name
        super().__init__(message, details)
        self.plugin_name = plugin_name


class REPLError(WairuError):
    """
    REPL-related errors.

    Raised when there are issues with the REPL loop,
    command parsing, or execution.
    """

    pass


class DaemonError(WairuError):
    """
    Daemon-related errors.

    Raised when there are issues with daemon lifecycle,
    IPC communication, or background operations.
    """

    pass


class GoalError(WairuError):
    """
    Goal management errors.

    Raised when there are issues creating, updating,
    or managing goals.
    """

    def __init__(
        self,
        message: str,
        goal_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if goal_id:
            details["goal_id"] = goal_id
        super().__init__(message, details)
        self.goal_id = goal_id


class ProviderError(WairuError):
    """
    LLM provider errors.

    Raised when there are issues connecting to or
    using LLM providers.
    """

    def __init__(
        self,
        message: str,
        provider_name: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if provider_name:
            details["provider_name"] = provider_name
        super().__init__(message, details)
        self.provider_name = provider_name


class PersonaError(WairuError):
    """
    Persona resolution errors (F7).

    Raised when a requested persona cannot be resolved — an unknown name
    that matches neither a ``[wairu.personas.<name>]`` config profile nor an
    llmcore builtin persona, or an invalid persona profile table.

    Args:
        message: Human-readable error description.
        persona_name: The persona name that failed to resolve.
        available: Names of the personas that *are* resolvable, for a helpful
            "did you mean" list.
        details: Optional dictionary with additional context.
    """

    def __init__(
        self,
        message: str,
        persona_name: Optional[str] = None,
        available: Optional[list[str]] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if persona_name:
            details["persona"] = persona_name
        if available:
            details["available"] = ", ".join(available)
        super().__init__(message, details)
        self.persona_name = persona_name
        self.available = list(available or [])


# Intentionally shadows the builtin: this is wairu's public, namespaced
# timeout error (wairu.exceptions.TimeoutError); renaming would break API.
class TimeoutError(WairuError):  # noqa: A001
    """
    Timeout errors.

    Raised when an operation exceeds its allowed time limit.
    """

    def __init__(
        self,
        message: str,
        timeout_seconds: Optional[float] = None,
        details: Optional[dict[str, Any]] = None,
    ):
        details = details or {}
        if timeout_seconds is not None:
            details["timeout_seconds"] = timeout_seconds
        super().__init__(message, details)
        self.timeout_seconds = timeout_seconds
