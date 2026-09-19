# src/wairu/sessions/approval_policy.py
"""
Policy-based tool approval for non-interactive (headless/CI) runs — F11.

Interactive modes gate ``requires_approval`` tools behind a human prompt
(see :meth:`wairu.repl.session.REPLSession._repl_approve_tool`).  Headless
runs have no human, so approval decisions come from a declarative policy
instead: :func:`build_approval_callback` turns a permission mode plus an
allow-list into the async :data:`~wairu.sessions.tool_dispatch.ApprovalCallback`
the :class:`~wairu.sessions.tool_dispatch.ToolDispatcher` already consumes.

Denials surface exactly like interactive denials: the dispatcher records
the call as pending and feeds the standard "not approved" tool result back
to the model — never a crash.

Permission modes:

``default`` / ``allow-low``
    Approve a gated tool when its name is in the allow-list OR its
    ``risk_level`` is ``"low"``; deny otherwise.
``deny-all``
    Deny every approval-gated tool (the allow-list is ignored).
``approve-all``
    Approve everything (CI runs that fully trust their sandbox).

Tools with ``requires_approval=False`` never reach the callback and are
unaffected by the mode.
"""

from __future__ import annotations

from typing import Any, Iterable

from wairu.sessions.tool_dispatch import ApprovalCallback

#: Valid values for ``--permission-mode``.
PERMISSION_MODES: tuple[str, ...] = ("default", "allow-low", "deny-all", "approve-all")


def parse_allowed_tools(spec: str | Iterable[str] | None) -> frozenset[str]:
    """Normalise an ``--allowed-tools`` value into a set of tool names.

    Accepts a comma-separated string (``"run_command, write_file"``), any
    iterable of names, or ``None``.  Blank entries and surrounding
    whitespace are dropped.

    Args:
        spec: Raw allow-list specification.

    Returns:
        Frozen set of tool names (empty for ``None``/blank input).
    """
    if spec is None:
        return frozenset()
    parts: Iterable[str] = spec.split(",") if isinstance(spec, str) else spec
    return frozenset(part.strip() for part in parts if part and part.strip())


def build_approval_callback(
    permission_mode: str = "default",
    allowed_tools: str | Iterable[str] | None = None,
) -> ApprovalCallback:
    """Build a non-interactive approval callback from a policy.

    Args:
        permission_mode: One of :data:`PERMISSION_MODES`.
        allowed_tools: Allow-list of tool names (comma-separated string or
            iterable) that are approved regardless of risk level in
            ``default``/``allow-low`` mode.

    Returns:
        Async ``(tool_def, arguments) -> bool`` callback suitable for
        ``ToolDispatcher(approval_callback=...)``.

    Raises:
        ValueError: If ``permission_mode`` is not a known mode.
    """
    if permission_mode not in PERMISSION_MODES:
        raise ValueError(
            f"Unknown permission mode {permission_mode!r} "
            f"(choose from: {', '.join(PERMISSION_MODES)})"
        )
    allowed = parse_allowed_tools(allowed_tools)

    async def _approve(tool_def: Any, arguments: dict[str, Any]) -> bool:
        if permission_mode == "approve-all":
            return True
        if permission_mode == "deny-all":
            return False
        # default / allow-low: explicit allow-list first, then low risk.
        if getattr(tool_def, "name", "") in allowed:
            return True
        return str(getattr(tool_def, "risk_level", "")).lower() == "low"

    return _approve


__all__ = [
    "PERMISSION_MODES",
    "build_approval_callback",
    "parse_allowed_tools",
]
