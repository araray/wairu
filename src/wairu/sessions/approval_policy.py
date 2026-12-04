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

from dataclasses import dataclass
from typing import Any, Iterable

#: Valid values for ``--permission-mode``.
PERMISSION_MODES: tuple[str, ...] = ("default", "allow-low", "deny-all", "approve-all")
HEADLESS_APPROVAL_CATALOG_VERSION = 1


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


@dataclass(frozen=True, slots=True)
class HeadlessApprovalPolicy:
    permission_mode: str
    allowed_tools: frozenset[str]
    review_only_tools: frozenset[str] = frozenset()

    def approves(self, tool_def: Any) -> bool:
        if self.permission_mode == "approve-all":
            return True
        if self.permission_mode == "deny-all":
            return False
        return (getattr(tool_def, "name", "") in self.allowed_tools
                or str(getattr(tool_def, "risk_level", "")).lower() == "low")

    def can_advertise(self, tool_def: Any) -> bool:
        return (not getattr(tool_def, "requires_approval", False) or self.approves(tool_def)
                or (bool(self.review_only_tools) and getattr(tool_def, "name", "") in self.review_only_tools))

    async def __call__(self, tool_def: Any, arguments: dict[str, Any]) -> bool:
        return self.approves(tool_def)


def build_approval_callback(
    permission_mode: str = "default",
    allowed_tools: str | Iterable[str] | None = None,
    review_only: str | Iterable[str] | None = None,
) -> HeadlessApprovalPolicy:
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
    return HeadlessApprovalPolicy(
        permission_mode, parse_allowed_tools(allowed_tools), parse_allowed_tools(review_only),
    )


__all__ = [
    "PERMISSION_MODES",
    "build_approval_callback",
    "parse_allowed_tools",
]
