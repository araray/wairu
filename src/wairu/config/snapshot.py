"""Safe effective-configuration snapshot for the Confy NEXT producer API.

The heavy lifting (discovery, redaction, digesting) is done by
``confy.provenance.project_snapshot``. This module only supplies the
reviewed disclosure policy and the already-recorded file history as a
positive allowlist of public Wairu key paths. Confy is imported lazily so
older Confy installs keep startup, help, and every other config command.
"""

from __future__ import annotations

import json
from typing import Any

from wairu.config.resolver import EffectiveConfig, parse_key

#: Concise operator message used when the installed Confy cannot project
#: snapshots. It names the needed update only — no paths, no stack details.
CONFY_SNAPSHOT_UPDATE = (
    "Configuration snapshot needs a newer Confy: update to Confy NEXT"
    " (its provenance module adds the safe snapshot export)."
)

#: Selector refused without echoing the operator's input.
SELECTOR_REFUSED = "Snapshot selector is outside the reviewed configuration key set."

_BoundedInt = tuple[str, int, int]
_Enum = tuple[str, frozenset[str]]

_REVIEWED: dict[tuple[str, ...], _BoundedInt | _Enum | tuple[str]] = {
    # Context budget (wairu.context).
    ("wairu", "context", "enabled"): ("bool",),
    ("wairu", "context", "max_context_tokens"): ("int", 0, 1_000_000),
    ("wairu", "context", "max_history_turns"): ("int", 0, 10_000),
    ("wairu", "context", "max_history_tokens"): ("int", 0, 10_000_000),
    # LLM message protocol (wairu.protocol).
    ("wairu", "protocol", "tool_role"): ("enum", frozenset({"auto", "off", "legacy"})),
    ("wairu", "protocol", "tool_loop"): ("enum", frozenset({"coding", "legacy"})),
    ("wairu", "protocol", "stream_tools"): ("bool",),
    ("wairu", "protocol", "stream_text"): ("bool",),
    ("wairu", "protocol", "compact_tool_annotations"): ("bool",),
    ("wairu", "protocol", "preserve_responses_tool_cache"): ("bool",),
    ("wairu", "protocol", "supervise_required_check"): ("bool",),
    ("wairu", "protocol", "reserve_check_after_required_edits"): ("bool",),
    ("wairu", "protocol", "verify_when_required_edits_ready"): ("bool",),
    ("wairu", "protocol", "finish_after_check"): ("bool",),
    ("wairu", "protocol", "observe_required_check_edits"): ("bool",),
    ("wairu", "protocol", "repair_failed_draft_after_cutoff"): ("bool",),
    ("wairu", "protocol", "repair_revisioned_reads"): ("bool",),
    ("wairu", "protocol", "revisioned_file_reads"): ("bool",),
    ("wairu", "protocol", "repair_timed_out_draft"): ("bool",),
    ("wairu", "protocol", "max_tool_rounds"): ("int", 0, 64),
    # Interactive launch and recording (wairu.interactive).
    ("wairu", "interactive", "tui"): ("bool",),
    ("wairu", "interactive", "tui_backend"): ("enum", frozenset({"avui", "textual"})),
    ("wairu", "interactive", "record_turns"): ("bool",),
    ("wairu", "interactive", "trace_capture"): ("enum", frozenset({"off", "metadata", "http"})),
    ("wairu", "interactive", "show_banner"): ("bool",),
    ("wairu", "interactive", "auto_save"): ("bool",),
    ("wairu", "interactive", "max_history"): ("int", 0, 10_000),
    # Project context injection (wairu.project).
    ("wairu", "project", "enabled"): ("bool",),
    ("wairu", "project", "git"): ("bool",),
    ("wairu", "project", "max_chars"): ("int", 0, 10_000_000),
    ("wairu", "project", "workspace_settings"): ("bool",),
    ("wairu", "subagents", "memory_absence_notice"): ("bool",),
    # A few other clearly useful bounded flags.
    ("wairu", "tui_enabled"): ("bool",),
    ("wairu", "log_level"): ("enum", frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})),
    ("wairu", "autonomous", "confirm_destructive"): ("bool",),
    ("wairu", "autonomous", "max_iterations"): ("int", 0, 10_000),
}

# Every table on the path to a reviewed leaf (root included). Discovery is
# allowed only along these prefixes; every other branch is omitted without
# examining its children.
_REVIEWED_PREFIXES: frozenset[tuple[str, ...]] = frozenset(
    keys[:stop] for keys in _REVIEWED for stop in range(1, len(keys))
) | {()}


def _valid_value(keys: tuple[str, ...], value: Any) -> bool:
    """Check the exact reviewed type, finite range, or enumerated string."""
    spec = _REVIEWED[keys]
    kind = spec[0]
    if kind == "bool":
        return isinstance(value, bool)  # bool is never accepted as an int.
    if kind == "int":
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and spec[1] <= value <= spec[2]
        )
    if kind == "enum":
        return isinstance(value, str) and value in spec[1]
    return False


def _disclosure_policy():
    """Build the producer policy: allowlist prefixes, reviewed leaves, omit rest.

    The producer passes absolute key paths (selector already included) for
    discovery ancestors, leaves, and history lookups alike.
    """
    def decide(path: tuple[str, ...], value: Any) -> str:
        if path in _REVIEWED:
            return "show" if _valid_value(path, value) else "redact"
        if path in _REVIEWED_PREFIXES:
            # Prefix traversal is only valid while the value is a table.
            # When a known prefix is overwritten by a string or list, the
            # branch carries arbitrary raw text, so omit it entirely.
            return "show" if isinstance(value, dict) else "omit"
        return "omit"

    return decide


def _selector_allowed(selector: tuple[str, ...]) -> bool:
    return selector in _REVIEWED_PREFIXES or selector in _REVIEWED


def _load_project_snapshot():
    """Import the Confy NEXT producer lazily; None when Confy is older."""
    try:
        from confy.provenance import project_snapshot
    except ImportError:
        return None
    return project_snapshot


def _project(snapshot: EffectiveConfig, selector: tuple[str, ...]) -> dict[str, Any]:
    """Project one resolved snapshot through the Confy producer."""
    project_snapshot = _load_project_snapshot()
    if project_snapshot is None:
        raise ValueError(CONFY_SNAPSHOT_UPDATE)

    def history(path: tuple[str, ...]) -> list[str]:
        # The producer passes absolute paths; only the normalized ordered
        # sources already recorded by the Wairu resolver are exposed.
        return [entry.source for entry in snapshot.history(path)]

    view = project_snapshot(
        snapshot.values,
        selector=selector,
        disclosure_policy=_disclosure_policy(),
        history=history,
    )
    # The digest covers the producer's canonical bytes; the projection's
    # entries are reported exactly as produced (no absent rows added).
    return view.as_dict()


def public_snapshot(snapshot: EffectiveConfig, selector: tuple[str, ...] = ()) -> dict[str, Any]:
    """Return the public Confy snapshot projection for a resolved config.

    The Confy digest is returned unmodified; callers may add their own
    top-level fields alongside it.
    """
    if not _selector_allowed(selector):
        raise ValueError(SELECTOR_REFUSED)
    return _project(snapshot, selector)


def snapshot_payload(snapshot: EffectiveConfig, selector: tuple[str, ...], scope: str) -> dict[str, Any]:
    """Confy public projection plus Wairu's basis and scope annotations."""
    data = public_snapshot(snapshot, selector)
    data["basis"] = "resolved-files"
    data["scope"] = scope
    return data


SESSION_TITLE = "Active session file settings"
SESSION_HINT = (
    "File projection only. Per-turn route, effort, and environment overrides"
    " are not listed here."
    " Use 'wairu config snapshot' to compare the settings stored on disk."
)


def session_snapshot_text(snapshot: EffectiveConfig, key: str = "") -> str:
    """Render the active session's admitted file settings for the terminal."""
    selector = parse_key(key) if key.strip() else ()
    # ValueErrors (e.g. the actionable missing-Confy message) propagate to
    # the /config handler; only selector enforcement happens upstream.
    data = public_snapshot(snapshot, selector)
    lines = [SESSION_TITLE, ""]
    if not data["entries"]:
        lines.append("No reviewed file settings match this selection.")
    for row in data["entries"]:
        name = ".".join(row["path"])
        if row["type"] == "redacted":
            text = "<redacted>"
        elif row["type"] == "null":
            text = "not set"
        else:
            text = json.dumps(row["value"], ensure_ascii=False)
        layer = (row.get("winner") or {}).get("layer")
        lines.append(f"{name} = {text} ({layer})" if layer else f"{name} = {text}")
    lines.append("")
    lines.append(SESSION_HINT)
    return "\n".join(lines)


__all__ = [
    "CONFY_SNAPSHOT_UPDATE",
    "SELECTOR_REFUSED",
    "public_snapshot",
    "session_snapshot_text",
    "snapshot_payload",
]
