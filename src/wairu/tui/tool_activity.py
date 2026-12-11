"""Project tool operations into safe live terminal labels."""

from pathlib import Path

from wairu.plugins.patch_files import DIRECTORY_BUSY
from wairu.sessions.journal import format_elapsed_us
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.tool_outcomes import ObservedToolArguments, format_source_range_summary, shell_exit_label

_FILE_TOOLS = {"read_file", "read_file_lines", "write_file", "patch_file", "edit_file", "read_editor_lines"}
_DIRECTORY_TOOLS = {"list_dir", "glob", "grep"}
_COUNTS = {
    "read_file_lines": ("lines", "line", "lines"),
    "read_editor_lines": ("lines", "line", "lines"),
    "list_dir": ("entries", "entry", "entries"),
    "glob": ("matches", "match", "matches"),
    "grep": ("matches", "match", "matches"),
}


def _target(value, width):
    if not isinstance(value, str) or not value or not value.isprintable() or "://" in value:
        return None
    path = Path(value)
    if path.is_absolute():
        try:
            value = str(path.relative_to(Path.cwd()))
        except (OSError, ValueError):
            pass
    safe = redact_known_secrets(value)
    return safe if len(safe) <= width else "…" + safe[-(width - 1):]


def tool_activity_label(name: str, arguments: dict | None, status: str, *, width: int = 80) -> str:
    arguments = arguments if arguments is not None else {}
    error_code = getattr(arguments, "error_code", arguments.get("error_code"))
    safe_name = redact_known_secrets(name) if isinstance(name, str) and name.isprintable() else "Tool"
    labels = [safe_name[:96]]
    if status == "progress":
        progress, total = arguments["progress"], arguments["total"]
        amount = f"{progress:.6g}/{total:.6g}" if total is not None else f"{progress:.6g}"
        return f"{labels[0]} · MCP progress {amount}"
    if name in _FILE_TOOLS | _DIRECTORY_TOOLS:
        default = "." if name in _DIRECTORY_TOOLS else None
        if path := _target(arguments.get("path", default), max(8, width)):
            labels.append(path)
    if name == "read_file_lines" and status == "start":
        if type(tail := arguments.get("tail_lines")) is int and 0 < tail <= 10000:
            labels.append(f"last {tail:,} lines")
        elif type(offset := arguments.get("offset")) is int and 1 <= offset <= 10**9:
            labels.append(f"from line {offset:,}")
    if name == "read_file_ranges" and isinstance(arguments, ObservedToolArguments) and (counts := arguments.get("source_ranges")):
        labels.append(format_source_range_summary(counts))
    elif name == "run_command" and status in {"success", "error"} and type(arguments.get("exit_code")) is int:
        labels.append(shell_exit_label(arguments))
    elif status == "error" and error_code == "stale_target":
        labels.append("saved writer checkout changed" if name == "agent_swarm" else "target changed · fresh approval required")
        labels.extend(
            target for value in arguments.get("stale_targets", ())
            if (target := _target(value, max(8, width)))
        )
    elif status == "error" and error_code == DIRECTORY_BUSY:
        labels.append("directory busy · wait for the other writer")
    else:
        labels.append({"start": "running", "success": "succeeded", "error": "failed", "denied": "denied",
                       "detached": "detached", "foreground": "in foreground"}.get(status, "updated"))
    if isinstance(arguments, ObservedToolArguments):
        if status == "success" and (count_spec := _COUNTS.get(name)):
            field, one, many = count_spec
            if (count := arguments.counts.get(field)) is not None:
                labels.append(f"{count:,} {one if count == 1 else many}")
        labels.append(format_elapsed_us(arguments.elapsed_ns // 1000))
        if arguments.result_sequence is not None:
            labels.append(f"receipt #{arguments.result_sequence}")
            if arguments.turn_id is not None:
                labels.append(f"turn {arguments.turn_id[:8]}")
    return " · ".join(labels)
