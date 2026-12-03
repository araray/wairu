"""Report counts observed in retained pytest output alongside the shell exit."""

import re

from wairu.sessions.tool_outcomes import shell_exit_details

PYTEST_TAIL_CHARS = 64 * 1024
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ITEM = r"[0-9]{1,7} (?:passed|failed|errors?|skipped|warnings?|deselected|xfailed|xpassed|reruns?)"
_TOTAL = re.compile(rf"(?P<items>{_ITEM}(?:, {_ITEM})*) in [0-9]+(?:\.[0-9]+)?s(?: \([0-9:.]+\))?\Z")
PYTEST_SUMMARY_OUTCOMES = frozenset({"passed", "failed", "error", "skipped", "deselected", "xfailed", "xpassed", "rerun"})


def pytest_summary_counts(output: str) -> dict[str, int]:
    """Read a terminal pytest count line from a bounded output suffix."""
    tail = _ANSI.sub("", output[-PYTEST_TAIL_CHARS:]).rstrip()
    line = tail.rpartition("\n")[2].strip(" =\t\r")
    if len(line) > 512 or not (summary := _TOTAL.fullmatch(line)):
        return {}
    counts = {}
    for item in summary["items"].split(", "):
        number, label = item.split()
        name = label.removesuffix("s") if label in {"errors", "reruns"} else label
        if name in PYTEST_SUMMARY_OUTCOMES:
            if name in counts:
                return {}
            counts[name] = int(number)
    return counts


def pytest_shell_exit_conflict(counts: dict[str, int], exit_code: int) -> bool:
    return exit_code == 0 and bool(counts.get("failed") or counts.get("error"))


def observed_pytest_output(tool: str, execution: dict) -> dict:
    """Project output evidence without interpreting it as a process exit."""
    if not (shell := shell_exit_details(tool, execution)) or shell["timed_out"]:
        return {}
    payload = execution["result"]
    streams = {
        key: counts for key in ("stdout", "stderr")
        if isinstance(text := payload.get(key), str) and (counts := pytest_summary_counts(text))
    }
    if not streams:
        return {}
    return {"pytest_output": {"streams": streams, "shell_exit_conflict": any(
        pytest_shell_exit_conflict(counts, shell["exit_code"]) for counts in streams.values()
    )}}


def pytest_output_rows(evidence: dict, *, include_conflict: bool = True) -> list[str]:
    lines = []
    for stream, counts in sorted(evidence["streams"].items()):
        labels = [f"{count:,} {name}{'s' if name in {'error', 'rerun'} and count != 1 else ''}"
                  for name, count in sorted(counts.items())]
        lines.append(f"Pytest summary in {stream} · " + " · ".join(labels))
    if include_conflict and evidence["shell_exit_conflict"]:
        lines.append("Pytest reported failures with shell exit 0.")
    return lines
