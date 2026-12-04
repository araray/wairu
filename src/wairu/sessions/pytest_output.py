"""Report counts observed in retained pytest output alongside the shell exit."""

import re

from wairu.sessions.tool_outcomes import shell_exit_details

PYTEST_TAIL_CHARS = 64 * 1024
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ITEM = r"[0-9]{1,7} (?:passed|failed|errors?|skipped|warnings?|deselected|xfailed|xpassed|reruns?)"
_TOTAL = re.compile(rf"(?P<items>{_ITEM}(?:, {_ITEM})*) in [0-9]+(?:\.[0-9]+)?s(?: \([0-9:.]+\))?\Z")
_COLLECTION_END = re.compile(
    rf"(?m)^!+ Interrupted: [1-9][0-9]{{0,6}} errors? during collection !+[ \t]*\r?\n"
    rf"[ =\t]*{_ITEM}(?:, {_ITEM})* in (?P<duration>[0-9]+(?:\.[0-9]+)?s(?: \([0-9:.]+\))?)"
    rf"[ =\t\r\n]*\Z",
)
_MISSING_MODULE = re.compile(
    r"^E[ \t]+ModuleNotFoundError: No module named (?P<quote>['\"])(?P<module>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
    r"(?P=quote)[ \t\r]*$", re.MULTILINE | re.ASCII,
)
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


def stable_pytest_collection_output(output: str) -> str | None:
    """Remove the elapsed time from a terminal pytest collection interruption."""
    if not pytest_summary_counts(output).get("error"):
        return None
    offset = max(0, len(output) - PYTEST_TAIL_CHARS)
    if match := _COLLECTION_END.search(output, offset):
        start, end = match.span("duration")
        return output[:start] + "<elapsed>" + output[end:]
    return None


def pytest_missing_collection_imports(output: str) -> tuple[str, ...]:
    """Return bounded module names from a terminal pytest collection failure."""
    if stable_pytest_collection_output(output) is None:
        return ()
    matches = _MISSING_MODULE.finditer(output, max(0, len(output) - PYTEST_TAIL_CHARS))
    return tuple(sorted({name for match in matches if len(name := match["module"]) <= 120})[:4])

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
