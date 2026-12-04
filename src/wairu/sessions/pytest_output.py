"""Report counts observed in retained pytest output alongside the shell exit."""

import re

from wairu.sessions.tool_outcomes import shell_exit_details

PYTEST_TAIL_CHARS = 64 * 1024
PYTEST_FAILURE_DETAILS = "pytest_failure_details"
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ITEM = r"[0-9]{1,7} (?:passed|failed|errors?|skipped|warnings?|deselected|xfailed|xpassed|reruns?)"
_TOTAL = re.compile(rf"(?P<items>{_ITEM}(?:, {_ITEM})*) in [0-9]+(?:\.[0-9]+)?s(?: \([0-9:.]+\))?\Z")
_COLLECTION_END = re.compile(
    rf"(?m)^!+ Interrupted: [1-9][0-9]{{0,6}} errors? during collection !+[ \t]*\r?\n"
    rf"[ =\t]*{_ITEM}(?:, {_ITEM})* in (?P<duration>[0-9]+(?:\.[0-9]+)?s(?: \([0-9:.]+\))?)"
    rf"[ =\t\r\n]*\Z",
)
_MODULE_NAME = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_MISSING_MODULE = re.compile(
    rf"^E[ \t]+ModuleNotFoundError: No module named (?P<quote>['\"])(?P<module>{_MODULE_NAME})"
    r"(?P=quote)[ \t\r]*$", re.MULTILINE | re.ASCII,
)
_NODE = re.compile(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py(?:::[A-Za-z0-9_]+)*\Z")
_EXCEPTIONS = frozenset({
    "AssertionError", "AttributeError", "ImportError", "KeyError", "ModuleNotFoundError",
    "RuntimeError", "SyntaxError", "TypeError", "ValueError",
})
_FAILURE_ROW_LIMIT = 8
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


def pytest_failure_rows(output: str) -> list[dict[str, str]]:
    """Read bounded test selectors and standard exception names from the short summary."""
    failures = {}
    summary = False
    for line in _ANSI.sub("", output[-PYTEST_TAIL_CHARS:]).splitlines():
        if line.startswith("=") and " short test summary info " in line:
            summary = True
            continue
        if summary and line.startswith(("=", "!")):
            break
        if not summary:
            continue
        state, _, detail = line.partition(" ")
        if state not in ("FAILED", "ERROR"):
            continue
        node, _, message = detail.partition(" - ")
        node = node.partition("[")[0]
        if len(node) > 200 or not _NODE.fullmatch(node):
            continue
        failure = {"test": node, "state": state.lower()}
        if (exception := message.partition(":")[0]) in _EXCEPTIONS:
            failure["exception"] = exception
        failures.setdefault(node, failure)
        if len(failures) == _FAILURE_ROW_LIMIT:
            break
    return list(failures.values())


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


def captured_pytest_failure_details(output: dict) -> dict:
    """Keep test identities from a completed pytest failure in either native pipe."""
    failures, missing = {}, set()
    for stream in ("stdout", "stderr"):
        text = output.get(stream)
        if not isinstance(text, str):
            continue
        tail = _ANSI.sub("", text[-PYTEST_TAIL_CHARS:])
        counts = pytest_summary_counts(tail)
        if not (counts.get("failed") or counts.get("error")):
            continue
        for row in pytest_failure_rows(tail):
            failures.setdefault(row["test"], row)
        missing.update(pytest_missing_collection_imports(tail))
    if not (failures or missing):
        return {}
    return {"failures": list(failures.values())[:_FAILURE_ROW_LIMIT], "missing_imports": sorted(missing)[:4]}


def valid_pytest_failure_details(value) -> bool:
    if not isinstance(value, dict) or set(value) != {"failures", "missing_imports"}:
        return False
    failures, missing = value["failures"], value["missing_imports"]
    if (not isinstance(failures, list) or len(failures) > _FAILURE_ROW_LIMIT
            or not isinstance(missing, list) or len(missing) > 4 or not (failures or missing)):
        return False
    nodes = set()
    for row in failures:
        if (not isinstance(row, dict) or set(row) not in ({"test", "state"}, {"test", "state", "exception"})
                or not isinstance(node := row["test"], str) or len(node) > 200 or not _NODE.fullmatch(node)
                or node in nodes or row["state"] not in ("failed", "error")
                or ("exception" in row and (not isinstance(row["exception"], str) or row["exception"] not in _EXCEPTIONS))):
            return False
        nodes.add(node)
    return all(
        isinstance(name, str) and len(name) <= 120 and re.fullmatch(_MODULE_NAME, name, re.ASCII) for name in missing
    ) and missing == sorted(set(missing))


def pytest_failure_detail_lines(value: dict) -> list[str]:
    lines = []
    if value["failures"]:
        lines.append("Pytest failures from the captured output:")
        for row in value["failures"]:
            suffix = f" ({row['exception']})" if "exception" in row else ""
            lines.append(f"{row['state'].upper()} {row['test']}{suffix}")
    if value["missing_imports"]:
        lines.append("Missing Python imports: " + ", ".join(value["missing_imports"]))
    return lines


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
