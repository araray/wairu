"""Report counts observed in retained pytest output alongside the shell exit."""

import json
import re
import shlex

from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.tool_outcomes import shell_exit_details

PYTEST_TAIL_CHARS = 64 * 1024
PYTEST_FAILURE_DETAILS = "pytest_failure_details"
PYTEST_FAILED_CASES = "pytest_failed_cases"
PYTEST_COLLECTION_FINGERPRINTS = "pytest_collection_fingerprints"
PYTEST_TARGET_FAILURE = "pytest_target_failure"
_ELAPSED = "<elapsed>"
_ARTIFACT_ID = re.compile(r"[a-f0-9]{32}\Z")
_SHA256 = re.compile(r"[a-f0-9]{64}\Z")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ITEM = r"[0-9]{1,7} (?:passed|failed|errors?|skipped|warnings?|deselected|xfailed|xpassed|reruns?)"
_DURATION = r"[0-9]+(?:\.[0-9]+)?s(?: \([0-9:.]+\))?"
_TOTAL = re.compile(rf"(?P<items>{_ITEM}(?:, {_ITEM})*) in {_DURATION}\Z")
_FAILURE_END = re.compile(rf"(?m)^[ =\t]*{_ITEM}(?:, {_ITEM})* in (?P<duration>{_DURATION})[ =\t\r\n]*\Z")
_COLLECTION_END = re.compile(
    rf"(?m)^!+ Interrupted: [1-9][0-9]{{0,6}} errors? during collection !+[ \t]*\r?\n"
    rf"[ =\t]*{_ITEM}(?:, {_ITEM})* in (?P<duration>{_DURATION})"
    rf"[ =\t\r\n]*\Z",
)
_NO_TESTS_END = re.compile(
    rf"(?m)^[ =\t]*no tests ran in (?P<duration>{_DURATION})"
    r"[ =\t\r\n]*\Z",
)
_MISSING_TARGET = re.compile(r"(?m)^ERROR: file or directory not found: (?P<target>[^\r\n]{1,200})[ \t\r\n]*\Z")
_MODULE_NAME = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
_MISSING_MODULE = re.compile(
    rf"^E[ \t]+ModuleNotFoundError: No module named (?P<quote>['\"])(?P<module>{_MODULE_NAME})"
    r"(?P=quote)[ \t\r]*$", re.MULTILINE | re.ASCII,
)
_NODE_FILE = r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py"
_NODE_MEMBERS = r"(?:::[A-Za-z0-9_]+)+"
_NODE_PARAM = r"\[[A-Za-z0-9_.:+,@%=-]+\]"
_NODE = re.compile(rf"{_NODE_FILE}(?:{_NODE_MEMBERS}(?:{_NODE_PARAM})?)?\Z")
_NODE_LIMIT = 200
_EXACT_NODE_FILE = r"(?:\.\./)*(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*\.py"
_EXACT_NODE = re.compile(rf"{_EXACT_NODE_FILE}{_NODE_MEMBERS}(?:{_NODE_PARAM})?\Z")
_SUMMARY_HEADER = re.compile(r"=+ short test summary info =+\Z")
MAX_PYTEST_FAILED_CASES = 32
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
        if len(node) > _NODE_LIMIT or not _NODE.fullmatch(node):
            node, _, _ = node.partition("[")
            if len(node) > _NODE_LIMIT or not _NODE.fullmatch(node):
                continue
        failure = {"test": node, "state": state.lower()}
        if (exception := message.partition(":")[0]) in _EXCEPTIONS:
            failure["exception"] = exception
        failures.setdefault(node, failure)
        if len(failures) == _FAILURE_ROW_LIMIT:
            break
    return list(failures.values())


def valid_pytest_failed_cases(cases, count):
    return (type(count) is int and 0 <= count <= MAX_PYTEST_FAILED_CASES
            and isinstance(cases, list) and len(cases) == count
            and all(isinstance(node, str) and len(node) <= _NODE_LIMIT and _EXACT_NODE.fullmatch(node)
                    and redact_known_secrets(node) == node for node in cases)
            and cases == sorted(set(cases)))


def pytest_verifier_case_fields(protocol):
    enabled = protocol.get("pytest_verifier_cases", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.protocol].pytest_verifier_cases must be a boolean.")
    return {"pytest_verifier_cases": True} if enabled else {}


def observes_pytest_verifier_cases(turn, step, call):
    from wairu.sessions.required_check import matches_turn_verifier_call

    return turn.opened.get("pytest_verifier_cases") is True and matches_turn_verifier_call(turn, step, call)


def captured_pytest_failed_cases(output):
    """Read all failed IDs from an intact short summary, or leave the comparison unavailable."""
    from llmcore.bridge.redact import redact

    candidates = []
    for stream in ("stdout", "stderr"):
        text = output.get(stream)
        if not isinstance(text, str) or not (counts := pytest_summary_counts(text)):
            continue
        failed = counts.get("failed", 0)
        if not counts.keys() <= {"failed", "passed"} or not 1 <= failed <= MAX_PYTEST_FAILED_CASES:
            return None
        lines = _ANSI.sub("", text[-PYTEST_TAIL_CHARS:]).rstrip().splitlines()
        header = next((i for i in range(len(lines) - 2, -1, -1) if _SUMMARY_HEADER.fullmatch(lines[i])), None)
        if header is None:
            return None
        rows = lines[header + 1:-1]
        if len(rows) != failed or any(not row.startswith("FAILED ") for row in rows):
            return None
        cases = sorted(row.removeprefix("FAILED ").partition(" - ")[0] for row in rows)
        if not valid_pytest_failed_cases(cases, failed) or any(redact(node) != node for node in cases):
            return None
        candidates.append(cases)
    if candidates and all(cases == candidates[0] for cases in candidates[1:]):
        return candidates[0]
    return None


def stable_pytest_collection_output(output: str) -> str | None:
    """Remove the elapsed time from a terminal pytest collection interruption."""
    if not pytest_summary_counts(output).get("error"):
        return None
    offset = max(0, len(output) - PYTEST_TAIL_CHARS)
    if match := _COLLECTION_END.search(output, offset):
        start, end = match.span("duration")
        return output[:start] + _ELAPSED + output[end:]
    return None


def stable_pytest_failure_output(output: str) -> str | None:
    """Replace the terminal elapsed time and preserve the failure body verbatim."""
    counts = pytest_summary_counts(output)
    if not counts.get("failed") or not counts.keys() <= {"passed", "failed"}:
        return None
    terminal = output.rstrip(" \t\r\n")
    line = terminal.rpartition("\n")[2]
    if (match := _FAILURE_END.fullmatch(_ANSI.sub("", line))) and line.count(match["duration"]) == 1:
        elapsed = match["duration"]
        start = len(terminal) - len(line) + line.index(elapsed)
        return output[:start] + _ELAPSED + output[start + len(elapsed):]
    return None


def stable_pytest_no_tests_output(output: str) -> str | None:
    """Replace only the elapsed time on a terminal zero-test summary."""
    if match := _NO_TESTS_END.search(output, max(0, len(output) - PYTEST_TAIL_CHARS)):
        start, end = match.span("duration")
        return output[:start] + _ELAPSED + output[end:]
    return None


def _normalize_pytest_tail(tail: bytes, stabilize) -> bytes | None:
    # Preserve all bytes outside the elapsed-time field, including invalid UTF-8.
    text = stabilize(tail.decode("utf-8", errors="surrogateescape"))
    return text.encode("utf-8", errors="surrogateescape") if text is not None else None


def _full_artifact(record) -> bool:
    return (isinstance(record, dict) and isinstance(artifact := record.get("artifact_id"), str)
            and _ARTIFACT_ID.fullmatch(artifact) is not None and "gap" not in record
            and record.get("source_offset", 0) == 0
            and type(record.get("retained_bytes")) is int and record["retained_bytes"] > 0
            and record.get("observed_bytes") == record["retained_bytes"]
            and isinstance(record.get("sha256"), str) and _SHA256.fullmatch(record["sha256"]) is not None)


def retained_pytest_collection_fingerprints(directory, payload: dict) -> dict:
    from wairu.sessions.test_output import CAPTURED_TEST_COUNTS
    from wairu.sessions.tool_artifacts import fingerprint_artifact_tail

    captured = payload.get(CAPTURED_TEST_COUNTS, {}).get("pytest", {})
    fingerprints = {}
    for stream, record in payload.get("output_artifacts", {}).items():
        if not _full_artifact(record):
            continue
        preview = payload.get(stream)
        counts = captured.get(stream) or pytest_summary_counts(preview if isinstance(preview, str) else "")
        if not counts.get("error"):
            continue
        try:
            comparable = fingerprint_artifact_tail(
                directory, record, PYTEST_TAIL_CHARS,
                lambda tail: _normalize_pytest_tail(tail, stable_pytest_collection_output),
            )
        except (OSError, ValueError):
            continue
        if comparable is not None:
            fingerprints[stream] = {"artifact_sha256": record["sha256"], **comparable}
    return fingerprints


def valid_pytest_output_fingerprints(value, artifacts) -> bool:
    if (not isinstance(value, dict) or not value or not value.keys() <= {"stdout", "stderr"}
            or not isinstance(artifacts, dict) or not value.keys() <= artifacts.keys()):
        return False
    for stream, entry in value.items():
        record = artifacts[stream]
        if (not _full_artifact(record) or not isinstance(entry, dict)
                or entry.keys() != {"artifact_sha256", "sha256", "bytes"}
                or entry["artifact_sha256"] != record["sha256"]
                or not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"])
                or type(entry["bytes"]) is not int
                or not max(0, record["retained_bytes"] - PYTEST_TAIL_CHARS) < entry["bytes"]
                       <= record["retained_bytes"] + len(_ELAPSED)):
            return False
    return True


def _valid_target(target) -> bool:
    return isinstance(target, str) and 0 < len(target) <= 200 and target.isprintable()


def recorded_pytest_target_failure(directory, payload: dict) -> dict:
    """Keep the rejected target and normalizable zero-test output from the native pipes."""
    from wairu.sessions.tool_artifacts import RANGE_LIMIT, fingerprint_artifact_tail, read_artifact

    artifacts = payload.get("output_artifacts", {})
    stderr = payload.get("stderr")
    if record := artifacts.get("stderr"):
        if not _full_artifact(record):
            return {}
        size = record["retained_bytes"]
        limit = min(PYTEST_TAIL_CHARS, RANGE_LIMIT, size)
        try:
            stderr = read_artifact(directory, record, size - limit, limit).decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return {}
    if not isinstance(stderr, str) or not (match := _MISSING_TARGET.search(_ANSI.sub("", stderr[-PYTEST_TAIL_CHARS:]))):
        return {}
    target = match["target"]
    if not _valid_target(target):
        return {}
    if record := artifacts.get("stdout"):
        if not _full_artifact(record):
            return {}
        try:
            comparable = fingerprint_artifact_tail(
                directory, record, PYTEST_TAIL_CHARS,
                lambda tail: _normalize_pytest_tail(tail, stable_pytest_no_tests_output),
            )
        except (OSError, ValueError):
            return {}
        if comparable is None:
            return {}
        return {"target": target, "stdout_fingerprint": {"artifact_sha256": record["sha256"], **comparable}}
    stdout = payload.get("stdout")
    return {"target": target} if isinstance(stdout, str) and stable_pytest_no_tests_output(stdout) else {}


def valid_pytest_target_failure(value, artifacts) -> bool:
    if (not isinstance(value, dict) or value.keys() not in ({"target"}, {"target", "stdout_fingerprint"})
            or not _valid_target(value["target"])):
        return False
    if "stdout_fingerprint" in value:
        return valid_pytest_output_fingerprints({"stdout": value["stdout_fingerprint"]}, artifacts)
    return not artifacts or "stdout" not in artifacts


def pytest_target_failure_hint(value: dict) -> str | None:
    if isinstance(value, dict) and _valid_target(target := value.get("target")):
        return (
            f"Pytest could not resolve the test target {json.dumps(target)}. No tests ran. "
            "Confirm the test path in the workspace before retrying. Use -k for a test-name filter."
        )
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
                or not isinstance(node := row["test"], str) or len(node) > _NODE_LIMIT or not _NODE.fullmatch(node)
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
            lines.append(f"{row['state'].upper()} {shlex.quote(row['test'])}{suffix}")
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
