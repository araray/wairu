"""Recognize retained test-runner verdicts independently of the shell exit."""

import json
import re
import shlex
from collections.abc import Awaitable
from posixpath import basename

from wairu.sessions.local_process import (
    ShellOutputSink,
    ShellPipeCapture,
    split_shell_pipe_capture,
    valid_output_tail_lines,
)
from wairu.sessions.pytest_output import (
    PYTEST_FAILED_CASES,
    PYTEST_FAILURE_DETAILS,
    PYTEST_SUMMARY_OUTCOMES,
    captured_pytest_failed_cases,
    captured_pytest_failure_details,
    pytest_output_rows,
    pytest_summary_counts,
)
from wairu.sessions.required_check import ShellTestPolicy
from wairu.sessions.tool_outcomes import shell_exit_details

_TAIL_CHARS = 64 * 1024
TEST_TAIL_BYTES = 32 * 1024
CAPTURED_TEST_COUNTS = "captured_test_counts"
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CTEST_TOTAL = re.compile(
    r"(?m)^(?P<percent>[0-9]{1,3})% tests passed, (?P<failed>[0-9]{1,7}) tests failed out of (?P<total>[0-9]{1,7})\n"
    r"(?:[ \t]*\n)*Total Test time \(real\) =[ \t]+[0-9]+(?:\.[0-9]+)? sec[ \t]*(?:\n|\Z)"
)
_CTEST_FAILURE = re.compile(r"[0-9]{1,7} - .+ \([^)]+\)")
_NODE_TOTAL = re.compile(
    r"(?m)^1\.\.[0-9]{1,7}\n# tests (?P<total>[0-9]{1,7})\n# suites [0-9]{1,7}\n"
    r"# pass (?P<passed>[0-9]{1,7})\n# fail (?P<failed>[0-9]{1,7})\n"
    r"# cancelled (?P<cancelled>[0-9]{1,7})\n# skipped (?P<skipped>[0-9]{1,7})\n"
    r"# todo (?P<todo>[0-9]{1,7})\n# duration_ms [0-9]+(?:\.[0-9]+)?\Z"
)
_CARGO_SUMMARY = re.compile(
    r"(?m)^test result: (?P<verdict>ok|FAILED)\. (?P<passed>[0-9]{1,7}) passed; "
    r"(?P<failed>[0-9]{1,7}) failed; (?P<skipped>[0-9]{1,7}) ignored; "
    r"(?P<measured>[0-9]{1,7}) measured; [0-9]{1,7} filtered out; finished in [0-9]+(?:\.[0-9]+)?s[ \t]*$"
)
_CARGO_FAILURE_TRAILER = re.compile(r"error: test failed, to rerun pass .+")
_GO_PACKAGE = re.compile(
    r"(?m)^(?P<outcome>ok|FAIL|\?)[ \t]+(?P<package>[A-Za-z0-9_./~+-]+)\t+"
    r"(?P<detail>[0-9]+(?:\.[0-9]+)?s|\(cached\)|\[(?:build failed|setup failed|no test files)\])"
    r"(?:\tcoverage: [0-9]+(?:\.[0-9]+)?% of statements)?[ \t]*$"
)
_GO_IMPORT_PATH = re.compile(r"[A-Za-z0-9_./~+-]+")
_GO_JSON_VERDICTS = {"pass": "passed", "fail": "failed", "skip": "skipped"}
_GO_JSON_TEST_ACTIONS = {"start", "run", "pause", "cont", "bench", "output", *_GO_JSON_VERDICTS}
_GO_JSON_BUILD_ACTIONS = {"build-output", "build-fail"}
_VITEST_SUMMARY = re.compile(
    r"(?m)^[ \t]*Test Files[ \t]+(?P<files>[^\n]{1,160})\n"
    r"[ \t]*Tests[ \t]+(?P<tests>[^\n]{1,160})\n"
    r"(?:[ \t]*Errors[ \t]+(?P<errors>[0-9]{1,7}) errors?[ \t]*\n)?"
    r"[ \t]*Start at[ \t]+[0-9]{2}:[0-9]{2}:[0-9]{2}[ \t]*\n"
    r"[ \t]*Duration[ \t]+[0-9]+(?:\.[0-9]+)?(?:ms|s)(?:[ \t]+\([^\n]*\))?[ \t]*\Z"
)
_VITEST_COUNTS = re.compile(r"(?P<counts>.+) \((?P<total>[0-9]{1,7})\)")
_VITEST_COUNT = re.compile(r"(?P<count>[0-9]{1,7}) (?P<outcome>passed|failed|skipped|todo)")
_VITEST_OUTCOMES = ("passed", "failed", "skipped", "todo", "total")
_UNITTEST_SUMMARY = re.compile(
    r"(?m)^-{70}\nRan (?P<total>[0-9]{1,7}) tests? in [0-9]+(?:\.[0-9]+)?s\n\n"
    r"(?P<verdict>OK|FAILED)(?: \((?P<details>[^\n()]{1,160})\))?\Z"
)
_UNITTEST_DETAIL = re.compile(r"([a-z ]+)=([1-9][0-9]{0,6})")
_UNITTEST_OUTCOMES = {
    "failures": "failed", "errors": "error", "skipped": "skipped",
    "expected failures": "expected_failure", "unexpected successes": "unexpected_success",
}
RUNNER_LABELS = {
    "pytest": "Pytest", "ctest": "CTest", "node_tap": "Node TAP",
    "cargo": "Cargo", "go_test": "Go test", "vitest": "Vitest", "unittest": "Python unittest",
    "package_test": "package test script",
}
_RUNNER_POLICIES = {
    "cargo": ShellTestPolicy.GO_CARGO, "go_test": ShellTestPolicy.GO_CARGO, "vitest": ShellTestPolicy.VITEST,
    "unittest": ShellTestPolicy.UNITTEST,
}
_AGGREGATE_OUTCOMES = ("total", "passed", "failed", "cancelled", "skipped", "todo", "measured")
_TAIL_STAGE = re.compile(r"tail(?: +(?:-([0-9]{1,4})|-n +([0-9]{1,4})))?\Z")
_STDERR_TO_STDOUT = re.compile(r" +2>&1\Z")
_SHELL_EXPANSION = re.compile(r"[\x00-\x1f\x7f$`;&|<>(){}*?\[\]~#\\]")
_PYTHON = re.compile(r"python(?:3(?:\.[0-9]+)?)?\Z")
_PYTHON_TEST_FLAGS = {"-B", "-E", "-I", "-O", "-OO", "-s", "-S", "-u"}


def ctest_summary_counts(tail: str) -> dict[str, int]:
    summaries = list(_CTEST_TOTAL.finditer(tail))
    if not summaries:
        return {}
    summary = summaries[-1]
    failed, total = int(summary["failed"]), int(summary["total"])
    if total == 0 or failed > total or int(summary["percent"]) > 100:
        return {}
    remaining = [line.strip() for line in tail[summary.end():].splitlines() if line.strip()]
    if remaining[-1:] == ["Errors while running CTest"]:
        remaining.pop()
    if remaining and (remaining[0] != "The following tests FAILED:"
                      or any(not _CTEST_FAILURE.fullmatch(line) for line in remaining[1:])):
        return {}
    return {"total": total, "passed": total - failed, "failed": failed}


def node_tap_summary_counts(tail: str) -> dict[str, int]:
    if not (summary := _NODE_TOTAL.search(tail)):
        return {}
    counts = {label: int(count) for label, count in summary.groupdict().items()}
    if counts["total"] != sum(number for label, number in counts.items() if label != "total"):
        return {}
    return counts


def cargo_summary_counts(tail: str) -> dict[str, int]:
    counts = dict.fromkeys(("passed", "failed", "skipped", "measured"), 0)
    suites = list(_CARGO_SUMMARY.finditer(tail))
    if not suites:
        return {}
    trailer = tail[suites[-1].end():].strip()
    if trailer and not _CARGO_FAILURE_TRAILER.fullmatch(trailer):
        return {}
    for summary in suites:
        if (summary["verdict"] == "FAILED") != (int(summary["failed"]) > 0):
            return {}
        for name in counts:
            counts[name] += int(summary[name])
    total = sum(counts.values())
    return {"total": total, **counts} if total <= 9_999_999 else {}


def go_test_summary_counts(tail: str) -> dict[str, int]:
    packages = list(_GO_PACKAGE.finditer(tail))
    if not packages or len({row["package"] for row in packages}) != len(packages):
        return {}
    trailer = tail[packages[-1].end():].strip()
    counts = {"total": len(packages), "passed": 0, "failed": 0, "skipped": 0}
    labels = {"ok": "passed", "FAIL": "failed", "?": "skipped"}
    for row in packages:
        if (row["outcome"] == "?") != (row["detail"] == "[no test files]"):
            return {}
        if row["outcome"] != "FAIL" and row["detail"] in ("[build failed]", "[setup failed]"):
            return {}
        counts[labels[row["outcome"]]] += 1
    if trailer not in ("", "FAIL") or (trailer == "FAIL" and not counts["failed"]):
        return {}
    return counts


def _go_json_package_counts(text: str) -> dict[str, int]:
    """Read the package verdicts in a complete retained Go event suffix."""
    tail = text[-_TAIL_CHARS:]
    if '"Action"' not in tail:
        return {}
    packages = {}
    for line in reversed(tail.splitlines()):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            break
        if not isinstance(event, dict) or not isinstance(action := event.get("Action"), str):
            break
        if action in _GO_JSON_BUILD_ACTIONS and packages:
            continue
        if (action not in _GO_JSON_TEST_ACTIONS or not isinstance(package := event.get("Package"), str)
                or not _GO_IMPORT_PATH.fullmatch(package)):
            break
        verdict = _GO_JSON_VERDICTS.get(action) if "Test" not in event else None
        if not verdict:
            if not packages:
                return {}
            continue
        elapsed = event.get("Elapsed")
        if type(elapsed) not in (int, float) or not 0 <= elapsed < float("inf") or package in packages:
            return {}
        packages[package] = verdict
    if not packages:
        return {}
    counts = {"total": len(packages), **dict.fromkeys(_GO_JSON_VERDICTS.values(), 0)}
    for verdict in packages.values():
        counts[verdict] += 1
    return counts


def _vitest_counts(row: str) -> dict[str, int]:
    counts = dict.fromkeys(_VITEST_OUTCOMES, 0)
    if row == "no tests":
        return counts
    if not (summary := _VITEST_COUNTS.fullmatch(row)):
        return {}
    seen = set()
    for item in summary["counts"].split(" | "):
        if not (entry := _VITEST_COUNT.fullmatch(item)) or entry["outcome"] in seen:
            return {}
        seen.add(entry["outcome"])
        counts[entry["outcome"]] = int(entry["count"])
    total = int(summary["total"])
    if not total or total != sum(counts.values()):
        return {}
    counts["total"] = total
    return counts


def vitest_summary_counts(tail: str) -> dict[str, int]:
    if not (summary := _VITEST_SUMMARY.search(tail)):
        return {}
    files = _vitest_counts(summary["files"].strip())
    tests = _vitest_counts(summary["tests"].strip())
    if not tests or not files.get("total"):
        return {}
    return {**tests, **{f"file_{name}": count for name, count in files.items()}, "error": int(summary["errors"] or 0)}


def unittest_summary_counts(tail: str) -> dict[str, int]:
    if not (summary := _UNITTEST_SUMMARY.search(tail)):
        return {}
    # Subtests may record several outcomes per test, and suite setup can fail
    # before a test starts. Keep the runner's counts without inferring passes.
    counts = {"total": int(summary["total"]), **dict.fromkeys(_UNITTEST_OUTCOMES.values(), 0)}
    if details := summary["details"]:
        for item in details.split(", "):
            if not (detail := _UNITTEST_DETAIL.fullmatch(item)):
                return {}
            key = _UNITTEST_OUTCOMES.get(detail[1])
            if key is None or counts[key]:
                return {}
            counts[key] = int(detail[2])
    unsuccessful = any(counts[name] for name in ("failed", "error", "unexpected_success"))
    return counts if (summary["verdict"] == "FAILED") == unsuccessful else {}


def test_tail_text(data: bytes | bytearray, offset: int) -> str:
    # A retained suffix may start inside a line, including inside a number.
    if offset:
        data = data.partition(b"\n")[2]
    return data.decode("utf-8", errors="replace")


def test_prefix_text(data: bytes | bytearray, total: int) -> str:
    if len(data) < total:
        data = data.rpartition(b"\n")[0]
    return data.decode("utf-8", errors="replace")


class CapturedTestTails:
    """Bounded in-memory suffixes of the two native shell pipes."""

    def __init__(self, downstream: ShellOutputSink | None = None, *, capture_prefix=False) -> None:
        self._tails = {1: bytearray(), 2: bytearray()}
        self._prefixes = {1: bytearray(), 2: bytearray()} if capture_prefix else {}
        self._observed = {1: 0, 2: 0}
        self._downstream = downstream

    def append(self, fd: int, data: bytes) -> None:
        self._observe(fd, data)
        if self._downstream is not None:
            self._downstream.append(fd, data)

    def split_capture(self) -> ShellPipeCapture | None:
        capture = split_shell_pipe_capture(self._downstream)
        if capture is None:
            return None

        def observe(fd: int, data: bytes) -> None:
            self._observe(fd, data)
            if capture.observe is not None:
                capture.observe(fd, data)

        return ShellPipeCapture(observe, capture.write)

    def _observe(self, fd: int, data: bytes) -> None:
        if (prefix := self._prefixes.get(fd)) is not None and (room := TEST_TAIL_BYTES - len(prefix)):
            prefix.extend(data[:room])
        tail = self._tails[fd]
        tail.extend(data[-TEST_TAIL_BYTES:])
        del tail[:-TEST_TAIL_BYTES]
        self._observed[fd] += len(data)

    def publish(self, truncated: tuple[bool, bool]) -> dict | Awaitable[dict]:
        if self._downstream is not None:
            return self._downstream.publish(truncated)
        return {}

    def text(self) -> dict[str, str]:
        # An observer with no bytes must leave a supervisor's captured streams intact.
        return {
            name: test_tail_text(self._tails[fd], self._observed[fd] - len(self._tails[fd]))
            for fd, name in ((1, "stdout"), (2, "stderr"))
            if self._observed[fd]
        }

    def prefixes(self) -> dict[str, str]:
        return {stream: test_prefix_text(self._prefixes[fd], self._observed[fd])
                for fd, stream in ((1, "stdout"), (2, "stderr")) if self._prefixes.get(fd)}


def _summary_counts(payload: dict, *, test_policy: ShellTestPolicy) -> dict:
    tails = {
        stream: _ANSI.sub("", text[-_TAIL_CHARS:]).replace("\r\n", "\n").rstrip()
        for stream in ("stdout", "stderr") if isinstance(text := payload.get(stream), str)
    }
    summaries = {}
    summarizers = [("pytest", pytest_summary_counts), ("ctest", ctest_summary_counts),
                   ("node_tap", node_tap_summary_counts)]
    if test_policy >= ShellTestPolicy.GO_CARGO:
        summarizers.extend((("cargo", cargo_summary_counts), ("go_test", go_test_summary_counts)))
    if test_policy >= ShellTestPolicy.VITEST:
        summarizers.append(("vitest", vitest_summary_counts))
    if test_policy >= ShellTestPolicy.UNITTEST:
        summarizers.append(("unittest", unittest_summary_counts))
    for runner, summarize in summarizers:
        if streams := {stream: counts for stream, tail in tails.items() if (counts := summarize(tail))}:
            summaries[runner] = streams
    return summaries


def retain_test_observations(
    payload: dict, captured: dict, *, capture_pytest_failures: bool = False, capture_pytest_cases: bool = False,
    test_policy: ShellTestPolicy = ShellTestPolicy.STANDARD,
) -> dict:
    """Retain counts missing from the preview and bounded failure identities."""
    if payload.get("timed_out"):
        return payload
    output = {**payload, **captured}
    evidence = {}
    # Record structured Go results at capture time. Older receipts keep their
    # original interpretation when an observer only has the saved preview.
    go_json = {}
    if test_policy >= ShellTestPolicy.GO_CARGO:
        go_json = {stream: counts for stream in ("stdout", "stderr")
                   if isinstance(text := output.get(stream), str) and (counts := _go_json_package_counts(text))}
    if captured or go_json:
        preview_counts = _summary_counts(payload, test_policy=test_policy)
        counts = _summary_counts(output, test_policy=test_policy) if captured else dict(preview_counts)
        if go_json:
            counts["go_test"] = {**counts.get("go_test", {}), **go_json}
        if counts != preview_counts:
            evidence[CAPTURED_TEST_COUNTS] = counts
    if capture_pytest_failures and payload.get("returncode") in (1, 2):
        if details := captured_pytest_failure_details(output):
            evidence[PYTEST_FAILURE_DETAILS] = details
    if capture_pytest_cases and payload.get("returncode") == 1:
        if cases := captured_pytest_failed_cases(output):
            evidence[PYTEST_FAILED_CASES] = cases
    return {**payload, **evidence} if evidence else payload


def valid_captured_test_counts(summaries, *, test_policy: ShellTestPolicy = ShellTestPolicy.UNITTEST) -> bool:
    outcomes = {
        "pytest": PYTEST_SUMMARY_OUTCOMES,
        "ctest": {"total", "passed", "failed"},
        "node_tap": {"total", "passed", "failed", "cancelled", "skipped", "todo"},
    }
    if test_policy >= ShellTestPolicy.GO_CARGO:
        outcomes.update(cargo={"total", "passed", "failed", "skipped", "measured"},
                        go_test={"total", "passed", "failed", "skipped"})
    if test_policy >= ShellTestPolicy.VITEST:
        outcomes["vitest"] = {*_VITEST_OUTCOMES, *(f"file_{name}" for name in _VITEST_OUTCOMES), "error"}
    if test_policy >= ShellTestPolicy.UNITTEST:
        outcomes["unittest"] = {"total", *_UNITTEST_OUTCOMES.values()}
    if not isinstance(summaries, dict) or not summaries.keys() <= outcomes.keys():
        return False
    for runner, streams in summaries.items():
        if not isinstance(streams, dict) or not streams or not streams.keys() <= {"stdout", "stderr"}:
            return False
        for counts in streams.values():
            if not isinstance(counts, dict) or not counts or not counts.keys() <= outcomes[runner]:
                return False
            if any(type(count) is not int or not 0 <= count <= 9_999_999 for count in counts.values()):
                return False
            if runner == "vitest":
                if (counts.keys() != outcomes[runner] or not counts["file_total"]
                        or counts["total"] != sum(counts[name] for name in _VITEST_OUTCOMES if name != "total")
                        or counts["file_total"] != sum(counts[f"file_{name}"] for name in _VITEST_OUTCOMES if name != "total")):
                    return False
            elif runner == "unittest":
                if counts.keys() != outcomes[runner]:
                    return False
            elif runner != "pytest" and (
                counts.keys() != outcomes[runner]
                or counts["total"] != sum(count for name, count in counts.items() if name != "total")
            ):
                return False
    return True


def observed_test_output(
    tool: str, execution: dict, *, test_policy: ShellTestPolicy = ShellTestPolicy.UNITTEST,
) -> dict:
    if not (shell := shell_exit_details(tool, execution)) or shell["timed_out"]:
        return {}
    payload = execution["result"]
    summaries = payload.get(CAPTURED_TEST_COUNTS)
    if summaries is None or not valid_captured_test_counts(summaries):
        summaries = _summary_counts(payload, test_policy=test_policy)
    report = {}
    for runner, streams in summaries.items():
        if test_policy < _RUNNER_POLICIES.get(runner, ShellTestPolicy.STANDARD):
            continue
        conflict = shell["exit_code"] == 0 and any(
            counts.get("failed") or counts.get("error") or counts.get("cancelled")
            or counts.get("file_failed") or counts.get("unexpected_success")
            for counts in streams.values()
        )
        evidence = {"streams": streams, "shell_exit_conflict": conflict}
        if runner == "pytest":
            report["pytest_output"] = evidence
        else:
            report.setdefault("test_output", {})[runner] = evidence
    return report


def conflicting_test_summaries(report: dict) -> list[str]:
    runners = {"pytest": report.get("pytest_output", {}), **report.get("test_output", {})}
    return [runner for runner in RUNNER_LABELS if runners.get(runner, {}).get("shell_exit_conflict") is True]


def _literal_words(statement: str) -> list[str]:
    if _SHELL_EXPANSION.search(statement):
        return []
    try:
        return shlex.split(statement)
    except ValueError:
        return []


def _test_runner(words: list[str]) -> str | None:
    program = basename(words[0])
    if program in ("pytest", "ctest"):
        return program
    if _PYTHON.fullmatch(program):
        for index, flag in enumerate(words[1:], start=1):
            if flag in _PYTHON_TEST_FLAGS:
                continue
            if words[index:index + 2] in (["-m", "pytest"], ["-m", "unittest"]):
                return words[index + 1]
            return None
    if program in ("node", "nodejs") and "--test" in words[1:]:
        return "node_tap"
    if program in ("npm", "pnpm", "yarn") and (words[1:2] == ["test"] or words[1:3] == ["run", "test"]):
        return "package_test"
    if words[1:2] == ["test"]:
        return {"go": "go_test", "cargo": "cargo"}.get(program)
    if program == "vitest" and words[1:2] == ["run"]:
        return "vitest"
    return None


def _literal_test_pipeline(arguments: dict) -> tuple[str, str, list[str]] | None:
    command = arguments.get("command", "")
    if not isinstance(command, str) or len(command) > 2048:
        return None
    first, *consumers = command.strip().split("|")
    if not consumers or any(not _literal_words(stage) for stage in consumers):
        return None
    statement, *after_cd = re.split(r" +&& +", _STDERR_TO_STDOUT.sub("", first.rstrip()), maxsplit=1)
    prefix = ""
    if after_cd:
        cd = _literal_words(statement)
        if len(cd) != 2 or cd[0] != "cd" or not cd[1] or cd[1].startswith("-"):
            return None
        prefix = f"{shlex.join(cd)} && "
        statement = after_cd[0]
    words = _literal_words(statement)
    if not words or (runner := _test_runner(words)) is None:
        return None
    return runner, prefix + shlex.join(words), consumers


def _tail_retry(arguments: dict, command: str, consumers: list[str]) -> dict | None:
    if len(consumers) != 1 or not (tail := _TAIL_STAGE.fullmatch(consumers[0].strip())):
        return None
    lines = int(tail[1] or tail[2] or "10")
    preview = arguments.get("output_tail_lines", 0)
    if not lines or not valid_output_tail_lines(lines) or not valid_output_tail_lines(preview):
        return None
    return {**arguments, "command": command, "output_tail_lines": min(lines, preview or lines)}


def record_test_pipeline_exit(payload: dict, arguments: dict, *, pipefail: bool) -> dict:
    """Record when a literal pipeline did not expose the upstream test exit."""
    if pipefail or type(payload.get("returncode")) is not int or payload["returncode"] != 0 or payload.get("timed_out"):
        return payload
    if pipeline := _literal_test_pipeline(arguments):
        runner, command, consumers = pipeline
        retry = _tail_retry(arguments, command, consumers)
        return {**payload, "test_pipeline_runner": runner, **({"test_retry_arguments": retry} if retry else {})}
    return payload


def annotate_shell_test_result(
    payload: dict, *, arguments: dict | None = None, test_policy: ShellTestPolicy = ShellTestPolicy.UNITTEST,
) -> dict:
    """Retain the tool's exit and record any conflicting visible test summary."""
    if type(payload.get("returncode")) is not int or payload["returncode"] != 0 or payload.get("timed_out"):
        return payload
    report = observed_test_output("run_command", {"success": True, "result": payload}, test_policy=test_policy)
    if conflicts := conflicting_test_summaries(report):
        pipeline = _literal_test_pipeline(arguments) if arguments is not None else None
        retry = _tail_retry(arguments, *pipeline[1:]) if pipeline and pipeline[0] in conflicts else None
        return {**payload, "test_summary_conflicts": conflicts, **({"test_retry_arguments": retry} if retry else {})}
    return payload


def shell_test_result_hint(payload: dict) -> str | None:
    conflicts = payload.get("test_summary_conflicts")
    labels = [label for runner, label in RUNNER_LABELS.items() if runner in conflicts] if isinstance(conflicts, list) else []
    if labels:
        hint = (
            f"The retained {' and '.join(labels)} output reports unsuccessful tests. "
            "The shell exited 0. Verify using the test runner's own exit status."
        )
    elif isinstance(runner := payload.get("test_pipeline_runner"), str) and runner in RUNNER_LABELS:
        hint = f"The shell pipeline exited 0 without confirming the {RUNNER_LABELS[runner]} exit."
    else:
        return None
    if isinstance(retry := payload.get("test_retry_arguments"), dict):
        return f"{hint}\nUse this exact run_command input for verification.\n{json.dumps(retry, sort_keys=True)}"
    return f"{hint} Use output_tail_lines to shorten the output while keeping that status."


def format_test_output_rows(report: dict, *, include_conflicts: bool = True) -> list[str]:
    pytest_counts = report.get("pytest_output")
    lines = pytest_output_rows(pytest_counts, include_conflict=include_conflicts) if pytest_counts else []
    for runner, evidence in sorted(report.get("test_output", {}).items()):
        label = RUNNER_LABELS[runner]
        for stream, counts in sorted(evidence["streams"].items()):
            fields = [
                f"{counts[outcome]:,} {outcome}" for outcome in _AGGREGATE_OUTCOMES
                if outcome in counts and (counts[outcome] or outcome in {"total", "passed"})
            ]
            scope = "package summary" if runner == "go_test" else "summary"
            if runner == "vitest":
                fields.extend(
                    f"{counts[f'file_{outcome}']:,} files {outcome}"
                    for outcome in _VITEST_OUTCOMES if outcome != "total" and counts[f"file_{outcome}"]
                )
                if counts["error"]:
                    fields.append(f"{counts['error']:,} unhandled errors")
            elif runner == "unittest":
                fields.extend(
                    f"{counts[name]:,} {label}"
                    for name, label in (("error", "errors"), ("expected_failure", "expected failures"),
                                        ("unexpected_success", "unexpected successes"))
                    if counts[name]
                )
            lines.append(f"{label} {scope} in {stream} · " + " · ".join(fields))
        if include_conflicts and evidence["shell_exit_conflict"]:
            lines.append(f"{label} reported unsuccessful tests with shell exit 0.")
    return lines
