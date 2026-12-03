"""Recognize retained test-runner verdicts independently of the shell exit."""

import re

from wairu.sessions.pytest_output import observed_pytest_output, pytest_output_rows
from wairu.sessions.tool_outcomes import shell_exit_details

_TAIL_CHARS = 64 * 1024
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
RUNNER_LABELS = {"pytest": "Pytest", "ctest": "CTest", "node_tap": "Node TAP"}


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


def observed_test_output(tool: str, execution: dict) -> dict:
    report = observed_pytest_output(tool, execution)
    if not (shell := shell_exit_details(tool, execution)) or shell["timed_out"]:
        return report
    tails = {
        stream: _ANSI.sub("", text[-_TAIL_CHARS:]).replace("\r\n", "\n").rstrip()
        for stream in ("stdout", "stderr") if isinstance(text := execution["result"].get(stream), str)
    }
    runners = {}
    for runner, summarize in (("ctest", ctest_summary_counts), ("node_tap", node_tap_summary_counts)):
        streams = {stream: counts for stream, tail in tails.items() if (counts := summarize(tail))}
        if streams:
            conflict = shell["exit_code"] == 0 and any(
                counts.get("failed") or counts.get("cancelled") for counts in streams.values()
            )
            runners[runner] = {"streams": streams, "shell_exit_conflict": conflict}
    if runners:
        report["test_output"] = runners
    return report


def conflicting_test_summaries(report: dict) -> list[str]:
    runners = {"pytest": report.get("pytest_output", {}), **report.get("test_output", {})}
    return [runner for runner in RUNNER_LABELS if runners.get(runner, {}).get("shell_exit_conflict") is True]


def annotate_shell_test_result(payload: dict) -> dict:
    """Retain the tool's exit and record any conflicting visible test summary."""
    if type(payload.get("returncode")) is not int or payload["returncode"] != 0 or payload.get("timed_out"):
        return payload
    report = observed_test_output("run_command", {"success": True, "result": payload})
    if conflicts := conflicting_test_summaries(report):
        return {**payload, "test_summary_conflicts": conflicts}
    return payload


def shell_test_result_hint(payload: dict) -> str | None:
    conflicts = payload.get("test_summary_conflicts")
    if not isinstance(conflicts, list):
        return None
    labels = [label for runner, label in RUNNER_LABELS.items() if runner in conflicts]
    if labels:
        return (
            f"The retained {' and '.join(labels)} output reports unsuccessful tests. "
            "The shell exited 0. Verify using the test runner's own exit status. "
            "Use output_tail_lines to shorten the output while keeping that status."
        )
    return None


def format_test_output_rows(report: dict) -> list[str]:
    lines = pytest_output_rows(report["pytest_output"]) if "pytest_output" in report else []
    for runner, evidence in report.get("test_output", {}).items():
        label = RUNNER_LABELS[runner]
        for stream, counts in evidence["streams"].items():
            fields = [f"{count:,} {outcome}" for outcome, count in counts.items() if count or outcome in {"total", "passed"}]
            lines.append(f"{label} summary in {stream} · " + " · ".join(fields))
        if evidence["shell_exit_conflict"]:
            lines.append(f"{label} reported unsuccessful tests with shell exit 0.")
    return lines
