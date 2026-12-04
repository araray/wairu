"""Project chess grader failures into the verifier's tool response."""

from wairu.sessions.pytest_output import pytest_failure_rows, pytest_shell_exit_conflict, pytest_summary_counts

_VERDICT_FIELDS = ("case", "renderer", "reason", "expected", "observed")


def failed_cases(cases, *, diagnostics):
    """Keep the checks identical when comparing reason-only and detailed feedback."""
    return [_failure(case, diagnostics) for case in cases if case.get("passed") is False]


def perft_checkpoint_feedback(report: dict, *, expected: int) -> dict:
    """Report the engine gate with positions that can be reproduced by its public CLI."""
    status = report["status"]
    cases = report["cases"]
    outcome = {
        "stage": "engine", "status": status, "expected": expected,
        "passed": sum(case.get("passed") is True for case in cases),
        "failed": [
            {key: case[key] for key in ("case", "state", "fen", "depth", "expected", "observed", "exit_code")
             if key in case}
            for case in cases if case.get("passed") is False
        ],
    }
    if status in ("missing_command", "invalid_command"):
        outcome["required_declaration"] = {
            "path": "perft-command.json",
            "argv_placeholders": ["{fen}", "{depth}"],
            "stdout": "one decimal node count",
        }
    return outcome


def _failure(case, diagnostics):
    verdict = {field: case[field] for field in _VERDICT_FIELDS if field in case}
    if not diagnostics:
        return verdict
    if "observations" in case:
        verdict["observations"] = case["observations"]
    if "reproduction" in case:
        reproduction = case["reproduction"]
        requests = reproduction["requests"]
        replay = []
        for request in requests:
            step = {field: request[field] for field in ("method", "path", "body", "http_status") if field in request}
            if game := request.get("observed", {}).get("game"):
                step["created_game"] = game
            replay.append(step)
        verdict["reproduction"] = {"requests": replay}
        if requests and "observed" in requests[-1]:
            verdict["reproduction"]["observed"] = requests[-1]["observed"]
        if "expected" in reproduction:
            verdict["reproduction"]["expected"] = reproduction["expected"]
    return verdict


def project_test_feedback(output: str, exit_code: int | None) -> dict:
    """Retain rerunnable test IDs and standard error kinds from pytest's short summary."""
    if exit_code is None:
        return {"status": "timed_out"}
    result = {"status": "passed" if exit_code == 0 else "failed", "exit_code": exit_code}
    if counts := pytest_summary_counts(output):
        result["counts"] = counts
        if pytest_shell_exit_conflict(counts, exit_code):
            result.update(status="inconsistent", shell_exit_conflict=True)
    if failures := pytest_failure_rows(output):
        result["failures"] = failures
    return result
