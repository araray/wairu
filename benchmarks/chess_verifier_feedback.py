"""Project chess grader failures into the verifier's tool response."""

import re

_VERDICT_FIELDS = ("case", "renderer", "reason", "expected", "observed")
_PYTEST_NODE = re.compile(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.py(?:::[A-Za-z0-9_]+)*\Z")
_PYTEST_COUNTS = re.compile(r"([0-9]{1,7}) (passed|failed|errors?|skipped)\b")
_PYTEST_TOTAL = re.compile(r"^[= ]*([0-9].*) in [0-9]+(?:\.[0-9]+)?s[ =]*$")
_PYTEST_EXCEPTIONS = (
    "AssertionError", "AttributeError", "ImportError", "KeyError", "ModuleNotFoundError",
    "RuntimeError", "SyntaxError", "TypeError", "ValueError",
)
_PYTEST_ROW_LIMIT = 8
_PYTEST_TAIL_LIMIT = 64 * 1024


def failed_cases(cases, *, diagnostics):
    """Keep the checks identical when comparing reason-only and detailed feedback."""
    return [_failure(case, diagnostics) for case in cases if case.get("passed") is False]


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
    failures = {}
    summary = False
    lines = output[-_PYTEST_TAIL_LIMIT:].rstrip().splitlines()
    if lines and (total := _PYTEST_TOTAL.fullmatch(lines[-1])):
        if counts := {("error" if label == "errors" else label): int(number)
                      for number, label in _PYTEST_COUNTS.findall(total[1])}:
            result["counts"] = counts
    for line in lines:
        if line.startswith("=") and " short test summary info " in line:
            summary = True
            continue
        if summary and line.startswith("="):
            break
        if not summary:
            continue
        state, _, detail = line.partition(" ")
        if state not in ("FAILED", "ERROR"):
            continue
        node, _, message = detail.partition(" - ")
        node = node.partition("[")[0]
        if len(node) > 200 or not _PYTEST_NODE.fullmatch(node):
            continue
        failure = {"test": node, "state": state.lower()}
        reason = message.partition(":")[0]
        if reason in _PYTEST_EXCEPTIONS:
            failure["exception"] = reason
        if len(failures) < _PYTEST_ROW_LIMIT:
            failures.setdefault(node, failure)
    if failures:
        result["failures"] = list(failures.values())
    return result
