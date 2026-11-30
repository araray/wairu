"""Project chess grader failures into the verifier's tool response."""

_VERDICT_FIELDS = ("case", "renderer", "reason", "expected", "observed")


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
