"""Compare observable pytest outcomes within the same recorded repair lineage."""

from pathlib import Path
from uuid import UUID

from wairu.sessions.test_output import observed_test_output

REPAIR_PROGRESS_VERSION = 1
REGRESSION_FIELD = "repair_regression"
_MAX_CHANGED_PATHS = 8


def repair_progress_enabled(protocol):
    if protocol is not None and not isinstance(protocol, dict):
        raise ValueError("[wairu.protocol] must be a table.")
    value = (protocol or {}).get("repair_regression_feedback", True)
    if type(value) is not bool:
        raise ValueError("[wairu.protocol].repair_regression_feedback must be a boolean.")
    return value


def _pytest_counts(envelope):
    """Use an unambiguous completed pass/fail summary and the native exit."""
    from wairu.sessions.tool_outcomes import shell_exit_details

    shell = shell_exit_details("run_command", envelope)
    if not shell or shell["timed_out"] or shell["exit_code"] not in (0, 1):
        return None
    report = observed_test_output("run_command", envelope).get("pytest_output")
    if not report:
        return None
    streams = list(report["streams"].values())
    counts = streams[0]
    if not counts.keys() <= {"passed", "failed"} or any(row != counts for row in streams[1:]):
        return None
    passed, failed = counts.get("passed", 0), counts.get("failed", 0)
    if passed + failed == 0 or bool(failed) != bool(shell["exit_code"]):
        return None
    return {"passed": passed, "failed": failed}


def pytest_reference(turn_id, result_at, envelope):
    if counts := _pytest_counts(envelope):
        return {"turn_id": turn_id, "result_at": result_at, **counts}
    return None


def valid_pytest_reference(ref):
    if (not isinstance(ref, dict) or ref.keys() != {"turn_id", "result_at", "passed", "failed"}
            or not isinstance(turn_id := ref["turn_id"], str) or len(turn_id) != 32
            or type(ref["result_at"]) is not int or not 0 < ref["result_at"] < 2**63
            or any(type(ref[key]) is not int or not 0 <= ref[key] < 10**7 for key in ("passed", "failed"))
            or ref["passed"] + ref["failed"] == 0):
        return False
    try:
        return UUID(turn_id).hex == turn_id
    except ValueError:
        return False


def prefer_reference(current, candidate):
    """Retain the best comparable result, preferring a later equivalent check."""
    if not candidate:
        return current
    if current is None:
        return candidate
    if (current["passed"] + current["failed"] == candidate["passed"] + candidate["failed"]
            and current["failed"] >= candidate["failed"]):
        return candidate
    return current


def valid_repair_progress(policy):
    return (isinstance(policy, dict) and policy.keys() == {"version", "reference"}
            and type(policy["version"]) is int and policy["version"] == REPAIR_PROGRESS_VERSION
            and (policy["reference"] is None or valid_pytest_reference(policy["reference"])))


def _settled_checks(turn, step):
    from wairu.sessions.required_check import matches_turn_verifier_call

    for number, phase in sorted(turn.steps.items()):
        if number >= step:
            break
        if len(phase["calls"]) != 1:
            continue
        for call in phase["calls"]:
            if not matches_turn_verifier_call(turn, number, call):
                continue
            key = turn.call_key(number, call["id"])
            if "shell_completion" in (saved := turn.results.get(key, {})):
                yield turn.result_sequences[key], saved["result"]


def _changed_paths(turn, step, reference):
    from wairu.sessions.required_edits import native_edit_images, valid_edit_paths
    from wairu.sessions.session_redaction import redact_known_secrets

    floor = reference["result_at"] if reference["turn_id"] == turn.id else 0
    root = Path(turn.workspace)
    paths = {}
    for image, sequence, _ in native_edit_images(turn, through_step=step - 1):
        if sequence <= floor or image["before"] == image["after"]:
            continue
        path = Path(image["path"])
        if path.is_relative_to(root):
            relative = path.relative_to(root).as_posix()
            if valid_edit_paths([relative]) and all(
                redact_known_secrets(part) == part for part in Path(relative).parts
            ):
                paths[relative] = sequence
    return [{"path": path, "result_at": sequence}
            for path, sequence in sorted(paths.items(), key=lambda row: (-row[1], row[0]))[:_MAX_CHANGED_PATHS]]


def repair_regression(turn, step, call, payload):
    """Derive advisory evidence from the exact check and already settled edit effects."""
    from wairu.sessions.required_check import matches_turn_verifier_call

    if (not (policy := turn.opened.get("headless_repair_progress"))
            or len(turn.steps.get(step, {}).get("calls", ())) != 1 or not matches_turn_verifier_call(turn, step, call)):
        return None
    current = _pytest_counts({"success": True, "result": payload})
    if not current:
        return None
    total = current["passed"] + current["failed"]
    reference = policy["reference"]
    if reference and reference["passed"] + reference["failed"] != total:
        reference = None
    for sequence, saved in _settled_checks(turn, step):
        prior = pytest_reference(turn.id, sequence, saved)
        if prior and prior["passed"] + prior["failed"] == total:
            reference = prefer_reference(reference, prior)
    if not reference or current["failed"] <= reference["failed"]:
        return None
    return {"basis": "reported_pytest_counts", "reference": reference, "current": current,
            "edited_paths": _changed_paths(turn, step, reference)}


def latest_repair_regression(turn, step):
    """Keep a known regression in the repair instructions until another check settles."""
    latest = None
    for _, saved in _settled_checks(turn, step):
        latest = saved["result"].get(REGRESSION_FIELD)
    return latest


def regression_guidance(regression, *, tools_allowed):
    previous, current = regression["reference"], regression["current"]
    message = (
        f"The exact verifier reported {current['failed']} failed and {current['passed']} passed, "
        f"compared with {previous['failed']} failed and {previous['passed']} passed on an earlier check. "
        "These are observed totals. Report the current failing result."
    )
    if tools_allowed:
        focus = ("Inspect the verified edits listed in the feedback and the newly failing behavior."
                 if regression["edited_paths"] else "Inspect the current implementation and the failing behavior.")
        message += (f" {focus} Repair the regression with the smallest change that preserves the earlier passes, "
                    "then run the exact verifier again before broader changes.")
    return message
