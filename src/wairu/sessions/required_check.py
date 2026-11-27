"""Derive a verification outcome from the recorded local shell exit."""

from wairu.sessions.journal import contract_digest

EXIT_REQUIRED_CHECK_FAILED = 9
REQUIRED_CHECK_TURN_VERSION = 27
INTERACTIVE_REQUIRED_CHECK_TURN_VERSION = 28


def valid_check_command(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\0" not in value and len(value) <= 8192


def required_check_failed(report: dict | None) -> bool:
    return report is not None and report["status"] != "passed"


def required_check_summary(report: dict) -> str:
    state = report["status"].replace("_", " ")
    if "exit_code" in report:
        state += f" (exit {report['exit_code']})"
    return state


def required_check_report(turn, *, pending: bool = False) -> dict | None:
    from wairu.sessions.tool_outcomes import shell_exit_details

    command = turn.opened.get("required_check")
    if command is None:
        return None
    report = {"command_sha256": contract_digest({"command": command}), "status": "pending" if pending else "missing"}
    if pending:
        return report
    latest = next((
        (step, call) for step in sorted(turn.steps, reverse=True) for call in reversed(turn.steps[step]["calls"])
        if call["name"] == "run_command" and call["arguments"].get("command") == command
    ), None)
    if latest is None:
        return report
    step, call = latest
    key = turn.call_key(step, call["id"])
    report.update(step=step, status="unconfirmed")
    if turn.approvals.get(key, {}).get("approved") is False:
        return {**report, "status": "denied"}
    saved = turn.results.get(key, {})
    if "shell_completion" not in saved:
        return report

    sequence = turn.result_sequences[key]
    outcome = shell_exit_details("run_command", saved["result"])
    report.update(result_sequence=sequence, **outcome)
    if outcome.get("timed_out") is True:
        report["status"] = "timed_out"
    elif "exit_code" in outcome and outcome["exit_code"] != 0:
        report["status"] = "failed"
    elif outcome.get("exit_code") == 0:
        report["status"] = "superseded" if any(seq > sequence for seq in turn.effect_sequences.values()) else "passed"
    return report
