import pytest

from wairu.sessions.test_output import annotate_shell_test_result, format_test_output_rows, observed_test_output
from wairu.sessions.tool_dispatch import format_tool_result_content
from wairu.sessions.tool_outcomes import shell_activity_details, successful_shell_feedback
from wairu.tui.tool_activity import tool_activity_label


CTEST = """\
50% tests passed, 1 tests failed out of 2

Total Test time (real) =   0.01 sec

The following tests FAILED:
          1 - move_rejected (Failed)
"""

TAP = """\
1..2
# tests 2
# suites 0
# pass 1
# fail 0
# cancelled 1
# skipped 0
# todo 0
# duration_ms 78.965728
"""


def shell(stdout, *, stderr="", exit_code=0, timed_out=False):
    return {"success": True, "result": {"returncode": exit_code, "stdout": stdout,
                                       "stderr": stderr, "timed_out": timed_out}}


@pytest.mark.parametrize("runner,output,label", [("ctest", CTEST, "CTest"), ("node_tap", TAP, "Node TAP")])
def test_records_native_summary_alongside_the_actual_shell_exit(runner, output, label):
    evidence = observed_test_output("run_command", shell("unrelated stdout", stderr=output.replace("\n", "\r\n")))
    verdict = evidence["test_output"][runner]
    assert verdict["streams"]["stderr"]["total"] == 2
    assert verdict["streams"]["stderr"]["passed"] == 1
    assert verdict["shell_exit_conflict"] is True
    assert f"{label} reported unsuccessful tests with shell exit 0." in format_test_output_rows(evidence)
    assert "move_rejected" not in str(evidence)

    failure = observed_test_output("run_command", shell(output, exit_code=7))
    assert failure["test_output"][runner]["shell_exit_conflict"] is False
    assert not observed_test_output("run_command", shell(output, timed_out=True))
    assert not observed_test_output("edit_file", shell(output))


@pytest.mark.parametrize("output", [
    "50% tests passed, 1 tests failed out of 2\n",
    CTEST.replace("out of 2", "out of 0"),
    CTEST + "second checker is still running\n",
    TAP.replace("# tests 2", "# tests 3"),
    TAP.removeprefix("1..2\n"),
    TAP + "unrelated output\n",
])
def test_incomplete_or_inconsistent_terminal_summaries_supply_no_counts(output):
    assert not observed_test_output("run_command", shell(output))


def test_passing_native_summary_supplies_counts_without_a_conflict():
    output = TAP.replace("# pass 1", "# pass 2").replace("# cancelled 1", "# cancelled 0")
    verdict = observed_test_output("run_command", shell(output))["test_output"]["node_tap"]
    assert verdict["streams"]["stdout"]["passed"] == 2
    assert verdict["shell_exit_conflict"] is False


@pytest.mark.parametrize("runner,output,label", [
    ("pytest", "=== 1 failed, 24 passed in 0.50s ===", "Pytest"),
    ("ctest", CTEST, "CTest"),
    ("node_tap", TAP, "Node TAP"),
])
def test_conflicting_shell_feedback_keeps_the_original_exit_and_marks_the_summary(runner, output, label):
    original = shell("build output", stderr=output)["result"]
    annotated = annotate_shell_test_result(original)
    assert annotated == {**original, "test_summary_conflicts": [runner]}
    execution = {"tool_name": "run_command", "success": True, "result": annotated}
    assert not successful_shell_feedback(execution)
    feedback = format_tool_result_content(execution)
    assert feedback.startswith(f"Exit code: 0\nThe retained {label} output reports unsuccessful tests.")
    assert "output_tail_lines" in feedback and feedback.endswith(output.rstrip())
    activity = shell_activity_details("run_command", execution)
    assert tool_activity_label("run_command", activity, "success") == "run_command · exit 0 · test output conflicts"

    failure = {**original, "returncode": 1}
    timeout = {**original, "timed_out": True}
    assert annotate_shell_test_result(failure) is failure
    assert annotate_shell_test_result(timeout) is timeout
    passing = shell("1 passed in 0.50s")["result"]
    assert annotate_shell_test_result(passing) is passing
