import pytest

from wairu.cli.turn_watch import watch_completion_fields
from wairu.sessions.required_check import ShellTestPolicy, required_check_summary, settled_shell_verdict
from wairu.sessions.test_output import (
    annotate_shell_test_result, format_test_output_rows, observed_test_output, record_test_pipeline_exit,
    retain_test_observations, valid_captured_test_counts,
)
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

CARGO = "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s"
GO = "ok  \texample.org/project/lib\t(cached)\nFAIL\texample.org/project/cmd\t0.004s\nFAIL"
GO_JSON = "\n".join((
    '{"Action":"build-fail","ImportPath":"example.org/project/cmd"}',
    '{"Action":"fail","Package":"example.org/project/cmd","Elapsed":0,"FailedBuild":"example.org/project/cmd"}',
    '{"Action":"skip","Package":"example.org/project/empty","Elapsed":0}',
    '{"Action":"pass","Package":"example.org/project/lib","Test":"TestQuote","Elapsed":0}',
    '{"Action":"pass","Package":"example.org/project/lib","Elapsed":0.004}',
))
VITEST = """\
 Test Files  1 failed (1)
      Tests  1 failed | 1 passed (2)
   Start at  14:12:46
   Duration  128ms (import 38%, tests 30%, transform 16%, worker 15%, environment 1%)
"""
UNITTEST = "-" * 70 + "\nRan 1 test in 0.001s\n\nFAILED (failures=1)\n"


def shell(stdout, *, stderr="", exit_code=0, timed_out=False):
    return {"success": True, "result": {"returncode": exit_code, "stdout": stdout,
                                       "stderr": stderr, "timed_out": timed_out}}


@pytest.mark.parametrize("runner,output,label", [
    ("ctest", CTEST, "CTest"), ("node_tap", TAP, "Node TAP"), ("cargo", CARGO, "Cargo"),
    ("go_test", GO, "Go test"), ("vitest", VITEST, "Vitest"),
])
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
    CARGO.replace("FAILED", "ok"),
    CARGO + "\nother command is still running",
    GO.replace("0.004s", "partial"),
    GO.replace("project/lib", "project/cmd"),
    VITEST.replace("1 passed (2)", "1 passed (3)"),
    VITEST.replace("1 passed (2)", "1 failed (2)"),
    VITEST.rsplit("   Duration", 1)[0],
    VITEST + "another process is still running\n",
])
def test_incomplete_or_inconsistent_terminal_summaries_supply_no_counts(output):
    assert not observed_test_output("run_command", shell(output))


def test_passing_native_summary_supplies_counts_without_a_conflict():
    output = TAP.replace("# pass 1", "# pass 2").replace("# cancelled 1", "# cancelled 0")
    verdict = observed_test_output("run_command", shell(output))["test_output"]["node_tap"]
    assert verdict["streams"]["stdout"]["passed"] == 2
    assert verdict["shell_exit_conflict"] is False


@pytest.mark.parametrize(("summary", "total", "field", "count", "conflict"), [
    ("Ran 1 test in 0.001s\n\nFAILED (failures=1)", 1, "failed", 1, True),
    ("Ran 1 test in 0.001s\n\nFAILED (failures=2)", 1, "failed", 2, True),
    ("Ran 0 tests in 0.001s\n\nFAILED (errors=1)", 0, "error", 1, True),
    ("Ran 1 test in 0.001s\n\nFAILED (unexpected successes=1)", 1, "unexpected_success", 1, True),
    ("Ran 2 tests in 0.001s\n\nOK (skipped=1, expected failures=1)", 2, "expected_failure", 1, False),
    ("Ran 0 tests in 0.001s\n\nOK", 0, "failed", 0, False),
])
def test_unittest_retains_outcomes_without_inferring_passed_counts(summary, total, field, count, conflict):
    output = "-" * 70 + "\n" + summary
    result = shell("", stderr=output.replace("\n", "\r\n"))
    evidence = observed_test_output("run_command", result)
    verdict = evidence["test_output"]["unittest"]
    counts = verdict["streams"]["stderr"]
    assert counts["total"] == total and counts[field] == count
    assert "passed" not in counts
    assert verdict["shell_exit_conflict"] is conflict
    assert not observed_test_output("run_command", result, test_policy=ShellTestPolicy.VITEST)


@pytest.mark.parametrize("output", [
    "Ran 1 test in 0.001s\n\nFAILED (failures=1)",
    UNITTEST.replace("FAILED", "OK"),
    UNITTEST.replace("failures=1", "failures=1, failures=1"),
    UNITTEST.replace("failures=1", "failures=0"),
    UNITTEST.replace("failures=1", "missing=1"),
    UNITTEST + "another process is still running\n",
])
def test_unittest_requires_a_complete_consistent_terminal_summary(output):
    assert not observed_test_output("run_command", shell(output))


def test_unittest_tail_retains_counts_and_suggests_an_exact_direct_retry():
    payload = shell("FAILED (failures=1)")["result"]
    captured = retain_test_observations(payload, {"stdout": UNITTEST}, test_policy=ShellTestPolicy.UNITTEST)
    counts = captured["captured_test_counts"]
    assert valid_captured_test_counts(counts)
    assert not valid_captured_test_counts(counts, test_policy=ShellTestPolicy.VITEST)
    assert not valid_captured_test_counts({"unittest": {"stdout": {"failed": 1}}})
    result = annotate_shell_test_result(
        captured, arguments={"command": "python3 -B -m unittest fixture_unittest 2>&1 | tail -4"},
    )
    assert result["test_summary_conflicts"] == ["unittest"]
    assert result["test_retry_arguments"] == {
        "command": "python3 -B -m unittest fixture_unittest", "output_tail_lines": 4,
    }


@pytest.mark.parametrize(("files", "tests", "errors", "conflict"), [
    ("1 failed (1)", "no tests", "", True),
    ("1 passed (1)", "1 passed (1)", "     Errors  1 error\n", True),
    ("1 passed (1)", "1 passed | 1 skipped | 1 todo (3)", "", False),
])
def test_vitest_keeps_file_and_test_counts_separate(files, tests, errors, conflict):
    output = f" Test Files  {files}\n      Tests  {tests}\n{errors}   Start at  12:00:01\n   Duration  0.5s"
    result = shell("tail", exit_code=0)
    result["result"] = retain_test_observations(
        result["result"], {"stderr": output}, test_policy=ShellTestPolicy.VITEST,
    )
    summaries = result["result"]["captured_test_counts"]
    assert valid_captured_test_counts(summaries)
    assert not valid_captured_test_counts(summaries, test_policy=ShellTestPolicy.GO_CARGO)
    verdict = observed_test_output("run_command", result)["test_output"]["vitest"]
    counts = verdict["streams"]["stderr"]
    assert counts["total"] == (0 if tests == "no tests" else 3 if "skipped" in tests else 1)
    assert counts["file_failed"] == int(files.startswith("1 failed"))
    assert counts["error"] == int(bool(errors))
    assert verdict["shell_exit_conflict"] is conflict
    assert not observed_test_output("run_command", result, test_policy=ShellTestPolicy.GO_CARGO)


@pytest.mark.parametrize(("runner", "output"), [("cargo", CARGO), ("go_test", GO)])
def test_new_runners_survive_a_clipped_preview_and_can_be_excluded_on_replay(runner, output):
    preview = shell("shortened output")["result"]
    payload = retain_test_observations(preview, {"stdout": output}, test_policy=ShellTestPolicy.GO_CARGO)
    assert payload["captured_test_counts"][runner]["stdout"]["failed"] == 1
    assert valid_captured_test_counts(payload["captured_test_counts"])
    assert not valid_captured_test_counts(payload["captured_test_counts"], test_policy=ShellTestPolicy.STANDARD)
    result = {"success": True, "result": payload}
    assert observed_test_output("run_command", result)["test_output"][runner]["shell_exit_conflict"]
    assert not observed_test_output("run_command", result, test_policy=ShellTestPolicy.STANDARD)
    assert annotate_shell_test_result(payload, test_policy=ShellTestPolicy.STANDARD) is payload


@pytest.mark.parametrize("clipped", [False, True])
def test_go_json_capture_preserves_package_failures_and_shell_exit(clipped):
    raw = GO_JSON.splitlines()[-1] if clipped else GO_JSON
    result = shell(raw)
    assert observed_test_output("run_command", result) == {}
    payload = retain_test_observations(
        result["result"], {"stdout": GO_JSON} if clipped else {}, test_policy=ShellTestPolicy.GO_CARGO,
    )
    counts = {"total": 3, "passed": 1, "failed": 1, "skipped": 1}
    assert payload["captured_test_counts"] == {"go_test": {"stdout": counts}}
    assert valid_captured_test_counts(payload["captured_test_counts"])
    annotated = annotate_shell_test_result(payload, arguments={"command": "go test -json ./... | tail -n 8"})
    assert annotated["returncode"] == 0 and annotated["test_summary_conflicts"] == ["go_test"]
    assert annotated["test_retry_arguments"] == {"command": "go test -json ./...", "output_tail_lines": 8}


def test_test_pipeline_without_pipefail_keeps_shell_exit_but_cannot_pass_verification():
    arguments = {"command": "go test -json ./... | tail -n 1", "timeout": 90}
    result = {**shell(GO_JSON.splitlines()[-1]), "tool_name": "run_command"}
    payload = record_test_pipeline_exit(result["result"], arguments, pipefail=False)
    execution = {**result, "result": payload}
    report = settled_shell_verdict(execution, test_policy=ShellTestPolicy.GO_CARGO)
    assert report == {"status": "unconfirmed", "exit_code": 0, "timed_out": False, "test_pipeline_runner": "go_test"}
    assert not successful_shell_feedback(execution)
    assert required_check_summary(report) == "unconfirmed (Go test exit unavailable, shell exit 0)"
    assert watch_completion_fields({"required_check": report})["completion"]["required_check"] == {
        "status": "unconfirmed", "exit_code": 0, "test_pipeline_runner": "go_test",
    }
    assert payload["test_retry_arguments"] == {"command": "go test -json ./...", "output_tail_lines": 1, "timeout": 90}
    feedback = format_tool_result_content(execution)
    assert feedback.startswith("Exit code: 0\nThe shell pipeline exited 0 without confirming the Go test exit.")
    assert '"command": "go test -json ./..."' in feedback
    activity = shell_activity_details("run_command", execution)
    assert tool_activity_label("run_command", activity, "success") == "run_command · exit 0 · test runner exit unconfirmed"

    conflict = {**execution, "result": retain_test_observations(
        payload, {"stdout": GO_JSON}, test_policy=ShellTestPolicy.GO_CARGO,
    )}
    assert settled_shell_verdict(conflict, test_policy=ShellTestPolicy.GO_CARGO)["status"] == "inconsistent"
    assert record_test_pipeline_exit(result["result"], arguments, pipefail=True) is result["result"]
    assert settled_shell_verdict(result)["status"] == "passed"


def test_test_pipeline_without_a_bounded_retry_still_marks_the_unconfirmed_exit():
    result = shell("")["result"]
    command = {"command": "go test ./... | tail -n 0"}
    assert record_test_pipeline_exit(result, command, pipefail=False) == {**result, "test_pipeline_runner": "go_test"}
    for other in ("go test ./...", "printf ok | tail -n 1"):
        assert record_test_pipeline_exit(result, {"command": other}, pipefail=False) is result


@pytest.mark.parametrize(("command", "runner"), [
    ("npm test --silent 2>&1 | tee 'report with spaces.log' | tail -n 1", "package_test"),
    ("cd frontend && pnpm run test | tee report.log", "package_test"),
    ("yarn test | head -n 1", "package_test"),
    ("python -m unittest 2>&1 | tee report.log | tail -n 1", "unittest"),
    ("npm test || true", None),
    ("npm install | tee report.log", None),
    ("pytest 'literal|argument'", None),
    ("pytest | tail; printf done", None),
])
def test_only_a_literal_pipeline_marks_the_upstream_test_exit_unconfirmed(command, runner):
    result = shell("")["result"]
    observed = record_test_pipeline_exit(result, {"command": command}, pipefail=False)
    assert observed == ({**result, "test_pipeline_runner": runner} if runner else result)
    assert record_test_pipeline_exit(result, {"command": command}, pipefail=True) == result


@pytest.mark.parametrize("text", [
    '{"Action":"fail","Package":"example.org/project","Test":"TestQuote","Elapsed":0.001}',
    '{"Action":"fail","Package":"example.org/project","Elapsed":true}',
    '{"Action":"fail","Package":"example.org/project","Elapsed":-1}',
    '{"Action":"fail","Package":"example.org/project"}',
    GO_JSON + "\nThe next verifier has started.",
    GO_JSON + "\n" + GO_JSON.splitlines()[-1],
])
def test_go_json_capture_excludes_nonterminal_or_ambiguous_results(text):
    payload = shell(text)["result"]
    assert retain_test_observations(payload, {}, test_policy=ShellTestPolicy.GO_CARGO) is payload


@pytest.mark.parametrize("runner,output,label", [
    ("pytest", "=== 1 failed, 24 passed in 0.50s ===", "Pytest"),
    ("ctest", CTEST, "CTest"),
    ("node_tap", TAP, "Node TAP"),
    ("cargo", CARGO, "Cargo"),
    ("go_test", GO, "Go test"),
    ("vitest", VITEST, "Vitest"),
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


@pytest.mark.parametrize("command,output,expected,lines", [
    ("python -m pytest -q 2>&1 | tail -n 8", "1 failed in 0.50s", "python -m pytest -q", 8),
    ("cd 'project tests' && .venv/bin/python3.11 -m pytest -q | tail -3", "1 failed in 0.50s",
     "cd 'project tests' && .venv/bin/python3.11 -m pytest -q", 3),
    ("python -B -I -m pytest -q | tail -3", "1 failed in 0.50s", "python -B -I -m pytest -q", 3),
    ("ctest --output-on-failure | tail", CTEST, "ctest --output-on-failure", 10),
    ("node --test --test-reporter=tap | tail -n 11", TAP, "node --test --test-reporter=tap", 11),
    ("cargo test --offline 2>&1 | tail -3", CARGO, "cargo test --offline", 3),
    ("go test ./... | tail -8", GO, "go test ./...", 8),
    ("./node_modules/.bin/vitest run | tail -8", VITEST, "./node_modules/.bin/vitest run", 8),
])
def test_test_retry_uses_the_runner_and_native_output_limit(command, output, expected, lines):
    arguments = {"command": command, "timeout": 30}
    payload = annotate_shell_test_result(shell(output)["result"], arguments=arguments)
    assert payload["test_retry_arguments"] == {"command": expected, "timeout": 30, "output_tail_lines": lines}
    result = {"tool_name": "run_command", "success": True, "result": payload}
    assert 'Use this exact run_command input' in format_tool_result_content(result)
    shorter = annotate_shell_test_result(shell(output)["result"], arguments={**arguments, "output_tail_lines": 2})
    assert shorter["test_retry_arguments"]["output_tail_lines"] == 2


@pytest.mark.parametrize("command", [
    "pytest -q && echo done | tail -n 8",
    "cd $PROJECT && pytest | tail -n 8",
    "python -m pytest $(which fixture) | tail -n 8",
    "python other.py -m pytest | tail -n 8",
    "pytest | tail -n 8; echo done",
    "pytest | tail -n 3000",
    "pytest | tail -n 0",
    "ctest | tail -n 8",
    "cat test.log | tail -n 8",
])
def test_ambiguous_or_mismatched_pipelines_keep_only_the_conflict(command):
    payload = annotate_shell_test_result(shell("1 failed in 0.50s")["result"], arguments={"command": command})
    assert payload["test_summary_conflicts"] == ["pytest"] and "test_retry_arguments" not in payload
