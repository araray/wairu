import pytest

from benchmarks.chess_observations import (
    _explicit_captures,
    _link_capture_accounting,
    _verification_invocation,
    report_activity,
)
from benchmarks.chess_verifier_feedback import perft_checkpoint_feedback, project_test_feedback
from wairu.cli.headless_jsonl import CodingFrames
from wairu.sessions.pytest_output import PYTEST_FAILURE_DETAILS, pytest_summary_counts, valid_pytest_failure_details
from wairu.sessions.test_output import retain_test_observations


def test_engine_checkpoint_describes_missing_declaration_and_reproducible_failure():
    missing = perft_checkpoint_feedback({"status": "missing_command", "cases": []}, expected=10)
    assert missing == {
        "stage": "engine", "status": "missing_command", "expected": 10, "passed": 0, "failed": [],
        "required_declaration": {"path": "perft-command.json", "argv_placeholders": ["{fen}", "{depth}"],
                                 "stdout": "one decimal node count"},
    }
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    case = {"case": "castling_and_checks", "state": "counted", "fen": fen, "depth": 3,
            "observed": 97766, "expected": 97862}
    report = {"status": "failed", "cases": [{"passed": True}, {**case, "passed": False, "elapsed_s": 0.1}]}
    assert perft_checkpoint_feedback(report, expected=2) == {
        "stage": "engine", "status": "failed", "expected": 2, "passed": 1, "failed": [case],
    }


def test_project_test_feedback_reports_rerunnable_nodes_without_raw_output():
    output = """+FAILED tests/test_earlier_output.py::test_example
=========================== short test summary info ============================
FAILED tests/test_game.py::test_draw[custom endpoint] - KeyError: private value
FAILED tests/test_game.py::test_draw[other variant] - ValueError: private value
FAILED tests/test_game.py::test_draw[inert-target] - AssertionError: private value
FAILED tests/test_game.py::test_draw[legal-target] - ValueError: private value
FAILED tests/test_engine.py::TestClock::test_capture - AssertionError: private value
ERROR tests/test_import.py - ImportError: private path
FAILED /elsewhere/test_private.py::test_secret - AssertionError: private value
==================== 21 passed, 5 failed, 2 errors in 0.52s =====================
"""
    assert project_test_feedback(output, 1) == {
        "status": "failed", "exit_code": 1,
        "counts": {"passed": 21, "failed": 5, "error": 2},
        "failures": [
            {"test": "tests/test_game.py::test_draw", "state": "failed", "exception": "KeyError"},
            {"test": "tests/test_game.py::test_draw[inert-target]", "state": "failed", "exception": "AssertionError"},
            {"test": "tests/test_game.py::test_draw[legal-target]", "state": "failed", "exception": "ValueError"},
            {"test": "tests/test_engine.py::TestClock::test_capture", "state": "failed", "exception": "AssertionError"},
            {"test": "tests/test_import.py", "state": "error", "exception": "ImportError"},
        ],
    }
    preview = {"stdout": output.splitlines()[-1], "stderr": "", "returncode": 1, "timed_out": False}
    retained = retain_test_observations(preview, {"stdout": output}, capture_pytest_failures=True)
    details = retained[PYTEST_FAILURE_DETAILS]
    assert valid_pytest_failure_details(details)
    assert details == {"failures": project_test_feedback(output, 1)["failures"], "missing_imports": []}
    assert retained["stdout"] == preview["stdout"]
    assert PYTEST_FAILURE_DETAILS not in retain_test_observations(preview, {"stdout": output})
    assert not valid_pytest_failure_details({**details, "missing_imports": ["../private"]})
    assert not valid_pytest_failure_details({**details, "failures": [{"state": "error", "test": "/home/test.py"}]})


def test_project_test_feedback_preserves_pass_and_timeout_states():
    assert project_test_feedback("23 passed, 1 warning in 1.27s\n", 0) == {
        "status": "passed", "exit_code": 0, "counts": {"passed": 23},
    }
    assert project_test_feedback("partial output", None) == {"status": "timed_out"}


def test_pytest_failure_counts_remain_visible_when_the_shell_pipeline_returns_zero():
    output = "hidden diagnostic\n\x1b[31m= 9 failed, 18 passed, 1 warning in 0.72s =\x1b[0m\n"
    counts = {"failed": 9, "passed": 18}
    assert project_test_feedback(output, 0) == {
        "status": "inconsistent", "exit_code": 0, "shell_exit_conflict": True, "counts": counts,
    }
    assert not pytest_summary_counts("9 failed, 18 passed in an unrelated job in 0.72s\n")
    assert not pytest_summary_counts("9 failed, 18 passed in 0.72s\nstill running\n")
    frames = []

    def emit(kind, **fields):
        frames.append((kind, fields))

    projector = CodingFrames(emit)
    projector.receipt("tool.result", {"step": 3, "executed": True, "result": {
        "tool_name": "run_command", "call_id": "pytest", "success": True,
        "result": {"returncode": 0, "stdout": output, "stderr": "", "timed_out": False},
    }}, 19, replayed=True)
    [(kind, frame)] = frames
    assert kind == "tool.settled" and frame["ok"] and frame["exit_code"] == 0 and frame["replayed"]
    assert frame["pytest_output"] == {"streams": {"stdout": counts}, "shell_exit_conflict": True}
    assert "hidden diagnostic" not in str(frame)


def test_verification_observer_distinguishes_exact_calls_from_recorded_shell_wrappers():
    verifier = "python3 -B /gate/check.py"
    for command, relation in (
        (verifier, "exact_command"),
        (verifier + '; echo "exit=$?"', "shell_suffix"),
        (verifier + " 2>&1 | tail -30", "shell_suffix"),
        (verifier + "2>&1|tail", None),
        (verifier + ".bak | tail", None),
        ("cat /gate/check.py", None),
    ):
        assert _verification_invocation(verifier, {"name": "run_command", "arguments": {"command": command}}) == relation


def test_chess_observer_retains_readiness_cursor_and_checkpoint_deadline():
    frames = []
    projector = CodingFrames(lambda kind, **fields: frames.append({"type": kind, **fields}))
    projector.receipt(
        "check.checkpoint", {"step": 3, "after_rounds": 5, "ready_result_sequence": 18, "independent": True},
        19, replayed=True,
    )
    assert report_activity(frames)["verification_steps"] == [{
        "kind": "check.checkpoint", "step": 3, "after_rounds": 5, "ready_result_sequence": 18,
        "sequence": 19, "request_sequences": [], "calls": [], "independent": True,
    }]


def test_chess_observer_supports_older_timelines_without_the_finish_result_link():
    frames = []
    projector = CodingFrames(lambda kind, **fields: frames.append({"type": kind, **fields}))
    projector.receipt("check.finish", {"step": 4, "result_sequence": 20}, 21, replayed=True)
    [verification] = report_activity(frames)["verification_steps"]
    assert verification["result_sequence"] == 20

    del frames[0]["result_sequence"]
    [historic] = report_activity(frames)["verification_steps"]
    assert historic == {key: value for key, value in verification.items() if key != "result_sequence"}


def test_summary_warning_exposes_counts_without_file_names():
    frames = []
    projector = CodingFrames(lambda kind, **fields: frames.append({"type": kind, **fields}))
    projector.receipt("attempt.started", {"step": 4, "check_summary_inputs": [
        {"path": "private.py", "result_sequence": 7, "state": "before"},
        {"path": "changed.py", "result_sequence": 8, "state": "diverged"},
        {"path": "unchanged.py", "result_sequence": 9, "state": "after"},
    ]}, 22, replayed=True)
    [frame] = frames
    assert frame["type"] == "model.started" and frame["unconfirmed_edit_count"] == 2
    assert frame["replayed"] and ".py" not in str(frame)


def test_chess_observer_links_verifier_repair_to_the_prior_result():
    frames = []
    projector = CodingFrames(lambda kind, **fields: frames.append({"type": kind, **fields}))
    projector.receipt("check.repair_needed", {"step": 4, "result_sequence": 20, "inputs": [
        {"path": "private.py", "result_sequence": 7, "state": "diverged"},
    ]}, 21, replayed=True)
    [verification] = report_activity(frames)["verification_steps"]
    assert verification == {
        "kind": "check.repair_needed", "step": 4, "result_sequence": 20, "unconfirmed_edit_count": 1,
        "sequence": 21, "request_sequences": [], "calls": [],
    }
    assert "private.py" not in str(frames)


def test_chess_observer_selects_only_distinct_capture_paths_inside_the_trial(tmp_path):
    root = tmp_path / "trial"
    first = root / "interrupted" / "trace.jsonl"
    successor = root / "resumed" / "native" / "trace.jsonl"
    for trace in (first, successor):
        trace.parent.mkdir(parents=True)
        trace.touch()
    assert _explicit_captures(root, [first.relative_to(root), successor]) == [
        ("interrupted/trace.jsonl", first.parent, first),
        ("resumed/native/trace.jsonl", successor.parent.parent, successor),
    ]
    outside = tmp_path / "outside.jsonl"
    outside.touch()
    alias = root / "alias.jsonl"
    alias.symlink_to(outside)
    for invalid in ([first, first.relative_to(root)], [alias], [outside], ["../outside.jsonl"]):
        with pytest.raises(ValueError, match="distinct native capture paths"):
            _explicit_captures(root, invalid)


def test_chess_observer_joins_accounting_before_and_after_resume_to_original_request():
    request = {"start": {"step": 2}}
    requests = {11: request}
    interrupted, resumed = {"capture": "first"}, {"capture": "resumed"}
    dispatch = {"journal_seq": 11, "step": 2, "lookups": 3, "http_status": {"404": 3}}
    recovery = {"journal_seq": 11, "step": 2, "lookups": 1, "http_status": {"200": 1}}

    _link_capture_accounting(requests, interrupted, {
        "accounting": [dispatch], "counts": {"attempt.accounting_pending": 1},
    })
    _link_capture_accounting(requests, resumed, {"accounting": [recovery, {**recovery, "step": 3}]})

    assert request["accounting_lookups"] == [{"capture": "first", **dispatch}, {"capture": "resumed", **recovery}]
    assert interrupted["accounting_lookups"] == {"handoffs": 1, "linked": 3, "unlinked": 0}
    assert resumed["accounting_lookups"] == {"handoffs": 0, "linked": 1, "unlinked": 1}


def test_pytest_case_capture_requires_the_complete_unambiguous_failure_summary(monkeypatch):
    from wairu.sessions.pytest_output import captured_pytest_failed_cases

    def report(*rows, failed=2):
        return "\n".join(("=== short test summary info ===", *rows, f"{failed} failed, 8 passed in 1.20s"))

    external = "../grade.work/contract.py::test_clock[reset]"
    local = "tests/test_game.py::Class::test_advance"
    rows = (f"FAILED {external} - AssertionError: first", f"FAILED {local} - ValueError: second")
    assert captured_pytest_failed_cases({"stdout": report(*rows)}) == [external, local]
    assert captured_pytest_failed_cases({"stdout": report(*rows), "stderr": report(*rows[::-1])}) == [external, local]
    assert captured_pytest_failed_cases({"stdout": report(rows[0], rows[0])}) is None
    assert captured_pytest_failed_cases({"stdout": report(rows[0])}) is None
    assert captured_pytest_failed_cases({"stdout": report(*rows), "stderr": report(rows[0], failed=1)}) is None
    assert captured_pytest_failed_cases({"stdout": report(rows[0], "FAILED tests/check.py::test_a[spaces here]")}) is None
    monkeypatch.setenv("TEST_API_KEY", "fixture_secret_value")
    assert captured_pytest_failed_cases({"stdout": report("FAILED tests/check.py::test_a[fixture_secret_value]",
                                                          failed=1)}) is None


def test_repair_detects_changed_failure_id_even_when_counts_are_equal():
    from types import SimpleNamespace

    from wairu.sessions.repair_progress import repair_regression, valid_repair_progress

    old = "tests/game.py::test_earlier"
    new = "tests/game.py::test_new"
    call = {"name": "run_command", "id": "verify", "arguments": {"command": "pytest -q"}}
    reference = {"turn_id": "a" * 32, "result_at": 19, "passed": 3, "failed": 1, "failed_cases": [old]}
    policy = {"version": 2, "reference": reference}
    turn = SimpleNamespace(opened={"required_check": "pytest -q", "headless_repair_progress": policy},
                           steps={2: {"calls": [call]}}, workspace="/workspace", id="b" * 32,
                           results={}, result_sequences={})
    payload = {"stdout": "1 failed, 3 passed in 1.01s", "stderr": "", "returncode": 1,
               "timed_out": False, "pytest_failed_cases": [new]}
    assert valid_repair_progress(policy)
    regression = repair_regression(turn, 2, call, payload)
    assert regression["basis"] == "reported_pytest_cases"
    assert regression["case_changes"] == {"newly_reported": [new], "no_longer_reported": [old]}
    payload["pytest_failed_cases"] = [old]
    assert repair_regression(turn, 2, call, payload) is None
    payload["pytest_failed_cases"] = [new]
    policy["version"] = 1
    policy["reference"] = {key: value for key, value in reference.items() if key != "failed_cases"}
    assert valid_repair_progress(policy)
    assert repair_regression(turn, 2, call, payload) is None


def test_sealed_repair_prefers_the_earlier_exact_check_named_in_its_regression():
    from wairu.sessions.repair_progress import sealed_pytest_reference

    turn_id = "a" * 32
    earlier = {"turn_id": turn_id, "result_at": 19, "passed": 3, "failed": 1,
               "failed_cases": ["tests/game.py::test_existing"]}
    result = {"success": True, "result": {
        "stdout": "2 failed, 2 passed in 1.01s", "stderr": "", "returncode": 1, "timed_out": False,
        "repair_regression": {"reference": earlier},
    }}
    assert sealed_pytest_reference(turn_id, 38, result, policy_version=3) == earlier
    assert sealed_pytest_reference(turn_id, 38, result, policy_version=2)["result_at"] == 38


def test_recorded_verifier_timeout_can_parent_repair_only_after_native_completion():
    from wairu.sessions.headless_repair import _failed_verifier

    check = {"status": "timed_out", "result_sequence": 7, "exit_code": -1}
    envelope = {"tool_name": "run_command", "success": True,
                "result": {"status": "timed_out", "returncode": -1, "timed_out": True}}
    receipt = {"executed": True, "result": envelope, "shell_completion": 6}
    assert _failed_verifier(check, 7, receipt) == envelope
    with pytest.raises(ValueError, match="settled shell result"):
        _failed_verifier(check, 7, {"executed": True, "result": envelope})
    with pytest.raises(ValueError, match="settled shell result"):
        _failed_verifier({**check, "status": "failed"}, 7, receipt)
    with pytest.raises(ValueError, match="verifier failure or timeout"):
        _failed_verifier({**check, "status": "unconfirmed"}, 7, receipt)


def test_repair_count_reference_requires_comparable_completed_pytest_verdicts():
    from wairu.sessions.repair_progress import prefer_reference, pytest_reference

    def score(report, exit_code=1, stderr=""):
        return pytest_reference("a" * 32, 19, {"success": True, "result": {
            "stdout": report, "stderr": stderr, "returncode": exit_code, "timed_out": False,
        }})

    improved = score("1 failed, 52 passed in 1.01s")
    worse = score("21 failed, 32 passed in 1.23s")
    assert improved["failed"] == 1 and improved["passed"] == 52
    assert prefer_reference(worse, improved) == improved
    assert prefer_reference(improved, score("2 failed, 4 passed in 1.20s")) == improved
    assert score("1 failed, 52 passed in 1.01s", exit_code=0) is None
    assert score("2 errors in 0.03s", exit_code=2) is None
    assert score("1 failed, 52 passed in 1.01s", stderr="2 failed, 51 passed in 0.90s") is None
