from benchmarks.chess_verifier_feedback import project_test_feedback


def test_project_test_feedback_reports_rerunnable_nodes_without_raw_output():
    output = """+FAILED tests/test_earlier_output.py::test_example
=========================== short test summary info ============================
FAILED tests/test_game.py::test_draw[custom endpoint] - KeyError: private value
FAILED tests/test_game.py::test_draw[other variant] - ValueError: private value
FAILED tests/test_engine.py::TestClock::test_capture - AssertionError: private value
ERROR tests/test_import.py - ImportError: private path
FAILED /elsewhere/test_private.py::test_secret - AssertionError: private value
==================== 21 passed, 3 failed, 2 errors in 0.52s =====================
"""
    assert project_test_feedback(output, 1) == {
        "status": "failed", "exit_code": 1,
        "counts": {"passed": 21, "failed": 3, "error": 2},
        "failures": [
            {"test": "tests/test_game.py::test_draw", "state": "failed", "exception": "KeyError"},
            {"test": "tests/test_engine.py::TestClock::test_capture", "state": "failed", "exception": "AssertionError"},
            {"test": "tests/test_import.py", "state": "error", "exception": "ImportError"},
        ],
    }


def test_project_test_feedback_preserves_pass_and_timeout_states():
    assert project_test_feedback("23 passed, 1 warning in 1.27s\n", 0) == {
        "status": "passed", "exit_code": 0, "counts": {"passed": 23},
    }
    assert project_test_feedback("partial output", None) == {"status": "timed_out"}
