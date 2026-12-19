"""Keep a local Python failure location when the shell preview omits the traceback."""

from wairu.sessions.python_failure_sites import retain_python_failure_sites, valid_python_failure_sites
from wairu.sessions.test_output import CapturedTestTails, TEST_TAIL_BYTES


def test_reported_site_survives_the_shell_tail_and_drops_raw_output(tmp_path):
    (tmp_path / "api.py").write_text("pass\n")
    (tmp_path / "check.py").write_text("pass\n")
    traces = CapturedTestTails(capture_prefix=True)
    error = (
        "____ test_check ____\n"
        "check.py:1: in run_check\n"
        "E   AttributeError: 'Game' object has no attribute '_view'\n\n"
        "api.py:33: AttributeError\n"
    )
    traces.append(1, (error * 3).encode())
    traces.append(1, b"x" * (TEST_TAIL_BYTES + 256))
    traces.append(1, b"\n1 failed in 0.02s\n")
    payload = {"stdout": "1 failed in 0.02s", "stderr": "", "returncode": 1, "timed_out": False}
    result = retain_python_failure_sites(
        payload, "PYTHONPATH=. python -B -m pytest -q", tmp_path, [str(tmp_path)],
        prefixes=traces.prefixes(), tails=traces.text(),
    )
    expected = [{"path": "api.py", "line": 33, "kind": "reported_site", "exception": "AttributeError", "symbol": "_view"}]
    assert result == {**payload, "python_failure_sites": expected}
    assert valid_python_failure_sites(expected)
    assert not valid_python_failure_sites([*expected, *expected])
    assert not valid_python_failure_sites([{**expected[0], "path": "../api.py"}])


def test_only_local_frame_can_be_attributed_when_library_raised(tmp_path):
    checkout = tmp_path / "work"
    checkout.mkdir()
    (checkout / "api.py").write_text("pass\n")
    outside = tmp_path / "library.py"
    outside.write_text("pass\n")
    payload = {
        "stdout": "",
        "stderr": f'Traceback (most recent call last):\n  File "{checkout}/api.py", line 8, in configure\n'
                  f'  File "{outside}", line 20, in apply\n'
                  "RuntimeError: token=PRIVATE_SHOULD_NOT_ENTER_STRUCTURED_SITE\n",
        "returncode": 1,
        "timed_out": False,
    }
    expected = [{"path": "api.py", "line": 8, "kind": "workspace_frame", "exception": "RuntimeError"}]
    assert retain_python_failure_sites(payload, "python api.py", checkout, [str(tmp_path)]) == {
        **payload, "python_failure_sites": expected,
    }
    assert retain_python_failure_sites(payload, "python api.py", checkout, [str(outside)]) is payload
    timed_out = {**payload, "timed_out": True}
    assert retain_python_failure_sites(timed_out, "python api.py", checkout, []) is timed_out
    assert retain_python_failure_sites({**payload, "stderr": "api.py:12: NameError\n"}, "cd elsewhere && pytest", checkout, []) == {
        **payload, "stderr": "api.py:12: NameError\n",
    }
