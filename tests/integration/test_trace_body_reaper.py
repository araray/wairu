"""Verify that idle expiry survives the death of the trace writer process."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest

from wairu.sessions import trace_bodies as bodies
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_body_reaper import ensure_reaper

_CAPTURE_HOST = """
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from wairu.sessions import trace, trace_bodies

workspace, store, path, attempt = sys.argv[1:]
trace_bodies.default_journal = lambda: SimpleNamespace(path=Path(store) / 'sessions.sqlite3')
trace.time = SimpleNamespace(time_ns=lambda: time.time_ns() - 54_000_000_000, monotonic_ns=time.monotonic_ns)
recorder = trace.TraceRecorder(Path(path), provider_attempts=True, trace_http_bodies=1, body_workspace=workspace)
writer = recorder._http_bodies
for offset, data in ((0, b'fixture bytes'), (13, None)):
    writer.submit(SimpleNamespace(attempt_id=attempt, exchange=1, direction='request',
                                  data=data, offset=offset, outcome='buffered' if data is None else None))
while True:
    time.sleep(1)
"""


def _wait_for(check, *, timeout=20):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "Timed out waiting for trace body maintenance"
        time.sleep(0.05)


@pytest.mark.skipif(os.name != "posix", reason="requires private POSIX leases")
def test_trace_body_expiry_survives_sigkill_and_skips_live_and_invalid_captures(tmp_path, monkeypatch):
    store = tmp_path / "private-state"
    trace_path = tmp_path / "original.jsonl"
    workspace_path = (tmp_path / "one").resolve()
    attempt = uuid4().hex
    request = bodies._body_name(attempt, 1, "request")
    workspace = bodies._workspace_root(create=True, workspace=workspace_path, state=store)
    other = bodies._workspace_root(create=True, workspace=tmp_path / "two", state=store)
    root = workspace.parent
    held = other / uuid4().hex
    held.mkdir(mode=0o700)
    expired = {"device": 1, "inode": 1, "expires_at": 1}
    bodies._publish(held / "run.json", expired)
    bodies._publish(held / request, None, b"protected by the writer lease")

    invalid = other / uuid4().hex
    invalid.mkdir(mode=0o700)
    bodies._publish(invalid / "run.json", expired)
    unrelated = tmp_path / "unrelated.bin"
    unrelated.write_bytes(b"outside private capture storage")
    (invalid / request).symlink_to(unrelated)

    orphan = other / uuid4().hex
    orphan.mkdir(mode=0o700)
    bodies._publish(orphan / ".body-staged", None, b"interrupted installation")

    import wairu

    package_root = Path(wairu.__file__).resolve().parents[1]
    with bodies._lease(held / "lease"):
        with subprocess.Popen(
            [sys.executable, "-c", _CAPTURE_HOST, str(workspace_path), str(store), str(trace_path), attempt],
            env={**os.environ, "PYTHONPATH": str(package_root)},
            start_new_session=True,
        ) as host:
            try:
                _wait_for(lambda: trace_path.is_file() and trace_path.stat().st_size > 0)
                report = inspect_trace(trace_path)
                stored_run = workspace / report["run"]
                _wait_for((stored_run / request).is_file)
                assert bodies._read_body(stored_run / request, "request")[1] == b"fixture bytes"
                with monkeypatch.context() as injected:
                    def spawn_again(*args, **kwargs):
                        pytest.fail("A live reaper already owns the store lease")

                    injected.setattr(subprocess, "Popen", spawn_again)
                    ensure_reaper(root)
            finally:
                if host.poll() is None:
                    os.killpg(host.pid, signal.SIGKILL)
                host.wait(timeout=5)
        original_trace = trace_path.read_bytes()
        _wait_for(lambda: not stored_run.exists() and not orphan.exists())
        assert time.time() >= report["http_bodies"]["expires_at"]
        assert (held / request).is_file()
        assert (invalid / "run.json").is_file() and (invalid / request).is_symlink()
        assert unrelated.read_bytes() == b"outside private capture storage"
        assert trace_path.read_bytes() == original_trace

    _wait_for(lambda: not held.exists())

    def idle():
        try:
            with bodies._lease(root / "reaper.lease"):
                return True
        except BlockingIOError:
            return False

    _wait_for(idle)
