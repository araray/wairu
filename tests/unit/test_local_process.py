"""Account for exactly the local shell that owned a recorded invocation."""

import asyncio
import os
import shlex
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from wairu.sessions.local_process import run_local_command

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux wait accounting")


@pytest.mark.parametrize("accounted", [False, True])
def test_shell_cannot_change_owner_terminal_input(accounted):
    import pty

    child = "import os; os.set_blocking(0, True); print(os.isatty(0)); print(os.read(0, 1))"
    owner = f"""
import asyncio, os, shlex, sys
from wairu.sessions.local_process import run_local_command

command = shlex.join([sys.executable, '-B', '-c', {child!r}])
options = {{'on_usage': lambda usage: None}} if {accounted!r} else {{}}
result = asyncio.run(run_local_command(command, timeout_seconds=0.5, output_limit=200, **options))
assert not os.get_blocking(0), result
assert result == {{'returncode': 0, 'stdout': "False\\nb''\\n", 'stderr': '', 'timed_out': False}}, result
"""
    master, slave = pty.openpty()
    try:
        os.set_blocking(slave, False)
        completed = subprocess.run([sys.executable, "-B", "-c", owner], stdin=slave, capture_output=True, timeout=8)
    finally:
        os.close(slave)
        os.close(master)
    assert completed.returncode == 0, completed.stderr.decode()


async def test_accounted_shell_keeps_concurrent_child_usage_separate():
    async def run(source):
        usage = []
        command = shlex.join([sys.executable, "-c", source]) + "; exit $?"
        result = await run_local_command(command, timeout_seconds=5, output_limit=100, on_usage=usage.append)
        assert result == {"returncode": 0, "stdout": "done\n", "stderr": "", "timed_out": False}
        [observed] = usage
        return observed["user_cpu_us"] + observed["system_cpu_us"]

    busy, idle = await asyncio.gather(
        run("import time\nend = time.process_time() + 0.25\nwhile time.process_time() < end: pass\nprint('done')"),
        run("import time; time.sleep(0.6); print('done')"),
    )
    assert busy >= 250_000
    assert idle < busy - 150_000


async def test_accounted_shell_timeout_waits_for_child_with_closed_pipes(monkeypatch):
    def unavailable(pid):
        raise OSError("pidfd unavailable")

    monkeypatch.setattr(os, "pidfd_open", unavailable, raising=False)
    usage = []
    result = await run_local_command(
        "printf started; exec 1>&- 2>&-; exec sleep 60", timeout_seconds=0.3, output_limit=100, on_usage=usage.append,
    )
    assert result == {"returncode": -1, "stdout": "started", "stderr": "Command timed out after 0.3s", "timed_out": True}
    [observed] = usage
    assert observed["basis"] == "waited_children" and observed["peak_child_rss_kib"] > 0


async def test_accounted_shell_cancellation_kills_and_reaps_the_original_child(tmp_path):
    usage = []
    marker = tmp_path / "pid"
    task = asyncio.create_task(run_local_command(
        "echo $$ > pid; exec sleep 60", cwd=tmp_path, timeout_seconds=60, output_limit=100, on_usage=usage.append,
    ))
    try:
        async with asyncio.timeout(5):
            while not marker.exists() or not marker.stat().st_size:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        pid = int(marker.read_text())
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert usage == []


async def test_interrupt_during_timeout_grace_still_kills_the_command_group(tmp_path):
    child_code = """
import os, signal, time
from pathlib import Path

signal.signal(signal.SIGTERM, lambda *_: Path('term-seen').touch())
Path('child.pid').write_text(str(os.getpid()))
time.sleep(60)
"""
    parent_code = f"""
import subprocess, sys
child = subprocess.Popen([sys.executable, '-B', '-c', {child_code!r}])
child.wait()
"""
    task = asyncio.create_task(run_local_command(
        [sys.executable, "-B", "-c", parent_code], cwd=tmp_path,
        timeout_seconds=0.8, output_limit=100, termination_grace=5.0,
    ))
    marker = tmp_path / "child.pid"
    try:
        async with asyncio.timeout(4):
            while not (tmp_path / "term-seen").exists():  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        process = Path(f"/proc/{int(marker.read_text())}/stat")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with asyncio.timeout(1):
            while True:
                try:
                    state = process.read_bytes().rsplit(b") ", 1)[1].split()[0]
                except FileNotFoundError:
                    break
                if state == b"Z":
                    break
                await asyncio.sleep(0.01)
    finally:
        if marker.is_file() and marker.stat().st_size:
            with suppress(ProcessLookupError):
                os.kill(int(marker.read_text()), signal.SIGKILL)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
