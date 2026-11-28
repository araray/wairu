"""Account for exactly the local shell that owned a recorded invocation."""

import asyncio
import os
import shlex
import sys

import pytest

from wairu.sessions.local_process import run_local_command

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux wait accounting")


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
