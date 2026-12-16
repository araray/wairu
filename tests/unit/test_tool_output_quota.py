"""Exercise shared shell retention against real coordinator leases."""

import asyncio
import hashlib
import json
import multiprocessing
import os
import shlex
import sys
import time
from pathlib import Path
from threading import Event, get_ident
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from wairu.plugins.builtin.shell import (
    ShellPlugin,
    shell_exit_receipt,
    shell_output_sink,
    shell_resource_usage,
)
from wairu.sessions import tool_artifacts as artifacts
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal, default_journal
from wairu.sessions.local_process import run_local_command
from wairu.sessions.test_output import CapturedTestTails


def open_turn(journal, workspace):
    turn = CodingReceipts(journal, str(workspace))
    asyncio.run(turn.add("turn.opened", "", version=2))
    return turn


def spill_for(turn):
    quota = artifacts.WorkspaceOutputQuota(turn.journal, turn.workspace)
    return artifacts.ShellOutputSpill(turn.output_directory, quota=quota)


@pytest.mark.asyncio
@pytest.mark.parametrize("clip", [False, True])
async def test_short_shell_allocates_storage_only_if_retention_is_needed(tmp_path, monkeypatch, clip):
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    turn = CodingReceipts(journal, str(tmp_path))
    await turn.add("turn.opened", "", version=2)
    spill = spill_for(turn)
    stages = []
    reserve = spill.quota.reserve
    release = spill.quota.release

    def check_reserve(directory):
        stages.append(("reserve", (tmp_path / "command-ended").exists()))
        return reserve(directory)

    def check_release(directory):
        stages.append(("release", True))
        return release(directory)

    monkeypatch.setattr(spill.quota, "reserve", check_reserve)
    monkeypatch.setattr(spill.quota, "release", check_release)
    with turn.claim():
        async with spill.open():
            token = shell_output_sink.set(spill)
            try:
                result = await run_local_command(
                    [sys.executable, "-B", "-c", "from pathlib import Path; print('short'); Path('command-ended').touch()"],
                    cwd=tmp_path, timeout_seconds=10, output_limit=2 if clip else 80,
                )
            finally:
                shell_output_sink.reset(token)

    assert result["returncode"] == 0
    if clip:
        assert stages == [("reserve", True), ("release", True)]
        stdout = result["output_artifacts"]["stdout"]
        assert artifacts.read_artifact(turn.output_directory, stdout, 0, 6) == b"short\n"
    else:
        assert stages == []
        assert result["stdout"] == "short\n" and "output_artifacts" not in result
        assert not turn.output_directory.exists()


@pytest.mark.asyncio
async def test_shell_spill_keeps_the_buffered_prefix_when_output_grows(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    turn = CodingReceipts(journal, str(tmp_path))
    await turn.add("turn.opened", "", version=2)
    spill = spill_for(turn)
    prefix = asyncio.Event()

    def observe(fd, data):
        if fd == 2:
            prefix.set()

    spill.observe = observe
    command = (
        "import os, time\nfrom pathlib import Path\n"
        "os.write(1, b'prefix'); os.write(2, b'warn')\n"
        "while not Path('continue').exists(): time.sleep(.01)\n"
        "os.write(1, b'x' * 8192 + b'tail')"
    )
    with turn.claim():
        async with spill.open():
            token = shell_output_sink.set(spill)
            task = asyncio.create_task(run_local_command(
                [sys.executable, "-B", "-c", command], cwd=tmp_path, timeout_seconds=10, output_limit=2,
            ))
            try:
                await asyncio.wait_for(prefix.wait(), timeout=5)
                assert not turn.output_directory.exists()
            finally:
                (tmp_path / "continue").touch()
                try:
                    result = await task
                finally:
                    shell_output_sink.reset(token)

    assert result["returncode"] == 0
    stdout, stderr = (result["output_artifacts"][stream] for stream in ("stdout", "stderr"))
    assert artifacts.read_artifact(turn.output_directory, stdout, 0, 8202) == b"prefix" + b"x" * 8192 + b"tail"
    assert artifacts.read_artifact(turn.output_directory, stderr, 0, 4) == b"warn"


def test_literal_search_verifies_the_stream_and_crosses_block_boundaries(tmp_path):
    directory = tmp_path / "private" / "output"
    directory.parent.mkdir(mode=0o700)
    directory.mkdir(mode=0o700)
    literal = "Ω:error"
    needle = literal.encode()
    first = 65_535
    payload = b"x" * first + needle + b" next " + needle + b"z" * 65_536
    identifier = uuid4().hex
    record = {"artifact_id": identifier, "retained_bytes": len(payload),
              "sha256": hashlib.sha256(payload).hexdigest(), "expires_at": int(time.time()) + 60}
    path = directory / f"{identifier}.bin"
    path.touch(mode=0o600)
    path.write_bytes(payload)

    match, start, data = artifacts.find_artifact(directory, record, 0, 32, literal)
    assert match == (first, first + len(needle)) and start == first - 8
    assert data == payload[start:start + 32]
    match, start, _ = artifacts.find_artifact(directory, record, match[1], 32, literal)
    second = first + len(needle) + len(b" next ")
    assert match == (second, second + len(needle)) and start == first + len(needle)
    assert artifacts.find_artifact(directory, record, match[1], 32, literal) == (None, match[1], b"")
    path.write_bytes(payload[:-1] + b"!")
    with pytest.raises(ValueError, match="bytes differ"):
        artifacts.find_artifact(directory, record, 0, 32, literal)


def hold_staged_capture(journal_directory, workspace, turn_id, ready):
    artifacts.TURN_LIMIT = 8
    artifacts.WORKSPACE_LIMIT = 12
    artifacts.ensure_output_reaper = lambda _root: None
    turn = CodingReceipts(SessionJournal(journal_directory), workspace, turn_id)
    with turn.claim(), spill_for(turn) as spill:
        assert spill.remaining == 8
        spill.append(1, b"abcdefgh")
        spill.streams[1].file.flush()
        ready.set()
        time.sleep(30)


def test_workspace_quota_counts_live_reservations_and_recovers_abandoned_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "TURN_LIMIT", 8)
    monkeypatch.setattr(artifacts, "WORKSPACE_LIMIT", 12)
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    first = open_turn(journal, tmp_path / "workspace")
    second = open_turn(journal, first.workspace)
    independent = open_turn(journal, tmp_path / "other")
    quota = artifacts.WorkspaceOutputQuota(journal, first.workspace)
    mp = multiprocessing.get_context("spawn")
    ready = mp.Event()
    writer = mp.Process(
        target=hold_staged_capture, args=(journal.path.parent, first.workspace, first.id, ready),
    )
    writer.start()
    try:
        assert ready.wait(10), f"capture did not start (exit code {writer.exitcode})"
        with second.claim(), spill_for(second) as spill:
            assert spill.remaining == 4
            spill.append(2, b"123456789")
            retained = spill._publish((False, True))["stderr"]
        assert retained["retained_bytes"] == 4 and retained["gap"] == "quota"
        assert quota.reclaim()["used_or_reserved_bytes"] == 12
        assert any(path.stat().st_size == 8 for path in first.output_directory.glob("*.part"))
        with independent.claim(), spill_for(independent) as spill:
            assert spill.remaining == 8

        writer.kill()
        writer.join(10)
        assert writer.exitcode is not None and writer.exitcode != 0
        reclaimed = quota.reclaim()
        assert reclaimed == {"workspace_limit_bytes": 12, "used_or_reserved_bytes": 4,
                             "removed_files": 2, "removed_bytes": 8}
        assert not first.output_directory.exists()
        with first.claim(), spill_for(first) as spill:
            assert spill.remaining == 8
        assert artifacts.read_artifact(second.output_directory, retained, 0, 4) == b"1234"
    finally:
        if writer.is_alive():
            writer.kill()
        writer.join(5)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["setup", "cleanup"])
async def test_repeated_shell_cancellation_drains_the_output_reservation(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    turn = CodingReceipts(journal, str(tmp_path))
    await turn.add("turn.opened", "", version=2)
    spill = spill_for(turn)
    loop = asyncio.get_running_loop()
    blocked = asyncio.Event()
    finished = asyncio.Event()
    release = Event()
    method = "__enter__" if phase == "setup" else "__exit__"
    transition = getattr(spill, method)

    def pause_transition():
        try:
            if phase == "setup":
                transition()
            loop.call_soon_threadsafe(blocked.set)
            assert release.wait(10), "test did not release output storage"
            return spill if phase == "setup" else transition()
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(spill, method, pause_transition)
    async def run_shell():
        command = "import time; print('x' * 8192, flush=True)"
        if phase == "setup":
            command += "; time.sleep(30)"
        with turn.claim():
            async with spill.open():
                token = shell_output_sink.set(spill)
                try:
                    await run_local_command([sys.executable, "-B", "-c", command],
                                            cwd=tmp_path, timeout_seconds=45, output_limit=16 * 1024)
                finally:
                    shell_output_sink.reset(token)

    owner = asyncio.create_task(run_shell())
    try:
        await asyncio.wait_for(blocked.wait(), timeout=5)
        assert spill.reserved
        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.wait({owner}, timeout=1)
        with pytest.raises(CoordinatorBusy), turn.claim():
            pass
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await owner
        await asyncio.wait_for(finished.wait(), timeout=5)

    assert list(turn.output_directory.iterdir()) == []
    with journal.transaction() as db:
        assert db.execute("SELECT 1 FROM tool_output_allocations WHERE turn=?", (turn.id,)).fetchone() is None


@pytest.mark.skipif(sys.platform != "linux", reason="exercises both Linux shell runners")
@pytest.mark.asyncio
@pytest.mark.parametrize("accounted", [False, True])
async def test_shell_publication_keeps_the_loop_responsive_and_settles_the_exit(tmp_path, monkeypatch, accounted):
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    turn = CodingReceipts(journal, str(tmp_path))
    await turn.add("turn.opened", "", version=2)
    spill = spill_for(turn)
    loop = asyncio.get_running_loop()
    loop_thread = get_ident()
    publication_started = asyncio.Event()
    release = Event()
    normal_publish = spill._publish
    receipts = []
    publisher_threads = []

    def pause_publication(truncated):
        publisher_threads.append(get_ident())
        loop.call_soon_threadsafe(publication_started.set)
        if get_ident() != loop_thread:
            assert release.wait(10), "test did not release output publication"
        return normal_publish(truncated)

    async def record_exit(result):
        receipts.append(result)

    monkeypatch.setattr(spill, "_publish", pause_publication)
    shell = ShellPlugin()
    await shell.initialize()
    shell.max_output = 8
    source = "import sys; print('first output'); print('second output', file=sys.stderr); sys.exit(7)"
    command = shlex.join([sys.executable, "-B", "-c", source])

    async def run_shell():
        with turn.claim():
            async with spill.open():
                sink_token = shell_output_sink.set(spill)
                receipt_token = shell_exit_receipt.set(record_exit)
                usage_token = shell_resource_usage.set(lambda _: None) if accounted else None
                try:
                    await shell.run_command(command)
                finally:
                    if usage_token is not None:
                        shell_resource_usage.reset(usage_token)
                    shell_exit_receipt.reset(receipt_token)
                    shell_output_sink.reset(sink_token)

    owner = asyncio.create_task(run_shell())
    try:
        await asyncio.wait_for(publication_started.wait(), timeout=5)
        assert len(publisher_threads) == 1 and publisher_threads[0] != loop_thread
        assert receipts == []
        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        done, _ = await asyncio.wait({owner}, timeout=0.1)
        assert not done
        with pytest.raises(CoordinatorBusy), turn.claim():
            pass
    finally:
        release.set()
        await asyncio.gather(owner, return_exceptions=True)

    assert owner.cancelled()
    [receipt] = receipts
    assert receipt["returncode"] == 7 and not receipt["timed_out"]
    for stream, expected in (("stdout", b"first output\n"), ("stderr", b"second output\n")):
        record = receipt["output_artifacts"][stream]
        assert artifacts.read_artifact(turn.output_directory, record, 0, len(expected)) == expected
    assert not list(turn.output_directory.glob("*.part"))
    with journal.transaction() as db:
        assert db.execute("SELECT 1 FROM tool_output_allocations WHERE turn=?", (turn.id,)).fetchone() is None


@pytest.mark.skipif(sys.platform != "linux", reason="exercises both Linux shell runners")
@pytest.mark.asyncio
@pytest.mark.parametrize("accounted", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
async def test_shell_pipe_writes_apply_backpressure_without_blocking_the_loop(tmp_path, monkeypatch, accounted, cancel):
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    turn = CodingReceipts(journal, str(tmp_path))
    await turn.add("turn.opened", "", version=2)
    spill = spill_for(turn)
    loop = asyncio.get_running_loop()
    loop_thread = get_ident()
    writing = asyncio.Event()
    reached_limit = asyncio.Event()
    release = Event()
    writer_threads = set()
    observed = {1: 0, 2: 0}
    append_stdout = spill.streams[1].append

    def pause_write(data, budget):
        writer_threads.add(get_ident())
        loop.call_soon_threadsafe(writing.set)
        if get_ident() != loop_thread:
            assert release.wait(10), "test did not release the spill writer"
        return append_stdout(data, budget)

    def observe(fd, data):
        assert get_ident() == loop_thread
        observed[fd] += len(data)
        if observed[1] >= 256 * 1024:
            reached_limit.set()

    monkeypatch.setattr(spill.streams[1], "append", pause_write)
    spill.observe = observe
    captured = CapturedTestTails(spill) if accounted else None
    size = 2 * 1024 * 1024
    source = (
        "import os, sys; from pathlib import Path; Path('pid').write_text(str(os.getpid())); "
        f"os.write(1, b'A' * {size} + b'TAIL'); Path('drained').touch(); "
        "os.write(2, b'warning'); sys.exit(7)"
    )

    async def run_shell():
        with turn.claim():
            async with spill.open():
                token = shell_output_sink.set(captured or spill)
                try:
                    return await run_local_command([sys.executable, "-B", "-c", source], cwd=tmp_path,
                                                   timeout_seconds=10, output_limit=4,
                                                   on_usage=(lambda _: None) if accounted else None)
                finally:
                    shell_output_sink.reset(token)

    owner = asyncio.create_task(run_shell())
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        assert writer_threads and loop_thread not in writer_threads
        await asyncio.wait_for(reached_limit.wait(), timeout=5)
        paused_at = observed[1]
        await asyncio.sleep(0.05)
        assert observed[1] == paused_at < size
        assert not (tmp_path / "drained").exists()
        if cancel:
            owner.cancel()
            await asyncio.sleep(0)
            owner.cancel()
            pid = int((tmp_path / "pid").read_text())
            process = Path(f"/proc/{pid}")
            async with asyncio.timeout(5):
                while await asyncio.to_thread(process.exists):  # noqa: ASYNC110
                    await asyncio.sleep(0.01)
            assert not owner.done()
            with pytest.raises(CoordinatorBusy), turn.claim():
                pass
    finally:
        release.set()
        await asyncio.gather(owner, return_exceptions=True)

    if cancel:
        assert owner.cancelled()
        assert not list(turn.output_directory.glob("*.bin"))
    else:
        result = owner.result()
        assert result["returncode"] == 7 and not result["timed_out"]
        stdout = result["output_artifacts"]["stdout"]
        stderr = result["output_artifacts"]["stderr"]
        assert stdout["retained_bytes"] == observed[1] == size + 4
        assert stderr["retained_bytes"] == observed[2] == 7
        assert artifacts.read_artifact(turn.output_directory, stdout, size, 4) == b"TAIL"
        assert artifacts.read_artifact(turn.output_directory, stderr, 0, 7) == b"warning"
        if captured is not None:
            assert captured.text()["stderr"] == "warning"
    assert not list(turn.output_directory.glob("*.part"))
    with journal.transaction() as db:
        assert db.execute("SELECT 1 FROM tool_output_allocations WHERE turn=?", (turn.id,)).fetchone() is None


def test_quota_maintenance_lease_is_shared_not_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "TURN_LIMIT", 8)
    monkeypatch.setattr(artifacts, "WORKSPACE_LIMIT", 12)
    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    journal = SessionJournal(tmp_path / "journal")
    workspace = tmp_path / "workspace"
    turn = open_turn(journal, workspace)
    with turn.claim(), spill_for(turn) as spill:
        spill.append(1, b"abcdefgh")
        spill.streams[1].file.flush()
        spill._publish((True, False))
    for path in turn.output_directory.iterdir():
        os.utime(path, (1, 1))

    original = artifacts.WorkspaceOutputQuota._reclaim_turn

    def probe(db, directory, now, **kwargs):
        lease = JournalWriter(
            journal, turn.workspace, "", "coding", directory.name,
        )
        # The maintenance holder must not look like an exclusive owner.
        assert not lease.claimed()
        # An exclusive claim still raises CoordinatorBusy.
        with pytest.raises(CoordinatorBusy):
            with lease.claim():
                pass
        return original(db, directory, now, **kwargs)

    monkeypatch.setattr(artifacts.WorkspaceOutputQuota, "_reclaim_turn", staticmethod(probe))
    quota = artifacts.WorkspaceOutputQuota(journal, turn.workspace).reclaim()
    assert quota["removed_files"] == 1


def test_cleanup_command_only_reclaims_expired_artifacts_in_current_workspace(tmp_path, monkeypatch):
    from wairu.cli.main import app

    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "first"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    owner = open_turn(default_journal(), Path.cwd())
    other = open_turn(default_journal(), tmp_path / "second")
    records = []
    for turn in (owner, other):
        with turn.claim(), spill_for(turn) as spill:
            spill.append(1, b"private stdout")
            records.append(spill._publish((True, False))["stdout"])
    monkeypatch.setattr(artifacts.time, "time", lambda: max(record["expires_at"] for record in records))
    result = CliRunner().invoke(app, ["turn", "clean-output"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["removed_bytes"] == len(b"private stdout")
    assert not owner.output_directory.exists()
    assert len(list(other.output_directory.glob("*.bin"))) == 1
    with pytest.raises(ValueError, match="expired"):
        artifacts.read_artifact(other.output_directory, records[1], 0, 4)


def test_workflow_snapshots_and_shell_share_the_workspace_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "TURN_LIMIT", 8)
    monkeypatch.setattr(artifacts, "WORKSPACE_LIMIT", 12)
    journal = SessionJournal(tmp_path / "journal")
    turn = open_turn(journal, tmp_path / "workspace")
    workflow = JournalWriter(journal, turn.workspace, "local-operator", "workflow")
    asyncio.run(workflow.record("open", "workflow.opened", {}))
    quota = artifacts.WorkspaceOutputQuota(journal, turn.workspace)
    directory = artifacts.artifact_directory(journal.path, workflow.id)
    record = {
        "artifact_id": uuid4().hex,
        "retained_bytes": 6,
        "sha256": hashlib.sha256(b"sample").hexdigest(),
        "expires_at": int(time.time()) + artifacts.RETENTION_SECONDS,
    }
    with workflow.claim():
        artifacts.publish_snapshot(directory, record, b"sample", quota)
        with pytest.raises(ValueError, match="output quota"):
            artifacts.publish_snapshot(directory, {**record, "artifact_id": uuid4().hex}, b"sample", quota)
    assert artifacts.read_artifact(directory, record, 0, 6) == b"sample"
    with turn.claim(), spill_for(turn) as spill:
        assert spill.remaining == 6
        spill.append(1, b"123456789")
        assert spill._publish((True, False))["stdout"]["retained_bytes"] == 6
    assert quota.reclaim()["used_or_reserved_bytes"] == 12


@pytest.mark.parametrize("cause", ["size_limit", "storage_unavailable"])
def test_oversized_mcp_error_settles_a_bounded_result_when_it_cannot_be_retained(tmp_path, monkeypatch, cause):
    from wairu.sessions import mcp_output
    from wairu.sessions.tool_outcomes import tool_outcome_ok

    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    if cause == "size_limit":
        monkeypatch.setattr(mcp_output, "MCP_ARTIFACT_BYTES", 9000)
    else:
        monkeypatch.setattr(artifacts, "TURN_LIMIT", 9000)
    turn = open_turn(SessionJournal(tmp_path / "journal"), tmp_path)
    tool = "notes__find"
    result = {"success": True, "result": {"error": "OPEN " + "☃" * 3500 + " END"}}
    with turn.claim():
        saved = mcp_output.retain_mcp_output(turn, tool, "a" * 64, result)

    summary = saved["result"]
    assert saved["success"] and not tool_outcome_ok(tool, saved)
    assert summary["gap"] == cause and summary["truncated"] is True and summary["retained_bytes"] == 0
    assert "OPEN" in summary["head"] and "END" in summary["tail"]
    original = json.dumps(result["result"], ensure_ascii=False, separators=(",", ":")).encode()
    assert summary["sha256"] == hashlib.sha256(original).hexdigest()
    assert "artifact_id" not in summary and not list(turn.output_directory.glob("*.bin"))


@pytest.mark.parametrize("enough_quota", [True, False])
def test_mcp_inline_snapshot_preserves_the_first_feedback(tmp_path, monkeypatch, enough_quota):
    from wairu.sessions import mcp_output

    monkeypatch.setattr(artifacts, "ensure_output_reaper", lambda _root: None)
    if not enough_quota:
        monkeypatch.setattr(artifacts, "TURN_LIMIT", 4096)
    turn = open_turn(SessionJournal(tmp_path / "journal"), tmp_path)
    payload = {"document": "Original é " + "x" * 4300}
    result = {"success": True, "tool_name": "notes__find", "result": payload}
    with turn.claim():
        saved = mcp_output.retain_mcp_output(turn, "notes__find", "a" * 64, result, retain_inline=True)

    assert saved["result"] == payload
    if not enough_quota:
        assert saved == result and mcp_output.compact_mcp_feedback(saved) is None
        return
    record = saved["mcp_inline_output"]
    assert mcp_output.valid_mcp_inline_output(record, payload)
    assert not mcp_output.valid_mcp_inline_output(record, {"document": payload["document"].replace("Original", "Modified")})
    preview = json.loads(mcp_output.compact_mcp_feedback(saved))
    assert preview["next_read"]["artifact_id"] == record["artifact_id"]
    assert len(preview["excerpt"]) <= 128 and preview["context_compacted"] is True
    data = artifacts.read_artifact(turn.output_directory, record, 0, record["retained_bytes"])
    assert json.loads(data) == payload and data.decode().startswith(preview["excerpt"])
