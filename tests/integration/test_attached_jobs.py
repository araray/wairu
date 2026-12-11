"""Read and follow a conversation job across companion listener replacement."""

import asyncio
import os
import socket
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_process_jobs import PYTHON, settled, until
from wairu.host.protocol import HostError
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import JobCursorError, ProcessJobs
from wairu.sessions.swarm_submissions import operator_parent

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="requires Linux peer credentials")


def _anchor(journal, workspace, owner):
    turn = uuid4().hex
    journal.append(
        stream=turn, workspace=str(workspace), parent=owner, category="coding", expected_tail=0,
        command="open", kind="turn.opened", body={"parent_session": owner, "display_prompt": "Run the build."},
    )
    return turn


@pytest.mark.parametrize("managed_writer", [False, True], ids=["reader", "writer"])
def test_avui_follows_exact_job_bytes_and_notices_across_listener_loss(tmp_path, managed_writer):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    workspace, owner_home, observer_home = (tmp_path / name for name in ("workspace", "owner", "observer"))
    for folder in (workspace, owner_home, observer_home):
        folder.mkdir()
    owner = "original-conversation"
    journal = SessionJournal(owner_home / ".local/share/wairu/journal")
    turn = _anchor(journal, workspace, owner)
    foreign = _anchor(journal, workspace, "other-conversation")
    jobs = ProcessJobs(journal, workspace, owner)
    first = b"first stdout\n\xf0\x9f"
    second = b"\x98\x80 second stdout\n"
    command = (
        "import os,time\nfrom pathlib import Path\n"
        f"os.write(1, {first!r})\n"
        "while not Path('release-job').exists(): time.sleep(.025)\n"
        f"os.write(1, {second!r})\n"
        "os.write(2,b'warning on stderr'); raise SystemExit(5)\n"
    )
    batch = uuid4().hex
    digest = "a" * 64
    identifier = jobs.start([PYTHON, "-c", command], label="Fixture job", timeout_seconds=60,
                            swarm_review={"batch": batch, "sha256": digest})["job_id"]
    review_stream = {"stream": batch, "workspace": str(workspace), "category": "swarm",
                     "parent": operator_parent(str(workspace))}
    marker = {"version": 1, "sha256": digest}
    roster = {"items": ["one", "two"], "operator_submission": marker}
    if managed_writer:
        assignment = uuid4().hex
        marker.update(version=4, worktrees=[assignment])
        roster["member_worktrees"] = [{"assignment": assignment}, None]
    journal.append(**review_stream, expected_tail=0, command="open", kind="batch.opened",
                   body=roster)
    try:
        with TemporaryDirectory(prefix="wairu-job-socket-") as directory, ExitStack() as stack:
            endpoint = Path(directory) / "host.sock"
            original = stack.enter_context(local_host(workspace, owner_home, endpoint, "--read-only"))
            successor = None
            before_disconnect = None

            async def baseline():
                async with ready_socket(original, endpoint, workspace) as client:
                    assert "job.stop" not in client.hello["capabilities"]
                    rows = await client.list_jobs(turn, conversation=True)
                    assert [row["id"] for row in rows] == [identifier]
                    assert await client.list_jobs(foreign, conversation=True) == []
                    with pytest.raises(HostError) as denied:
                        await client.stop_job(turn, identifier, conversation=True)
                    assert denied.value.error["code"] == "forbidden"
                    assert (await client.job_completions(turn, conversation=True))["next_after"] == 0
                    assert (await client.review_completions(turn, conversation=True))["next_after"] == 0

            asyncio.run(baseline())

            def kill_listener():
                nonlocal before_disconnect
                before_disconnect = jobs.inspect(identifier, include_sample=True)["process_sample"]["at_ms"]
                original.kill()
                assert original.wait(timeout=5) < 0
                return b""

            def replace_listener():
                nonlocal successor
                successor = stack.enter_context(local_host(workspace, owner_home, endpoint))
                return b""

            def release_job():
                def newer_sample():
                    view = jobs.inspect(identifier, include_sample=True)
                    return view.get("process_sample", {}).get("at_ms", 0) > before_disconnect

                until(newer_sample)
                journal.append(
                    **review_stream, expected_tail=1, command="first", kind="member.result",
                    body={"generation": 1, "ordinal": 1, "result": {"ok": True, "summary": "private finding"}},
                )
                (workspace / "release-job").touch()
                return b""

            observe = [
                sys.executable, "-c", "from wairu.cli.main import main; main()", "turn", "attach", turn,
                "--socket", str(endpoint), "--conversation",
            ]
            last_output = ("😀 second stdout".encode(), b"peak child RSS")
            run_terminal_case(
                observe, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer_home)},
                [
                    (b"Shared host connected", f"/jobs follow {identifier}\r".encode()),
                    ((b"first stdout", b"RSS sum"), kill_listener),
                    (b"Waiting for job output", replace_listener),
                    (b"RSS sum", release_job),
                    (last_output, b"\x1b"),
                    (b"Run the build.", b"/notices\r"),
                    ((b"Swarm review job interrupted", b"/tasks", b"Reviewer 1 completed"), b"\x11"),
                ],
                cwd=workspace, dimensions=(26, 100), line_input=False,
            )
            assert successor is not None

            controlled = jobs.start([PYTHON, "-c", "import time; time.sleep(30)"], timeout_seconds=10)["job_id"]
            unbound = ProcessJobs(journal, workspace, "other-conversation")
            unbound_id = unbound.start([PYTHON, "-c", "pass"], label=f"Swarm review {batch}",
                                       swarm_review={"batch": batch, "sha256": "b" * 64})["job_id"]
            journal.append(**review_stream, expected_tail=2, command="resumed", kind="batch.resumed", body={"generation": 2})
            journal.append(**review_stream, expected_tail=3, command="second", kind="member.result",
                           body={"generation": 2, "ordinal": 2, "result": {"ok": False, "recovery_state": "pending"}})

            async def replay():
                async with ready_socket(successor, endpoint, workspace) as client:
                    page, payload = await client.read_job(turn, identifier, conversation=True, offset=len(first))
                    assert payload == second and page["next_offset"] == len(first + second)
                    _, diagnostic = await client.read_job(turn, identifier, conversation=True, stream="stderr")
                    assert diagnostic == b"warning on stderr"
                    replayed = await client.job_completions(turn, conversation=True, after=0)
                    [row] = replayed["records"]
                    assert (row["id"], row["sequence"], row["returncode"]) == (identifier, 1, 5)
                    assert row["resource_usage"] == page["job"]["resource_usage"]
                    assert "process_sample" not in row and "process_sample" not in page["job"]
                    assert not (await client.job_completions(turn, conversation=True, after=1))["records"]
                    reviews = await client.review_completions(turn, conversation=True, after=0, limit=1)
                    [review] = reviews["records"]
                    assert review == {"sequence": reviews["next_after"], "job_id": identifier, "batch_id": batch,
                                      "member": 1, "generation": 1, "state": "completed"}
                    assert reviews["has_more"]
                    second_review = await client.review_completions(turn, conversation=True, after=reviews["next_after"])
                    [review] = second_review["records"]
                    assert (review["member"], review["generation"], review["state"]) == (2, 2, "needs_recovery")
                    assert not second_review["has_more"]
                    assert not (await client.review_completions(foreign, conversation=True, after=0))["records"]
                    with pytest.raises(JobCursorError) as stale:
                        jobs.review_completions(second_review["through"] + 1)
                    assert stale.value.through == second_review["through"]
                    with pytest.raises(HostError) as wrong:
                        await client.read_job(foreign, identifier, conversation=True)
                    assert wrong.value.error["code"] == "job_unavailable"
                    stopped = await client.stop_job(turn, controlled, conversation=True)
                    assert stopped["id"] == controlled and stopped["state"] in ("stopping", "cancelled")
                    assert (await client.stop_job(turn, controlled, conversation=True))["id"] == controlled

            try:
                asyncio.run(replay())
                assert settled(jobs, controlled)["state"] == "cancelled"
            finally:
                jobs.stop(controlled)
                settled(unbound, unbound_id)
    finally:
        (workspace / "release-job").touch()
        settled(jobs, identifier)
    assert not (observer_home / ".local/share/wairu/journal").exists()
