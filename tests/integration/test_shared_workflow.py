"""Attach an independent terminal to a workflow owned by another process."""

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from base64 import b64decode
from contextlib import AsyncExitStack, ExitStack
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp import ClientSession

from tests.integration.test_browser_companion import (
    browser_bridge,
    browser_expect,
    open_browser,
    request,
)
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit.test_workflows import plan, step
from wairu.host.client import attach_host
from wairu.host.protocol import HostError
from wairu.sessions.journal import SessionJournal
from wairu.sessions.workflow_plan import PATCH, PRESENT
from wairu.sessions.workflows import Workflows, WorkflowTools

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
DROP_DECISION = """
import json
import os
from pathlib import Path
from threading import Event, Thread
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

reply = HostConnection.reply
late = os.environ.get("WAIRU_TEST_LATE_WORKFLOW_DECISION") == "1"
release = Event()

def drop_decision_reply(self, frame):
    method = json.loads(frame).get("method")
    once = Path.home() / "decision-dropped"
    if method == "workflow.approval.decide":
        if once.exists():
            (Path.home() / "decision-repeated").touch()
            raise ConnectionError("fixture refuses a repeat dispatch")
        once.touch()
        if late:
            def settle():
                assert release.wait(15), "client never read the pending approval"
                response = reply(self, frame)
                assert json.loads(response)["result"]["state"] == "approved"
            Thread(target=settle, daemon=True).start()
            raise ConnectionError("fixture loses the reply before commit")
        response = reply(self, frame)
        assert json.loads(response)["result"]["state"] == "approved"
        raise ConnectionError("fixture lost the committed reply")
    response = reply(self, frame)
    if late and method == "workflow.approval.status" and json.loads(response).get("result", {}).get("state") == "pending":
        (Path.home() / "decision-read-pending").touch()
        release.set()
    return response

HostConnection.reply = drop_decision_reply
main()
"""


@pytest.fixture
def shared_workspace(tmp_path):
    for name in ("project", "owner", "viewer"):
        (tmp_path / name).mkdir()
    root, home, viewer = (tmp_path / name for name in ("project", "owner", "viewer"))
    return root, home, viewer, Workflows(SessionJournal(home / ".local/share/wairu/journal"), root)


def companion_child(root, home, run_id, step_id, child_id, *, sibling):
    """Inspect an admitted child through both the native and browser protocols."""
    async def inspect():
        with TemporaryDirectory(prefix="wairu-sock-") as directory:
            endpoint = Path(directory) / "host.sock"
            with local_host(root, home, endpoint, "--read-only") as process:
                async with ready_socket(process, endpoint, root) as host:
                    graph = await host.workflow_view(run_id)
                    timeline = await host.workflow_timeline(run_id, step_id, child_id)
                    with pytest.raises(HostError) as wrong:
                        await host.workflow_timeline(run_id, sibling, child_id)
                    assert wrong.value.error["code"] == "not_found"
                    with browser_bridge(root, endpoint) as viewer:
                        async with ClientSession() as session, AsyncExitStack() as browser:
                            workflow = f"api/workflows/{run_id}/steps/"
                            shared = await request(session, viewer, f"{workflow}{step_id}/children/{child_id}")
                            assert shared["step"] == step_id and shared["child_id"] == child_id
                            assert shared["kind"] == timeline["kind"]
                            scope = "parent" if shared["kind"] == "review" else "workflow"
                            assert shared["report"][scope] == timeline["report"][scope]
                            await request(session, viewer, f"{workflow}{sibling}/children/{child_id}", status=404)
                            if find_spec("websocket") and (shutil.which("google-chrome") or shutil.which("chromium")):
                                profile = Path(browser.enter_context(TemporaryDirectory(prefix="browser-", dir=root)))
                                link = viewer._replace(url=f"{viewer.url}?workflow={run_id}")
                                evaluate = await open_browser(browser, profile, link)
                                caption = "Swarm timeline" if shared["kind"] == "review" else "Council timeline"
                                select = f"[...document.querySelectorAll('#workflow-steps button')].find(n => n.textContent === {json.dumps(caption)})"
                                await browser_expect(evaluate, "!!" + select)
                                await asyncio.to_thread(evaluate, select + ".click()")
                                await browser_expect(evaluate, "document.querySelector('#workflow-timeline').innerText.includes('Committed through #')")
                    return graph["steps"][step_id], timeline

    return asyncio.run(inspect())


@pytest.mark.parametrize("late_decision", [False, True], ids=["committed", "pending"])
async def test_workflow_terminal_follows_the_owner_and_recovers_a_lost_decision(shared_workspace, late_decision):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    root, home, viewer, store = shared_workspace
    source = root / "report.md"
    source.write_text("Draft\n")
    fixture = await WorkflowTools.load(root, {})
    definition = plan(fixture, [
        step("edit", PATCH, {"path": "report.md", "old_string": "Draft", "new_string": "Reviewed bytes"}),
        step("deliver", PRESENT, {"path": "report.md", "label": "Delivered report"}, needs=["edit"]),
    ])
    run = store.open(definition)["id"]
    offer = (await store.run(run, fixture))["steps"]["edit"]
    digest = offer["approval"]
    env = {**os.environ, "HOME": str(viewer), "TERM": "xterm-256color"}

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        socket_args = ["--socket", str(endpoint)]
        attach = [*CLI, "workflow", "attach", run, *socket_args]
        with local_host(root, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, root) as host:
                graph = await host.workflow_view(run)
                assert graph["state"] == "awaiting_approval"
                assert graph["plan"]["steps"][1]["needs"] == ["edit"]
                assert "request" not in graph["steps"]["edit"] and "inputs" not in graph["plan"]
                exact = await host.workflow_approval(run, "edit", digest, review=True)
                assert exact["request"] == offer["request"]
                with pytest.raises(HostError) as read_only:
                    await host.decide_workflow(run, "edit", digest, approved=True)
                assert read_only.value.error["code"] == "forbidden"
                await asyncio.to_thread(
                    run_terminal_case, attach, env,
                    [(b"read-only", b"a"), (b"+Reviewed bytes", b"\r"), (b"read-only", b"\x11")],
                    cwd=root, dimensions=(24, 80), line_input=False,
                )
                assert (await host.workflow_approval(run, "edit", digest))["state"] == "pending"

        with ExitStack() as listeners:
            listener_env = {**os.environ, "WAIRU_TEST_LATE_WORKFLOW_DECISION": str(int(late_decision))}
            process = listeners.enter_context(
                local_host(root, home, endpoint, command=(sys.executable, "-c", DROP_DECISION, "host"), env=listener_env),
            )
            async with ready_socket(process, endpoint, root):
                pass
            loop = asyncio.get_running_loop()

            async def restart_and_advance():
                listeners.close()
                replacement = listeners.enter_context(local_host(root, home, endpoint))
                async with ready_socket(replacement, endpoint, root):
                    next_offer = (await store.run(run, fixture))["steps"]["deliver"]
                    assert next_offer["state"] == "awaiting_approval" and source.read_text() == "Reviewed bytes\n"

            def advance_from_owner():
                asyncio.run_coroutine_threadsafe(restart_and_advance(), loop).result(timeout=15)
                return b"\x1b[B"

            async def finish():
                assert (await store.run(run, fixture))["state"] == "completed"
                source.write_text("Later workspace edit\n")

            def publish_from_owner():
                asyncio.run_coroutine_threadsafe(finish(), loop).result(timeout=15)
                return b""

            await asyncio.to_thread(
                run_terminal_case, attach, env,
                [(b"Awaiting approval", b"a"), (b"+Reviewed bytes", b"\t\r"),
                 (b"Approved edit", advance_from_owner), (b"journal #6", b"a"),
                 (b"Delivered report", b"\t\r"), (b"Approved deliver", publish_from_owner),
                 (b"Completed", b"l"), (b"Verified snapshot", b"\x11")],
                cwd=root, dimensions=(24, 80), line_input=False, visible=True,
            )
            assert (home / "decision-dropped").is_file()
            assert (home / "decision-read-pending").is_file() == late_decision
            assert not (home / "decision-repeated").exists()
            async with attach_host(endpoint, workspace=root) as host:
                [original] = [event for event in store._events(run)
                              if event["kind"] == "step.decided" and event["body"]["step"] == "edit"]
                replay = await host.decide_workflow(run, "edit", digest, approved=True)
                assert replay["decision_seq"] == original["seq"]
                with pytest.raises(HostError) as opposed:
                    await host.decide_workflow(run, "edit", digest, approved=False)
                assert opposed.value.error["code"] == "conflict"
                with pytest.raises(HostError) as wrong_step:
                    await host.workflow_approval(run, "deliver", digest, review=True)
                assert wrong_step.value.error["code"] == "not_found"
                child = await asyncio.to_thread(
                    subprocess.run, [*CLI, "workflow", "show", run, *socket_args],
                    env=env, cwd=root, capture_output=True, check=True, timeout=20,
                )
                assert json.loads(child.stdout)["state"] == "completed"
                child = await asyncio.to_thread(
                    subprocess.run,
                    [*CLI, "workflow", "approval", run, "edit", digest, *socket_args],
                    env=env, cwd=root, capture_output=True, check=True, timeout=20,
                )
                assert json.loads(child.stdout)["decision_seq"] == original["seq"]
                child = await asyncio.to_thread(
                    subprocess.run,
                    [*CLI, "workflow", "decide", run, digest, "approve", "--step", "edit", *socket_args],
                    env=env, cwd=root, capture_output=True, check=True, timeout=20,
                )
                assert json.loads(child.stdout)["decision_seq"] == original["seq"]
        with local_host(viewer, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, viewer) as host:
                with pytest.raises(HostError) as outside:
                    await host.workflow_view(run)
                assert outside.value.error["code"] == "not_found"
    assert not (viewer / ".local/share/wairu/journal").exists()


async def test_workflow_snapshot_pages_pin_the_exact_offer_to_its_connection(shared_workspace):
    root, home, _, store = shared_workspace
    old, new = "A\t" * 11_100, "B\t" * 11_100
    (root / "report.txt").write_text(old + "\n")
    fixture = await WorkflowTools.load(root, {})
    run = store.open(plan(fixture, [
        step("wide", PATCH, {"path": "report.txt", "old_string": old, "new_string": new}),
    ]))["id"]
    offer = (await store.run(run, fixture))["steps"]["wide"]
    digest = offer["approval"]
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(root, home, endpoint) as process:
            async with ready_socket(process, endpoint, root) as first, attach_host(endpoint) as second:
                scope = {"run_id": run, "step": "wide", "approval": digest}
                page = await first.call("workflow.approval.read", **scope)
                assert page["next_offset"] == 128 * 1024
                cursor = {"snapshot_id": page["snapshot_id"], "offset": page["next_offset"]}
                with pytest.raises(HostError) as foreign:
                    await second.call("workflow.view.page", **cursor)
                with pytest.raises(HostError) as wrong_kind:
                    await first.call("swarm.view.page", **cursor)
                assert foreign.value.error["code"] == wrong_kind.value.error["code"] == "snapshot_gone"
                with store._writer(run).claim(), pytest.raises(HostError) as busy:
                    await second.decide_workflow(run, "wide", digest, approved=True)
                assert busy.value.error["code"] == "busy"
                saved = await second.decide_workflow(run, "wide", digest, approved=False)
                assert (await second.workflow_approval(run, "wide", digest))["decision_seq"] == saved["decision_seq"]
                last = await first.call("workflow.view.page", **cursor)
                capture = json.loads(b64decode(page["data"]) + b64decode(last["data"]))
                assert capture["state"] == "pending" and capture["request"] == offer["request"]
                assert (await first.workflow_approval(run, "wide", digest, review=True))["state"] == "denied"
