"""Exercise the installed browser bridge, real journal and native approvals."""

import asyncio
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
from base64 import b64decode
from contextlib import AsyncExitStack, closing, contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urldefrag
from urllib.request import urlopen

import pytest
from aiohttp import ClientSession

from tests.integration.test_coding_recovery import PROMPT
from tests.integration.test_coding_recovery import workspace as coding_workspace
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_interactive_coding import (
    _complete,
    _eventually,
    _pending,
    _start,
    _stop,
)
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.session_plans import change_plan

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
workspace = coding_workspace
_ENTRY = Path(sys.executable).with_name("wairu")


@contextmanager
def browser_bridge(workspace_path, endpoint, *flags):
    assert _ENTRY.is_file(), "Install Wairu in the test environment"
    with subprocess.Popen(
        [str(_ENTRY), "web", "--socket", str(endpoint), *flags], cwd=workspace_path,
        env={**os.environ, "HOME": str(workspace_path)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as process:
        try:
            readable, _, _ = select.select([process.stdout], [], [], 15)
            assert readable, "Browser companion did not listen"
            link = process.stdout.readline().decode().strip()
            if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+/#[a-f0-9]{64}", link):
                pytest.fail("Browser companion did not announce a valid loopback link")
            yield urldefrag(link)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


async def request(session, link, route, *, method="GET", data=None, headers=None, status=200, auth=True):
    outgoing = {"Authorization": "Bearer " + link.fragment} if auth else {}
    outgoing.update(headers or {})
    async with session.request(method, link.url + route, json=data, headers=outgoing) as response:
        assert response.status == status
        assert response.headers["Cache-Control"] == "no-store"
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
        raw = await response.read()
        if link.fragment.encode() in raw:
            pytest.fail("HTTP body contains the bootstrap token")
        return json.loads(raw) if response.content_type == "application/json" else raw


@contextmanager
def chrome_tab(home, link):
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    websocket = pytest.importorskip("websocket")
    if chrome is None:
        pytest.skip("Chrome or Chromium required")
    profile = home / "chrome"
    profile.mkdir()
    env = {**os.environ, "HOME": str(profile), "XDG_CONFIG_HOME": str(profile), "XDG_CACHE_HOME": str(profile)}
    with subprocess.Popen(
        [chrome, "--headless", "--disable-gpu", "--no-first-run", "--disable-background-networking",
         "--remote-debugging-port=0", "--user-data-dir=" + str(profile), "about:blank"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            def connect():
                assert process.poll() is None, "Chrome exited before opening DevTools"
                try:
                    port = int((profile / "DevToolsActivePort").read_text().splitlines()[0])
                    with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as reply:
                        page = next(row for row in json.load(reply) if row["type"] == "page")
                    return websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=3)
                except (OSError, ValueError, IndexError, StopIteration, websocket.WebSocketException):
                    return None

            client = eventually(connect, timeout=10)
            with closing(client):
                sequence = 0

                def call(method, **params):
                    nonlocal sequence
                    sequence += 1
                    client.send(json.dumps({"id": sequence, "method": method, "params": params}))
                    while (message := json.loads(client.recv())).get("id") != sequence:
                        pass
                    assert "error" not in message
                    return message["result"]

                def evaluate(expression):
                    reply = call("Runtime.evaluate", expression=expression, returnByValue=True)
                    assert "exceptionDetails" not in reply
                    return reply["result"].get("value")

                call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
                call("Page.navigate", url=link.geturl())
                yield evaluate
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def eventually(check, *, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.04)
    pytest.fail("Expected companion state did not appear")


def approve_in_chrome(evaluate):
    eventually(lambda: evaluate("document.querySelector('#records')?.innerText.includes('Read the file')"))
    assert evaluate("location.hash === ''")
    assert evaluate("document.documentElement.scrollWidth <= innerWidth")
    eventually(lambda: evaluate("!!document.querySelector('#approval-list button')"))
    evaluate("document.querySelector('#approval-list button').click()")
    eventually(lambda: evaluate("document.querySelector('#approval-detail')?.innerText.includes('+value = 2')"))
    evaluate("[...document.querySelectorAll('#approval-detail button')].find(b => b.textContent.startsWith('Approve')).click()")
    eventually(lambda: evaluate("document.querySelector('#notice').innerText.includes('Approval recorded')"))
    evaluate("document.querySelector('[data-view=diff]').click()")
    eventually(lambda: evaluate("document.querySelector('#inspector')?.innerText.includes('+value = 2')"))


@pytest.mark.parametrize("approval_ui", ["http", "chrome"])
async def test_browser_companion_observes_exact_receipts_and_survives_host_restart(workspace, approval_ui):
    if approval_ui == "chrome" and not (shutil.which("google-chrome") or shutil.which("chromium")):
        pytest.skip("Chrome or Chromium required")
    script = workspace / "verify.py"
    script.write_text(script.read_text() + 'print("x " * 9000 + "end of artifact")\n')
    profile = ["run", "--engine", "lite", "--no-tui"]
    owner, _, output = _start(workspace, [*profile, "--record-turns", "--session", "owner"], initial=True)
    try:
        turn = await asyncio.to_thread(_eventually, owner, output, lambda: _pending(workspace))
    finally:
        await asyncio.to_thread(_stop, owner, output)

    [pending] = turn.pending_approval_requests()
    route = "api/turns/" + turn.id
    action = route + "/approvals/" + pending["request_id"]
    root = workspace.resolve()
    with TemporaryDirectory(prefix="ws-web-") as directory:
        endpoint = Path(directory) / "host.sock"
        async with ClientSession() as session, AsyncExitStack() as browser:
            with local_host(root, root, endpoint) as listener:
                async with ready_socket(listener, endpoint, root):
                    pass
                with browser_bridge(root, endpoint) as viewer, browser_bridge(root, endpoint, "--control") as control:
                    assert (await request(session, viewer, "", auth=False)).startswith(b"<!doctype html>")
                    for asset in ("app.js", "styles.css"):
                        assert await request(session, viewer, asset, auth=False)
                    await request(session, viewer, "api/turns", auth=False, status=401)
                    await request(session, viewer, "api/turns", headers={"Host": "wrong.test"}, status=403)
                    await request(session, viewer, "api/turns", headers={"Origin": "https://wrong.test"}, status=403)
                    await request(session, viewer, "api/turns", headers={"Sec-Fetch-Site": "cross-site"}, status=403)
                    assert (await request(session, viewer, "api/turns"))["control"] is False
                    assert (await request(session, control, "api/turns"))["control"] is True
                    page = await request(session, viewer, route)
                    assert page["records"][0]["text"] == PROMPT and page["pending"][0]["seq"] == pending["sequence"]
                    text = await request(session, viewer, route + "/text/1")
                    assert b64decode(text["base64"]).decode() == PROMPT
                    assert (await request(session, viewer, route + "/plan"))["state"] == "inactive"
                    diff = await request(session, viewer, route + "/diff")
                    assert diff["selected"]["state"] == "awaiting approval"
                    assert "+value = 2" in diff["selected"]["reviewed_diff"]
                    assert "review" not in await request(session, viewer, action)
                    review = await request(session, control, action)
                    assert review["arguments"]["path"] == "answer.py"
                    assert review["diff"] == diff["selected"]["reviewed_diff"]
                    decision = {**review["review"], "approved": True}
                    origin = {"Origin": control.url.rstrip("/")}
                    await request(session, control, action, method="POST", data=decision, status=403)
                    await request(session, viewer, action, method="POST", data=decision, status=403,
                                  headers={"Origin": viewer.url.rstrip("/")})
                    await request(session, control, action, method="POST", data={**decision, "at": decision["at"] + 1},
                                  headers=origin, status=409)
                    evaluate = None
                    if approval_ui == "chrome":
                        tab = chrome_tab(root, control)
                        evaluate = await asyncio.to_thread(tab.__enter__)
                        browser.push_async_callback(asyncio.to_thread, tab.__exit__, None, None, None)
                        await asyncio.to_thread(approve_in_chrome, evaluate)
                    committed = await request(session, control, action, method="POST", data=decision, headers=origin)
                    assert committed["approved"] is True
                    assert not (root / "checks").exists()
                    await request(session, control, action, method="POST", data={**decision, "approved": False},
                                  headers=origin, status=409)
                    listener.terminate()
                    await asyncio.to_thread(listener.wait, 10)
                    await request(session, viewer, route, status=503)
                    if evaluate:
                        await asyncio.to_thread(eventually, lambda: evaluate(
                            "document.querySelector('#connection').textContent === 'Disconnected'",
                        ))

                    with local_host(root, root, endpoint, "--read-only") as successor:
                        async with ready_socket(successor, endpoint, root) as second:
                            history = await request(session, viewer, route + "?after=" + str(page["next_after"]))
                            assert history["pending"] == []
                            assert [row["seq"] for row in history["records"]] == [committed["sequence"]]
                            assert (await second.call("interaction.read", turn_id=turn.id,
                                                      request_id=pending["request_id"]))["sequence"] == committed["sequence"]
                            await request(session, control, action, method="POST", data=decision, headers=origin, status=403)
                            if evaluate:
                                await asyncio.to_thread(eventually, lambda: evaluate(
                                    "document.querySelector('#connection').textContent === 'Connected · read-only'",
                                ))
                                assert await asyncio.to_thread(evaluate,
                                    "[...document.querySelectorAll('#records li strong')].filter(n => n.textContent === 'Approved').length === 1",
                                )

                            assert "Verified the edit." in await asyncio.to_thread(
                                _complete, root, [*profile, "--resume-turn", turn.id],
                            )
                            assert (root / "checks").read_text() == "file checked\n"
                            change_plan(turn.journal, str(root), "owner", "on")
                            assert (await request(session, viewer, route + "/plan"))["state"] != "inactive"
                            assert (await request(session, viewer, route + "/diff"))["selected"]["state"] == "applied"
                            catalog = await request(session, viewer, route + "/artifacts")
                            [item] = catalog["artifacts"]
                            artifact = route + "/artifacts/" + item["artifact_id"]
                            await request(session, viewer, artifact + "?expected=" + "0" * 64, status=409)
                            payload = BytesIO()
                            offset = 0
                            while offset is not None:
                                chunk = await request(session, viewer, artifact + f"?expected={item['sha256']}&offset={offset}")
                                payload.write(b64decode(chunk["base64"]))
                                offset = chunk["next_offset"]
                            assert payload.getvalue().endswith(b"end of artifact\n")
                            jobs = ProcessJobs(turn.journal, root, "owner")
                            job = jobs.start(["/bin/printf", "%s", "companions can read job output"], label="Fixture job")["job_id"]
                            await asyncio.to_thread(eventually, lambda: jobs.inspect(job)["state"] == "exited")
                            rows = (await request(session, viewer, route + "/jobs"))["jobs"]
                            assert any(row["id"] == job and row["label"] == "Fixture job" for row in rows)
                            job_output = await request(session, viewer, route + "/jobs/" + job)
                            assert b64decode(job_output["base64"]) == b"companions can read job output"
