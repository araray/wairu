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
from urllib.parse import urldefrag, urlsplit
from urllib.request import urlopen
from uuid import uuid4

import pytest
from aiohttp import ClientSession

from tests.integration.test_coding_recovery import PROMPT
from tests.integration.test_coding_recovery import workspace as coding_workspace
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_interactive_coding import (
    FIRST_STEER,
    _complete,
    _eventually,
    _pending,
    _seed_conversation,
    _start,
    _stop,
)
from tests.integration.test_spec_workflows import incomplete_spec_close_fixture
from tests.unit.test_workflows import plan, step
from wairu.sessions.journal import SessionJournal
from wairu.sessions.live_response import (
    publish_live_response,
    publish_mcp_progress,
    record_live_text,
)
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.session_plans import change_plan
from wairu.sessions.workflow_plan import PATCH, PRESENT
from wairu.sessions.workflows import Workflows, WorkflowTools

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
workspace = coding_workspace
_ENTRY = Path(sys.executable).with_name("wairu")


@contextmanager
def browser_bridge(workspace_path, endpoint, *flags, on_share=None, config=None):
    assert _ENTRY.is_file(), "Install Wairu in the test environment"
    config_args = ["--config", str(config)] if config is not None else []
    with subprocess.Popen(
        [str(_ENTRY), *config_args, "web", "--socket", str(endpoint), *flags], cwd=workspace_path,
        env={**os.environ, "HOME": str(workspace_path)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
    ) as process:
        try:
            readable, _, _ = select.select([process.stdout], [], [], 15)
            assert readable, "Browser companion did not listen"
            link = process.stdout.readline().decode().strip()
            if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+/#[a-f0-9]{64}", link):
                pytest.fail("Browser companion did not announce a valid loopback link")
            if on_share is not None:
                assert select.select([process.stdout], [], [], 5)[0], "Tunnel upstream was not announced"
                match = re.fullmatch(r"Tunnel upstream http://127\.0\.0\.1:([0-9]+) for https://[^ ]+",
                                     process.stdout.readline().decode().strip())
                assert match, "Tunnel upstream announcement differs from the expected format"
                on_share(int(match.group(1)))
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
def chrome_tab(home, link, *flags, downloads=None):
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    websocket = pytest.importorskip("websocket")
    if chrome is None:
        pytest.skip("Chrome or Chromium required")
    profile = home / "chrome"
    profile.mkdir()
    env = {**os.environ, "HOME": str(profile), "XDG_CONFIG_HOME": str(profile), "XDG_CACHE_HOME": str(profile)}
    # Keep Chrome's singleton socket inside the fixture while giving it a short Unix socket address.
    if sys.platform.startswith("linux") and Path("/proc/self/cwd").is_dir():
        env["TMPDIR"] = "/proc/self/cwd"
    startup_log = home / "chrome.log"
    with startup_log.open("wb") as log, subprocess.Popen(
        [chrome, "--headless", "--disable-gpu", "--no-first-run", "--disable-background-networking", "--no-proxy-server",
         "--remote-debugging-port=0", "--user-data-dir=" + str(profile), *flags, "about:blank"],
        cwd=profile, env=env, stdout=subprocess.DEVNULL, stderr=log,
    ) as process:
        try:
            def connect():
                if (code := process.poll()) is not None:
                    with startup_log.open("rb") as diagnostic:
                        diagnostic.seek(max(0, startup_log.stat().st_size - 2048))
                        detail = diagnostic.read().decode(errors="replace").strip()
                    pytest.fail(f"Chrome exited with {code} before opening DevTools.\n{detail}")
                try:
                    port = int((profile / "DevToolsActivePort").read_text().splitlines()[0])
                    with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as reply:
                        page = next(row for row in json.load(reply) if row["type"] == "page")
                    return websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=3)
                except (OSError, ValueError, IndexError, StopIteration, websocket.WebSocketException):
                    return None

            client = eventually(connect, timeout=25)
            with closing(client):
                client.settimeout(20)
                sequence = 0

                def call(method, **params):
                    nonlocal sequence
                    sequence += 1
                    client.send(json.dumps({"id": sequence, "method": method, "params": params}))
                    try:
                        while (message := json.loads(client.recv())).get("id") != sequence:
                            pass
                    except websocket.WebSocketTimeoutException:
                        pytest.fail(f"Chrome timed out on {method}. See {home / 'chrome.log'}.")
                    assert "error" not in message
                    return message["result"]

                def evaluate(expression):
                    reply = call("Runtime.evaluate", expression=expression, returnByValue=True)
                    assert "exceptionDetails" not in reply
                    return reply["result"].get("value")

                if downloads is not None:
                    call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(downloads))
                call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
                call("Page.navigate", url=link.geturl())
                authority = json.dumps(urlsplit(link.url).netloc)
                eventually(lambda: evaluate(f"location.host === {authority} && document.readyState === 'complete'"
                                            " && !!document.getElementById('connection')"), timeout=25)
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


async def open_browser(stack, root, link, *flags, downloads=None):
    tab = chrome_tab(root, link, *flags, downloads=downloads)
    evaluate = await asyncio.to_thread(tab.__enter__)
    stack.push_async_callback(asyncio.to_thread, tab.__exit__, None, None, None)
    return evaluate


async def browser_expect(evaluate, expression):
    await asyncio.to_thread(eventually, lambda: evaluate(expression))


async def test_browser_renders_saved_spec_verdict_after_a_passing_shell_check(tmp_path):
    turn = uuid4().hex
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    for seq, kind, body in (
        (1, "turn.opened", {"parent_session": "owner", "display_prompt": "Verify a specification."}),
        (2, "turn.closed", incomplete_spec_close_fixture()),
    ):
        journal.append(stream=turn, workspace=str(tmp_path), parent="owner", category="coding",
                       expected_tail=seq - 1, command=str(seq), kind=kind, body=body)
    with TemporaryDirectory(prefix="ws-spec-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint, "--read-only") as listener:
            async with ready_socket(listener, endpoint, tmp_path), ClientSession() as session, AsyncExitStack() as browser:
                with browser_bridge(tmp_path, endpoint) as link:
                    evaluate = await open_browser(browser, tmp_path, link)
                    await browser_expect(evaluate, "document.querySelector('#records').innerText.includes('1/2 checked · incomplete')")
                    text = await asyncio.to_thread(evaluate, "document.querySelector('#records').innerText")
                    assert "Required shell check passed" in text and "Spec inputs verified" in text
                    page = await request(session, link, "api/turns/" + turn)
                    [closed] = [row for row in page["records"] if row["kind"] == "turn.closed"]
                    assert closed["spec_verification"]["task_completion"]["observed"] == {"total": 2, "completed": 1}
                    assert page["control"] is False and "sha256" not in json.dumps(closed["spec_verification"])


async def test_browser_steers_an_attached_lite_turn(workspace, monkeypatch):
    monkeypatch.setenv("HOME", str(workspace))
    _seed_conversation(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
    (workspace / "steer-approval").touch()
    (workspace / "verify.py").write_text("print('file checked')\n")
    profile = ["run", "--engine", "lite", "--no-tui", "--session", "owner", "--record-turns"]
    owner, _, output = _start(workspace, profile, initial=True)
    try:
        turn = await asyncio.to_thread(_eventually, owner, output, lambda: _pending(workspace))
        [approval] = turn.pending_approval_requests()
        route = "api/turns/" + turn.id
        steer = route + "/steering"
        action = route + "/approvals/" + approval["request_id"]
        with TemporaryDirectory(prefix="ws-steer-") as directory:
            endpoint = Path(directory) / "host.sock"
            with local_host(workspace, workspace, endpoint) as listener:
                async with ready_socket(listener, endpoint, workspace), ClientSession() as session:
                    with browser_bridge(workspace, endpoint, "--control") as link:
                        page = await request(session, link, route)
                        historical = await request(session, link, route + "?after=0&through=" + str(page["through_seq"]))
                        assert "steering" not in historical
                        review = await request(session, link, action)
                        origin = {"Origin": link.url.rstrip("/")}
                        maximum = page["steering"]["max_bytes"]
                        suffix_bytes = maximum - len(FIRST_STEER) - 1
                        correction = FIRST_STEER + "\n" + "é" * (suffix_bytes // 2) + "!" * (suffix_bytes % 2)
                        assert len(correction.encode()) == maximum
                        post = {key: page["steering"][key] for key in ("at", "tag")}
                        post.update(command_id=uuid4().hex, text=correction)
                        await request(session, link, steer, method="POST", headers=origin,
                                      data={**post, "text": correction + "!"}, status=400)
                        receipt = await request(session, link, steer, method="POST", headers=origin, data=post)
                        assert receipt["state"] == "queued" and "text" not in receipt
                        assert await request(session, link, action) == review
                        await request(session, link, action, method="POST", headers=origin,
                                      data={**review["review"], "approved": True})
                        exit_code, result, error = await asyncio.to_thread(output.get, True, 30)
                        assert exit_code == 0 and "Verified the edit." in result, (result, error)
                        stored = await request(session, link, steer + "/" + post["command_id"])
                        assert stored["state"] == "delivered" and stored["step"] == 2
                        closed = await request(session, link, route)
                        assert "steering" not in closed
                        settled = [entry["text"] for row in closed["records"] for entry in row.get("steering", [])]
                        assert settled == [correction]
        assert (workspace / "steered-feedback").exists()
    finally:
        await asyncio.to_thread(_stop, owner, output)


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
                    assert "steering" not in await request(session, control, route)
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
                        evaluate = await open_browser(browser, root, control)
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


async def test_browser_denial_sends_only_the_reviewed_reason(workspace):
    if not (shutil.which("google-chrome") or shutil.which("chromium")):
        pytest.skip("Chrome or Chromium required")
    reason = "Keep the fixture unchanged for the independent check."
    (workspace / "deny-patch").touch()
    (workspace / "denial-reason").write_text(reason)
    profile = ["run", "--engine", "lite", "--no-tui"]
    owner, _, output = _start(workspace, [*profile, "--record-turns", "--session", "owner"], initial=True)
    try:
        turn = await asyncio.to_thread(_eventually, owner, output, lambda: _pending(workspace))
    finally:
        await asyncio.to_thread(_stop, owner, output)
    [pending] = turn.pending_approval_requests()
    action = f"api/turns/{turn.id}/approvals/{pending['request_id']}"
    root = workspace.resolve()
    with TemporaryDirectory(prefix="ws-deny-") as directory:
        endpoint = Path(directory) / "host.sock"
        async with ClientSession() as session, AsyncExitStack() as browser:
            with local_host(root, root, endpoint) as listener:
                async with ready_socket(listener, endpoint, root):
                    pass
                with browser_bridge(root, endpoint) as viewer, browser_bridge(root, endpoint, "--control") as control:
                    assert "denial_reason_supported" not in await request(session, viewer, action)
                    offer = await request(session, control, action)
                    assert offer["denial_reason_supported"]
                    evaluate = await open_browser(browser, root, control)
                    await browser_expect(evaluate, "!!document.querySelector('#approval-list button')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#approval-list button').click()")
                    await browser_expect(evaluate, "!!document.querySelector('#approval-detail input')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#approval-detail input').value = " + json.dumps(reason))
                    await asyncio.to_thread(evaluate, "[...document.querySelectorAll('#approval-detail button')]"
                                                       ".find(b => b.textContent.startsWith('Deny')).click()")
                    await browser_expect(evaluate, "document.querySelector('#notice').innerText.includes('Denial recorded')")
                    receipt = await request(session, viewer, action)
                    assert receipt["approved"] is False and reason not in json.dumps(receipt)
                    assert "Edit was denied." in await asyncio.to_thread(
                        _complete, root, [*profile, "--resume-turn", turn.id],
                    )
    turn.load()
    key = turn.call_key(1, "patch_file")
    assert turn.approvals[key]["denial_reason"] == turn.results[key]["result"]["denial_reason"] == reason
    assert key not in turn.effects and (root / "answer.py").read_text() == "value = 1\n"


async def test_browser_keeps_unsettled_text_and_mcp_progress_outside_the_journal(tmp_path):
    turn = uuid4().hex
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

    def append(sequence, kind, body):
        journal.append(
            stream=turn, workspace=str(tmp_path), parent="owner", category="coding",
            expected_tail=sequence - 1, command=str(sequence), kind=kind, body=body,
        )

    append(1, "turn.opened", {"parent_session": "owner", "display_prompt": "Saved opening."})
    append(2, "attempt.started", {"completion": {"stream": True}})
    route = "api/turns/" + turn
    with TemporaryDirectory(prefix="ws-live-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint, "--read-only") as listener:
            async with ready_socket(listener, endpoint, tmp_path), ClientSession() as session, AsyncExitStack() as browser:
                with browser_bridge(tmp_path, endpoint) as link:
                    evaluate = await open_browser(browser, tmp_path, link)
                    await browser_expect(evaluate, "document.querySelector('#live-heading').innerText.includes('Waiting')")
                    async with publish_live_response(journal.path, turn, 2):
                        record_live_text("<think>hidden chain</think>Visible <script>literal</script> draft")
                        await browser_expect(evaluate, "document.querySelector('#live-text').innerText.includes('Visible')")
                        assert await asyncio.to_thread(evaluate,
                            "document.querySelector('#live-text').textContent === 'Visible <script>literal</script> draft' "
                            "&& document.querySelector('#live-text').childElementCount === 0 "
                            "&& !document.querySelector('#records').innerText.includes('draft')",
                        )
                        page = await request(session, link, route)
                        assert page["live"]["attempt_seq"] == 2
                        assert "hidden chain" not in json.dumps(page)
                        assert "live" not in await request(session, link, route + "?after=0&through=1")
                        append(3, "attempt.settled", {})
                        await browser_expect(evaluate, "document.querySelector('#live').hidden")
                    append(4, "effect.started", {"step": 0, "call_id": "call", "proof": {"mcp_contract": "contract"}})
                    async with publish_mcp_progress(journal.path, turn, 4, "index.search") as update:
                        assert update is not None
                        update(2, 4)
                        await browser_expect(evaluate, "document.querySelector('#live-heading').innerText === 'index.search · 2 / 4'")
                        update(3, 4)
                        await browser_expect(evaluate, "document.querySelector('#live-heading').innerText === 'index.search · 3 / 4'")
                        append(5, "turn.closed", {"response": "Saved final response."})
                        await browser_expect(evaluate,
                            "document.querySelector('#live').hidden && document.querySelector('#records').innerText.includes('Saved final response.')",
                        )
                    assert [event["kind"] for event in journal.replay(str(tmp_path), "coding", turn)] == [
                        "turn.opened", "attempt.started", "attempt.settled", "effect.started", "turn.closed",
                    ]


async def test_browser_reviews_and_follows_workflow_steps_and_artifacts(tmp_path):
    source = tmp_path / "report.md"
    source.write_text("Draft\n")
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    store = Workflows(journal, tmp_path)
    tools = await WorkflowTools.load(tmp_path, {})
    records = [
        step("edit", PATCH, {"path": "report.md", "old_string": "Draft", "new_string": "Reviewed bytes"}),
        step("deliver", PRESENT, {"path": "report.md", "label": "Delivered report"}, needs=["edit"]),
    ]
    workflow = store.open(plan(tools, records))["id"]
    first = (await store.run(workflow, tools))["steps"]["edit"]
    foreign = tmp_path / "another"
    foreign.mkdir()
    foreign_tools = await WorkflowTools.load(foreign, {})
    unrelated = Workflows(journal, foreign).open(plan(foreign_tools, [records[0]]))["id"]

    route = "api/workflows/" + workflow
    approval = route + "/steps/edit/approvals/" + first["approval"]
    with TemporaryDirectory(prefix="ws-flow-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint) as listener:
            async with ready_socket(listener, endpoint, tmp_path) as observer, ClientSession() as session, AsyncExitStack() as browser:
                with browser_bridge(tmp_path, endpoint) as viewer, browser_bridge(tmp_path, endpoint, "--control") as controller:
                    listing = await request(session, viewer, "api/workflows")
                    assert [row["id"] for row in listing["streams"]] == [workflow]
                    await request(session, viewer, "api/workflows/" + unrelated, status=404)
                    graph = await request(session, viewer, route)
                    assert graph["plan"]["steps"][1]["needs"] == ["edit"]
                    assert "request" not in graph["steps"]["edit"]
                    assert "review" not in await request(session, viewer, approval)
                    offer = await request(session, controller, approval)
                    assert offer["request"] == first["request"]
                    decision = {**offer["review"], "approved": True}
                    with_viewer = {"Origin": viewer.url.rstrip("/")}
                    with_control = {"Origin": controller.url.rstrip("/")}
                    await request(session, viewer, approval, method="POST", data=decision, headers=with_viewer, status=403)
                    wrong = approval.replace("/steps/edit/", "/steps/deliver/")
                    await request(session, controller, wrong, method="POST", data=decision, headers=with_control, status=409)
                    evaluate = await open_browser(browser, tmp_path, controller)
                    await browser_expect(evaluate, "document.querySelector('#connection').textContent.startsWith('Connected')")
                    await asyncio.to_thread(evaluate, "document.querySelector('[data-scope=workflows]').click()")
                    await browser_expect(evaluate, "document.querySelector('#workflow-steps').innerText.includes('Depends on edit')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#approval-list button').click()")
                    await browser_expect(evaluate, "document.querySelector('#approval-detail').innerText.includes('+Reviewed bytes')")
                    await asyncio.to_thread(evaluate, "document.querySelector('.approval-actions button').click()")
                    await browser_expect(evaluate, "document.querySelector('#notice').innerText.includes('Approval recorded')")
                    receipt = await observer.workflow_approval(workflow, "edit", first["approval"])
                    assert receipt["state"] == "approved" and source.read_text() == "Draft\n"
                    assert await request(session, controller, approval, method="POST", data=decision, headers=with_control) == receipt

                    next_offer = (await store.run(workflow, tools))["steps"]["deliver"]
                    await browser_expect(evaluate, "document.querySelector('#approval-list').innerText.includes('deliver')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#approval-list button').click()")
                    await browser_expect(evaluate, "!!document.querySelector('.approval-actions button')")
                    await asyncio.to_thread(evaluate, "document.querySelector('.approval-actions button').click()")
                    await browser_expect(evaluate, "document.querySelector('#approval-list').childElementCount === 0")
                    assert (await observer.workflow_approval(workflow, "deliver", next_offer["approval"]))["state"] == "approved"
                    assert (await store.run(workflow, tools))["state"] == "completed"
                    await browser_expect(evaluate, "document.querySelector('#turn-state').innerText.includes('completed')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#workflow-views [data-view=artifacts]').click()")
                    await browser_expect(evaluate, "document.querySelector('#inspector').innerText.includes('Delivered report')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#inspector li button').click()")
                    await browser_expect(evaluate, "document.querySelector('.artifact-view').innerText.includes('Reviewed bytes')")
                    assert source.read_bytes() == b"Reviewed bytes\n"
                    assert await asyncio.to_thread(evaluate, "location.search.startsWith('?workflow=') && location.hash === ''")
