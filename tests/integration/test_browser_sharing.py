"""Qualify scoped remote browser links through a local HTTPS tunnel fixture."""

import asyncio
import shutil
import ssl
import subprocess
from base64 import b64encode
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urldefrag, urlsplit
from uuid import uuid4

import pytest
from aiohttp import ClientSession, TCPConnector, web
from aiohttp.test_utils import TestServer

from tests.integration.test_browser_companion import (
    browser_bridge,
    browser_expect,
    open_browser,
    request,
)
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit.test_workflows import plan, step
from wairu.host import browser_grants
from wairu.host.browser_grants import BrowserGrants, share_address
from wairu.host.web import BrowserCompanion
from wairu.sessions.journal import SessionJournal
from wairu.sessions.live_response import (
    live_response_supported,
    publish_live_response,
    record_live_text,
)
from wairu.sessions.workflow_plan import PATCH
from wairu.sessions.workflows import Workflows, WorkflowTools


@pytest.mark.parametrize("origin", [
    "http://wairu.example", "https://wairu.example/subpath", "https://owner@wairu.example",
    "https://wairu.example?query", "https://wairu.example/#fragment", "https://wairu.example:0",
    "https://wairu.example\\api", "https://wairu.example\n",
    "https://wairu.example:", "https://[::1]extra",
])
def test_reject_non_origin_tunnel_configuration(origin):
    with pytest.raises(ValueError, match="HTTPS origin"):
        share_address(origin)


def test_grant_lifetime_uses_a_monotonic_deadline_and_lists_only_metadata(monkeypatch):
    now = [500, 1_000_000]
    monkeypatch.setattr(browser_grants, "monotonic", lambda: now[0])
    monkeypatch.setattr(browser_grants, "time", lambda: now[1])
    assert share_address("https://Wairu.Example:443/") == ("https://wairu.example", "wairu.example")
    registry = BrowserGrants()
    grant, secret = registry.issue("turn", uuid4().hex, "observer", 1)
    assert registry.authenticate(secret) is grant
    [public] = registry.list()
    assert public["expires_at"] == 1_000_060 and "fingerprint" not in public
    assert secret not in repr(registry._grants)
    now[:] = [560, 999_000]
    assert not registry.active(grant) and registry.authenticate(secret) is None
    assert registry.list() == []
    other, new_secret = registry.issue("turn", grant.record_id, "observer", 1)
    registry.revoke(other.id)
    assert not registry.active(other) and registry.authenticate(new_secret) is None


async def test_revoking_a_grant_discards_a_read_still_waiting_for_the_host(tmp_path, monkeypatch):
    companion = BrowserCompanion(tmp_path / "unused", tmp_path, control=False, share_origin="https://wairu.example")
    grant, secret = companion.grants.issue("turn", uuid4().hex, "observer", 1)
    reading, release = asyncio.Event(), asyncio.Event()

    async def held(request):
        reading.set()
        await release.wait()
        return web.json_response({"text": "Held transcript body"})

    monkeypatch.setattr(companion, "transcript", held)
    async with TestServer(companion.app(remote=True)) as server, ClientSession() as session:
        async def read():
            headers = {"Host": "wairu.example", "Authorization": "Bearer " + secret}
            async with session.get(server.make_url("/api/turns/" + grant.record_id), headers=headers) as response:
                assert response.status == 401
                assert b"Held transcript body" not in await response.read()

        task = asyncio.create_task(read())
        try:
            await asyncio.wait_for(reading.wait(), 3)
            companion.grants.revoke(grant.id)
        finally:
            release.set()
            await asyncio.wait_for(task, 3)


def _certificate(directory):
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("OpenSSL needed for the local TLS fixture")
    cert, key = directory / "relay.pem", directory / "relay.key"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True, timeout=20,
    )
    pub = subprocess.run([openssl, "x509", "-in", str(cert), "-pubkey", "-noout"],
                         capture_output=True, check=True, timeout=10).stdout
    der = subprocess.run([openssl, "pkey", "-pubin", "-outform", "DER"],
                         input=pub, capture_output=True, check=True, timeout=10).stdout
    return cert, key, b64encode(sha256(der).digest()).decode("ascii")


@asynccontextmanager
async def https_relay(directory):
    cert, key, pin = await asyncio.to_thread(_certificate, directory)
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert, key)
    client_context = ssl.create_default_context(cafile=str(cert))
    upstream = None

    def bind(port):
        nonlocal upstream
        upstream = port

    async with ClientSession(auto_decompress=False) as proxy:
        async def forward(request):
            if upstream is None:
                raise web.HTTPServiceUnavailable()
            headers = {key: value for key, value in request.headers.items()
                       if key.lower() not in {"connection", "transfer-encoding", "content-length"}}
            async with proxy.request(
                request.method, f"http://127.0.0.1:{upstream}{request.rel_url}",
                headers=headers, data=await request.read(), allow_redirects=False,
            ) as result:
                response_headers = {key: value for key, value in result.headers.items()
                                    if key.lower() not in {"connection", "transfer-encoding", "content-length"}}
                return web.Response(status=result.status, headers=response_headers, body=await result.read())

        app = web.Application(client_max_size=4096)
        app.router.add_route("*", "/{tail:.*}", forward)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_context).start()
            port = runner.addresses[0][1]
            async with ClientSession(connector=TCPConnector(ssl=client_context)) as user:
                yield f"https://127.0.0.1:{port}", pin, user, bind
        finally:
            await runner.cleanup()


@pytest.mark.skipif(not live_response_supported(), reason="Linux native live snapshots")
async def test_installed_browser_shares_exact_records_and_revokes_during_live_output(tmp_path):
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    turn = uuid4().hex
    for cursor, (kind, body) in enumerate([
        ("turn.opened", {"display_prompt": "Shareable opening.", "parent_session": "owner"}),
        ("attempt.started", {"completion": {"stream": True}}),
    ], 1):
        journal.append(
            stream=turn, workspace=str(tmp_path), parent="owner", category="coding",
            expected_tail=cursor - 1, command=str(cursor), kind=kind, body=body,
        )
    source = tmp_path / "report.md"
    source.write_text("Draft\n")
    tools = await WorkflowTools.load(tmp_path, {})
    workflows = Workflows(journal, tmp_path)
    run = workflows.open(plan(tools, [
        step("edit", PATCH, {"path": "report.md", "old_string": "Draft", "new_string": "Shared decision"}),
    ]))["id"]
    offer = (await workflows.run(run, tools))["steps"]["edit"]
    action = f"api/workflows/{run}/steps/edit/approvals/{offer['approval']}"
    with TemporaryDirectory(prefix="ws-share-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint) as listener:
            async with (
                ready_socket(listener, endpoint, tmp_path) as native,
                https_relay(tmp_path) as (origin, pin, client, bind),
                AsyncExitStack() as browser,
            ):
                with browser_bridge(tmp_path, endpoint, "--control", "--share-origin", origin, on_share=bind) as owner:
                    local_origin = owner.url.rstrip("/")
                    local_headers = {"Origin": local_origin}
                    local = await open_browser(browser, tmp_path, owner)
                    await browser_expect(local, "document.querySelector('#share-panel').hidden === false "
                                          "&& document.querySelector('#records').innerText.includes('Shareable opening')")
                    await asyncio.to_thread(local, "document.querySelector('#share-panel summary').click()")
                    await asyncio.to_thread(local, "document.querySelector('#share-form').requestSubmit()")
                    await browser_expect(local, "!!document.querySelector('#new-share-link')")
                    view_url = await asyncio.to_thread(local, "document.querySelector('#new-share-link').value")
                    reader = urldefrag(view_url)
                    assert reader.url == origin + "/"
                    access = await request(client, reader, "api/access")
                    assert access["scope"]["record_id"] == turn and access["scope"]["role"] == "observer"
                    assert not access["share_enabled"]
                    await request(client, reader, "api/turns", status=404)
                    await request(client, reader, f"api/turns/{turn}/plan", status=404)
                    await request(client, reader, f"api/turns/{turn}/jobs", status=404)
                    await request(client, reader, f"api/workflows/{run}", status=404)
                    await request(client, reader, "api/share/grants", status=404)
                    await request(client, reader, "api/access", headers={"Sec-Fetch-Site": "cross-site"}, status=403)
                    await request(client, reader, "api/access", headers={"Host": urlsplit(owner.url).netloc}, status=403)
                    await request(client, reader, "api/access", headers={"Origin": "https://elsewhere.example"}, status=403)
                    await request(client, owner._replace(url=reader.url), "api/access", status=401)
                    await request(client, reader._replace(url=owner.url), "api/access", status=401)
                    await request(client, reader, f"api/turns/{turn}/approvals/" + "0" * 64, status=403,
                                  method="POST", data={}, headers={"Origin": origin})
                    page = await request(client, reader, f"api/turns/{turn}")
                    assert "prompt_receipts" not in page and "prompt_target" not in page
                    await request(client, reader, f"api/turns/{turn}/prompts", status=404,
                                  method="POST", data={}, headers={"Origin": origin})
                    assert (await request(client, reader, "", auth=False, headers={
                        "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document",
                    })).startswith(b"<!doctype html>")

                    payload = {"kind": "workflow", "record_id": run, "role": "controller", "minutes": 60}
                    controlled = await request(client, owner, "api/share/grants", method="POST", data=payload,
                                               headers=local_headers, status=201)
                    controller = urldefrag(controlled["link"])
                    exact = await request(client, controller, action)
                    assert exact["request"] == offer["request"] and "review" in exact
                    native_offer = await native.workflow_approval(run, "edit", offer["approval"], review=True)
                    assert native_offer["request"] == exact["request"]
                    copy = await request(client, owner, "api/share/grants", method="POST", data=payload,
                                         headers=local_headers, status=201)
                    decision = {**exact["review"], "approved": True}
                    await request(client, urldefrag(copy["link"]), action, method="POST", data=decision,
                                  headers={"Origin": origin}, status=409)
                    assert source.read_text() == "Draft\n"
                    remote_home = tmp_path / "remote-control"
                    remote_home.mkdir()
                    chrome_pin = "--ignore-certificate-errors-spki-list=" + pin
                    remote = await open_browser(browser, remote_home, controller, chrome_pin)
                    await browser_expect(remote, "document.querySelector('#workflow-steps').innerText.includes('awaiting approval')")
                    await asyncio.to_thread(remote, "document.querySelector('#approval-list button').click()")
                    await browser_expect(remote, "document.querySelector('#approval-detail').innerText.includes('+Shared decision')")
                    await asyncio.to_thread(remote, "document.querySelector('.approval-actions button').click()")
                    await browser_expect(remote, "document.querySelector('#notice').innerText.includes('Approval recorded')")
                    saved = await native.workflow_approval(run, "edit", offer["approval"])
                    assert saved["state"] == "approved" and source.read_text() == "Draft\n"
                    receipt = await request(client, controller, action, method="POST", data=decision, headers={"Origin": origin})
                    assert receipt == saved
                    assert (await workflows.run(run, tools))["state"] == "completed"
                    assert source.read_bytes() == b"Shared decision\n"

                    remote_home = tmp_path / "remote-reader"
                    remote_home.mkdir()
                    observe = await open_browser(browser, remote_home, reader, chrome_pin)
                    await browser_expect(observe, "document.querySelector('#workspace-rail').hidden && location.hash === ''")
                    async with publish_live_response(journal.path, turn, 2):
                        record_live_text("Active work is still streaming.")
                        await browser_expect(observe, "document.querySelector('#live-text').innerText.includes('still streaming')")
                        await browser_expect(local, "document.querySelector('#live-text').innerText.includes('still streaming')")
                        assert await asyncio.to_thread(observe,
                            "document.querySelector('[data-view=plan]').hidden"
                            " && document.querySelector('[data-view=jobs]').hidden"
                            " && !document.querySelector('[data-view=diff]').hidden")
                        await asyncio.to_thread(local, "document.querySelector('#active-shares button').click()")
                        await browser_expect(observe, "document.querySelector('#connection').innerText === 'Access ended'")
                        assert await asyncio.to_thread(observe,
                            "!sessionStorage.getItem('wairu.companion') && document.querySelector('#live').hidden "
                            "&& document.querySelector('#records').childElementCount === 0",
                        )
                        await request(client, reader, f"api/turns/{turn}", status=401)
                        assert "still streaming" in (await request(client, owner, f"api/turns/{turn}"))["live"]["text"]
                        assert (await request(client, controller, f"api/workflows/{run}"))["state"] == "completed"

                with browser_bridge(tmp_path, endpoint, "--share-origin", origin, on_share=bind) as successor:
                    assert (await request(client, successor, "api/share/grants"))["grants"] == []
                    await request(client, controller, f"api/workflows/{run}", status=401)
                    await request(client, successor, "api/share/grants", method="POST", data=payload,
                                  headers={"Origin": successor.url.rstrip("/")}, status=403)
