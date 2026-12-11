"""Pause a live Darwin turn in Chrome and recover a lost reply after restart."""

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from threading import Event
from urllib.parse import urldefrag, urlsplit
from uuid import uuid4

import pytest
from aiohttp import ClientSession

from benchmarks import replacement
from tests.integration.test_browser_companion import browser_bridge, browser_expect, open_browser, request
from tests.integration.test_browser_sharing import https_relay
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_darwin_companion_pause import _CUT_PAUSE_REPLY
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script


async def test_browser_pause_survives_a_lost_reply_and_bridge_restart(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "project"
    workspace.mkdir()
    endpoint = tmp_path / "host.sock"
    launcher = str(Path(sys.executable).with_name("wairu"))
    provider = Script()
    entered, release = Event(), Event()
    evaluations = []

    def hold_response():
        entered.set()
        release.wait(120)
        return None

    def respond(body):
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Inspect the fixture.\n2. Report the result."
        evaluations.append(body)
        return hold_response if len(evaluations) == 1 else "Final Answer: Browser pause recovered."

    provider.answer = respond
    with replacement.serve(provider) as base:
        env, profile = profile_for(tmp_path, base)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_shared_pause = true\n"
                           "repl_shared_provider_retry = true\n")
        command = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "browser-pause-owner"]
        with Peer(command, env, workspace, 120, tmp_path / "owner.log") as owner:
            try:
                await asyncio.to_thread(owner.terminal, b"Enter sends")
                owner.send(b"Inspect the fixture and report the result.\r")
                assert await asyncio.to_thread(entered.wait, 45)
                [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                turn_id = turn["id"]
                path = f"api/turns/{turn_id}"
                fault = (sys.executable, "-B", "-c", _CUT_PAUSE_REPLY, "host")
                async with (ClientSession() as session, AsyncExitStack() as browser,
                            https_relay(tmp_path) as (origin, _, relay, bind)):
                    with local_host(workspace, env["HOME"], endpoint, command=fault, env=env) as listener:
                        async with ready_socket(listener, endpoint, workspace) as native:
                            with browser_bridge(workspace, endpoint, "--control", "--share-origin", origin, on_share=bind) as link:
                                page = await request(session, link, path)
                                at = page["through_seq"]
                                assert page["pause"]["state"] == "ready" and page["pause"]["review"]["at"] == at
                                old = await request(session, link, path + f"?after=0&through={at}")
                                assert "pause" not in old and "pause_control" not in old
                                proof = page["pause"]["review"]
                                post = {**proof, "at": at - 1, "command_id": uuid4().hex}
                                local_origin = {"Origin": link.url.rstrip("/")}
                                await request(session, link, path + "/pause", method="POST", data=post,
                                              headers=local_origin, status=409)
                                grant = await request(session, link, "api/share/grants", method="POST", headers=local_origin,
                                                      data={"kind": "turn", "record_id": turn_id, "role": "controller",
                                                            "minutes": 5}, status=201)
                                share = urldefrag(grant["link"])
                                remote = await request(relay, share, path)
                                assert "pause" not in remote and "pause_control" not in remote
                                await request(relay, share, path + "/pause", method="POST", data=post,
                                              headers={"Origin": origin}, status=404)
                                await request(relay, share, path + "/provider-retry", status=404)
                                assert (await native.pause_target(turn_id))["state"] == "ready"
                                with browser_bridge(workspace, endpoint) as viewer:
                                    read = await request(session, viewer, path)
                                    assert read["pause"] == {"state": "ready"} and read["pause_control"] is False
                                    await request(session, viewer, path + "/pause", method="POST", data=post,
                                                  headers={"Origin": viewer.url.rstrip("/")}, status=403)
                                evaluate = await open_browser(browser, tmp_path, link)
                                await browser_expect(evaluate, "document.querySelector('#turn-pause button')"
                                                     "?.textContent === 'Pause turn'")
                                await asyncio.to_thread(evaluate, "document.querySelector('#turn-pause button').click()")
                                await browser_expect(evaluate, "document.querySelector('#notice').innerText.includes('Host unavailable')")
                                saved = await asyncio.to_thread(evaluate, f"JSON.parse(sessionStorage.getItem('wairu.pause.{turn_id}'))")
                                assert saved["at"] == at and saved["tag"] == proof["tag"]
                                port = str(urlsplit(link.url).port)
                            assert listener.poll() == 84
                    await asyncio.to_thread(owner.terminal, b"Darwin turn paused. Use /recovery")
                    assert len(evaluations) == 1 and not release.is_set()
                    release.set()
                    with local_host(workspace, env["HOME"], endpoint, command=(launcher, "host"), env=env) as listener:
                        async with ready_socket(listener, endpoint, workspace) as native:
                            with browser_bridge(workspace, endpoint, "--control", "--port", port) as link:
                                receipt_path = f"{path}/pause/{saved['command_id']}"
                                paused = await request(session, link, receipt_path)
                                assert paused["state"] == "paused" and paused["at"] == at
                                new_location = f"{link.url}?turn={turn_id}&reattach=1#{link.fragment}"
                                await asyncio.to_thread(evaluate, f"void setTimeout(() => location.assign({json.dumps(new_location)}), 0)")
                                await browser_expect(evaluate, "document.querySelector('#turn-pause button')"
                                                     "?.textContent === 'Retry the same pause'")
                                await asyncio.to_thread(evaluate, "document.querySelector('#turn-pause button').click()")
                                await browser_expect(evaluate, f"!sessionStorage.getItem('wairu.pause.{turn_id}')")
                                assert await request(session, link, receipt_path) == paused
                                await browser_expect(evaluate, "document.querySelector('#turn-pause')"
                                                     ".innerText.includes('Turn paused')")
                                owner.send(b"/resume-turn\r")
                                await asyncio.to_thread(owner.terminal, b"Darwin model attempt 2 is unconfirmed")
                                assert len(evaluations) == 1
                                retry_path = path + "/provider-retry"
                                await asyncio.to_thread(evaluate, "document.querySelector('[data-view=recovery]').click()")
                                await browser_expect(evaluate, "document.querySelector('#inspector').innerText.includes('Model attempt 2')")
                                recovery = await request(session, link, retry_path)
                                review = recovery["reviews"]["plain"]
                                assert recovery["attempt"] == 2 and recovery["phase"] == "think"
                                assert "timeout" not in recovery["reviews"]
                                await request(session, link, retry_path, method="POST",
                                              data={**review, "at": review["at"] - 1},
                                              headers={"Origin": link.url.rstrip("/")}, status=409)
                                await asyncio.to_thread(evaluate, """
                                    window.realFetch = window.fetch;
                                    window.fetch = async (...args) => {
                                      const response = await window.realFetch(...args);
                                      if (response.ok && args[0].endsWith('/provider-retry') && args[1].method === 'POST') {
                                        window.fetch = window.realFetch;
                                        throw Error('Fixture dropped the authorization reply');
                                      }
                                      return response;
                                    };
                                    document.querySelector('#inspector .approval-actions button').click();
                                """)
                                await browser_expect(evaluate, "document.querySelector('#inspector .approval-actions')"
                                                     ".innerText.includes('Retry the same authorization')")
                                saved_retry = await native.provider_retry_receipt(turn_id, at=review["at"])
                                assert len(evaluations) == 1 and saved_retry["attempt"] == 2
                                await asyncio.to_thread(evaluate, "document.querySelector('#inspector .approval-actions button').click()")
                                await browser_expect(evaluate, "document.querySelector('#inspector').innerText.includes('Resend authorized')")
                                assert await native.provider_retry_receipt(turn_id, at=review["at"]) == saved_retry
                                await asyncio.to_thread(evaluate, "document.querySelector('[data-view=transcript]').click()")
                                owner.send(b"/resume-turn\r")
                                await asyncio.to_thread(owner.terminal, b"Browser pause recovered.")
                                await browser_expect(evaluate, "document.querySelector('#records').innerText"
                                                     ".includes('Browser pause recovered')")
                                resumed = await request(session, link, receipt_path)
                                assert resumed["state"] == "resumed" and resumed["pause_seq"] == paused["pause_seq"]
                                with browser_bridge(workspace, endpoint, "--control") as replacement_link:
                                    saved_reply = await request(session, replacement_link, retry_path, method="POST",
                                                                data=review, headers={"Origin": replacement_link.url.rstrip("/")})
                                    assert saved_reply == saved_retry
            finally:
                release.set()
    assert len(evaluations) == 2 and evaluations[0] == evaluations[1] and not provider.failures
