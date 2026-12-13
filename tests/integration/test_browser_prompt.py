"""Submit a mixed prompt in a browser and recover the exact receipt."""

import asyncio
import json
import os
import socket
import sys
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path
from urllib.parse import urldefrag
from uuid import uuid4

import pytest
from aiohttp import ClientSession

from benchmarks import replacement
from tests.integration.test_browser_companion import (
    browser_bridge,
    browser_expect,
    open_browser,
    request,
)
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_recorded_darwin import _CUT_CONTROL_REPLY
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.turn_submissions import next_submission

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


@pytest.mark.parametrize("engine", ["lite", "darwin"])
async def test_browser_recovers_a_mixed_prompt_after_the_listener_loses_its_reply(tmp_path, monkeypatch, engine):
    pytest.importorskip("avui")
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.syspath_prepend(str(_BENCHMARKS))
    from replacement_interactive import Peer

    workspace = tmp_path / "project"
    workspace.mkdir()
    endpoint = tmp_path / "host.sock"
    launcher = str(Path(sys.executable).with_name("wairu"))
    prior = "Earlier Darwin answer for the browser fixture."
    prompt = "/literal prompt sent from the browser."
    answer = "The owning agent completed the browser prompt."
    provider = Script()

    def respond(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Read the conversation.\n2. Give the answer."
        if prompt in messages:
            assert prior in messages
            return f"Final Answer: {answer}" if engine == "darwin" else answer
        assert "Establish the earlier reply." in messages
        return f"Final Answer: {prior}"

    provider.answer = respond
    with replacement.serve(provider) as address, ExitStack() as resources:
        env, profile = profile_for(tmp_path, address)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        env.update(TERM="xterm-256color")
        profile.write_text(profile.read_text().replace(
            'tool_loop="coding"', 'tool_loop="coding"\naccept_attached_prompts=true',
        ) + "repl_record_turns=true\n")
        args = [launcher, "--config", str(profile), "run", "--session", "browser-inbox", "--tui-backend", "avui"]
        with Peer([*args, "--engine", "darwin"], env, workspace, 90, tmp_path / "prior.log", screen=True) as owner:
            await asyncio.to_thread(owner.visible, "Enter sends")
            owner.send(b"Establish the earlier reply.\r")
            await asyncio.to_thread(owner.visible, prior)
            owner.send(b"/quit\r")
            assert await asyncio.to_thread(owner.process.wait, timeout=10) == 0

        [previous] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        anchor = previous["id"]
        route = f"api/turns/{anchor}"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        listener = resources.enter_context(local_host(
            workspace, env["HOME"], endpoint, env=env,
            command=(sys.executable, "-B", "-c", _CUT_CONTROL_REPLY, "turn.submit", "host"),
        ))
        async with ready_socket(listener, endpoint, workspace), ClientSession() as session, AsyncExitStack() as browser:
            with browser_bridge(workspace, endpoint, "--control") as link:
                origin = {"Origin": link.url.rstrip("/")}
                page = await request(session, link, route)
                assert page["prompt_target"]["turn_id"] == anchor
                review = page["prompt_target"]["review"]
                sample = {"at": review["at"], "tag": "0" * 64, "command_id": uuid4().hex, "text": prompt}
                await request(session, link, route + "/prompts", method="POST", data=sample, status=403)
                await request(session, link, route + "/prompts", method="POST", data=sample, headers=origin, status=409)
                assert next_submission(journal, str(workspace), "browser-inbox") is None

                target = urldefrag(f"{link.url}?turn={anchor}#{link.fragment}")
                tab = await open_browser(browser, tmp_path, target)
                await browser_expect(tab, "!document.querySelector('#prompt-form').hidden")
                await asyncio.to_thread(tab, f"document.querySelector('#prompt-text').value = {json.dumps(prompt)};"
                                        "document.querySelector('#prompt-send').click()")
                assert await asyncio.to_thread(listener.wait, timeout=12) == 72
                await browser_expect(tab, "document.querySelector('#prompt-status').innerText.includes('receipt unavailable')")
                submission = next_submission(journal, str(workspace), "browser-inbox", engine=engine)
                assert submission is not None and submission.text == prompt and len(provider.requests) == 2

                replacement_host = resources.enter_context(local_host(workspace, env["HOME"], endpoint, "--read-only", env=env))
                receipt_path = f"{route}/prompts/{submission.command_id}"
                async with ready_socket(replacement_host, endpoint, workspace) as check:
                    page = await request(session, link, route)
                    assert page["prompt_receipts"] and "prompt_target" not in page
                    await request(session, link, route + "/prompts", method="POST", data={**sample, "tag": review["tag"]},
                                  headers=origin, status=403)
                    await request(session, link, receipt_path, method="POST",
                                  data={"at": submission.at, "text": "Different prompt"}, headers=origin, status=409)
                    await asyncio.to_thread(tab, "location.reload()")
                    await browser_expect(tab, "!document.body.classList.contains('offline') && "
                                         "document.querySelector('#prompt-send')?.textContent === 'Check prompt receipt'")
                    assert await asyncio.to_thread(tab, "document.querySelector('#prompt-text').value") == prompt
                    await asyncio.to_thread(tab, "document.querySelector('#prompt-send').click()")
                    await browser_expect(tab, "document.querySelector('#prompt-status').innerText.includes('Prompt queued')")
                    saved = await request(session, link, receipt_path)
                    assert saved["state"] == "queued" and saved["turn_id"] == submission.turn_id

                    flags = ["--engine", engine, *(["--record-turns"] if engine == "lite" else [])]
                    with Peer([*args, *flags], env, workspace, 90, tmp_path / "owner.log", screen=True) as owner:
                        async with asyncio.timeout(50):
                            while True:
                                finished = [
                                    row async for page in check.conversation_pages(anchor, include_darwin=True)
                                    for row in page["records"]
                                    if row["turn_id"] == submission.turn_id and row["kind"] == "turn.closed"
                                ]
                                if finished:
                                    break
                                await asyncio.sleep(0.1)
                        assert [row["text"] for row in finished] == [answer]
                        owner.send(b"/quit\r")
                        assert await asyncio.to_thread(owner.process.wait, timeout=10) == 0
                    await browser_expect(tab, "document.querySelector('#prompt-open').textContent === 'Open admitted turn'")
                    await asyncio.to_thread(tab, "document.querySelector('#prompt-open').click()")
                    await browser_expect(tab, "document.querySelector('#records').innerText.includes(" + json.dumps(answer) + ")")
                    assert (await request(session, link, receipt_path)) == {**saved, "state": "admitted"}

    assert len(provider.requests) == (4 if engine == "darwin" else 3) and not provider.failures
