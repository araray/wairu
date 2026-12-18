"""Answer a native Darwin form and approve its edit through the browser."""

import asyncio
import json
import os
import sys
from base64 import b64decode
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urldefrag
from uuid import uuid4

import pytest
from aiohttp import ClientSession

from benchmarks import replacement
from tests.integration.test_browser_companion import browser_bridge, browser_expect, open_browser, request
from tests.integration.test_browser_sharing import https_relay
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_darwin_background_questions import _ANSWER, _FOLLOWUP, _ORIGIN, _profile, _provider
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from tests.integration.test_process_jobs import settled, until
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import RETAIN_BYTES, ProcessJobs


async def test_browser_darwin_renders_timeline_and_answers_then_approves(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "project"
    workspace.mkdir()
    target = workspace / "answer.py"
    target.write_text("value = 1\n")
    endpoint = tmp_path / "host.sock"
    launcher = str(Path(sys.executable).with_name("wairu"))
    title = "Choose a label <b>verbatim</b>."
    form = {"questions": [
        {"id": "label", "question": title,
         "choices": [{"id": "red", "label": "Red"}, {"id": "blue", "label": "Blue"}]},
        {"id": "note", "question": "What note should I use?", "allow_text": True},
    ]}
    answer = {"answers": [
        {"id": "label", "answer": {"choice_id": "red"}},
        {"id": "note", "answer": {"text": "Browser fixture"}},
    ]}
    provider = Script()
    proposals = []
    correction = "Keep the approved edit. Mention <b>the browser correction</b> in the report."
    carrying_requests = []

    def respond(body):
        messages = json.dumps(body["messages"])
        if correction in messages and "You are a reflective AI agent" not in messages:
            carrying_requests.append(messages)
        if "strategic planning agent" in messages:
            return "1. Ask for the label and note.\n2. Make the reviewed edit.\n3. Report its outcome."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        if not proposals:
            proposals.append("question")
            return "label-form", "ask_user_questions", form
        if proposals == ["question"]:
            assert "Browser fixture" in messages and "choice_id" in messages
            proposals.append("edit")
            return "review-edit", "patch_file", {
                "path": target.name, "old_string": "value = 1", "new_string": "value = 2",
            }
        assert target.read_text() == "value = 2\n"
        assert messages.count(correction) == 1
        return "Final Answer: The reviewed edit is complete."

    provider.answer = respond
    with replacement.serve(provider) as base:
        env, profile = profile_for(tmp_path, base)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_share_approvals = true\n"
                           "repl_questions = true\nrepl_share_questions = true\nrepl_shared_steering = true\n")
        browser_config = tmp_path / "browser.toml"
        browser_config.write_text("[wairu.web]\njob_poll_ms = 125\njob_output_chars = 8192\n")
        command = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "browser-owner"]
        with Peer(command, env, workspace, 120, tmp_path / "owner.log", screen=True) as owner:
            await asyncio.to_thread(owner.terminal, b"Enter sends")
            owner.send(b"Ask for the label and note, then make the reviewed edit.\r")
            await asyncio.to_thread(owner.terminal, b"Choose a label")
            [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            identifier = turn["id"]
            path = f"api/turns/{identifier}"
            with local_host(workspace, env["HOME"], endpoint, command=(launcher, "host"), env=env) as listener:
                async with (
                    ready_socket(listener, endpoint, workspace), ClientSession() as session,
                    https_relay(tmp_path) as (share_origin, _, relay, bind), AsyncExitStack() as browser,
                ):
                    with browser_bridge(workspace, endpoint, "--control", "--share-origin", share_origin,
                                        on_share=bind, config=browser_config) as link:
                        index = await request(session, link, "api/turns")
                        assert [(row["id"], row["engine"]) for row in index["streams"]] == [(identifier, "darwin")]
                        activity = await request(session, link, path)
                        assert activity["engine"] == "darwin" and activity["owner_active"] is True
                        steering_path = path + "/steering"
                        assert any(row["kind"] == "darwin.activity" and "model started" in row["text"]
                                   for row in activity["records"])
                        assert await request(session, link, path + "/questions", auth=False, status=401)
                        listed = await request(session, link, path + "/questions")
                        [item] = listed["questions"]
                        assert item["kind"] == "form"
                        address = f"{path}/questions/form/{item['question_id']}"
                        question = await request(session, link, address)
                        submission = {**question["review"], "command_id": uuid4().hex, "answer": answer}
                        origin = {"Origin": link.url.rstrip("/")}
                        await request(session, link, address, method="POST", data=submission, status=403)
                        await request(session, link, address, method="POST", headers=origin,
                                      data={**submission, "at": submission["at"] - 1}, status=409)

                        with browser_bridge(workspace, endpoint) as observer:
                            read_only = await request(session, observer, address)
                            assert "review" not in read_only and read_only["questions"] == question["questions"]
                            await request(session, observer, address, method="POST", data=submission,
                                          headers={"Origin": observer.url.rstrip("/")}, status=403)
                            assert "steering" not in await request(session, observer, path)
                            await request(session, observer, steering_path, method="POST",
                                          headers={"Origin": observer.url.rstrip("/")}, status=403)

                        evaluate = await open_browser(browser, tmp_path, link)
                        await browser_expect(evaluate, "document.querySelector('#question-list button')"
                                             "?.textContent.includes('Choose a label')")
                        await asyncio.to_thread(evaluate, "document.querySelector('#question-list button').click()")
                        await browser_expect(evaluate, "!!document.querySelector('#question-detail textarea')")
                        assert await asyncio.to_thread(evaluate,
                            "document.querySelector('#question-detail legend').textContent.includes('<b>')"
                            " && !document.querySelector('#question-detail legend b')")
                        await asyncio.to_thread(evaluate,
                            "document.querySelector('#question-detail input[value=red]').click();"
                            "document.querySelector('#question-detail textarea').value = 'Browser fixture';"
                            "[...document.querySelectorAll('#question-detail button')]"
                            ".find(b => b.textContent === 'Submit answer').click()")
                        await browser_expect(evaluate, "document.querySelector('#notice').innerText.includes('Answer recorded')")
                        await browser_expect(evaluate, "!!document.querySelector('#approval-list button')")
                        await asyncio.to_thread(evaluate, "document.querySelector('#approval-list button').click()")
                        await browser_expect(evaluate, "document.querySelector('#approval-detail').innerText.includes('+value = 2')")
                        live = await request(session, link, path)
                        at = live["through_seq"]
                        assert live["steering"]["at"] == at
                        historical = await request(session, link, path + f"?after=0&through={at}")
                        assert "steering" not in historical
                        await request(session, link, steering_path, method="POST", headers=origin, status=409,
                                      data={"at": activity["steering"]["at"], "tag": activity["steering"]["tag"],
                                            "text": correction, "command_id": uuid4().hex})
                        [pending] = live["pending"]
                        approval = f"{path}/darwin-approvals/{pending['request_id']}"
                        offer = await request(session, link, approval)
                        assert offer["file"]["path"] == "answer.py" and target.read_text() == "value = 1\n"
                        await request(session, link, approval, method="POST", headers=origin,
                                      data={"tag": submission["tag"], "approved": True}, status=409)

                        grant = await request(session, link, "api/share/grants", method="POST", headers=origin,
                                              data={"kind": "turn", "record_id": identifier,
                                                    "role": "controller", "minutes": 5}, status=201)
                        share = urldefrag(grant["link"])
                        share_headers = {"Origin": share_origin}
                        remote = await request(relay, share, path)
                        assert remote["question_view"] is False and "steering" not in remote
                        await request(relay, share, steering_path, method="POST", headers=share_headers, status=404)
                        await request(relay, share, address, status=404)
                        shared = await request(relay, share, approval)
                        assert shared["file"] == offer["file"] and shared["review"] != offer["review"]
                        await request(relay, share, approval, method="POST", headers=share_headers,
                                      data={**offer["review"], "approved": True}, status=409)

                        # Drop a successful HTTP response after the native queue committed.
                        await browser_expect(evaluate, "!document.querySelector('#turn-steering').hidden")
                        await asyncio.to_thread(evaluate,
                            "const savedFetch = window.fetch;"
                            "window.fetch = async (url, options) => {"
                            " const result = await savedFetch(url, options);"
                            " if (url.endsWith('/steering') && options.method === 'POST' && result.ok) {"
                            "   window.fetch = savedFetch; throw Error('Fixture lost steering receipt');"
                            " } return result;"
                            "};"
                            f"document.querySelector('#steering-text').value = {json.dumps(correction)};"
                            "document.querySelector('#steering-send').click()")
                        await browser_expect(evaluate, "document.querySelector('#steering-send')"
                                             ".textContent === 'Retry the same correction'")
                        key = f"wairu.steering.{identifier}"
                        saved = await asyncio.to_thread(evaluate, f"JSON.parse(sessionStorage.getItem('{key}')).pending")
                        assert saved["text"] == correction and saved["at"] == at
                        status_path = f"{steering_path}/{saved['command_id']}"
                        assert (await request(session, link, status_path))["state"] == "queued"
                        await request(relay, share, status_path, status=404)
                        with browser_bridge(workspace, endpoint, "--control") as replacement_link:
                            replacement_origin = {"Origin": replacement_link.url.rstrip("/")}
                            receipt = await request(session, replacement_link, steering_path, method="POST",
                                                    headers=replacement_origin, data=saved)
                            assert receipt["state"] == "queued" and "text" not in receipt
                            for changed in ({"text": "A different correction"}, {"at": at - 1},
                                            {"command_id": uuid4().hex}):
                                await request(session, replacement_link, steering_path, method="POST",
                                              headers=replacement_origin, data={**saved, **changed}, status=409)
                        await asyncio.to_thread(evaluate, "document.querySelector('#steering-send').click()")
                        await browser_expect(evaluate, "document.querySelector('#steering-status')"
                                             ".innerText.includes('Correction queued')")
                        assert await asyncio.to_thread(evaluate,
                            f"!JSON.parse(sessionStorage.getItem('{key}')).pending")
                        assert target.read_text() == "value = 1\n"
                        assert await request(session, link, approval) == offer

                        await asyncio.to_thread(evaluate, "[...document.querySelectorAll('#approval-detail button')]"
                                                ".find(b => b.textContent.startsWith('Approve')).click()")
                        await browser_expect(evaluate, "document.querySelector('#notice').innerText.includes('Approval recorded')")
                        await asyncio.to_thread(owner.visible, "The reviewed edit is complete")
                        await browser_expect(evaluate, "document.querySelector('#records')"
                                             ".innerText.includes('The reviewed edit is complete')")
                        await browser_expect(evaluate, "document.querySelector('#steering-status')"
                                             ".textContent === 'Correction delivered.'")
                        assert (await request(session, link, status_path))["state"] == "delivered"
                        assert await asyncio.to_thread(evaluate,
                            "document.querySelector('#records details pre').textContent.includes('<b>')"
                            " && !document.querySelector('#records details pre b')")
                        assert await asyncio.to_thread(evaluate, "document.documentElement.scrollWidth <= innerWidth")

                        first = await request(session, link, approval)
                        posted = await request(session, link, approval, method="POST", headers=origin,
                                               data={**offer["review"], "approved": True})
                        assert first == {**posted, "state": "decided"}
                        shared_reply = await request(relay, share, approval, method="POST", headers=share_headers,
                                                     data={**shared["review"], "approved": True})
                        assert shared_reply == posted
                        await request(session, link, approval, method="POST", headers=origin,
                                      data={**offer["review"], "approved": False}, status=409)
                        saved = await request(session, link, address)
                        assert saved["state"] == "answered" and "answer" not in saved

                        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                        jobs = ProcessJobs(journal, workspace, turn["parent"])
                        prefix = b"<b>Darwin diagnostic</b>\n\xf0\x9f"
                        suffix = b"\x98\x80 after reconnect\n"
                        release = workspace / "finish-browser-job"
                        script = ("import os,time\nfrom pathlib import Path\n"
                                  f"os.write(2, {prefix!r})\n"
                                  f"while not Path({release.name!r}).is_file(): time.sleep(.025)\n"
                                  f"os.write(2, {suffix!r})\n"
                                  f"os.write(1, b'x' * {RETAIN_BYTES} + b'\\nbounded stdout tail\\n')\nraise SystemExit(7)\n")
                        row = jobs.start([sys.executable, "-c", script], timeout_seconds=35,
                                         label="Fixture verifier", foreground_turn=identifier)
                        job = row["job_id"]
                        try:
                            await asyncio.to_thread(until, lambda: jobs.inspect(job)["stderr_bytes"] == len(prefix))
                            [listed_job] = (await request(session, link, path + "/jobs"))["jobs"]
                            assert listed_job["id"] == job and listed_job["returncode"] is None
                            assert remote["jobs_view"] is False
                            await request(relay, share, path + "/jobs", status=404)
                            output = f"{path}/jobs/{job}?stream=stderr"
                            await request(relay, share, output, status=404)
                            await browser_expect(evaluate, '!document.querySelector(\'[data-view="jobs"]\').hidden')
                            await asyncio.to_thread(evaluate, 'document.querySelector(\'[data-view="jobs"]\').click()')
                            await browser_expect(evaluate, "!![...document.querySelectorAll('#inspector button')]"
                                                 ".find(b => b.textContent === 'stderr')")
                            await asyncio.to_thread(evaluate, "[...document.querySelectorAll('#inspector button')]"
                                                    ".find(b => b.textContent === 'stderr').click()")
                            await browser_expect(evaluate, "document.querySelector('#inspector pre')?.textContent"
                                                 ".includes('<b>Darwin diagnostic</b>')")
                            assert await asyncio.to_thread(evaluate, "!document.querySelector('#inspector pre b')")
                            listener.terminate()
                            await asyncio.to_thread(listener.wait, 10)
                            await browser_expect(evaluate, "document.querySelector('#connection').textContent === 'Disconnected'")
                            with local_host(workspace, env["HOME"], endpoint, "--read-only",
                                            command=(launcher, "host"), env=env) as successor:
                                async with ready_socket(successor, endpoint, workspace):
                                    release.touch()
                                    page = await request(session, link, output + f"&offset={len(prefix)}")
                                    await asyncio.to_thread(settled, jobs, job)
                                    if page["job"]["returncode"] is None:
                                        page = await request(session, link, output + f"&offset={len(prefix)}")
                                    assert page["offset"] == len(prefix) and b64decode(page["base64"]) == suffix
                                    await browser_expect(evaluate, "document.querySelector('#inspector pre')?.textContent"
                                                         ".includes('😀 after reconnect')")
                                    text = await asyncio.to_thread(evaluate, "document.querySelector('#inspector pre').textContent")
                                    assert text == (prefix + suffix).decode()
                                    await browser_expect(evaluate, "document.querySelector('#inspector .panel').innerText.includes('exit 7')")
                                    settings = (await request(session, link, "api/access"))["job_output"]
                                    assert settings == {"poll_ms": 125, "max_chars": 8192}
                                    await asyncio.to_thread(evaluate, "[...document.querySelectorAll('#inspector button')]"
                                                            ".find(b => b.textContent === 'stdout').click()")
                                    await browser_expect(evaluate, "document.querySelector('#inspector pre')?.textContent"
                                                         ".endsWith('bounded stdout tail\\n')")
                                    text = await asyncio.to_thread(evaluate, "document.querySelector('#inspector pre').textContent")
                                    assert text.startswith("[Earlier text omitted from this view]\n") and len(text) <= 8230
                                    assert await asyncio.to_thread(evaluate, "document.querySelector('#inspector .panel').innerText"
                                                                   ".includes('are unavailable.')")
                        finally:
                            release.touch()
                            await asyncio.to_thread(settled, jobs, job)
    assert proposals == ["question", "edit"] and len(carrying_requests) == 1 and not provider.failures


async def test_browser_queues_an_answer_for_a_closed_darwin_turn(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "project"
    workspace.mkdir()
    endpoint = tmp_path / "host.sock"
    launcher = str(Path(sys.executable).with_name("wairu"))
    provider, pending_seen, followup_seen = _provider()
    with replacement.serve(provider) as base:
        env, profile = _profile(tmp_path, base, shared=True)
        command = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "background-browser"]
        with Peer(command, env, workspace, 120, tmp_path / "origin.log") as owner:
            await asyncio.to_thread(owner.terminal, b"Enter sends")
            owner.send(b"Ask for the route in the background and prepare the parcel.\r")
            await asyncio.to_thread(owner.terminal, _ORIGIN.encode())
            [origin] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            owner.kill()
        turn = f"api/turns/{origin['id']}"
        with local_host(workspace, env["HOME"], endpoint, command=(launcher, "host"), env=env) as listener:
            async with ready_socket(listener, endpoint, workspace), ClientSession() as session:
                with browser_bridge(workspace, endpoint, "--control") as link:
                    timeline = await request(session, link, turn)
                    assert timeline["turn_state"] == "closed" and timeline["question_view"]
                    [item] = (await request(session, link, turn + "/questions"))["questions"]
                    assert item["kind"] == "background" and item["state"] == "open"
                    address = f"{turn}/questions/background/{item['question_id']}"
                    question = await request(session, link, address)
                    submission = {**question["review"], "command_id": uuid4().hex, "answer": _ANSWER}
                    headers = {"Origin": link.url.rstrip("/")}
                    receipt = await request(session, link, address, method="POST", headers=headers, data=submission)
                    assert receipt["state"] == "queued" and "answer" not in receipt and not followup_seen
                    retry = await request(session, link, address, method="POST", headers=headers, data=submission)
                    assert retry == receipt
                    assert not (await request(session, link, turn + "/questions"))["questions"]
                    with Peer(command, env, workspace, 120, tmp_path / "reopened.log") as owner:
                        await asyncio.to_thread(owner.terminal, _FOLLOWUP.encode())
                    saved = await request(session, link, address)
                    assert saved == {**receipt, "state": "admitted"}
                    catalog = await request(session, link, "api/turns")
                    assert {row["id"] for row in catalog["streams"]} == {origin["id"], receipt["followup_turn_id"]}
    assert pending_seen and len(followup_seen) == 2 and not provider.failures
