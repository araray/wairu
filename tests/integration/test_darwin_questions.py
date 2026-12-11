"""Recover a Darwin answer committed while its original terminal is offline."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.host.protocol import HostError


@pytest.mark.parametrize("mode", ["choice", "form", "expiry"])
def test_recorded_darwin_recovers_the_answer_without_asking_again(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    launcher = str(Path(sys.executable).with_name("wairu"))
    form, expiry = mode == "form", mode == "expiry"
    tool = "ask_user_questions" if form else "ask_user_question"
    question = "Which delivery road should be used?"
    item = {"question": question, "choices": [{"id": "north", "label": "North route"}, {"id": "south", "label": "South route"}]}
    selection = {"choice_id": "north"}
    second = {"id": "label", "question": "Which label belongs on the parcel?", "allow_text": True}
    proposal = {"questions": [{"id": "route", **item}, second]} if form else item
    if expiry:
        proposal = {**proposal, "timeout_seconds": 5}
    answer = {"answers": [{"id": "route", "answer": selection}, {"id": "label", "answer": {"text": "PARCEL-FIXTURE"}}]} if form else selection
    provider = Script()
    proposed, observations = [], []

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Ask for the route.\n2. Confirm the supplied answer."
        if not proposed:
            assert any(definition["function"]["name"] == tool for definition in body["tools"])
            proposed.append(tool)
            return "operator-choice", tool, proposal
        assert ("expired" if expiry else "north") in messages
        if form:
            assert "PARCEL-FIXTURE" in messages
        observations.append(True)
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        return "Final Answer: The recorded answer was used."

    provider.answer = reply
    sock = tmp_path / "host.sock"
    kind = "question.form" if form else "question"

    async def settle(host, turn_id, submit_form):
        async with ready_socket(host, sock, workspace) as client:
            assert client.hello["darwin_questions"] == 1
            request = await client.pending_question(turn_id, form=form)
            assert request["call_id"] == tool
            address = (turn_id, request["question_id"])
            command = uuid4().hex
            if expiry:
                await asyncio.sleep(max(0, request["deadline_ms"] / 1000 - time.time()) + 0.02)
                assert (await client.read_question(*address))["state"] == "expiring"
                with pytest.raises(HostError) as late:
                    await client.answer_question(*address, command, at=request["at"], answer=answer)
                assert late.value.error["code"] == "conflict"
                return address
            assert request["state"] == "pending"
            with pytest.raises(HostError) as stale:
                await client.answer_question(*address, command, at=request["at"] - 1, answer=answer, form=form)
            assert stale.value.error["code"] == "conflict"
            with pytest.raises(HostError):
                await client.answer_question(*address, command, at=request["at"], answer={"choice_id": "invalid"}, form=form)
            method = f"{kind}.answer"
            if form:
                await asyncio.to_thread(submit_form, request["question_id"][:12])
                receipt = await client.read_question(*address, form=True)
                command = receipt["command_id"]
            args = dict(turn_id=turn_id, question_id=request["question_id"], at=request["at"], command_id=command, answer=answer)
            receipt = await client.call(method, **args)
            assert receipt["state"] == "answered"
            assert await client.call(method, **args) == receipt
            assert await client.read_question(*address, form=form) == receipt
            with pytest.raises(HostError) as duplicate:
                await client.call(method, **{**args, "command_id": uuid4().hex})
            assert duplicate.value.error["code"] == "conflict"
            return address

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_questions = true\nrepl_share_questions = true\n")
        options = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "question-owner"]
        with Peer(options, env, workspace, 120, tmp_path / "original.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"Ask me about the delivery before reporting.\r")
            owner.terminal(question.encode())
            [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            assert len(provider.requests) == 2 and not provider.failures
            owner.kill()
        with local_host(workspace, env["HOME"], sock, command=(launcher, "host"), env=env) as host:
            def submit_form(token):
                attach = [launcher, "turn", "attach", turn["id"], "--socket", str(sock)]
                with Peer(attach, env, workspace, 80, tmp_path / "viewer.log") as viewer:
                    viewer.terminal(question.encode())
                    viewer.send(f"/choose {token} route north\r".encode())
                    viewer.terminal(b"Draft answer saved")
                    viewer.send(f"/next {token}\r".encode())
                    viewer.terminal(b"label belongs on the parcel?")
                    viewer.send(f"/answer {token} label PARCEL-FIXTURE\r".encode())
                    viewer.terminal(b'Draft text: "PARCEL-FIXTURE"')
                    viewer.send(f"/submit {token}\r".encode())
                    viewer.terminal(b"Answer recorded")

            address = asyncio.run(settle(host, turn["id"], submit_form))
            assert len(provider.requests) == 2
            with Peer(options, env, workspace, 120, tmp_path / "resumed.log") as owner:
                owner.terminal(b"Enter sends")
                owner.send(b"/resume-turn\r")
                assert owner.terminal(b"The recorded answer was used.", question.encode()) == b"The recorded answer was used."
            if expiry:
                async def check_expiry():
                    async with ready_socket(host, sock, workspace) as client:
                        assert (await client.read_question(*address))["state"] == "expired"

                asyncio.run(check_expiry())
        assert proposed == [tool] and observations and not provider.failures


@pytest.mark.parametrize("native_form", [True, False], ids=("elicitation", "reopened-composer"))
async def test_acp_darwin_answers_one_private_question(tmp_path, native_form):
    acp = pytest.importorskip("acp")
    from tests.integration.test_acp_recorded import EditorClient, _initialize, _prompt
    from wairu.host.client import connect_host

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    launcher = str(Path(sys.executable).with_name("wairu"))
    provider = Script()
    question = "Which private delivery road should be used?"
    proposals = []

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Ask for the route.\n2. Confirm the supplied answer."
        if not proposals:
            proposals.append(True)
            return ("operator-route", "ask_user_question", {"question": question,
                    "choices": [{"id": "north", "label": "Northern route"}, {"id": "south", "label": "Southern route"}]})
        assert "choice_id" in messages
        assert "north" in messages
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        return "Final Answer: The private answer was used."

    provider.answer = reply
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        # Enable questions through the shared operator policy. The socket share defaults off.
        profile.write_text(profile.read_text().replace('[wairu.protocol]\n', '[wairu.protocol]\ninteractive_questions = true\n'))
        command = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(editor):
            return acp.spawn_agent_process(editor, *command, cwd=workspace, env=env, use_unstable_protocol=True)

        editor = EditorClient(workspace, form_reply={"action": "accept", "content": {"q1": "north"}})
        async with launch(editor) as (connection, _):
            await _initialize(connection, forms=native_form)
            session = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            result = await _prompt(connection, session, "Ask for its private route and report.", timeout=80)
            assert result.stop_reason == "end_turn"
            if native_form:
                [(text, mode, scope)] = editor.elicitations
                assert text == question and scope["at"] > 1
                cards = [update for _, update in editor.updates if getattr(update, "tool_call_id", None) == mode.tool_call_id]
                assert [card.status for card in cards] == ["pending", "completed"]
            else:
                assert not editor.elicitations and len(provider.requests) == 2
                recovery = result.field_meta["wairu.dev/darwinRecovery"]
                pending = recovery["pending_question"]
                turn = recovery["turn_id"]
                async with connect_host(workspace, command=(launcher, "host"), env=env, read_only=False) as companion:
                    assert await companion.pending_question(turn) is None
                    with pytest.raises(HostError) as private:
                        await companion.read_question(turn, pending["question_id"])
                    assert private.value.error["code"] == "not_found"

        if not native_form:
            editor = EditorClient(workspace)
            async with launch(editor) as (connection, _):
                await _initialize(connection)
                loaded = await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                assert loaded.field_meta["wairu.dev/darwinRecovery"]["pending_question"] == pending
                result = await _prompt(connection, session, f"/choose {pending['question_id'][:12]} north", timeout=30)
                assert result.field_meta["wairu.dev/question"]["state"] == "answered" and len(provider.requests) == 2
                result = await _prompt(connection, session, "/resume", timeout=80)
                assert result.stop_reason == "end_turn"
        chunks = [update.content.text for _, update in editor.updates if update.session_update == "agent_message_chunk"]
        assert any("The private answer was used." in chunk for chunk in chunks)
        assert len(proposals) == 1 and not provider.failures
