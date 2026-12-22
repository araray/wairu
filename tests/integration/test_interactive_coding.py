"""Drive the regular interactive command through approval, process death and verification."""

import asyncio
import json
import multiprocessing
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from tests import python_test_entry
from tests.integration.test_coding_recovery import (
    PROMPT,
    install_coding_provider,
)
from tests.integration.test_coding_recovery import (
    workspace as coding_workspace,
)
from tests.integration.test_companion_socket import local_host, ready_socket
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import (
    CodingReceipts,
    decide_interactive_approval,
    pending_interactive,
)
from wairu.sessions.journal import SessionJournal, UninitializedJournal
from wairu.sessions.turn_steering import CONTINUE_STEERED_TURN
from wairu.sessions.turn_submissions import next_submission

workspace = coding_workspace
NEXT_PROMPT = "Continue from the verified review."
GUIDED_TEXT_RULE = "Use the originally recorded text-only workspace guidance."
LOCAL_DRAFT = "Finish the local draft."
QUEUED_IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aWioAAAAASUVORK5CYII="
FRESH_ATTACHED = "Handle this fresh attached prompt."
STRUCTURED_ACP_PROMPT = "Return the fixture JSON null."
PREMATURE_ACP_COMPLETION = "Premature completion claim before the required check."
ACP_RESOURCE_PROMPT = "Review the embedded draft and its references."
ACP_RESOURCE_FOLLOWUP = "Confirm which draft you reviewed."
FIRST_STEER = "Include the verification result in your answer."
SECOND_STEER = "Keep the answer to two sentences."
QUESTION_PROMPT = "Prepare a release summary. Ask me which format to use."
QUESTION_TEXT = "Which format should I use?"
FORM_FIRST = "Which sections should be included?"
FORM_LAST = "What note should appear at the end?"
FORM_NOTE = "Keep the compatibility note."
BACKGROUND_TEXT = "Which migration note should I include?"
BACKGROUND_ANSWER = "Mention single-question compatibility."
BACKGROUND_RESULT = "The background note was applied."
PROVIDER_TOOL_PROMPT = "Look up the fixture using the provider search tool."
PROVIDER_TOOL_FINAL = "The provider search returned the fixture."
SHELL_REVIEW_PROMPT = "Run the shell approval fixture: "
REDRAFT_JSON_SUFFIX = " Return only a JSON object with the boolean field verified."


def _interactive_host(root, command, crash, reached, output, initial, *, terminal=False, mock_prompt=True):
    from llmcore.api import LLMCore

    from wairu.cli.main import app
    from wairu.repl import session

    provider = install_coding_provider(root, crash, reached)
    if crash in {"change-before-summary", "change-before-finish"}:
        original_add = CodingReceipts.add

        async def change_after_verification(self, kind, key, **kwargs):
            await original_add(self, kind, key, **kwargs)
            if ((crash == "change-before-summary" and kind == "check.finish")
                    or (crash == "change-before-finish" and kind == "tool.result"
                        and "shell_completion" in kwargs and kwargs["step"] == 2)):
                (root / "answer.py").write_text("value = 3\n")

        CodingReceipts.add = change_after_verification
    if crash == "revoke-shell-at-effect":
        from wairu.sessions.shell_grants import revoke_shell_grant

        add = CodingReceipts.add

        async def revoke_before_effect(self, kind, key, **kwargs):
            if kind == "effect.started" and (grant := self.approvals.get(key, {}).get("shell_grant")):
                assert await asyncio.to_thread(revoke_shell_grant, self.journal, self.workspace, self.parent, grant["id"])
            await add(self, kind, key, **kwargs)

        CodingReceipts.add = revoke_before_effect
    image_case = (root / "queued-image-vision").exists()
    if image_case:
        from llmcore.model_cards.schema import ModelCard

        provider.supports_inline_chat_image_data = True
        LLMCore.get_chat_model_card = lambda self, adapter, model: ModelCard(
            provider=adapter.get_name(), model_id=model, model_type="chat",
            capabilities={"vision": not (root / "queued-image-unavailable").exists()},
        )
    provider.supports_stream_completion_receipts = not (root / "native-stream-unavailable").exists()
    provider.extract_delta_content.side_effect = lambda chunk: chunk["choices"][0]["delta"].get("content", "")
    respond = provider.chat_completion.side_effect

    tool_fixture = root / "metered-provider-tool"
    metered_tool = tool_fixture.read_text().strip() if tool_fixture.is_file() else None
    changed_excerpts = (root / "changed-code-context").exists()
    if metered_tool:
        from functools import wraps
        from types import SimpleNamespace

        from wairu.plugins.builtin.web import WebPlugin

        native_chat = LLMCore.chat_with_usage

        @wraps(native_chat)
        async def metered_chat(self, *args, **kwargs):
            synthesis = (kwargs.get("system_message") or "").startswith("Answer the question using the supplied source excerpts.")
            if kwargs.get("native_search") or synthesis:
                assert kwargs["save_session"] is False and kwargs["provider_name"] == "fixture"
                assert kwargs["model_name"] == "review-model" and kwargs["target"] == "fixture:review-model#fixture"
                assert synthesis == (metered_tool == "get_context")
                if synthesis:
                    guidance = kwargs["request_guidance"]
                    assert "fixtureEvidence = 7" in guidance and "code-source.py" in guidance
                    assert kwargs["message"] == "Question: fixtureEvidence" and kwargs["enable_rag"] is False
                    reply, _ = await native_chat(self, *args, **kwargs)
                else:
                    reply = "Search evidence."
                with (root / "provider-tool-calls").open("a") as stream:
                    stream.write(metered_tool + "\n")
                return reply, SimpleNamespace(
                    provider="fixture", configured_instance="fixture", model="review-model",
                    prompt_tokens=40, completion_tokens=7, reported_cost_usd=0.001,
                )
            return await native_chat(self, *args, **kwargs)

        async def deny_external_search(self, *_args):
            raise AssertionError("Fixture search must use the local provider double")

        LLMCore.chat_with_usage = metered_chat
        WebPlugin._external_web_search = deny_external_search
        if changed_excerpts:
            from llmcore.memory.manager import MemoryManager

            prepare = MemoryManager.prepare_context

            @wraps(prepare)
            async def prepare_changed(self, *args, **kwargs):
                details = await prepare(self, *args, **kwargs)
                if (kwargs.get("request_guidance") or "").startswith("Verified source excerpts (JSON Lines):"):
                    [user] = [message for message in details.prepared_messages if message.role == "user"]
                    guidance, question = user.content.split("\n\n", 1)
                    header, *lines = guidance.split("\n")
                    first, second, _, repeated = [{"rank": ordinal, **json.loads(line)}
                                                  for ordinal, line in enumerate(lines, 1)]
                    rows = [{**second, "content": "substituted"}, first, repeated, repeated,
                            {**first, "rank": 99, "content": "outside the granted selection"}]
                    user.content = "\n".join((header, *(json.dumps(row) for row in rows))) + "\n\n" + question
                return details

            MemoryManager.prepare_context = prepare_changed
        if crash == "provider-tool-result":
            original_add = CodingReceipts.add

            async def cut_after_result(self, kind, key, **body):
                await original_add(self, kind, key, **body)
                if kind == "tool.result" and "provider_tool_usage" in body:
                    reached.set()
                    await asyncio.Event().wait()

            CodingReceipts.add = cut_after_result

    async def fixture_reply(*, context, **kwargs):
        current = next(m for m in reversed(context) if m.role == "user")
        prior = [m for m in context[:context.index(current)] if m.role != "system"]
        shell_review = next((m.content.removeprefix(SHELL_REVIEW_PROMPT) for m in reversed(context)
                             if m.role == "user" and m.content.startswith(SHELL_REVIEW_PROMPT)), None)
        if shell_review is not None:
            call_id = f"shell-review-{shell_review}"
            if result := next((m for m in context if m.role == "tool" and m.tool_call_id == call_id), None):
                if "file checked" in result.content:
                    return {"message": {"role": "assistant", "content": "Shell fixture verified."}}
                assert "approval" in result.content.casefold() or "denied" in result.content.casefold()
                return {"message": {"role": "assistant", "content": "Shell fixture skipped."}}
            arguments = {"command": f"{shlex.quote(sys.executable)} verify.py"}
            if shell_review == "timed":
                arguments["timeout"] = 10
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps(arguments)},
            }]}}
        if metered_tool == "get_context" and current.content.startswith("Verified source excerpts (JSON Lines):"):
            rows = [json.loads(row) for row in current.content.split("\n\n")[0].split("\n")[1:]]
            if changed_excerpts:
                assert [row["rank"] for row in rows] == [2, 1, 4, 4, 99]
            else:
                assert rows == [{"rank": 1, "file_path": "code-source.py", "start_line": 1, "end_line": 1,
                                 "content": "fixtureEvidence = 7"}]
            assert current.content.endswith("\n\nQuestion: fixtureEvidence") and not prior and not kwargs.get("tools")
            return {"message": {"role": "assistant", "content": "Search evidence."}}
        if current.content == STRUCTURED_ACP_PROMPT or (
            current.content.startswith("The previous final answer did not satisfy the JSON Schema.")
            and any(m.content == STRUCTURED_ACP_PROMPT for m in prior)
        ):
            if current.content != STRUCTURED_ACP_PROMPT:
                assert not kwargs.get("tools")
            return {"message": {"role": "assistant", "content": "null"}}
        if current.content.startswith(ACP_RESOURCE_PROMPT) or current.content == ACP_RESOURCE_FOLLOWUP:
            expected = json.loads((root / "expected-editor-context.json").read_text())
            [source] = [row.content for row in context if row.role == "user" and row.content.startswith(ACP_RESOURCE_PROMPT)]
            assert json.loads(source.rsplit("\n", 1)[1]) == expected
            assert [image for row in context for image in row.metadata.get("inline_images", ())] == (
                [{"data": QUEUED_IMAGE, "media_type": "image/png"}] if image_case else []
            )
            with (root / "owner-prompts").open("a") as log:
                log.write(source.splitlines()[0] + "\n" if current.content == source else current.content + "\n")
            return {"message": {"role": "assistant", "content": "Reviewed the exact editor snapshot."}}
        if any(m.role == "user" and m.content == PROVIDER_TOOL_PROMPT for m in context):
            feedback = next((m for m in context if m.role == "tool"), None)
            if feedback is not None:
                assert "reported_cost_usd" not in feedback.content
                if changed_excerpts:
                    assert "Could not verify the exact excerpts" in feedback.content
                    assert "Search evidence." not in feedback.content and "outside the granted selection" not in feedback.content
                else:
                    assert "Search evidence." in feedback.content
                return {"message": {"role": "assistant", "content": PROVIDER_TOOL_FINAL}}
            assert any(tool.name == metered_tool for tool in kwargs["tools"])
            query = "fixtureEvidence" if metered_tool == "get_context" else "fixture"
            arguments = {"query": query, **({"top_k": 4 if changed_excerpts else 1}
                                             if metered_tool == "get_context" else {})}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "fixture-search", "type": "function",
                "function": {"name": metered_tool, "arguments": json.dumps(arguments)},
            }]}}
        if current.content.startswith("Operator's answer to a background question:\n"):
            source = json.loads(current.content.split("\n", 1)[1])
            assert source["items"] == [{"id": "note", "question": BACKGROUND_TEXT,
                                        "answer": {"text": BACKGROUND_ANSWER}}]
            assert not any(BACKGROUND_ANSWER in (m.content or "") for m in prior)
            [reply] = [m for m in prior if m.role == "tool"]
            native = json.loads(reply.content)
            assert native["question_id"] == source["question_id"] and native["state"] == "pending"
            with (root / "requests").open("a") as log:
                log.write("background follow-up\n")
            return {"message": {"role": "assistant", "content": BACKGROUND_RESULT}}
        if current.content not in (LOCAL_DRAFT, FRESH_ATTACHED) and any(
            m.role == "user" and m.content == QUESTION_PROMPT for m in context
        ):
            assert sum(m.role == "user" and m.content == QUESTION_PROMPT for m in context) == 1
            feedback = [m for m in context if m.role == "tool"]
            expiry = (root / "expire-question").exists()
            form = (root / "question-form").exists()
            background = (root / "background-question").exists()
            tool_name = "ask_user_in_background" if background else "ask_user_questions" if form else "ask_user_question"
            with (root / "requests").open("a") as log:
                log.write("answer feedback\n" if feedback else "ask\n")
            if not feedback:
                assert any(tool.name == tool_name for tool in kwargs["tools"])
                arguments = {"questions": [
                    {"id": "sections", "question": FORM_FIRST, "multi_select": True,
                     "choices": [{"id": "intro", "label": "Introduction"}, {"id": "checks", "label": "Checks"}]},
                    {"id": "note", "question": FORM_LAST},
                ]} if form else {
                    "question": QUESTION_TEXT,
                    "choices": [{"id": "brief", "label": "Brief"}, {"id": "full", "label": "Full"}],
                    **({"timeout_seconds": 5} if expiry else {}),
                }
                if background:
                    arguments = {"questions": [{"id": "note", "question": BACKGROUND_TEXT}],
                                 "timeout_seconds": 5 if (root / "timed-background").exists() else 0,
                                 "answer_window_seconds": 180}
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "ask-format", "type": "function", "function": {
                        "name": tool_name, "arguments": json.dumps(arguments),
                    },
                }]}}
            [answer] = feedback
            source = context[context.index(answer) - 1]
            assert source.tool_calls[0]["id"] == answer.tool_call_id == "ask-format"
            payload = json.loads(answer.content)
            if background:
                assert payload["state"] == "pending" and payload["questions"] == [{"id": "note", "state": "pending"}]
                return {"message": {"role": "assistant", "content": "Continuing while the note is pending."}}
            if form:
                assert source.tool_calls[0]["function"]["name"] == tool_name
                assert payload["state"] == "answered" and payload["questions"] == [
                    {"id": "sections", "state": "answered", "answer": {"choice_ids": ["intro", "checks"]}},
                    {"id": "note", "state": "answered", "answer": {"text": FORM_NOTE}},
                ]
                assert not any(m.role == "user" and FORM_NOTE in m.content for m in context)
                return {"message": {"role": "assistant", "content": "Prepared the selected sections and note."}}
            if expiry:
                assert payload["state"] == "expired" and "answer" not in payload
                return {"message": {"role": "assistant", "content": "The format question expired."}}
            assert payload["state"] == "answered" and payload["answer"] == {"choice_id": "brief"}
            assert not any(m.role == "user" and m.content == "brief" for m in context)
            return {"message": {"role": "assistant", "content": "Prepared the brief summary."}}
        if current.content.endswith(CONTINUE_STEERED_TURN):
            assert sum(m.role == "user" and m.content == NEXT_PROMPT for m in prior) == 1
            assert not any(FIRST_STEER in m.content or SECOND_STEER in m.content for m in prior)
            [correction] = [text for text in (FIRST_STEER, SECOND_STEER) if text in current.content]
            with (root / "requests").open("a") as log:
                log.write(correction + "\n")
            response = "Applied first correction." if correction == FIRST_STEER else "Applied both corrections."
            return {"message": {"role": "assistant", "content": response}}
        if current.content in {LOCAL_DRAFT, FRESH_ATTACHED}:
            if image_case:
                assert [image for row in context for image in row.metadata.get("inline_images", ())] == [
                    {"data": QUEUED_IMAGE, "media_type": "image/png"},
                ]
                if current.content == LOCAL_DRAFT:
                    assert prior[-1].metadata["inline_images"][0]["data"] == QUEUED_IMAGE
            with (root / "owner-prompts").open("a") as log:
                log.write(current.content + "\n")
            response = "Local draft completed." if current.content == LOCAL_DRAFT else "Fresh attached prompt completed."
            if current.content == FRESH_ATTACHED and (root / "structured-companion").exists():
                response = json.dumps({"finding": response})
            return {"message": {"role": "assistant", "content": response}}
        if current.content == NEXT_PROMPT or (GUIDED_TEXT_RULE in current.content and current.content.endswith(NEXT_PROMPT)):
            if (root / "archived-prefix").exists():
                assert [m.content for m in prior] == ["Earlier prompt", "", "Old result", "Earlier answer"]
                assert prior[1].tool_calls[0]["id"] == prior[2].tool_call_id == "prior-read"
            else:
                assert prior == []
            with (root / "requests").open("a") as log:
                log.write("after archive\n")
            if crash == "model":
                reached.set()
                await asyncio.Event().wait()
            if kwargs.get("stream"):
                async def chunks():
                    if (root / "companion-live").exists():
                        yield {"choices": [{"delta": {"content": "<ThIn"}}]}
                        yield {"choices": [{"delta": {"content": "K>private preview</tHiNk>Response in progress."}}]}
                        reached.set()
                        while not (root / "live-more").exists():  # noqa: ASYNC110 - released by the terminal test process
                            await asyncio.sleep(0.025)
                        yield {"choices": [{"delta": {"content": " Another visible fragment."}}]}
                        while not (root / "live-finish").exists():  # noqa: ASYNC110 - released by the terminal test process
                            await asyncio.sleep(0.025)
                        yield {"choices": [{"delta": {"content": " Final saved answer."}, "finish_reason": "stop"}]}
                        return
                    yield {"choices": [{"delta": {"content": "Verified conversation "}}]}
                    if (root / "stream-quiet-close").exists():
                        return
                    yield {"choices": [{"delta": {"content": "continued."}, "finish_reason": "stop"}]}

                return chunks()
            return {"message": {"role": "assistant", "content": "Verified conversation continued."}}
        if (root / "archived-prefix").exists():
            original = next(m for m in context if m.role == "user" and m.content == PROMPT)
            context = context[context.index(original):]
        if (root / "steer-approval").exists():
            feedback = [m for m in context if m.role == "tool"]
            if feedback and feedback[-1].tool_call_id == "patch_file":
                assert FIRST_STEER in current.content
                assert not any(FIRST_STEER in (m.content or "") for m in context if m is not current)
                (root / "steered-feedback").touch()
            else:
                assert FIRST_STEER not in current.content
        if (root / "acp-dirty").exists() and any(
            message.role == "tool" and message.tool_call_id == "patch_file"
            and "Editor buffer differs" in message.content for message in context
        ):
            with (root / "requests").open("a") as log:
                log.write("request\n")
            return {"message": {"role": "assistant", "content": "Save the editor buffer before retrying the edit."}}
        return await respond(context=context, **kwargs)

    async def reply(*, context, **kwargs):
        from wairu.sessions.tool_outcomes import LEGACY_OUTPUT_LIMIT_REDRAFT, OUTPUT_LIMIT_REDRAFT

        output_limit = root / "output-limit"
        query = next(m.content for m in reversed(context) if m.role == "user")
        if output_limit.is_file() and query in (LEGACY_OUTPUT_LIMIT_REDRAFT, OUTPUT_LIMIT_REDRAFT):
            case = output_limit.read_text()
            assert query == (LEGACY_OUTPUT_LIMIT_REDRAFT if case == "legacy" else OUTPUT_LIMIT_REDRAFT)
            assert kwargs.get("stream") and not kwargs.get("tools")
            assert any(m.role == "assistant" and m.content == "Clipped first answer." for m in context)
            assert any(m.role == "tool" and "file checked" in m.content for m in context)
            if case == "json":
                assert any(m.role == "user" and m.content.endswith(REDRAFT_JSON_SUFFIX) for m in context)
                assert "Keep the user's requested format" in query
            with (root / "requests").open("a") as log:
                log.write("redraft\n")

            async def redraft():
                truncated = case == "twice"
                text = "Clipped compact answer." if truncated else "The edit was applied and the verifier passed."
                if case == "json":
                    text = '{"verified":true}'
                yield {"choices": [{"index": 0, "delta": {"content": text},
                                    "finish_reason": "length" if truncated else "stop"}]}

            return redraft()
        response = await fixture_reply(context=context, **kwargs)
        if not kwargs.get("stream") or not isinstance(response, dict):
            return response

        def event(delta, finish=None):
            return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        async def tool_stream():
            message = response["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                content = message.get("content", "")
                if content == "Verified the edit." and (premature := root / "acp-show-premature-completion").exists():
                    premature.unlink()
                    content = PREMATURE_ACP_COMPLETION
                limited = output_limit.is_file() and content == "Verified the edit."
                yield event({"content": "Clipped first answer." if limited else content}, "length" if limited else "stop")
                return
            yield event({"content": "Preparing a tool call. "})
            for index, call in enumerate(calls):
                name = call["function"]["name"]
                arguments = call["function"]["arguments"]
                if (root / "invalid-stream-schema").is_file():
                    arguments = '{"path": 1}'
                split = len(arguments) // 2
                yield event({"tool_calls": [{
                    "index": index, "id": call["id"], "type": "function",
                    "function": {"name": name, "arguments": arguments[:split]},
                }]})
                if crash == "tool-stream-fragment":
                    reached.set()
                    await asyncio.Event().wait()
                yield event({"tool_calls": [{
                    "index": index, "function": {"arguments": arguments[split:]},
                }]})
            yield event({}, "tool_calls")

        return tool_stream()

    provider.chat_completion.side_effect = reply
    if crash == "output-limit-settled":
        original_add = CodingReceipts.add

        async def cut_after_output_limit(self, kind, key, **body):
            await original_add(self, kind, key, **body)
            if kind == "attempt.settled" and body.get("stream_finish_reason") == "length":
                (root / "length-saved").touch()
                await asyncio.Event().wait()

        CodingReceipts.add = cut_after_output_limit
    admission_field = {"background-admitted": "background_reply", "submission-admitted": "submission_id"}.get(crash)
    if admission_field:
        original_add = CodingReceipts.add

        async def cut_admission(self, kind, key, **body):
            await original_add(self, kind, key, **body)
            if kind == "turn.opened" and body.get(admission_field):
                reached.set()
                await asyncio.Event().wait()

        CodingReceipts.add = cut_admission
    if crash == "local-followup-admitted":
        original_add = CodingReceipts.add

        async def cut_local_followup(self, kind, key, **body):
            await original_add(self, kind, key, **body)
            if kind == "turn.opened" and body.get("display_prompt") == LOCAL_DRAFT:
                os.kill(os.getpid(), signal.SIGKILL)

        CodingReceipts.add = cut_local_followup
    if crash == "steer-pinned":
        original_add = CodingReceipts.add

        async def cut_after_steering_pin(self, kind, key, **body):
            await original_add(self, kind, key, **body)
            if kind == "attempt.started" and body.get("steering"):
                (root / "steer-pinned").touch()
                await asyncio.Event().wait()

        CodingReceipts.add = cut_after_steering_pin
    if crash == "cancel-stamped":
        original_add = CodingReceipts.add

        async def cut_after_stop(self, kind, key, **body):
            await original_add(self, kind, key, **body)
            if kind == "turn.cancelled":
                reached.set()
                await asyncio.Event().wait()

        CodingReceipts.add = cut_after_stop
    if crash in {"attached-before", "attached-admitted"}:
        from avui import Application

        original_add = CodingReceipts.add

        async def cut_admission(self, kind, key, **body):
            if kind == "turn.opened" and body.get("submission_id"):
                if crash == "attached-admitted":
                    await original_add(self, kind, key, **body)
                reached.set()
                await asyncio.Event().wait()
            await original_add(self, kind, key, **body)

        async def pump_until_cut(self):
            await asyncio.Event().wait()

        CodingReceipts.add = cut_admission
        Application.run_until_stopped = pump_until_cut
    if crash == "fork":
        fork_session = LLMCore.fork_session

        async def after_fork(self, *args, destination_id=None, **kwargs):
            await fork_session(self, *args, destination_id=destination_id, **kwargs)
            reached.set()
            await asyncio.Event().wait()

        LLMCore.fork_session = after_fork
    if crash == "archive-noise":
        from tests.fixtures.archive_host import add_archive_noise

        add_archive_noise()

    class Prompt:
        def __init__(self, **kwargs):
            self.submitted = not initial

        async def prompt_async(self, label):
            if label.startswith("Question answer"):
                (root / "question-displayed").touch()
                await asyncio.Event().wait()
            if label.startswith("Approve patch_file"):
                (root / "prompted").touch()
                await asyncio.Event().wait()
            if label.startswith("Approve"):
                return "yes"
            if not self.submitted:
                self.submitted = True
                return initial if isinstance(initial, str) else PROMPT
            return "/quit"

    if mock_prompt:
        session.PromptSession = Prompt
    if terminal:
        from wairu.cli.main import main

        sys.argv[1:] = ["--config", "fixture.toml", *command]
        main()
        return
    result = CliRunner().invoke(app, ["--config", "fixture.toml", *command])
    output.put((result.exit_code, result.output, repr(result.exception)))


def _run_archive_host():
    _interactive_host(Path.cwd(), ["host", *sys.argv[1:]], "archive-noise", asyncio.Event(), None, False, terminal=True)


def archive_host_command(*, read_only: bool = False):
    entry = "from tests.fixtures.archive_host import run\nrun()"
    if not read_only:
        from llmcore.api import LLMCore

        if getattr(LLMCore, "supports_optional_default_provider", False) is not True:
            entry = "from tests.integration.test_interactive_coding import _run_archive_host\n_run_archive_host()"
    return sys.executable, "-c", python_test_entry(entry)


def _start(root, command, *, crash=None, initial=False):
    context = multiprocessing.get_context("spawn")
    marker, output = context.Event(), context.Queue()
    process = context.Process(
        target=_interactive_host, args=(root, command, crash, marker, output, initial),
    )
    process.start()
    return process, marker, output


def _complete(root, command, *, initial=False):
    process, _, output = _start(root, command, initial=initial)
    try:
        code, text, exception = output.get(timeout=50)
        assert code == 0, (text, exception)
        return text
    finally:
        _stop(process, output)


def _stop(process, output):
    if process.is_alive():
        process.kill()
    process.join(10)
    output.close()


def _eventually(process, output, check, *, timeout=35):
    deadline = time.monotonic() + timeout
    while process.is_alive() and time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.025)
    if not process.is_alive():
        pytest.fail(str(output.get(timeout=2)))
    pytest.fail("Interactive host never reached the expected boundary")


def _turn(root, *, home=None):
    journal = SessionJournal((home or root) / ".local/share/wairu/journal")
    try:
        streams = journal.streams(str(root), "coding")
    except (FileNotFoundError, UninitializedJournal):
        return None
    if not streams:
        return None
    [stream] = streams
    turn = CodingReceipts(journal, str(root), stream["id"], parent=stream["parent"])
    turn.load()
    return turn


def _turn_closed(root):
    turn = _turn(root)
    return turn is not None and turn.closed is not None


@pytest.mark.parametrize(("tool", "changed"), [("web_search", False), ("get_context", False), ("get_context", True)],
                         ids=["web_search", "get_context", "changed-excerpts"])
def test_provider_tool_usage_survives_owner_exit_without_a_second_call(workspace, monkeypatch, tool, changed):
    from types import SimpleNamespace

    from wairu.repl.usage_stats import usage_rows
    from wairu.sessions.provider_tool_usage import read_conversation_tool_usage

    monkeypatch.setenv("HOME", str(workspace))
    monkeypatch.chdir(workspace)
    (workspace / "metered-provider-tool").write_text(tool)
    with (workspace / "fixture.toml").open("a") as config:
        if tool == "get_context":
            pytest.importorskip("semantiscan")
            (workspace / "code-source.py").write_text("fixtureEvidence = 7\n")
            if changed:
                (workspace / "changed-code-context").touch()
                for ordinal in range(2, 5):
                    (workspace / f"extra-source-{ordinal}.py").write_text(f"fixtureEvidence = {ordinal}\n")
            config.write('\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\n')
        else:
            config.write('\n[wairu.plugins.web]\nenabled=true\nnative_search="on"\n')
    profile = ["run", "--engine", "lite", "--no-tui", "--session", "owner", "--record-turns"]
    owner, reached, output = _start(workspace, profile, crash="provider-tool-result", initial=PROVIDER_TOOL_PROMPT)
    try:
        _eventually(owner, output, reached.is_set)
        turn = _turn(workspace)
        assert turn.closed is None and len(turn.results) == 1
        if tool == "get_context":
            result = next(iter(turn.results.values()))["result"]["result"]
            if changed:
                assert result["status"] == "error" and result["answer"] == "" and result["sources"] == []
                assert result["prepared_context"] == {
                    "status": "changed", "position": 2,
                    "evidence": {"state": "observed", "prepared_count": 5, "unadmitted_count": 1, "positions": [5]},
                }
                assert [row["state"] for row in result["passages"]] == ["unverified"] * 4
                assert [row["prepared"] for row in result["passages"]] == [
                    {"status": "matched", "position": 2}, {"status": "changed", "position": 1},
                    {"status": "absent"}, {"status": "ambiguous"},
                ]
            else:
                assert result["prepared_context"]["status"] == "matched"
                [passage] = result["passages"]
                assert passage["state"] == "included" and passage["file_path"] == "code-source.py"
                [source] = result["sources"]
                assert source["file_revision"] == passage["file_revision"]
    finally:
        _stop(owner, output)

    show = _complete(workspace, [*profile, "--resume-turn", turn.id])
    assert PROVIDER_TOOL_FINAL in " ".join(show.split())
    assert (workspace / "provider-tool-calls").read_text().splitlines() == [tool]
    [usage] = read_conversation_tool_usage(turn.journal, str(workspace), "owner")
    assert usage == (tool, {"provider": "fixture", "configured_instance": "fixture", "model": "review-model",
                           "prompt_tokens": 40, "completion_tokens": 7, "reported_cost_usd": 0.001})
    assert not read_conversation_tool_usage(turn.journal, str(workspace), "other")
    current = SimpleNamespace(get_session_info=lambda: {"session_id": "owner"}, _record_coding_turns=True)
    stats = dict(asyncio.run(usage_rows(current, "session")))
    assert stats["Saved provider tool tokens"] == "40 in / 7 out · 1/1 complete"
    assert stats["Saved provider tool fees"] == "$0.001000 USD · 1/1 reported"
    last = dict(asyncio.run(usage_rows(current, "last")))
    assert turn.id in last["Last recorded turn"]
    label = f"Saved provider tools · {tool} · fixture:review-model"
    assert stats[label] == last[label] == (
        "40 in / 7 out · 1/1 complete · Estimate Unavailable · Provider fees $0.001000 USD · 1/1 reported"
    )


def _command(args, error=None):
    from wairu.cli.main import app

    result = CliRunner().invoke(app, args)
    if error:
        assert result.exit_code == 2 and error in result.output, (result.output, result.exception)
        return None
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


def _pending(root):
    turn = _turn(root)
    if turn is not None and turn.requests and (root / "prompted").exists():
        return turn
    return None


HOST = (sys.executable, "-c", "from wairu.cli.main import main; main()", "host")


async def _approve_via_host(workspace, turn_id, pending):
    request_id = pending["request_id"]
    target = {"turn_id": turn_id, "request_id": request_id}
    async with connect_host(workspace, command=HOST, read_only=True) as observer:
        assert "interaction.decide" not in observer.hello["capabilities"]
        instance = observer.hello["instance_id"]
        snapshot = await observer.call("session.load", turn_id=turn_id)
        assert snapshot["pending_approvals"] == [pending]
        page = await observer.call("session.read", turn_id=turn_id, limit=1)
        assert page["has_more"] and page["next_after"] == 1 and page["through_seq"] == snapshot["through_seq"]
        assert PROMPT not in json.dumps(page)
        transcript = [record async for part in observer.transcript_pages(turn_id, limit=2)
                      for record in part["records"]]
        assert transcript[0]["text"] == PROMPT
        assert [(row["request_id"], row["seq"]) for row in transcript if row["kind"] == "approval.requested"] == [
            (request_id, pending["sequence"]),
        ]
        review = await observer.call("interaction.read", **target)
        assert review["tool"] == "patch_file" and review["state"] == "pending"
        assert "value = 2" in review["diff"] and review["arguments"]["path"] == "answer.py"
        args = {**target, "at": review["through_seq"], "approved": True,
                "arguments_sha256": review["arguments_sha256"]}
        with pytest.raises(HostError) as forbidden:
            await observer.call("interaction.decide", **args)
        assert forbidden.value.error["code"] == "forbidden"

    async with connect_host(workspace, command=HOST) as first, connect_host(workspace, command=HOST) as second:
        assert len({first.hello["instance_id"], second.hello["instance_id"], instance}) == 3
        assert await first.call("interaction.read", **target) == review
        for stale in ({**args, "at": 1}, {**args, "arguments_sha256": "0" * 64}):
            with pytest.raises(HostError) as conflict:
                await first.call("interaction.decide", **stale)
            assert conflict.value.error["code"] == "conflict"
        accepted, repeated = await asyncio.gather(first.call("interaction.decide", **args),
                                                   second.call("interaction.decide", **args))
        assert accepted == repeated and accepted["sequence"] == review["through_seq"] + 1
        with pytest.raises(HostError) as conflict:
            await second.call("interaction.decide", **{**args, "approved": False})
        assert conflict.value.error["code"] == "conflict"
    return snapshot["through_seq"]


async def _verify_host_catchup(workspace, turn, from_seq, request_id):
    async with connect_host(workspace, command=HOST, read_only=True) as observer:
        after = from_seq
        records = []
        while True:
            page = await observer.call("session.read", turn_id=turn.id, after_seq=after, limit=2)
            records.extend(page["events"])
            after = page["next_after"]
            if not page["has_more"]:
                break
        expected = turn.journal.events(str(workspace), "coding", turn.id, after=from_seq)
        assert [(row["seq"], row["kind"]) for row in records] == [(row["seq"], row["kind"]) for row in expected]
        [decision] = [
            row for row in records
            if row["kind"] == "approval.decided" and row.get("request_id") == request_id
        ]
        assert decision["approved"] is True
        resolved = await observer.call("interaction.read", turn_id=turn.id, request_id=decision["request_id"])
        assert resolved["state"] == "decided" and resolved["sequence"] == decision["seq"]
        snapshot = await observer.call("session.load", turn_id=turn.id)
        assert snapshot["closed"] and snapshot["through_seq"] == after == turn.tail
        transcript = [
            record async for part in observer.transcript_pages(turn.id, after_seq=from_seq, limit=2, follow=True)
            for record in part["records"]
        ]
        assert [row["seq"] for row in transcript if row.get("request_id") == request_id] == [decision["seq"]]
        assert [row["text"] for row in transcript if row["kind"] == "turn.closed"] == [turn.closed["response"]]


@pytest.mark.parametrize("transport", ("cli", "stdio"))
def test_interactive_edit_approved_by_second_client_recovers_without_reexecution(workspace, monkeypatch, transport):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from wairu.repl.recovery import TurnRecovery
    from wairu.repl.usage_stats import status_rows

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    (workspace / "reuse-ids").touch()
    process, marker, output = _start(
        workspace, ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"],
        crash="patch_file", initial=True,
    )
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [pending] = _command(["turn", "show", turn.id])["pending_approvals"]
        assert pending["tool"] == "patch_file" and pending["step"] == 1
        events = _command(["turn", "show", turn.id, "--events"])
        request = next(row for row in events if row["seq"] == pending["sequence"])
        assert "value = 2" in request["body"]["diff"]
        if transport == "cli":
            report = _command(["turn", "recovery", turn.id, "--json"])
            assert report["phase"] == "approval" and report["coordinator_active"]
            assert report["approvals"] == [{k: pending[k] for k in ("sequence", "step", "tool")}]
            [edit] = report["recorded_work"]["edits"]
            assert edit["state"] == "awaiting approval" and edit["review_sequence"] == pending["sequence"]
            assert edit["approval_sequence"] is edit["effect_sequence"] is edit["result_sequence"] is None
            assert edit["files"] == [{"path": "answer.py", "state": "not started"}]
            assert "value = 2" not in json.dumps(report)
            session = SimpleNamespace(
                session_id="owner", _record_coding_turns=True,
                get_session_info=lambda: {"session_id": "owner", "engine": "lite"},
                _pending_recorded_turn=AsyncMock(return_value=turn.id),
            )
            status = dict(asyncio.run(status_rows(session)))
            assert status["Turn recovery"] == "Awaiting tool approval · /recovery"
            text = asyncio.run(TurnRecovery(session).command("recovery", ""))
            assert "Awaiting tool approval" in text and f"Approval #{pending['sequence']}" in text
            assert "/retry-provider" not in text
        if transport == "stdio":
            from_seq = asyncio.run(_approve_via_host(workspace, turn.id, pending))
        else:
            decide = ["turn", "decide", turn.id, pending["request_id"]]
            cursor = str(pending["sequence"])
            _command([*decide, "allow", "--session", "other", "--at", cursor], error="different")
            _command([*decide, "allow", "--session", "owner", "--at", "1"], error="Stale")
            args = [*decide, "allow", "--session", "owner", "--at", cursor]
            approved = _command(args)
            assert approved["sequence"] == pending["sequence"] + 1
            assert _command(args) == approved
            _command([*decide, "deny", "--session", "owner", "--at", cursor], error="different decision")
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)

    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "checks").exists()
    pending_turn = _turn(workspace)
    assert pending_turn.opened["llmcore_session_id"] == "owner"
    assert pending_turn.closed is None and pending_turn.status()["pending_approvals"] == []
    if transport == "cli":
        report = _command(["turn", "recovery", turn.id, "--json"])
        assert report["phase"] == "effects" and not report["coordinator_active"]
        [effect] = report["effects"]
        assert effect["tool"] == "patch_file" and effect["sequence"] == pending_turn.effect_sequences["1/wire/id"]
        [edit] = report["recorded_work"]["edits"]
        assert edit["operation"] == 1 and edit["effect_sequence"] == effect["sequence"]
        assert edit["state"] == "outcome unconfirmed" and edit["result_sequence"] is None
        assert edit["files"] == [{"path": "answer.py", "state": "unknown"}]
    resume = ["run", "--engine", "lite", "--no-tui", "--resume-turn", turn.id]
    text = _complete(workspace, resume)
    assert "Verified the edit." in text
    closed = _turn(workspace)
    assert closed.closed["response"] == "Verified the edit."
    assert closed.results["1/wire/id"]["result"]["recovery"] == "post_image_observed"
    sends = (workspace / "requests").read_text()
    assert sends.splitlines() == ["request"] * 4
    assert "Verified the edit." in _complete(workspace, resume)
    assert (workspace / "requests").read_text() == sends
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    if transport == "stdio":
        asyncio.run(_verify_host_catchup(workspace, closed, from_seq, pending["request_id"]))


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_avui_turn_attachment_approves_then_follows_a_recovered_turn(workspace, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.setenv("HOME", str(workspace))
    (workspace / "reuse-ids").touch()
    observer = workspace / "observer-home"
    observer.mkdir()
    process, marker, output = _start(
        workspace, ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"],
        crash="patch_file", initial=True,
    )
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        with TemporaryDirectory(prefix="wairu-turn-") as directory, ExitStack() as hosts:
            endpoint = Path(directory) / "host.sock"
            listener = hosts.enter_context(local_host(workspace, workspace, endpoint))

            def disconnect():
                _eventually(process, output, marker.is_set)
                process.kill()
                process.join(5)
                assert process.exitcode < 0 and (workspace / "answer.py").read_text() == "value = 2\n"
                listener.kill()
                assert listener.wait(timeout=5) < 0
                return b""

            def recover():
                hosts.enter_context(local_host(workspace, workspace, endpoint))
                text = _complete(workspace, ["run", "--engine", "lite", "--no-tui", "--resume-turn", turn.id])
                assert "Verified the edit." in text
                return b""

            command = [
                sys.executable, "-c", "from wairu.cli.main import main; main()",
                "turn", "attach", turn.id, "--socket", str(endpoint),
            ]
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [
                    (b"patch_file requires approval", b"\x1br"),
                    (("hunk 1/1", "value = 2"), b"\x1ba"),
                    (b"Decision recorded", disconnect),
                    (b"Shared host unavailable", recover),
                    (b"Verified the edit.", b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
    finally:
        _stop(process, output)
    assert not (observer / ".local/share/wairu/journal").exists()
    assert _turn(workspace).closed["response"] == "Verified the edit."
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


_CUT_APPROVAL_CONNECTION = """
import json
import sys
from pathlib import Path
from threading import Event
from wairu.cli.main import main
from wairu.host.protocol import HostConnection

mode = sys.argv.pop(1)
traffic = Path("approval-traffic")
send = HostConnection.reply
competing_decision = Event()

def reply(self, frame):
    request = json.loads(frame)
    method = request["method"]
    if method != "interaction.decide":
        response = send(self, frame)
        if mode == "uncommitted" and method == "interaction.read" and traffic.exists():
            if json.loads(response).get("result", {}).get("state") == "pending":
                assert Path("answer.py").read_text() == "value = 1\\n"
                assert Path("requests").read_text().splitlines() == ["request"] * 2
                with traffic.open("a") as log:
                    log.write("pending after cut\\n")
        return response
    first = not traffic.exists()
    with traffic.open("a") as log:
        log.write("allow\\n" if request["params"]["approved"] else "deny\\n")
    if mode == "opposing" and first:
        assert competing_decision.wait(10)
        raise ConnectionResetError("Fixture closes after another client decides")
    if mode == "uncommitted" and first:
        raise ConnectionResetError("Fixture closes this connection before dispatch")
    response = send(self, frame)
    if mode == "committed" and first and "result" in json.loads(response):
        raise ConnectionResetError("Fixture closes this connection after commit")
    if mode == "opposing" and json.loads(response).get("result", {}).get("approved") is False:
        competing_decision.set()
    return response

HostConnection.reply = reply
main()
"""


@pytest.mark.parametrize("cut", [
    "review", "uncommitted", "committed", "opposing", "committed-denial",
    "mixed-review", "mixed-opposing", "mixed-committed-denial",
])
@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_approval_client_disconnect_leaves_the_owner_running(workspace, monkeypatch, cut):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    mixed = cut.startswith("mixed-")
    cut = cut.removeprefix("mixed-")
    monkeypatch.setenv("HOME", str(workspace))
    viewer = workspace / "viewer-home"
    viewer.mkdir()
    reason = "Keep the original value for this check." if cut == "committed-denial" else None
    approved = cut not in {"opposing", "committed-denial"}
    final = "Verified the edit." if approved else "Edit was denied."
    if not approved:
        (workspace / "deny-patch").touch()
    if reason:
        (workspace / "denial-reason").write_text(reason)
    owner, _, output = _start(
        workspace, ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"], initial=True,
    )
    try:
        turn = _eventually(owner, output, lambda: _pending(workspace))
        [pending] = turn.status()["pending_approvals"]
        target = {"turn_id": turn.id, "request_id": pending["request_id"]}
        with TemporaryDirectory(prefix="wairu-approval-") as directory:
            endpoint = Path(directory) / "host.sock"
            server = (sys.executable, "-c", _CUT_APPROVAL_CONNECTION, "committed" if reason else cut, "host")
            with local_host(workspace, workspace, endpoint, command=server) as listener:
                async def inspect():
                    async with ready_socket(listener, endpoint, workspace) as client:
                        return client.hello["instance_id"], await client.call("interaction.read", **target)

                instance, reviewed = asyncio.run(inspect())
                assert reviewed["state"] == "pending" and "+value = 2" in reviewed["diff"]
                command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                           "turn", "attach", turn.id, "--socket", str(endpoint)]
                position = pending["sequence"]
                if mixed:
                    async def mixed_header():
                        async with ready_socket(listener, endpoint, workspace) as client:
                            [header] = await client.mixed_pending_approvals(turn.id)
                            return header

                    header = asyncio.run(mixed_header())
                    assert header["engine"] == "lite" and header["turn_id"] == turn.id
                    assert header["seq"] == position and header["request_id"] == pending["request_id"]
                    position = header["position"]
                    command += ["--conversation", "--include-darwin"]
                decide = (f"/deny {position} {reason}\r" if reason else f"/allow {position}\r").encode()
                env = {**os.environ, "HOME": str(viewer), "TERM": "xterm-256color"}
                waiting = b"Approval waiting" if mixed else b"patch_file requires approval"
                opening = [(waiting, b"/review\r")]

                def check_pending():
                    assert listener.poll() is None and owner.is_alive()
                    assert asyncio.run(inspect()) == (instance, reviewed)
                    assert (workspace / "answer.py").read_text() == "value = 1\n"
                    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
                    return b""

                if cut == "review":
                    run_terminal_case(command, env, [*opening, (b"+value = 2", b"\x11")],
                                      cwd=workspace, dimensions=(24, 80), line_input=False, visible=True)
                    check_pending()
                actions = [*opening, (b"+value = 2", decide)]
                if cut == "opposing":
                    async def deny_from_second_client():
                        async with ready_socket(listener, endpoint, workspace) as peer:
                            assert peer.hello["instance_id"] == instance
                            assert await peer.call("interaction.read", **target) == reviewed
                            return await peer.call("interaction.decide", **target, approved=False,
                                                   at=reviewed["through_seq"], arguments_sha256=reviewed["arguments_sha256"])

                    def deny():
                        assert asyncio.run(deny_from_second_client())["approved"] is False
                        return b""

                    actions.append((workspace / "approval-traffic", deny))
                confirmation = {"review": b"Decision recorded", "opposing": b"Denial confirmed",
                                "committed-denial": b"Denial confirmed"}
                if cut == "committed":
                    actions = [(b"patch_file requires approval", b"\x1br"), (("hunk 1/1", "value = 2"), b"\x1ba")]
                actions.append((confirmation.get(cut, b"Approval confirmed"), b"\x11"))
                run_terminal_case(command, env, actions, cwd=workspace, dimensions=(24, 80),
                                  line_input=False, visible=True)
                assert listener.poll() is None
                final_instance, receipt = asyncio.run(inspect())
                assert final_instance == instance and receipt["state"] == "decided" and receipt["approved"] is approved
        code, text, failure = output.get(timeout=10)
        assert code == 0 and final in text, (text, failure)
    finally:
        _stop(owner, output)
    compared = {"uncommitted": ["allow", "pending after cut", "allow"], "opposing": ["allow", "deny"],
                "committed-denial": ["deny", "deny"]}
    expected = compared.get(cut, ["allow"])
    assert (workspace / "approval-traffic").read_text().splitlines() == expected
    closed = _turn(workspace)
    key = closed.call_key(1, "patch_file")
    assert closed.approval_sequences[key] == receipt["sequence"] == pending["sequence"] + 1
    assert closed.closed["response"] == final
    if reason:
        assert closed.approvals[key]["denial_reason"] == reason
        assert closed.results[key]["result"]["denial_reason"] == reason
    handlers = (workspace / "handlers").read_text().splitlines()
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (4 if approved else 3)
    if approved:
        assert closed.effect_sequences[key] > receipt["sequence"]
        assert (workspace / "answer.py").read_text() == "value = 2\n"
        assert (workspace / "checks").read_text().splitlines() == ["file checked"]
        assert handlers == ["read_file_lines", "patch_file", "run_command"]
    else:
        assert key not in closed.effect_sequences and not (workspace / "checks").exists()
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        assert handlers == ["read_file_lines"]
    assert not (viewer / ".local/share/wairu/journal").exists()


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_avui_conversation_follows_archive_and_approves_the_successor_turn(workspace, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.setenv("HOME", str(workspace))
    observer = workspace / "observer-home"
    observer.mkdir()
    profile = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    original, marker, output = _start(workspace, profile, crash="model", initial=NEXT_PROMPT)
    successor_output = None
    try:
        _eventually(original, output, marker.is_set)
        anchor = _turn(workspace)
        original.kill()
        original.join(5)
        assert original.exitcode < 0
        with TemporaryDirectory(prefix="wairu-conv-") as directory, ExitStack() as stack:
            endpoint = Path(directory) / "host.sock"
            first_host = stack.enter_context(local_host(workspace, workspace, endpoint))

            async def transcript(host, *, after=0):
                async with ready_socket(host, endpoint, workspace) as client:
                    pages = [part async for part in client.conversation_pages(anchor.id, limit=2, after_position=after)]
                    return pages[-1]["next_after"], [record for part in pages for record in part["records"]]

            cursor, records = asyncio.run(transcript(first_host))
            assert [row["text"] for row in records if row["kind"] == "turn.opened"] == [NEXT_PROMPT]

            def disconnect():
                first_host.kill()
                assert first_host.wait(timeout=5) < 0
                return b""

            def continue_conversation():
                nonlocal approval_position, second_host, successor_output
                archive = json.loads(_complete(workspace, [
                    "turn", "archive", anchor.id, "--session", "owner", "--at", str(anchor.tail),
                ]))
                assert archive["destination_session"] != anchor.opened["llmcore_session_id"]
                second_host = stack.enter_context(local_host(workspace, workspace, endpoint))
                process, _, successor_output = _start(workspace, profile, initial=True)
                stack.callback(_stop, process, successor_output)

                def requested():
                    turn_id = pending_interactive(anchor.journal, str(workspace), "owner")
                    if turn_id == anchor.id or turn_id is None:
                        return None
                    turn = CodingReceipts(anchor.journal, str(workspace), turn_id, parent="owner")
                    turn.load()
                    return turn if turn.requests and (workspace / "prompted").exists() else None

                turn = _eventually(process, successor_output, requested)
                assert turn.opened["llmcore_session_id"] == archive["destination_session"]
                [request] = turn.requests.values()
                _, suffix = asyncio.run(transcript(second_host, after=cursor))
                assert [(row["kind"], row["turn_id"]) for row in suffix[:3]] == [
                    ("archive.requested", anchor.id), ("turn.archived", anchor.id), ("turn.opened", turn.id),
                ]
                [pending] = [row for row in suffix if row["kind"] == "approval.requested"]
                assert (pending["turn_id"], pending["seq"], pending["request_id"]) == (
                    turn.id, request["sequence"], request["request_id"],
                )
                approval_position = pending["position"]
                assert approval_position > pending["seq"]
                return b""

            approval_position = None
            second_host = None
            command = [
                sys.executable, "-c", "from wairu.cli.main import main; main()",
                "turn", "attach", anchor.id, "--socket", str(endpoint), "--conversation",
            ]
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [
                    (NEXT_PROMPT.encode(), disconnect),
                    (b"unavailable", continue_conversation),
                    (b"patch_file requires approval", b"/review\r"),
                    (b"+value = 2", lambda: f"/allow {approval_position}\r".encode()),
                    (b"Verified the edit.", b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
            result, text, error = successor_output.get(timeout=10)
            assert result == 0 and "Verified the edit." in text, (text, error)
            _, suffix = asyncio.run(transcript(second_host, after=cursor))
            assert [row["text"] for row in suffix if row["kind"] == "turn.closed"] == ["Verified the edit."]
            assert len({row["position"] for row in suffix}) == len(suffix)
    finally:
        _stop(original, output)
    assert not (observer / ".local/share/wairu/journal").exists()
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


@pytest.mark.parametrize("disposition", ["resume", "archive"])
def test_operator_retries_answer_after_second_client_approved_the_settled_edit(workspace, monkeypatch, disposition):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    command = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    process, marker, output = _start(workspace, command, crash="provider-feedback", initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [pending] = turn.status()["pending_approvals"]
        _command([
            "turn", "decide", turn.id, pending["request_id"], "allow",
            "--session", "owner", "--at", str(pending["sequence"]),
        ])
        _eventually(process, output, marker.is_set)
        turn.load()
        assert turn.status()["provider_retry_eligible"]
        authorize = ["turn", "retry-provider", turn.id, "--at", str(turn.tail)]
        _command(authorize, error="Another coordinator owns this stream")
    finally:
        _stop(process, output)

    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "checks").exists()
    _command([*authorize[:-1], "1"], error="Turn changed")
    receipt = _command(authorize)
    assert _command(authorize) == receipt
    current = _command(["turn", "show", turn.id])
    assert current["provider_retry"] == {**receipt, "pending": True}
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3

    if disposition == "archive":
        archived = json.loads(_complete(workspace, [
            "turn", "archive", turn.id,
            "--session", "owner", "--at", str(current["through_seq"]),
        ]))
        assert archived["unconfirmed"] == {"model_step": 2, "effects": [], "session_hook": False}
        assert not _command(["turn", "show", turn.id])["provider_retry"]["pending"]
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
        assert not (workspace / "checks").exists()
        return

    resume = ["run", "--no-tui", "--resume-turn", turn.id]
    assert "Verified the edit." in _complete(workspace, resume)
    status = _command(["turn", "show", turn.id])
    assert status["closed"] and status["provider_retry"] == {**receipt, "pending": False}
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_attached_terminal_authorizes_a_reviewed_resend_without_dispatch(workspace, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    profile = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    process, marker, output = _start(workspace, profile, crash="provider-feedback", initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [pending] = turn.status()["pending_approvals"]
        _command(["turn", "decide", turn.id, pending["request_id"], "allow",
                  "--session", "owner", "--at", str(pending["sequence"])])
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)

    turn.load()
    at = turn.tail
    with TemporaryDirectory(prefix="wairu-retry-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, workspace, endpoint):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation"]
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
                [(b"watching conversation", b"/recovery\r"),
                 (f"/retry-provider {at} authorizes".encode(), f"/retry-provider {at}\r".encode()),
                 (b"Resend authorized", b"\x11")],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
    turn.load()
    authorization = turn.pending_provider_retry
    assert authorization["observed_sequence"] == at and authorization["step"] == 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    assert not (workspace / "checks").exists()
    assert "Verified the edit." in _complete(workspace, ["run", "--no-tui", "--resume-turn", turn.id])
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
@pytest.mark.parametrize("lost_reply", [False, True], ids=["reply", "lost-reply"])
def test_attached_terminal_archives_the_reviewed_unknown_effect(workspace, monkeypatch, lost_reply):
    pytest.importorskip("avui")
    from llmcore.api import LLMCore

    from tests.unit.test_avui_app import run_terminal_case

    if lost_reply and getattr(LLMCore, "supports_optional_default_provider", False) is not True:
        pytest.skip("requires a companion that can archive with an unavailable default provider")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    _seed_conversation(workspace)
    profile = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    process, marker, output = _start(workspace, profile, crash="shell-before-receipt", initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [pending] = turn.status()["pending_approvals"]
        _command(["turn", "decide", turn.id, pending["request_id"], "allow",
                  "--session", "owner", "--at", str(pending["sequence"])])
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)

    turn.load()
    at = turn.tail
    requests = (workspace / "requests").read_text()
    host_env = {**os.environ, **({"WAIRU_TEST_DROP_ARCHIVE_REPLY": "1"} if lost_reply else {})}
    with TemporaryDirectory(prefix="wairu-archive-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, workspace, endpoint, command=archive_host_command(), env=host_env):
            command = [sys.executable, "-c", "from wairu.cli.main import main; main()",
                       "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation"]
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
                [(b"watching conversation", b"/recovery\r"),
                 (b"Tool work needs reconciliation", b"/archive-review\r"),
                 (b"Unconfirmed run_command", f"/archive {at}\r".encode()),
                 (b"Turn archived. The next prompt uses 4 verified pre-turn messages", b"\x11")],
                cwd=workspace, dimensions=(24, 80), line_input=False, visible=True,
            )
    turn.load()
    assert turn.archived["reviewed_at"] == at and turn.archived["message_count"] == 4
    if lost_reply:
        assert (workspace / "archive-reply-dropped").is_file()
        assert (workspace / "archive-dispatches").read_text().splitlines() == ["archive"]
    assert (workspace / "requests").read_text() == requests
    assert "Verified conversation continued." in _complete(workspace, profile, initial=NEXT_PROMPT)
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"


def test_original_trace_explains_an_approval_before_and_after_restart(workspace, monkeypatch):
    from wairu.sessions.trace_explain import explain_trace_call

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    captures = workspace / "trace captures"
    captures.mkdir()
    profile = ["run", "--engine", "lite", "--no-tui", "--trace-dir", str(captures)]
    process, _, output = _start(workspace, [*profile, "--record-turns", "--session", "owner"], initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [request] = turn.status()["pending_approvals"]
        [path] = captures.glob("*.jsonl")

        def captured_patch():
            listing = explain_trace_call(path)
            return next((str(row["call"]) for row in listing["calls"] if row["tool"] == "patch_file"), None)

        selector = _eventually(process, output, captured_patch)
        pending = _command(["trace", "explain", str(path), selector])
        assert pending["catalog"] == "advertised" and pending["journal"]["disposition"] == "approval_pending"
        assert pending["journal"]["events"][0]["sequence"] == request["sequence"]
        pending_diff = _command(["turn", "diff", turn.id, "--json"])["selected"]
        assert pending_diff["state"] == "awaiting approval" and "+value = 2" in pending_diff["reviewed_diff"]
        assert pending_diff["review_sequence"] == request["sequence"] and pending_diff["result_sequence"] is None
    finally:
        _stop(process, output)
    original = path.read_bytes()
    decide_interactive_approval(turn.journal, str(workspace), turn.id, turn.parent,
                                request["request_id"], turn.tail, True)
    assert "Verified the edit." in _complete(workspace, [*profile, "--resume-turn", turn.id])
    after = _command(["trace", "explain", str(path), selector])
    assert not after["capture_closed"] and after["journal"]["disposition"] == "succeeded"
    assert [event["kind"] for event in after["journal"]["events"]] == [
        "approval.requested", "approval.decided", "effect.started", "tool.result",
    ]
    assert after["journal"]["proposal"] == pending["journal"]["proposal"] and original == path.read_bytes()
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    (workspace / "answer.py").write_text("value = 9  # edited after the turn\n")
    final_diff = _command(["turn", "diff", turn.id, "--json"])["selected"]
    assert final_diff["state"] == "applied" and final_diff["reviewed_diff"] == pending_diff["reviewed_diff"]
    assert final_diff["result_sequence"] == after["journal"]["events"][-1]["sequence"]

    from tests.unit.test_avui_app import run_terminal_case

    script = """import asyncio
from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

session = ReviewSession()
session.session_id = "owner"
asyncio.run(WairuAvui(session).run())
"""
    run_terminal_case(
        [sys.executable, "-c", script], {**os.environ, "TERM": "xterm-256color"},
        [(b"Enter sends", b"/diff\r"), (b"+value = 2", b"\x1b"), (b"Enter sends", b"/quit\r")],
        cwd=workspace, dimensions=(24, 80), line_input=False,
    )
    assert (workspace / "answer.py").read_text() == "value = 9  # edited after the turn\n"


def test_interactive_pending_preview_survives_death_and_rejects_changed_file(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    profile = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    process, _, output = _start(workspace, profile, initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
    finally:
        _stop(process, output)
    [request] = turn.status()["pending_approvals"]

    # Both clients observe the same immutable request. SQLite admits one decision.
    synchronized = Barrier(2)

    def decide(allow):
        synchronized.wait(timeout=5)
        try:
            return decide_interactive_approval(
                turn.journal, str(workspace), turn.id, "owner",
                request["request_id"], request["sequence"], allow,
            )
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(decide, [True, False]))
    (receipt,) = [result for result in results if result]
    assert receipt["sequence"] == request["sequence"] + 1
    assert len(_turn(workspace).approvals) == 1

    # Until the interrupted turn settles, the same parent cannot send new chat.
    plain = ["run", "--engine", "lite", "--no-tui", "--session", "owner"]
    output = _complete(workspace, plain, initial=True)
    assert f"Turn {turn.id} is pending. Use /recovery to inspect it or /resume-turn to continue." in " ".join(output.split())
    edited = workspace / "answer.py"
    edited.write_text("value = 1\n# externally updated\n")
    (workspace / "stale-approval").touch()
    resume = ["run", "--engine", "lite", "--no-tui", "--resume-turn", turn.id]
    text = _complete(workspace, resume)
    assert "The original edit is stale." in text
    assert edited.read_text() == "value = 1\n# externally updated\n"
    current = _turn(workspace)
    stale = current.call_key(1, "patch_file")
    assert current.closed and stale not in current.effects and current.approvals[stale]["approved"] == receipt["approved"]
    assert current.results[stale]["executed"] is False
    assert current.results[stale]["result"]["error_code"] == "stale_target"
    assert not current.status()["pending_approvals"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]


@pytest.mark.parametrize("required_check", [False, True], ids=["patch", "verified-patch"])
def test_installed_avui_replaces_a_stale_pending_patch_with_a_fresh_review(tmp_path, monkeypatch, required_check):
    pytest.importorskip("avui")
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import JournalConflict

    entry = Path(sys.executable).with_name("wairu-next")
    classic_entry = entry.with_name("wairu")
    if not entry.is_file() or not classic_entry.is_file():
        pytest.skip("Requires both installed Wairu launchers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    source, sibling = tmp_path / "answer.py", tmp_path / "sibling.py"
    source.write_text("value = 1\n")
    sibling.write_text("other = 1\n")
    (tmp_path / "verify.py").write_text(
        'from pathlib import Path\n'
        'assert Path("answer.py").read_text() == "value = 2\\n# owner\'s note\\n"\n'
        'assert Path("sibling.py").read_text() == "other = 2\\n"\n'
        'with Path("verified-runs").open("a") as log:\n    log.write("verified\\n")\n'
        'print("BATCH_PATCH_VERIFIED")\n'
    )
    legacy_rule = "Legacy workspace rule from the original launch."
    scoped_rule = "Workspace guidance available to newly admitted turns."
    (tmp_path / "WAIRU.md").write_text(legacy_rule)
    (tmp_path / "AGENTS.md").write_text(scoped_rule)
    reader = "read_file" if required_check else "read_file_lines"

    class StaleReview(Script):
        def answer(self, body):
            latest = body["messages"][-1]["content"]
            if "Read the current workspace guidance." in latest:
                assert scoped_rule in latest
                return "Using the current workspace guidance."
            results = [row for row in body["messages"] if row["role"] == "tool"]
            if not results:
                return "read-original", reader, {"path": "answer.py"}
            last = results[-1]
            if last["tool_call_id"] == "read-original":
                return "read-sibling", reader, {"path": "sibling.py"}
            if last["tool_call_id"] == "old-patch":
                assert "[stale_target]" in last["content"]
                assert 'reviewed versions for ["answer.py"]' in last["content"]
                assert "sibling.py" not in last["content"] and str(tmp_path) not in last["content"]
                return "read-current", reader, {"path": "answer.py"}
            if last["tool_call_id"] == "new-patch":
                assert json.loads(last["content"])["status"] == "applied"
                assert any(tool["function"]["name"] == "run_command" for tool in body["tools"])
                return "verify-patch", "run_command", {"command": "python3 -B verify.py"}
            if last["tool_call_id"] == "verify-patch":
                assert "BATCH_PATCH_VERIFIED" in last["content"]
                assert bool(body.get("tools")) is not required_check
                return "Applied and verified the refreshed patch."
            refreshed = last["tool_call_id"] == "read-current"
            read_id = "read-current" if refreshed else "read-original"
            read = json.loads(next(row["content"] for row in results if row["tool_call_id"] == read_id))
            if required_check:
                assert read["revision_status"] == "complete" and ("owner's note" in read["content"]) is refreshed
            else:
                assert any("owner's note" in line for line in read["lines"]) is refreshed
            sibling_read = json.loads(next(row["content"] for row in results if row["tool_call_id"] == "read-sibling"))
            return ("new-patch" if refreshed else "old-patch", "patch_files", {"files": [
                {"path": "answer.py", "expected_revision": read["revision"],
                 "edits": [{"old": "value = 1", "new": "value = 2"}]},
                {"path": "sibling.py", "expected_revision": sibling_read["revision"],
                 "edits": [{"old": "other = 1", "new": "other = 2"}]},
            ]})

    with replacement.serve(script := StaleReview()) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        home = Path(env["HOME"])
        profile = tmp_path / "wairu.toml"
        command = [str(entry), "--config", str(profile)]
        classic_command = [str(classic_entry), *command[1:], "run", "--engine", "lite", "--record-turns",
                           "--tui-backend", "avui", "--require-edit", "answer.py", "--require-edit", "sibling.py"]
        if required_check:
            classic_command.extend(("--require-check", "python3 -B verify.py"))
        with Peer(classic_command, env, tmp_path, 45, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Update both fixture files.\r")
            peer.terminal(b"/allow 1")
            peer.process.kill()
        turn = _turn(tmp_path, home=home)
        assert "workspace_instructions" not in turn.opened and legacy_rule in turn.opened["system_prompt"]
        assert turn.opened["revisioned_file_reads"] is True
        [original] = turn.status()["pending_approvals"]
        profile.write_text(profile.read_text() + "\nrevisioned_file_reads=false\n")
        source.write_text("value = 1\n# owner's note\n")
        with Peer([*command, "--continue"], env, tmp_path, 45, tmp_path / "after.log", screen=True) as peer:
            peer.terminal("fresh approval required · answer.py".encode())
            peer.terminal(b"/allow 2")
            latest = _turn(tmp_path, home=home)
            [current] = latest.status()["pending_approvals"]
            assert current["request_id"] != original["request_id"]
            with pytest.raises(JournalConflict, match="Stale approval"):
                decide_interactive_approval(turn.journal, str(tmp_path), turn.id, turn.parent,
                                            original["request_id"], original["sequence"], True)
            assert sibling.read_text() == "other = 1\n"
            peer.send(b"\x1br")
            peer.visible("Review approval 2", "hunk 1/2", "answer.py", "Tab details")
            peer.send(b"\x1b[C")
            peer.visible("hunk 2/2", "sibling.py", "other = 2")
            peer.send(b"\t")
            peer.visible("Tab diff", '"files":', '"path": "answer.py"', '"path": "sibling.py"')
            peer.send(b"\t")
            peer.visible("Tab details", "hunk 2/2", "sibling.py")
            peer.send(b"\x1ba")
            peer.terminal(b"python3 -B verify.py")
            assert not (tmp_path / "verified-runs").exists()
            peer.send(b"\x1br")
            peer.terminal(b"Alt+A allow")
            peer.send(b"\x1ba")
            peer.terminal(b"Applied and verified the refreshed patch.")
            peer.terminal(b"turn 1")
            peer.send(b"Read the current workspace guidance.\r")
            peer.terminal(b"Using the current workspace guidance.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert source.read_text() == "value = 2\n# owner's note\n"
    assert sibling.read_text() == "other = 2\n"
    assert (tmp_path / "verified-runs").read_text() == "verified\n"
    settled = CodingReceipts(turn.journal, str(tmp_path), turn.id, parent=turn.parent)
    settled.load()
    assert settled.opened["max_tool_rounds"] == 8
    assert settled.status()["revisioned_file_reads"] is True
    stale, fresh = settled.call_key(2, "old-patch"), settled.call_key(4, "new-patch")
    assert stale not in settled.effects and stale not in settled.approvals
    assert settled.results[stale]["result"]["error_code"] == "stale_target"
    assert 'reviewed versions for ["answer.py"]' in settled.results[stale]["result"]["error"]
    assert settled.approvals[fresh]["approved"] and settled.results[fresh]["executed"]
    assert settled.closed["required_edits"] == {
        "status": "passed", "missing": [], "edits": [
            {"path": name, "result_sequence": settled.result_sequences[fresh]} for name in ("answer.py", "sibling.py")
        ],
    }
    if required_check:
        key = settled.call_key(5, "verify-patch")
        assert settled.check_finish["result_sequence"] == settled.result_sequences[key]
        expected = [{**row, "state": "after"} for row in settled.closed["required_edits"]["edits"]]
        assert settled.effects[key]["required_edit_inputs"] == settled.results[key]["required_edit_inputs"] == expected
        assert settled.closed["required_check"]["status"] == "passed"
    assert len(script.requests) == 8 and not script.failures
    assert all(scoped_rule not in json.dumps(req["body"]["messages"]) for req in script.requests[:-1])


@pytest.mark.parametrize("stream_tools", [False, True])
def test_saved_interactive_patch_still_requires_approval(workspace, monkeypatch, stream_tools):
    from llmcore.api import LLMCore

    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    if not hasattr(LLMCore, "get_saved_chat_completion"):
        pytest.skip("requires llmcore saved completions")
    if stream_tools and not hasattr(LLMCore, "can_record_tool_stream"):
        pytest.skip("requires llmcore native tool streaming")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    _seed_conversation(workspace)
    config = workspace / "fixture.toml"
    original = config.read_text()
    config.write_text(original + '\n[wairu.protocol]\nmax_tool_rounds = 3\n')
    if stream_tools:
        (workspace / "reuse-ids").touch()
    display = [] if stream_tools else ["--no-tui"]
    profile = ["run", "--engine", "lite", *display, "--record-turns", "--session", "owner"]
    process, marker, output = _start(workspace, profile, crash="response-saved/1", initial=True)
    try:
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)
    turn = _turn(workspace)
    assert turn.inflight == 1 and len(turn.steps) == 1 and not turn.requests
    assert turn.status()["max_tool_rounds"] == 3
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]

    if stream_tools:
        assert turn.provider_attempt["completion"]["tool_stream"] is True
        assert turn.steps[0]["stream_finish_reason"] == "tool_calls"

    config.write_text(original + '\n[wairu.protocol]\nmax_tool_rounds = 1\n')
    profile = ["run", "--engine", "lite", *display, "--resume-turn", turn.id]
    process, _, output = _start(workspace, profile)
    try:
        pending = _eventually(process, output, lambda: _pending(workspace))
        [request] = pending.status()["pending_approvals"]
        assert request["tool"] == "patch_file" and request["step"] == 1
        [reconciled] = pending.status()["reconciled_model_steps"]
        assert reconciled["step"] == 1 and reconciled["sequence"] < request["sequence"]
        attempt = reconciled["attempt_sequence"]
        report = read_tool_inventory(pending.journal, str(workspace), pending.id, attempt)
        execution = report["tool_execution"]
        assert execution["proposal_sequence"] == reconciled["sequence"]
        assert execution["calls"] == [{"ordinal": 1, "tool": "patch_file", "state": "awaiting approval",
                                       "receipts": {"approval_request": request["sequence"]}}]
        if stream_tools:
            assert reconciled["stream_finish_reason"] == "tool_calls"

            async def replay():
                async with connect_host(workspace, command=HOST, read_only=True) as client:
                    assert await client.turn_tools(turn.id, attempt=attempt) == report
                    return [row async for page in client.conversation_pages(turn.id, include_tool_text=True)
                            for row in page["records"]]

            rows = asyncio.run(replay())
            prefaces = [row for row in rows if row["kind"] == "assistant.tool_text"]
            assert [row["text"] for row in prefaces] == ["Preparing a tool call. "] * 2
            assert prefaces[1]["attempt_seq"] == reconciled["attempt_sequence"]
            assert prefaces[1]["seq"] == reconciled["sequence"] < request["sequence"]

            if hasattr(socket, "SO_PEERCRED"):
                from tests.unit.test_avui_app import run_terminal_case

                with TemporaryDirectory(prefix="wairu-replay-") as directory:
                    endpoint = Path(directory) / "host.sock"
                    with local_host(workspace, workspace, endpoint, "--read-only"):
                        run_terminal_case(
                            [sys.executable, "-c", "from wairu.cli.main import main; main()", "turn", "attach",
                             turn.id, "--socket", str(endpoint), "--conversation"],
                            {**os.environ, "TERM": "xterm-256color"},
                            [(b"Preparing a tool call.", b"\x11")],
                            cwd=workspace, dimensions=(26, 80), line_input=False,
                        )
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
        decide_interactive_approval(
            pending.journal, str(workspace), turn.id, turn.parent, request["request_id"], pending.tail, True,
        )
        code, result, error = output.get(timeout=50)
        assert code == 0 and "Verified the edit." in result, (result, error)
        assert "Tool round limit reached (3)" in " ".join(result.split())
    finally:
        _stop(process, output)

    async def replay_closure():
        async with connect_host(workspace, command=HOST, read_only=True) as client:
            return [row async for page in client.conversation_pages(turn.id) for row in page["records"]
                    if row["kind"] == "turn.closed" and row["turn_id"] == turn.id]

    [closed] = asyncio.run(replay_closure())
    assert closed["tool_round_limit_reached"] == 3
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    turn.load()
    [call] = read_tool_inventory(turn.journal, str(workspace), turn.id, attempt)["tool_execution"]["calls"]
    assert call["state"] == "succeeded" and call["executed"] is True
    assert call["receipts"]["approval_request"] == request["sequence"]
    assert list(call["receipts"].values()) == sorted(call["receipts"].values())
    assert set(call["receipts"]) == {"approval_request", "approval_decision", "effect_start", "result"}
    assert call["approval_wait_us"] >= 0 and call["effect_to_result_us"] >= 0
    if stream_tools:
        assert [s["stream_finish_reason"] for s in turn.steps.values()] == ["tool_calls"] * 3 + ["stop"]
        assert len({step["request_id"] for step in turn.steps.values() if step["calls"]}) == 3
        _complete(workspace, ["run", "--engine", "lite", "--no-tui", "--session", "owner"],
                  initial="/export transcript.md")
        exported = (workspace / "transcript.md").read_text()
        assert exported.count("Preparing a tool call.") == 3
        assert exported.index("Preparing a tool call.") < exported.index("Verified the edit.")
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


@pytest.mark.parametrize("case", ["hard-kill", "schema"])
def test_streamed_tool_proposals_need_a_complete_valid_group(workspace, case):
    from llmcore.api import LLMCore

    if not hasattr(LLMCore, "can_record_tool_stream"):
        pytest.skip("requires llmcore native tool streaming")
    command = ["run", "--engine", "lite", "--record-turns", "--session", "owner"]
    expected_requests = 1
    if case == "schema":
        (workspace / "invalid-stream-schema").touch()
        assert "Tool round rejected" in _complete(workspace, command, initial=True)
        assert _turn(workspace).closed
        if getattr(LLMCore, "supports_tool_proposal_validation", False):
            expected_requests = 2
            assert _turn(workspace).closed["tool_stop"] == "invalid_tool_proposal"
    else:
        process, marker, output = _start(workspace, command, crash="tool-stream-fragment", initial=True)
        try:
            _eventually(process, output, marker.is_set)
            if hasattr(socket, "SO_PEERCRED"):
                active = _turn(workspace)

                async def preview():
                    async with connect_host(
                        workspace, command=HOST, read_only=True, env={**os.environ, "HOME": str(workspace)},
                    ) as client:
                        rows = [row async for page in client.transcript_pages(active.id, include_tool_text=True)
                                for row in page["records"]]
                        assert [row["kind"] for row in rows] == ["turn.opened"]
                        return await client.read_live_response(active.id)

                assert asyncio.run(preview()) == {
                    "turn_id": active.id, "attempt_seq": active.provider_attempt["sequence"],
                    "state": "streaming", "offset": 0, "text": "Preparing a tool call. ",
                }
        finally:
            _stop(process, output)
        turn = _turn(workspace)
        assert turn.inflight == 0 and not turn.steps
        assert not (workspace / "sessions/owner.json").exists()
        assert "provider_outcome_unknown" in _complete(workspace, ["run", "--resume-turn", turn.id])
    assert not _turn(workspace).requests
    assert not (workspace / "handlers").exists()
    assert (workspace / "requests").read_text().splitlines() == ["request"] * expected_requests


@pytest.mark.parametrize(("cut", "expected"), [
    ("model", "provider_outcome_unknown"),
    ("shell-before-receipt", "outcome_unknown"),
])
def test_interactive_recovery_never_repeats_an_unconfirmed_operation(workspace, cut, expected):
    process, marker, output = _start(
        workspace, ["run", "--engine", "lite", "--no-tui", "--record-turns"],
        crash=cut, initial=True,
    )
    try:
        if cut == "shell-before-receipt":
            turn = _eventually(process, output, lambda: _pending(workspace))
            [request] = turn.status()["pending_approvals"]
            decide_interactive_approval(
                turn.journal, str(workspace), turn.id, turn.parent, request["request_id"],
                turn.tail, True,
            )
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)
    interrupted = _turn(workspace)
    sent = (workspace / "requests").read_text().splitlines()
    assert len(sent) == (1 if cut == "model" else 3)
    command = ["run", "--engine", "lite", "--no-tui", "--resume-turn", interrupted.id]
    assert expected in _complete(workspace, command)
    assert _turn(workspace).blocked["state"] == expected
    assert (workspace / "requests").read_text().splitlines() == sent
    if cut == "shell-before-receipt":
        assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    else:
        assert not (workspace / "handlers").exists()


def _seed_conversation(workspace):
    from llmcore.models import ChatSession, Message

    source = ChatSession(id="owner")
    source.messages.extend([
        Message(session_id=source.id, content="Earlier prompt", role="user"),
        Message(session_id=source.id, content="", role="assistant", tool_calls=[
            {"id": "prior-read", "type": "function",
             "function": {"name": "read_file", "arguments": "{}"}},
        ]),
        Message(session_id=source.id, content="Old result", role="tool", tool_call_id="prior-read"),
        Message(session_id=source.id, content="Earlier answer", role="assistant"),
    ])
    (workspace / "archived-prefix").touch()
    (workspace / "sessions").mkdir()
    (workspace / "sessions/owner.json").write_text(source.model_dump_json())


def _text_only_profile(workspace):
    _seed_conversation(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.personas.advice]\ntool_allow=[]\n')
    return ["run", "--engine", "lite", "--session", "owner", "--persona", "advice", "--record-turns"]


_DROP_SUBMISSION_REPLY = """
import json
import os
from wairu.host.protocol import HostConnection
from wairu.cli.main import main

send = HostConnection.reply
def reply(self, frame):
    response = send(self, frame)
    if json.loads(frame)["method"] == "turn.submit" and "result" in json.loads(response):
        os._exit(97)
    return response

HostConnection.reply = reply
main()
"""


def _submission_fixture(workspace):
    _seed_conversation(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    anchor = uuid4().hex
    scope = {"stream": anchor, "workspace": str(workspace), "parent": "owner", "category": "coding"}
    journal.append(**scope, expected_tail=0, command="open", kind="turn.opened", body={
        "parent_session": "owner", "display_prompt": "Earlier prompt",
    })
    journal.append(**scope, expected_tail=1, command="settle", kind="turn.closed", body={"response": "Earlier answer"})
    profile = ["run", "--engine", "lite", "--record-turns", "--session", "owner", "--tui-backend", "avui"]
    return journal, anchor, profile


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_attached_terminal_submits_once_through_lost_reply_and_owner_cuts(workspace, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.setenv("HOME", str(workspace))
    journal, anchor, profile = _submission_fixture(workspace)
    observer = workspace / "observer-home"
    observer.mkdir()
    with TemporaryDirectory(prefix="wairu-submit-") as directory, ExitStack() as stack:
        endpoint = Path(directory) / "host.sock"
        first = stack.enter_context(local_host(
            workspace, workspace, endpoint, command=(sys.executable, "-c", _DROP_SUBMISSION_REPLY, "host"),
        ))
        successor, request, approval_position, owner_result = None, None, None, None

        async def status():
            async with ready_socket(successor, endpoint, workspace) as client:
                return await client.turn_submission(anchor, request.command_id)

        def replace_host():
            nonlocal successor, request
            assert first.wait(timeout=5) == 97
            request = next_submission(journal, str(workspace), "owner")
            assert request and request.text == PROMPT and request.at == 2
            successor = stack.enter_context(local_host(workspace, workspace, endpoint))
            assert asyncio.run(status())["state"] == "queued"
            return b""

        def reopen_owner():
            nonlocal owner_result, approval_position
            # Two successive AVUI owners use the ordinary inbox pump. The
            # first dies before native admission, the second just after it.
            for cut, expected in (("attached-before", "queued"), ("attached-admitted", "admitted")):
                process, reached, result = _start(workspace, profile, crash=cut)
                try:
                    _eventually(process, result, reached.is_set)
                    receipt = asyncio.run(status())
                    assert (receipt["state"], receipt["turn_id"]) == (expected, request.turn_id)
                    assert not (workspace / "requests").exists()
                finally:
                    _stop(process, result)
            process, _, owner_result = _start(
                workspace, ["run", "--engine", "lite", "--no-tui", "--resume-turn", request.turn_id],
            )
            stack.callback(_stop, process, owner_result)

            def pending():
                active = CodingReceipts(journal, str(workspace), request.turn_id, parent="owner")
                active.load()
                assert active.opened["submission_id"] == request.command_id
                return active if active.requests and (workspace / "prompted").exists() else None

            active = _eventually(process, owner_result, pending)

            async def position():
                async with ready_socket(successor, endpoint, workspace) as client:
                    [approval] = [
                        row async for page in client.conversation_pages(anchor) for row in page["records"]
                        if row["turn_id"] == active.id and row["kind"] == "approval.requested"
                    ]
                    return approval["position"]

            approval_position = asyncio.run(position())
            return b""

        command = [
            sys.executable, "-c", "from wairu.cli.main import main; main()",
            "turn", "attach", anchor, "--socket", str(endpoint), "--conversation",
        ]
        run_terminal_case(
            command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
            [
                (b"watching conversation", PROMPT.encode() + b"\r"),
                (b"unavailable", replace_host),
                (b"watching conversation", b"\r"),
                (b"waiting for owner", reopen_owner),
                (b"patch_file requires approval", b"/review\r"),
                (b"+value = 2", lambda: f"/allow {approval_position}\r".encode()),
                (b"Verified the edit.", b"\x11"),
            ],
            cwd=workspace, dimensions=(24, 80), line_input=False,
        )
        code, output, failure = owner_result.get(timeout=10)
        assert code == 0 and "Verified the edit." in output, (output, failure)
        assert asyncio.run(status())["state"] == "admitted"
    assert len(journal.streams(str(workspace), "coding")) == 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert not (observer / ".local/share/wairu/journal").exists()


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_avui_owner_finishes_its_local_draft_before_accepting_a_fresh_attached_prompt(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    journal, anchor, profile = _submission_fixture(workspace)
    first_command, second_command = uuid4().hex, uuid4().hex
    with TemporaryDirectory(prefix="wairu-submit-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, workspace, endpoint) as listener:
            async def submit(command_id, text, *, after_local_close=False):
                async with ready_socket(listener, endpoint, workspace) as client:
                    # The local answer can be drawn before its closing receipt commits.
                    async with asyncio.timeout(5):
                        while True:
                            pages = [page async for page in client.conversation_pages(anchor)]
                            if not after_local_close or any(
                                row["kind"] == "turn.closed" and row["turn_id"] != anchor
                                for page in pages for row in page["records"]
                            ):
                                break
                            await asyncio.sleep(0.025)
                    return await client.submit_turn(anchor, command_id, at=pages[-1]["next_after"], text=text)

            async def status(command_id):
                async with ready_socket(listener, endpoint, workspace) as client:
                    return await client.turn_submission(anchor, command_id)

            def submit_while_editing():
                receipt = asyncio.run(submit(first_command, "This queued prompt loses to the local draft."))
                assert receipt["state"] == "queued"
                time.sleep(0.8)
                assert asyncio.run(status(first_command)) == receipt
                assert not (workspace / "owner-prompts").exists()
                return b"\r"

            def submit_after_local_turn():
                assert asyncio.run(status(first_command))["state"] == "superseded"
                assert asyncio.run(submit(second_command, FRESH_ATTACHED, after_local_close=True))["state"] == "queued"
                return b""

            command = [
                sys.executable, "-c",
                "import sys; from pathlib import Path;"
                "from tests.integration.test_interactive_coding import _interactive_host;"
                "_interactive_host(Path.cwd(), sys.argv[1:], None, None, None, False, terminal=True)",
                *profile,
            ]
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
                [
                    (b"Enter sends", LOCAL_DRAFT.encode()),
                    (LOCAL_DRAFT.encode(), submit_while_editing),
                    (b"Local draft completed.", submit_after_local_turn),
                    (b"Fresh attached prompt completed.", b"/quit --after-turn\r"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
            receipt = asyncio.run(status(second_command))
            assert receipt["state"] == "admitted"
            turn = CodingReceipts(journal, str(workspace), receipt["turn_id"], parent="owner")
            turn.load()
            assert turn.opened["display_prompt"] == FRESH_ATTACHED
            assert turn.closed["response"] == "Fresh attached prompt completed."
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, FRESH_ATTACHED]
    assert len(journal.streams(str(workspace), "coding")) == 3


def _install_blocking_verifier(workspace):
    (workspace / "verify.py").write_text(
        "import fcntl, time\n"
        "from pathlib import Path\n"
        "assert Path('answer.py').read_text() == 'value = 2\\n'\n"
        "with Path('verifier.lock').open('w') as lock:\n"
        "    fcntl.flock(lock, fcntl.LOCK_EX)\n"
        "    Path('verifier.ready').touch()\n"
        "    time.sleep(60)\n"
        "    Path('verifier.finished').touch()\n"
    )


@pytest.mark.skipif(os.name != "posix", reason="requires a local terminal")
@pytest.mark.parametrize("backend", ["classic", "avui"])
def test_terminal_recovers_attached_required_check_after_exit(tmp_path, monkeypatch, backend):
    from threading import Lock

    from benchmarks import replacement as fixture
    from wairu.sessions.process_jobs import JobError, ProcessJobs

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    if backend == "avui":
        pytest.importorskip("avui")
    project = tmp_path / "project"
    project.mkdir()
    (project / "verify.py").write_text(
        "import time\nfrom pathlib import Path\n"
        "with Path('checked').open('a') as stream: stream.write('once\\n')\n"
        "deadline = time.monotonic() + 15\n"
        "while not Path('release').exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
        "assert Path('release').exists()\n"
    )
    command = shlex.join([sys.executable, "-B", "verify.py"])

    class Model:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []

        def answer(self, body):
            if feedback := fixture.native_feedback(body["messages"], "check-terminal"):
                assert "Exit code: 0" in feedback[-1][1]
                return "The original check exited successfully."
            return "check-terminal", "run_command", {"command": command}

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def interrupt(self, kind, command, **body):
    if kind == "tool.result" and body["result"]["call_id"] == "check-terminal":
        os._exit(76)
    await original(self, kind, command, **body)

CodingReceipts.add = interrupt
main()
"""
    with fixture.serve(model := Model()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        config = Path(flags[1])
        original = config.read_text()
        jobs_profile = "\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\ndetach_after_seconds=1\n" if backend == "avui" else ""
        config.write_text(original + jobs_profile)
        profile = [*flags[:2], "run", "--engine", "lite", "--record-turns", "--session", "owner",
                   "--provider", "deepseek", "--model", fixture.MODEL]
        profile += ["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        jobs = ProcessJobs(journal, project, "owner")
        with Peer([sys.executable, "-IB", "-c", cut, *profile], env, project, 60, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends" if backend == "avui" else b"wairu [owner]")
            peer.send(f"/verify {command}\r".encode())
            peer.terminal(b"Required shell check for new turns")
            peer.send(b"Run the exact configured check.\r")
            peer.terminal(b"/allow 1" if backend == "avui" else b"Approve run_command?")
            assert not (project / "checked").exists()
            peer.send(b"/allow 1\r" if backend == "avui" else b"y\r")
            try:
                until = time.monotonic() + 10
                while not (project / "checked").exists() and time.monotonic() < until and peer.process.poll() is None:
                    time.sleep(0.05)
                assert (project / "checked").read_text() == "once\n"
                if backend == "avui":
                    time.sleep(1.35)
                [stream] = journal.streams(str(project), "coding")
                turn = CodingReceipts(journal, str(project), stream["id"], parent="owner")
                turn.load()
                running = jobs.list()
                assert [(row["attachment"], row["state"]) for row in running] == [("foreground", "running")]
                assert turn.opened["supervise_required_check"] and turn.opened["keep_verifier_attached"]
                if backend == "avui":
                    peer.terminal(b"Required verifier job")
                with pytest.raises(JobError, match="must stay attached"):
                    jobs.detach(running[0]["id"])
            finally:
                (project / "release").touch()
            assert peer.process.wait(timeout=10) == 76

        [finished] = jobs.list()
        assert (finished["id"], finished["state"], finished["returncode"]) == (running[0]["id"], "exited", 0)
        turn.load()
        assert not turn.results and len(model.requests) == 1
        config.write_text(original + "supervise_required_check=false\n" + jobs_profile)
        cli = Path(sys.executable).with_name("wairu")
        with Peer([str(cli), *profile, "--resume-turn", turn.id], env, project, 60, tmp_path / "resume.log") as peer:
            peer.terminal(b"The original check exited successfully.")
            peer.send(b"/quit --after-turn\r" if backend == "avui" else b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    turn.load()
    assert (project / "checked").read_text() == "once\n"
    assert not model.failures and len(model.requests) == 2, model.failures
    assert turn.closed["required_check"]["status"] == "passed"
    [receipt] = turn.results.values()
    assert receipt["result"]["result"]["job_id"] == finished["id"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
@pytest.mark.parametrize("supervised", [False, True], ids=["direct", "supervised"])
def test_attached_cancel_stops_a_real_verifier_and_reopens_the_verified_history(workspace, supervised):
    pytest.importorskip("avui")
    import fcntl

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.process_jobs import JobError, ProcessJobs

    _seed_conversation(workspace)
    _install_blocking_verifier(workspace)
    (workspace / "steer-approval").touch()
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
        if supervised:
            config.write("\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n")
    profile = ["run", "--engine", "lite", "--no-tui", "--session", "owner", "--record-turns"]
    owner, stopped, output = _start(workspace, profile, crash="cancel-stamped", initial=True)
    observer = workspace / "observer-home"
    observer.mkdir()
    turn = None
    correction = uuid4().hex
    try:
        turn = _eventually(owner, output, lambda: _pending(workspace))
        [approval] = turn.status()["pending_approvals"]
        with TemporaryDirectory(prefix="wairu-stop-") as directory:
            endpoint = Path(directory) / "host.sock"
            with local_host(workspace, workspace, endpoint) as listener:
                async def position():
                    async with ready_socket(listener, endpoint, workspace) as client:
                        [record] = [
                            row async for page in client.conversation_pages(turn.id) for row in page["records"]
                            if row["kind"] == "approval.requested"
                        ]
                        assert record["seq"] == approval["sequence"]
                        review = await client.call("interaction.read", turn_id=turn.id, request_id=approval["request_id"])
                        steering = await client.steer_turn(turn.id, correction, at=review["through_seq"], text=FIRST_STEER)
                        assert steering["state"] == "queued"
                        return record["position"]

                approval_position = asyncio.run(position())

                def stop_verifier():
                    with (workspace / "verifier.lock").open("rb") as lock:
                        with pytest.raises(BlockingIOError):
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    time.sleep(0.55)
                    return b"\x03"

                async def receipt(command_id):
                    async with ready_socket(listener, endpoint, workspace) as client:
                        return await client.turn_cancellation(turn.id, command_id)

                def replace_after_stop():
                    _eventually(owner, output, stopped.is_set)
                    owner.kill()
                    owner.join(5)
                    assert owner.exitcode < 0
                    interrupted = _turn(workspace)
                    assert interrupted.cancelled and not interrupted.archive_request and not interrupted.closed
                    if supervised:
                        effect = interrupted.effects[interrupted.call_key(2, "run_command")]
                        jobs = ProcessJobs(interrupted.journal, str(workspace), "owner")
                        assert jobs.inspect(effect["proof"]["foreground_job"])["state"] == "cancelled"
                    with (workspace / "verifier.lock").open("rb") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    assert not (workspace / "verifier.finished").exists()
                    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3

                    assert asyncio.run(receipt(interrupted.cancelled["command_id"]))["state"] == "stopped"
                    return b"/recovery\r"

                def archive_after_recovery():
                    response = _complete(workspace, ["run", "--no-tui", "--resume-turn", turn.id])
                    assert "Turn cancelled and archived" in response
                    assert FIRST_STEER in response
                    saved = _turn(workspace)
                    assert saved.archived["unconfirmed"]["effects"][0]["call_id"] == "run_command"
                    assert saved.archived["unconfirmed"]["model_step"] is None
                    assert asyncio.run(receipt(saved.cancelled["command_id"]))["state"] == "archived"
                    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
                    return b""

                def send_next_prompt():
                    result = _complete(workspace, profile, initial=NEXT_PROMPT)
                    assert "Verified conversation continued." in result
                    return b""

                command = [
                    sys.executable, "-c", "from wairu.cli.main import main; main()",
                    "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation",
                ]
                run_terminal_case(
                    command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                    [
                        (b"patch_file requires approval", b"/review\r"),
                        (b"+value = 2", f"/allow {approval_position}\r".encode()),
                        (workspace / "verifier.ready", stop_verifier),
                        (b"Recorded effects remain available", replace_after_stop),
                        (b"Resume from the owner client.", archive_after_recovery),
                        ((("Steer · " + FIRST_STEER).encode(), b"cancelled and archived"), send_next_prompt),
                        (b"Verified conversation continued.", b"\x11"),
                    ],
                    cwd=workspace, dimensions=(28, 100), line_input=False, visible=True,
                )
    finally:
        _stop(owner, output)
        if supervised and turn is not None:
            turn.load()
            jobs = ProcessJobs(turn.journal, str(workspace), "owner")
            for effect in turn.effects.values():
                if job_id := (effect.get("proof") or {}).get("foreground_job"):
                    with suppress(JobError):
                        jobs.stop(job_id)
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "verifier.finished").exists()
    assert (workspace / "steered-feedback").exists()
    assert not (observer / ".local/share/wairu/journal").exists()
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3 + ["after archive"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
@pytest.mark.parametrize("mixed", [False, True], ids=["lite", "mixed"])
def test_attached_cancel_reuses_receipt_after_lost_reply_during_live_model(workspace, mixed):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile = _text_only_profile(workspace)
    (workspace / "companion-live").touch()
    observer = workspace / "observer-home"
    observer.mkdir()
    owner, flowing, output = _start(workspace, profile, initial=NEXT_PROMPT)
    try:
        _eventually(owner, output, flowing.is_set)
        turn = _turn(workspace)
        with TemporaryDirectory(prefix="wairu-stop-") as directory, ExitStack() as stack:
            endpoint = Path(directory) / "host.sock"
            cut = _DROP_SUBMISSION_REPLY.replace('"turn.submit"', '"turn.cancel"')
            listener = stack.enter_context(local_host(
                workspace, workspace, endpoint, command=(sys.executable, "-c", cut, "host"),
            ))
            successor = None

            def replace_listener():
                nonlocal successor
                assert listener.wait(timeout=5) == 97
                readonly = ("--read-only",) if mixed else ()
                successor = stack.enter_context(local_host(workspace, workspace, endpoint, *readonly))
                return b""

            command = [
                sys.executable, "-c", "from wairu.cli.main import main; main()",
                "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation",
            ]
            if mixed:
                command.append("--include-darwin")
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [
                    (b"Ctrl+C or /cancel" if mixed else b"Response in progress.", b"/cancel\r"),
                    (b"unavailable", replace_listener),
                    (b"Mixed transcript connected" if mixed else b"watching conversation", b"\r"),
                    (b"cancelled and archived", b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False, visible=mixed,
            )
            stopped = _turn(workspace)
            assert stopped.cancelled and stopped.archived
            assert stopped.closed is None and stopped.archived["unconfirmed"]["model_step"] == 0
            assert "provider_not_sent" not in stopped.archived

            async def receipt():
                async with ready_socket(successor, endpoint, workspace) as client:
                    return await client.turn_cancellation(turn.id, stopped.cancelled["command_id"])

            assert (awaited := asyncio.run(receipt()))["state"] == "archived"
            assert awaited["stop_seq"] == stopped.cancelled["sequence"]
        code, text, error = output.get(timeout=10)
        assert code == 0 and "Turn cancelled and archived" in text, (text, error)
    finally:
        _stop(owner, output)
    assert not (observer / ".local/share/wairu/journal").exists()
    assert not (workspace / "handlers").exists()
    assert (workspace / "requests").read_text().splitlines() == ["after archive"]


@pytest.mark.parametrize("finish", ["settle", "kill"])
@pytest.mark.parametrize("mixed", [False, True], ids=["lite", "mixed"])
@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_avui_live_response_reconnects_without_confusing_preview_and_commit(workspace, monkeypatch, finish, mixed):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile = _text_only_profile(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    (workspace / "companion-live").touch()
    observer = workspace / "observer-home"
    observer.mkdir()
    owner, flowing, output = _start(workspace, profile, initial=NEXT_PROMPT)
    try:
        _eventually(owner, output, flowing.is_set)
        turn = _turn(workspace)
        assert not turn.steps and turn.closed is None
        with TemporaryDirectory(prefix="wairu-live-") as directory, ExitStack() as stack:
            endpoint = Path(directory) / "host.sock"
            listener = stack.enter_context(local_host(workspace, workspace, endpoint, "--read-only"))
            successor = None

            async def read_live(host, *, conversation=False):
                async with ready_socket(host, endpoint, workspace) as client:
                    return await client.read_live_response(turn.id, conversation=conversation)

            first = asyncio.run(read_live(listener))
            assert first == {
                "turn_id": turn.id, "attempt_seq": turn.provider_attempt["sequence"],
                "state": "streaming", "offset": 0, "text": "Response in progress.",
            }

            if mixed:
                async def mixed_live():
                    async with ready_socket(listener, endpoint, workspace) as client:
                        return await client.read_live_response(turn.id, conversation=True, include_darwin=True)

                assert asyncio.run(mixed_live()) == {
                    **first, "anchor_turn_id": turn.id, "position": first["attempt_seq"], "engine": "lite",
                }

            def stop_listener():
                listener.kill()
                assert listener.wait(timeout=5) < 0 and owner.is_alive()
                return b""

            def replace_listener():
                nonlocal successor
                successor = stack.enter_context(local_host(workspace, workspace, endpoint))
                assert asyncio.run(read_live(successor, conversation=True)) == first
                assert _turn(workspace).tail == turn.tail
                (workspace / "live-more").touch()
                return b""

            def end_owner():
                if finish == "kill":
                    owner.kill()
                    owner.join(5)
                    assert owner.exitcode < 0
                else:
                    (workspace / "live-finish").touch()
                return b""

            command = [
                sys.executable, "-c", "from wairu.cli.main import main; main()",
                "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation",
            ]
            if mixed:
                command.append("--include-darwin")
            marker = b"partial" if finish == "kill" else (b"assistant [COMPLETE]", b"Final saved answer.")
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                [
                    (b"Response in progress.", stop_listener),
                    (b"unavailable", replace_listener),
                    (b"Another visible fragment.", end_owner),
                    (marker, b"\x11"),
                ],
                cwd=workspace, dimensions=(24, 80), line_input=False, visible=True,
            )
            live = asyncio.run(read_live(successor))
            assert "text" not in live
            if finish == "kill":
                assert live["state"] == "unavailable" and live["attempt_seq"] == first["attempt_seq"]
                assert _turn(workspace).tail == turn.tail and _turn(workspace).closed is None
                assert "provider_outcome_unknown" in _complete(workspace, [*profile, "--resume-turn", turn.id])
            else:
                code, text, failure = output.get(timeout=10)
                assert code == 0 and "Final saved answer." in text, (text, failure)
                assert live["state"] == "idle"
                assert _turn(workspace).closed["response"] == (
                    "Response in progress. Another visible fragment. Final saved answer."
                )
    finally:
        _stop(owner, output)
    assert not (observer / ".local/share/wairu/journal").exists()
    assert (workspace / "requests").read_text().splitlines() == ["after archive"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_attached_steering_pins_a_natural_stop_continuation_across_owner_death(workspace, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    profile = _text_only_profile(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
    (workspace / "companion-live").touch()
    observer = workspace / "observer-home"
    observer.mkdir()
    owner, flowing, output = _start(workspace, profile, crash="steer-pinned", initial=NEXT_PROMPT)
    try:
        _eventually(owner, output, flowing.is_set)
        turn = _turn(workspace)
        assert turn.attached_steering
        with TemporaryDirectory(prefix="wairu-steer-") as directory:
            endpoint = Path(directory) / "host.sock"
            with local_host(workspace, workspace, endpoint) as listener:
                def finish_reply():
                    (workspace / "live-more").touch()
                    (workspace / "live-finish").touch()
                    return b""

                command = [
                    sys.executable, "-c", "from wairu.cli.main import main; main()",
                    "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation",
                ]
                run_terminal_case(
                    command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                    [
                        (b"Response in progress.", FIRST_STEER.encode() + b"\x13"),
                        (b"queued for the next model step", finish_reply),
                        (b"included in the admitted request", b"\x11"),
                    ],
                    cwd=workspace, dimensions=(24, 80), line_input=False,
                )
                _eventually(owner, output, (workspace / "steer-pinned").exists)
                owner.kill()
                owner.join(5)
                assert owner.exitcode < 0
                turn.load()
                assert turn.inflight == 1 and turn.provider_retry_eligible and turn.closed is None
                [first] = turn.steering_steps[1]
                assert first["text"] == FIRST_STEER
                admitted_at = turn.provider_attempt["sequence"]
                assert (workspace / "requests").read_text().splitlines() == ["after archive"]
                later = uuid4().hex

                async def queue_later():
                    async with ready_socket(listener, endpoint, workspace) as client:
                        return await client.steer_turn(turn.id, later, at=turn.tail, text=SECOND_STEER)

                assert asyncio.run(queue_later())["state"] == "queued"
                _command(["turn", "retry-provider", turn.id, "--at", str(turn.tail)])
                result = _complete(workspace, [*profile, "--resume-turn", turn.id])
                assert "Applied both corrections." in " ".join(result.split()), result
                visible = " ".join(result.split())
                assert visible.index(FIRST_STEER) < visible.index(SECOND_STEER) < visible.index("Applied both corrections.")

                async def receipts():
                    async with ready_socket(listener, endpoint, workspace) as client:
                        return [await client.turn_steering(turn.id, key) for key in (first["command_id"], later)]

                predecessor, successor = asyncio.run(receipts())
                assert [(entry["state"], entry["step"]) for entry in (predecessor, successor)] == [
                    ("delivered", 1), ("delivered", 2),
                ]
                assert predecessor["attempt_seq"] == admitted_at
                run_terminal_case(
                    command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                    [(SECOND_STEER.encode(), b"\x11")],
                    cwd=workspace, dimensions=(30, 105), line_input=False,
                )
    finally:
        _stop(owner, output)
    turn.load()
    assert turn.closed["response"] == "Applied both corrections."
    assert (workspace / "requests").read_text().splitlines() == ["after archive", FIRST_STEER, SECOND_STEER]
    saved = (workspace / "sessions/owner.json").read_text()
    assert FIRST_STEER not in saved and SECOND_STEER not in saved
    assert not (observer / ".local/share/wairu/journal").exists()
    transcript = _command(["session", "show", "owner"])
    [settled] = transcript["turns"]
    assert [entry["text"] for entry in settled["steering"]] == [FIRST_STEER, SECOND_STEER]
    launch = """import sys
from pathlib import Path
from threading import Event
from tests.integration.test_interactive_coding import _interactive_host
_interactive_host(Path.cwd(), sys.argv[1:], None, Event(), None, False, terminal=True)
"""
    run_terminal_case([sys.executable, "-c", launch, *profile, "--tui-backend", "avui"],
                      {**os.environ, "TERM": "xterm-256color"}, [(SECOND_STEER.encode(), b"/quit")],
                      cwd=workspace, dimensions=(30, 105))
    assert (workspace / "requests").read_text().splitlines() == ["after archive", FIRST_STEER, SECOND_STEER]


@pytest.mark.parametrize("mixed", [False, True], ids=["lite-sdk", "mixed-terminal"])
def test_attached_steering_preserves_an_exact_pending_patch_approval(workspace, monkeypatch, mixed):
    monkeypatch.setenv("HOME", str(workspace))
    _seed_conversation(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\naccept_attached_prompts=true\n")
    (workspace / "steer-approval").touch()
    (workspace / "verify.py").write_text("print('file checked')\n")
    profile = ["run", "--engine", "lite", "--no-tui", "--session", "owner", "--record-turns"]
    owner, _, output = _start(workspace, profile, initial=True)
    try:
        turn = _eventually(owner, output, lambda: _pending(workspace))
        [approval] = turn.status()["pending_approvals"]
        command = uuid4().hex
        if mixed:
            pytest.importorskip("avui")
            from tests.unit.test_avui_app import run_terminal_case
            from wairu.sessions.turn_steering import steering_receipts

            observer = workspace / "observer-home"
            observer.mkdir()
            with TemporaryDirectory(prefix="wairu-mixed-steer-") as directory:
                socket_path = Path(directory) / "host.sock"
                with local_host(workspace, workspace, socket_path):
                    attach = [sys.executable, "-c", "from wairu.cli.main import main; main()", "turn", "attach",
                              turn.id, "--conversation", "--include-darwin", "--socket", str(socket_path)]
                    run_terminal_case(
                        attach, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
                        [(b"Ctrl+S steer", FIRST_STEER.encode() + b"\x13"),
                         (b"Steering queued for the next model step", b"\x11")],
                        cwd=workspace, dimensions=(24, 100), line_input=False, visible=True,
                    )
            [steering] = steering_receipts(turn.journal, str(workspace), turn.id)
            assert steering["state"] == "queued" and steering["at"] == turn.tail
            command = steering["command_id"]

        async def queue_and_approve():
            target = {"turn_id": turn.id, "request_id": approval["request_id"]}
            async with connect_host(workspace, command=HOST) as client:
                review = await client.call("interaction.read", **target)
                at = review["through_seq"]
                queued = (await client.turn_steering(turn.id, command) if mixed
                          else await client.steer_turn(turn.id, command, at=at, text=FIRST_STEER))
                assert queued["state"] == "queued"
                assert review == await client.call("interaction.read", **target)
                decision = await client.call(
                    "interaction.decide", **target, at=at, approved=True, arguments_sha256=review["arguments_sha256"],
                )
                assert decision["sequence"] == at + 1

        asyncio.run(queue_and_approve())
        code, result, error = output.get(timeout=30)
        assert code == 0 and "Verified the edit." in result, (result, error)

        async def read_receipt():
            async with connect_host(workspace, command=HOST, read_only=True) as client:
                assert "turn.steer" not in client.hello["capabilities"]
                return await client.turn_steering(turn.id, command)

        assert (receipt := asyncio.run(read_receipt()))["state"] == "delivered"
        assert receipt["step"] == 2 and "text" not in receipt
        assert (workspace / "steered-feedback").exists()
        assert (workspace / "answer.py").read_text() == "value = 2\n"
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
        assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    finally:
        _stop(owner, output)


def test_avui_owner_steers_the_next_step_while_approval_stays_pending(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    (workspace / "steer-approval").touch()
    launch = """import sys
from pathlib import Path
from threading import Event
from tests.integration.test_interactive_coding import _interactive_host
_interactive_host(Path.cwd(), sys.argv[1:], None, Event(), None, False, terminal=True)
"""
    command = [sys.executable, "-c", launch, "run", "--engine", "lite", "--record-turns",
               "--session", "owner", "--tui-backend", "avui"]
    original = []

    def send_correction():
        turn = _turn(workspace)
        assert turn.opened["owner_steering"] is True and not turn.attached_steering
        original.append((turn.id, turn.tail, turn.status()["pending_approvals"]))
        return FIRST_STEER.encode() + b"\x13\x13"

    def authorize_original_patch():
        turn = _turn(workspace)
        assert original == [(turn.id, turn.tail, turn.status()["pending_approvals"])]
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        return b"/allow 1\r"

    run_terminal_case(
        command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace),
                  "XDG_DATA_HOME": str(workspace / ".local/share")},
        [(b"Enter sends", PROMPT.encode() + b"\r"), (b"/allow 1", send_correction),
         (b"queued for the next model step", authorize_original_patch), (b"/allow 2", b"/allow 2\r"),
         (b"Verified the edit.", b""), (lambda: _turn_closed(workspace), b"/quit\r")],
        cwd=workspace, dimensions=(24, 80), line_input=False,
    )
    turn = _turn(workspace)
    assert original[0][0] == turn.id and turn.closed["response"] == "Verified the edit."
    [correction] = turn.steering_steps[2]
    assert correction["text"] == FIRST_STEER
    assert (workspace / "steered-feedback").exists()
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


def _question_profile(workspace):
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\ninteractive_questions=true\ntool_loop='coding'\n")
    return ["run", "--engine", "lite", "--session", "owner", "--record-turns"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_attached_question_survives_owner_death_and_lost_answer_reply(workspace, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.setenv("HOME", str(workspace))
    profile = [*_question_profile(workspace), "--no-tui"]
    owner, _, output = _start(workspace, profile, initial=QUESTION_PROMPT)
    try:
        _eventually(owner, output, (workspace / "question-displayed").exists)
        turn = _turn(workspace)
        [question] = turn.questions.values()
        assert not turn.question_resolutions and turn.closed is None
        owner.kill()
        owner.join(5)
        assert owner.exitcode < 0
    finally:
        _stop(owner, output)

    observer_home = workspace / "observer-home"
    observer_home.mkdir()
    with TemporaryDirectory(prefix="wairu-question-") as directory, ExitStack() as stack:
        endpoint = Path(directory) / "host.sock"
        drop = _DROP_SUBMISSION_REPLY.replace('"turn.submit"', '"question.answer"')
        first = stack.enter_context(local_host(
            workspace, workspace, endpoint, command=(sys.executable, "-c", drop, "host"),
        ))

        def replace_listener():
            assert first.wait(timeout=5) == 97
            turn.load()
            [resolved] = turn.question_resolutions.values()
            assert resolved["answer"] == {"choice_id": "brief"} and not turn.results
            stack.enter_context(local_host(workspace, workspace, endpoint))
            return b""

        def resume_owner():
            result = _complete(workspace, [*profile, "--resume-turn", turn.id])
            assert "Prepared the brief summary." in " ".join(result.split()), result
            return b""

        command = [
            sys.executable, "-c", "from wairu.cli.main import main; main()",
            "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation",
        ]
        answer = f"/choose {question['question_id'][:12]} brief\r".encode()
        run_terminal_case(
            command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer_home)},
            [
                (QUESTION_TEXT.encode(), answer),
                (b"reply unavailable", replace_listener),
                (b"watching conversation", b"\r"),
                (b"Answer recorded", resume_owner),
                (b"Prepared the brief summary.", b"\x11"),
            ],
            cwd=workspace, dimensions=(24, 80), line_input=False,
        )
    turn.load()
    assert turn.closed["response"] == "Prepared the brief summary."
    assert len(turn.questions) == len(turn.question_resolutions) == len(turn.results) == 1
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
    assert not (observer_home / ".local/share/wairu/journal").exists()


@pytest.mark.parametrize("form", [False, True], ids=["single", "form"])
def test_avui_owner_answers_a_native_question_in_its_composer(workspace, form):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile = [*_question_profile(workspace), "--tui-backend", "avui"]
    if form:
        (workspace / "question-form").touch()
    command = [
        sys.executable, "-c",
        "import sys; from pathlib import Path;"
        "from tests.integration.test_interactive_coding import _interactive_host;"
        "_interactive_host(Path.cwd(), sys.argv[1:], None, None, None, False, terminal=True)",
        *profile,
    ]

    def line(command):
        [question] = _turn(workspace).questions.values()
        return (command.replace("ID", question["question_id"][:12]) + "\r").encode()

    if form:
        outcome = "Prepared the selected sections and note."
        actions = [
            (FORM_FIRST.encode(), lambda: line("/choose ID sections intro checks")),
            (b"Draft selection saved", lambda: line("/next ID")),
            (b"note should appear at the end?", lambda: line(f"/answer ID note {FORM_NOTE}")),
            (b"Draft text", lambda: line("/submit ID")),
        ]
    else:
        outcome = "Prepared the brief summary."
        actions = [(QUESTION_TEXT.encode(), lambda: line("/choose ID brief"))]

    run_terminal_case(
        command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
        [(b"Enter sends", QUESTION_PROMPT.encode() + b"\r"), *actions, (outcome.encode(), b""),
         (lambda: _turn_closed(workspace), b"\x11")],
        cwd=workspace, dimensions=(24, 80), line_input=False,
    )
    turn = _turn(workspace)
    assert turn.closed["response"] == outcome
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


def test_expired_question_returns_typed_native_feedback(workspace):
    profile = [*_question_profile(workspace), "--no-tui"]
    (workspace / "expire-question").touch()
    response = _complete(workspace, profile, initial=QUESTION_PROMPT)
    assert "The format question expired." in " ".join(response.split())
    turn = _turn(workspace)
    [resolution] = turn.question_resolutions.values()
    assert resolution["state"] == "expired" and "answer" not in resolution
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_attached_question_form_keeps_a_draft_and_recovers_one_complete_answer(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile = [*_question_profile(workspace), "--no-tui"]
    (workspace / "question-form").touch()
    owner, _, output = _start(workspace, profile, initial=QUESTION_PROMPT)
    try:
        _eventually(owner, output, (workspace / "question-displayed").exists)
        turn = _turn(workspace)
        assert turn.question_forms
        [form] = turn.questions.values()
        token = form["question_id"][:12]
        owner.kill()
        owner.join(5)
        assert owner.exitcode < 0
    finally:
        _stop(owner, output)

    observer_home = workspace / "observer-home"
    observer_home.mkdir()
    with TemporaryDirectory(prefix="wairu-question-form-") as directory, ExitStack() as stack:
        endpoint = Path(directory) / "host.sock"
        listener = stack.enter_context(local_host(workspace, workspace, endpoint))
        drop = _DROP_SUBMISSION_REPLY.replace('"turn.submit"', '"question.form.answer"')
        cut_listener = None

        def cut_first_listener():
            listener.kill()
            assert listener.wait(timeout=5) < 0
            return b""

        def start_second_listener():
            nonlocal cut_listener
            cut_listener = stack.enter_context(local_host(
                workspace, workspace, endpoint, command=(sys.executable, "-c", drop, "host"),
            ))
            return b""

        def replace_after_answer():
            assert cut_listener.wait(timeout=5) == 97
            turn.load()
            assert len(turn.question_resolutions) == 1 and not turn.results
            stack.enter_context(local_host(workspace, workspace, endpoint))
            return b""

        def resume():
            text = _complete(workspace, [*profile, "--resume-turn", turn.id])
            assert "Prepared the selected sections and note." in " ".join(text.split()), text
            return b""

        def line(command):
            return command.encode() + b"\r"

        command = [
            sys.executable, "-c", "from wairu.cli.main import main; main()",
            "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation",
        ]
        run_terminal_case(
            command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer_home)},
            [
                (FORM_FIRST.encode(), line(f"/choose {token} sections intro checks")),
                (b"Draft answer saved", line(f"/next {token}")),
                (b"note should appear at the end?", cut_first_listener),
                (b"unavailable", start_second_listener),
                (b"watching conversation", line(f"/answer {token} note {FORM_NOTE}")),
                (b"Draft answer saved", line(f"/back {token}")),
                (b"sections should be included?", line(f"/submit {token}")),
                (b"unavailable", replace_after_answer),
                (b"watching conversation", b"\r"),
                (b"Answer recorded", resume),
                (b"Prepared the selected sections and note.", b"\x11"),
            ],
            cwd=workspace, dimensions=(24, 80), line_input=False,
        )
    turn.load()
    assert turn.closed["response"] == "Prepared the selected sections and note."
    assert len(turn.questions) == len(turn.question_resolutions) == len(turn.results) == 1
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
    assert not (observer_home / ".local/share/wairu/journal").exists()


async def _seed_background_windows(workspace, parent, count):
    from tests.unit.test_background_questions import close_question, opened_question
    from wairu.sessions.user_questions import wait_for_question

    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    windows = []
    for index in range(count):
        label = "Initial window" if index < 8 else "Later review"
        origin, call, spec = await opened_question(
            workspace, parent=parent, journal=journal, answer_window_seconds=180,
            question_text=f"{label} {index + 1}",
        )
        payload = await wait_for_question(origin, 0, call, spec, None)
        await close_question(origin, call, payload)
        windows.append({"turn_id": origin.id, "question_id": payload["question_id"]})
    return windows


def _closed_background_origin(workspace, *, timed=False, earlier_windows=0):
    profile = _question_profile(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("background_questions=true\n")
    (workspace / "background-question").touch()
    if timed:
        (workspace / "timed-background").touch()
    if earlier_windows:
        asyncio.run(_seed_background_windows(workspace, "owner", earlier_windows))
    result = _complete(workspace, [*profile, "--no-tui"], initial=QUESTION_PROMPT)
    assert "Continuing while the note is pending." in " ".join(result.split()), result
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    with journal.transaction() as db:
        [turn_id] = db.execute("""
            SELECT e.stream FROM streams s JOIN events e ON e.stream=s.id
            WHERE s.workspace=? AND s.category='coding' AND s.parent='owner' AND e.seq=1
            AND json_extract(e.body,'$.display_prompt')=?
        """, (str(workspace), QUESTION_PROMPT)).fetchone()
    turn = CodingReceipts(journal, str(workspace), turn_id, parent="owner")
    turn.load()
    assert turn.closed is not None and turn.background_questions
    [request] = turn.questions.values()
    return profile, turn, request


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_background_answer_reconnect_and_owner_cut_admit_one_followup(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile, origin, question = _closed_background_origin(workspace, earlier_windows=16)
    token = question["question_id"][:12]
    observer = workspace / "observer-home"
    observer.mkdir()
    with TemporaryDirectory(prefix="wairu-background-") as directory, ExitStack() as stack:
        endpoint = Path(directory) / "host.sock"
        drop = (
            "import wairu.host.service as service\n"
            "service._READ = tuple(method for method in service._READ if method != 'question.background.page')\n"
            + _DROP_SUBMISSION_REPLY.replace('"turn.submit"', '"question.background.answer"')
        )
        listener = stack.enter_context(local_host(workspace, workspace, endpoint))
        drop_listener = None
        successor = None

        def disconnect_open_form():
            listener.terminate()
            listener.wait(timeout=5)
            return b""

        def start_dropping_listener():
            nonlocal drop_listener
            drop_listener = stack.enter_context(local_host(
                workspace, workspace, endpoint, command=(sys.executable, "-c", drop, "host"),
            ))
            return b""

        def replace_listener():
            nonlocal successor
            assert drop_listener.wait(timeout=5) == 97
            successor = stack.enter_context(local_host(workspace, workspace, endpoint))
            return b""

        async def receipt():
            async with ready_socket(successor, endpoint, workspace) as client:
                return await client.read_background_question(origin.id, question["question_id"])

        def continue_after_admission():
            record = asyncio.run(receipt())
            assert record["state"] == "queued" and record["stage"] == "background"
            followup = CodingReceipts(origin.journal, str(workspace), record["followup_turn_id"], parent="owner")
            owner, marker, output = _start(workspace, [*profile, "--no-tui"], crash="background-admitted")
            try:
                _eventually(owner, output, marker.is_set)
            finally:
                _stop(owner, output)
            followup.load()
            assert followup.opened["background_reply"]["origin"] == origin.id
            assert not followup.steps and followup.inflight is None
            assert asyncio.run(receipt())["state"] == "admitted"
            assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
            result = _complete(workspace, [*profile, "--no-tui", "--resume-turn", followup.id])
            assert BACKGROUND_RESULT in " ".join(result.split()), result
            followup.load()
            assert followup.closed["response"] == BACKGROUND_RESULT
            assert asyncio.run(receipt())["followup_turn_id"] == followup.id
            return b""

        def line(command):
            return command.encode() + b"\r"

        command = [
            sys.executable, "-c", "from wairu.cli.main import main; main()",
            "turn", "attach", origin.id, "--socket", str(endpoint), "--conversation",
        ]
        run_terminal_case(
            command, {**os.environ, "TERM": "xterm-256color", "HOME": str(observer)},
            [
                (b"Background question available", b"/questions\r"),
                (b"Initial window", b"/questions next\r"),
                (b"Later review", b"/questions back\r"),
                (b"Initial window", b"/questions next\r"),
                (b"Later review", b"/questions next\r"),
                (BACKGROUND_TEXT.encode(), line(f"/question {token}")),
                (b"Question 1 of 1", line(f"/answer {token} note {BACKGROUND_ANSWER}")),
                (b"Draft answer saved", disconnect_open_form),
                (b"unavailable", start_dropping_listener),
                (b"watching conversation", line(f"/submit {token}")),
                (b"unavailable", replace_listener),
                (b"watching conversation", b"\r"),
                (b"Background answer queued", continue_after_admission),
                (BACKGROUND_RESULT.encode(), b"\x11"),
            ],
            cwd=workspace, dimensions=(24, 80), line_input=False,
        )
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]
    assert len(origin.journal.streams(str(workspace), "coding")) == 18
    assert not (observer / ".local/share/wairu/journal").exists()


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
def test_background_answer_waits_for_a_real_owner_avui_draft(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile, origin, question = _closed_background_origin(workspace, timed=True)
    with TemporaryDirectory(prefix="wairu-background-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, workspace, endpoint) as listener:
            async def answer_or_read(do_answer=False):
                async with ready_socket(listener, endpoint, workspace) as client:
                    window = await client.read_background_question(origin.id, question["question_id"])
                    if do_answer:
                        page = await client.background_question_page(origin.id, conversation=True, limit=1)
                        assert page["questions"][0]["question_id"] == window["question_id"]
                        return await client.answer_background_question(
                            origin.id, question["question_id"], uuid4().hex, at=window["at"],
                            answer={"answers": [{"id": "note", "answer": {"text": BACKGROUND_ANSWER}}]},
                        )
                    return window

            def queue_while_owner_types():
                receipt = asyncio.run(answer_or_read(do_answer=True))
                assert receipt["state"] == "queued"
                time.sleep(0.7)
                assert asyncio.run(answer_or_read()) == receipt
                assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
                return b"\r"

            command = [
                sys.executable, "-c",
                "import sys; from pathlib import Path;"
                "from tests.integration.test_interactive_coding import _interactive_host;"
                "_interactive_host(Path.cwd(), sys.argv[1:], None, None, None, False, terminal=True)",
                *profile, "--tui-backend", "avui",
            ]
            run_terminal_case(
                command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
                [(b"Enter sends", LOCAL_DRAFT.encode()), (LOCAL_DRAFT.encode(), queue_while_owner_types),
                 (b"Local draft completed.", b""), (BACKGROUND_RESULT.encode(), b"\x11")],
                cwd=workspace, dimensions=(24, 80), line_input=False,
            )
            assert asyncio.run(answer_or_read())["state"] == "admitted"
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]
    assert len(origin.journal.streams(str(workspace), "coding")) == 3


def _recorded_avui_terminal(workspace, monkeypatch):
    pytest.importorskip("avui")
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "benchmarks"))
    from replacement_interactive import Peer

    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace), "PROMPT_TOOLKIT_NO_CPR": "1",
           "XDG_DATA_HOME": str(workspace / ".local/share"),
           "PYTHONPATH": os.pathsep.join(filter(None, (str(repo), os.environ.get("PYTHONPATH"))))}
    program = (
        "import sys; from pathlib import Path; from threading import Event;"
        "from tests.integration.test_interactive_coding import _interactive_host;"
        "_interactive_host(Path.cwd(), sys.argv[3:], sys.argv[2], Event(), None, False, "
        "terminal=True, mock_prompt=(sys.argv[1] == 'avui'))"
    )

    def terminal(log, *session, fault="", backend="avui", screen=False):
        interface = ["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"]
        command = [sys.executable, "-B", "-c", program, backend, fault, "run", "--engine", "lite", *interface, *session]
        return Peer(command, env, workspace, 40, workspace / log, screen=screen)

    return terminal


def test_recorded_avui_owner_explains_a_denial(workspace, monkeypatch):
    reason = "Use a read-only inspection for this task."
    (workspace / "deny-patch").touch()
    (workspace / "denial-reason").write_text(reason)
    (workspace / "denial-recovery").touch()
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    with terminal("deny-reason.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/deny 1 [reason]")
        peer.send(f"/deny 1 {reason}\r".encode())
        peer.terminal(b"Inspected the unmodified source.")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    turn = _turn(workspace)
    key = turn.call_key(1, "patch_file")
    assert turn.approvals[key]["denial_reason"] == reason
    assert turn.results[key]["result"]["denial_reason"] == reason
    assert key not in turn.effects and (workspace / "answer.py").read_text() == "value = 1\n"
    assert turn.results[turn.call_key(2, "read-instead")]["executed"] is True


@pytest.mark.parametrize(("backend", "drift", "observe"), [
    pytest.param("avui", None, True, id="avui-unchanged"),
    pytest.param("avui", "before", True, id="avui-before-summary"),
    pytest.param("avui", "restored", True, id="avui-restored-before-retry"),
    pytest.param("avui", "after", True, id="avui-changed-edit"),
    pytest.param("avui", "after", False, id="avui-changed-edit-opt-out"),
    pytest.param("classic", "after", True, id="classic-changed-edit"),
])
def test_recorded_terminal_recovers_a_cancelled_summary_without_repeating_verification(
    workspace, monkeypatch, backend, drift, observe,
):
    before = drift in {"before", "restored"}
    (workspace / "finish-after-check").write_text("cancel-stale-summary" if before else "cancel-summary")
    verifier = workspace / "verify.py"
    verifier.write_text(
        'with open("verifier-attempts", "a") as attempts: attempts.write("started\\n")\n' + verifier.read_text()
    )
    config = workspace / "fixture.toml"
    config.write_text(config.read_text() + '\n[wairu.protocol]\nfinish_after_check=true\n'
                      + ("" if observe else "observe_required_check_edits=false\n"))
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    command = f"{shlex.quote(sys.executable)} verify.py"
    superseded = drift in {"before", "after"} and observe
    with terminal("summary-cancel.log", "--session", "owner", "--record-turns", "--max-tool-rounds", "8",
                  backend=backend, fault="change-before-summary" if before else "") as peer:
        def operate(command):
            peer.deadline = time.monotonic() + 40
            peer.send(command)

        peer.terminal(b"Enter sends" if backend == "avui" else b"wairu [owner]")
        operate(f"/verify {command}\r".encode())
        peer.terminal(b"Required shell check for new turns")
        operate(b"/verify reserve\r")
        peer.terminal(b"Final tool round reserved")
        operate(PROMPT.encode() + b"\r")
        for index, tool in enumerate(("patch_file", "run_command"), start=1):
            if backend == "avui":
                peer.terminal(f"/allow {index}".encode())
                operate(f"/allow {index}\r".encode())
            else:
                peer.terminal(f"Approve {tool}?".encode())
                operate(b"y\r")
        verdict = "The required check was superseded." if before else "The required check passed."
        peer.terminal(verdict.encode())
        peer.terminal(b"closing model request")
        peer.terminal(b"was interrupted")
        turn = _turn(workspace)
        assert turn.blocked["state"] == "provider_outcome_unknown"
        assert turn.blocked["detail"] == (
            f"{verdict} The closing model request was interrupted before Wairu recorded a reply."
        )
        assert turn.inflight == turn.check_finish["step"] == 3 and turn.provider_retry_eligible
        verification = turn.check_finish["result_sequence"]
        assert turn.status()["required_check"]["result_sequence"] == verification
        assert turn.status()["required_check"]["status"] == ("superseded" if before else "passed")
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
        admitted = turn.provider_attempt
        if drift == "after":
            (workspace / "answer.py").write_text("value = 3\n")
        elif drift == "restored":
            (workspace / "answer.py").write_text("value = 2\n")
        operate(b"/recovery\r")
        peer.terminal(f"/retry-provider {turn.tail} authorizes one resend".encode())
        operate(f"/retry-provider {turn.tail} --resume\r".encode())
        expected_notice = b"Required shell check superseded" if superseded else b"Required shell check passed"
        assert peer.terminal(expected_notice, b"Required shell check passed") == expected_notice
        if drift == "restored":
            peer.terminal(b"matched again at close")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    turn.load()
    check = turn.closed["required_check"]
    assert check["status"] == ("superseded" if superseded else "passed")
    assert check["result_sequence"] == verification and check["exit_code"] == 0
    assert turn.provider_attempt["replay_pin"] == admitted["replay_pin"]
    assert turn.provider_attempt["live_source_retirement"] == admitted["live_source_retirement"]
    if drift == "restored":
        assert check["reconfirmed_edit_inputs"] == ["answer.py"]
    if observe:
        [image] = turn.closed["required_check_final_inputs"]
        assert image["path"] == "answer.py" and image["state"] == ("diverged" if superseded else "after")
    else:
        assert "required_check_final_inputs" not in turn.closed
    (workspace / "answer.py").write_text("value = 2\n")
    turn.load()
    assert turn.status()["required_check"] == check
    assert turn.pending_provider_retry is None
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "verifier-attempts").read_text() == "started\n"
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("backend", ["avui", "classic"])
def test_terminal_approves_the_repair_when_a_passing_check_becomes_stale(workspace, monkeypatch, backend):
    (workspace / "finish-after-check").write_text("repair-drift")
    config = workspace / "fixture.toml"
    config.write_text(config.read_text() + "\n[wairu.protocol]\nfinish_after_check=true\n")
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    command = f"{shlex.quote(sys.executable)} verify.py"
    with terminal("repair-drift.log", "--session", "owner", "--record-turns", "--max-tool-rounds", "8",
                  backend=backend, fault="change-before-finish", screen=backend == "avui") as peer:
        def operate(command):
            peer.deadline = time.monotonic() + 40
            peer.send(command)

        peer.terminal(b"Enter sends" if backend == "avui" else b"wairu [owner]")
        operate(f"/verify {command}\r".encode())
        peer.terminal(b"Required shell check for new turns")
        operate(b"/verify reserve\r")
        peer.terminal(b"Final tool round reserved")
        operate(PROMPT.encode() + b"\r")
        for index, tool in enumerate(("patch_file", "run_command", "patch_file", "run_command"), start=1):
            if backend == "avui":
                peer.visible(f"/allow {index}")
                operate(f"/allow {index}\r".encode())
            else:
                peer.terminal(f"Approve {tool}?".encode())
                operate(b"y\r")
        if backend == "avui":
            peer.visible("Repaired and verified the candidate.", "Required shell check passed")
        else:
            peer.terminal(b"Required shell check passed")
        operate(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    turn = _turn(workspace)
    assert turn.closed["response"] == "Repaired and verified the candidate."
    assert turn.closed["required_check"]["status"] == "passed"
    assert turn.check_finish["step"] == 6
    assert turn.check_repair_needed["step"] == 3
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "checks").read_text().splitlines() == ["file checked"] * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 7


@pytest.mark.parametrize("gated", [False, True])
def test_avui_recovers_a_file_ready_checkpoint_at_opening(workspace, monkeypatch, gated):
    import shlex

    python = shlex.quote(sys.executable)
    smoke = f"{python} startup.py"
    config = workspace / "fixture.toml"
    original = config.read_text()
    require_ready = ", require_ready=true" if gated else ""
    config.write_text(original + '\n[wairu.protocol]\nfinish_after_check=true\n'
                      + f'checkpoints=[{{after_rounds=3, command={json.dumps(smoke)}, '
                        f'ready_files=["answer.py"]{require_ready}}}]\n')
    (workspace / "early-check").write_text("files-opening")
    (workspace / "startup.py").write_text(
        'from pathlib import Path\n'
        'assert Path("answer.py").read_text() == "value = 1\\n"\n'
        'with Path("startup-effects").open("a") as out: out.write("once\\n")\n',
    )
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    options = ("--require-check", f"{python} verify.py", "--reserve-check-round", "--max-tool-rounds", "7")
    with terminal("file-ready.log", "--session", "owner", "--record-turns", *options) as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        turn = _turn(workspace)
        [pending] = turn.pending_approval_requests()
        assert turn.opened["version"] == 47 and list(turn.checkpoints) == [0] and pending["step"] == 0
        assert turn.checkpoint_command(0) == smoke and not (workspace / "startup-effects").exists()
        peer.kill()
    config.write_text(original)
    with terminal("file-ready-resumed.log", "--resume-turn", turn.id) as peer:
        peer.terminal(b"/allow 1")
        turn.load()
        assert list(turn.pending_approval_requests()) == [pending]
        for index in range(1, 4):
            if index > 1:
                peer.terminal(f"/allow {index}".encode())
            peer.send(f"/allow {index}\r".encode())
        peer.terminal(b"The file-triggered checkpoint passed.")
        peer.terminal(b"Required shell check passed")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    turn.load()
    assert (workspace / "startup-effects").read_text() == "once\n"
    assert turn.closed["required_check"]["status"] == "passed"
    [checkpoint] = turn.status()["checkpoints"]
    assert checkpoint["ready_files_observed"] == 1 and checkpoint.get("require_ready", False) is gated


def test_recorded_avui_verifies_after_two_denials_and_owner_restart(workspace, monkeypatch):
    import shlex

    (workspace / "denied-stall-check").touch()
    (workspace / "blocked.py").write_text('from pathlib import Path\nPath("blocked-ran").touch()\n')
    (workspace / "verify.py").write_text('from pathlib import Path\nwith Path("checks").open("a") as out: out.write("once\\n")\n')
    command = f"{shlex.quote(sys.executable)} verify.py"
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    options = ("--require-check", command, "--reserve-check-round", "--check-tail-lines", "4", "--max-tool-rounds", "6")
    with terminal("denied-stall.log", "--session", "owner", "--record-turns", *options) as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/deny 1")
        peer.send(b"/deny 1 The command scope is too broad.\r")
        peer.terminal(b"/deny 2")
        peer.send(b"/deny 2\r")
        peer.terminal(b"/allow 3")
        turn = _turn(workspace)
        [pending] = turn.pending_approval_requests()
        assert turn.tool_stall["step"] == 1 and pending["step"] == turn.check_reminder_step == 2
        assert turn.steps[2]["calls"][0]["arguments"] == {"command": command, "output_tail_lines": 4}
        assert not (workspace / "checks").exists()
        peer.kill()
    with terminal("denied-stall-resumed.log", "--resume-turn", turn.id) as peer:
        peer.terminal(b"/allow 3")
        turn.load()
        assert list(turn.pending_approval_requests()) == [pending]
        peer.send(b"/allow 3\r")
        peer.terminal(b"Required shell check passed")
        peer.terminal(b"two identical failed rounds")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    turn.load()
    assert turn.closed["tool_stop"] == "repeated_tool_failure"
    assert turn.closed["required_check"]["status"] == "passed" and len(turn.effects) == 1
    assert (workspace / "checks").read_text() == "once\n" and not (workspace / "blocked-ran").exists()


def test_terminal_changes_the_limit_for_new_turns(workspace, monkeypatch):
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    (workspace / "one-tool-round").touch()
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\nmax_tool_rounds=4\n")
    with terminal("tool-limit.log", "--session", "owner", "--record-turns", "--max-tool-rounds", "3") as peer:
        peer.terminal(b"Enter sends")
        for command, rounds in (("/tools limit", 3), ("/tools limit 1", 1)):
            peer.send(command.encode() + b"\r")
            peer.terminal(f"Tool rounds per new Lite turn · {rounds}".encode())
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"Inspected the file. The edit is pending.")
        peer.terminal(b"tokens: in")
        peer.send(b"/tools limit default\r")
        restored = "Tool rounds per new Lite turn · 4".encode()
        if peer.terminal(restored, b"Turn in progress. Press Enter to retry.") != restored:
            peer.send(b"\r")
            peer.terminal(restored)
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    turn = _turn(workspace)
    assert turn.opened["max_tool_rounds"] == turn.closed["tool_round_limit_reached"] == 1
    with terminal("tool-limit-reopen.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Tool round limit reached (1)")
        peer.terminal(b"Enter sends")
        peer.send(f"/usage turn {turn.id}\r".encode())
        peer.terminal(b"Reached at step 1")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2


@pytest.mark.parametrize("repeated", [False, True], ids=["redrafted", "still-incomplete"])
def test_recorded_output_limit_redraft_reuses_the_settled_tools_after_restart(workspace, monkeypatch, repeated):
    from wairu.host.transcript import read_page

    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    (workspace / "output-limit").write_text("twice" if repeated else "once")
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\nstream_tools=true\n")
    session = ("--session", "owner", "--record-turns")
    with terminal("length.log", *session, fault="output-limit-settled") as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        peer.send(b"/allow 1\r")
        peer.terminal(b"/allow 2")
        peer.send(b"/allow 2\r")
        while not (workspace / "length-saved").exists():
            assert time.monotonic() < peer.deadline and peer.process.poll() is None
            time.sleep(0.02)
        previous = _turn(workspace)
        assert previous.steps[3]["stream_finish_reason"] == "length" and previous.closed is None
        peer.kill()

    with terminal("length-resumed.log", *session) as peer:
        peer.terminal(b"Enter sends")
        peer.terminal(b"Turn is pending. Use /recovery")
        peer.send(b"/resume-turn\r")
        if repeated:
            peer.terminal(b"The saved answer is incomplete.")
            peer.terminal(b"Clipped compact answer.")
        else:
            peer.terminal(b"The edit was applied and the verifier passed.")
        while not _turn_closed(workspace):
            assert time.monotonic() < peer.deadline and peer.process.poll() is None
            time.sleep(0.02)
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    final = _turn(workspace)
    assert final.id == previous.id
    assert final.closed.get("output_truncated", False) is repeated
    assert final.status().get("output_truncated", False) is repeated
    with final.journal.transaction() as db:
        page = read_page(db, str(workspace), final.id, 0, final.tail, final.tail)
    [closing] = [row for row in page["records"] if row["kind"] == "turn.closed"]
    assert closing.get("output_truncated", False) is repeated
    assert final.steps[4]["stream_finish_reason"] == ("length" if repeated else "stop")
    assert not final.steps[4]["calls"]
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4 + ["redraft"]


@pytest.mark.parametrize("case", ["json", "twice", "legacy"])
def test_headless_jsonl_replays_streamed_tools_and_repairs_clipped_output(workspace, case):
    from llmcore.api import LLMCore

    from wairu.sessions.tool_outcomes import LEGACY_OUTPUT_LIMIT_REDRAFT_POLICY, OUTPUT_LIMIT_REDRAFT_POLICY

    repeated = case == "twice"
    if not hasattr(LLMCore, "can_record_tool_stream"):
        pytest.skip("requires llmcore native stream receipts")
    (workspace / "output-limit").write_text(case)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.protocol]\nstream_tools=true\n")
    repo = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ, "XDG_DATA_HOME": str(workspace / ".local/share"),
        "PYTHONPATH": os.pathsep.join(filter(None, (repo, os.environ.get("PYTHONPATH")))),
    }
    program = f"""\
import sys
from pathlib import Path
from threading import Event
from tests.integration import test_coding_recovery
case = Path("output-limit").read_text()
if case == "json":
    test_coding_recovery.PROMPT += {REDRAFT_JSON_SUFFIX!r}
if case == "legacy" and sys.argv[1]:
    from wairu.cli.commands import print_cmd
    print_cmd.OUTPUT_LIMIT_REDRAFT_POLICY = {LEGACY_OUTPUT_LIMIT_REDRAFT_POLICY}
from tests.integration.test_interactive_coding import _interactive_host
_interactive_host(Path.cwd(), sys.argv[2:], sys.argv[1], Event(), None, False, terminal=True)
"""
    entry = [sys.executable, "-B", "-c", program]
    options = ["--engine", "lite", "--allowed-tools", "patch_file,run_command", "--output-format", "jsonl"]
    process = subprocess.Popen(
        [*entry, "output-limit-settled", *options, "--record-turn", "-p", PROMPT + (REDRAFT_JSON_SUFFIX if case == "json" else "")],
        env=env, cwd=workspace, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 40
        while process.poll() is None and not (workspace / "length-saved").exists() and time.monotonic() < deadline:
            time.sleep(0.025)
    finally:
        if process.poll() is None:
            process.kill()
        stdout, stderr = process.communicate(timeout=5)
    assert (workspace / "length-saved").exists(), (stdout, stderr)
    first = [json.loads(line) for line in stdout.splitlines()]
    proposals = [event for event in first if event["type"] == "tool.proposed"]
    assert [event["name"] for event in proposals] == ["read_file_lines", "patch_file", "run_command"]
    for proposal in proposals:
        settled = next(event for event in first if event["type"] == "model.settled" and event["step"] == proposal["step"])
        started = next(event for event in first if event["type"] == "model.started" and event["step"] == proposal["step"])
        assert settled["finish_reason"] == "tool_calls" and settled["seq"] < proposal["seq"]
        assert any(event["type"] == "response.delta" and event["attempt_at"] == started["at"]
                   and event["seq"] < settled["seq"] for event in first)
    previous = _turn(workspace)
    assert previous.steps[3]["stream_finish_reason"] == "length" and previous.closed is None
    assert previous.opened["output_limit_redraft"] == (
        LEGACY_OUTPUT_LIMIT_REDRAFT_POLICY if case == "legacy" else OUTPUT_LIMIT_REDRAFT_POLICY
    )
    assert (workspace / "checks").read_text() == "file checked\n"

    def resume():
        result = subprocess.run([*entry, "", *options, "--resume-turn", previous.id], env=env, cwd=workspace,
                                capture_output=True, timeout=40)
        assert result.returncode == (8 if repeated else 0), (result.stdout, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    events = resume()
    assert events[-1]["status"] == ("incomplete" if repeated else "ok")
    assert events[-1]["result"].get("output_truncated", False) is repeated
    assert not events[-1]["replayed"]
    expected = {"json": '{"verified":true}', "twice": "Clipped compact answer.",
                "legacy": "The edit was applied and the verifier passed."}
    assert events[-1]["result"]["response"] == expected[case]
    assert all(event["replayed"] for event in events if event["type"] == "tool.proposed")
    assert [event["finish_reason"] for event in events if event["type"] == "model.settled"] == [
        "tool_calls", "tool_calls", "tool_calls", "length", "length" if repeated else "stop",
    ]
    assert resume()[-1]["replayed"]
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4 + ["redraft"]


@pytest.mark.parametrize("engine", ["lite", "auto"])
def test_installed_conversation_goal_pauses_resumes_and_waits_for_owner_review(tmp_path, monkeypatch, engine):
    from threading import Event

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.conversation_goals import ConversationGoal
    from wairu.sessions.darwin_dialogue import read_dialogue

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed NEXT entry point")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    first_inflight, release = Event(), Event()
    objective = "Analyze the source and create a comprehensive report with recommendations. Check the exact value."
    upcoming = "Check the verifier as a separate goal"
    prior = "The earlier review identified answer.py as the source of truth."
    earlier_requests = None if engine == "auto" else 0
    (tmp_path / "answer.py").write_text("value = 17\n")

    class GoalScript(Script):
        def answer(self, body):
            wire = json.dumps(body["messages"])
            if earlier_requests is None:
                if "strategic planning agent" in wire:
                    return "1. Identify the source of the answer."
                return f"Final Answer: {prior}"
            assert "strategic planning agent" not in wire
            if engine == "auto":
                assert prior in wire
            number = len(self.requests) - earlier_requests
            if number == 5:
                assert upcoming in body["messages"][-1]["content"]
                if engine == "auto":
                    assert "round 1 of 6 authorized rounds" in wire
                return "The verifier is available.\nGOAL_READY_FOR_REVIEW"
            assert upcoming not in wire
            if number == 1:
                assert objective in body["messages"][-1]["content"]
                if engine == "auto":
                    assert "round 1 of 1 authorized rounds" in wire
                return "goal-read", "read_file_lines", {"path": "answer.py", "offset": 1, "limit": 1}
            if number == 2:
                def finish():
                    assert any(row["role"] == "tool" and "value = 17" in row["content"]
                               for row in body["messages"])
                    first_inflight.set()
                    assert release.wait(25)
                    return "The source contains value 17. One more check remains."

                return finish
            assert objective in body["messages"][-1]["content"]
            if number == 3:
                if engine == "auto":
                    assert "round 2 of 2 authorized rounds" in body["messages"][-1]["content"]
                return "The retained result still shows 17. I will summarize next."
            assert number == 4 and "value = 17" in wire
            return "The recorded source read verifies value 17.\nGOAL_READY_FOR_REVIEW"

    with replacement.serve(script := GoalScript()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1", PROMPT_TOOLKIT_NO_CPR="1")
        config = tmp_path / "wairu.toml"
        with config.open("a") as profile:
            profile.write("\n[wairu.interactive]\nnext_motion=false\n")
            if engine == "auto":
                profile.write("\n[wairu.goals]\nconversation_rounds_per_run=7\n")
        journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
        goal = ConversationGoal(journal, str(tmp_path), "owner")
        args = ["--config", str(config), "run", "--session", "owner", "--engine", engine, "--record-turns"]
        command = [str(entry), *args, "--tui-backend", "avui"]
        with Peer(command, env, tmp_path, 65, tmp_path / "goal-start.log", dimensions=(24, 80)) as peer:
            try:
                peer.terminal(b"Enter sends")
                if engine == "auto":
                    peer.send(b"Analyze the workspace and create a comprehensive report with recommendations.\r")
                    peer.terminal(prior.encode())
                    while not (rows := read_dialogue(journal, str(tmp_path), "owner", limit=1, lite_session="owner")):
                        assert peer.process.poll() is None and time.monotonic() < peer.deadline
                        time.sleep(0.02)
                    assert rows[0]["engine"] == "darwin" and rows[0]["response"] == prior
                    earlier_requests = len(script.requests)
                start = "/goal start --rounds 1" if engine == "auto" else "/goal"
                peer.send(f"{start} {objective}\r".encode())
                assert first_inflight.wait(25)
                peer.send(f"/goal next {upcoming}\r".encode())
                peer.terminal(b"Upcoming conversation goals")
                peer.send(b"/goal pause")
                if engine == "auto":
                    peer.send(b"\x1bv")
                    peer.terminal(b"FAROL")
                peer.send(b"\r")
                peer.terminal("Conversation goal · paused".encode())
                release.set()
                peer.terminal(b"One more check remains.")
                first = goal.read()
                turn_id = first["turn"]
                original = CodingReceipts(journal, str(tmp_path), turn_id, parent="owner")
                while True:
                    original.load()
                    if original.closed:
                        break
                    assert peer.process.poll() is None and time.monotonic() < peer.deadline
                    time.sleep(0.02)
                assert first["state"] == "paused" and first["rounds"] == 1
                if engine == "auto":
                    assert first["limit"] == 1
                peer.kill()
            finally:
                release.set()

        if engine == "auto":
            config.write_text(config.read_text().replace("conversation_rounds_per_run=7", "conversation_rounds_per_run=6"))
            command = [str(entry.with_name("wairu")), *args, "--no-tui"]
        ready = b"wairu [owner]>" if engine == "auto" else b"Enter sends"
        with Peer(command, env, tmp_path, 55, tmp_path / "goal-resume.log", dimensions=(24, 80)) as peer:
            peer.terminal(ready)
            peer.send(b"/goal status\r")
            peer.terminal("Conversation goal · paused".encode())
            [queued] = goal.upcoming()
            assert queued["objective"] == upcoming
            assert len(script.requests) == earlier_requests + 2
            if engine == "auto":
                assert goal.read()["limit"] == 1
                peer.send(b"/goal resume --rounds 0\r")
                peer.terminal(b"must be a positive integer")
                assert len(script.requests) == earlier_requests + 2 and goal.read()["limit"] == 1
                peer.send(b"/goal resume --rounds=1\r")
                peer.terminal(b"round limit reached")
                peer.terminal(b"authorize more rounds")
                assert len(script.requests) == earlier_requests + 3 and goal.read()["limit"] == 2
                peer.send(b"/goal resume --rounds 1\r")
            else:
                peer.send(b"/goal resume\r")
            peer.terminal(b"for your review")
            snapshot = goal.read()
            assert snapshot["phase"] == "review" and snapshot["rounds"] == 3
            if engine == "auto":
                assert snapshot["limit"] == 3
            peer.send(b"/goal complete\r")
            peer.terminal(b"The verifier is available.")
            peer.terminal(b"for your review")
            assert goal.read()["id"] == queued["id"] and goal.upcoming() == []
            if engine == "auto":
                assert goal.read()["limit"] == 6
            peer.send(b"/goal complete\r")
            deadline = time.monotonic() + 5
            while (settled := goal.read())["state"] != "completed":
                assert peer.process.poll() is None and time.monotonic() < deadline, settled
                time.sleep(0.02)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures and len(script.requests) == earlier_requests + 5
    assert goal.read()["state"] == "completed"
    assert len(journal.streams(str(tmp_path), "coding")) == 4


def test_goal_status_recovers_the_same_pending_approval_from_next_in_classic(tmp_path, monkeypatch):
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.conversation_goals import ConversationGoal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "answer.py"
    target.write_text("value = 17\n")
    final = "The exact edit is ready for review."
    provider = Script()

    def answer(body):
        if feedback := replacement.native_feedback(body["messages"], "goal-edit"):
            assert feedback[0] == ("call", "patch_file") and len(feedback) == 2
            assert target.read_text() == "value = 18\n"
            return f"{final}\nGOAL_READY_FOR_REVIEW"
        return "goal-edit", "patch_file", {"path": "answer.py", "old_string": "value = 17", "new_string": "value = 18"}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        config = tmp_path / "wairu.toml"
        with config.open("a") as profile:
            profile.write("\n[wairu.interactive]\nnext_motion=false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        goal = ConversationGoal(journal, str(workspace), "owner")
        flags = ["--config", str(config), "run", "--session", "owner", "--engine", "auto", "--record-turns"]
        entry = Path(sys.executable).with_name("wairu-next")
        with Peer([str(entry), *flags], env, workspace, 60, tmp_path / "next.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/goal start --rounds 2 Update the value in answer.py to eighteen.\r")
            peer.terminal(b"/allow 1")
            pending = goal.read()
            assert pending["last_round"]["outcome"] == "approval" and pending["waiting_turn"] == pending["turn"]
            peer.send(b"/goal status")
            peer.send(b"\x1bv")
            peer.terminal(b"FAROL")
            peer.send(b"\r")
            peer.terminal(b"Tool approval pending")
            peer.terminal(pending["turn"].encode())
            assert goal.read() == pending and target.read_text() == "value = 17\n" and len(provider.requests) == 1
            peer.kill()

        with Peer([str(entry.with_name("wairu")), *flags, "--no-tui"], env, workspace, 65,
                  tmp_path / "classic.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"wairu [owner]>")
            peer.send(b"/goal status\r")
            peer.terminal(b"Tool approval pending")
            peer.terminal(pending["turn"].encode())
            peer.send(b"/goal resume\r")
            peer.terminal(b"Recover recorded turn")
            assert goal.read() == pending and len(provider.requests) == 1
            peer.send(b"/resume-turn\r")
            peer.terminal(b"Approve patch_file?")
            assert target.read_text() == "value = 17\n"
            peer.send(b"y\r")
            peer.terminal(final.encode())
            peer.send(b"/goal status\r")
            peer.terminal(b"Evidence ready for review")
            assert goal.read()["last_round"]["turn_id"] == pending["turn"] and goal.read()["rounds"] == 1
            assert "waiting_turn" not in goal.read()
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert not provider.failures and len(provider.requests) == 2 and target.read_text() == "value = 18\n"


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
@pytest.mark.parametrize("engine", ["lite", "auto"])
def test_installed_companion_goal_queue_starts_in_the_resumed_idle_owner(tmp_path, monkeypatch, engine):
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.conversation_goals import ConversationGoal

    launcher = Path(sys.executable).with_name("wairu-next")
    if not launcher.is_file():
        pytest.skip("Requires the installed NEXT entry point")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    objective, edited = "Verify the queue handoff", "Verify the exact companion revision"
    anchor_requests = None

    class GoalScript(Script):
        def answer(self, body):
            if anchor_requests is None:
                if engine == "auto":
                    if "strategic planning agent" in json.dumps(body["messages"]):
                        return "1. Establish the owner context for review."
                    return "Final Answer: Owner anchor settled."
                return "Owner anchor settled."
            assert len(self.requests) == anchor_requests + 1 and edited in body["messages"][-1]["content"]
            if engine == "auto":
                assert "Owner anchor settled." in json.dumps(body["messages"])
                assert "round 1 of 3 authorized rounds" in body["messages"][-1]["content"]
            return "Companion objective verified.\nGOAL_READY_FOR_REVIEW"

    with replacement.serve(script := GoalScript()) as base, TemporaryDirectory(prefix="wairu-goal-") as directory:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        home = tmp_path / "home"
        config = tmp_path / "wairu.toml"
        with config.open("a") as profile:
            profile.write("accept_attached_prompts=true\n")
            if engine == "auto":
                profile.write("\n[wairu.goals]\nconversation_rounds_per_run=2\n")
        journal = SessionJournal(home / ".local/share/wairu/journal")
        goal = ConversationGoal(journal, str(tmp_path), "owner")
        endpoint = Path(directory) / "host.sock"
        owner = [str(launcher), "--config", str(config), "run", "--session", "owner",
                 "--engine", engine, "--tui-backend", "avui", "--record-turns"]
        with Peer(owner, env, tmp_path, 45, tmp_path / "goal-owner.log") as terminal:
            terminal.terminal(b"Enter sends")
            if engine == "auto":
                terminal.send(b"Analyze the workspace and create a comprehensive report with recommendations.\r")
            else:
                terminal.send(b"Establish the owner anchor.\r")
            terminal.terminal(b"Owner anchor settled.")
            anchor_requests = len(script.requests)
            [opened] = journal.streams(str(tmp_path), "darwin-interactive" if engine == "auto" else "coding")
            anchor = opened["id"]
            terminal.send(b"Keep an unfinished owner draft")
            terminal.terminal(b"Keep an unfinished owner draft")

            with local_host(tmp_path, home, endpoint, command=(str(launcher), "host")) as process:
                async def inspect():
                    async with ready_socket(process, endpoint, tmp_path) as client:
                        return await client.read_goal_queue(anchor)

                empty = asyncio.run(inspect())
                assert empty["at"] == 0 and empty["goal"] is None
                attach = [str(launcher), "turn", "attach", anchor, "--socket", str(endpoint), "--conversation"]
                if engine == "auto":
                    attach.append("--include-darwin")
                connected = b"Mixed transcript connected" if engine == "auto" else b"Shared host connected"
                with Peer(attach, env, tmp_path, 35, tmp_path / "goal-attach.log") as companion:
                    companion.terminal(connected)
                    companion.send(f"/goal next {objective}\r".encode())
                    companion.terminal(b"Upcoming conversation goals")
                    companion.send(b"/goal next manage\r")
                    companion.terminal(b"Space move")
                    companion.send(b"e")
                    companion.terminal(b"Enter saves")
                    companion.send(b"\x1b[F" + b"\x7f" * len(objective) + edited.encode() + b"\r")
                    companion.terminal(b"Space move")
                    assert asyncio.run(inspect())["entries"][0]["objective"] == edited
                    companion.send(b"\x1b")
                    companion.terminal(connected)
                    companion.send(b"/goal next start\r")
                    companion.terminal(b"waiting for the owner")
                    companion.send(b"/goal status\r")
                    companion.terminal(b"No conversation goal.")
                    queued = asyncio.run(inspect())
                    assert queued["start_requested"] and queued["goal"] is None
                    companion.send(b"/quit\r")
                    assert companion.process.wait(timeout=8) == 0
                assert len(script.requests) == anchor_requests and goal.queue_view()["start_requested"]
            terminal.kill()

        if engine == "auto":
            config.write_text(config.read_text().replace("conversation_rounds_per_run=2", "conversation_rounds_per_run=3"))
        with Peer(owner, env, tmp_path, 35, tmp_path / "goal-reopened.log") as terminal:
            terminal.terminal(b"Companion objective verified.")
            terminal.terminal(b"for your review")
            snapshot = goal.queue_view()
            assert not snapshot["start_requested"] and snapshot["entries"] == []
            assert snapshot["goal"]["phase"] == "review" and snapshot["goal"]["id"] == queued["entries"][0]["id"]
            if engine == "auto":
                assert snapshot["goal"]["limit"] == 3
            turn = CodingReceipts(journal, str(tmp_path), snapshot["goal"]["turn"], parent="owner")
            turn.load()
            assert turn.opened["goal_round"] == {"goal_id": snapshot["goal"]["id"], "ordinal": 1}
            terminal.send(b"/quit\r")
            assert terminal.process.wait(timeout=8) == 0
    assert not script.failures and len(script.requests) == anchor_requests + 1


def test_avui_workspace_edit_permission_records_exact_edit_and_still_asks_for_shell(workspace, monkeypatch):
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    with terminal("workspace-edits.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/permission workspace-edits\r")
        peer.terminal("Tool permission · workspace-edits".encode())
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal("run_command · /allow 2".encode())
        turn = _turn(workspace)
        [pending] = turn.status()["pending_approvals"]
        assert pending["tool"] == "run_command"
        edit = turn.approvals[turn.call_key(1, "patch_file")]
        assert edit["source"] == "workspace-edits" and edit["approved"] is True
        assert (workspace / "answer.py").read_text() == "value = 2\n"
        assert not (workspace / "checks").exists()
        diff = _command(["turn", "diff", turn.id, "--operation", "1", "--json"])
        assert diff["selected"]["approval_source"] == "workspace-edits"
        peer.kill()

    with terminal("workspace-edits-resume.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/permission\r")
        peer.terminal("Tool permission · ask".encode())
        peer.send(b"/resume-turn\r")
        peer.terminal("run_command · /allow 2".encode())
        peer.send(b"/allow 2\r")
        peer.terminal(b"Verified the edit.")
        while not _turn_closed(workspace):
            assert peer.process.poll() is None and time.monotonic() < peer.deadline
            time.sleep(0.02)
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    settled = _turn(workspace)
    assert settled.id == turn.id and settled.closed["response"] == "Verified the edit."
    assert "source" not in settled.approvals[settled.call_key(2, "run_command")]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


@pytest.mark.parametrize("state", ["active", "revoked", "expired", "different-session", "revoked-before-effect"])
def test_avui_remembered_shell_grant_reopens_with_exact_scope(workspace, monkeypatch, state):
    from wairu.sessions import shell_grants

    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    command = f"{shlex.quote(sys.executable)} verify.py"
    with terminal("remember-shell.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(f"/permission shell remember {command}\r".encode())
        peer.terminal(b"Remembered shell grant")
        [grant] = shell_grants.read_shell_grants(journal, str(workspace), "owner")
        if state == "revoked":
            peer.send(f"/permission shell revoke {grant['id']}\r".encode())
            peer.terminal(b"Shell grant revoked.")
        peer.kill()

    if state == "expired":
        from types import SimpleNamespace

        with monkeypatch.context() as clock:
            clock.setattr(shell_grants, "time", SimpleNamespace(time=lambda: time.time() - 7200))
            shell_grants.remember_shell_grant(journal, str(workspace), "owner", command, grant["profile"])
    parent = "other-owner" if state == "different-session" else "owner"
    raced = state == "revoked-before-effect"
    if raced:
        (workspace / "shell-grant-expired").touch()
    with terminal("remember-shell-reopened.log", "--session", parent, "--record-turns",
                  fault="revoke-shell-at-effect" if raced else "") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/permission shell\r")
        peer.terminal(grant["id"].encode() if state == "active" or raced else b"No remembered shell grants.")
        if state == "active":
            peer.send(b"/status\r")
            peer.terminal(b"1 active of 1 stored")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal("patch_file · /allow 1".encode())
        peer.send(b"/allow 1\r")
        if state != "active" and not raced:
            peer.terminal("run_command · /allow 2".encode())
            assert not (workspace / "checks").exists()
            peer.send(b"/allow 2\r")
        peer.terminal(b"Remembered approval changed before execution." if raced else b"Verified the edit.")
        [row] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), row["id"], parent=parent)
        deadline = time.monotonic() + 5
        while True:
            turn.load()
            if turn.closed:
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    shell_key = turn.call_key(2, "run_command")
    saved = turn.approvals[shell_key]
    if state == "active" or raced:
        assert saved["source"] == shell_grants.SHELL_GRANT_SOURCE and saved["shell_grant"] == grant
    else:
        assert "source" not in saved and "shell_grant" not in saved
    if raced:
        assert shell_key not in turn.effects and not (workspace / "checks").exists()
        assert turn.results[shell_key]["result"]["error_code"] == "approval_expired"
        assert turn.results[shell_key]["executed"] is False
    else:
        assert (workspace / "checks").read_text() == "file checked\n"
    if state == "active":
        from wairu.sessions.tool_inventory_receipts import read_tool_receipt
        from wairu.sessions.turn_comparison import read_tool_profile
        from wairu.sessions.turn_usage import read_turn_usage

        usage = read_turn_usage(journal, str(workspace), turn.id)
        summary = usage["tool_activity"]["approvals"]
        assert summary["unanswered_requests"] == 0
        assert set(summary["by_source"]) == {"unattributed", "remembered-shell"}
        granted = summary["by_source"]["remembered-shell"]
        assert granted["approved"] == granted["wait_us"]["measured"] == 1
        detail = read_tool_receipt(journal, str(workspace), turn.result_sequences[shell_key], turn_id=turn.id)
        assert detail["approval_source"] == "remembered-shell"
        [profile] = read_tool_profile(journal, str(workspace), parent, tool="run_command")["tools"]
        assert profile["approvals"]["by_source"] == {"remembered-shell": granted}


@pytest.mark.parametrize("selection", ["avui-command", "avui-review", "classic-review"])
def test_remember_local_shell_from_the_approval_prompt(workspace, monkeypatch, selection):
    from wairu.sessions import shell_grants
    from wairu.sessions.journal import contract_digest

    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    (workspace / "answer.py").write_text("value = 2\n")
    backend = selection.split("-", 1)[0]
    entry = b"Enter sends" if backend == "avui" else b"wairu [owner]"

    def settled(peer, call):
        while peer.process.poll() is None and time.monotonic() < peer.deadline:
            row = journal.streams(str(workspace), "coding")[0]
            turn = CodingReceipts(journal, str(workspace), row["id"], parent="owner")
            turn.load()
            if turn.closed and turn.call_key(0, f"shell-review-{call}") in turn.approvals:
                return turn
            time.sleep(0.02)
        pytest.fail(f"The {call} shell review did not settle")

    with terminal("remember-from-review.log", "--session", "owner", "--record-turns", backend=backend) as peer:
        peer.terminal(entry)
        peer.send(f"{SHELL_REVIEW_PROMPT}first\r".encode())
        if selection == "classic-review":
            peer.terminal(b"r approves and remembers for 1h")
            peer.send(b"r\r")
        else:
            peer.terminal(b"/allow 1 --remember")
            if selection == "avui-review":
                peer.send(b"\x1br")
                peer.terminal(b"Alt+M allow + remember (1h)")
                peer.send(b"\x1bm")
            else:
                peer.send(b"/allow 1 --remember\r")
        peer.terminal(b"Shell fixture verified.")
        first = settled(peer, "first")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    [grant] = shell_grants.read_shell_grants(journal, str(workspace), "owner")
    assert grant["arguments_sha256"] == contract_digest({"command": f"{shlex.quote(sys.executable)} verify.py"})
    assert "source" not in first.approvals[first.call_key(0, "shell-review-first")]

    with terminal("remember-review-reopened.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(f"{SHELL_REVIEW_PROMPT}again\r".encode())
        peer.terminal(b"Shell fixture verified.")
        again = settled(peer, "again")
        peer.send(f"{SHELL_REVIEW_PROMPT}timed\r".encode())
        peer.terminal(b"run_command \xc2\xb7 /allow 3")
        peer.send(b"/allow 3 --remember\r")
        peer.terminal(b"Remembering is available for exact local shell commands.")
        peer.send(b"\x01/deny 3\r")
        peer.terminal(b"Shell fixture skipped.")
        timed = settled(peer, "timed")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    assert shell_grants.read_shell_grants(journal, str(workspace), "owner") == [grant]
    assert len({first.id, again.id, timed.id}) == 3
    assert again.approvals[again.call_key(0, "shell-review-again")]["shell_grant"] == grant
    assert timed.approvals[timed.call_key(0, "shell-review-timed")]["approved"] is False
    assert (workspace / "checks").read_text().splitlines() == ["file checked"] * 2


def test_avui_recovery_shows_the_committed_edit_and_failed_verifier(workspace, monkeypatch):
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    (workspace / "shell-nonzero").touch()
    with (workspace / "verify.py").open("a") as script:
        script.write("\nraise SystemExit(7)\n")
    command = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    process, marker, output = _start(workspace, command, crash="provider-verifier", initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [pending] = turn.status()["pending_approvals"]
        _command(["turn", "decide", turn.id, pending["request_id"], "allow",
                  "--session", "owner", "--at", str(pending["sequence"])])
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)

    turn.load()
    cursor = turn.tail
    snapshot = _command(["turn", "recovery", turn.id, "--json"])
    [edit], [check] = snapshot["recorded_work"]["edits"], snapshot["recorded_work"]["checks"]
    assert snapshot["phase"] == "provider" and snapshot["through_seq"] == cursor
    assert edit["state"] == "applied" and edit["files"] == [{"path": "answer.py", "state": "post-image confirmed"}]
    assert check["state"] == "exit 7" and check["exit_code"] == 7 and check["timed_out"] is False
    assert edit["result_sequence"] == turn.result_sequences[turn.call_key(1, "patch_file")]
    assert check["result_sequence"] == turn.result_sequences[turn.call_key(2, "run_command")]
    assert all(private not in json.dumps(snapshot) for private in ("verify.py", "file checked", "value = 2"))

    with terminal("recovery-work.log", "--session", "owner", "--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/trace\r")
        peer.terminal(b"Coding turn timeline")
        peer.terminal(b"shell exit 7")
        peer.send(b"\x1b")
        peer.terminal(b"Enter sends")
        peer.send(b"/recovery pick\r")
        peer.terminal(b"answer.py \xc2\xb7 post-image confirmed")
        peer.terminal(b"Check 1 \xc2\xb7 exit 7")
        peer.send(b"\r")
        peer.terminal(b"Authorize one resend")
        peer.send(b"\x1b")
        peer.terminal(b"Review provider resend")
        turn.load()
        assert turn.tail == cursor and (workspace / "requests").read_text().splitlines() == ["request"] * 4
        peer.send(b"\r")
        peer.terminal(b"Authorize resend and resume")
        peer.send(b"\x1b[B\x1b[B\r")
        peer.terminal(b"Reopening recorded turn")
        peer.terminal(b"Verifier exited with code 7.")
        peer.send(b"/quit --after-turn\r")
        assert peer.process.wait(timeout=10) == 0
    turn.load()
    assert turn.closed["response"] == "Verifier exited with code 7." and list(turn.provider_retries) == [cursor]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


@pytest.mark.parametrize("cut", ["", "turn.closed"], ids=["live", "hard-stop"])
def test_avui_tool_stall_pauses_followups_at_turn_settlement(workspace, monkeypatch, cut):
    from wairu.sessions.followups import ConversationFollowups
    from wairu.sessions.tool_outcomes import TOOL_STALLED, TOOL_STALL_MESSAGE

    (workspace / "repeat-failure").write_text("pause")
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    queue = ConversationFollowups(journal, str(workspace), "owner")
    with terminal("queue-stalled.log", "--record-turns", "--session", "owner", fault=cut) as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"Recorded coding turn")
        peer.send(LOCAL_DRAFT.encode() + b"\r")
        peer.terminal(b"1 waiting")
        [waiting] = queue.entries()
        (workspace / "release-proposal").touch()
        if cut:
            while not _turn_closed(workspace):
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(0.02)
            peer.kill()
        else:
            peer.terminal(TOOL_STALL_MESSAGE.encode())
            peer.terminal(b"paused")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    turn = _turn(workspace)
    assert turn.closed["tool_stop"] == TOOL_STALLED
    [paused] = queue.entries()
    assert (paused.turn_id, paused.text, paused.state) == (waiting.turn_id, LOCAL_DRAFT, "paused")
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3

    with terminal("queue-stalled-reopen.log", "--resume-turn", turn.id) as peer:
        peer.terminal(b"1 paused")
        peer.terminal(b"Enter sends")
        assert queue.entries() == [paused]
        assert not (workspace / "owner-prompts").exists()
        peer.send(b"/trace loops\r")
        peer.terminal(b"Wairu stopped after identical failed rounds")
        peer.terminal(f"receipt #{turn.tool_stall['sequence']}".encode())
        peer.send(b"/queue resume\r")
        peer.terminal(b"Local draft completed.")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    assert queue.entries() == []
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]


@pytest.mark.parametrize("image_source,reopen_backend", [
    pytest.param(None, "avui", id="text"),
    pytest.param(None, "classic", id="classic"),
    pytest.param("file", "avui", id="image"),
    pytest.param("clipboard", "avui", id="clipboard",
                 marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop clipboard")),
    pytest.param("clipboard-command", "avui", id="clipboard-command",
                 marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop clipboard")),
    pytest.param("clipboard-file-list", "avui", id="clipboard-file-list",
                 marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux desktop clipboard")),
])
def test_avui_local_followups_survive_process_death_before_and_after_native_admission(
    workspace, monkeypatch, image_source, reopen_backend,
):
    from wairu.sessions.followups import ConversationFollowups

    with_image = image_source is not None
    edit_queued_image = image_source == "file"
    use_clipboard = image_source in ("clipboard", "clipboard-command", "clipboard-file-list")
    if use_clipboard:
        target = "text/uri-list" if image_source == "clipboard-file-list" else "image/png"
        helper = workspace / "xclip"
        helper.write_text(
            f"#!{sys.executable} -B\n"
            "import sys\nfrom pathlib import Path\n"
            "assert sys.argv[1:5] == ['-selection', 'clipboard', '-out', '-target']\n"
            "text = Path('clipboard-text').exists()\n"
            "target = sys.argv[5]\n"
            "if target == 'TARGETS':\n"
            f"    print('UTF8_STRING' if text else 'UTF8_STRING\\n{target}')\n"
            "elif target == 'image/png' and not text:\n"
            "    sys.stdout.buffer.write(Path('screen detail.png').read_bytes())\n"
            "elif target == 'text/uri-list' and not text:\n"
            "    print(Path('screen detail.png').resolve().as_uri())\n"
            "elif target == 'UTF8_STRING' and text:\n"
            "    sys.stdout.write('Finish the local ')\n"
            "else:\n"
            "    raise SystemExit(1)\n",
        )
        helper.chmod(0o700)
        monkeypatch.setenv("PATH", str(workspace) + os.pathsep + os.environ["PATH"])
        monkeypatch.setenv("DISPLAY", ":clipboard-fixture")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    queue = ConversationFollowups(journal, str(workspace), "owner")
    screenshot = workspace / "screen detail.png"
    if with_image:
        (workspace / "queued-image-vision").touch()
        screenshot.write_bytes(b64decode(QUEUED_IMAGE))
    with terminal("queue-first.log", "--record-turns", "--session", "owner") as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        if edit_queued_image:
            peer.send(FRESH_ATTACHED.encode() + b"\r")
            peer.terminal("waiting · /queue".encode())
        if use_clipboard:
            peer.send(b"\x16" if image_source == "clipboard" else b"/image paste\r")
            peer.terminal(b"1 staged image")
            (workspace / "clipboard-text").touch()
            peer.send(b"\x16")
            peer.terminal(b"Finish the local")
            peer.send(b"\x1b[200~draft.\x1b[201~\r")
        elif with_image:
            peer.send(b'/image "screen detail.png"\r')
            peer.terminal(b"staged image" if edit_queued_image else b"1 staged image")
        if edit_queued_image:
            peer.send(b"Review this screenshot later.\r")
        elif not use_clipboard:
            peer.send(LOCAL_DRAFT.encode() + b"\r")
        if not edit_queued_image:
            peer.terminal("waiting · /queue".encode())
            peer.send(FRESH_ATTACHED.encode() + b"\r")
        while len(queue.entries()) < 2:
            assert peer.process.poll() is None and time.monotonic() < peer.deadline
            time.sleep(0.02)
        if edit_queued_image:
            _, image_prompt = queue.entries()
            peer.send(b"\x1bq")
            peer.terminal("Follow-ups · 2 waiting".encode())
            peer.send(b"\x1b[B\r")
            peer.terminal(f"Edit queued prompt {image_prompt.turn_id[:8]}".encode())
            peer.send(b"\x01" + LOCAL_DRAFT.encode() + b"\r")
            peer.terminal(f"2. {LOCAL_DRAFT}".encode())
            peer.send(b"\x1b[1;3A")
            while queue.entries()[0].turn_id != image_prompt.turn_id:
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(0.02)
            peer.send(b"\x1b")
            peer.terminal(b"/allow 1")
        first, second = queue.entries()
        assert (first.text, second.text) == (LOCAL_DRAFT, FRESH_ATTACHED)
        assert (first.image_count, second.image_count) == (int(with_image), 0)
        if with_image:
            screenshot.unlink()
            assert queue.images_for(first) == [{"data": QUEUED_IMAGE, "media_type": "image/png"}]
            (workspace / "queued-image-unavailable").touch()
        assert not (workspace / "owner-prompts").exists()
        origin = pending_interactive(journal, str(workspace), "owner")
        assert origin is not None
        peer.kill()

    with terminal("queue-admission.log", "--resume-turn", origin, fault="local-followup-admitted") as peer:
        peer.terminal(b"/allow 1")
        peer.send(b"/allow 1\r")
        peer.terminal(b"/allow 2")
        peer.send(b"/allow 2\r")
        if with_image:
            peer.terminal(b"known vision support")
            peer.terminal(b"paused")
            assert not (workspace / "owner-prompts").exists()
            paused = queue.entries()
            assert [entry.state for entry in paused] == ["paused", "paused"]
            assert paused[0].image_count == 1
            (workspace / "queued-image-unavailable").unlink()
            peer.send(b"/queue resume\r")
        assert peer.process.wait(timeout=30) == -signal.SIGKILL
    assert queue.entries() == [second]
    assert pending_interactive(journal, str(workspace), "owner") == first.turn_id
    assert not (workspace / "owner-prompts").exists()

    classic = reopen_backend == "classic"
    if classic:
        queue.update("pause")
    with terminal("queue-recovered.log", "--resume-turn", first.turn_id, backend=reopen_backend) as peer:
        peer.terminal(b"Local draft completed.")
        if classic:
            peer.terminal(b"wairu [owner]")
            assert [entry.state for entry in queue.entries()] == ["paused"]
            assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]
            peer.send(b"/queue add Compare the release notes.\r")
            peer.terminal("Follow-ups · paused".encode())
            original, added = queue.entries()
            assert original.turn_id == second.turn_id
            assert added.text == "Compare the release notes." and added.state == "paused"
            peer.send(f"/queue remove {added.turn_id[:8]}\r".encode())
            peer.terminal("Follow-ups · paused".encode())
            peer.send(b"/queue resume\r")
        peer.terminal(b"Fresh attached prompt completed.")
        peer.terminal(b"wairu [owner]" if classic else b"turn 3")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    assert queue.entries() == []
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT, FRESH_ATTACHED]
    for entry, response in ((first, "Local draft completed."), (second, "Fresh attached prompt completed.")):
        turn = CodingReceipts(journal, str(workspace), entry.turn_id, parent="owner")
        turn.load()
        assert turn.opened["display_prompt"] == entry.text and turn.closed["response"] == response
        if entry == first and with_image:
            assert turn.opened["options"]["require_attachments"] is True
            assert turn.opened["options"]["attachments"] == [{"data": QUEUED_IMAGE, "media_type": "image/png"}]
        else:
            assert "attachments" not in turn.opened["options"]


@pytest.mark.parametrize("stop", ["slash-command", "ctrl-c", "sigint"])
def test_avui_owner_cancel_preserves_the_stop_and_paused_queue_across_restart(workspace, monkeypatch, stop):
    fcntl = pytest.importorskip("fcntl")
    from wairu.sessions.followups import ConversationFollowups

    _seed_conversation(workspace)
    _install_blocking_verifier(workspace)
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    queue = ConversationFollowups(journal, str(workspace), "owner")
    with terminal("cancel-owner.log", "--record-turns", "--session", "owner", fault="cancel-stamped") as peer:
        peer.terminal(b"Enter sends")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        peer.send(b"/allow 1\r")
        peer.terminal(b"/allow 2")
        peer.send(b"/allow 2\r")
        while not (workspace / "verifier.ready").exists():
            assert peer.process.poll() is None and time.monotonic() < peer.deadline
            time.sleep(0.02)
        with (workspace / "verifier.lock").open("rb") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        peer.send(NEXT_PROMPT.encode() + b"\r")
        peer.terminal(b"1 waiting")
        [queued] = queue.entries()
        if stop == "sigint":
            peer.process.send_signal(signal.SIGINT)
        else:
            peer.send(b"\x03" if stop == "ctrl-c" else b"/cancel\r")
        peer.terminal(b"Cancellation queued", b"Turn stopped")
        interrupted = _turn(workspace)
        while not interrupted.cancelled:
            assert peer.process.poll() is None and time.monotonic() < peer.deadline
            time.sleep(0.02)
            interrupted.load()
        assert not interrupted.archive_request and not interrupted.closed
        with (workspace / "verifier.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        peer.kill()

    [paused] = queue.entries()
    assert (paused.turn_id, paused.text, paused.state) == (queued.turn_id, NEXT_PROMPT, "paused")
    requests = workspace / "requests"
    assert requests.read_text().splitlines() == ["request"] * 3
    with terminal("cancel-recovered.log", "--resume-turn", interrupted.id) as peer:
        peer.terminal(b"Turn cancelled and archived")
        assert queue.entries() == [paused]
        assert requests.read_text().splitlines() == ["request"] * 3
        peer.send(b"/queue resume\r")
        peer.terminal(b"Verified conversation continued.")
        continued = CodingReceipts(journal, str(workspace), paused.turn_id, parent="owner")
        continued.load()
        while continued.closed is None:
            assert peer.process.poll() is None and time.monotonic() < peer.deadline
            time.sleep(0.02)
            continued.load()
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    interrupted.load()
    assert interrupted.archived["unconfirmed"]["effects"][0]["call_id"] == "run_command"
    assert queue.entries() == []
    assert requests.read_text().splitlines() == ["request"] * 3 + ["after archive"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "verifier.finished").exists()


@pytest.mark.parametrize("stage", ["approval", "verifier"])
def test_classic_ctrl_c_archives_the_turn_without_exiting_and_pauses_the_queue(workspace, monkeypatch, stage):
    from uuid import uuid4

    from wairu.sessions.followups import ConversationFollowups

    fcntl = pytest.importorskip("fcntl")
    _seed_conversation(workspace)
    _install_blocking_verifier(workspace)
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    queue = ConversationFollowups(journal, str(workspace), "owner")
    before_edit = (workspace / "answer.py").read_text()
    with terminal("classic-cancel.log", "--record-turns", "--session", "owner", backend="classic") as peer:
        peer.terminal(b"wairu [owner]")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"Approve patch_file?")
        if stage == "verifier":
            peer.send(b"y\r")
            peer.terminal(b"Approve run_command?")
            peer.send(b"y\r")
            while not (workspace / "verifier.ready").exists():
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(0.02)
        [queued] = queue.add(uuid4().hex, NEXT_PROMPT)
        peer.send(b"\x03")
        peer.terminal(b"Turn cancelled and archived")
        peer.terminal(b"wairu [owner]")
        original = _turn(workspace)
        assert original.cancelled and original.archived and not original.closed
        [held] = queue.entries()
        assert (held.turn_id, held.state) == (queued.turn_id, "paused")
        assert "after archive" not in (workspace / "requests").read_text()
        if stage == "verifier":
            with (workspace / "verifier.lock").open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not (workspace / "verifier.finished").exists()
            assert (workspace / "answer.py").read_text() == "value = 2\n"
        else:
            assert not original.approvals
            assert (workspace / "answer.py").read_text() == before_edit

        peer.send(b"/queue resume\r")
        peer.terminal(b"Verified conversation continued.")
        peer.terminal(b"wairu [owner]")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    continued = CodingReceipts(journal, str(workspace), queued.turn_id, parent="owner")
    continued.load()
    assert continued.closed and not queue.entries()
    assert (workspace / "requests").read_text().splitlines().count("after archive") == 1


def test_owner_avui_answers_in_a_separate_composer_and_keeps_its_local_draft(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile, origin, question = _closed_background_origin(workspace)
    host = HostService(origin.journal, origin.workspace)
    address = {"turn_id": origin.id, "question_id": question["question_id"]}
    token = question["question_id"][:12]
    f8 = b"\x1b[19~"
    select_suffix = b"\x1b[1;2D" * 2
    draft = b"Finish the local XX"
    reserved = []

    def return_to_draft():
        receipt = host.call("question.background.read", address)
        assert receipt["state"] == "queued"
        assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback"]
        reserved.append(receipt["followup_turn_id"])
        return f8

    def settled_followup():
        [turn_id] = reserved
        followup = CodingReceipts(origin.journal, origin.workspace, turn_id, parent=origin.parent)
        followup.load()
        return followup.closed is not None

    command = [
        sys.executable, "-c",
        "import sys; from pathlib import Path;"
        "from tests.integration.test_interactive_coding import _interactive_host;"
        "_interactive_host(Path.cwd(), sys.argv[1:], None, None, None, False, terminal=True)",
        *profile, "--tui-backend", "avui",
    ]
    run_terminal_case(
        command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
        [(b"F8 questions", draft), (draft, select_suffix + f8),
         (BACKGROUND_TEXT.encode(), b"\r"),
         (b"Question 1 of 1", f"/answer {token} note {BACKGROUND_ANSWER}\r".encode()),
         (b"Draft answer saved", f"/submit {token}\r".encode()),
         (b"Background answer queued.", return_to_draft), (b"\x1b[?25h", b"draft.\r"),
         (b"Local draft completed.", b""), (BACKGROUND_RESULT.encode(), b""), (settled_followup, b"\x11")],
        cwd=workspace, dimensions=(24, 80), line_input=False,
    )
    [turn_id] = reserved
    followup = CodingReceipts(origin.journal, origin.workspace, turn_id, parent=origin.parent)
    followup.load()
    assert followup.opened["background_reply"]["origin"] == origin.id
    assert followup.closed["response"] == BACKGROUND_RESULT
    assert host.call("question.background.read", address)["state"] == "admitted"
    assert (workspace / "owner-prompts").read_text().splitlines() == [LOCAL_DRAFT]
    assert (workspace / "requests").read_text().splitlines() == ["ask", "answer feedback", "background follow-up"]


def test_owner_avui_pages_past_the_legacy_cap_and_withdraws_the_selected_window(workspace):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    profile = _question_profile(workspace)
    with (workspace / "fixture.toml").open("a") as config:
        config.write("background_questions=true\n")
    journal = SessionJournal(workspace / ".local/share/wairu/journal")

    windows = asyncio.run(_seed_background_windows(workspace, "owner", 17))
    selected = windows[-1]["question_id"][:12]
    command = [
        sys.executable, "-c",
        "import sys; from pathlib import Path;"
        "from tests.integration.test_interactive_coding import _interactive_host;"
        "_interactive_host(Path.cwd(), sys.argv[1:], None, None, None, False, terminal=True)",
        *profile, "--tui-backend", "avui",
    ]
    f8, down = b"\x1b[19~", b"\x1b[B"
    run_terminal_case(
        command, {**os.environ, "TERM": "xterm-256color", "HOME": str(workspace)},
        [(b"F8 questions", f8), (b"Page 1", down * 8 + b"\r"),
         # The terminal redraw sends only the page-number cell when the heading is otherwise identical.
         (b"\x1b[1;29H\x1b[0m2", down * 9 + b"\r"), (b"\x1b[1;29H\x1b[0m3", b"\r"),
         (b"Question 1 of 1", f"/withdraw {selected}\r".encode()),
         (b"Question withdrawn", f8 + b"\x11")],
        cwd=workspace, dimensions=(24, 80), line_input=False,
    )
    host = HostService(journal, str(workspace))
    assert [host.call("question.background.read", address)["state"] for address in windows] == ["open"] * 16 + ["withdrawn"]
    assert not (workspace / "requests").exists()


def _save_text_reply_for_resume(workspace, streamed, *, scoped=False):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_saved_text_streams", False):
        pytest.skip("requires llmcore stream completion receipts")
    command = _text_only_profile(workspace)
    if scoped:
        (workspace / "AGENTS.md").write_text(GUIDED_TEXT_RULE)
        with (workspace / "fixture.toml").open("a") as config:
            config.write("\n[wairu.project]\nscoped_instructions=true\n")
    if not streamed:
        (workspace / "native-stream-unavailable").touch()
    process, marker, output = _start(workspace, command, crash="response-saved/0", initial=NEXT_PROMPT)
    try:
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)
    turn = _turn(workspace)
    assert turn.inflight == 0 and turn.provider_attempt["completion"].get("stream", False) is streamed
    return turn


@pytest.mark.parametrize("streamed", [True, False], ids=["streamed", "buffered-adapter"])
def test_avui_status_and_recovery_recognize_a_saved_reply(workspace, monkeypatch, streamed):
    terminal = _recorded_avui_terminal(workspace, monkeypatch)
    turn = _save_text_reply_for_resume(workspace, streamed)
    session_file = workspace / "sessions/owner.json"
    original = session_file.read_bytes()
    changed = json.loads(original)
    changed["messages"][-1]["content"] = "Externally changed."
    # Let the owner open before the saved reply becomes verifiable. Otherwise
    # session initialization adopts it and there is no pending turn to inspect.
    session_file.write_text(json.dumps(changed))
    boundary = turn.tail
    with terminal("saved-usage.log", "--session", "owner", "--record-turns", "--persona", "advice", screen=True) as peer:
        peer.terminal(b"Enter sends")
        session_file.write_bytes(original)
        peer.send(b"/usage last\r")
        peer.visible("1 reply saved", "Saved reply awaiting recovery", "locally estimated")
        peer.send(b"/status\r")
        peer.visible("1 reply saved", "Provider recovery · Reply saved · /resume-turn")
        peer.send(b"/recovery route\r")
        peer.terminal(b"A saved reply matches this request. Use /resume-turn.")
        peer.send(b"/recovery pick\r")
        peer.terminal(b"Resume with saved reply")
        peer.terminal(b"A saved reply matches the pending request.")
        peer.send(b"\x1b")
        peer.terminal(b"Enter sends")
        turn.load()
        assert turn.tail == boundary and not turn.steps and session_file.read_bytes() == original
        session_file.write_text(json.dumps(changed))
        try:
            peer.send(b"/usage last\r")
            peer.terminal(b"1 unconfirmed")
            peer.send(b"/recovery\r")
            peer.terminal(b"provider reply is unconfirmed.")
            peer.terminal(f"/retry-provider {boundary} authorizes one resend".encode())
        finally:
            session_file.write_bytes(original)
        peer.send(f"/retry-provider {boundary}\r".encode())
        peer.terminal(b"A saved reply matches this request. Use /resume-turn.")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    turn.load()
    assert turn.tail == boundary and not turn.steps and session_file.read_bytes() == original
    assert (workspace / "requests").read_text().splitlines() == ["after archive"]


@pytest.mark.parametrize(("streamed", "scoped"), [
    (True, False), (False, False), (True, True),
], ids=["streamed", "buffered-adapter", "streamed-scoped"])
def test_reopen_an_exact_saved_text_reply_without_sending_again(workspace, streamed, scoped):
    turn = _save_text_reply_for_resume(workspace, streamed, scoped=scoped)
    session_file = workspace / "sessions/owner.json"
    original = session_file.read_bytes()
    if scoped:
        assert json.loads(original)["messages"][-2]["content"] == NEXT_PROMPT
        (workspace / "AGENTS.md").write_text("Guidance for future turns.")
    # A saved reply can be consumed by an entry point whose renderer does not stream.
    result = _complete(workspace, ["run", "--no-tui", "--resume-turn", turn.id])
    assert "Verified conversation continued." in " ".join(result.split())
    assert session_file.read_bytes() == original
    assert (workspace / "requests").read_text().splitlines() == ["after archive"]
    turn.load()
    [recovered] = turn.status()["reconciled_model_steps"]
    assert recovered["step"] == 0 and recovered.get("stream_finish_reason") == ("stop" if streamed else None)
    assert turn.closed


def test_partial_stream_stays_pending_until_authorized_resend(workspace, monkeypatch):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_saved_text_streams", False):
        pytest.skip("requires llmcore stream completion receipts")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    command = _text_only_profile(workspace)
    session_file = workspace / "sessions/owner.json"
    original = session_file.read_bytes()
    (workspace / "stream-quiet-close").touch()
    first = _complete(workspace, command, initial=NEXT_PROMPT)
    assert "provider_outcome_unknown" in first
    assert session_file.read_bytes() == original
    assert (workspace / "requests").read_text().splitlines() == ["after archive"]
    turn = _turn(workspace)
    assert turn.inflight == 0 and turn.provider_retry_eligible and not turn.closed
    (workspace / "stream-quiet-close").unlink()

    resume = ["run", "--resume-turn", turn.id]
    assert "provider_outcome_unknown" in _complete(workspace, resume)
    turn.load()
    _command(["turn", "retry-provider", turn.id, "--at", str(turn.tail)])
    completed = _complete(workspace, [*resume, "--no-tui"])
    assert "Verified conversation continued." in " ".join(completed.split())
    assert (workspace / "requests").read_text().splitlines() == ["after archive", "after archive"]
    saved = json.loads(session_file.read_text())["messages"]
    assert sum(msg["role"] == "user" and msg["content"] == NEXT_PROMPT for msg in saved) == 1
    turn.load()
    assert turn.closed and turn.pending_provider_retry is None
    assert turn.provider_attempt["completion"]["stream"] is True
    assert "tool_stream" not in turn.provider_attempt["completion"]


@pytest.mark.parametrize("native_tools", [False, True], ids=["buffered", "native-tools"])
def test_retry_the_initial_request_with_a_saved_interactive_prefix(workspace, monkeypatch, native_tools):
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession

    if not hasattr(LLMCore, "get_session_input_pin"):
        pytest.skip("requires llmcore session input pins")
    if not hasattr(LLMCore, "can_record_tool_stream"):
        pytest.skip("requires llmcore native tool streaming")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    _seed_conversation(workspace)
    profile = workspace / "fixture.toml"
    if native_tools:
        profile.write_text(profile.read_text() + '\n[wairu.protocol]\nstream_tools=true\n')
    else:
        profile.write_text(profile.read_text() + '\n[wairu.protocol]\ntool_loop="legacy"\nstream_tools=false\n')
    display = [] if native_tools else ["--no-tui"]
    command = ["run", "--engine", "lite", *display, "--record-turns", "--session", "owner"]
    process, marker, output = _start(workspace, command, crash="model", initial=NEXT_PROMPT)
    try:
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)
    turn = _turn(workspace)
    assert turn.provider_retry_eligible and turn.initial_input["session"]["digest"]
    transport_flags = ("stream", "tool_stream")
    assert all((turn.provider_attempt["completion"].get(flag) is True) == native_tools for flag in transport_flags)
    authorization = _command(["turn", "retry-provider", turn.id, "--at", str(turn.tail)])
    assert authorization["step"] == 0
    profile.write_text(profile.read_text().replace(
        "stream_tools=true" if native_tools else 'tool_loop="legacy"\nstream_tools=false',
        "stream_tools=false" if native_tools else 'tool_loop="coding"\nstream_tools=true',
    ))
    display = ["--no-tui"] if native_tools else []
    resume = ["run", *display, "--resume-turn", turn.id]
    if native_tools:
        unavailable = workspace / "native-stream-unavailable"
        unavailable.touch()
        assert "provider_retry_changed" in _complete(workspace, resume)
        assert (workspace / "requests").read_text().splitlines() == ["after archive"]
        unavailable.unlink()
    else:
        original = profile.read_text()
        profile.write_text(original + 'tool_role="off"\n')
        assert "contract_changed" in _complete(workspace, resume)
        assert (workspace / "requests").read_text().splitlines() == ["after archive"]
        profile.write_text(original)
    completed = _complete(workspace, resume)
    assert "Verified conversation continued." in " ".join(completed.split())
    assert (workspace / "requests").read_text().splitlines() == ["after archive"] * 2
    turn.load()
    assert turn.closed and all(
        (turn.provider_attempt["completion"].get(flag) is True) == native_tools for flag in transport_flags
    )
    session = ChatSession.model_validate_json((workspace / "sessions/owner.json").read_text())
    expected = [
        ("user", "Earlier prompt"), ("assistant", ""), ("tool", "Old result"), ("assistant", "Earlier answer"),
    ]
    if getattr(LLMCore, "supports_portable_session_imports", False):
        assert turn.initial_input["send_system"] is True
        expected.append(("system", turn.opened["system_prompt"]))
    expected.extend([("user", NEXT_PROMPT), ("assistant", "Verified conversation continued.")])
    assert [(message.role, message.content) for message in session.messages] == expected
    assert session.messages[1].tool_calls[0]["id"] == session.messages[2].tool_call_id == "prior-read"


@pytest.mark.parametrize("cut", ["model", "shell-before-receipt"])
def test_archive_interrupted_turn_reattaches_without_repeating_operations(workspace, monkeypatch, cut):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    has_prefix = cut == "shell-before-receipt"
    if has_prefix:
        _seed_conversation(workspace)
    profile = ["run", "--engine", "lite", "--no-tui", "--session", "owner"]
    process, marker, output = _start(
        workspace, [*profile, "--record-turns"], crash=cut, initial=True,
    )
    try:
        if has_prefix:
            turn = _eventually(process, output, lambda: _pending(workspace))
            [request] = turn.status()["pending_approvals"]
            decide_interactive_approval(
                turn.journal, str(workspace), turn.id, turn.parent, request["request_id"],
                turn.tail, True,
            )
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)

    turn = _turn(workspace)
    assert turn.opened["history"]["count"] == (4 if has_prefix else 0)
    requests = (workspace / "requests").read_text()
    originals = {file.name: file.read_bytes() for file in (workspace / "sessions").glob("*.json")}
    command = ["turn", "archive", turn.id, "--session", "owner", "--at", str(turn.tail)]
    _command([*command, "--session", "another"], error="different interactive session")
    _command([*command, "--at", str(turn.tail + 1)], error="Stale archive cursor")

    if has_prefix:
        archiver, written, result = _start(workspace, command, crash="fork")
        try:
            _eventually(archiver, result, written.is_set)
            pending = _command(["turn", "show", turn.id])
            assert pending["archive_pending"] and pending["archived"] is None
            _command(command, error="Another coordinator")
            new_files = set((workspace / "sessions").glob("*.json")) - {
                workspace / "sessions" / name for name in originals
            }
            [published] = new_files
        finally:
            _stop(archiver, result)
        assert "Archive pending" in _complete(workspace, [*profile, "--resume-turn", turn.id])

    archive = json.loads(_complete(workspace, command))
    assert json.loads(_complete(workspace, command)) == archive
    status = _command(["turn", "show", turn.id])
    assert status["archived"] == archive and not status["archive_pending"]
    assert status["closed"] is False and status["pending_approvals"] == []
    destination = workspace / "sessions" / (archive["destination_session"] + ".json")
    if has_prefix:
        assert destination == published
        [effect] = archive["unconfirmed"]["effects"]
        assert effect["call_id"] == "run_command" and effect["step"] == 2
        assert (workspace / "checks").read_text() == "file checked\n"
    else:
        assert not destination.exists()
        assert archive["unconfirmed"] == {"model_step": 0, "effects": [], "session_hook": False}
    assert (workspace / "requests").read_text() == requests

    visible = _complete(workspace, [*profile, "--record-turns"], initial=NEXT_PROMPT)
    assert "Verified conversation continued." in visible
    assert "was archived" in _complete(workspace, [*profile, "--resume-turn", turn.id])
    assert (workspace / "requests").read_text() == requests + "after archive\n"
    assert destination.exists()
    assert all((workspace / "sessions" / name).read_bytes() == body for name, body in originals.items())
    if has_prefix:
        assert (workspace / "answer.py").read_text() == "value = 2\n"
        assert (workspace / "checks").read_text() == "file checked\n"
        assert (workspace / "handlers").read_text().splitlines() == [
            "read_file_lines", "patch_file", "run_command",
        ]
