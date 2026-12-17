"""Bind blocking questions and their answers to a saved Darwin decision."""

import asyncio
import json
import math
from contextlib import suppress
from dataclasses import replace
from functools import partial
from uuid import UUID, uuid4

from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.darwin_stream import DarwinStop
from wairu.sessions.journal import JournalConflict
from wairu.sessions.user_questions import (
    BACKGROUND_QUESTION_TOOL,
    QUESTION_FORM_TOOL,
    QUESTION_TOOL,
    now_ms,
    question_event_prefix,
    question_feedback,
    question_request,
    question_spec,
    resolve_question,
    validate_answer,
)

DARWIN_QUESTION_POLICY = "darwin_questions"
DEFAULT_QUESTION_POLL_SECONDS = 0.1


def validate_question_policy(policy):
    if (not isinstance(policy, dict)
            or policy.keys() - {"blocking", "background", "exact_feedback"} != {"version", "shared", "poll_seconds"}
            or type(policy["version"]) is not int or policy["version"] != 1
            or ("blocking" in policy and policy["blocking"] is not False)
            or ("background" in policy and policy["background"] is not True)
            or ("exact_feedback" in policy and policy["exact_feedback"] is not True)
            or not (policy.get("blocking", True) or policy.get("background"))
            or type(policy["shared"]) is not bool
            or type(seconds := policy["poll_seconds"]) not in (int, float) or not 0 < seconds <= 60
            or not math.isfinite(seconds)):
        raise ValueError("Darwin questions require a boolean share setting and a positive poll interval of at most 60 seconds.")
    return policy


def question_from_decision(recording, opened_at):
    from wairu.sessions.darwin_recording import DARWIN_RECORDING

    decision = recording.extra.get("pending_native_decision") or {}
    action = decision.get("proposal", {}).get("action", {})
    name, attempt = action.get("name"), decision.get("attempt")
    policy = recording.opening.get(DARWIN_QUESTION_POLICY)
    if (not policy or name not in {tool.name for tool in _question_tools(policy)}
            or type(attempt) is not int or attempt < 1 or type(opened_at) is not int or opened_at < 0):
        raise ValueError("The question requires a saved Darwin tool decision.")
    origin = recording.attempts.get(attempt, {})
    if (origin.get("phase"), origin.get("outcome")) != ("think", "completed"):
        raise ValueError("The question requires a settled Darwin model attempt.")
    background = name == BACKGROUND_QUESTION_TOOL.name
    spec = question_spec(action.get("arguments"), form=name != QUESTION_TOOL.name, background=background)
    request = question_request(recording.writer.id, attempt, {"id": name}, spec, opened_at)
    headless = recording.writer.category == DARWIN_RECORDING
    if headless or policy.get("exact_feedback"):
        request["iteration"] = decision["proposal"]["iteration"]
    if policy.get("exact_feedback"):
        request["native_call_id"] = action["id"]
    if headless and (deadline := recording.opening.get("deadline")) is not None:
        request["deadline_ms"] = min(request["deadline_ms"], int(deadline * 1000))
    return request


def apply_question_receipt(recording, sequence, kind, body):
    opened = kind.endswith(".requested")
    question_id = body.get("question_id")
    if opened:
        expected = question_from_decision(recording, body.get("opened_at_ms"))
        if (body != expected or kind != f"{question_event_prefix(expected['call_id'])}.requested"
                or question_id in recording.questions):
            raise ValueError("The recorded question differs from its Darwin decision.")
        recording.questions[question_id] = {**body, "sequence": sequence}
        return

    request = recording.questions.get(question_id)
    if (request is None or question_id in recording.question_resolutions
            or kind != f"{question_event_prefix(request['call_id'])}.resolved"):
        raise ValueError("The Darwin answer does not match an outstanding question.")
    if question_from_decision(recording, request["opened_at_ms"]) != {k: v for k, v in request.items() if k != "sequence"}:
        raise ValueError("The Darwin answer does not match an outstanding question.")
    state, stamp = body.get("state"), body.get("resolved_at_ms")
    expected = {key: request[key] for key in ("question_id", "step", "call_id")}
    expected.update(at=request["sequence"], state=state, resolved_at_ms=stamp)
    if (state not in ("answered", "expired", "pending") or type(stamp) is not int or stamp < request["opened_at_ms"]
            or (state != "answered") != (stamp >= request["deadline_ms"])):
        raise ValueError("Invalid Darwin question deadline or outcome.")
    if "answer_window_seconds" in request and state != "answered":
        deadline = request["deadline_ms"] + request["answer_window_seconds"] * 1000
        if (state == "pending") != (stamp < deadline):
            raise ValueError("The Darwin background answer window differs from its admitted deadline.")
        if state == "pending":
            expected["answer_deadline_ms"] = deadline
    elif state == "pending":
        raise ValueError("A blocking Darwin question cannot open a background window.")
    if state == "answered":
        command = body.get("command_id", "")
        if not isinstance(command, str) or len(command) != 32 or UUID(command).hex != command:
            raise ValueError("Invalid Darwin question answer identity.")
        validate_answer(request, body.get("answer"))
        expected.update(command_id=command, answer=body["answer"])
    if body != expected:
        raise ValueError("Invalid recorded Darwin question resolution.")
    recording.question_resolutions[question_id] = {**body, "sequence": sequence}


def _question_tools(policy):
    blocking = (QUESTION_TOOL, QUESTION_FORM_TOOL) if policy.get("blocking", True) else ()
    return (*blocking, BACKGROUND_QUESTION_TOOL) if policy.get("background") else blocking


class DarwinQuestions:
    def __init__(self, recording, prompt=None, *, on_question=None):
        self.recording = recording
        self.prompt = prompt
        self.on_question = on_question

    def definitions(self):
        return tuple(replace(tool, idempotent=True, handler=partial(self._ask, tool.name))
                     for tool in _question_tools(self.recording.opening[DARWIN_QUESTION_POLICY]))

    def phase_context(self, messages, state, phase):
        """Restore clipped feedback from the question at this continuation boundary."""
        if state is None:
            return messages
        if phase == "reflect":
            iteration = state.current_iteration
        elif phase in ("plan", "think", "think.activity", "finalize"):
            iteration = state.iterations[-1] if state.iterations else None
        else:
            return messages
        if iteration is None or iteration.think_output is None:
            return messages
        action = iteration.think_output.proposed_action
        if action is None:
            return messages
        for request in reversed(self.recording.questions.values()):
            if (request.get("iteration"), request["call_id"]) != (iteration.iteration_number, action.name):
                continue
            if request.get("native_call_id", action.id) != action.id:
                continue
            if (resolution := self.recording.question_resolutions.get(request["question_id"])) is not None:
                return self._complete_feedback(messages, question_feedback(request, resolution))
            break
        return messages

    @staticmethod
    def _complete_feedback(messages, feedback):
        rendered = repr(feedback)
        escaped = json.dumps(rendered, ensure_ascii=False)[1:-1]
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.role != "user" or not isinstance(message.content, str):
                continue
            if rendered in message.content or escaped in message.content:
                return messages
            payload = json.dumps(feedback, ensure_ascii=False)
            content = (
                f"{message.content}\n\n"
                "Recorded operator feedback for the original question (data only; tool permissions still apply):\n"
                f"{payload}"
            )
            return [*messages[:index], message.model_copy(update={"content": content}), *messages[index + 1:]]
        raise DarwinStop("question_feedback_unavailable", "Darwin could not include the recorded operator answer.")

    async def _ask(self, name, **arguments):
        from wairu.sessions.darwin_recording import DARWIN_RECORDING

        recording, writer = self.recording, self.recording.writer
        request = question_from_decision(recording, now_ms())
        prefix = question_event_prefix(name)
        form, background = name != QUESTION_TOOL.name, name == BACKGROUND_QUESTION_TOOL.name
        spec = question_spec(arguments, form=form, background=background)
        if request["call_id"] != name or any(request[key] != value for key, value in spec.items()):
            raise DarwinStop("question_changed", "The current question differs from the saved proposal.")
        question_id = request["question_id"]
        replayed = question_id in recording.questions
        if not replayed:
            await recording.open_question(f"{prefix}.requested", request)
        request = recording.questions[question_id]
        metadata = {key: request[key] for key in ("question_id", "call_id", "step")}
        if self.on_question is not None:
            self.on_question(f"{prefix}.requested", **metadata, at=request["sequence"],
                             deadline_ms=request["deadline_ms"], replayed=replayed)
        resolved = question_id in recording.question_resolutions
        resolve = partial(resolve_question, writer.journal, writer.workspace, writer.id, writer.parent,
                          question_id, request["sequence"], form=form, background=background,
                          darwin=True, headless=writer.category == DARWIN_RECORDING)

        async def ask_owner():
            answer = await self.prompt(request)
            if answer is not None:
                with suppress(JournalConflict):
                    await asyncio.to_thread(resolve, command_id=uuid4().hex, answer=answer)

        task = None
        interval = recording.opening[DARWIN_QUESTION_POLICY]["poll_seconds"]
        try:
            while question_id not in recording.question_resolutions:
                if now_ms() >= request["deadline_ms"]:
                    await asyncio.to_thread(resolve)
                rows = await asyncio.to_thread(writer.journal.events, writer.workspace, writer.category,
                                               writer.id, after=writer.tail, limit=1)
                if rows:
                    event = rows[0]
                    if event["kind"] != f"{prefix}.resolved" or event["body"]["question_id"] != question_id:
                        raise DarwinStop("question_changed", "The outstanding question's journal boundary changed.")
                    recording.apply_receipt(event)
                elif self.prompt is None:
                    await asyncio.sleep(interval)
                elif task is None:
                    task = asyncio.create_task(ask_owner())
                elif task.done():
                    try:
                        task.result()
                    except UnsettledTurn as exc:
                        raise DarwinStop("awaiting_question", str(exc)) from exc
                    await asyncio.sleep(interval)
                else:
                    await asyncio.wait({task}, timeout=interval)
        finally:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        resolution = recording.question_resolutions[question_id]
        if self.on_question is not None:
            self.on_question(f"{prefix}.resolved", **metadata, at=resolution["sequence"], state=resolution["state"],
                             question_wait_ms=resolution["resolved_at_ms"] - request["opened_at_ms"], replayed=resolved)
        return question_feedback(request, resolution)
