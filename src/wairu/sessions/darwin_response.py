"""Admit, validate and recover a structured Darwin answer."""

import json
from dataclasses import dataclass

from wairu.sessions.journal import contract_digest
from wairu.sessions.response_schema import OUTPUT_LIMIT_REASON, AnswerCheck, ResponseSchema

DARWIN_RESPONSE_VERSION = 2
INTERACTIVE_DARWIN_RESPONSE_VERSION = 5


def reply_choice(reply: dict) -> dict:
    choices = reply.get("choices") or []
    return choices[0] if choices and isinstance(choices[0], dict) else {}


def repair_wire(request):
    from llmcore.models import Message

    return {
        **request["provider_options"],
        "context": [Message(**row) for row in request["messages"]],
        "stream": False,
        **({"response_format": request["response_format"]} if "response_format" in request else {}),
    }


@dataclass(frozen=True)
class DarwinResponse:
    schema: ResponseSchema
    instruction: str
    repair_instruction: str
    native: bool

    @classmethod
    def render(cls, schema, runtime, *, native):
        from wairu.sessions.headless_prompt import REPAIR_SPELL, SCHEMA_SPELL

        return cls(schema, runtime.render(SCHEMA_SPELL, schema=schema.text), runtime.render(REPAIR_SPELL), native)

    @classmethod
    def from_record(cls, record):
        if (not isinstance(record, dict) or record.keys() != {"schema", "instruction", "repair_instruction", "native"}
                or any(not isinstance(record[key], str) or not record[key].strip()
                       for key in ("instruction", "repair_instruction")) or type(record["native"]) is not bool):
            raise ValueError("Invalid recorded Darwin response contract.")
        return cls(ResponseSchema.from_record(record["schema"]), record["instruction"], record["repair_instruction"],
                   record["native"])

    @property
    def record(self):
        return {"schema": self.schema.record, "instruction": self.instruction,
                "repair_instruction": self.repair_instruction, "native": self.native}

    async def check(self, text, *, truncated, moderation):
        if moderation is not None and text and not (await moderation.check(text, context="output")).allowed:
            return AnswerCheck("moderation_blocked")
        return AnswerCheck(OUTPUT_LIMIT_REASON) if truncated else self.schema.check(text)

    def _result(self, check, *, repaired):
        outcome = self.schema.result(check, repaired=repaired)
        if check.reason == OUTPUT_LIMIT_REASON:
            outcome["output_truncated"] = True
        return outcome

    def check_outcome(self, outcome):
        """Validate the outcome when reopening a journal, including JSON null."""
        validation = outcome.get("response_validation") if isinstance(outcome, dict) else None
        if (not isinstance(validation, dict) or not isinstance(text := outcome.get("response"), str)
                or type(repaired := validation.get("repair_attempts")) is not int or repaired not in (0, 1)):
            raise ValueError("Invalid recorded Darwin response validation.")
        reason = validation.get("reason")
        if isinstance(reason, str) and reason in {"invalid_json", "schema_mismatch", "schema_evaluation_failed", "response_too_large",
                      "unexpected_tool_call", "moderation_blocked", OUTPUT_LIMIT_REASON}:
            check = AnswerCheck(reason)
        else:
            check = self.schema.check(text)
            if check.reason is not None:
                raise ValueError("Invalid recorded Darwin structured answer.")
        expected = self._result(check, repaired=bool(repaired))
        if contract_digest(outcome) != contract_digest(expected):
            raise ValueError("Recorded Darwin answer differs from its schema outcome.")

    def repair(self, provider, model, state, snapshot, reason, options, verifier):
        """Carry the admitted goal and bounded observations into one tool-free request."""
        supports = getattr(provider, "supports_chat_response_schema", None)
        response_format = self.schema.native_repair_format() if self.native and callable(supports) and supports(model) else None
        observations = json.dumps([
            {"tool": (row.get("action") or {}).get("name"), "result": result["content"],
             "is_error": result["is_error"], "truncated": result["truncated"]}
            for row in snapshot["iterations"] if (result := row.get("tool_result")) is not None
        ], ensure_ascii=False)
        content = f"Task:\n{state.goal}\n\nCompleted work observations:\n{observations}"
        if verifier is not None:
            content += "\n\nWairu's settled required check:\n" + json.dumps(verifier, ensure_ascii=False)
        content += f"\n\nPrevious answer:\n{snapshot['final_answer'] or ''}"
        if reason == OUTPUT_LIMIT_REASON:
            from wairu.sessions.response_schema import OUTPUT_LIMIT_REPAIR_GUIDANCE

            content += f"\n\n{OUTPUT_LIMIT_REPAIR_GUIDANCE}"
        request = {"reason": reason, "provider_options": options, "messages": [
            {"role": "system", "content": state.context},
            {"role": "user", "content": f"{content}\n\n{self.repair_instruction}"},
        ], **({"response_format": response_format} if response_format is not None else {})}
        return {**request, "sha256": contract_digest(request)}

    def check_repair(self, request):
        if (not isinstance(request, dict)
                or request.keys() - {"response_format"} != {"reason", "messages", "sha256", "provider_options"}
                or not isinstance(request["reason"], str) or not isinstance(messages := request["messages"], list)
                or not isinstance(options := request["provider_options"], dict)
                or options.keys() - {"effort", "reasoning_effort", "thinking"}
                or len(messages) != 2 or any(not isinstance(row, dict) or row.keys() != {"role", "content"}
                    or row["role"] != role or not isinstance(row["content"], str)
                    for row, role in zip(messages, ("system", "user")))
                or ("response_format" in request and (not self.native or self.schema.native_repair_format() is None
                    or request["response_format"] != self.schema.native_repair_format()))
                or contract_digest({key: val for key, val in request.items() if key != "sha256"}) != request["sha256"]):
            raise ValueError("Invalid saved Darwin response correction.")

    async def check_repair_reply(self, reply, *, moderation, extract_content=None):
        choice = reply_choice(reply)
        message = choice.get("message") or {}
        if message.get("tool_calls") or choice.get("finish_reason") == "tool_calls":
            check = AnswerCheck("unexpected_tool_call")
        else:
            text = extract_content(reply) if extract_content is not None else message.get("content")
            check = await self.check(text or "", truncated=choice.get("finish_reason") == "length", moderation=moderation)
        return {"structured_outcome": self._result(check, repaired=True)}

    async def settle(
        self, state, *, provider, model, llmcore, recording, usage, moderation,
        snapshot_limits, effort, listed_effort, on_repair, verifier,
    ):
        from wairu.repl.route_picker import provider_effort_options
        from wairu.sessions.darwin_stream import repair_darwin_answer

        saved = recording.extra if recording is not None else {}
        request = saved.get("response_repair")
        check = (AnswerCheck(request["reason"]) if request else
                 await self.check(state.final_answer, truncated=usage.answer_truncated, moderation=moderation))
        replay = usage.parent_spend is not None and usage.parent_spend.pending_replay
        if check.reason is None or check.reason == "moderation_blocked" or (not replay and not usage.has_model_capacity()):
            repaired = recording is not None and any(row.get("phase") == "response_repair" for row in recording.attempts.values())
            outcome = self._result(check, repaired=repaired)
            if recording is not None:
                await recording.checkpoint(session_id=state.session_id, extra={"structured_outcome": outcome})
            return outcome

        adapter = llmcore.get_provider(provider)
        if request is None:
            options = provider_effort_options(adapter, model, effort, listed_effort=listed_effort) if effort is not None else {}
            request = self.repair(adapter, model, state, state.to_resume_snapshot(**snapshot_limits),
                                  check.reason, options, verifier)
            if recording is not None:
                await recording.checkpoint(session_id=state.session_id, extra={"response_repair": request})
        if on_repair is not None:
            on_repair(reason=request["reason"], **({"format": "json_schema"} if "response_format" in request else {}))

        outcome = None

        async def check_reply(reply):
            nonlocal outcome
            checkpoint = await self.check_repair_reply(reply, moderation=moderation,
                                                       extract_content=adapter.extract_response_content)
            outcome = checkpoint["structured_outcome"]
            return checkpoint

        # The metered adapter writes the result with the provider settlement.
        reply = await repair_darwin_answer(adapter, provider, model, usage, request, check_reply)
        if recording is None:
            await check_reply(reply)
        return outcome


async def recover_unpublished_darwin_response(recording, *, moderation, allow_paused=False):
    """Apply the original schema to the completed local answer or retained correction."""
    from wairu.sessions.darwin_parent_spending import PARENT_SPEND, recover_retained_parent_repair

    contract = recording.response_contract
    snapshot = recording.final_response_snapshot()
    saved = recording.extra
    if (contract is None or snapshot is None or moderation is not None or saved.get("structured_outcome")
            or recording.pending_question or (recording.paused and not allow_paused)):
        return None
    if request := saved.get("response_repair"):
        if PARENT_SPEND in recording.opening:
            async def check(reply):
                return await contract.check_repair_reply(reply, moderation=None)

            await recover_retained_parent_repair(recording, repair_wire(request), check)
    elif len(recording.parent_attempts) == recording.parent_phase_anchor:
        check = await contract.check(snapshot["final_answer"], truncated=saved.get("answer_truncated", False), moderation=None)
        if check.reason is None:
            await recording.checkpoint(session_id=recording.session_id, extra={
                "structured_outcome": contract._result(check, repaired=False),
            })
    return recording.recover_completion()
