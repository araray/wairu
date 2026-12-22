"""Pin completed parent messages once, then fork isolated read-only worker histories."""

from __future__ import annotations

import inspect
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from wairu.sessions.darwin_dialogue import dialogue_metadata, validate_dialogue
from wairu.sessions.journal import contract_digest
from wairu.sessions.resilience import ErrorClass, classify


class WorkerTranscriptUnavailable(ValueError):
    """The session store failed before it could confirm a worker transcript."""


def _transcript_storage_error(exc, message):
    cause = exc.__cause__ or exc.__context__
    if classify(exc) is ErrorClass.TRANSIENT or isinstance(cause, (OSError, sqlite3.OperationalError)):
        return WorkerTranscriptUnavailable(message)
    return ValueError(message)


def conversation(session: Any) -> list[Any]:
    return sorted((m for m in session.messages if m.role != "system"), key=lambda m: m.timestamp)


def content_digest(messages: list[Any]) -> str:
    # A fork gets fresh message IDs. The context builder lazily caches per-message token counts.
    return contract_digest(
        {
            "messages": [
                m.model_dump(mode="json", exclude={"id", "session_id", "tokens"}) for m in messages
            ]
        }
    )


def validate_fork_dialogue(dialogue: dict) -> None:
    if (not isinstance(dialogue, dict) or dialogue.keys() != {"text", "receipt"}
            or not isinstance(dialogue["text"], str) or not dialogue["text"].strip()):
        raise ValueError("The inherited parent dialogue is invalid")
    receipt = dialogue["receipt"]
    validate_dialogue(receipt, dialogue["text"])
    if (not isinstance(receipt, dict) or receipt["offset"] != 0
            or not isinstance(sources := receipt.get("sources"), list) or not sources
            or any(not isinstance(item, dict) or item.get("engine") != "darwin" for item in sources)):
        raise ValueError("The inherited dialogue must contain the parent's admitted Darwin exchanges")


def parent_fork_dialogue(opened: dict) -> dict | None:
    if "swarm_fork_dialogue" not in opened:
        return None
    if opened["swarm_fork_dialogue"] is not True or not opened.get("swarm_scope", {}).get("allow_fork"):
        raise ValueError("Parent dialogue requires a recorded Swarm fork grant")
    dialogue = {"text": opened.get("options", {}).get("request_guidance"), "receipt": opened.get("prior_dialogue")}
    validate_fork_dialogue(dialogue)
    return dialogue


def public_fork_history(history: dict) -> dict:
    summary = {key: value for key, value in history.items() if key != "dialogue"}
    if "dialogue" in history:
        dialogue = history["dialogue"]
        validate_fork_dialogue(dialogue)
        summary["dialogue"] = dialogue_metadata(dialogue["receipt"])
    return summary


@dataclass(frozen=True)
class ParentHistory:
    session: str
    message_ids: tuple[str, ...]
    digest: str
    provider: str
    model: str

    @classmethod
    async def capture(
        cls, client: Any, parent: str, provider: str | None, model: str | None
    ) -> ParentHistory:
        from llmcore.context.messages import sanitize_tool_message_pairs
        from llmcore.exceptions import SessionNotFoundError

        if "system_message" not in inspect.signature(client.fork_session).parameters:
            raise ValueError("This llmcore build lacks fork_session(system_message=...)")
        try:
            saved = await client.get_session(parent)
        except SessionNotFoundError:
            messages = []
        else:
            messages = conversation(saved)
        if messages and (
            messages[-1].role != "assistant"
            or messages[-1].tool_calls
            or not (messages[-1].content or "").strip()
            or sanitize_tool_message_pairs(messages) != messages
        ):
            raise ValueError(
                "Parent history ends with an incomplete turn or unpaired tool messages"
            )
        backend = client.get_provider(provider)
        return cls(
            parent,
            tuple(m.id for m in messages),
            content_digest(messages),
            backend.get_name(),
            model or backend.default_model,
        )

    async def freeze(self, client: Any, batch: str) -> dict[str, Any]:
        snapshot_id = await client.fork_session(
            self.session,
            message_ids=list(self.message_ids),
            new_name=f"swarm-{batch}-history",
            include_context_items=False,
            system_message="",
        )
        snapshot = await client.get_session(snapshot_id)
        if content_digest(conversation(snapshot)) != self.digest or snapshot.context_items:
            await client.delete_session(snapshot_id)
            raise ValueError("The settled parent prefix changed before swarm admission")
        return {
            "session_id": snapshot_id,
            "digest": self.digest,
            "messages": len(self.message_ids),
            "provider": self.provider,
            "model": self.model,
        }


async def fork_worker(client: Any, history: dict[str, Any], name: str, instruction: str, *, destination=None) -> str:
    """Verify the copied bytes before a child can make its first provider request."""
    child_id = await client.fork_session(
        history["session_id"],
        new_name=name,
        system_message=instruction,
        include_context_items=False,
        **({"destination_id": destination} if destination is not None else {}),
    )
    saved = await client.get_session(child_id)
    systems = [m.content for m in saved.messages if m.role == "system"]
    messages = conversation(saved)
    if (
        systems != [instruction]
        or saved.context_items
        or len(messages) != history["messages"]
        or content_digest(messages) != history["digest"]
    ):
        await client.delete_session(child_id)
        raise ValueError("Forked worker history differs from the admitted snapshot")
    return child_id


async def _review_session(client: Any, session_id: str):
    from llmcore.exceptions import LLMCoreError

    fetch = getattr(client, "get_session", None)
    if not callable(fetch):
        raise ValueError("Worker conversation storage is unavailable")
    try:
        return await fetch(session_id)
    except LLMCoreError as exc:
        raise _transcript_storage_error(exc, "Saved worker conversation is unavailable") from exc


def _message_input(message, expected):
    saved = message.model_dump(mode="json")
    fields = {key: saved[key] for key in expected}
    fields["timestamp"] = message.timestamp.isoformat()
    if any(saved.get(key) and key not in expected for key in ("metadata", "tool_calls", "tool_call_id")):
        raise ValueError("Worker transcript contains unexpected message metadata")
    return fields


async def publish_worker_transcript(client, ident, source, metadata, rows):
    """Import a host-owned projection once and verify it on reopen."""
    from llmcore.exceptions import LLMCoreError, SessionNotFoundError

    try:
        try:
            session = await client.get_session(ident)
        except SessionNotFoundError:
            try:
                await client.import_session({"messages": rows}, format="dict", destination_id=ident,
                                            destination_metadata=metadata, new_name=source)
            except ValueError:
                # A concurrent publisher can win the reserved destination.
                pass
            session = await client.get_session(ident)
    except LLMCoreError as exc:
        raise _transcript_storage_error(exc, "The recorded worker transcript is unavailable") from exc
    if (session.metadata != metadata or session.context_items or len(session.messages) != len(rows)
            or any(_message_input(saved, expected) != expected
                   for saved, expected in zip(session.messages, rows, strict=True))):
        raise ValueError("The saved worker transcript differs from the settled journal")
    return session


def _worker_instruction(session: Any) -> str:
    systems = [m.content for m in session.messages if m.role == "system"]
    if len(systems) != 1 or not isinstance(systems[0], str) or not systems[0].strip():
        raise ValueError("Saved review must have one worker instruction")
    return systems[0]


async def review_transcript(client: Any, result: dict, *, output_pin: dict | None = None, verified_session=None) -> dict:
    """Identify a closed worker prefix by its actual messages and its terminal receipt."""
    from llmcore.context.messages import sanitize_tool_message_pairs

    from wairu.sessions.signals import (
        GOAL_COMPLETE,
        WORKER_ESCALATED,
        strip_worker_control_tokens,
        token_regex,
        worker_completion,
        worker_escalation,
    )
    from wairu.sessions.swarm_required_paths import MISSING_REQUIRED_PATH_EDITS
    from wairu.sessions.swarm_worktrees import MISSING_REQUIRED_EDIT
    from wairu.sessions.tool_outcomes import TOOL_STALL_CONTINUATIONS, stalled_tool_response

    session_id = result.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("Worker receipt has no saved conversation")
    session = verified_session if verified_session is not None else await _review_session(client, session_id)
    instruction = _worker_instruction(session)
    messages = conversation(session)
    if (
        not messages
        or messages[-1].role != "assistant"
        or messages[-1].tool_calls
        or sanitize_tool_message_pairs(messages) != messages
        or session.context_items
    ):
        raise ValueError("Worker conversation has an incomplete turn or unstaged context")
    final = messages[-1]
    text = (final.content or "").strip()
    stall = result.get("error")
    saved = result.get("transcript")
    missing_edit = stall in MISSING_REQUIRED_EDIT or stall == MISSING_REQUIRED_PATH_EDITS
    failed_delivery = result.get("failed_draft") or result.get("incomplete_draft") or missing_edit
    cutoff = result.get("output_truncated") is True
    tool_stop = isinstance(stall, str) and stall in TOOL_STALL_CONTINUATIONS
    escalation = stall == WORKER_ESCALATED and output_pin is not None
    if escalation and worker_escalation(text) is None:
        raise ValueError("The recorded worker reply has no escalation")
    if not result["ok"] and (cutoff or tool_stop or missing_edit or escalation):
        if output_pin is not None:
            from llmcore.sessions.input_pin import SessionInputPin

            if asdict(SessionInputPin.from_session(session_id, session)) != output_pin:
                if escalation:
                    raise ValueError("The recorded worker conversation changed after its escalation")
                boundary = "output cutoff" if cutoff else "tool stop" if tool_stop else "required edit check"
                raise ValueError(f"The recorded worker conversation changed after its {boundary}")
        elif not saved:
            raise ValueError("The worker result has no verified saved conversation")
    if not result["ok"] and (cutoff or tool_stop):
        text = strip_worker_control_tokens(text) if cutoff else stalled_tool_response(stall, text)
    elif not text:
        raise ValueError("The saved worker answer is empty")
    elif result["ok"] or ((missing_edit or (saved and failed_delivery)) and text != result.get("summary")):
        # A host delivery check can reject the model's completion while retaining its transcript.
        completed = worker_completion(text)
        text = completed if completed == result.get("summary") else token_regex(GOAL_COMPLETE).sub("", text).strip()
    if text != result.get("summary", ""):
        raise ValueError("Saved worker answer differs from its terminal receipt")
    service = result.get("last_service") or {}
    metadata = final.metadata or {}
    if (
        not service.get("configured_instance")
        or any(metadata.get(key) != service.get(key) for key in ("provider", "model"))
        or (
            "configured_instance" in metadata
            and metadata["configured_instance"] != service["configured_instance"]
        )
    ):
        raise ValueError("Worker conversation lacks matching evidence for its serving instance")
    prefix = {
        "session_id": session_id,
        "digest": content_digest(messages),
        "messages": len(messages),
        "instruction_digest": contract_digest({"system": instruction}),
    }
    if saved and any(prefix.get(key) != value for key, value in saved.items()):
        raise ValueError("Source worker conversation changed after its terminal receipt")
    return prefix


async def read_review_prefix(client: Any, history: dict) -> tuple[str, list[Any]]:
    saved = await _review_session(client, history["session_id"])
    instruction = _worker_instruction(saved)
    if "instruction_digest" in history and history["instruction_digest"] != contract_digest(
        {"system": instruction}
    ):
        raise ValueError("Saved worker instruction differs from the admitted role")
    prefix = conversation(saved)
    if (
        saved.context_items
        or len(prefix) != history["messages"]
        or content_digest(prefix) != history["digest"]
    ):
        raise ValueError("Saved worker conversation differs from the admitted prefix")
    return instruction, prefix


async def verify_review_prefix(client: Any, history: dict) -> str:
    instruction, _ = await read_review_prefix(client, history)
    return instruction
