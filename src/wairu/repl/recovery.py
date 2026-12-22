"""Review and recover the local terminal's pending recorded turn."""

from __future__ import annotations

import asyncio
import re
import shlex
import sqlite3
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from uuid import UUID

from wairu.sessions.coding_archive import (
    archive_turn,
    describe_archive,
    inspect_archive,
    read_bound_saved_completion,
    session_store_client,
)
from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
from wairu.sessions.darwin_terminal_verifier import terminal_verifier_pending
from wairu.sessions.handoff_images import validate_draft_images
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.provider_replay import parse_retry_read_timeout
from wairu.sessions.session_history import SessionSelection
from wairu.sessions.turn_recovery import (
    authorize_retry_read_timeout,
    format_turn_recovery,
    observation_kind,
    read_turn_recovery_with_reply,
    recovery_credential_target,
    recovery_resume_label,
    resend_cursor,
    retry_timeout_cursor,
)
from wairu.sessions.turn_usage import read_pending_model_usage

DARWIN_RECOVERY_CONFIRMATIONS = {
    "resend": "The earlier request may have incurred charges. This sends one replacement request.",
    "abandon": "Abandon this turn and retain its existing effects and charges.",
    "skip_hook": "Keep the saved tool result and skip its post-tool hook.",
}


@dataclass(frozen=True)
class RecoveryReview:
    workspace: str
    turn_id: str
    cursor: int


@dataclass(frozen=True)
class DarwinRecovery:
    review: RecoveryReview
    details: str
    actions: tuple[tuple[str, str], ...]
    shell_effect: str | None = None


@dataclass(frozen=True)
class ArchivedDraft:
    prompt: str
    images: tuple[dict[str, str], ...] = field(repr=False)


def _pending(workspace: str, parent: str) -> CodingReceipts | None:
    journal = default_journal()
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if turn_id := pending_interactive_in(db, workspace, parent):
                turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
                turn.load_in(db)
                return turn
    except (FileNotFoundError, UninitializedJournal):
        pass
    return None


async def pending_conversation_answer(workspace: str, parent: str, config_path: Path | None) -> CodingReceipts | None:
    """Select a saved final answer before resolving the terminal's startup route."""
    try:
        turn = await asyncio.to_thread(_pending, workspace, parent)
        if (turn is None or await asyncio.to_thread(turn.claimed)
                or not await _has_startup_answer(turn, config_path, check_published=True)):
            return None
    except (OSError, ValueError, sqlite3.Error):
        return None
    turn.saved_answer_only = True
    return turn


def _managed_draft_is_final(turn: CodingReceipts, key: str) -> bool | None:
    """Classify an unpublished draft, or return None when the ledger has none."""
    from wairu.sessions.spending import BudgetLedger

    draft = BudgetLedger(turn.journal, turn.workspace).read_openrouter_native_completion(
        turn.budget_id, turn.budget_owner, key,
    )
    if draft is None:
        return None
    pending, _, charge = draft
    return charge is not None and pending.get("finish_reason") == "stop"


async def _has_startup_answer(turn: CodingReceipts, config_path: Path | None, *, check_published: bool) -> bool:
    from wairu.sessions.recorded_answer import (
        has_recoverable_answer_draft, recorded_answer_attempt, saved_terminal_answer,
    )

    if (attempt := recorded_answer_attempt(turn)) is None:
        return False
    if turn.managed_budget_route is None:
        return await asyncio.to_thread(has_recoverable_answer_draft, turn)
    completion = attempt["completion"]
    final = await asyncio.to_thread(_managed_draft_is_final, turn, completion["key"])
    if final is not None or not check_published:
        return bool(final)

    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError

    if not (getattr(LLMCore, "supports_optional_default_provider", False)
            and getattr(LLMCore, "supports_scoped_provider_startup", False)):
        return False
    try:
        async with session_store_client(config_path, route=turn.opened.get("llmcore_bootstrap")) as store:
            reply = await read_bound_saved_completion(store, completion, turn.opened["llmcore_session_id"])
    except LLMCoreError:
        return False
    return saved_terminal_answer(turn, reply) is not None


def _archive_draft(turn: CodingReceipts) -> ArchivedDraft | None:
    """Return an owner prompt that can be submitted afresh without repeating tool work."""
    opened = turn.opened
    options = opened.get("options", {})
    prompt = opened.get("display_prompt")
    if (not turn.interactive or opened.get("parent_session") != turn.parent
            or turn.closed or turn.cancelled or turn.steps or turn.effects or turn.results
            or turn.session_hook or any(turn.steering_steps.values())
            or any(opened.get(field) for field in ("submission_id", "background_reply", "goal_round"))
            or opened.get("plan_policy") or options.get("attachment_references")
            or not isinstance(prompt, str) or not prompt.strip() or prompt.lstrip().startswith("/")):
        return None
    images = options.get("attachments", [])
    if not isinstance(images, list) or bool(images) != bool(options.get("require_attachments")):
        return None
    if any(not isinstance(image, dict) or set(image) != {"data", "media_type"} for image in images):
        return None
    try:
        validate_draft_images(images)
    except ValueError:
        return None
    return ArchivedDraft(prompt, tuple(images))


def _review_archive(turn: CodingReceipts | None, *, prompt_required=False):
    draft = _archive_draft(turn) if prompt_required and turn is not None else None
    if prompt_required and draft is None:
        raise ValueError("This turn has no restorable first prompt. Use /recovery to inspect its recorded work.")
    if turn is None or (review := inspect_archive(turn)) is None:
        return "No pending recorded turn to archive in this conversation.", None, None
    detail = f"Turn {turn.id} · review through #{review['reviewed_at']}\n{describe_archive(review)}"
    if turn.claimed():
        return detail + "\nAnother coordinator owns this turn.", None, None
    return detail, RecoveryReview(turn.workspace, turn.id, review["reviewed_at"]), draft


async def pending_terminal_answer(session):
    """Find a saved terminal reply when reopening a conversation on its existing route."""
    client = session._llmcore
    try:
        turn = await asyncio.to_thread(_pending, str(Path.cwd().resolve()), session.session_id)
        if (turn is None or turn.opened["llmcore_session_id"] != session.llmcore_session_id
                or turn.cancelled or turn.archive_request or turn.context_retry_stop
                or turn.session_hook == "session_hook.started" or await asyncio.to_thread(turn.claimed)):
            return None
        if attempt := turn.recoverable_provider_attempt:
            reply = (
                await read_bound_saved_completion(client, attempt["completion"], session.llmcore_session_id)
                if client is not None else None
            )
            if reply is not None:
                if reply.assistant.tool_calls:
                    return None
            elif not await _has_startup_answer(turn, session.config_path, check_published=client is None):
                return None
        elif turn.inflight is not None or not turn.steps or turn.steps[max(turn.steps)]["calls"]:
            return None
        elif client is None and not turn.budget_id:
            return None
    except (OSError, ValueError, sqlite3.Error):
        return None
    turn.saved_answer_only = True
    return turn


async def missing_terminal_answer_credential(session, *, turn=None):
    """Identify a missing key when every serving route for the retained reply needs one."""
    from wairu.credentials import missing_provider_credential
    from wairu.sessions.recorded_answer import recorded_answer_attempt

    if turn is None:
        turn = session._resume_coding_turn
    if turn is None and session._requested_session and session._record_coding_turns:
        turn = await asyncio.to_thread(_pending, str(Path.cwd().resolve()), session.session_id)
    if not turn or not turn.budget_id or not recorded_answer_attempt(turn):
        return None
    route = turn.opened.get("budget_route", {}).get("instance")
    instances = [offer["instance"] for offer in turn.pool.offers] if turn.pool else [route]

    def missing():
        requirements = [missing_provider_credential(session, name) for name in instances if name]
        return requirements[0] if requirements and all(requirements) else None

    return await asyncio.to_thread(missing)


def _checked_review(review: RecoveryReview | None, args: str, command: str, review_command: str) -> RecoveryReview:
    cursor = args.strip()
    if not re.fullmatch(r"[1-9][0-9]{0,18}", cursor) or int(cursor) > 2**63 - 1:
        raise ValueError(f"Use /{command} CURSOR from /{review_command}.")
    if review is None or review.cursor != int(cursor) or review.workspace != str(Path.cwd().resolve()):
        raise ValueError(f"Use /{review_command} to inspect the exact cursor first.")
    return review


def _observation_handlers(kind):
    if kind == "shell":
        from wairu.sessions.shell_recovery import read_shell_observation, record_shell_observation

        return read_shell_observation, record_shell_observation
    from wairu.sessions.mcp_recovery import read_mcp_observation, record_mcp_observation

    return read_mcp_observation, record_mcp_observation


class TurnRecovery:
    """Hold only the workspace, turn ID and cursor shown by each review."""

    def __init__(self, session):
        self._session = session
        self._resend: RecoveryReview | None = None
        self._archive: RecoveryReview | None = None

    async def _pending(self, observed=None):
        workspace = str(Path.cwd().resolve())
        turn = await asyncio.to_thread(_pending, workspace, self._session.session_id)
        if observed is not None and (turn is None or observed != RecoveryReview(workspace, turn.id, turn.tail)):
            raise ValueError("Turn changed. Refresh recovery before continuing.")
        return turn

    async def inspect(self):
        journal, workspace, parent = default_journal(), str(Path.cwd().resolve()), self._session.session_id
        snapshot, candidate = await asyncio.to_thread(
            read_turn_recovery_with_reply, journal, workspace, parent=parent,
        )
        review = RecoveryReview(workspace, snapshot["turn_id"], snapshot["through_seq"]) if snapshot else None
        if snapshot and not snapshot["coordinator_active"]:
            provider = snapshot.get("recorded_route", {}).get("provider")
            if requirement := await self._credential_requirement(provider, snapshot.get("startup_provider")):
                snapshot["credential_required"] = requirement
            client = getattr(self._session, "_llmcore", None)
            if await read_pending_model_usage(client, journal, workspace, parent, candidate):
                snapshot["saved_reply"] = True
            elif rejected := snapshot.get("credential_rejected"):
                from wairu.credentials import provider_instance_name, recovery_credential_source

                if instance := provider_instance_name(rejected["provider"]):
                    source = await asyncio.to_thread(recovery_credential_source, self._session, instance)
                    rejected.update(source)
                    if instance != provider:
                        rejected.pop("replaceable", None)
            if (snapshot.get("recovery") or {}).get("read_timeout_eligible"):
                from wairu.sessions.tool_dispatch import supports_retry_read_timeout

                if supports_retry_read_timeout(client, provider):
                    snapshot["read_timeout_override"] = True
        return snapshot, review

    async def _credential_requirement(self, provider, startup_provider):
        from wairu.credentials import missing_recorded_provider_credential

        return await asyncio.to_thread(missing_recorded_provider_credential, self._session, provider, startup_provider)

    async def configure_provider(self, observed: RecoveryReview) -> str:
        from wairu.credentials import CredentialError, register_provider_credential

        snapshot, current = await self.inspect()
        if current != observed or snapshot is None:
            raise ValueError("Turn changed. Refresh recovery before continuing.")
        if snapshot["coordinator_active"]:
            raise ValueError("Another coordinator owns this turn.")
        if (target := recovery_credential_target(snapshot)) is None:
            return "Refresh recovery to see the current credential source."
        provider, session_only, _ = target

        async def review_unchanged():
            latest, review = await self.inspect()
            if latest is None or review != current or recovery_credential_target(latest) != target:
                raise CredentialError("Turn changed. Refresh recovery before continuing.")
            if latest["coordinator_active"]:
                raise CredentialError("Another coordinator owns this turn.")

        _, message = await register_provider_credential(
            self._session, provider, allow_session=True, session_only=session_only,
            review_unchanged=review_unchanged,
        )
        return message

    async def _review_resend(self) -> str:
        self._resend = None
        snapshot, review = await self.inspect()
        if snapshot is None:
            return "No pending recorded turn in this conversation."
        if resend_cursor(snapshot) or retry_timeout_cursor(snapshot):
            self._resend = review
        return format_turn_recovery(snapshot, surface="owner", can_authorize=True)

    async def inspect_archive(self, observed=None):
        detail, review, _ = await asyncio.to_thread(_review_archive, await self._pending(observed))
        return detail, review

    async def archive_draft(self, review: RecoveryReview) -> ArchivedDraft | None:
        turn = self._turn(review)
        await asyncio.to_thread(turn.load)
        archive = inspect_archive(turn)
        if archive is None or archive["reviewed_at"] != review.cursor:
            raise ValueError("Turn changed. Refresh the archive review.")
        return await asyncio.to_thread(_archive_draft, turn)

    async def inspect_route_change(self, snapshot, review):
        if snapshot is None or review is None:
            raise ValueError("No pending recorded turn in this conversation.")
        if snapshot["coordinator_active"]:
            raise ValueError("Another coordinator owns this turn.")
        if snapshot.get("saved_reply"):
            raise ValueError("A saved reply matches this request. Use /resume-turn.")
        if "pool" in snapshot.get("recorded_route", {}) or getattr(self._session, "recorded_pool_name", None):
            raise ValueError("This turn uses a recorded provider pool. Use /recovery to inspect it.")
        turn = await self._pending(review)
        detail, archive, draft = await asyncio.to_thread(_review_archive, turn, prompt_required=True)
        if archive is None or draft is None:
            raise ValueError(detail)
        return f"{format_turn_recovery(snapshot, surface='picker')}\n\n{detail}", archive, draft

    async def provider_failure_hint(self, *, picker: bool) -> str:
        hint = ("Use /recovery pick to inspect the saved request." if picker else
                "Use /recovery to inspect the saved request.")
        try:
            snapshot, review = await self.inspect()
            if snapshot is None or snapshot["coordinator_active"]:
                return hint
            if snapshot.get("saved_reply"):
                return "Use /resume-turn to open the saved reply."
            if picker and not getattr(self._session, "staged_images", ()):
                await self.inspect_route_change(snapshot, review)
                return hint + " Use /recovery route to review switching models for this prompt."
        except (OSError, ValueError, sqlite3.Error):
            pass
        return hint

    async def archived_draft(self, turn_id: str) -> ArchivedDraft:
        try:
            target = UUID(turn_id).hex
        except ValueError:
            raise ValueError("Use /recovery draft TURN_ID with an archived turn from this conversation.") from None
        turn = CodingReceipts(default_journal(), str(Path.cwd().resolve()), target, parent=self._session.session_id)
        try:
            await asyncio.to_thread(turn.load)
        except (FileNotFoundError, UninitializedJournal, ValueError):
            raise ValueError("No restorable draft for that archived turn in this conversation.") from None
        if turn.archived is None or (draft := await asyncio.to_thread(_archive_draft, turn)) is None:
            raise ValueError("No restorable draft for that archived turn in this conversation.")
        return draft

    def _turn(self, review):
        if review.workspace != str(Path.cwd().resolve()):
            raise ValueError("The recovery review belongs to another workspace.")
        return CodingReceipts(default_journal(), review.workspace, review.turn_id, parent=self._session.session_id)

    async def _authorize_resend(self, review: RecoveryReview, *, http_read_timeout=None) -> tuple[int, int | None]:
        turn = self._turn(review)
        snapshot, current = await self.inspect()
        if current == review and snapshot.get("saved_reply"):
            raise ValueError("A saved reply matches this request. Use /resume-turn.")
        if http_read_timeout is None:
            receipt = await asyncio.to_thread(turn.authorize_provider_retry, review.cursor)
        else:
            if current != review:
                raise ValueError("Turn changed. Refresh recovery before continuing.")
            if retry_timeout_cursor(snapshot) != review.cursor:
                raise ValueError("This request cannot override its HTTP read timeout. Refresh /recovery.")
            receipt = await authorize_retry_read_timeout(
                turn, review.cursor, http_read_timeout, client=self._session._llmcore,
            )
        sequence = receipt["sequence"]
        if (turn.pending_provider_retry or {}).get("sequence") != sequence:
            return sequence, None
        return sequence, turn.tail if http_read_timeout is not None else sequence

    async def authorize(self, review: RecoveryReview, *, http_read_timeout=None) -> str:
        sequence, pending_cursor = await self._authorize_resend(review, http_read_timeout=http_read_timeout)
        if pending_cursor is not None:
            detail = f"Resend authorized · journal #{sequence}. Use /resume-turn to continue."
            if http_read_timeout is not None:
                detail += f"\nRead timeout for this resend · {http_read_timeout}s"
            return detail
        return f"Authorization #{sequence} is already recorded. Use /recovery for the current step."

    async def resolve_observation(self, kind, args: str) -> str:
        read, _ = _observation_handlers(kind)
        try:
            ident, effect, cursor, *source = shlex.split(args)
            turn_id = UUID(ident).hex
            if not re.fullmatch(r"[1-9][0-9]{0,18}", cursor) or int(cursor) >= 2**63:
                raise ValueError
            if re.fullmatch(r"[1-9][0-9]{0,18}", effect) and int(effect) < 2**63:
                effect_id = int(effect)
            elif kind == "shell":
                effect_id = UUID(effect).hex
            else:
                raise ValueError
            if len(source) == 2 and kind == "shell" and source[0] == "--unknown":
                observation = {"unknown": source[1]}
            elif len(source) == 1 and source[0] != "--unknown":
                observation = None
            else:
                raise ValueError
        except ValueError:
            choice = 'RESULT_FILE or --unknown "REASON"' if kind == "shell" else "RESULT_FILE"
            raise ValueError(f"Use /resolve-{kind.casefold()} TURN_ID EFFECT CURSOR {choice} from /recovery.") from None
        review = RecoveryReview(str(Path.cwd().resolve()), turn_id, int(cursor))
        if observation is None:
            observation = await asyncio.to_thread(read, source[0])
        return await self.record_observation(kind, review, effect_id, observation)

    async def _darwin_shell_turn(self, review: RecoveryReview):
        from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, find_darwin_recording

        if review.workspace != str(Path.cwd().resolve()):
            raise ValueError("Open the original workspace before recording its shell outcome.")
        turn = await asyncio.to_thread(
            find_darwin_recording, review.turn_id, include_interactive=True, workspace=review.workspace,
        )
        if (turn is None or turn.writer.category != INTERACTIVE_DARWIN_RECORDING
                or turn.writer.parent != self._session.session_id):
            raise ValueError("Open the original Darwin conversation before recording its shell outcome.")
        return turn

    async def _preview_darwin_shell_target(self, review: RecoveryReview, effect: str) -> str:
        from wairu.sessions.shell_recovery import format_shell_arguments

        turn = await self._darwin_shell_turn(review)
        if await asyncio.to_thread(turn.recovery_coordinator.claimed):
            raise ValueError("Another coordinator owns this turn.")
        await asyncio.to_thread(turn.load)
        if turn.writer.tail != review.cursor:
            raise ValueError("Turn changed. Inspect its current recovery cursor.")
        binding = turn.pending_shell_recovery()
        if binding is None or binding["effect"] != effect:
            raise ValueError("Choose the pending reviewed local shell invocation in this turn.")
        return format_shell_arguments(binding["act"]["action"]["arguments"])

    async def preview_unknown_darwin_shell(self, review: RecoveryReview, effect: str, reason: str) -> tuple[str, dict]:
        from wairu.sessions.shell_recovery import prepare_darwin_shell_observation

        observation = prepare_darwin_shell_observation({"unknown": reason.strip()})
        return await self._preview_darwin_shell_target(review, effect), observation

    async def preview_observation(self, kind, review: RecoveryReview, effect: int | str, path: str) -> tuple[str, dict]:
        read, _ = _observation_handlers(kind)
        target = ""
        if kind == "shell" and isinstance(effect, str):
            from wairu.sessions.shell_recovery import prepare_darwin_shell_observation

            target = await self._preview_darwin_shell_target(review, effect)
            observation = await asyncio.to_thread(read, path)
            return target, prepare_darwin_shell_observation(observation)
        turn = await self._pending(review)
        if await asyncio.to_thread(turn.claimed):
            raise ValueError("Another coordinator owns this turn.")
        if kind == "shell":
            from wairu.sessions.shell_recovery import describe_shell_effect

            target = describe_shell_effect(turn, effect)
        return target, await asyncio.to_thread(read, path)

    async def record_observation(self, kind, review: RecoveryReview, effect: int | str, observation: dict) -> str:
        if kind == "shell" and isinstance(effect, str):
            turn = await self._darwin_shell_turn(review)
            receipt = await turn.resolve_shell(effect, review.cursor, observation)
            status = "unknown" if receipt["outcome"] == "unknown" else "operator-observed"
            return f"Recorded {status} shell outcome at #{receipt['sequence']}. Use /resume-turn to continue."
        _, record = _observation_handlers(kind)
        receipt = await asyncio.to_thread(record, self._turn(review), effect, review.cursor, observation)
        artifact = f" Full JSON retained as {receipt['artifact_id']}." if "artifact_id" in receipt else ""
        status = "unknown" if receipt.get("outcome") == "unknown" else "operator-observed"
        return f"Recorded {status} {kind} outcome at #{receipt['result_sequence']}.{artifact} Use /resume-turn to continue."

    async def archive(self, review: RecoveryReview) -> str:
        from wairu.config import llmcore_config_path

        session = self._session
        turn = self._turn(review)
        await archive_turn(
            turn, review.cursor, llmcore_config_path(session.config_path),
            client=session._llmcore, session_keys=session._session_provider_keys,
        )
        report = describe_archive(await asyncio.to_thread(inspect_archive, turn))
        if session._llmcore is None:
            return report + "\nReopen the conversation with the original profile to attach the saved prefix."
        try:
            await session._follow_archive_binding()
        except (OSError, ValueError, sqlite3.Error):
            return report + "\nReopen the conversation with the original profile to attach the saved prefix."
        return report

    async def archive_for_draft(self, review: RecoveryReview) -> tuple[str, ArchivedDraft]:
        snapshot, current = await self.inspect()
        if current == review and snapshot.get("saved_reply"):
            raise ValueError("A saved reply matches this request now. Use /resume-turn.")
        if (draft := await self.archive_draft(review)) is None:
            raise ValueError("This turn has no restorable draft.")
        report = await self.archive(review)
        return report, draft

    async def resume(
        self, observed: RecoveryReview | None = None, *, draft: str = "", authorize_resend=False,
        http_read_timeout=None,
    ) -> str | None:
        if authorize_resend:
            if getattr(self._session, "staged_images", ()):
                raise ValueError("Clear staged images with /image clear before reopening this turn.")
            if observed is None:
                raise ValueError("Inspect the exact request in /recovery before authorizing a resend.")
            sequence, pending_cursor = await self._authorize_resend(observed, http_read_timeout=http_read_timeout)
            if pending_cursor is None:
                return f"Authorization #{sequence} is already recorded. Use /recovery for the current step."
            observed = RecoveryReview(observed.workspace, observed.turn_id, pending_cursor)
        try:
            turn = await self._pending(observed)
            if turn is None:
                return "No pending recorded turn in this conversation."
            if await asyncio.to_thread(turn.claimed):
                raise ValueError("Another coordinator owns this turn.")
            if turn.archive_request and not turn.cancelled:
                raise ValueError("Archive reserved. Use /archive-review to finish it.")
            self._session.select_conversation(SessionSelection(self._session.session_id, turn.id, draft), preserve_swarm=True)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if authorize_resend:
                raise ValueError(f"Resend authorized at journal #{sequence}. {exc}") from exc
            raise
        return None

    async def pick(self, prompt) -> str | None:
        """Offer the local owner actions against the recovery snapshot just displayed."""
        snapshot, review = await self.inspect()
        if snapshot is None:
            return "No pending recorded turn in this conversation."
        details = format_turn_recovery(snapshot, surface="picker")
        if snapshot["coordinator_active"]:
            return details + "\nAnother coordinator owns this turn."

        choices = []
        if target := recovery_credential_target(snapshot):
            provider, _, replacing = target
            verb = "Replace" if replacing else "Set"
            choices.append((f"{verb} key for {provider}", partial(self.configure_provider, review)))
        if label := recovery_resume_label(snapshot):
            choices.append((label, partial(self.resume, review)))
        can_resend = resend_cursor(snapshot) is not None
        if can_resend:
            choices.append(("Authorize one provider resend (may incur charges)", partial(self.authorize, review)))
        for effect in snapshot["effects"]:
            if snapshot["phase"] == "effects" and (kind := observation_kind(effect)):
                sequence = effect["sequence"]
                choices.append((f"Supply observed {kind} result · #{sequence}",
                                partial(self._pick_observation, kind, review, sequence, prompt)))
                if kind == "shell":
                    from wairu.sessions.shell_recovery import UNVERIFIED_SHELL_REASON

                    choices.append((f"Record unknown shell outcome · #{sequence}",
                                    partial(self.record_observation, kind, review, sequence,
                                            {"unknown": UNVERIFIED_SHELL_REASON})))
        choices.append(("Review archive", partial(self._pick_archive, review, prompt)))
        if can_resend:
            choices.append(("Authorize resend and resume (may incur charges)", partial(self.resume, review, authorize_resend=True)))
        if retry_timeout_cursor(snapshot):
            choices.append(("Extend HTTP read timeout for this resend", partial(self._pick_retry_timeout, review, prompt)))
        menu = "\n".join(f"  {number}. {label}" for number, (label, _) in enumerate(choices, 1))
        answer = (await prompt(f"{details}\n\n{menu}\nChoose an action, blank cancels > ")).strip()
        if not answer:
            return "Recovery closed."
        if answer not in {str(number) for number in range(1, len(choices) + 1)}:
            raise ValueError("Choose a listed recovery action.")
        _, action = choices[int(answer) - 1]
        return await action()

    async def _pick_retry_timeout(self, review, prompt):
        value = await prompt("Read timeout in seconds, blank cancels > ")
        if not value.strip():
            return "Resend review closed."
        seconds = parse_retry_read_timeout(value)
        answer = await prompt(
            f"Reviewed through #{review.cursor}. Resending may incur another charge. "
            f"Type authorize to save the {seconds}s read timeout > ",
        )
        if answer.strip().casefold() != "authorize":
            return "Resend review closed."
        return await self.authorize(review, http_read_timeout=seconds)

    async def _pick_observation(self, kind, review, effect, prompt):
        path = (await prompt(f"Path to observed {kind} result JSON, blank cancels > ")).strip()
        if not path:
            return "Observation cancelled."
        target, observation = await self.preview_observation(kind, review, effect, path)
        return await self._confirm_observation(kind, review, effect, target, observation, prompt)

    async def _pick_unknown_darwin_shell(self, review, effect, prompt):
        reason = (await prompt("Reason the shell exit is unknown, blank cancels > ")).strip()
        if not reason:
            return "Observation cancelled."
        target, observation = await self.preview_unknown_darwin_shell(review, effect, reason)
        return await self._confirm_observation("shell", review, effect, target, observation, prompt)

    async def _confirm_observation(self, kind, review, effect, target, observation, prompt):
        from wairu.sessions.tool_observation import format_observation_preview

        preview = await asyncio.to_thread(format_observation_preview, observation)
        if target:
            preview = f"{target}\n\n{preview}"
        answer = await prompt(f"{preview}\n\nType record to attach this observation > ")
        if answer.strip().casefold() != "record":
            return "Observation cancelled."
        return await self.record_observation(kind, review, effect, observation)

    async def _pick_archive(self, review, prompt):
        preview, archive = await self.inspect_archive(review)
        if archive is None:
            return preview
        can_restore = (self._terminal_can_restore() and not self._session.recorded_pool_name
                       and await self.archive_draft(archive) is not None)
        choices = "Type archive to continue from the verified prefix"
        if can_restore:
            choices += "\nType draft to archive and choose another model for the saved draft"
        answer = (await prompt(f"{preview}\n\n{choices} > ")).strip().casefold()
        if answer == "archive":
            return await self.archive(archive)
        if answer != "draft" or not can_restore:
            return "Archive cancelled."
        return await self._choose_model_for_archived_draft(archive, prompt)

    async def _choose_model_for_archived_draft(self, archive, prompt):
        self._check_staged_images()
        report, draft = await self.archive_for_draft(archive)
        restored = self._restore_classic_draft(draft)
        from wairu.repl.route_picker import choose_route

        next_action = "Use /model to choose a route for the restored draft."
        try:
            if await choose_route(self._session, prompt, vision_required=bool(draft.images)) is not None:
                next_action = "Press Enter to send."
        except (OSError, ValueError, sqlite3.Error) as exc:
            report += f"\n{exc}"
        return f"{report}\n{restored} {next_action}\nRestore it again with /recovery draft {archive.turn_id}."

    def _terminal_can_restore(self):
        return getattr(self._session, "can_edit_terminal_draft", False) is True

    def _check_staged_images(self):
        if self._session.staged_images:
            raise ValueError("Use /image clear before restoring an archived draft.")

    def _restore_classic_draft(self, draft: ArchivedDraft) -> str:
        self._check_staged_images()
        self._session.stage_next_prompt(draft.prompt)
        self._session.append_prepared_draft_images(draft.images)
        count = len(draft.images)
        details = f" with {count} {'image' if count == 1 else 'images'}" if count else ""
        return f"Original prompt restored{details}."

    async def _darwin_target(self):
        load = getattr(self._session, "_darwin_verifier_receipts", None)
        if not callable(load) or await self._pending() is not None:
            return None, None
        from wairu.sessions.darwin_recording import latest_interactive_darwin

        receipts = await load()
        turn = await asyncio.to_thread(latest_interactive_darwin, self._session.session_id, prefer_pending=True)
        return turn, receipts

    def _current_darwin(self, turn, verifier):
        return turn is not None and (turn.pending or (
            self._session.active_engine == "darwin" and not verifier.pending and turn.opened_at >= verifier.opened_at
        ))

    async def inspect_darwin(self) -> DarwinRecovery | None:
        turn, verifier = await self._darwin_target()
        if self._current_darwin(turn, verifier):
            return await self._darwin_recovery(turn, verifier.writer)
        return None

    async def _darwin_recovery(self, turn, coordinator) -> DarwinRecovery:
        from wairu.sessions.darwin_parent_spending import PARENT_SPEND, parent_recovery_status
        from wairu.sessions.darwin_retry import SHARED_PROVIDER_RETRY, retry_candidate

        review = RecoveryReview(turn.writer.workspace, turn.writer.id, turn.writer.tail)
        owner_live = await asyncio.to_thread(coordinator.claimed)
        guard = await asyncio.to_thread(parent_recovery_status, turn) if turn.pending else None
        status = turn.status()
        actions = []
        shell_effect = None
        editor_bound = turn.opening.get("editor_buffer_guard", False)
        guarded = PARENT_SPEND in turn.opening
        blocked_charge = (guard is not None and guard["charge_state"] is not None
                          and not (guard["reply_saved"] or guard.get("rejected_before_reply")))
        if turn.completed is not None:
            if not owner_live:
                actions.append(("read_answer", "Open saved answer"))
        elif turn.pending and not owner_live and not editor_bound:
            try:
                turn.check_resume_boundary()
            except ValueError:
                pass
            else:
                shell_effect = status.get("resolvable_shell")
                if blocked_charge or shell_effect:
                    resume_label = None
                elif not guarded and (attempt := turn.unconfirmed_provider_attempt):
                    resume_label = None
                    limit = turn.opening.get("max_model_attempts")
                    if turn.pending_shared_provider_retry:
                        resume_label = "Resume authorized request"
                    elif (limit is None or len(turn.attempts) < limit) and (
                        not turn.opening.get(SHARED_PROVIDER_RETRY) or retry_candidate(turn) == attempt
                    ):
                        actions.append(("resend", "Review provider resend"))
                else:
                    resume_label = "Resume saved turn"
                if resume_label is not None:
                    actions.append(("resume", resume_label))
            if status.get("skippable_post_tool_hook"):
                actions.append(("skip_hook", "Review skipping the post-tool hook"))
            actions.append(("abandon", "Review abandoning the turn"))
        details = await self._describe_recorded_darwin(turn, status, owner_live, guard, actions=actions)
        return DarwinRecovery(review, details, tuple(actions), shell_effect)

    async def apply_darwin(self, review: RecoveryReview, action: str) -> str:
        from wairu.repl.darwin_recovery import resume_recorded_darwin
        from wairu.sessions.darwin_retry import (
            SHARED_PROVIDER_RETRY,
            authorize_darwin_provider_retry,
        )

        turn, verifier = await self._darwin_target()
        if (not self._current_darwin(turn, verifier)
                or RecoveryReview(turn.writer.workspace, turn.writer.id, turn.writer.tail) != review):
            raise ValueError("The Darwin turn changed. Refresh recovery before continuing.")
        snapshot = await self._darwin_recovery(turn, verifier.writer)
        if action not in dict(snapshot.actions):
            raise ValueError("This action is unavailable. Refresh recovery before continuing.")
        if action == "abandon":
            with verifier.writer.claim():
                await asyncio.to_thread(turn.load)
                await turn.abandon(f"{review.turn_id[:8]}/{review.cursor}")
            return "Recorded Darwin turn abandoned. Its effect and charge receipts remain available."
        if action == "skip_hook":
            result = await turn.skip_post_tool_hook(review.cursor)
            text = "The hook did not run." if result["outcome"] == "not_run" else "Its outcome remains unknown."
            return f"Skipped the post-tool hook for {result['tool']}. {text}"
        retry = turn.unconfirmed_provider_attempt if action == "resend" else None
        at = review.cursor
        if retry is not None and turn.opening.get(SHARED_PROVIDER_RETRY):
            saved = await asyncio.to_thread(
                authorize_darwin_provider_retry, turn.writer.journal, review.workspace, review.turn_id, at,
            )
            at, retry = saved["sequence"], None
        return await resume_recorded_darwin(self._session, turn, retry_provider_at=retry, reviewed_at=at)

    async def _pick_darwin(self, snapshot: DarwinRecovery) -> str:
        if not (sys.stdin.isatty() and sys.stdout.isatty()) or not (snapshot.actions or snapshot.shell_effect):
            return snapshot.details
        from prompt_toolkit import PromptSession

        prompt = PromptSession().prompt_async
        choices = list(snapshot.actions)
        if snapshot.shell_effect:
            choices[:0] = [("shell_file", "Supply observed shell result"), ("shell_unknown", "Record unknown shell outcome")]
        menu = "\n".join(f"  {number}. {label}" for number, (_, label) in enumerate(choices, 1))
        answer = (await prompt(f"{snapshot.details}\n\n{menu}\nChoose an action, blank cancels > ")).strip()
        if not answer:
            return "Recovery closed."
        if answer not in {str(number) for number in range(1, len(choices) + 1)}:
            raise ValueError("Choose a listed recovery action.")
        action, _ = choices[int(answer) - 1]
        if action == "shell_file":
            return await self._pick_observation("shell", snapshot.review, snapshot.shell_effect, prompt)
        if action == "shell_unknown":
            return await self._pick_unknown_darwin_shell(snapshot.review, snapshot.shell_effect, prompt)
        if confirmation := DARWIN_RECOVERY_CONFIRMATIONS.get(action):
            answer = (await prompt(f"{confirmation} Type confirm to proceed > ")).strip().casefold()
            if answer != "confirm":
                return "Recovery closed."
        return await self.apply_darwin(snapshot.review, action)

    async def darwin_command(self, name: str, args: str) -> str | None:
        from wairu.repl.darwin_recovery import resume_recorded_darwin

        fields = args.split()
        retry = fields[:1] == ["--retry-provider-at"] and name == "resume-turn"
        if fields and not retry and (name != "recovery" or fields[0] not in {"pick", "route", "abandon", "skip-hook"}):
            return None
        turn, receipts = await self._darwin_target()
        if receipts is None:
            return None
        if fields[:1] == ["skip-hook"]:
            if (len(fields) not in (2, 3) or (len(fields) == 3 and fields[2] != "--resume")
                    or not (cursor := re.fullmatch(r"([0-9a-f]{8})/([1-9][0-9]{0,17})", fields[1]))):
                raise ValueError("Use /recovery skip-hook CURSOR [--resume] from the recorded turn report.")
            if turn is None or cursor[1] != turn.writer.id[:8]:
                raise ValueError("Recorded turn changed. Refresh /recovery before skipping the hook.")
            result = await turn.skip_post_tool_hook(int(cursor[2]))
            outcome = "The hook did not run." if result["outcome"] == "not_run" else "Its outcome remains unknown."
            notice = f"Skipped the post-tool hook for {result['tool']}. {outcome}"
            if len(fields) == 3:
                self._session._recorded_notice(notice)
                return await resume_recorded_darwin(self._session, turn)
            return notice + " Use /resume-turn to continue from the saved result."
        if self._current_darwin(turn, receipts):
            if name == "resume-turn":
                attempt = None
                if retry:
                    if len(fields) != 2 or not re.fullmatch(r"[1-9][0-9]{0,17}", fields[1]):
                        raise ValueError("Use /resume-turn --retry-provider-at NUMBER.")
                    attempt = int(fields[1])
                return await resume_recorded_darwin(self._session, turn, retry_provider_at=attempt)
            if fields[:1] == ["abandon"]:
                if len(fields) != 2:
                    raise ValueError("Use /recovery abandon CURSOR from the recorded turn report.")
                with receipts.writer.claim():
                    await asyncio.to_thread(turn.load)
                    await turn.abandon(fields[1])
                return "Recorded Darwin turn abandoned. Its effect receipts remain available."
            snapshot = await self._darwin_recovery(turn, receipts.writer)
            return await self._pick_darwin(snapshot) if fields == ["pick"] else snapshot.details
        if receipts.event is None or retry:
            return None
        if not receipts.pending and self._session.active_engine != "darwin":
            return None
        if fields[:1] == ["abandon"]:
            if len(fields) != 2:
                raise ValueError("Use /recovery abandon CURSOR from the verifier report.")
            with receipts.writer.claim():
                await asyncio.to_thread(receipts.load)
                await receipts.abandon(fields[1])
            return "Verifier abandoned with its outcome unknown. Wairu can accept new prompts."
        if name == "resume-turn":
            return await self._session._resume_darwin_verifier(receipts)
        from wairu.sessions.required_check import required_check_summary

        summary = f"Darwin verifier for turn {receipts.opening['turn_id']}."
        if await asyncio.to_thread(receipts.writer.claimed):
            return f"{summary} The original terminal still owns verification."
        if receipts.admitted:
            return (
                f"{summary} Outcome unknown. Inspect the shell and worktree. "
                f"Use /recovery abandon {receipts.cursor} to continue without a verdict."
            )
        if receipts.abandoned:
            return f"{summary} Abandoned with its outcome unknown."
        if report := receipts.report:
            return f"{summary} {required_check_summary(report).capitalize()}. Use /resume-turn to view the saved answer."
        return f"{summary} Ready for shell approval. Use /resume-turn to verify the current workspace."

    async def _describe_recorded_darwin(self, turn, status, owner_live, guard, *, actions) -> str:
        from wairu.sessions.darwin_attempts import format_input_refusal
        from wairu.sessions.darwin_terminal_verifier import ready_named_edit_candidate
        from wairu.sessions.darwin_verifier_job import pending_verifier_job_status
        from wairu.sessions.foreground_jobs import format_foreground_job
        from wairu.sessions.trace_darwin_turn import format_darwin_shell_exit

        lines = [
            f"Recorded Darwin turn {turn.writer.id} · {status['state']} · journal #{turn.writer.tail}",
            f"{status['iterations']} completed iterations.",
            f"Model {status['provider']}:{status['model']} · {status['usage']['model_attempts']} recorded attempts.",
        ]
        if status.get("local_followup"):
            lines.append("Opened from the saved follow-up queue.")
        if images := status.get("terminal_images"):
            lines.append(f"Saved images {images['count']} · {images['bytes']:,} bytes.")
        if budget := status.get("parent_budget_id"):
            pool = status.get("parent_pool")
            lines.append(f"Workspace budget {budget}" + (f" · pool {pool}." if pool else "."))
        if sequence := status.get("last_operator_interrupt"):
            lines.append(f"Last operator interruption recorded at #{sequence}.")
        if pause := status.get("paused"):
            lines.append(f"Paused by a companion at journal #{pause['sequence']}.")
        if turn.opening.get("darwin_steering"):
            from wairu.sessions.turn_steering import describe_steering, steering_receipts

            writer = turn.writer
            steering = await asyncio.to_thread(steering_receipts, writer.journal, writer.workspace, writer.id)
            lines.extend(f"Correction {row['position']} · {describe_steering(row)}." for row in steering)
        if digest := status.get("response_schema_sha256"):
            lines.append(f"Saved response schema {digest}.")
        if reason := status.get("response_repair_reason"):
            repair_format = "native JSON Schema" if status.get("response_repair_format") else "prompt"
            lines.append(f"Saved {repair_format} correction · {reason}.")
        if validation := status.get("response_validation"):
            lines.append(f"Response validation · {validation['status']}.")
        if effect := status.get("effect"):
            lines.append(f"Last native effect {effect['tool']} · {effect['state']}.")
            if council := effect.get("council_id"):
                lines.append(f"Private Council {council} · use /council show {council} to inspect it.")
            if swarm := effect.get("swarm_id"):
                lines.append(f"Swarm batch {swarm} · use /swarm status {swarm} to inspect it.")
        if approval := status.get("pending_approval"):
            lines.append(f"Saved proposal {approval['tool']} · {approval['decision']}.")
        if stale := status.get("last_stale_file_review"):
            lines.append(f"File review for {stale['tool']} became stale before dispatch at #{stale['sequence']}.")
        if source := status.get("terminal_source_block"):
            from wairu.sessions.darwin_steering import resend_source_block_message

            lines.append(resend_source_block_message(source))
        if decision := status.get("pending_native_decision"):
            lines.append(f"Saved decision {decision['tool']} from model attempt {decision['attempt']} · before review.")
        if question := status.get("pending_question"):
            lines.append(f"Question {question['question_id'][:12]} is waiting at #{question['sequence']}. "
                         "Use /resume-turn to reopen it.")
        if shell := status.get("shell_owner_observation"):
            lines.append(f"Operator shell observation recorded at #{shell['sequence']} · {shell['outcome']}.")
        elif status.get("pending_shell_observation"):
            lines.append("Saved shell exit · ready to continue from its tool result.")
        if observation := status.get("pending_file_observation"):
            lines.append(f"Saved {observation['tool']} call · check its edit result for iteration {observation['iteration']}.")
        if read := status.get("pending_read_observation"):
            lines.append(f"Saved {read['tool']} result · iteration {read['iteration']} · {read['bytes']} bytes.")
        if observation := status.get("pending_coordination_observation"):
            lines.append(f"Saved {observation['tool']} call · its result belongs to iteration {observation['iteration']}.")
            if observation.get("post_tool_pending"):
                lines.append("Saved post-tool hook · its settlement precedes the tool result.")
        if skipped := status.get("last_skipped_post_tool_hook"):
            outcome = "did not run" if skipped["outcome"] == "not_run" else "outcome unknown"
            lines.append(f"Post-tool hook for {skipped['tool']} skipped at #{skipped['sequence']} · {outcome}.")
        if shell_exit := status.get("last_shell_exit"):
            lines.extend(format_darwin_shell_exit(shell_exit))
        if gate := status.get("edit_gate"):
            lines.append(f"Edit verifier {gate['status']} · {', '.join(gate['paths'])}.")
        job = await asyncio.to_thread(pending_verifier_job_status, turn) if status["pending_verifier"] else {}
        if job:
            lines.append(format_foreground_job(job["verifier_job_id"], job.get("verifier_job_observation")))
        if owner_live:
            lines.append("A coordinator still owns this turn.")
        elif status["state"] == "completed":
            lines.append("Use /resume-turn to reopen the saved answer.")
        elif turn.pending:
            if hook := status.get("pending_tool_hook"):
                lines.append(f"The {hook['phase']} hook for {hook['tool']} has an unknown outcome.")
                if status.get("skippable_post_tool_hook"):
                    lines.append(f"/recovery skip-hook {turn.cursor} --resume continues from the saved result.")
            elif name := status.get("unretained_hooked_read"):
                lines.append(f"The {name} result was not retained at the post-tool hook boundary. Review the turn before abandoning it.")
            elif status.get("verifier_hook_due"):
                lines.append("The verifier shell finished. Use /resume-turn to run its saved post-tool hook.")
                lines.append(f"/recovery skip-hook {turn.cursor} --resume continues from the saved result.")
            elif job:
                lines.append("Use /resume-turn to check the required verifier's recorded outcome.")
            elif status["pending_verifier"]:
                lines.append("The verifier outcome is unknown. Inspect effects before abandoning the turn.")
            elif "verifier_guard" in status:
                if status["verifier_guard_allowed"]:
                    lines.append("The verifier pre-tool guard allowed the call. Use /resume-turn to continue at tool approval.")
                else:
                    lines.append("The verifier pre-tool guard blocked the call. Use /resume-turn to record that verdict.")
            elif due := status.get("due_local_post_tool_hook"):
                if due["has_saved_input"]:
                    lines.append(f"Use /resume-turn to run the saved post-tool hook for {due['tool']} and continue.")
                else:
                    lines.append(f"The post-tool hook for {due['tool']} has not run. Its input could not be saved.")
                lines.append(f"/recovery skip-hook {turn.cursor} --resume continues from the saved result.")
            elif proof := turn.blocking_input_preflight():
                lines.append(format_input_refusal(proof["rejection"]))
                lines.append("Start a new turn with less input or a higher limit.")
            elif effect := status.get("resolvable_shell"):
                lines.append("The reviewed shell command has no confirmed exit.")
                lines.append(f'/resolve-shell {turn.writer.id} {effect} {turn.writer.tail} RESULT.json')
                lines.append('Use --unknown "REASON" in place of the result file if the exit is uncertain.')
            elif terminal_verifier_pending(turn):
                lines.append("The final answer is saved. Use /resume-turn to run its required shell check.")
            elif ready_named_edit_candidate(turn, allow_paused=True):
                lines.append("The edits have saved revisions. Use /resume-turn to check them and run the required verifier.")
            elif turn.synthesis_reply_checkpoint() is not None:
                lines.append("The synthesis reply is saved. Use /resume-turn to continue at its local completion checks.")
            elif budget:
                attempt = guard
                if attempt is not None and attempt["reply_saved"]:
                    charge = "Its charge is settled." if attempt["charge_state"] == "settled" else "Resume verifies its charge."
                    lines.append(f"Guarded phase {attempt['number']} has a saved reply. {charge} Use /resume-turn to continue.")
                elif attempt is not None and attempt.get("rejected_before_reply"):
                    lines.append("Use /resume-turn to verify the saved rejection and continue under the original pool limit.")
                elif attempt is not None and attempt["charge_state"] is not None:
                    lines.append(f"Guarded phase {attempt['number']} has a charge record and no saved reply.")
                    lines.append(f"{attempt['phase']} · {attempt['instance']}:{attempt['model']} · charge {attempt['charge_state']}.")
                    lines.append(f"Inspect the existing charge with wairu budget show {budget} --attempts.")
                else:
                    lines.append("Use /resume-turn to continue with the saved route and workspace budget.")
            elif number := status["pending_provider_at"]:
                if saved := status.get("shared_provider_retry"):
                    lines.append(f"Model attempt {number} is unconfirmed. Resend authorized at journal #{saved['sequence']}. "
                                 "Use /resume-turn to rebuild and verify the request.")
                elif "resend" in dict(actions):
                    phase = turn.attempts[number].get("phase", "request")
                    lines.append(f"Model attempt {number} · {phase} · reply unconfirmed. "
                                 f"Use /recovery pick or /resume-turn --retry-provider-at {number}.")
                else:
                    lines.append(f"Model attempt {number} is unconfirmed. No resend is available under the current recovery limits.")
            else:
                lines.append("Use /resume-turn to continue with the saved route and remaining limits.")
            if turn.opening.get("editor_buffer_guard"):
                lines.append("Use the original editor session to recover this turn.")
            else:
                lines.append(f"Use /recovery abandon {turn.cursor} to release the conversation.")
        return "\n".join(lines)

    async def command(self, name: str, args: str) -> str | None:
        if name in {"recovery", "resume-turn"}:
            if (result := await self.darwin_command(name, args)) is not None:
                return result
        if name == "recovery" and (fields := args.split())[:1] == ["draft"]:
            if len(fields) != 2:
                raise ValueError("Use /recovery draft TURN_ID.")
            draft = await self.archived_draft(fields[1])
            if self._terminal_can_restore():
                return self._restore_classic_draft(draft) + " Press Enter to send."
            if draft.images:
                raise ValueError("Open this conversation in an interactive terminal to restore the prompt and its images.")
            return draft.prompt
        if name == "recovery" and (action := args.strip().casefold()) in {"pick", "route"}:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                return "Use /recovery for the text report. The picker requires an interactive terminal."
            from prompt_toolkit import PromptSession

            prompt = PromptSession().prompt_async
            if action == "pick":
                return await self.pick(prompt)
            if not self._terminal_can_restore():
                raise ValueError("Open the conversation in the terminal to restore its draft.")
            snapshot, review = await self.inspect()
            detail, archive, _ = await self.inspect_route_change(snapshot, review)
            answer = await prompt(f"{detail}\n\nType draft to archive and choose another model for the saved draft > ")
            if answer.strip().casefold() != "draft":
                return "Archive cancelled."
            return await self._choose_model_for_archived_draft(archive, prompt)
        if name in {"recovery", "archive-review", "resume-turn"} and args.strip():
            raise ValueError(f"Use /{name} without arguments.")
        match name:
            case "recovery":
                return await self._review_resend()
            case "archive-review":
                self._archive = None
                detail, self._archive = await self.inspect_archive()
                return (detail + f"\n/archive {self._archive.cursor} continues from the verified prefix."
                        if self._archive else detail)
            case "retry-provider":
                fields = args.split()
                resume = fields[-1:] == ["--resume"]
                if resume:
                    fields.pop()
                seconds = None
                if len(fields) == 3 and fields[1] == "--retry-read-timeout":
                    seconds = parse_retry_read_timeout(fields[2])
                    fields = fields[:1]
                if len(fields) != 1:
                    raise ValueError("Use /retry-provider CURSOR [--retry-read-timeout SECONDS] [--resume] from /recovery.")
                review = _checked_review(self._resend, fields[0], "retry-provider", "recovery")
                if resume:
                    return await self.resume(review, authorize_resend=True, http_read_timeout=seconds)
                return await self.authorize(review, http_read_timeout=seconds)
            case "resolve-mcp":
                return await self.resolve_observation("MCP", args)
            case "resolve-shell":
                return await self.resolve_observation("shell", args)
            case "archive":
                return await self.archive(_checked_review(self._archive, args, "archive", "archive-review"))
            case "resume-turn":
                return await self.resume()
        raise ValueError("Unknown recovery command.")
