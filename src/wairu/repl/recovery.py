"""Review and recover the local terminal's pending recorded turn."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from wairu.sessions.coding_archive import archive_turn, describe_archive, inspect_archive
from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.session_history import SessionSelection


@dataclass(frozen=True)
class _Review:
    workspace: str
    turn_id: str
    cursor: int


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


def _checked_review(review: _Review | None, args: str, command: str, review_command: str) -> _Review:
    cursor = args.strip()
    if not re.fullmatch(r"[1-9][0-9]{0,18}", cursor) or int(cursor) > 2**63 - 1:
        raise ValueError(f"Use /{command} CURSOR from /{review_command}.")
    if review is None or review.cursor != int(cursor) or review.workspace != str(Path.cwd().resolve()):
        raise ValueError(f"Use /{review_command} to inspect the exact cursor first.")
    return review


class TurnRecovery:
    """Hold only the workspace, turn ID and cursor shown by each review."""

    def __init__(self, session):
        self._session = session
        self._resend: _Review | None = None
        self._archive: _Review | None = None

    async def _pending(self):
        return await asyncio.to_thread(_pending, str(Path.cwd().resolve()), self._session.session_id)

    async def _review_resend(self) -> str:
        self._resend = None
        turn = await self._pending()
        if turn is None:
            return "No pending recorded turn in this conversation."
        snapshot = turn.provider_recovery_status()
        lines = [f"Turn {turn.id} · review through #{snapshot['through_seq']}"]
        live = await asyncio.to_thread(turn.claimed)
        if recovery := snapshot["recovery"]:
            request = recovery["attempt_sequence"]
            lines.append(f"Model step {recovery['step'] + 1} · request #{request}")
            if recovery["state"] == "capacity_queued":
                lines.append("The request reached the capacity queue before any provider call.")
            elif recovery["state"] == "unadmitted":
                lines.append("The spending ledger has no admission for this request or its pool routes.")
            elif recovery.get("source") in {"capacity_queue", "spend_ledger"}:
                lines.append("Wairu verified that the original request was never sent.")
            elif recovery.get("source") == "rate_limit":
                from wairu.sessions.recorded_throttle import throttle_retry_status

                lines.append(throttle_retry_status(recovery["retry_at_ms"]))
            elif recovery["state"] == "authorized":
                lines.append(f"Resend authorized at #{recovery['authorization_sequence']}.")
            elif recovery["retry_eligible"] and not live:
                at = snapshot["through_seq"]
                self._resend = _Review(turn.workspace, turn.id, at)
                lines.append(f"/retry-provider {at} authorizes one resend. The earlier request may have incurred charges.")
        elif turn.archive_request:
            lines.append("Archive reserved. Use /archive-review to finish it.")
        else:
            lines.append("No unsettled model request. Use /context --recovery for saved context decisions.")
        if live:
            lines.append("Another coordinator owns this turn.")
        elif not turn.archive_request:
            lines.append("Use /resume-turn to recover from the saved receipts.")
        return "\n".join(lines)

    async def _review_archive(self) -> str:
        self._archive = None
        turn = await self._pending()
        if turn is None or (review := inspect_archive(turn)) is None:
            return "No pending recorded turn to archive in this conversation."
        detail = f"Turn {turn.id} · review through #{review['reviewed_at']}\n{describe_archive(review)}"
        if await asyncio.to_thread(turn.claimed):
            return detail + "\nAnother coordinator owns this turn."
        self._archive = _Review(turn.workspace, turn.id, review["reviewed_at"])
        return detail + f"\n/archive {review['reviewed_at']} continues from the verified prefix."

    async def _authorize(self, args: str) -> str:
        review = _checked_review(self._resend, args, "retry-provider", "recovery")
        turn = CodingReceipts(default_journal(), review.workspace, review.turn_id, parent=self._session.session_id)
        receipt = await asyncio.to_thread(turn.authorize_provider_retry, review.cursor)
        if (turn.pending_provider_retry or {}).get("sequence") == receipt["sequence"]:
            return f"Resend authorized · journal #{receipt['sequence']}. Use /resume-turn to continue."
        return f"Authorization #{receipt['sequence']} is already recorded. Use /recovery for the current step."

    async def _finish_archive(self, args: str) -> str:
        from wairu.config import llmcore_config_path

        review = _checked_review(self._archive, args, "archive", "archive-review")
        session = self._session
        turn = CodingReceipts(default_journal(), review.workspace, review.turn_id, parent=session.session_id)
        await archive_turn(
            turn, review.cursor, llmcore_config_path(session.config_path),
            client=session._llmcore, session_keys=session._session_provider_keys,
        )
        report = describe_archive(inspect_archive(turn))
        if session._llmcore is None:
            return report + "\nReopen the conversation with the original profile to attach the saved prefix."
        try:
            await session._follow_archive_binding()
        except (OSError, ValueError, sqlite3.Error):
            return report + "\nReopen the conversation with the original profile to attach the saved prefix."
        return report

    async def command(self, name: str, args: str) -> str | None:
        if name in {"recovery", "archive-review", "resume-turn"} and args.strip():
            raise ValueError(f"Use /{name} without arguments.")
        match name:
            case "recovery":
                return await self._review_resend()
            case "archive-review":
                return await self._review_archive()
            case "retry-provider":
                return await self._authorize(args)
            case "archive":
                return await self._finish_archive(args)
            case "resume-turn":
                turn = await self._pending()
                if turn is None:
                    return "No pending recorded turn in this conversation."
                if await asyncio.to_thread(turn.claimed):
                    raise ValueError("Another coordinator owns this turn.")
                if turn.archive_request and not turn.cancelled:
                    raise ValueError("Archive reserved. Use /archive-review to finish it.")
                self._session.select_conversation(SessionSelection(self._session.session_id, turn.id))
                return None
        raise ValueError("Unknown recovery command.")
