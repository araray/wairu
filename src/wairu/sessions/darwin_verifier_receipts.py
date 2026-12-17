"""Durable terminal verifier evidence for an interactive Darwin conversation."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import JournalWriter, UninitializedJournal, contract_digest, default_journal
from wairu.sessions.required_check import ShellTestPolicy

_CATEGORY = "darwin-interactive-verifier"
_READY = "verifier.ready"
_ADMITTED = "verifier.admitted"
_SETTLED = "verifier.settled"
_ABANDONED = "verifier.abandoned"
_PENDING = (_READY, _ADMITTED)
_GO_CARGO_OUTPUT_VERSION = 2
_VITEST_OUTPUT_VERSION = 3
_TEST_OUTPUT_VERSION = 4


class DarwinVerifierReceipts:
    """Keep the synthesized answer and terminal check on one journal cursor."""

    def __init__(self, parent: str, *, journal=None, workspace=None):
        workspace = str(Path.cwd().resolve()) if workspace is None else workspace
        stream = uuid5(NAMESPACE_URL, f"wairu:{_CATEGORY}:{contract_digest({'workspace': workspace, 'parent': parent})}")
        self.writer = JournalWriter(default_journal() if journal is None else journal, workspace, parent, _CATEGORY, stream.hex)
        self.event: dict | None = None
        self.opening: dict | None = None
        self.opened_at = ""
        self.opening_seq = 0

    @property
    def pending(self) -> bool:
        return self.event is not None and self.event["kind"] in _PENDING

    @property
    def verifier_test_policy(self) -> ShellTestPolicy:
        version = self.opening.get("version") if self.opening else None
        if version == _TEST_OUTPUT_VERSION:
            return ShellTestPolicy.UNITTEST
        if version == _VITEST_OUTPUT_VERSION:
            return ShellTestPolicy.VITEST
        if version == _GO_CARGO_OUTPUT_VERSION:
            return ShellTestPolicy.GO_CARGO
        return ShellTestPolicy.STANDARD

    def load(self) -> None:
        writer = self.writer
        self.event = self.opening = None
        self.opened_at = ""
        self.opening_seq = writer.tail = 0
        try:
            with writer.journal.transaction() as db:
                db.execute("BEGIN")
                row = db.execute(
                    "SELECT tail FROM streams WHERE id=? AND workspace=? AND parent=? AND category=?",
                    (writer.id, writer.workspace, writer.parent, writer.category),
                ).fetchone()
                if row is None:
                    return
                [event] = writer.journal.events_in(
                    db, writer.workspace, writer.category, writer.id, after=row["tail"] - 1, limit=1,
                )
                opening_seq = event["seq"] if event["kind"] == _READY else event["body"]["opening_seq"]
                [opening] = writer.journal.events_in(
                    db, writer.workspace, writer.category, writer.id, after=opening_seq - 1, limit=1,
                )
        except (FileNotFoundError, UninitializedJournal):
            return
        if (opening["kind"] != _READY
                or opening["body"].get("version") not in (
                    1, _GO_CARGO_OUTPUT_VERSION, _VITEST_OUTPUT_VERSION, _TEST_OUTPUT_VERSION,
                )):
            raise ValueError("Unsupported Darwin verifier receipt.")
        self.event, self.opening, self.opening_seq = event, opening["body"], opening_seq
        self.opened_at = opening["at"]
        writer.tail = event["seq"]

    async def _append(self, kind: str, body: dict) -> int:
        sequence = await self.writer.record(str(self.writer.tail + 1), kind, body)
        self.event = {"kind": kind, "seq": sequence, "body": body}
        return sequence

    async def ready(self, answer: str, arguments: dict, authority: str, *, turn_id: str) -> None:
        if self.pending:
            raise ValueError("A Darwin verifier is pending. Use /recovery to review it.")
        opening = {
            "version": _TEST_OUTPUT_VERSION, "answer": answer, "arguments": arguments,
            "authority": authority, "turn_id": turn_id,
        }
        self.opening_seq = await self._append(_READY, opening)
        self.opening = opening

    async def checkpoint(self, extra: dict) -> None:
        if not self.pending:
            raise ValueError("The Darwin verifier receipt is not pending.")
        if extra.get("pending_verifier") is True:
            await self._append(_ADMITTED, {"opening_seq": self.opening_seq})
        else:
            await self._append(_SETTLED, {"opening_seq": self.opening_seq, "report": extra["check_report"]})

    async def abandon(self, cursor: str) -> None:
        if self.event["kind"] != _ADMITTED or self.cursor != cursor:
            raise ValueError("Verifier state changed. Use /recovery to review the current cursor.")
        await self._append(_ABANDONED, {"opening_seq": self.opening_seq})

    @property
    def cursor(self) -> str:
        return f"{self.writer.id[:8]}/{self.event['seq']}"

    @property
    def report(self) -> dict | None:
        return self.event["body"]["report"] if self.event["kind"] == _SETTLED else None

    @property
    def admitted(self) -> bool:
        return self.event["kind"] == _ADMITTED

    @property
    def abandoned(self) -> bool:
        return self.event["kind"] == _ABANDONED
