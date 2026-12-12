"""Connection-scoped follower for recorded interactive Darwin."""

from hashlib import sha256

from wairu.host.protocol import HostError
from wairu.sessions.darwin_activity import DarwinWatch
from wairu.sessions.darwin_recording import (
    DARWIN_RECORDING,
    INTERACTIVE_DARWIN_RECORDING,
    DarwinRecording,
    find_darwin_recording,
)
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.journal import JournalWriter
from wairu.sessions.turn_pausing import SHARED_DARWIN_PAUSE, pause_target


def structured_response_view(journal, workspace, turn_id, sequence):
    """Read one exact Darwin completion without exposing intermediate state."""
    try:
        turn = find_darwin_recording(turn_id, include_interactive=True, journal=journal, workspace=workspace)
    except ValueError:
        turn = None
    if turn is not None:
        turn.load()
    if (turn is None or turn.response_contract is None or turn.completed is None
            or turn.writer.tail != sequence):
        raise HostError("not_found", "No settled structured response at this transcript coordinate")
    validation = turn.completed["response_validation"]
    view = {"turn_id": turn_id, "seq": sequence, "response_validation": validation}
    if validation["status"] == "valid":
        text = turn.completed["response"]
        view.update(text=text, text_sha256=sha256(text.encode("utf-8")).hexdigest())
    return view


def _pending_shared_header(recording):
    pending = (recording.extra.get("pending_approval") or {}) if recording.pending else {}
    if pending.get("decision") != "waiting" or pending.get("invalidated"):
        return None, False
    if shared := pending.get("shared_review"):
        return {"seq": shared["at"], "request_id": shared["review_id"], "tool": shared["tool"]}, False
    return None, True


class DarwinFeed:
    def __init__(self, journal, workspace):
        self.journal = journal
        self.workspace = workspace
        self.projection = None
        self.current_recording = None

    def _recording_in(self, db, parent, turn_id, category):
        """Advance only the active turn's native reducer inside the caller's snapshot."""
        tail = db.execute("SELECT tail FROM streams WHERE id=?", (turn_id,)).fetchone()[0]
        recording = self.current_recording
        if recording is None or recording.writer.id != turn_id or recording.writer.tail > tail:
            writer = JournalWriter(self.journal, self.workspace, parent, category, turn_id)
            recording = DarwinRecording(writer)
            self.current_recording = recording
        for event in self.journal.replay_in(
            db, self.workspace, category, turn_id, after=recording.writer.tail, through=tail,
        ):
            recording.apply_receipt(event)
        return recording

    def pending_approval_in(self, db, parent, turn_id):
        recording = self._recording_in(db, parent, turn_id, INTERACTIVE_DARWIN_RECORDING)
        header, _ = _pending_shared_header(recording)
        return header

    def live_attempt_in(self, db, parent, turn_id):
        recording = self._recording_in(db, parent, turn_id, INTERACTIVE_DARWIN_RECORDING)
        number = len(recording.attempts)
        attempt = recording.attempts.get(number)
        if recording.pending and attempt and attempt["outcome"] == "started":
            return recording.attempt_sequences[number], attempt.get("phase", "request")
        return None, None

    def read(self, turn_id, *, after, limit, through=None):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            scope = db.execute(
                "SELECT parent, tail, category FROM streams WHERE id=? AND workspace=? AND category IN (?,?)",
                (turn_id, self.workspace, INTERACTIVE_DARWIN_RECORDING, DARWIN_RECORDING),
            ).fetchone()
            if scope is None:
                raise HostError("not_found", "Unknown recorded Darwin turn in this workspace")
            category = scope["category"]
            interactive = category == INTERACTIVE_DARWIN_RECORDING
            through = scope["tail"] if through is None else through
            if not after <= through <= scope["tail"]:
                raise HostError("cursor_ahead", "The Darwin activity cursor is ahead of the turn")
            projection = self.projection
            if projection is None or (projection.recording.writer.id, projection.recording.writer.tail) != (turn_id, after):
                writer = JournalWriter(self.journal, self.workspace, scope["parent"], category, turn_id)
                projection = DarwinWatch(DarwinRecording(writer))
                for event in self.journal.replay_in(db, self.workspace, category, turn_id, through=after):
                    projection.consume(event)
                self.projection = projection
            recording = projection.recording
            records = []
            if remaining := min(limit, through - after):
                for entry in self.journal.events_in(db, self.workspace, category, turn_id, after=after, limit=remaining):
                    frames = projection.consume(entry)
                    if frames:
                        records.append({"seq": entry["seq"], "at": entry["at"], "events": frames})
            next_after = recording.writer.tail
            pause = (pause_target(db, self.workspace, turn_id)
                     if recording.opening.get(SHARED_DARWIN_PAUSE) and next_after == scope["tail"] else None)

        has_more = next_after < through
        state = "abandoned" if recording.abandoned else "open" if recording.pending else "closed"
        review = None
        local_review = False
        owner_active = None
        questions = recording.opening.get("darwin_questions", {})
        if not has_more and next_after == scope["tail"] and recording.pending:
            if interactive:
                review, local_review = _pending_shared_header(recording)
            writer = (DarwinVerifierReceipts(scope["parent"], journal=self.journal, workspace=self.workspace).writer
                      if interactive else recording.writer)
            owner_active = writer.claimed()
        return {"turn_id": turn_id, "through_seq": through, "next_after": next_after, "has_more": has_more,
                "records": records, "state": state, "owner_active": owner_active, "review": review,
                "local_review": local_review, "interactive": interactive,
                **({"pause_target": pause} if pause else {}),
                **({"questions_enabled": True} if questions.get("shared") else {}),
                **({"background_questions_enabled": True} if questions.get("shared") and questions.get("background") else {}),
                "steering_enabled": recording.opening.get("darwin_steering") == 1 and (
                    recording.opening.get("editor_buffer_guard") is True
                    or recording.opening.get("darwin_attached_steering") is True
                )}
