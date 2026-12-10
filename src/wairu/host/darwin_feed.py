"""Connection-scoped follower for recorded interactive Darwin."""

from wairu.host.protocol import HostError
from wairu.sessions.darwin_activity import DarwinWatch
from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.journal import JournalWriter


class DarwinFeed:
    def __init__(self, journal, workspace):
        self.journal = journal
        self.workspace = workspace
        self.projection = None

    def read(self, turn_id, *, after, limit):
        category = INTERACTIVE_DARWIN_RECORDING
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            scope = db.execute(
                "SELECT parent, tail FROM streams WHERE id=? AND workspace=? AND category=?",
                (turn_id, self.workspace, category),
            ).fetchone()
            if scope is None:
                raise HostError("not_found", "Unknown recorded interactive Darwin turn in this workspace")
            through = scope["tail"]
            if after > through:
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
            for entry in self.journal.events_in(db, self.workspace, category, turn_id, after=after, limit=limit):
                frames = projection.consume(entry)
                if frames:
                    records.append({"seq": entry["seq"], "at": entry["at"], "events": frames})
            next_after = recording.writer.tail

        has_more = next_after < through
        state = "abandoned" if recording.abandoned else "open" if recording.pending else "closed"
        review = None
        local_review = False
        owner_active = None
        if not has_more and recording.pending:
            pending = recording.extra.get("pending_approval") or {}
            if pending.get("decision") == "waiting":
                if shared := pending.get("shared_review"):
                    review = {"seq": shared["at"], "request_id": shared["review_id"], "tool": shared["tool"]}
                else:
                    local_review = True
            coordinator = DarwinVerifierReceipts(scope["parent"], journal=self.journal, workspace=self.workspace)
            owner_active = coordinator.writer.claimed()
        return {"turn_id": turn_id, "through_seq": through, "next_after": next_after, "has_more": has_more,
                "records": records, "state": state, "owner_active": owner_active, "review": review,
                "local_review": local_review}
