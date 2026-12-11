"""Exact idempotency for companion schedule controls."""

import json
from dataclasses import dataclass

from wairu.sessions.journal import JournalConflict, contract_digest


@dataclass(frozen=True)
class ScheduleMutation:
    command_id: str
    revision: int
    action: str
    rule: dict | None
    target: dict | str | None

    @property
    def command(self):
        return f"operator/{self.command_id}"

    @property
    def receipt(self):
        request = {"revision": self.revision, "action": self.action, "rule": self.rule, "target": self.target}
        return {"command_id": self.command_id, "action": self.action, "sha256": contract_digest(request)}

    def replay(self, db, schedule):
        row = db.execute(
            "SELECT seq, body FROM events WHERE stream=? AND command=?", (schedule, self.command),
        ).fetchone()
        if row is None:
            return None
        saved = json.loads(row["body"])
        if saved.get("control") != self.receipt:
            raise JournalConflict("The schedule command ID was already used for a different change")
        return row["seq"], row["body"]
