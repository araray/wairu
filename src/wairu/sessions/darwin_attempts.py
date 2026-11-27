"""Private, workspace-scoped provider observations for interactive Darwin turns."""

import json
import re
from dataclasses import dataclass

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.provider_failure import valid_provider_failure
from wairu.sessions.usage import nonnegative_usd

DARWIN_ATTEMPTS = "darwin_usage"
_ATTEMPT = "provider.observed"
_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:@+\-]{0,255}")


@dataclass(frozen=True)
class DarwinAttempt:
    turn_id: str
    number: int
    recorded_at: str
    fields: dict


async def save_darwin_attempt(writer, number: int, record: dict) -> None:
    await writer.record(str(number), _ATTEMPT, _attempt_fields(record))


def _attempt_fields(record: dict) -> dict:
    # Keep typed metadata only. Provider errors and response bodies can carry secrets.
    fields = {}
    for key in ("provider", "configured_instance", "model"):
        if isinstance(value := record.get(key), str) and _IDENTITY.fullmatch(value) and "://" not in value:
            fields[key] = value
    if isinstance(phase := record.get("phase"), str) and re.fullmatch(r"[a-z_]{1,40}", phase):
        fields["phase"] = phase
    if (outcome := record.get("outcome")) in ("completed", "failed", "interrupted"):
        fields["outcome"] = outcome
    if valid_provider_failure(failure := record.get("failure")):
        fields["failure"] = failure
    for key in ("elapsed_ns", "prompt_tokens", "completion_tokens"):
        if type(value := record.get(key)) is int and 0 <= value < 2**63:
            fields[key] = value
    if (cost := nonnegative_usd(record.get("cost"))) is not None:
        fields["cost"] = cost
    return fields


def read_darwin_attempt_page(journal, workspace, parent, turn_id=None, *, before=None, limit=12):
    """Read a page from one saved turn. Event sequences are attempt numbers."""
    if type(limit) is not int or not 1 <= limit <= 50 or (before is not None and (type(before) is not int or before < 1)):
        raise ValueError("Use a page size from 1 to 50 and a positive attempt number.")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            selected = db.execute("""
                SELECT id, tail FROM streams WHERE workspace=? AND parent=? AND category=?
                    AND (? IS NULL OR id=?) ORDER BY created DESC, id LIMIT 1
            """, (workspace, parent, DARWIN_ATTEMPTS, turn_id, turn_id)).fetchone()
            if selected is None:
                return None
            count = selected["tail"]
            if before is not None and before > count + 1:
                raise ValueError("The attempt number is ahead of this Darwin turn.")
            rows = db.execute("""
                SELECT seq, body FROM events WHERE stream=? AND seq<? AND kind=? ORDER BY seq DESC LIMIT ?
            """, (selected["id"], before or count + 1, _ATTEMPT, limit + 1)).fetchall()
    except (FileNotFoundError, UninitializedJournal):
        return None
    records = [(row["seq"], _attempt_fields(json.loads(row["body"]))) for row in rows[:limit]]
    return selected["id"], count, records, records[-1][0] if len(rows) > limit else None


def darwin_attempts_in(db, turn_id):
    rows = db.execute("SELECT body FROM events WHERE stream=? AND kind=? ORDER BY seq", (turn_id, _ATTEMPT))
    return [_attempt_fields(json.loads(row["body"])) for row in rows]


def conversation_darwin_attempts(journal, workspace, parent, *, instance=None, limit=12):
    """Read the latest saved attempts across this conversation's Darwin turns."""
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Invalid provider attempt history limit")
    try:
        with journal.transaction() as db:
            rows = db.execute("""
                SELECT s.id, e.seq, e.at, e.body FROM streams s JOIN events e ON e.stream=s.id
                WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
                  AND (? IS NULL OR coalesce(json_extract(e.body,'$.configured_instance'),
                                              json_extract(e.body,'$.provider'))=?)
                ORDER BY e.rowid DESC LIMIT ?
            """, (workspace, parent, DARWIN_ATTEMPTS, _ATTEMPT, instance, instance, limit))
            return [DarwinAttempt(row["id"], row["seq"], row["at"], _attempt_fields(json.loads(row["body"])))
                    for row in rows]
    except (FileNotFoundError, UninitializedJournal):
        return []
