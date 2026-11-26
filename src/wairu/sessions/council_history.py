"""Find recorded decisions and their conversation owners without a provider client."""

import json

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal

COUNCIL_DECISION_PAGE_SIZE = 24


def conversation_councils_in(db, workspace: str, parent: str):
    """Find the admissions owned by this conversation, including unambiguous legacy records."""
    return db.execute(f"""
        WITH coding AS MATERIALIZED (
            SELECT s.id, s.parent, json_extract(opening.body,'$.llmcore_session_id') AS history
            FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.workspace=:workspace AND {INTERACTIVE_TURN}
        ), bindings AS MATERIALIZED (
            SELECT parent, history FROM coding WHERE history IS NOT NULL
            UNION
            SELECT coding.parent, json_extract(archived.body,'$.destination_session') AS history
            FROM coding JOIN events archived ON archived.stream=coding.id AND archived.kind='turn.archived'
        ), identities AS (
            SELECT :parent AS history
            UNION SELECT history FROM bindings WHERE parent=:parent
        ), legacy_owners AS (
            SELECT history FROM identities i WHERE history IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM bindings b WHERE b.history=i.history AND b.parent<>:parent
            )
        )
        SELECT s.id, json_extract(opening.body,'$.budget_id') AS budget
        FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='council.opened'
        WHERE s.workspace=:workspace AND s.category='council' AND (
            json_extract(opening.body,'$.conversation_id')=:parent OR (
                json_type(opening.body,'$.conversation_id') IS NULL
                AND json_type(opening.body,'$.workflow') IS NULL AND json_type(opening.body,'$.finding_review') IS NULL
                AND coalesce(json_extract(opening.body,'$.owner_parent'),s.parent)=s.parent AND (
                    (s.parent NOT IN ('operator','local-cli') AND s.parent IN (SELECT history FROM legacy_owners))
                    OR s.parent IN (SELECT 'session/' || history FROM legacy_owners)
                )
            )
        )
        ORDER BY opening.rowid
    """, {"workspace": workspace, "parent": parent}).fetchall()


def _catalog_in(db, workspace, parent, limit, *, decisions_only=False, before=None):
    owned = None if parent is None else json.dumps([row["id"] for row in conversation_councils_in(db, workspace, parent)])
    cursor_column = ", head.rowid AS cursor" if decisions_only else ""
    rows = db.execute(f"""
        SELECT s.id, s.parent, s.created, s.tail,
               head.at AS updated_at,
               CASE WHEN head.kind='council.closed' THEN json_extract(head.body,'$.status') ELSE 'open' END AS state,
               substr(coalesce(CASE WHEN head.kind='council.closed' THEN json_extract(head.body,'$.question') END,
                               json_extract(opening.body,'$.question')),1,240) AS question_preview,
               CASE WHEN head.kind='council.closed' THEN json_extract(head.body,'$.recommendation') END AS recommendation,
               (SELECT count(*) FROM events sealed WHERE sealed.stream=s.id AND sealed.kind='round.sealed') AS rounds
               {cursor_column}
        FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='council.opened'
        JOIN events head ON head.stream=s.id AND head.seq=s.tail
        WHERE s.workspace=:workspace AND s.category='council'
          AND (:owned IS NULL OR s.id IN (SELECT value FROM json_each(:owned)))
          AND (NOT :decisions OR (head.kind='council.closed'
                                  AND json_extract(head.body,'$.status') IN ('advisory','unresolved')))
          AND (:before IS NULL OR head.rowid<:before)
        ORDER BY CASE WHEN :decisions THEN head.rowid END DESC, s.created DESC, s.id
        LIMIT :limit
    """, {"workspace": workspace, "owned": owned, "decisions": decisions_only, "before": before, "limit": limit})
    return [dict(row) for row in rows]


def latest_council_decision_in(db, workspace: str, parent: str) -> str | None:
    rows = _catalog_in(db, workspace, parent, 1, decisions_only=True)
    return rows[0]["id"] if rows else None


def read_council_history(journal, workspace: str, *, parent: str | None = None, limit: int = 50) -> list[dict]:
    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return _catalog_in(db, workspace, parent, limit)
    except (FileNotFoundError, UninitializedJournal):
        return []


def read_council_decision_page(journal, workspace: str, *, parent: str | None, before: int | None = None) -> dict:
    """Page backwards by how recently a decision sealed, including unresolved decisions."""
    limit = COUNCIL_DECISION_PAGE_SIZE
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            rows = _catalog_in(db, workspace, parent, limit + 1, decisions_only=True, before=before)
    except (FileNotFoundError, UninitializedJournal):
        rows = []
    return {"decisions": rows[:limit], "next_before": rows[limit - 1]["cursor"] if len(rows) > limit else None}
