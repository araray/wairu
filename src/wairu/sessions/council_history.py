"""Find recorded decisions and their conversation owners without a provider client."""

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from uuid import UUID

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal, contract_digest

if TYPE_CHECKING:
    from wairu.sessions.council import Seat

COUNCIL_DECISION_PAGE_SIZE = 24


@dataclass(frozen=True)
class RecordedCouncilRoster:
    council_id: str
    seats: tuple["Seat", ...]
    facilitator: "Seat | None"
    roles: dict[str, str]
    rounds: int
    method: str | None
    order: str
    knowledge: str
    quorum: dict | None
    pause_rounds: bool
    guarded_stream: bool
    destinations: dict[str | None, dict[str, str]]
    require_citations: bool = False


def council_preview_destinations(report):
    """Read destination evidence per seat, using None for the facilitator."""
    bindings = {}
    for row in report.get("seats", ()):
        key = row["name"] if row["role"] == "voter" else None
        if row.get("pool_name"):
            pins = {f"{offer['provider']}:{offer['model']}#{offer['instance']}": offer["destination_revision"]
                    for offer in row["candidates"] if offer.get("destination_revision")}
        elif revision := row.get("destination_revision"):
            pins = {f"{row['adapter']}:{row['model']}#{row['instance']}": revision}
        else:
            continue
        if pins:
            bindings[key] = pins
    return bindings


def read_recorded_council_roster(journal, workspace: str, source: dict | str, *, conversation=None) -> RecordedCouncilRoster:
    """Read the roster behind a closed council in the current workspace."""
    from wairu.sessions.council import Seat, council_knowledge, council_order, parse_seats
    from wairu.sessions.council_decision import MAX_COUNCIL_ROUNDS, council_quorum, method_rounds
    from wairu.sessions.council_memo import closed_council_row_in
    from wairu.sessions.council_roles import seat_roles
    from wairu.sessions.council_sources import RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY
    from wairu.sessions.coordination_roles import recorded_role_selector

    observed = source if isinstance(source, dict) else None
    identifier = observed["id"] if observed is not None else source
    if identifier != "latest":
        try:
            identifier = UUID(identifier).hex
        except (ValueError, AttributeError):
            raise ValueError("Choose a recorded council ID or use latest.") from None
    with journal.transaction() as db:
        db.execute("BEGIN")
        if identifier == "latest":
            if not conversation or not (identifier := latest_council_decision_in(db, workspace, conversation)):
                raise ValueError("No closed council decision belongs to this conversation.")
        closed = closed_council_row_in(db, workspace, identifier)
        if observed is not None and (closed is None or closed["seq"] != observed["memo_seq"]
                or contract_digest(json.loads(closed["body"])) != observed["memo_sha256"]):
            raise ValueError("Council memo changed. Reopen it to reuse its roster.")
        if closed is None:
            raise ValueError("Choose a closed council in this workspace.")
        opening = db.execute(
            "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='council.opened'", (identifier,),
        ).fetchone()

    try:
        data = json.loads(opening["body"]) if opening else {}
        seats = parse_seats([f"{row['seat']}={row['target']}" for row in data["roster"]], minimum=1)
        target = data.get("facilitator")
        facilitator = Seat.from_spec(f"facilitator={target}") if target else None
        rounds = data["round_limit"]
        method = data.get("decision_method")
        if type(rounds) is not int or not 1 <= rounds <= MAX_COUNCIL_ROUNDS:
            raise ValueError("Invalid round count")
        if method is not None and method_rounds(method, len(seats), facilitator is not None) != rounds:
            raise ValueError("Round count does not match decision method")
        order = council_order(data.get("order", "concurrent"), facilitator, rounds)
        knowledge = council_knowledge(data.get("knowledge", "previous-round"), order)
        roles = seat_roles([
            f"{name}={recorded_role_selector(role)}" for name, role in data.get("voter_roles", {}).items()
        ], seats)
        preview = data.get("roster_preview") or {}
        quorum = data.get("quorum") or preview.get("quorum")
        if quorum is not None:
            quorum = council_quorum(quorum, [seat.name for seat in seats])
        pinned = [Seat.from_record(row) for row in data.get("pinned_seats", ())]
        engines = {seat.name: seat for seat in pinned if seat.engine == "darwin"}
        for index, seat in enumerate(seats):
            if binding := engines.get(seat.name):
                if binding.target != seat.target:
                    raise ValueError("Recorded Council engine was pinned to a different route")
                seats[index] = replace(seat, engine=binding.engine, engine_limits=binding.engine_limits)
        destinations = council_preview_destinations(preview)
        destinations.update((seat.name, pins) for seat in pinned if (pins := seat.destination_bindings()))
        if row := data.get("pinned_facilitator"):
            destinations[None] = Seat.from_record(row).destination_bindings()
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("This council does not have a reusable roster.") from None
    return RecordedCouncilRoster(
        identifier, tuple(seats), facilitator, roles, rounds, method, order, knowledge, quorum,
        data.get("pause_between_rounds") is True, bool(data.get("transport")), destinations,
        require_citations=data.get("citation_policy") in (RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY),
    )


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
