"""Browse settled and pending local conversations from the coding journal."""

from __future__ import annotations

import base64
import binascii
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING
from uuid import uuid4

from wairu.sessions.conversation_index import INTERACTIVE_TURN, MIXED_INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.legacy_session import LEGACY_CATEGORY
from wairu.sessions.portable import ARCHIVE_CATEGORY, ARCHIVE_IMPORTED
from wairu.sessions.required_check import RequiredCheckOverride
from wairu.sessions.session_forks import FORK_CATEGORY
from wairu.sessions.transcript_tool_text import (
    TOOL_TEXT_ATTEMPT,
    TOOL_TEXT_EVENT,
    iter_settled_tool_texts,
    settled_tool_texts,
    visible_tool_text,
)
from wairu.sessions.turn_steering import (
    DELIVERED_STEERING_JOINS,
    delivered_steering,
    has_steering_inbox,
)

if TYPE_CHECKING:
    from wairu.plugins.swarm import TerminalSwarmGrant

_SETTLED = "'turn.closed','darwin.completed'"
_TERMINAL = f"{_SETTLED},'turn.archived','darwin.abandoned'"
_VISIBLE = f"'turn.opened','darwin.opened',{_TERMINAL}"
_TITLE_CATEGORY = "session-title"
_CATALOG_EVENTS = f"""((s.category='{FORK_CATEGORY}' AND e.kind='fork.completed')
                  OR (s.category='{LEGACY_CATEGORY}' AND e.kind='legacy.imported')
                  OR (s.category='{ARCHIVE_CATEGORY}' AND e.kind='{ARCHIVE_IMPORTED}')
                  OR (s.category='{_TITLE_CATEGORY}' AND e.kind='session.title'))"""
_SCOPED = """
    FROM streams s
    JOIN events opening ON opening.stream=s.id AND opening.seq=1
    WHERE s.workspace=:workspace
"""
_LITE_SCOPE = f"{_SCOPED} AND {INTERACTIVE_TURN}"
_MIXED_SCOPE = f"{_SCOPED} AND {MIXED_INTERACTIVE_TURN}"


def _display_prompt(source):
    return f"""coalesce(json_extract({source}.body,'$.display_prompt'),
                        CASE WHEN {source}.kind='darwin.opened' THEN json_extract({source}.body,'$.prompt') END)"""


_SNAPSHOT = f"""
    SELECT * FROM (
        SELECT e.rowid AS position,e.stream,e.seq,e.digest FROM (SELECT s.id {_MIXED_SCOPE}) scoped
        JOIN events e ON e.stream=scoped.id AND e.kind IN ({_VISIBLE})
        UNION ALL
        SELECT e.rowid AS position,e.stream,e.seq,e.digest FROM streams s
        JOIN events e ON e.stream=s.id
        WHERE s.workspace=:workspace AND {_CATALOG_EVENTS}
    )
"""
_TURNS = f"""
    WITH scope AS (
        SELECT s.id,s.parent,opening.rowid AS start,opening.at
        {_MIXED_SCOPE}
        AND opening.rowid<=:through AND (:parent IS NULL OR s.parent=:parent)
    ), turns AS MATERIALIZED (
        SELECT scope.id,scope.parent,scope.start,
               coalesce(terminal.rowid,scope.start) AS position,
               coalesce(terminal.at,scope.at) AS at,
               CASE WHEN terminal.kind IN ({_SETTLED}) THEN 'settled'
                    WHEN terminal.kind IS NOT NULL THEN 'archived' ELSE 'pending' END AS state
        FROM scope LEFT JOIN events terminal ON terminal.rowid=(
            SELECT e.rowid FROM events e WHERE e.stream=scope.id AND e.rowid<=:through
            AND e.kind IN ({_TERMINAL}) ORDER BY e.seq DESC LIMIT 1
        )
    ), parents AS (
        SELECT parent,max(position) AS latest,min(CASE state WHEN 'settled' THEN start END) AS first_settled,
               max(CASE state WHEN 'pending' THEN position END) AS pending,
               count(CASE state WHEN 'settled' THEN 1 END) AS settled_turns
        FROM turns GROUP BY parent
    ), forks AS MATERIALIZED (
        SELECT s.parent,e.rowid AS position,e.at,json_extract(e.body,'$.name') AS name,
               json_extract(e.body,'$.source_parent') AS source_parent,
               json_extract(e.body,'$.source_turn') AS source_turn_id,
               json_extract(e.body,'$.rewind_guard.engine') AS guarded_engine
        FROM streams s JOIN events e ON e.stream=s.id AND e.kind='fork.completed'
        WHERE s.workspace=:workspace AND s.category='{FORK_CATEGORY}' AND e.rowid<=:through
          AND (:parent IS NULL OR s.parent=:parent)
    ), titles AS MATERIALIZED (
        SELECT s.parent,e.rowid AS position,e.at,json_extract(e.body,'$.title') AS title,
               json_extract(e.body,'$.source') AS title_source
        FROM streams s JOIN events e ON e.stream=s.id AND e.kind='session.title'
        WHERE s.workspace=:workspace AND s.category='{_TITLE_CATEGORY}'
          AND (:parent IS NULL OR s.parent=:parent)
          AND e.rowid=(SELECT max(revision.rowid) FROM events revision
                       WHERE revision.stream=s.id AND revision.kind='session.title' AND revision.rowid<=:through)
    ), imports AS MATERIALIZED (
        SELECT s.parent,e.rowid AS position,e.at,e.kind,
               json_extract(e.body,'$.title') AS title,json_extract(e.body,'$.preview') AS preview
        FROM streams s JOIN events e ON e.stream=s.id
        WHERE s.workspace=:workspace AND e.rowid<=:through
          AND ((s.category='{LEGACY_CATEGORY}' AND e.kind='legacy.imported')
               OR (s.category='{ARCHIVE_CATEGORY}' AND e.kind='{ARCHIVE_IMPORTED}'))
          AND (:parent IS NULL OR s.parent=:parent)
    ), summaries AS (
        SELECT parents.parent AS session_id,head.stream AS latest_turn_id,head.rowid AS position,head.at AS updated_at,
               coalesce(pending.stream,head.stream) AS resume_turn_id,
               CASE WHEN pending.stream IS NOT NULL THEN 'pending'
                    WHEN head.kind IN ({_SETTLED}) THEN 'settled' ELSE 'archived' END AS state,
               CASE WHEN coalesce(pending.kind,head.kind) LIKE 'darwin.%' THEN 'darwin' ELSE 'lite' END AS resume_engine,
               parents.settled_turns,
               coalesce(titles.title,forks.name,imports.title,
                        substr({_display_prompt("first")},1,500),
                        substr({_display_prompt("pending")},1,500)) AS title,
               CASE WHEN pending.stream IS NOT NULL THEN substr({_display_prompt("pending")},1,900)
                    WHEN head.kind IN ({_SETTLED}) THEN substr(json_extract(head.body,'$.response'),1,900) END AS preview,
               forks.source_parent,forks.source_turn_id,imports.position AS import_position,imports.kind AS import_kind,titles.title_source
        FROM parents JOIN events head ON head.rowid=parents.latest
        LEFT JOIN events pending ON pending.rowid=parents.pending
        LEFT JOIN events first ON first.rowid=parents.first_settled
        LEFT JOIN forks ON forks.parent=parents.parent
        LEFT JOIN titles ON titles.parent=parents.parent
        LEFT JOIN imports ON imports.parent=parents.parent
        UNION ALL
        SELECT forks.parent,NULL,forks.position,forks.at,NULL,'forked',forks.guarded_engine,0,
               coalesce(titles.title,forks.name),
               NULL,forks.source_parent,forks.source_turn_id,NULL,NULL,titles.title_source
        FROM forks LEFT JOIN titles ON titles.parent=forks.parent
        WHERE NOT EXISTS (SELECT 1 FROM parents WHERE parents.parent=forks.parent)
        UNION ALL
        SELECT imports.parent,NULL,imports.position,imports.at,NULL,
               CASE imports.kind WHEN '{ARCHIVE_IMPORTED}' THEN 'imported' ELSE 'migrated' END,NULL,0,
               coalesce(titles.title,imports.title),imports.preview,NULL,NULL,imports.position,imports.kind,titles.title_source
        FROM imports LEFT JOIN titles ON titles.parent=imports.parent
        WHERE NOT EXISTS (SELECT 1 FROM parents WHERE parents.parent=imports.parent)
    )
"""
_STEERING_MATCHES = f"""
    UNION ALL
    SELECT turn.id,turn.parent,turn.position,turn.at,history_match(m.text,:query),NULL,NULL,NULL,m.position
    FROM coding_turn_steering m {DELIVERED_STEERING_JOINS}
    JOIN ordinary turn ON turn.id=m.turn_id AND turn.position=closed.rowid
    WHERE m.workspace=:workspace AND :role<>'assistant'
      AND turn.user_match IS NULL AND turn.assistant_match IS NULL
"""
_SEARCH = f"""
    , ordinary AS MATERIALIZED (
        SELECT turns.id,parent,position,turns.at,
               CASE WHEN :role<>'assistant' THEN history_match({_display_prompt("question")},:query)
                    END AS user_match,
               CASE WHEN :role<>'user' THEN history_match(json_extract(reply.body,'$.response'),:query)
                    END AS assistant_match,NULL AS title_match
        FROM turns JOIN events question ON question.rowid=turns.start JOIN events reply ON reply.rowid=turns.position
        WHERE state='settled' AND turns.at>=:since AND turns.at<:before
          AND (NOT :by_turn OR turns.position<:after)
        UNION ALL
        SELECT NULL,parent,position,at,NULL,NULL,history_match(name,:query)
        FROM forks WHERE NOT :by_turn AND :role='any' AND at>=:since AND at<:before
          AND NOT EXISTS (SELECT 1 FROM titles WHERE titles.parent=forks.parent)
        UNION ALL
        SELECT NULL,parent,position,at,NULL,NULL,history_match(title,:query)
        FROM titles WHERE NOT :by_turn AND :role='any' AND at>=:since AND at<:before
    ), excerpts AS MATERIALIZED (
        SELECT *,NULL AS tool_seq,NULL AS steering_position FROM ordinary
        UNION ALL
        SELECT m.id,m.parent,m.position,m.at,NULL,history_tool_match(json_extract(e.body,'$.text'),:query),NULL,e.seq,NULL
        FROM ordinary m JOIN events e ON e.stream=m.id AND e.rowid<m.position
        WHERE :role<>'user' AND m.user_match IS NULL AND m.assistant_match IS NULL
          AND ({TOOL_TEXT_EVENT}) AND EXISTS ({TOOL_TEXT_ATTEMPT})
        {{steering_matches}}
        UNION ALL
        SELECT NULL,l.parent,l.position,l.at,
               CASE WHEN json_extract(match.value,'$.role')='user'
                    THEN history_match(json_extract(match.value,'$.content'),:query) END,
               CASE WHEN json_extract(match.value,'$.role')='assistant'
                    THEN history_match(json_extract(match.value,'$.content'),:query) END,
               NULL,NULL,NULL
        FROM imports l JOIN events import ON import.rowid=l.position
        JOIN json_each(import.body,'$.history') match
          ON match.key=(
              SELECT max(row.key) FROM json_each(import.body,'$.history') row
              WHERE (:role='any' OR :role=json_extract(row.value,'$.role'))
                AND history_match(json_extract(row.value,'$.content'),:query) IS NOT NULL
          )
        WHERE NOT :by_turn AND l.at>=:since AND l.at<:before
    ), matches AS (
        SELECT *,row_number() OVER (PARTITION BY CASE WHEN :by_turn THEN id ELSE parent END
                                   ORDER BY position DESC,steering_position DESC,tool_seq DESC) AS rank
        FROM excerpts WHERE coalesce(user_match,assistant_match,title_match) IS NOT NULL
          AND (NOT :by_turn OR id IS NOT NULL)
    )
    SELECT summaries.*,matches.position AS sort_position,
           matches.id AS match_turn_id,matches.at AS matched_at,matches.tool_seq AS match_tool_seq,
           matches.steering_position AS match_steering_position,
           coalesce(matches.user_match,matches.assistant_match,matches.title_match) AS excerpt,
           CASE WHEN matches.user_match IS NOT NULL THEN 'user'
                WHEN matches.assistant_match IS NOT NULL THEN 'assistant' ELSE 'title' END AS role
    FROM summaries JOIN matches ON matches.parent=summaries.session_id AND matches.rank=1
    WHERE matches.position<:after ORDER BY sort_position DESC LIMIT :limit
"""
_LIST = """
    SELECT *,position AS sort_position FROM summaries WHERE position<:after
    AND (NOT :pending_only OR state='pending')
    AND updated_at>=:since AND updated_at<:before ORDER BY sort_position DESC LIMIT :limit
"""
_PARENT_SNAPSHOT = f"""
    SELECT * FROM (
        SELECT e.rowid AS position,e.stream,e.seq,e.digest FROM (SELECT s.id {_MIXED_SCOPE} AND s.parent=:parent) scoped
        JOIN events e ON e.stream=scoped.id AND e.kind IN ({_VISIBLE})
        UNION ALL
        SELECT e.rowid AS position,e.stream,e.seq,e.digest FROM streams s
        JOIN events e ON e.stream=s.id
        WHERE s.workspace=:workspace AND s.parent=:parent AND {_CATALOG_EVENTS}
    )
"""
_CURSOR_FIELDS = {"version", "scope", "through", "digest", "after"}
_TOOL_TEXT_CHARS = 4_000
_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


@dataclass(frozen=True)
class SessionSelection:
    session_id: str
    turn_id: str | None
    draft: str = field(default="", repr=False)
    required_check_override: RequiredCheckOverride = field(default=None, repr=False, compare=False)
    engine: str | None = None
    swarm_grant: TerminalSwarmGrant | None = field(default=None, repr=False, compare=False)


class UnknownRecordedSession(ValueError):
    """The session ID does not identify a recorded conversation in this workspace."""


def _title_stream(workspace: str, parent: str) -> str:
    return "session-title:" + contract_digest({"workspace": workspace, "parent": parent})


def read_session_title(journal, workspace: str, parent: str) -> str | None:
    """Read the operator's current title for this workspace and conversation."""
    try:
        with journal.transaction() as db:
            row = db.execute(
                """SELECT json_extract(body,'$.title') AS title FROM events
                   WHERE stream=? AND kind='session.title' ORDER BY seq DESC LIMIT 1""",
                (_title_stream(workspace, parent),),
            ).fetchone()
            return row["title"] if row is not None else None
    except (FileNotFoundError, UninitializedJournal):
        return None


def _validated_title(title: str) -> str:
    title = title.strip()
    if not 1 <= len(title) <= 200 or _CONTROL.search(title) or any(c in title for c in "\t\r\n\u2028\u2029"):
        raise ValueError("A title must be a single line of 1 to 200 characters.")
    return title


def set_session_title(journal, workspace: str, parent: str, title: str) -> str:
    """Save a title revision alongside history without changing the saved model context."""
    title = _validated_title(title)
    stream = _title_stream(workspace, parent)
    with journal.transaction(write=True) as db:
        latest = db.execute(
            """SELECT seq,json_extract(body,'$.title') AS title,json_extract(body,'$.source') AS source FROM events
               WHERE stream=? ORDER BY seq DESC LIMIT 1""", (stream,),
        ).fetchone()
        if latest is None or latest["title"] != title or latest["source"] == "generated":
            journal.append_in_transaction(
                db, stream=stream, workspace=workspace, parent=parent, category=_TITLE_CATEGORY,
                expected_tail=latest["seq"] if latest is not None else 0,
                command=uuid4().hex, kind="session.title", body={"title": title},
            )
    return title


def claim_generated_title(journal, workspace: str, parent: str, turn_id: str) -> str | None:
    """Reserve a single attempt and return a bounded excerpt of the settled opening prompt."""
    stream = _title_stream(workspace, parent)
    with journal.transaction(write=True) as db:
        if db.execute("SELECT 1 FROM streams WHERE id=?", (stream,)).fetchone() is not None:
            return None
        if _has_inherited_title(db, workspace, parent):
            return None
        first = db.execute(f"""
            SELECT s.id,substr(json_extract(opening.body,'$.display_prompt'),1,2048) AS prompt
            {_LITE_SCOPE} AND s.parent=:parent
              AND EXISTS (
                  SELECT 1 FROM events e WHERE e.stream=s.id AND e.kind='turn.closed'
                    AND length(json_extract(e.body,'$.response')) > 0
                    AND json_extract(e.body,'$.response_validation.reason') IS NULL
                    AND json_extract(e.body,'$.tool_stop') IS NULL
                    AND coalesce(json_extract(e.body,'$.output_truncated'),0)=0
                    AND coalesce(json_extract(e.body,'$.required_check.status'),'passed')='passed'
              )
            ORDER BY opening.rowid LIMIT 1
        """, {"workspace": workspace, "parent": parent}).fetchone()
        if first is None or first["id"] != turn_id or not first["prompt"] or not first["prompt"].strip():
            return None
        journal.append_in_transaction(
            db, stream=stream, workspace=workspace, parent=parent, category=_TITLE_CATEGORY,
            expected_tail=0, command="generate", kind="session.title.requested", body={"turn": turn_id},
        )
        return first["prompt"].encode("utf-8")[:2048].decode("utf-8", errors="ignore")


def _has_inherited_title(db, workspace: str, parent: str) -> bool:
    return db.execute("""
        SELECT 1 FROM streams s JOIN events e ON e.stream=s.id
        WHERE s.workspace=? AND s.parent=? AND (
            (s.category=? AND e.kind='fork.completed') OR (s.category=? AND e.kind='legacy.imported')
            OR (s.category=? AND e.kind=?)
        ) LIMIT 1
    """, (workspace, parent, FORK_CATEGORY, LEGACY_CATEGORY, ARCHIVE_CATEGORY, ARCHIVE_IMPORTED)).fetchone() is not None


def publish_generated_title(journal, workspace: str, parent: str, turn_id: str, title: str) -> None:
    title = _validated_title(title)
    stream = _title_stream(workspace, parent)
    with journal.transaction(write=True) as db:
        eligible = db.execute("""
            SELECT 1 FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.id=? AND s.tail=1 AND e.kind='session.title.requested' AND json_extract(e.body,'$.turn')=?
        """, (stream, turn_id)).fetchone()
        if eligible is not None and not _has_inherited_title(db, workspace, parent):
            journal.append_in_transaction(
                db, stream=stream, workspace=workspace, parent=parent, category=_TITLE_CATEGORY,
                expected_tail=1, command="publish", kind="session.title",
                body={"title": title, "source": "generated", "turn": turn_id},
            )


def _compact(value: str | None, size: int) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(_CONTROL.sub("", value).split())
    return f"{text[:size - 1]}…" if len(text) > size else text


def _match(value: str | None, query: str) -> str | None:
    if not isinstance(value, str):
        return None
    folded = value.casefold()
    start = folded.find(query)
    if start < 0:
        return None
    if len(folded) != len(value):
        # Case folding can expand a codepoint, for example ß to ss.
        for index, char in enumerate(value):
            start -= len(char.casefold())
            if start < 0:
                start = index
                break
    head = max(0, start - 40)
    return _compact(("…" if head else "") + value[head:head + 221], 220)


def _day(value: str | None, default: str) -> str:
    if value is None:
        return default
    try:
        if date.fromisoformat(value).isoformat() == value:
            return value
    except ValueError:
        pass
    raise ValueError("History dates must use YYYY-MM-DD in UTC")


def _cursor_data(token: str, scope: str) -> dict:
    if not 1 <= len(token) <= 512:
        raise ValueError("Invalid history cursor")
    try:
        value = json.loads(base64.b64decode(token, altchars=b"-_", validate=True))
        if (
            value.keys() != _CURSOR_FIELDS or value["version"] != 1 or value["scope"] != scope
            or type(value["through"]) is not int or type(value["after"]) is not int
            or not 0 < value["after"] <= value["through"] < 2**63 - 1
            or not isinstance(value["digest"], str) or not re.fullmatch(r"[a-f0-9]{64}", value["digest"])
        ):
            raise ValueError
    except (AttributeError, TypeError, ValueError, RecursionError, binascii.Error) as exc:
        raise ValueError("Invalid history cursor for this workspace and query") from exc
    return value


def _snapshot_digest(snapshot) -> str:
    return contract_digest(dict(snapshot))


def _encode_cursor(scope: str, snapshot, position: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({
        "version": 1, "scope": scope, "through": snapshot["position"],
        "digest": _snapshot_digest(snapshot), "after": position,
    }, separators=(",", ":")).encode()).decode()


def _summary(row) -> dict:
    value = dict(row)
    value.pop("position")
    value.pop("sort_position", None)
    if value.get("resume_engine") is None:
        value.pop("resume_engine", None)
    if value.get("title_source") is None:
        value.pop("title_source", None)
    value.pop("import_position", None)
    if kind := value.pop("import_kind", None):
        value["imported" if kind == ARCHIVE_IMPORTED else "migrated"] = True
    for key in ("match_tool_seq", "match_steering_position"):
        if value.get(key) is None:
            value.pop(key, None)
    if value["source_turn_id"] is None:
        value.pop("source_turn_id")
        value.pop("source_parent")
    value["title"] = _compact(value["title"], 100) or "Conversation without a settled prompt"
    value["preview"] = _compact(value["preview"], 220)
    return value


def session_search_args(arguments: str | None) -> tuple[str | None, bool, bool]:
    terms = (arguments or "").strip().split(maxsplit=1)
    if terms and terms[0].casefold() == "--pending":
        if len(terms) != 1:
            raise ValueError("Use /sessions --pending without search text.")
        return None, False, True
    if terms[:1] == ["--turns"]:
        return (terms[1] if len(terms) > 1 else None), True, False
    return (arguments or "").strip() or None, False, False


def has_pending_workspace_conversation(journal, workspace: str) -> bool:
    try:
        with journal.transaction() as db:
            row = db.execute(f"""SELECT 1 {_MIXED_SCOPE} AND NOT EXISTS (
                SELECT 1 FROM events e WHERE e.stream=s.id AND e.kind IN ({_TERMINAL})
            ) LIMIT 1""", {"workspace": workspace}).fetchone()
            return row is not None
    except (FileNotFoundError, UninitializedJournal):
        return False


def workspace_conversation_status(journal, workspace: str) -> dict:
    """Summarize conversations and headless work from one local journal snapshot."""
    statement = _TURNS + """
        SELECT session_id, latest_turn_id, resume_turn_id, state, updated_at,
               count(*) OVER () AS conversations,
               count(CASE WHEN state='pending' THEN 1 END) OVER () AS pending_conversations
        FROM summaries ORDER BY position DESC
    """
    report = {"workspace": workspace, "conversations": 0, "pending_conversations": 0,
              "latest": None, "latest_pending": None, "headless": _empty_headless_status()}
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            rows = db.execute(statement, {"workspace": workspace, "parent": None, "through": 2**63 - 1})
            first = rows.fetchone()
            if first is not None:
                for key in ("conversations", "pending_conversations"):
                    report[key] = first[key]
                report["latest"] = _status_conversation(first)
                if report["pending_conversations"]:
                    pending = first if first["state"] == "pending" else next(
                        row for row in rows if row["state"] == "pending"
                    )
                    report["latest_pending"] = _status_conversation(pending)
            rows.close()
            report["headless"] = _headless_workspace_status(db, journal, workspace)
    except (FileNotFoundError, UninitializedJournal):
        pass
    return report


def _status_conversation(row) -> dict:
    return {key: row[key] for key in ("session_id", "latest_turn_id", "resume_turn_id", "state", "updated_at")}


_HEADLESS_STATUS_LIMIT = 5
_HEADLESS_TERMINAL = "('turn.closed','turn.archived','turn.cancelled','darwin.completed','darwin.abandoned')"


def _empty_headless_status():
    return {"turns": 0, "pending_turns": 0, "latest": None, "latest_finished": None, "pending": []}


def workspace_headless_status(journal, workspace: str) -> dict:
    """Read the standalone turn queue without scanning interactive conversations."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return _headless_workspace_status(db, journal, workspace)
    except (FileNotFoundError, UninitializedJournal):
        return _empty_headless_status()


def _headless_workspace_status(db, journal, workspace: str) -> dict:
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_recording import DARWIN_RECORDING
    from wairu.sessions.turn_recovery import describe_recovery_phase, turn_recovery_in

    rows = db.execute(f"""
        WITH headless AS MATERIALIZED (
            SELECT s.id, head.rowid AS position, head.at AS updated_at,
                   CASE WHEN s.category='coding' THEN 'lite' ELSE 'darwin' END AS engine,
                   CASE WHEN head.kind IN {_HEADLESS_TERMINAL} THEN 0 ELSE NOT EXISTS (
                SELECT 1 FROM events terminal WHERE terminal.stream=s.id
                AND terminal.kind IN {_HEADLESS_TERMINAL}
            ) END AS pending
            FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            JOIN events head ON head.stream=s.id AND head.seq=s.tail
            WHERE s.workspace=? AND s.parent='' AND (
                (s.category='coding' AND opening.kind='turn.opened') OR
                (s.category=? AND opening.kind='darwin.opened')
            )
        ), ranked AS (
            SELECT *, count(*) OVER () AS turns, sum(pending) OVER () AS pending_turns,
                   row_number() OVER (ORDER BY position DESC) AS recent,
                   row_number() OVER (PARTITION BY pending ORDER BY position DESC) AS pending_rank
            FROM headless
        )
        SELECT * FROM ranked WHERE recent=1 OR (pending AND pending_rank<=?)
            OR (NOT pending AND pending_rank=1) ORDER BY recent
    """, (workspace, DARWIN_RECORDING, _HEADLESS_STATUS_LIMIT)).fetchall()
    if not rows:
        return _empty_headless_status()

    entries = []
    for row in rows:
        entry = {"turn_id": row["id"], "updated_at": row["updated_at"], "engine": row["engine"]}
        try:
            if row["engine"] == "darwin":
                recovery, status = _headless_darwin_status_in(db, journal, workspace, row)
            else:
                turn = CodingReceipts(journal, workspace, row["id"])
                turn.load_in(db)
                recovery = turn_recovery_in(
                    db, turn, live=bool(row["pending"] and turn.claimed()),
                    include_spending=False, include_repair_followup=True,
                )
                status = describe_recovery_phase(recovery)
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
            entry.update(phase="unavailable", status="Saved turn could not be verified")
        else:
            active = recovery["coordinator_active"]
            action = "watch" if active else "recovery"
            entry.update(phase=recovery["phase"], status=status,
                         through_seq=recovery["through_seq"], coordinator_active=active,
                         command=f"wairu turn {action} {row['id']}")
            if route := recovery.get("recorded_route"):
                entry["recorded_route"] = route
            if check := recovery.get("required_check"):
                entry["required_check"] = check["status"]
            for key in ("repair_attempt", "repair_followup", "private_council"):
                if value := recovery.get(key):
                    entry[key] = value
        entries.append(entry)
    paired = list(zip(rows, entries, strict=True))
    return {"turns": rows[0]["turns"], "pending_turns": rows[0]["pending_turns"], "latest": entries[0],
            "latest_finished": next((entry for row, entry in paired if not row["pending"]), None),
            "pending": [entry for row, entry in paired if row["pending"]]}


def _headless_darwin_status_in(db, journal, workspace, row):
    from wairu.sessions.darwin_recording import load_darwin_turn_in
    from wairu.sessions.private_council import darwin_council_recovery_in
    from wairu.sessions.required_check import required_check_failed
    from wairu.sessions.turn_recovery import private_council_phase

    recording = load_darwin_turn_in(db, journal, workspace, row["id"], parent="", include_headless=True)
    if recording is None:
        raise ValueError("Darwin turn is no longer available")
    snapshot = recording.status()
    active = bool(row["pending"] and recording.writer.claimed())
    if snapshot["state"] == "completed":
        incomplete = (required_check_failed(snapshot.get("required_check"))
                      or (snapshot.get("required_edits") or {}).get("status") == "missing")
        phase, status = "closed", "Turn closed · verification incomplete" if incomplete else "Turn closed"
    elif snapshot["state"] == "abandoned":
        phase, status = "archived", "Turn abandoned"
    elif snapshot.get("paused"):
        phase, status = "paused", "Turn paused"
    elif snapshot.get("pending_question"):
        phase, status = "question", "Waiting for an operator answer"
    elif snapshot.get("pending_approval"):
        phase, status = "approval", "Tool approval pending"
    elif snapshot.get("pending_provider_at") is not None:
        phase, status = "provider", "Model request in progress" if active else "Provider reply unconfirmed"
    elif snapshot.get("pending_verifier"):
        phase, status = "verifier", "Required shell check pending"
    elif (recording.extra.get("darwin_effect") or {}).get("state") in {"started", "unknown"}:
        phase, status = "effects", "Tool work in progress" if active else "Tool outcome unconfirmed"
    else:
        phase, status = "ready", "Coordinator active" if active else "Inspect the latest receipt"
    route = {"pool": pool} if (pool := snapshot.get("parent_pool")) else {
        key: snapshot[key] for key in ("provider", "model") if snapshot.get(key)
    }
    council = darwin_council_recovery_in(db, recording, active=active, continuing=bool(row["pending"]))
    if phase == "effects":
        status = private_council_phase(council) or status
    return {
        "phase": phase, "coordinator_active": active, "through_seq": snapshot["through_seq"],
        "required_check": snapshot.get("required_check"),
        "recorded_route": route,
        **({"private_council": council} if council else {}),
    }, status


def workspace_conversation_rows(report: dict) -> list[tuple[str, str]]:
    rows = [
        ("Workspace", _CONTROL.sub("", report["workspace"])),
        ("Recorded conversations", str(report["conversations"])),
        ("Conversations with pending turns", str(report["pending_conversations"])),
    ]
    if latest := report["latest"]:
        rows.append(("Latest conversation", f"{_CONTROL.sub('', latest['session_id'])} · {latest['state']}"))
    if pending := report["latest_pending"]:
        turn = _CONTROL.sub("", pending["resume_turn_id"])
        rows.append(("Turn in latest pending conversation", turn))
        rows.append(("Reopen pending turn", f"wairu run --resume-turn {turn}"))
    headless = report["headless"]
    rows.append(("Recorded headless turns", str(headless["turns"])))
    pending = headless["pending"]
    count = headless["pending_turns"]
    rows.append(("Pending headless turns", f"{count} · showing {len(pending)}" if count > len(pending) else str(count)))
    if latest := headless["latest"]:
        from wairu.sessions.turn_recovery import private_council_recovery_rows, recorded_route_row, repair_recovery_rows

        entries = [latest, *(row for row in pending if row["turn_id"] != latest["turn_id"])]
        finished = headless.get("latest_finished")
        if finished and finished["turn_id"] != latest["turn_id"]:
            entries.append(finished)
        for entry in entries:
            ident = _CONTROL.sub("", entry["turn_id"])
            if entry is latest:
                label = "Latest headless turn"
            elif entry is finished:
                label = "Latest finished headless turn"
            else:
                label = "Pending headless turn"
            detail = [ident, entry["status"]]
            if entry.get("engine") == "darwin":
                detail.insert(1, "Darwin")
            if route := entry.get("recorded_route"):
                detail.append(recorded_route_row(route)[1])
            if check := entry.get("required_check"):
                detail.append(f"verification {check}")
            rows.append((label, " · ".join(detail)))
            rows.extend(repair_recovery_rows(entry))
            rows.extend(private_council_recovery_rows(entry))
            if command := entry.get("command"):
                rows.append(("Watch headless turn" if entry["coordinator_active"] else "Inspect headless turn", command))
    return rows


def browse_sessions(journal, workspace: str, *, query: str | None = None, role: str = "any",
                    since: str | None = None, before: str | None = None, cursor: str | None = None,
                    limit: int = 20, by_turn: bool = False, pending_only: bool = False) -> dict:
    """Page through recorded conversations or exact matches in settled turns."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("History page size must be between 1 and 100")
    query = query.strip() if query is not None else None
    if role not in {"any", "user", "assistant"} or (query is None and role != "any"):
        raise ValueError("Search role must be any, user or assistant")
    if query is not None and not 1 <= len(query) <= 160:
        raise ValueError("History query must contain between 1 and 160 characters")
    if pending_only and (query is not None or by_turn):
        raise ValueError("List pending conversations without a history search.")
    if by_turn and query is None:
        if cursor is not None:
            raise ValueError("A turn search cursor requires its original query")
        return {"sessions": [], "next_cursor": None}
    args = {"workspace": workspace, "query": query.casefold() if query else None, "role": role,
            "since": _day(since, ""), "before": _day(before, "~")}
    if args["since"] >= args["before"]:
        raise ValueError("History start date must precede the end date")
    scope = contract_digest({**args, "view": "mixed-conversation", **({"by_turn": True} if by_turn else {}),
                             **({"pending_only": True} if pending_only else {})})
    pinned = _cursor_data(cursor, scope) if cursor is not None else None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if pinned:
                snapshot = db.execute(f"{_SNAPSHOT} WHERE position=:pinned",
                                      {"workspace": workspace, "pinned": pinned["through"]}).fetchone()
                if snapshot is None or _snapshot_digest(snapshot) != pinned["digest"]:
                    raise ValueError("History changed. Start a new search.")
            else:
                snapshot = db.execute(f"{_SNAPSHOT} ORDER BY position DESC LIMIT 1", args).fetchone()
            if snapshot is None:
                return {"sessions": [], "next_cursor": None}
            db.create_function("history_match", 2, _match, deterministic=True)
            db.create_function("history_tool_match", 2, lambda text, term: _match(visible_tool_text(text), term),
                               deterministic=True)
            if query is not None:
                steering_matches = _STEERING_MATCHES if role != "assistant" and has_steering_inbox(db) else ""
                statement = _SEARCH.format(steering_matches=steering_matches)
            else:
                statement = _LIST
            rows = db.execute(_TURNS + statement, {
                **args, "parent": None, "through": snapshot["position"],
                "after": pinned["after"] if pinned else snapshot["position"] + 1, "limit": limit + 1,
                "by_turn": by_turn, "pending_only": pending_only,
            }).fetchall()
    except (FileNotFoundError, UninitializedJournal) as exc:
        if pinned:
            raise ValueError("History changed. Start a new search.") from exc
        return {"sessions": [], "next_cursor": None}
    next_cursor = _encode_cursor(scope, snapshot, rows[limit - 1]["sort_position"]) if len(rows) > limit else None
    return {"sessions": [_summary(row) for row in rows[:limit]], "next_cursor": next_cursor}


def show_session(journal, workspace: str, parent: str, *, limit: int = 8, cursor: str | None = None,
                 at_turn: str | None = None) -> dict:
    """Read the newest settled turns or an older page at the original snapshot."""
    if type(limit) is not int or not 0 <= limit <= 50:
        raise ValueError("History detail limit must be between 0 and 50")
    if cursor is not None and not limit:
        raise ValueError("A transcript cursor requires a positive page size")
    if at_turn is not None and (cursor is not None or not limit):
        raise ValueError("An anchored transcript requires a positive page size and no cursor")
    args = {"workspace": workspace, "parent": parent}
    scope = contract_digest({**args, "view": "mixed-settled-transcript"})
    pinned = _cursor_data(cursor, scope) if cursor is not None else None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if pinned:
                snapshot = db.execute(f"{_PARENT_SNAPSHOT} WHERE position=:pin", {**args, "pin": pinned["through"]}).fetchone()
                if snapshot is None or _snapshot_digest(snapshot) != pinned["digest"]:
                    raise ValueError("History changed. Open the latest transcript again.")
            else:
                snapshot = db.execute(f"{_PARENT_SNAPSHOT} ORDER BY position DESC LIMIT 1", args).fetchone()
            if snapshot is None:
                raise UnknownRecordedSession("Unknown recorded session in this workspace")
            through = snapshot["position"]
            args.update(through=through, after=pinned["after"] if pinned else through + 1, limit=limit + 1)
            if at_turn is not None:
                anchor = db.execute(_TURNS + "SELECT position FROM turns WHERE id=:anchor AND state='settled'",
                                    {**args, "anchor": at_turn}).fetchone()
                if anchor is None:
                    raise ValueError("No settled turn at that address in this conversation")
                args["after"] = anchor["position"] + 1
            summary = db.execute(_TURNS + "SELECT * FROM summaries", args).fetchone()
            if summary is not None:
                rows = db.execute(_TURNS + f"""
                    SELECT turns.id AS turn_id,turns.at AS settled_at,turns.position AS position,
                           substr({_display_prompt("question")},1,4000) AS prompt,
                           substr(json_extract(reply.body,'$.response'),1,4000) AS response,
                           length({_display_prompt("question")}) AS prompt_chars,
                           length(json_extract(reply.body,'$.response')) AS response_chars,
                           CASE WHEN question.kind='darwin.opened' THEN 'darwin' ELSE 'lite' END AS engine,
                           {_reply_outcome_columns("reply")}
                    FROM turns JOIN events question ON question.rowid=turns.start
                    JOIN events reply ON reply.rowid=turns.position
                    WHERE state='settled' AND turns.position<:after ORDER BY turns.position DESC LIMIT :limit
                """, args).fetchall() if limit else ()
                selected = [_reply_row(row) for row in reversed(rows[:limit])]
                steering = delivered_steering(db, workspace, [row["turn_id"] for row in selected])
                _attach_tool_previews(db, workspace, selected, through)
                next_cursor = _encode_cursor(scope, snapshot, rows[limit - 1]["position"]) if len(rows) > limit else None
                for row in selected:
                    row.pop("position")
                    for field in _REPLY_OUTCOME_FIELDS:
                        if row[field] is None:
                            row.pop(field)
                    if messages := steering.get(row["turn_id"]):
                        row["steering"] = messages
                result = {**_summary(summary), "turns": selected, "next_cursor": next_cursor}
                if summary["import_position"] is not None:
                    imported = json.loads(db.execute(
                        "SELECT body FROM events WHERE rowid=?", (summary["import_position"],),
                    ).fetchone()[0])
                    if summary["import_kind"] == ARCHIVE_IMPORTED:
                        result["archive"] = imported["archive"]
                        history_key = "archive_history"
                    else:
                        result["legacy"] = {
                            key: imported[key] for key in ("source_session", "messages", "legacy_counters",
                                                          "unsettled_messages_omitted", "historical_effects")
                        }
                        if harness := imported["scope"].get("harness"):
                            result["legacy"].update(source_harness=harness, source_format=imported["scope"]["format"])
                        history_key = "legacy_history"
                    if limit and next_cursor is None:
                        result[history_key] = [
                            {**row, "content": row["content"][:4000]} for row in imported["history"][-(limit * 2):]
                        ]
                return result
    except (FileNotFoundError, UninitializedJournal):
        pass
    raise UnknownRecordedSession("Unknown recorded session in this workspace")


def _attach_tool_previews(db, workspace, rows, through):
    by_turn = {row["turn_id"]: row for row in rows}
    remaining = dict.fromkeys(by_turn, _TOOL_TEXT_CHARS)
    for turn, message in iter_settled_tool_texts(db, workspace, list(by_turn), through=through):
        row = by_turn[turn]
        if remaining[turn]:
            text = message["text"][:remaining[turn]]
            row.setdefault("tool_texts", []).append({**message, "text": text, "text_chars": len(message["text"])})
            remaining[turn] -= len(text)
        else:
            row["tool_texts_omitted"] = row.get("tool_texts_omitted", 0) + 1


_REPLY_OUTCOME_FIELDS = (
    "response_validation_reason", "tool_stop", "tool_round_limit_reached", "output_truncated", "truncated_tool_stream",
)


def _reply_outcome_columns(source):
    return f"""
        json_extract({source}.body,'$.response_validation.reason') AS response_validation_reason,
        json_extract({source}.body,'$.tool_stop') AS tool_stop,
        json_extract({source}.body,'$.tool_round_limit_reached') AS tool_round_limit_reached,
        CASE WHEN json_type({source}.body,'$.output_truncated')='true' THEN 1 END AS output_truncated,
        CASE WHEN json_type({source}.body,'$.truncated_tool_stream')='true' THEN 1 END AS truncated_tool_stream,
        json_extract({source}.body,'$.required_check') AS required_check,
        json_extract({source}.body,'$.spec_verification') AS spec_verification
    """


def _reply_row(row):
    reply = dict(row)
    for key in ("required_check", "spec_verification"):
        if value := reply.pop(key):
            reply[key] = json.loads(value)
    return reply


def select_session(journal, workspace: str, parent: str) -> SessionSelection:
    row = show_session(journal, workspace, parent, limit=0)
    return SessionSelection(row["session_id"], row["resume_turn_id"], engine=row.get("resume_engine"))


def latest_settled_history(journal, workspace: str, parent: str, session_id: str) -> dict | None:
    """Return the last verified model history prefix for this conversation binding."""
    try:
        with journal.transaction() as db:
            row = db.execute(f"""
                SELECT json_extract(attempt.body,'$.fork_boundary') AS boundary
                FROM streams s
                JOIN events opening ON opening.stream=s.id AND opening.seq=1
                JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
                JOIN events attempt ON attempt.stream=s.id AND attempt.seq=(
                    SELECT e.seq FROM events e WHERE e.stream=s.id AND e.seq<closing.seq
                        AND e.kind IN ('attempt.settled','attempt.reconciled') ORDER BY e.seq DESC LIMIT 1
                )
                WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
                    AND json_extract(opening.body,'$.llmcore_session_id')=?
                    AND json_extract(closing.body,'$.session_id')=?
                    AND json_type(attempt.body,'$.fork_boundary')='object'
                ORDER BY closing.rowid DESC LIMIT 1
            """, (workspace, parent, session_id, session_id)).fetchone()
    except (FileNotFoundError, UninitializedJournal):
        return None
    return json.loads(row["boundary"]) if row else None


def recorded_display_turns(journal, workspace: str, parent: str, session_id: str | None, *,
                           before_turn=None, include_tool_texts=True, limit=-1) -> list[dict]:
    """Read settled operator messages for a parent or one of its native sessions."""
    scope = {"workspace": workspace, "parent": parent, "session": session_id}
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            before = None
            if before_turn is not None:
                anchor = db.execute(f"""
                    SELECT opening.rowid {_MIXED_SCOPE} AND s.parent=:parent AND s.id=:anchor
                      AND (opening.kind='darwin.opened' OR :session IS NULL
                           OR json_extract(opening.body,'$.llmcore_session_id')=:session)
                """, {**scope, "anchor": before_turn}).fetchone()
                if anchor is None:
                    return []
                before = anchor[0]
            rows = db.execute(f"""
                SELECT s.id AS turn_id, opening.at AS asked_at, closing.at AS answered_at,
                       json_extract(opening.body,'$.display_prompt') AS prompt,
                       json_type(opening.body,'$.background_reply') IS NOT NULL AS background,
                       json_extract(closing.body,'$.response') AS response,
                       {_reply_outcome_columns("closing")}
                FROM streams s
                JOIN events opening ON opening.stream=s.id AND opening.seq=1
                JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
                WHERE s.workspace=:workspace AND s.parent=:parent AND {INTERACTIVE_TURN}
                  AND (:session IS NULL OR (json_extract(opening.body,'$.llmcore_session_id')=:session
                       AND json_extract(closing.body,'$.session_id')=:session))
                  AND json_type(opening.body,'$.display_prompt')='text'
                  AND json_type(closing.body,'$.response')='text'
                  AND (:before IS NULL OR closing.rowid<:before)
                ORDER BY opening.rowid LIMIT :limit
            """, {**scope, "before": before, "limit": limit}).fetchall()
            turns = [row["turn_id"] for row in rows]
            steering = delivered_steering(db, workspace, turns)
            tool_texts = settled_tool_texts(db, workspace, turns) if include_tool_texts else {}
            return [{**_reply_row(row), "steering": steering.get(row["turn_id"], ()),
                     "tool_texts": tool_texts.get(row["turn_id"], ())} for row in rows]
    except (FileNotFoundError, UninitializedJournal):
        return []


def recorded_transcript_ranges(journal, workspace: str, parent: str, session_id: str) -> list[dict]:
    """Find closed operator turns with saved native reply boundaries in this store."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            rows = db.execute(f"""
                SELECT s.id AS turn_id, opening.at AS asked_at, closing.at AS answered_at,
                       json_extract(opening.body,'$.history.count') AS start,
                       json_extract(opening.body,'$.display_prompt') AS prompt,
                       json_type(opening.body,'$.background_reply') IS NOT NULL AS background,
                       json_extract(closing.body,'$.response') AS response,
                       {_reply_outcome_columns("closing")},
                       json_extract(attempt.body,'$.fork_boundary.count') AS end,
                       json_extract(attempt.body,'$.fork_boundary.assistant_id') AS assistant_id,
                       json_extract(attempt.body,'$.fork_boundary.digest') AS digest,
                       json_extract(attempt.body,'$.fork_boundary.storage') AS storage,
                       json_extract(attempt.body,'$.text') AS native_answer
                FROM streams s
                JOIN events opening ON opening.stream=s.id AND opening.seq=1
                JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
                JOIN events attempt ON attempt.stream=s.id AND attempt.seq=(
                    SELECT e.seq FROM events e WHERE e.stream=s.id AND e.seq<closing.seq
                        AND e.kind IN ('attempt.settled','attempt.reconciled') ORDER BY e.seq DESC LIMIT 1
                )
                WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
                    AND json_extract(opening.body,'$.llmcore_session_id')=?
                    AND json_extract(closing.body,'$.session_id')=?
                    AND json_type(attempt.body,'$.fork_boundary')='object'
                ORDER BY opening.rowid
            """, (workspace, parent, session_id, session_id))
            ranges = [_reply_row(row) for row in rows]
            turns = [row["turn_id"] for row in ranges]
            steering = delivered_steering(db, workspace, turns)
            tool_texts = settled_tool_texts(db, workspace, turns)
            for turn in ranges:
                if text := tool_texts.get(turn["turn_id"]):
                    turn["tool_texts"] = text
                if messages := steering.get(turn["turn_id"]):
                    turn["steering"] = messages
            return ranges
    except (FileNotFoundError, UninitializedJournal):
        return []
