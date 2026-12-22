"""Append-order index over recorded interactive turns in a workspace."""

_INDEX = "coding_conversation_events"
_MIXED_INDEX = "mixed_conversation_events"
INTERACTIVE_DARWIN_RECORDING = "darwin-interactive"
INTERACTIVE_TURN = """
    s.category='coding' AND s.parent<>'' AND opening.kind='turn.opened'
    AND json_extract(opening.body,'$.parent_session')=s.parent
"""
MIXED_INTERACTIVE_TURN = f"""(({INTERACTIVE_TURN}) OR (
    s.category='{INTERACTIVE_DARWIN_RECORDING}' AND s.parent<>'' AND opening.kind='darwin.opened'
))"""


def pending_interactive_in(db, workspace, parent, *, include_darwin=False):
    row = db.execute(
        """SELECT id FROM streams WHERE workspace=? AND parent=? AND category='coding'
           AND EXISTS(SELECT 1 FROM events WHERE stream=streams.id AND kind='turn.opened')
           AND NOT EXISTS(SELECT 1 FROM events WHERE stream=streams.id
                          AND kind IN ('turn.closed', 'turn.archived'))
           LIMIT 1""",
        (workspace, parent),
    ).fetchone()
    if row:
        return row["id"]
    return pending_interactive_darwin_in(db, workspace, parent) if include_darwin else None


def pending_interactive_darwin_in(db, workspace, parent):
    row = db.execute(
        """SELECT id FROM streams WHERE workspace=? AND parent=? AND category=?
           AND EXISTS(SELECT 1 FROM events WHERE stream=streams.id AND seq=1 AND kind='darwin.opened')
           AND NOT EXISTS(SELECT 1 FROM events WHERE stream=streams.id
                          AND kind IN ('darwin.completed', 'darwin.abandoned'))
           ORDER BY rowid DESC LIMIT 1""",
        (workspace, parent, INTERACTIVE_DARWIN_RECORDING),
    ).fetchone()
    return row["id"] if row else None


def has_conversation_index(db, *, include_darwin=False):
    table = _MIXED_INDEX if include_darwin else _INDEX
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (table,),
    ).fetchone() is not None


def install_conversation_index(db):
    """Backfill once, then index admissions and appends in the writer's transaction."""
    _install_index(db, include_darwin=False)
    _install_index(db, include_darwin=True)


def _install_index(db, *, include_darwin):
    if has_conversation_index(db, include_darwin=include_darwin):
        return
    table, predicate = (_MIXED_INDEX, MIXED_INTERACTIVE_TURN) if include_darwin else (_INDEX, INTERACTIVE_TURN)
    trigger = "index_mixed_conversation_event" if include_darwin else "index_coding_conversation_event"
    db.execute(f"""
        CREATE TABLE {table} (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, position INTEGER NOT NULL,
            stream TEXT NOT NULL, seq INTEGER NOT NULL,
            PRIMARY KEY (workspace,parent,position)
        ) WITHOUT ROWID
    """)
    db.execute(f"""
        INSERT INTO {table} (workspace,parent,position,stream,seq)
        SELECT s.workspace,s.parent,
               row_number() OVER (PARTITION BY s.workspace,s.parent ORDER BY e.rowid),
               e.stream,e.seq
        FROM streams s
        JOIN events opening ON opening.stream=s.id AND opening.seq=1
        JOIN events e ON e.stream=s.id
        WHERE {predicate}
    """)
    db.execute(f"""
        CREATE TRIGGER {trigger} AFTER INSERT ON events
        BEGIN
            INSERT INTO {table} (workspace,parent,position,stream,seq)
            SELECT s.workspace,s.parent,
                   COALESCE((SELECT max(i.position) FROM {table} i
                             WHERE i.workspace=s.workspace AND i.parent=s.parent),0)+1,
                   new.stream,new.seq
            FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.id=new.stream AND {predicate};
        END
    """)


def conversation_parent(db, workspace, anchor, *, include_darwin=False):
    predicate = MIXED_INTERACTIVE_TURN if include_darwin else INTERACTIVE_TURN
    row = db.execute(
        f"""SELECT s.parent FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.workspace=? AND s.id=? AND {predicate}""",
        (workspace, anchor),
    ).fetchone()
    return row["parent"] if row else None


def conversation_turn(db, workspace, parent, turn_id=None, *, include_darwin=False, prefer_pending=False):
    """Find an interactive turn by ID or by most recent admission."""
    if turn_id is None and prefer_pending:
        turn_id = pending_interactive_in(db, workspace, parent) or (
            pending_interactive_darwin_in(db, workspace, parent) if include_darwin else None
        )
    predicate = MIXED_INTERACTIVE_TURN if include_darwin else INTERACTIVE_TURN
    return db.execute(f"""
        SELECT s.id, s.parent, s.category FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=? AND s.parent=? AND {predicate}
            AND (? IS NULL OR s.id=?)
        ORDER BY opening.rowid DESC LIMIT 1
    """, (workspace, parent, turn_id, turn_id)).fetchone()


def coding_turn(db, workspace, parent, turn_id, *, include_headless=False):
    """Select a coding turn, with optional headless access by exact ID."""
    if parent is not None:
        row = conversation_turn(db, workspace, parent, turn_id)
        if row is not None or not include_headless:
            return row
    if turn_id is None:
        return None
    return db.execute("""
        SELECT id, parent FROM streams WHERE workspace=? AND category='coding' AND id=?
          AND (NOT ? OR parent='')
    """, (workspace, turn_id, include_headless)).fetchone()


def recorded_turn_choices(db, workspace, parent, prefix, *, limit, include_darwin=False, include_headless=True,
                          closed_only=False, exclude=None):
    """Return only the admission IDs visible to the local turn inspectors."""
    predicate = f"""(s.category='coding' AND opening.kind='turn.opened'
        AND (s.parent='' OR (s.parent=:parent AND {INTERACTIVE_TURN})))"""
    if include_darwin:
        predicate += f""" OR (opening.kind='darwin.opened' AND (
            (s.category='darwin-headless' AND s.parent='')
            OR (s.category='{INTERACTIVE_DARWIN_RECORDING}' AND s.parent=:parent)
        ))"""
    closing = ""
    if closed_only:
        closing = f"""AND EXISTS (SELECT 1 FROM events closing WHERE closing.stream=s.id AND closing.kind=
            CASE WHEN s.category='{INTERACTIVE_DARWIN_RECORDING}' THEN 'darwin.completed' ELSE 'turn.closed' END)"""
    return db.execute(f"""
        SELECT s.id, s.parent, s.category FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=:workspace AND s.id LIKE :prefix AND ({predicate})
          AND (:include_headless OR s.parent<>'') AND (:exclude IS NULL OR s.id<>:exclude) {closing}
        ORDER BY opening.rowid DESC LIMIT :limit
    """, {"workspace": workspace, "prefix": prefix + "%", "parent": parent, "limit": limit,
          "include_headless": include_headless, "exclude": exclude}).fetchall()


def conversation_positions(db, workspace, parent, *, include_darwin=False):
    """Return the scoped query and bindings for the conversation's stable append order."""
    table, predicate = (_MIXED_INDEX, MIXED_INTERACTIVE_TURN) if include_darwin else (_INDEX, INTERACTIVE_TURN)
    if has_conversation_index(db, include_darwin=include_darwin):
        return f"SELECT position,stream,seq FROM {table} WHERE workspace=? AND parent=?", (workspace, parent)
    # A reader of an unmodified legacy file can derive the same positions the
    # first writer will materialize. Source receipts are append-only.
    return (
        f"""SELECT row_number() OVER (ORDER BY e.rowid) AS position,e.stream,e.seq
            FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1
            JOIN events e ON e.stream=s.id
            WHERE s.workspace=? AND s.parent=? AND {predicate}""",
        (workspace, parent),
    )


def conversation_tail(db, workspace, parent, *, include_darwin=False):
    selection, scope = conversation_positions(db, workspace, parent, include_darwin=include_darwin)
    return db.execute(f"SELECT coalesce(max(position),0) FROM ({selection})", scope).fetchone()[0]
