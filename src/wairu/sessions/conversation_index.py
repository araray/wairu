"""Append-order index over recorded interactive turns in a workspace."""

_INDEX = "coding_conversation_events"
INTERACTIVE_TURN = """
    s.category='coding' AND s.parent<>'' AND opening.kind='turn.opened'
    AND json_extract(opening.body,'$.parent_session')=s.parent
"""


def has_conversation_index(db):
    return db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (_INDEX,),
    ).fetchone() is not None


def install_conversation_index(db):
    """Backfill once, then index admissions and appends in the writer's transaction."""
    if has_conversation_index(db):
        return
    db.execute(f"""
        CREATE TABLE {_INDEX} (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, position INTEGER NOT NULL,
            stream TEXT NOT NULL, seq INTEGER NOT NULL,
            PRIMARY KEY (workspace,parent,position)
        ) WITHOUT ROWID
    """)
    db.execute(f"""
        INSERT INTO {_INDEX} (workspace,parent,position,stream,seq)
        SELECT s.workspace,s.parent,
               row_number() OVER (PARTITION BY s.workspace,s.parent ORDER BY e.rowid),
               e.stream,e.seq
        FROM streams s
        JOIN events opening ON opening.stream=s.id AND opening.seq=1
        JOIN events e ON e.stream=s.id
        WHERE {INTERACTIVE_TURN}
    """)
    db.execute(f"""
        CREATE TRIGGER index_coding_conversation_event AFTER INSERT ON events
        BEGIN
            INSERT INTO {_INDEX} (workspace,parent,position,stream,seq)
            SELECT s.workspace,s.parent,
                   COALESCE((SELECT max(i.position) FROM {_INDEX} i
                             WHERE i.workspace=s.workspace AND i.parent=s.parent),0)+1,
                   new.stream,new.seq
            FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.id=new.stream AND {INTERACTIVE_TURN};
        END
    """)


def conversation_parent(db, workspace, anchor):
    row = db.execute(
        f"""SELECT s.parent FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.workspace=? AND s.id=? AND {INTERACTIVE_TURN}""",
        (workspace, anchor),
    ).fetchone()
    return row["parent"] if row else None


def conversation_turn(db, workspace, parent, turn_id=None):
    """Find an interactive turn by ID or by most recent admission."""
    return db.execute(f"""
        SELECT s.id, s.parent FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
            AND (? IS NULL OR s.id=?)
        ORDER BY opening.rowid DESC LIMIT 1
    """, (workspace, parent, turn_id, turn_id)).fetchone()


def conversation_positions(db, workspace, parent):
    """Return the scoped query and bindings for the conversation's stable append order."""
    if has_conversation_index(db):
        return f"SELECT position,stream,seq FROM {_INDEX} WHERE workspace=? AND parent=?", (workspace, parent)
    # A reader of an unmodified legacy file can derive the same positions the
    # first writer will materialize. Source receipts are append-only.
    return (
        f"""SELECT row_number() OVER (ORDER BY e.rowid) AS position,e.stream,e.seq
            FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1
            JOIN events e ON e.stream=s.id
            WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}""",
        (workspace, parent),
    )


def conversation_tail(db, workspace, parent):
    selection, scope = conversation_positions(db, workspace, parent)
    return db.execute(f"SELECT coalesce(max(position),0) FROM ({selection})", scope).fetchone()[0]
