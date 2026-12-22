"""Save approved repair bytes before native publication can replace their only copy."""

import sqlite3
from pathlib import Path

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.required_edits import approved_native_images


def _table_exists(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='swarm_repair_postimages'").fetchone() is not None


def save_repair_postimages(turn, sequence, effect, images):
    """Retain the exact staged bytes under their already admitted native effect."""
    key = turn.call_key(effect["step"], effect["call_id"])
    proof = effect["proof"]
    files = proof["patch_files"]["files"] if "patch_files" in proof else (proof,)
    approved = {row["path"]: row for row in files}
    if sequence is None or (turn.approvals.get(key) or {}).get("approved") is not True:
        raise ValueError("The staged repair has no admitted approval")
    entries = {}
    for path, mode, data in images:
        name = str(path)
        row = approved.get(name)
        if row is None or name in entries or not turn.worker.checkout.owns(path):
            raise ValueError("The staged repair differs from the approved file scope")
        if data is None:
            if row["after"] != "absent" or mode is not None:
                raise ValueError("The staged repair deletion differs from the approval")
        else:
            expected_mode = row.get("post_mode", row.get("mode"))
            if (byte_revision(data) != row["after"] or type(mode) is not int or not 0 <= mode <= 0o7777
                    or (expected_mode is not None and mode != expected_mode)):
                raise ValueError("The staged repair bytes or permissions differ from the approval")
        entries[name] = (mode, data)
    if entries.keys() != approved.keys():
        raise ValueError("The staged repair is missing an approved file")

    try:
        with turn.journal.transaction(write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS swarm_repair_postimages (
                turn TEXT NOT NULL REFERENCES streams(id) ON DELETE CASCADE,
                effect INTEGER NOT NULL, path TEXT NOT NULL, mode INTEGER, data BLOB,
                PRIMARY KEY(turn, effect, path)
            )""")
            saved = _saved_images(db, turn.id, sequence)
            if saved:
                if saved != entries:
                    raise ValueError("The retained repair differs from the retried staged bytes")
            else:
                db.executemany("INSERT INTO swarm_repair_postimages VALUES (?, ?, ?, ?, ?)",
                               ((turn.id, sequence, path, mode, data) for path, (mode, data) in entries.items()))
    except sqlite3.Error as exc:
        raise ValueError("Could not retain the staged repair before installation") from exc


def _saved_images(db, turn_id, sequence):
    return {row[0]: (row[1], row[2]) for row in db.execute(
        "SELECT path, mode, data FROM swarm_repair_postimages WHERE turn=? AND effect=?", (turn_id, sequence),
    )}


def saved_repair_postimages(turn, step, calls):
    """Select the final captured postimage for each path from settled successful calls."""
    rows = {}
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        if not _table_exists(db):
            return rows
        for call in calls:
            key = turn.call_key(step, call)
            saved = _saved_images(db, turn.id, turn.effect_sequences.get(key))
            for image, _ in approved_native_images(turn.results[key], turn.approvals.get(key), turn.effects.get(key)):
                path = image["path"]
                name = Path(path).relative_to(turn.worker.checkout.root).as_posix()
                rows.pop(name, None)
                if path in saved:
                    rows[name] = saved[path]
    return rows


def discard_repair_postimages_in(db, turn, step, calls):
    """Release staged bytes once the verifier's ordinary Git snapshot is admitted."""
    if _table_exists(db):
        db.executemany("DELETE FROM swarm_repair_postimages WHERE turn=? AND effect=?",
                       ((turn.id, turn.effect_sequences.get(turn.call_key(step, call))) for call in calls))
