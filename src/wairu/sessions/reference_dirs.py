"""Operator-granted directories for foreground file reads in one conversation."""

import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.conversation_index import pending_interactive_in
from wairu.sessions.journal import UninitializedJournal

_CATEGORY = "reference-dirs"
_MAX_DIRS = 8


def _stream(workspace, parent):
    return uuid5(NAMESPACE_URL, "wairu:reference-dirs:" + json.dumps([workspace, parent])).hex


def _state(db, workspace, parent):
    row = db.execute("""SELECT s.tail, e.body FROM streams s
        JOIN events e ON e.stream=s.id AND e.seq=s.tail
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
        (_stream(workspace, parent), workspace, parent, _CATEGORY),
    ).fetchone()
    if row is None:
        return 0, ()
    return row["tail"], tuple(json.loads(row["body"])["paths"])


def reference_dirs_in(db, workspace, parent):
    return _state(db, workspace, parent)[1]


def read_reference_dirs(journal, workspace, parent):
    try:
        with journal.transaction() as db:
            return reference_dirs_in(db, workspace, parent)
    except (FileNotFoundError, UninitializedJournal):
        return ()


def with_reference_dirs(prompt: str, roots: tuple[str, ...]) -> str:
    if not roots:
        return prompt
    return (
        f"{prompt}\n\nAdditional reference directories for this conversation. If relevant, use list_dir, glob, "
        "grep or read_file_lines with an absolute path. These directories carry no additional edit "
        "or command permissions.\n" + json.dumps(roots, ensure_ascii=False)
    )


def change_reference_dirs(journal, workspace, parent, path, *, remove=False):
    if not path.isprintable() or len(path) > 1024:
        raise ValueError("Enter one directory path of at most 1,024 printable characters.")
    try:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = Path(workspace) / candidate
        # Keep the listed path usable for removal after it is moved or replaced.
        resolved = candidate if remove else candidate.resolve(strict=True)
        canonical = str(resolved)
        if not remove:
            if not resolved.is_dir() or canonical == resolved.anchor or not canonical.isprintable() or len(canonical) > 1024:
                raise ValueError("Choose an existing directory with a printable path below the filesystem root.")
            if canonical == workspace:
                raise ValueError("The current checkout is already the conversation workspace.")
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not resolve the reference directory.") from exc

    with journal.transaction(write=True) as db:
        if pending_interactive_in(db, workspace, parent, include_darwin=True):
            raise ValueError("Settle the pending turn with /recovery before changing reference directories.")
        tail, roots = _state(db, workspace, parent)
        if remove:
            if canonical not in roots:
                try:
                    canonical = str(candidate.resolve())
                except (OSError, RuntimeError):
                    pass
            if canonical not in roots:
                raise ValueError("That directory is not attached. Use /add-dir list to see the saved paths.")
            updated = tuple(root for root in roots if root != canonical)
        elif canonical in roots:
            return roots
        else:
            if len(roots) >= _MAX_DIRS:
                raise ValueError(f"This conversation already has {_MAX_DIRS} reference directories.")
            updated = (*roots, canonical)
        journal.append_in_transaction(
            db, stream=_stream(workspace, parent), workspace=workspace, parent=parent, category=_CATEGORY,
            expected_tail=tail, command=uuid4().hex, kind="references.updated", body={"paths": updated},
        )
        return updated
