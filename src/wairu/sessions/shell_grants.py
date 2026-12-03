"""Expiring, conversation-scoped approval for an exact local shell command."""

import json
import re
import time
from contextlib import nullcontext
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import UninitializedJournal, contract_digest

SHELL_GRANT_SOURCE = "remembered-shell"
SHELL_GRANT_SECONDS = 3600
_CATEGORY = "shell-grant"
_TOKEN = re.compile(r"[a-f0-9]{32}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")


class ShellGrantExpired(ValueError):
    """The remembered authority is no longer current."""


def _grant_id(workspace, parent, arguments_sha256):
    scope = {"workspace": workspace, "parent": parent, "arguments_sha256": arguments_sha256}
    return uuid5(NAMESPACE_URL, f"wairu:{_CATEGORY}:{contract_digest(scope)}").hex


def _row(db, workspace, parent, token):
    return db.execute(
        """SELECT e.seq, e.kind, e.body FROM streams s
           JOIN events e ON e.stream=s.id AND e.seq=s.tail
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
        (token, workspace, parent, _CATEGORY),
    ).fetchone()


def _active(row, token):
    if row is None or row["kind"] != "grant.remembered":
        return None
    body = json.loads(row["body"])
    if body["expires_at"] <= time.time():
        return None
    return {"id": token, "sequence": row["seq"], **body}


def can_remember_shell_command(command):
    return (isinstance(command, str) and bool(command.strip()) and len(command) <= 8192
            and all(ord(char) >= 32 and ord(char) != 127 for char in command))


def remember_shell_grant(journal, workspace, parent, command, profile, *, db=None):
    if not parent or not can_remember_shell_command(command):
        raise ValueError("Supply one nonempty shell command of at most 8192 characters.")
    if not isinstance(profile, str) or not _DIGEST.fullmatch(profile):
        raise ValueError("Remembering a shell command requires the built-in local shell without tool hooks.")
    digest = contract_digest({"command": command})
    token = _grant_id(workspace, parent, digest)
    with journal.transaction(write=True) if db is None else nullcontext(db) as connection:
        row = _row(connection, workspace, parent, token)
        tail = row["seq"] if row else 0
        body = {"arguments_sha256": digest, "profile": profile, "expires_at": int(time.time()) + SHELL_GRANT_SECONDS}
        sequence = journal.append_in_transaction(
            connection, stream=token, workspace=workspace, parent=parent, category=_CATEGORY, expected_tail=tail,
            command=f"remember/{tail + 1}", kind="grant.remembered", body=body,
        )
    return {"id": token, "sequence": sequence, **body}


def read_shell_grants(journal, workspace, parent):
    try:
        with journal.transaction() as db:
            return _active_grants(db, workspace, parent)
    except (FileNotFoundError, UninitializedJournal):
        return []


def _active_grants(db, workspace, parent):
    rows = db.execute(
        """SELECT s.id, e.seq, e.kind, e.body FROM streams s
           JOIN events e ON e.stream=s.id AND e.seq=s.tail
           WHERE s.workspace=? AND s.parent=? AND s.category=? ORDER BY s.id""",
        (workspace, parent, _CATEGORY),
    )
    return [grant for row in rows if (grant := _active(row, row["id"])) is not None]


def _revoke(journal, db, workspace, parent, grant):
    tail = grant["sequence"]
    journal.append_in_transaction(
        db, stream=grant["id"], workspace=workspace, parent=parent, category=_CATEGORY, expected_tail=tail,
        command=f"revoke/{tail + 1}", kind="grant.revoked", body={},
    )


def revoke_shell_grant(journal, workspace, parent, token):
    if not _TOKEN.fullmatch(token):
        raise ValueError("Supply the grant ID shown by /permission shell.")
    if not journal.path.is_file():
        return False
    with journal.transaction(write=True) as db:
        grant = _active(_row(db, workspace, parent, token), token)
        if grant is None:
            return False
        _revoke(journal, db, workspace, parent, grant)
    return True


def clear_shell_grants(journal, workspace, parent):
    if not journal.path.is_file():
        return 0
    with journal.transaction(write=True) as db:
        grants = _active_grants(db, workspace, parent)
        for grant in grants:
            _revoke(journal, db, workspace, parent, grant)
    return len(grants)


def matching_shell_grant(journal, workspace, parent, digest, profile):
    token = _grant_id(workspace, parent, digest)
    with journal.transaction() as db:
        grant = _active(_row(db, workspace, parent, token), token)
    return grant if grant and grant["profile"] == profile else None


def valid_shell_grant_proof(grant, workspace, parent, digest):
    return (
        isinstance(grant, dict) and grant.keys() == {"id", "sequence", "arguments_sha256", "profile", "expires_at"}
        and grant["id"] == _grant_id(workspace, parent, digest) and grant["arguments_sha256"] == digest
        and type(grant["sequence"]) is int and grant["sequence"] > 0
        and isinstance(grant["profile"], str) and bool(_DIGEST.fullmatch(grant["profile"]))
        and type(grant["expires_at"]) is int and grant["expires_at"] > 0
    )


def require_current_shell_grant(db, workspace, parent, grant):
    if _active(_row(db, workspace, parent, grant["id"]), grant["id"]) != grant:
        raise ShellGrantExpired("The remembered shell approval expired, changed, or was revoked. Request fresh approval.")
