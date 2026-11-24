"""Publish immutable output bytes from Wairu's local producers."""

import sqlite3
import time
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.tool_artifacts import (
    RETENTION_SECONDS,
    WorkspaceOutputQuota,
    artifact_directory,
    publish_snapshot,
)

PRODUCED_KINDS = ("media", "research")


@dataclass(frozen=True)
class ProducedArtifact:
    label: str
    media_type: str
    payload: bytes


def publish_artifact_batch(
    journal: SessionJournal, workspace: str, session_id: str, *,
    kind: str, outputs: tuple[ProducedArtifact, ...],
) -> tuple[str, list[dict]]:
    if kind not in PRODUCED_KINDS or not outputs:
        raise ValueError("Choose a recognized producer and at least one output")
    writer = JournalWriter(journal, workspace, session_id, kind)
    scope = {"stream": writer.id, "workspace": workspace, "parent": session_id, "category": kind}
    directory = artifact_directory(journal.path, writer.id)
    quota = WorkspaceOutputQuota(journal, workspace)
    expires_at = int(time.time()) + RETENTION_SECONDS
    records = [
        {
            "artifact_id": uuid4().hex, "label": output.label, "media_type": output.media_type,
            "expires_at": expires_at, "sha256": sha256(output.payload).hexdigest(), "retained_bytes": len(output.payload),
        }
        for output in outputs
    ]
    with writer.claim():
        opened = journal.append(**scope, expected_tail=0, command="open", kind=f"{kind}.opened", body={})
        try:
            for record, output in zip(records, outputs, strict=True):
                publish_snapshot(directory, record, output.payload, quota)
        except (OSError, ValueError, sqlite3.Error):
            for record in records:
                with suppress(OSError):
                    (directory / f"{record['artifact_id']}.bin").unlink(missing_ok=True)
            raise
        # One committed event makes the whole batch visible.
        journal.append(**scope, expected_tail=opened, command="publish", kind=f"{kind}.artifacts_published",
                       body={"artifacts": records})
    return writer.id, records


def produced_artifact_receipts(
    journal: SessionJournal, workspace: str, kind: str, stream: str,
) -> tuple[int, list[tuple[int, dict]]]:
    events = journal.events(workspace, kind, stream, limit=2)
    records = [(event["seq"], row) for event in events if event["kind"] == f"{kind}.artifacts_published"
               for row in event["body"]["artifacts"]]
    return events[-1]["seq"], records


def recent_artifact_batches(journal: SessionJournal, workspace: str, kind: str, limit: int) -> list[dict]:
    if kind not in PRODUCED_KINDS or not 1 <= limit <= 100:
        raise ValueError("Choose media or research and a result limit from 1 to 100")
    try:
        with journal.transaction() as db:
            return [dict(row) for row in db.execute(
                "SELECT s.id AS catalog_id, e.at AS published_at FROM streams AS s "
                "JOIN events AS e ON e.stream=s.id AND e.command='publish' AND e.kind=? "
                "WHERE s.workspace=? AND s.category=? ORDER BY e.at DESC, s.id LIMIT ?",
                (f"{kind}.artifacts_published", workspace, kind, limit),
            )]
    except FileNotFoundError:
        return []
