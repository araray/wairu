"""Publish immutable output bytes from Wairu's local producers."""

import sqlite3
import time
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID, uuid4, uuid5

from wairu.sessions.journal import JournalWriter, SessionJournal, UninitializedJournal
from wairu.sessions.tool_artifacts import (
    PRODUCED_KINDS as PRODUCED_KINDS,
    RETENTION_SECONDS,
    WorkspaceOutputQuota,
    artifact_directory,
    publish_snapshot,
    recover_snapshot,
)

PRODUCED_CATALOG_PAGE_SIZE = 20
_PRODUCER_PARAMETERS = ", ".join("?" for _ in PRODUCED_KINDS)


@dataclass(frozen=True)
class ProducedArtifact:
    label: str
    media_type: str
    payload: bytes


def publish_artifact_batch(
    journal: SessionJournal, workspace: str, session_id: str, *,
    kind: str, outputs: tuple[ProducedArtifact, ...], batch_id: str | None = None,
) -> tuple[str, list[dict]]:
    if kind not in PRODUCED_KINDS or not outputs:
        raise ValueError("Choose a recognized producer and at least one output")
    writer = JournalWriter(journal, workspace, session_id, kind, batch_id)
    scope = {"stream": writer.id, "workspace": workspace, "parent": session_id, "category": kind}
    directory = artifact_directory(journal.path, writer.id)
    quota = WorkspaceOutputQuota(journal, workspace)
    descriptors = [
        {
            "artifact_id": uuid5(UUID(writer.id), str(index)).hex if batch_id is not None else uuid4().hex,
            "label": output.label, "media_type": output.media_type,
            "sha256": sha256(output.payload).hexdigest(), "retained_bytes": len(output.payload),
        }
        for index, output in enumerate(outputs)
    ]
    with writer.claim():
        plan = {"artifacts": descriptors} if batch_id is not None else {}
        opened = journal.append(**scope, expected_tail=0, command="open", kind=f"{kind}.opened", body=plan)
        if batch_id is not None:
            settled = journal.events(workspace, kind, writer.id, after=opened, limit=2)
            if settled:
                [event] = settled
                if event["kind"] != f"{kind}.artifacts_published":
                    raise ValueError("Unexpected artifact publication receipt.")
                return writer.id, event["body"]["artifacts"]
        expires_at = int(time.time()) + RETENTION_SECONDS
        records = [{**descriptor, "expires_at": expires_at} for descriptor in descriptors]
        try:
            for record, output in zip(records, outputs, strict=True):
                if batch_id is not None and recover_snapshot(directory, record, renew_expiry=True):
                    continue
                publish_snapshot(directory, record, output.payload, quota)
        except (OSError, ValueError, sqlite3.Error):
            if batch_id is None:
                for record in records:
                    with suppress(OSError):
                        (directory / f"{record['artifact_id']}.bin").unlink(missing_ok=True)
            raise
        if batch_id is not None:
            quota.release(directory)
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
        raise ValueError("Choose decision, media or research and a result limit from 1 to 100")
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


def produced_catalog_page(journal: SessionJournal, workspace: str, *, kind=None, before=None) -> dict:
    """Browse committed producer batches without loading artifact bytes."""
    if kind is not None and kind not in PRODUCED_KINDS:
        raise ValueError("Choose decision, media or research.")
    if before is not None and (type(before) is not int or not 1 <= before <= 2**63 - 1):
        raise ValueError("Use a positive catalog cursor.")
    limit = PRODUCED_CATALOG_PAGE_SIZE
    try:
        with journal.transaction() as db:
            rows = db.execute(f"""
                SELECT s.id AS catalog_id,s.category AS kind,e.at AS published_at,e.rowid AS cursor,
                       substr(json_extract(e.body,'$.artifacts[0].label'),1,128) AS label,
                       json_array_length(e.body,'$.artifacts') AS count
                FROM streams s JOIN events e ON e.stream=s.id AND e.command='publish'
                WHERE s.workspace=? AND s.category IN ({_PRODUCER_PARAMETERS})
                  AND e.kind=s.category || '.artifacts_published'
                  AND (? IS NULL OR s.category=?) AND (? IS NULL OR e.rowid<?)
                ORDER BY e.rowid DESC LIMIT ?
            """, (workspace, *PRODUCED_KINDS, kind, kind, before, before, limit + 1)).fetchall()
    except (FileNotFoundError, UninitializedJournal):
        rows = []
    return {"catalogs": [dict(row) for row in rows[:limit]],
            "next_before": rows[limit - 1]["cursor"] if len(rows) > limit else None}
