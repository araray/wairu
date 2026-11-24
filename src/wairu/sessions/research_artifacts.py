"""Retain the exact report and evidence produced by the research command."""

import sqlite3
import time
from contextlib import suppress
from hashlib import sha256
from uuid import uuid4

from wairu.sessions.journal import JournalWriter
from wairu.sessions.tool_artifacts import (
    RETENTION_SECONDS,
    WorkspaceOutputQuota,
    artifact_directory,
    publish_snapshot,
)


def retain_research_artifacts(journal, workspace: str, session_id: str, report: bytes, evidence: bytes) -> str:
    writer = JournalWriter(journal, workspace, session_id, "research")
    scope = {"stream": writer.id, "workspace": workspace, "parent": session_id, "category": "research"}
    directory = artifact_directory(journal.path, writer.id)
    quota = WorkspaceOutputQuota(journal, workspace)
    expires_at = int(time.time()) + RETENTION_SECONDS
    outputs = (
        ("Cited research report", "text/markdown", report),
        ("Research evidence receipt", "application/json", evidence),
    )
    records = [
        {"artifact_id": uuid4().hex, "label": label, "media_type": media_type, "expires_at": expires_at,
         "sha256": sha256(payload).hexdigest(), "retained_bytes": len(payload)}
        for label, media_type, payload in outputs
    ]
    with writer.claim():
        opened = journal.append(**scope, expected_tail=0, command="open", kind="research.opened", body={})
        try:
            for record, (_, _, payload) in zip(records, outputs, strict=True):
                publish_snapshot(directory, record, payload, quota)
        except (OSError, ValueError, sqlite3.Error):
            for record in records:
                with suppress(OSError):
                    (directory / f"{record['artifact_id']}.bin").unlink(missing_ok=True)
            raise
        # One committed event makes both verified snapshots visible together.
        journal.append(**scope, expected_tail=opened, command="publish", kind="research.artifacts_published",
                       body={"artifacts": records})
    return writer.id


def research_artifact_receipts(journal, workspace: str, stream: str) -> tuple[int, list[tuple[int, dict]]]:
    events = journal.events(workspace, "research", stream, limit=2)
    records = [(event["seq"], row) for event in events if event["kind"] == "research.artifacts_published"
               for row in event["body"]["artifacts"]]
    return events[-1]["seq"], records
