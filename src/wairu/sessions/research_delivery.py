"""Seal research output once and replay its publication after interruption."""

import asyncio
import os
import stat
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

from wairu.plugins.patch_files import write_revision_when_ready
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import open_canonical_directory, open_canonical_file, write_new_private_file
from wairu.sessions.journal import contract_digest, default_journal, drain_write
from wairu.sessions.mutation_preview import matches_mutation_revision
from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch

RESEARCH_DELIVERY_PHASE = "research_delivery_ready"


def _report_revision(path: Path) -> str:
    try:
        with open_canonical_file(path) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError(f"Research output must be a regular file: {path}")
            return "sha256:" + file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError:
        return "absent"


def seal_research_delivery(
    *, topic: str, report_path: Path | None, report: bytes | None,
    evidence_path: Path | None, evidence: bytes | None, evidence_summary: dict | None,
    retain: bool, answer: str, stop_reason: str | None, workspace: str, session_id: str,
    corpus_retirement: dict | None = None,
) -> dict:
    report_path = report_path.expanduser().resolve() if report_path is not None else None
    if evidence_path is not None:
        evidence_path = evidence_path.expanduser()
        evidence_path = evidence_path.parent.resolve(strict=True) / evidence_path.name
    if report_path is not None and report_path == evidence_path:
        raise ValueError("Choose different files for the report and the evidence receipt.")
    if (report is None and (report_path is not None or retain)
            or evidence is None and (evidence_path is not None or retain)):
        raise ValueError("Could not prepare the requested research output.")
    delivery = {
        "version": 2 if corpus_retirement is not None else 1,
        "workspace": workspace,
        "session": session_id,
        "topic_digest": contract_digest({"topic": topic.strip()}),
        "report_path": str(report_path) if report_path is not None else None,
        "report_revision": _report_revision(report_path) if report_path is not None else None,
        "report": report.decode("utf-8") if report is not None else None,
        "evidence_path": str(evidence_path) if evidence_path is not None else None,
        "evidence": evidence.decode("utf-8") if evidence is not None else None,
        "evidence_summary": evidence_summary,
        "catalog": uuid4().hex if retain else None,
        "answer": answer,
        "stop_reason": stop_reason,
    }
    if corpus_retirement is not None:
        delivery["corpus_retirement"] = corpus_retirement
    return {**delivery, "digest": contract_digest(delivery)}


def load_research_delivery(
    state, topic: str, *, output: Path | None, evidence_output: Path | None, retain: bool,
) -> dict:
    if state.phase != RESEARCH_DELIVERY_PHASE:
        raise ValueError("No research delivery is ready to resume in this workspace.")
    stored = state.extra.get("research_delivery")
    if not isinstance(stored, dict):
        raise ValueError("Invalid saved research delivery.")
    saved = dict(stored)
    if saved.pop("digest", None) != contract_digest(saved) or saved.get("version") not in (1, 2):
        raise ValueError("Invalid saved research delivery.")
    if saved["version"] == 2 and (saved.get("stop_reason") != "goal_complete"
                                  or not isinstance(saved.get("corpus_retirement"), dict)):
        raise ValueError("Invalid saved research delivery.")
    if saved["topic_digest"] != contract_digest({"topic": topic.strip()}):
        raise ValueError("Resume this research delivery with its original topic.")
    if ((output is not None and str(output.expanduser().resolve()) != saved["report_path"])
            or (evidence_output is not None and str(evidence_output.expanduser().resolve()) != saved["evidence_path"])
            or (retain and not saved["catalog"])):
        raise ValueError("Resume research with its original output choices.")
    return saved


def _sync_parent(path: Path) -> None:
    with open_canonical_directory(path.parent) as parent:
        if parent is not None:
            os.fsync(parent)


def _publish_evidence(path: Path, data: bytes) -> None:
    try:
        write_new_private_file(path, data)
    except FileExistsError:
        with open_canonical_file(path) as stream:
            before = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(before.st_mode) or before.st_mode & 0o077
                or (hasattr(os, "getuid") and before.st_uid != os.getuid())
                or before.st_size != len(data) or stream.read(len(data) + 1) != data
            ):
                raise ValueError(f"Research evidence destination differs from the saved receipt: {path}")
    _sync_parent(path)


async def publish_research_delivery(delivery: dict, *, workspace: str, session_id: str) -> None:
    if (delivery.get("workspace"), delivery.get("session")) != (workspace, session_id):
        raise ValueError("Resume this research delivery in its original workspace and session.")
    report = delivery["report"].encode("utf-8") if delivery["report"] is not None else None
    evidence = delivery["evidence"].encode("utf-8") if delivery["evidence"] is not None else None
    if delivery["evidence_path"] is not None:
        _, cancelled = await drain_write(asyncio.to_thread(_publish_evidence, Path(delivery["evidence_path"]), evidence))
        if cancelled is not None:
            raise cancelled
    if delivery["report_path"] is not None:
        path = Path(delivery["report_path"])
        if not await asyncio.to_thread(matches_mutation_revision, path, byte_revision(report), size=len(report)):
            _, cancelled = await drain_write(
                write_revision_when_ready(path, report, delivery["report_revision"], create_parents=True)
            )
            if cancelled is not None:
                raise cancelled
        await asyncio.to_thread(_sync_parent, path)
    if delivery["catalog"] is not None:
        _, cancelled = await drain_write(asyncio.to_thread(
            publish_artifact_batch, default_journal(), workspace, session_id, kind="research",
            batch_id=delivery["catalog"], outputs=(
                ProducedArtifact("Cited research report", "text/markdown", report),
                ProducedArtifact("Research evidence receipt", "application/json", evidence),
            ),
        ))
        if cancelled is not None:
            raise cancelled


async def clear_research_delivery(state_manager, delivery: dict) -> None:
    if delivery["stop_reason"] == "goal_complete":
        await state_manager.reset()
    else:
        state_manager.state.extra.pop("research_delivery")
        await state_manager.checkpoint(
            phase="stopped", extra={"checkpoint_phase": "stopped", "research_last_delivery": True},
        )
