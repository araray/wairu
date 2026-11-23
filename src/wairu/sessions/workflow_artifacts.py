"""Record exact local deliverables from a typed workflow."""

from __future__ import annotations

import asyncio
import mimetypes
import os
import stat
from pathlib import Path

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.hooks import PRE_TOOL_BLOCKED_ERROR, build_post_tool_summary
from wairu.sessions.tool_artifacts import (
    ArtifactExpired,
    WorkspaceOutputQuota,
    artifact_directory,
    publish_snapshot,
    read_artifact,
    recover_snapshot,
)
from wairu.sessions.workflow_plan import READ

SOURCE_LIMIT = 16 * 1024 * 1024


def read_workflow_source(path: Path, *, limit: int = SOURCE_LIMIT) -> bytes:
    """Open a canonical workspace path without following replacements in its ancestry."""
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Workflow snapshots require filesystem support for no-follow opens")
    directories = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(path.anchor, directories)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, directories, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("Choose a regular workspace file up to 16 MiB")
        payload = stream.read(limit + 1)
        if len(payload) > limit:
            raise ValueError("The workflow source exceeds 16 MiB")
        final = os.fstat(stream.fileno())
        if final.st_size != len(payload) or (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
            final.st_size, final.st_mtime_ns, final.st_ctime_ns,
        ):
            raise ValueError("The workflow source changed during the snapshot")
    return payload


def _media_type(path: Path, payload: bytes) -> str:
    for header, media_type in (
        (b"%PDF-", "application/pdf"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
    ):
        if payload.startswith(header):
            return media_type
    if b"\0" in payload:
        return "application/octet-stream"
    try:
        payload.decode("utf-8")
    except UnicodeDecodeError:
        return "application/octet-stream"
    guessed, _ = mimetypes.guess_type(path.name)
    if path.suffix.lower() == ".md":
        return "text/markdown"
    return (
        guessed
        if guessed and (guessed.startswith("text/") or guessed == "application/json")
        else "text/plain"
    )


def prepare_present(host, arguments: dict) -> dict:
    path = Path(host.target(arguments["path"]))
    label = arguments.get("label", path.name)
    if not label.strip() or not label.isprintable() or len(label.encode()) > 160:
        raise ValueError("An artifact label needs 1 to 160 printable UTF-8 bytes")
    payload = read_workflow_source(path)
    revision = byte_revision(payload)
    if arguments.get("expected_revision", revision) != revision:
        raise ValueError("The artifact source differs from its expected revision")
    return {
        "arguments": {"path": str(path), "label": label, "expected_revision": revision},
        "size": len(payload),
        "media_type": _media_type(path, payload),
    }


def _publish(writer, host, record: dict, metadata: dict, recovering: bool) -> dict:
    directory = artifact_directory(writer.journal.path, writer.id)
    if recovering and recover_snapshot(directory, metadata):
        return {"recovery": "snapshot_observed"}
    path = record["request"]["arguments"]["path"]
    if host.target(path) != path:
        raise ValueError("The approved artifact source path changed")
    payload = read_workflow_source(Path(path))
    quota = WorkspaceOutputQuota(writer.journal, writer.workspace)
    publish_snapshot(directory, metadata, payload, quota)
    return {"recovery": "snapshot_published"} if recovering else {}


async def run_present(writer, host, record: dict, *, recovering: bool) -> dict:
    if recovering and host.has_tool_hooks:
        return {"state": "unconfirmed", "reason": "hook_outcome_unknown"}
    request = record["request"]
    arguments = request["arguments"]
    reader = host.tools[READ]
    if host.hooks and not await asyncio.to_thread(
        host.hooks.run_pre_tool, "present", reader.risk_level, arguments
    ):
        return {"state": "failed", "reason": PRE_TOOL_BLOCKED_ERROR}
    metadata = {
        "artifact_id": record["call_id"],
        "retained_bytes": request["size"],
        "sha256": arguments["expected_revision"].removeprefix("sha256:"),
        "expires_at": record["expires_at"],
        "source": Path(arguments["path"]).relative_to(host.root).as_posix(),
        "label": arguments["label"],
        "media_type": request["media_type"],
    }
    try:
        recovery = await asyncio.to_thread(_publish, writer, host, record, metadata, recovering)
    except (ValueError, FileNotFoundError, PermissionError) as exc:
        return {"state": "unconfirmed" if recovering else "failed", "reason": str(exc)}
    if host.hooks:
        await asyncio.to_thread(
            host.hooks.run_post_tool,
            "present",
            reader.risk_level,
            build_post_tool_summary("present", {"success": True, "result": metadata}),
        )
    return {
        "state": "succeeded",
        "artifact": metadata,
        "value": {
            "artifact": metadata["artifact_id"],
            "bytes": metadata["retained_bytes"],
            "revision": arguments["expected_revision"],
            "media_type": metadata["media_type"],
            "label": metadata["label"],
        },
        **recovery,
    }


def artifact_state(directory: Path, metadata: dict) -> str:
    try:
        read_artifact(directory, metadata, 0, 1)
    except ArtifactExpired:
        return "expired"
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "invalid"
    return "available"
