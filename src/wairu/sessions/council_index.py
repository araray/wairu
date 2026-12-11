"""Workspace registrations and verified selections from exact Semantiscan generations."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from wairu.sessions.journal import contract_digest, default_journal

_CATEGORY = "council-index"
_REFERENCE = re.compile(r"[a-f0-9]{64}")
_MAX_REGISTRATION_BYTES = 8 * 1024 * 1024


def _validate_registration(receipt_data, manifest):
    try:
        from semantiscan import ExactIndexReceipt, validate_exact_manifest
        from semantiscan.exceptions import SemantiscanError
    except ImportError as exc:
        raise ValueError(
            "Indexed citations require Semantiscan with exact selection support"
        ) from exc
    try:
        receipt = ExactIndexReceipt(**receipt_data)
        validate_exact_manifest(receipt, manifest)
    except (TypeError, SemantiscanError) as exc:
        raise ValueError(f"Invalid generation registration. {exc}") from exc
    if receipt.backend != "chromadb":
        raise ValueError("Register a generation with a persistent Chroma receipt")
    return receipt


def _workspace() -> str:
    return str(Path.cwd().resolve())


def register_index(export: Path, store: Path) -> dict:
    """Retain producer manifests in the private workspace journal without copying text."""
    with export.open("rb") as source:
        data = source.read(_MAX_REGISTRATION_BYTES + 1)
    if len(data) > _MAX_REGISTRATION_BYTES:
        raise ValueError("Exact generation export exceeds 8 MiB")
    bundle = json.loads(data)
    if not isinstance(bundle, dict) or set(bundle) != {"receipt", "manifest"}:
        raise ValueError("An index registration needs receipt and manifest objects")
    receipt = _validate_registration(bundle["receipt"], bundle["manifest"])
    directory = store.resolve(strict=True)
    if not (directory / "chroma.sqlite3").is_file():
        raise ValueError("Choose an existing persistent Chroma directory")
    # The creation flag is diagnostic. It cannot distinguish equal registrations.
    body = {**bundle, "receipt": {**asdict(receipt), "created": False}, "store": str(directory)}
    workspace = _workspace()
    identifier = contract_digest({"workspace": workspace, **body})
    default_journal().append(
        stream=identifier,
        workspace=workspace,
        parent="operator",
        category=_CATEGORY,
        expected_tail=0,
        command="register",
        kind="index.registered",
        body=body,
    )
    return {
        "index_id": identifier,
        "collection": receipt.collection,
        "generation_sha256": receipt.generation_digest,
        "receipt_sha256": receipt.digest,
        "chunks": receipt.chunk_count,
        "seal_scope": receipt.seal_scope,
    }


class RegisteredIndex:
    def __init__(self, identifier: str, *, journal=None, workspace=None):
        if not isinstance(identifier, str) or not _REFERENCE.fullmatch(identifier):
            raise ValueError("Use a registered index ID from this workspace")
        workspace = _workspace() if workspace is None else workspace
        journal = default_journal() if journal is None else journal
        (event,) = journal.replay(workspace, _CATEGORY, identifier)
        body = event["body"]
        if (
            event["kind"] != "index.registered"
            or contract_digest({"workspace": workspace, **body}) != identifier
        ):
            raise ValueError("Recorded index registration differs from its identity")
        self.identifier = identifier
        self.receipt = _validate_registration(body["receipt"], body["manifest"])
        self.manifest = body["manifest"]
        self.store = body["store"]
        self.entries = {row["chunk_id"]: row for row in self.manifest["chunks"]}

    def provenance(self) -> dict:
        return {
            "id": self.identifier,
            "generation_sha256": self.receipt.generation_digest,
            "receipt_sha256": self.receipt.digest,
            "seal_scope": self.receipt.seal_scope,
        }

    def source(self, key: str) -> tuple[str, str]:
        row = self.entries.get(key)
        if row is None:
            raise ValueError("The selected chunk is outside the registered generation")
        name, revision = (row["metadata"].get(field) for field in ("source", "source_revision"))
        if not isinstance(name, str) or not name.isprintable() or len(name.encode()) > 4096:
            raise ValueError("Indexed evidence requires a printable source path")
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.as_posix() != name:
            raise ValueError("Indexed evidence paths must be relative to the source root")
        if (
            not isinstance(revision, str)
            or not revision.isprintable()
            or len(revision.encode()) > 256
        ):
            raise ValueError("Indexed evidence requires a source_revision")
        return name, revision

    def read(self, chunk_ids: list[str]):
        try:
            from semantiscan import read_exact_chunks
            from semantiscan.adapters import open_local_chroma
            from semantiscan.exceptions import SemantiscanError
        except ImportError as exc:
            raise ValueError(
                "Indexed citations require Semantiscan with the local Chroma adapter"
            ) from exc

        async def select():
            store = await asyncio.to_thread(open_local_chroma, self.store)
            return await read_exact_chunks(self.receipt, self.manifest, chunk_ids, storage=store)

        try:
            return asyncio.run(select())
        except ImportError as exc:
            raise ValueError("Install Wairu's index-evidence extra to open the local Chroma store") from exc
        except SemantiscanError as exc:
            raise ValueError(f"Indexed source is unverifiable. {exc}") from exc
