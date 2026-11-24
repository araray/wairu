"""Byte revisions and acknowledged passage identities for imported documents."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.plugins.workspace import open_canonical_file

if TYPE_CHECKING:
    from typing import BinaryIO

    from semantiscan.ingestion import RichDocumentIngestResult


class DocumentSizeLimit(ValueError):
    """The source exceeded the allowed byte bound."""


@dataclass(frozen=True)
class DocumentRevision:
    sha256: str
    size: int

    @classmethod
    def read(cls, path: Path, limit: int, *, copy: BinaryIO | None = None) -> DocumentRevision:
        """Hash a regular file through one descriptor, optionally staging its exact bytes."""
        digest = hashlib.sha256()
        size = 0
        with open_canonical_file(path) as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Research source must be a regular file")
            if limit >= 0 and before.st_size > limit:
                raise DocumentSizeLimit("Research source exceeds the size bound")
            while block := source.read(256 * 1024):
                size += len(block)
                if limit >= 0 and size > limit:
                    raise DocumentSizeLimit("Research source exceeds the size bound")
                digest.update(block)
                if copy is not None:
                    copy.write(block)
            after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            size, after.st_mtime_ns, after.st_ctime_ns,
        ) or after.st_size != size:
            raise OSError("Research source changed during read")
        return cls(digest.hexdigest(), size)

    def check(self, path: Path) -> str:
        try:
            observed = self.read(path, self.size)
        except FileNotFoundError:
            return "missing"
        except DocumentSizeLimit:
            return "stale"
        except (OSError, ValueError):
            return "unverifiable"
        return "current" if observed == self else "stale"


@dataclass(frozen=True)
class DocumentPassage:
    sha256: str
    pages: tuple[int, int] | None


@dataclass(frozen=True)
class ImportedDocument:
    original: Path
    indexed_path: str
    revision: DocumentRevision
    observed_at: str
    document_id: str | None
    format: str
    passages: dict[str, DocumentPassage]

    @classmethod
    def from_ingest(
        cls, original: Path, snapshot: Path, revision: DocumentRevision, result: RichDocumentIngestResult,
    ) -> ImportedDocument:
        """Bind acknowledged passages to the private file both producer stages read."""
        if not result.success or result.chunks_stored != len(result.chunks):
            raise ValueError("Document ingestion did not acknowledge all passages")
        document = result.doc_ir
        if result.content_hash != revision.sha256 or document is None or document.content_hash != revision.sha256:
            raise ValueError("Document extraction did not match the captured source revision")
        block_pages = {
            block.block_id: block.loc.page_index for block in document.all_blocks() if block.loc is not None
        }
        passages = {}
        for chunk in result.chunks:
            if chunk.id in passages or chunk.metadata.file_path != str(snapshot):
                raise ValueError("Document ingestion returned inconsistent passage identities")
            start, end = chunk.page_start, chunk.page_end
            if chunk.provenance.get("block_ids") and "merged_from" not in chunk.provenance:
                source_pages = [block_pages.get(block_id) for block_id in chunk.provenance["block_ids"]]
                if all(type(page) is int and page >= 0 for page in source_pages):
                    start, end = min(source_pages), max(source_pages)
            pages = (start + 1, end + 1) if type(start) is int and type(end) is int and 0 <= start <= end else None
            passages[chunk.id] = DocumentPassage(hashlib.sha256(chunk.content.encode()).hexdigest(), pages)
        return cls(
            original, str(snapshot), revision, datetime.now(timezone.utc).isoformat(timespec="seconds"),
            document.doc_id or None, result.format, passages,
        )

    def describe(self) -> dict:
        return {
            "document_id": self.document_id,
            "format": self.format,
            "source_sha256": self.revision.sha256,
            "source_bytes": self.revision.size,
            "observed_at": self.observed_at,
        }
