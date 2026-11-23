"""Checkout-scoped semantic generations and live source verification."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import re
import stat
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.journal import (
    JournalConflict,
    UninitializedJournal,
    contract_digest,
    default_journal,
)

logger = logging.getLogger(__name__)
_CATEGORY = "workspace-code-index"
_MAX_FILE_BYTES = 4 * 1024 * 1024
_MAX_EXCERPT_BYTES = 48 * 1024
_MAX_HITS = 50
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_COLLECTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")


@dataclass(frozen=True)
class CodeGeneration:
    generation: str
    source_root: str
    chunks: int

    @property
    def physical_collection(self) -> str:
        return f"wairu-code-{self.generation}"


def _read_source(path: Path) -> bytes | None:
    """Read bounded, stable bytes without following links in the supplied path."""
    with open_canonical_file(path) as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_FILE_BYTES:
            return None
        data = source.read(_MAX_FILE_BYTES + 1)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise OSError("Source changed during read")
        return data if len(data) <= _MAX_FILE_BYTES and b"\0" not in data else None


def _read_for_index(root: Path, path: Path) -> bytes | None:
    if not path.is_relative_to(root) or path.resolve() != path:
        return None
    return _read_source(path)


class WorkspaceCodeIndex:
    def __init__(self, root: Path, cwd: Path, allowed_dirs: tuple[str, ...]) -> None:
        self.root = root
        self.cwd = cwd
        self.allowed_dirs = tuple(Path(path).expanduser().resolve() for path in allowed_dirs)

    def _allowed(self, path: Path) -> bool:
        return path.is_relative_to(self.root) and (
            not self.allowed_dirs or any(path.is_relative_to(root) for root in self.allowed_dirs)
        )

    def _stream(self, collection: str) -> str:
        if not _COLLECTION.fullmatch(collection):
            raise ValueError(
                "Use a collection name of 1 to 63 letters, digits, dots, dashes or underscores"
            )
        return contract_digest(
            {"workspace": str(self.root), "category": _CATEGORY, "collection": collection}
        )

    def _active(self, stream: str) -> tuple[int, CodeGeneration | None]:
        try:
            with default_journal().transaction() as db:
                row = db.execute(
                    "SELECT events.seq, events.body FROM events JOIN streams ON events.stream = streams.id "
                    "WHERE streams.id = ? AND streams.workspace = ? AND streams.category = ? "
                    "ORDER BY events.seq DESC LIMIT 1",
                    (stream, str(self.root), _CATEGORY),
                ).fetchone()
        except (FileNotFoundError, UninitializedJournal):
            return 0, None
        if row is None:
            return 0, None
        return row["seq"], CodeGeneration(**json.loads(row["body"]))

    def _target_directory(self, target_path: str) -> Path:
        path = (self.cwd / Path(target_path).expanduser()).resolve(strict=True)
        if not self._allowed(path) or not path.is_dir():
            raise ValueError("Choose a permitted directory inside this checkout")
        return path

    async def build(self, api: Any, target_path: str, collection: str, config: dict) -> dict:
        stream = self._stream(collection)
        path = await asyncio.to_thread(self._target_directory, target_path)
        previous_tail, previous = self._active(stream)
        generation = uuid4().hex
        physical = f"wairu-code-{generation}"
        published = False
        report: dict[str, Any] = {
            "path": str(path.relative_to(self.root)),
            "collection": collection,
            "generation": previous.generation if previous else None,
        }
        try:
            stats = await api.index_codebase(
                str(path),
                collection=physical,
                config=config,
                snapshot_reader=partial(_read_for_index, path),
            )
            report = {**stats.to_dict(), **report, "chunks_stored": stats.chunks_embedded}
            if stats.has_errors or stats.chunks_created != stats.chunks_embedded:
                return {
                    **report,
                    "status": "error",
                    "error": "Index build did not acknowledge every chunk",
                }
            if stats.chunks_embedded:
                info = await api.collection_info(physical)
                if info.count != stats.chunks_embedded:
                    return {
                        **report,
                        "status": "error",
                        "error": "Stored chunk count differs from the build",
                    }
            pointer = CodeGeneration(generation, report["path"], stats.chunks_embedded)
            try:
                default_journal().append(
                    stream=stream,
                    workspace=str(self.root),
                    parent=collection,
                    category=_CATEGORY,
                    expected_tail=previous_tail,
                    command=generation,
                    kind="code-index.published",
                    body=asdict(pointer),
                )
            except JournalConflict:
                _, active = self._active(stream)
                return {
                    **report,
                    "status": "conflict",
                    "error": "Another index build published first",
                    "generation": active.generation if active else None,
                }
            published = True
            return {**report, "status": "success", "generation": generation}
        finally:
            if not published:
                try:
                    await api.delete_collection(physical, force=True)
                except Exception as exc:
                    logger.debug(
                        "Could not remove unpublished code generation: %s", type(exc).__name__
                    )

    async def search(
        self,
        api: Any,
        query: str,
        collection: str,
        *,
        top_k: int,
        strategy: str,
        retrieval_config: dict | None,
    ) -> dict:
        from semantiscan.exceptions import CollectionNotFoundError

        _, active = self._active(self._stream(collection))
        report: dict[str, Any] = {
            "status": "success",
            "query": query,
            "collection": collection,
            "generation": active.generation if active else None,
            "count": 0,
            "results": [],
            "withheld": [],
            "strategy_requested": strategy,
            "strategies_observed": [],
            "degradation": [],
        }
        if active is None:
            return {**report, "status": "not_indexed", "degradation": ["run_index_code"]}
        source_root = self.root / active.source_root
        if not self._allowed(source_root):
            return {
                **report,
                "status": "error",
                "error": "Indexed root is outside the permitted directories",
            }
        if not active.chunks:
            return report
        try:
            info = await api.collection_info(active.physical_collection)
            if info.count != active.chunks:
                return {**report, "status": "error", "degradation": ["generation_changed"]}
            batch = await api.retrieve(
                query,
                collection=active.physical_collection,
                top_k=min(top_k, _MAX_HITS),
                strategy=strategy,
                retrieval_config=retrieval_config,
            )
        except CollectionNotFoundError:
            return {**report, "status": "error", "degradation": ["generation_unavailable"]}

        observed = sorted(
            {chunk.strategy for chunk in batch.results if chunk.strategy != "unknown"}
        )
        report["strategies_observed"] = observed
        if strategy == "hybrid" and observed == ["vector"]:
            report["degradation"].append("sparse_unavailable")
        budget = _MAX_EXCERPT_BYTES
        seen = set()
        for chunk in batch.results[:_MAX_HITS]:
            evidence = await asyncio.to_thread(self._verify, source_root, chunk)
            if evidence["status"] != "current":
                report["withheld"].append(evidence)
                continue
            locator = (
                evidence["file_path"],
                evidence["start_line"],
                evidence["end_line"],
                evidence["file_revision"],
            )
            if locator in seen:
                continue
            seen.add(locator)
            cost = len(json.dumps(evidence, ensure_ascii=False).encode("utf-8"))
            if cost > budget:
                if "output_budget" not in report["degradation"]:
                    report["degradation"].append("output_budget")
                continue
            budget -= cost
            report["results"].append(evidence)
        report["count"] = len(report["results"])
        return report

    def _verify(self, source_root: Path, chunk: Any) -> dict:
        metadata = chunk.metadata
        relative = metadata.get("file_path")
        if not isinstance(relative, str) or not relative:
            return {"status": "unverifiable", "reason": "invalid_path"}
        candidate = Path(relative)
        path = source_root / candidate
        if candidate.is_absolute() or ".." in candidate.parts or not self._allowed(path):
            return {"status": "unverifiable", "reason": "invalid_path"}
        entry = {"file_path": path.relative_to(self.root).as_posix()}
        revision = metadata.get("source_revision")
        if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
            return {**entry, "status": "unverifiable", "reason": "missing_revision"}
        try:
            if path.resolve(strict=True) != path:
                return {**entry, "status": "unverifiable", "reason": "source_is_symlink"}
            data = _read_source(path)
        except FileNotFoundError:
            return {**entry, "status": "missing", "indexed_revision": revision}
        except (OSError, RuntimeError, ValueError) as exc:
            reason = (
                "source_is_symlink"
                if getattr(exc, "errno", None) == errno.ELOOP
                else "source_unreadable"
            )
            return {**entry, "status": "unverifiable", "reason": reason}
        if data is None:
            return {**entry, "status": "unverifiable", "reason": "unsupported_source"}
        current = byte_revision(data)
        if current != revision:
            return {
                **entry,
                "status": "stale",
                "indexed_revision": revision,
                "file_revision": current,
            }
        start, end = metadata.get("start_line"), metadata.get("end_line")
        normalized = (
            data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        )
        lines = normalized.removesuffix("\n").split("\n")
        if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
            return {**entry, "status": "unverifiable", "reason": "invalid_span"}
        excerpt = "\n".join(lines[start - 1 : end])
        if excerpt.strip() != chunk.content.strip():
            return {**entry, "status": "unverifiable", "reason": "span_mismatch"}
        citation = {
            "source": entry["file_path"],
            "start_line": start,
            "end_line": end,
            "chunk_id": chunk.chunk_id,
            "provenance": {"file_revision": current},
        }
        evidence = {
            **entry,
            "status": "current",
            "content": excerpt,
            "file_revision": current,
            "start_line": start,
            "end_line": end,
            "chunk_id": chunk.chunk_id,
            "score": chunk.score,
            "strategy": chunk.strategy,
            "source_kind": "working_tree",
            "excerpt_revision": byte_revision(excerpt.encode()),
            "citation": citation,
        }
        for field in ("chunk_type", "language"):
            if isinstance(metadata.get(field), str):
                evidence[field] = metadata[field]
        return evidence
