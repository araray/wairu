"""Checkout-scoped semantic generations and live source verification."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import re
import sqlite3
import stat
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import ExitStack, asynccontextmanager
from dataclasses import asdict, dataclass
from functools import partial
from importlib import import_module
from itertools import chain, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from wairu.git_environment import GitOutputLimit, read_git_output
from wairu.plugins.code_dependencies import find_dependencies, parse_dependency_query
from wairu.plugins.lexical_search import (
    SearchBudget,
    SearchPageError,
    indexed_lines,
    indexed_read_coordinates,
    inherited_ignore_rules,
    line_match,
)
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    JournalWriter,
    SessionJournal,
    UninitializedJournal,
    contract_digest,
    default_journal,
)

if TYPE_CHECKING:
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.lsp_navigation import WorkspaceNavigator

logger = logging.getLogger(__name__)
_CATEGORY = "workspace-code-index"
_MAX_FILE_BYTES = 4 * 1024 * 1024
_MAX_EXCERPT_BYTES = 48 * 1024
_MAX_HITS = 50
_MAX_CHANGED_PATHS = 32
_GIT_STATUS_BYTES = 256 * 1024
_GIT_STATUS_SECONDS = 1.0
LOCAL_STALE_OVERLAY = "sparse+live-keyword"
_CANDIDATES_PER_HIT = 3
_GENERATION = re.compile(r"[a-f0-9]{32}")
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_COLLECTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
_STAGING_SCHEMA = """CREATE TABLE IF NOT EXISTS code_index_staging (
    stream TEXT NOT NULL, generation TEXT NOT NULL, PRIMARY KEY (stream, generation)
) WITHOUT ROWID"""
_KEYWORD_STAGING = "code_index_keyword_staging"
_VECTOR_STAGING = "code_index_staging"
_STAGING_SCHEMAS = {
    _VECTOR_STAGING: _STAGING_SCHEMA,
    _KEYWORD_STAGING: _STAGING_SCHEMA.replace(_VECTOR_STAGING, _KEYWORD_STAGING),
}
_PRUNED_SCHEMA = """CREATE TABLE IF NOT EXISTS code_index_pruned (
    stream TEXT NOT NULL, seq INTEGER NOT NULL, PRIMARY KEY (stream, seq)
) WITHOUT ROWID"""
_PUBLICATIONS = (
    "FROM events JOIN streams ON events.stream = streams.id "
    "WHERE streams.id = ? AND streams.workspace = ? AND streams.category = ? "
    "AND events.kind = 'code-index.published'"
)
_GRANTED_SOURCES = """
    AND EXISTS (SELECT 1 FROM json_each(?) AS granted
      WHERE granted.value='.' OR json_extract(events.body,'$.source_root')=granted.value
      OR substr(json_extract(events.body,'$.source_root'),1,length(granted.value)+1) = granted.value || '/')
"""


class CodeIndexUnavailable(ValueError):
    """The installed package lacks the workspace index builder's dependency."""


def keyword_snapshot_api():
    """Load the optional index types without opening a store."""
    try:
        snapshots = import_module("semantiscan.retrieval.keyword_snapshot")
        return snapshots.KeywordSnapshot, snapshots.KeywordIndexUnavailableError
    except (ImportError, AttributeError) as exc:
        raise CodeIndexUnavailable(
            "Workspace index builds require Semantiscan's keyword snapshot support. "
            "Install it with `pip install 'wairu[rag]'`. For live search, use `wairu index search QUERY --strategy live-keyword`."
        ) from exc


def _exclude_pruned(db: sqlite3.Connection) -> str:
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'code_index_pruned'").fetchone():
        return ""
    return (
        " AND NOT EXISTS (SELECT 1 FROM code_index_pruned p "
        "WHERE p.stream = events.stream AND p.seq = events.seq)"
    )


def is_code_identifier(query: str) -> bool:
    name = query.strip()
    return len(name) <= 256 and name.replace("$", "_").isidentifier()


def _search_report(query: str, collection: str, strategy: str) -> dict[str, Any]:
    return {
        "status": "success",
        "query": query,
        "collection": collection,
        "generation": None,
        "count": 0,
        "results": [],
        "withheld": [],
        "strategy_requested": strategy,
        "strategies_observed": [],
        "retrieval_components": [],
        "degradation": [],
    }


def _live_evidence(root: Path, match: dict, *, symbol: dict | None = None) -> dict:
    path = Path(match["file"]).relative_to(root).as_posix()
    line = match["line"]
    revision = match["revision"]
    excerpt = match["content"]
    return {
        "status": "current",
        "file_path": path,
        "start_line": line,
        "end_line": line,
        "column": match["column"],
        "end_column": match["end_column"],
        "content_offset": match["content_offset"],
        "content": excerpt,
        "file_revision": revision,
        "excerpt_revision": byte_revision(excerpt.encode()),
        "score": 1.0,
        "strategy": "lsp" if symbol else "lexical",
        "source_kind": "working_tree",
        "next_read": match["next_read"],
        **({"symbol": {**symbol, "kind": match["kind"]}} if symbol else {}),
        "citation": {
            "source": path,
            "start_line": line,
            "end_line": line,
            "provenance": {"file_revision": revision},
        },
    }


@dataclass(frozen=True)
class CodeGeneration:
    generation: str
    source_root: str
    chunks: int
    keyword_index: bool = False
    vector_index: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.generation, str) or not _GENERATION.fullmatch(self.generation):
            raise ValueError("Invalid code index generation")
        if type(self.vector_index) is not bool or (not self.vector_index and self.keyword_index is not True):
            raise ValueError("Invalid index generation capabilities")

    @property
    def physical_collection(self) -> str:
        return _physical_collection(self.generation)


def _physical_collection(generation: str) -> str:
    return f"wairu-code-{generation}"


def _keyword_path(journal: SessionJournal, generation: str) -> Path:
    return journal.path.parent / "keyword-index" / f"{generation}.sqlite3"


def _drop_keyword_index(path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)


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


def _staged_generations(journal: SessionJournal, stream: str, table: str) -> list[str]:
    try:
        with journal.transaction() as db:
            if db.execute(
                "SELECT 1 FROM sqlite_schema WHERE name = ?", (table,),
            ).fetchone():
                return [
                    row["generation"]
                    for row in db.execute(
                        f"SELECT generation FROM {table} WHERE stream = ?",
                        (stream,),
                    )
                ]
    except (FileNotFoundError, UninitializedJournal):
        pass
    return []


def _still_staged(journal: SessionJournal, stream: str, generation: str, table: str) -> bool:
    with journal.transaction() as db:
        return (
            db.execute(
                f"SELECT 1 FROM {table} WHERE stream = ? AND generation = ?",
                (stream, generation),
            ).fetchone()
            is not None
        )


def _retire_stage(db: sqlite3.Connection, stream: str, generation: str, table: str) -> None:
    db.execute(
        f"DELETE FROM {table} WHERE stream = ? AND generation = ?",
        (stream, generation),
    )


async def _delete_collection(api: Any, name: str) -> bool:
    try:
        await api.delete_collection(name, force=True)
        return name not in await api.list_collections()
    except Exception as exc:
        logger.debug("Could not remove code generation: %s", type(exc).__name__)
        return False


class WorkspaceCodeIndex:
    def __init__(self, root: Path, cwd: Path, allowed_dirs: tuple[str, ...]) -> None:
        self.root = root
        self.cwd = cwd
        self.allowed_dirs = tuple(Path(path).expanduser().resolve() for path in allowed_dirs)

    def _allowed(self, path: Path) -> bool:
        return path.is_relative_to(self.root) and (
            not self.allowed_dirs or any(path.is_relative_to(root) for root in self.allowed_dirs)
        )

    def collection_stream(self, collection: str) -> str:
        if not _COLLECTION.fullmatch(collection):
            raise ValueError(
                "Use a collection name of 1 to 63 letters, digits, dots, dashes or underscores"
            )
        return contract_digest(
            {"workspace": str(self.root), "category": _CATEGORY, "collection": collection}
        )

    def _active(self, journal: SessionJournal, stream: str) -> tuple[int, CodeGeneration | None]:
        try:
            with journal.transaction() as db:
                row = db.execute(
                    "SELECT events.seq, events.body " + _PUBLICATIONS + " ORDER BY events.seq DESC LIMIT 1",
                    (stream, str(self.root), _CATEGORY),
                ).fetchone()
        except (FileNotFoundError, UninitializedJournal):
            return 0, None
        if row is None:
            return 0, None
        return row["seq"], CodeGeneration(**json.loads(row["body"]))

    @asynccontextmanager
    async def _pin_active(self, journal: SessionJournal, collection: str):
        stream = self.collection_stream(collection)
        deadline = asyncio.get_running_loop().time() + 1.0
        while True:
            seq, generation = self._active(journal, stream)
            if generation is None:
                yield None
                return
            with ExitStack() as held:
                try:
                    held.enter_context(
                        JournalWriter(
                            journal, str(self.root), collection, _CATEGORY, generation.generation
                        ).claim(shared=True)
                    )
                except CoordinatorBusy:
                    pass
                else:
                    # A publisher may have advanced the pointer before our lease was acquired.
                    if self._active(journal, stream)[0] == seq:
                        yield generation
                        return
            if asyncio.get_running_loop().time() >= deadline:
                raise CoordinatorBusy("The active code index is changing")
            await asyncio.sleep(0.01)

    def _retained(self, journal: SessionJournal, stream: str, generation: str) -> CodeGeneration | None:
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                row = db.execute(
                    """SELECT events.seq, events.body FROM events JOIN streams ON events.stream = streams.id
                       WHERE streams.id = ? AND streams.workspace = ? AND streams.category = ?
                         AND events.kind = 'code-index.published' AND json_extract(events.body, '$.generation') = ?""",
                    (stream, str(self.root), _CATEGORY, generation),
                ).fetchone()
                if row is None:
                    return None
                if db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'code_index_pruned'").fetchone() and db.execute(
                    "SELECT 1 FROM code_index_pruned WHERE stream = ? AND seq = ?", (stream, row["seq"]),
                ).fetchone():
                    return None
        except (FileNotFoundError, UninitializedJournal):
            return None
        return CodeGeneration(**json.loads(row["body"]))

    @asynccontextmanager
    async def _pin_retained(self, journal: SessionJournal, collection: str, generation: str):
        stream = self.collection_stream(collection)
        if self._retained(journal, stream, generation) is None:
            yield None
            return
        with JournalWriter(journal, str(self.root), collection, _CATEGORY, generation).claim(shared=True):
            # Pruning may have finished before this search acquired its lease.
            yield self._retained(journal, stream, generation)

    def list_generations(self, collection: str, *, before: int | None = None, limit: int = 20) -> dict:
        """Read a page of admitted generations without opening a retrieval backend."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Choose a generation page size of 1 to 100")
        if before is not None and (type(before) is not int or not 1 <= before < 2**63):
            raise ValueError("Use a positive index sequence for --before")
        scope = (self.collection_stream(collection), str(self.root), _CATEGORY)
        grants = self._source_grants()
        report = {"status": "success", "collection": collection, "active_generation": None,
                  "generations": [], "next_before": None}
        journal = default_journal()
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                active = db.execute(
                    "SELECT events.seq, events.body " + _PUBLICATIONS + " ORDER BY events.seq DESC LIMIT 1", scope,
                ).fetchone()
                if active is None:
                    return report
                current = CodeGeneration(**json.loads(active["body"]))
                if self._allowed(self.root / current.source_root):
                    report["active_generation"] = current.generation
                rows = db.execute(
                    "SELECT events.seq, events.at, events.body " + _PUBLICATIONS + _exclude_pruned(db)
                    + " AND (? IS NULL OR events.seq < ?)" + _GRANTED_SOURCES + " ORDER BY events.seq DESC LIMIT ?",
                    (*scope, before, before, json.dumps(grants), limit + 1),
                ).fetchall()
                for row in rows[:limit]:
                    generation = CodeGeneration(**json.loads(row["body"]))
                    report["generations"].append({
                        **asdict(generation), "sequence": row["seq"], "published_at": row["at"],
                        "active": row["seq"] == active["seq"],
                        "keyword_available": generation.keyword_index and _keyword_path(journal, generation.generation).is_file(),
                    })
                if len(rows) > limit:
                    report["next_before"] = rows[limit - 1]["seq"]
        except (FileNotFoundError, UninitializedJournal):
            pass
        return report

    def _source_grants(self) -> list[str]:
        if not self.allowed_dirs or any(self.root.is_relative_to(path) for path in self.allowed_dirs):
            return ["."]
        return [path.relative_to(self.root).as_posix() for path in self.allowed_dirs if path.is_relative_to(self.root)]

    def list_keyword_generations(
        self, journal: SessionJournal, *, before: int | None = None, prefix: str = "",
    ) -> dict:
        """Page through local keyword generations across this checkout's collections."""
        limit = 20
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                rows = db.execute(
                    """SELECT events.rowid AS cursor, streams.parent AS collection, events.body,
                              events.seq=streams.tail AS active FROM events JOIN streams ON events.stream=streams.id
                       WHERE streams.workspace=? AND streams.category=? AND events.kind='code-index.published'
                         AND json_type(events.body,'$.keyword_index')='true'
                         AND (? IS NULL OR events.rowid < ?)
                         AND substr(streams.parent || '@' || json_extract(events.body,'$.generation'),
                                    1, length(?)) = ? COLLATE NOCASE"""
                    + _exclude_pruned(db) + _GRANTED_SOURCES + " ORDER BY events.rowid DESC LIMIT ?",
                    (str(self.root), _CATEGORY, before, before, prefix, prefix,
                     json.dumps(self._source_grants()), limit + 1),
                ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            rows = []
        generations = []
        for row in rows[:limit]:
            generation = CodeGeneration(**json.loads(row["body"]))
            source = self.root / generation.source_root
            if source.is_dir() and source.resolve() == source and _keyword_path(journal, generation.generation).is_file():
                generations.append({
                    "collection": row["collection"], "generation": generation.generation,
                    "source_root": generation.source_root, "active": bool(row["active"]),
                })
        return {"generations": generations, "next_before": rows[limit - 1]["cursor"] if len(rows) > limit else None}

    def _obsolete(self, journal: SessionJournal, stream: str, keep: int):
        """Read the active pointer and retention candidates from one journal snapshot."""
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                scope = (stream, str(self.root), _CATEGORY)
                active = db.execute(
                    "SELECT events.seq, events.body " + _PUBLICATIONS + " ORDER BY events.seq DESC LIMIT 1",
                    scope,
                ).fetchone()
                if active is None:
                    return None, []
                current = CodeGeneration(**json.loads(active["body"]))
                if keep >= active["seq"]:
                    return current, []
                cutoff = db.execute(
                    "SELECT events.seq " + _PUBLICATIONS + " ORDER BY events.seq DESC LIMIT 1 OFFSET ?",
                    (*scope, keep - 1),
                ).fetchone()
                if cutoff is None:
                    return current, []
                rows = db.execute(
                    "SELECT events.seq, events.body "
                    + _PUBLICATIONS
                    + " AND events.seq < ?"
                    + _exclude_pruned(db)
                    + " ORDER BY events.seq ASC",
                    (*scope, cutoff["seq"]),
                )
                return current, [
                    (row["seq"], CodeGeneration(**json.loads(row["body"]))) for row in rows
                ]
        except (FileNotFoundError, UninitializedJournal):
            return None, []

    def _swarm_retention(
        self, journal, db, collection: str, generation: CodeGeneration, *,
        discard_closed_swarm_retries: bool, discard_saved_swarm_followups: bool,
    ) -> dict[str, str] | None:
        from wairu.sessions.swarm_follow_up import can_follow_review
        from wairu.sessions.swarm_receipts import read_swarm

        prefix = str(self.root).rstrip("/") + "/"
        goal = db.execute("""
            SELECT json_extract(e.body,'$.id') AS goal FROM streams s
            JOIN events e ON e.stream=s.id AND e.seq=s.tail
            WHERE s.category='verified-goal' AND (s.workspace=? OR substr(s.workspace, 1, length(?))=?)
              AND json_extract(e.body,'$.state') IN ('active','paused')
              AND json_extract(e.body,'$.execution.authority.code_index.collection')=?
              AND json_extract(e.body,'$.execution.authority.code_index.generation')=?
              AND json_extract(e.body,'$.execution.authority.code_index.source_root')=?
            ORDER BY s.id LIMIT 1
            """, (str(self.root), prefix, prefix, collection, generation.generation, generation.source_root)).fetchone()
        if goal is not None:
            return {"status": "retained_for_goal", "goal": goal["goal"]}
        batches = db.execute(
            """SELECT s.id, s.workspace, CASE
                    WHEN a.kind<>'batch.closed' THEN 1
                    WHEN ?=0 AND json_extract(a.body,'$.state') IN ('partial','failed','timed_out','cancelled')
                        AND json_extract(a.body,'$.coding_result') IS NULL THEN 2
                    WHEN ?=0 AND json_extract(o.body,'$.operator_submission.version') IN (1,3,4) THEN 3
                 END AS priority
               FROM streams s
               JOIN events o ON o.stream=s.id AND o.seq=1 AND o.kind='batch.opened'
               JOIN events a ON a.stream=s.id AND a.seq=(SELECT max(seq) FROM events
                    WHERE stream=s.id AND kind IN ('batch.opened','batch.resumed','batch.closed'))
               WHERE s.category='swarm' AND (s.workspace=? OR substr(s.workspace, 1, length(?))=?)
                 AND json_extract(o.body,'$.code_index_grant.collection')=?
                 AND json_extract(o.body,'$.code_index_grant.generation')=?
                 AND json_extract(o.body,'$.code_index_grant.source_root')=?
                 AND priority IS NOT NULL
               ORDER BY priority, s.id""",
            (discard_closed_swarm_retries, discard_saved_swarm_followups,
             str(self.root), prefix, prefix, collection, generation.generation, generation.source_root),
        )
        for batch in batches:
            if batch["priority"] == 1:
                return {"status": "retained_for_swarm", "batch": batch["id"]}
            if batch["priority"] == 2:
                return {"status": "retained_for_swarm_retry", "batch": batch["id"]}
            swarm = read_swarm(journal, batch["workspace"], batch["id"])
            if any(can_follow_review(member) for member in swarm["members"]):
                return {"status": "retained_for_swarm_followup", "batch": batch["id"]}
        return None

    async def prune(
        self, api: Any, collection: str, *, keep: int = 2, dry_run: bool = False,
        discard_closed_swarm_retries: bool = False, discard_saved_swarm_followups: bool = False,
    ) -> dict:
        """Remove superseded generations while respecting live and recorded swarm readers."""
        if type(keep) is not int or keep < 1:
            raise ValueError("Keep at least the active index generation")
        journal = default_journal()
        stream = self.collection_stream(collection)
        active, obsolete = self._obsolete(journal, stream, keep)
        rows: list[dict[str, Any]] = []
        report = {
            "status": "success",
            "collection": collection,
            "keep": keep,
            "dry_run": dry_run,
            "active_generation": active.generation if active else None,
            "generations": rows,
        }
        if not obsolete:
            return report
        present = None
        if not dry_run and api is not None:
            try:
                present = set(await api.list_collections())
            except Exception as exc:
                logger.debug("Could not list old code collections: %s", type(exc).__name__)
        for seq, generation in obsolete:
            row = {"generation": generation.generation}
            if not generation.vector_index:
                row["vector_index"] = False
            if not self._allowed(self.root / generation.source_root):
                row["status"] = "outside_file_scope"
            elif dry_run:
                with journal.transaction() as db:
                    retention = self._swarm_retention(
                        journal, db, collection, generation,
                        discard_closed_swarm_retries=discard_closed_swarm_retries,
                        discard_saved_swarm_followups=discard_saved_swarm_followups,
                    )
                row.update(retention or {"status": "eligible"})
            else:
                row.update(
                    await self._prune_generation(
                        journal,
                        stream,
                        collection,
                        seq,
                        generation,
                        present,
                        api,
                        discard_closed_swarm_retries=discard_closed_swarm_retries,
                        discard_saved_swarm_followups=discard_saved_swarm_followups,
                    )
                )
            rows.append(row)
        if not dry_run and any(row["status"] != "pruned" for row in rows):
            report["status"] = "partial"
        return report

    async def _prune_generation(
        self, journal, stream, collection, seq, generation, present, api, *,
        discard_closed_swarm_retries, discard_saved_swarm_followups,
    ):
        try:
            with JournalWriter(
                journal, str(self.root), collection, _CATEGORY, generation.generation
            ).claim():
                # Only immutable published rows are candidates. A later publication can never reactivate one.
                if self._active(journal, stream)[0] <= seq:
                    return {"status": "active"}
                with journal.transaction(write=True) as db:
                    db.execute(_PRUNED_SCHEMA)
                    if db.execute(
                        "SELECT 1 FROM code_index_pruned WHERE stream = ? AND seq = ?",
                        (stream, seq),
                    ).fetchone():
                        return {"status": "pruned"}
                    # Swarm admission takes the shared generation lease before journaling its grant.
                    if retention := self._swarm_retention(
                        journal, db, collection, generation,
                        discard_closed_swarm_retries=discard_closed_swarm_retries,
                        discard_saved_swarm_followups=discard_saved_swarm_followups,
                    ):
                        return retention
                keyword_path = _keyword_path(journal, generation.generation)
                removed = keyword_path.is_file()
                try:
                    _drop_keyword_index(keyword_path)
                except OSError:
                    return {"status": "keyword_deletion_failed"}
                if generation.vector_index:
                    if present is None:
                        return {"status": "vector_store_unavailable", "keyword_removed": removed}
                    visible = generation.physical_collection in present
                    if not visible and generation.chunks:
                        return {"status": "vector_collection_not_visible", "keyword_removed": removed}
                    if visible and not await _delete_collection(api, generation.physical_collection):
                        return {"status": "vector_deletion_unconfirmed", "keyword_removed": removed}
                with journal.transaction(write=True) as db:
                    db.execute("INSERT INTO code_index_pruned VALUES (?, ?)", (stream, seq))
                return {"status": "pruned", "keyword_removed": removed}
        except CoordinatorBusy:
            return {"status": "in_use"}

    async def _reclaim_unpublished(
        self,
        journal: SessionJournal,
        stream: str,
        collection: str,
        api: Any,
    ) -> int:
        staged = _staged_generations(journal, stream, _VECTOR_STAGING) if api is not None else []
        keyword_staged = _staged_generations(journal, stream, _KEYWORD_STAGING)
        present = set()
        try:
            if staged:
                present = set(await api.list_collections())
        except Exception as exc:
            logger.debug("Could not list unpublished code collections: %s", type(exc).__name__)
        reclaimed = 0
        stages = [(generation, _VECTOR_STAGING) for generation in staged]
        stages.extend((generation, _KEYWORD_STAGING) for generation in keyword_staged)
        for generation, table in stages:
            name = _physical_collection(generation)
            keyword_path = _keyword_path(journal, generation)
            keyword_only = table == _KEYWORD_STAGING
            if not keyword_only and name not in present and not keyword_path.is_file():
                continue
            try:
                with JournalWriter(
                    journal, str(self.root), collection, _CATEGORY, generation
                ).claim():
                    if not _still_staged(journal, stream, generation, table):
                        # The builder may have published while storage was being listed.
                        continue
                    _drop_keyword_index(keyword_path)
                    # Absence may mean this process uses a different vector store.
                    if keyword_only or (name in present and await _delete_collection(api, name)):
                        with journal.transaction(write=True) as db:
                            _retire_stage(db, stream, generation, table)
                        reclaimed += 1
            except CoordinatorBusy:
                continue
        return reclaimed

    def target_directory(self, target_path: str) -> Path:
        path = (self.cwd / Path(target_path).expanduser()).resolve(strict=True)
        if not self._allowed(path) or not path.is_dir():
            raise ValueError("Choose a permitted directory inside this checkout")
        return path

    async def build(
        self,
        api: Any,
        target_path: str,
        collection: str,
        config: dict,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict:
        stream = self.collection_stream(collection)
        path = await asyncio.to_thread(self.target_directory, target_path)
        snapshot_types = await asyncio.to_thread(keyword_snapshot_api)
        journal = default_journal()
        reclaimed = await self._reclaim_unpublished(journal, stream, collection, api)
        generation = uuid4().hex
        with JournalWriter(journal, str(self.root), collection, _CATEGORY, generation).claim():
            report = await self._build_generation(
                journal, stream, generation, path, collection, api, config, progress, snapshot_types,
            )
        return {**report, "staging_reclaimed": reclaimed}

    async def _build_generation(
        self,
        journal: SessionJournal,
        stream: str,
        generation: str,
        path: Path,
        collection: str,
        api: Any,
        config: dict,
        progress: Callable[[int, int], None] | None,
        snapshot_types,
    ) -> dict:
        keyword_snapshot, snapshot_unavailable = snapshot_types
        previous_tail, previous = self._active(journal, stream)
        source_root = path.relative_to(self.root).as_posix()
        physical = _physical_collection(generation)
        keyword_path = _keyword_path(journal, generation)
        keyword_only = api is None
        table = _KEYWORD_STAGING if keyword_only else _VECTOR_STAGING
        with journal.transaction(write=True) as db:
            db.execute(_STAGING_SCHEMAS[table])
            db.execute(f"INSERT INTO {table} VALUES (?, ?)", (stream, generation))
        published = False
        report: dict[str, Any] = {
            "path": source_root,
            "collection": collection,
            "generation": previous.generation if previous else None,
        }
        try:
            try:
                keyword = keyword_snapshot.create(keyword_path)
            except snapshot_unavailable:
                if keyword_only:
                    return {**report, "status": "error", "error": "Keyword builds require SQLite FTS5"}
                keyword = None

            async def store_keywords(chunks):
                await asyncio.to_thread(keyword.add_chunks, chunks)

            if keyword_only:
                from wairu.plugins.code_keyword_build import build_keyword_snapshot

                counts = await build_keyword_snapshot(path, config, partial(_read_for_index, path), keyword, progress)
                stored = counts["chunks_created"]
            else:
                stats = await api.index_codebase(
                    str(path),
                    collection=physical,
                    config=config,
                    snapshot_reader=partial(_read_for_index, path),
                    snapshot_sink=store_keywords if keyword is not None else None,
                    progress_callback=progress,
                )
                counts, stored = stats.to_dict(), stats.chunks_embedded
            report = {
                **counts,
                **report,
                "chunks_stored": stored,
                "keyword_index": keyword is not None,
                **({"vector_index": False} if keyword_only else {}),
            }
            if not keyword_only and (stats.has_errors or stats.chunks_created != stored):
                return {
                    **report,
                    "status": "error",
                    "error": "Index build did not acknowledge every chunk",
                }
            if not keyword_only and stored:
                info = await api.collection_info(physical)
                if info.count != stored:
                    return {
                        **report,
                        "status": "error",
                        "error": "Stored chunk count differs from the build",
                    }
            if keyword is not None and keyword.count() != stored:
                return {
                    **report,
                    "status": "error",
                    "error": "Keyword chunk count differs from the build",
                }
            pointer = {"generation": generation, "source_root": source_root, "chunks": stored,
                       "keyword_index": keyword is not None}
            if keyword_only:
                pointer["vector_index"] = False
            try:
                with journal.transaction(write=True) as db:
                    journal.append_in_transaction(
                        db,
                        stream=stream,
                        workspace=str(self.root),
                        parent=collection,
                        category=_CATEGORY,
                        expected_tail=previous_tail,
                        command=generation,
                        kind="code-index.published",
                        body=pointer,
                    )
                    _retire_stage(db, stream, generation, table)
            except JournalConflict:
                _, active = self._active(journal, stream)
                return {
                    **report,
                    "status": "conflict",
                    "error": "Another index build published first",
                    "generation": active.generation if active else None,
                }
            published = True
            return {**report, "status": "success", "generation": generation}
        finally:
            if not published and _still_staged(journal, stream, generation, table):
                _drop_keyword_index(keyword_path)
                if keyword_only or await _delete_collection(api, physical):
                    with journal.transaction(write=True) as db:
                        _retire_stage(db, stream, generation, table)

    def _live_source_root(self, collection: str, target_path: str) -> Path:
        stream = self.collection_stream(collection)
        _, active = self._active(default_journal(), stream)
        if active:
            source = self.root / active.source_root
        elif target_path == ".":
            source = self.root
        else:
            source = (self.cwd / Path(target_path).expanduser()).resolve(strict=True)
        if not source.is_relative_to(self.root) or not source.is_dir() or source.resolve() != source:
            raise ValueError("Choose a current directory inside this checkout")
        return source

    def _live_file_grants(self) -> list[Path]:
        grants: list[Path] = []
        for root in sorted(self.allowed_dirs or (self.root,)):
            if self.root.is_relative_to(root):
                return [self.root]
            if root.is_relative_to(self.root) and not any(root.is_relative_to(parent) for parent in grants):
                grants.append(root)
        return grants

    async def _live_scope(self, collection: str, target_path: str, path: str = "") -> tuple[Path, list[Path], list[Path]]:
        return await asyncio.to_thread(self._resolve_live_scope, collection, target_path, path)

    def _resolve_live_scope(self, collection: str, target_path: str, path: str) -> tuple[Path, list[Path], list[Path]]:
        source = self._live_source_root(collection, target_path)
        selected = source
        if path:
            relative = Path(path)
            if relative.is_absolute() or any(
                part == ".." or part.lower() in {".git", ".hg", ".svn"} for part in relative.parts
            ):
                raise ValueError("Choose a checkout-relative search path")
            selected = self.root / relative
            if not selected.is_relative_to(source):
                raise ValueError("The search path is outside the collection's source directory")
        grants = self._live_file_grants()
        if any(selected.is_relative_to(root) for root in grants):
            roots = [selected]
        else:
            roots = [root for root in grants if root.is_relative_to(selected)]
        if not roots:
            raise ValueError("The search path is outside the permitted directories")
        if not path:
            return source, roots, grants
        directory = selected.is_dir()
        if selected.resolve() != selected or not (directory or selected.is_file()):
            raise ValueError("Choose an existing file or directory without symlinks")
        return selected if directory else selected.parent, roots, grants

    async def search_dependencies(
        self, query: str, collection: str, *, top_k: int, target_path: str, files_config: dict,
        cpp_include_roots: list | None = None,
        cpp_quote_include_roots: list | None = None,
        cpp_compilation_database: str = "",
    ) -> dict:
        from wairu.plugins.builtin.files import FilesPlugin

        report = _search_report(query, collection, "dependency")
        request = parse_dependency_query(query, explicit=True)
        if request is None:
            return {
                **report, "status": "error",
                "error": "Supply a Python module, a Python, JavaScript, TypeScript or C++ file, or a dependency question",
            }
        source, roots, grants = await self._live_scope(collection, target_path)
        files = FilesPlugin(files_config)
        await files.initialize()
        budget = SearchBudget(files.search_timeout)
        try:
            async with asyncio.timeout(files.search_timeout):
                dependency = await asyncio.to_thread(
                    find_dependencies, self.root, source, roots, grants, request,
                    max(1, min(top_k, _MAX_HITS)), budget,
                    cpp_include_roots=cpp_include_roots,
                    cpp_quote_include_roots=cpp_quote_include_roots,
                    cpp_compilation_database=cpp_compilation_database,
                )
        except ImportError:
            return {**report, "status": "unavailable", "degradation": ["dependency_reader_unavailable"]}
        except TimeoutError:
            return {**report, "status": "unavailable", "degradation": ["dependency_search_timeout"]}
        except SearchPageError as exc:
            return {**report, "status": "unavailable", "degradation": [exc.code]}
        finally:
            budget.stop.set()
        report.update(dependency)
        report["source_root"] = source.relative_to(self.root).as_posix()
        hits = report["results"]
        remaining = _MAX_EXCERPT_BYTES
        count = 0
        for hit in hits:
            remaining -= len(json.dumps(hit, ensure_ascii=False).encode("utf-8"))
            if remaining < 0:
                report["degradation"].append("output_budget")
                break
            count += 1
        report["results"] = hits[:count]
        report["count"] = count
        report["strategies_observed"] = ["dependency"] if count else []
        report["degradation"] = list(dict.fromkeys(report["degradation"]))
        return report

    async def _git_keyword_paths(self, source, grants, notes):
        if not (self.root / ".git").exists():
            return ()
        try:
            async with asyncio.timeout(_GIT_STATUS_SECONDS):
                output = await read_git_output(
                    self.root, "-c", "core.fsmonitor=false", "status", "--porcelain=v1", "-z",
                    "--untracked-files=all", "--no-renames", "--ignore-submodules=all",
                    "--", source.relative_to(self.root).as_posix(), limit=_GIT_STATUS_BYTES,
                )
        except (TimeoutError, GitOutputLimit):
            notes.append("working_tree_status_limit")
            return ()
        except ValueError:
            notes.append("working_tree_status_unavailable")
            return ()
        eligible = []
        for row in output.split(b"\0"):
            if row[2:3] != b" " or b"D" in row[:2]:
                continue
            relative = Path(os.fsdecode(row[3:]))
            if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                continue
            path = self.root / relative
            if path.is_relative_to(source) and any(path.is_relative_to(grant) for grant in grants):
                eligible.append(path)
        return tuple(eligible)

    async def refresh_live_keywords(self, report: dict, *, top_k: int, files_config: dict) -> None:
        """Blend verified index hits with bounded live matches from changed files."""
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.plugins.code_keywords import find_keywords, keyword_terms

        indexed = report["results"]
        source = self.root / report["source_root"]
        limit = max(1, min(top_k, _MAX_HITS))
        if limit < 2 or not (terms := keyword_terms(report["query"])):
            return
        covered = {self.root / row["file_path"] for row in indexed}
        stale = dict.fromkeys(
            path for row in report["withheld"] if row["status"] == "stale"
            and (path := self.root / row["file_path"]) not in covered
            and path.is_relative_to(source) and self._allowed(path)
        )
        notes = report["degradation"]
        grants = self._live_file_grants()
        changed = await self._git_keyword_paths(source, grants, notes)
        git_paths = tuple(path for path in changed if path not in covered and path not in stale)
        selected = (*stale, *git_paths)
        if not selected:
            return
        if len(selected) > _MAX_CHANGED_PATHS:
            notes.append("working_tree_refresh_path_limit")
        files = FilesPlugin(files_config)
        await files.initialize()
        budget = SearchBudget(files.search_timeout)
        try:
            async with asyncio.timeout(files.search_timeout):
                ranked = await asyncio.to_thread(
                    find_keywords, (), grants, terms, limit, budget, selected=selected[:_MAX_CHANGED_PATHS],
                )
        except TimeoutError:
            notes.append("working_tree_refresh_timeout")
            return
        except SearchPageError as exc:
            notes.append(exc.code)
            return
        finally:
            budget.stop.set()

        if stale:
            report["retrieval_components"].append("stale_keyword_scan")
        if git_paths and len(stale) < _MAX_CHANGED_PATHS:
            report["retrieval_components"].append("working_tree_keyword_scan")
        notes.extend(ranked["degradation"])
        if ranked["skipped"]:
            report["skipped"] = dict(Counter(report.get("skipped", {})) + Counter(ranked["skipped"]))
        if not ranked["matches"]:
            return
        live = [{**_live_evidence(self.root, match), "strategy": "live-keyword", "score": score}
                for match, score in ranked["matches"]]
        remaining, merged = _MAX_EXCERPT_BYTES, []
        for hit in chain.from_iterable(zip_longest(indexed, live)):
            if len(merged) == limit:
                break
            if hit is None:
                continue
            size = len(json.dumps(hit, ensure_ascii=False).encode("utf-8"))
            if size > remaining:
                if "output_budget" not in notes:
                    notes.append("output_budget")
                continue
            remaining -= size
            merged.append(hit)
        if any(row["strategy"] == "live-keyword" for row in merged):
            report.update(results=merged, count=len(merged), strategy_selected=LOCAL_STALE_OVERLAY)
            report["strategies_observed"].append("live-keyword")

    async def search_live(
        self, query: str, collection: str, *, top_k: int, target_path: str, files_config: dict,
        navigator: WorkspaceNavigator | None = None, path: str = "", regex: bool = False,
        scope: tuple[Path, list[Path], list[Path]] | None = None,
    ) -> dict:
        from wairu.plugins.builtin.files import FilesPlugin

        strategy = "regex" if regex else "lexical"
        report = _search_report(query, collection, strategy)
        name = query if regex else query.strip()
        if not 1 <= len(name) <= 256 or name.splitlines() != [name]:
            return {
                **report, "status": "error",
                "error": f"{strategy.capitalize()} search takes 1 to 256 characters on one line",
            }
        identifier = not regex and is_code_identifier(name)
        pattern = name if regex else re.escape(name)
        if identifier:
            pattern = rf"(?<![\p{{XID_Continue}}$]){pattern}(?![\p{{XID_Continue}}$])"
        source, roots, grants = scope if scope is not None else await self._live_scope(collection, target_path, path)
        files = FilesPlugin({
            **files_config, "allowed_dirs": [str(root) for root in grants], "_canonical_search": True,
        })
        await files.initialize()
        limit = max(1, min(top_k, _MAX_HITS))
        if identifier and navigator is not None and navigator.profiles:
            async with asyncio.TaskGroup() as group:
                text_search = group.create_task(self._live_text(files, pattern, roots, max(limit, 4)))
                symbol_search = group.create_task(self._live_symbols(
                    navigator, source, grants, name, pattern, text_search,
                ))
            text, (servers, profile_limit) = text_search.result(), symbol_search.result()
        else:
            text, servers, profile_limit = await self._live_text(files, pattern, roots, limit), [], False

        definitions = []
        degradation = [*text["degradation"]]
        components = [] if "error" in text else ["live_text"]
        if servers:
            report["language_servers"] = []
            for server in servers:
                matches = server.pop("matches", [])
                source_symbol = {"server": server["server"], "method": server.get("method", "workspace_symbol")}
                definitions.extend(_live_evidence(self.root, row, symbol=source_symbol) for row in matches)
                report["language_servers"].append({**server, "count": len(matches)})
            if any(row["status"] == "success" for row in servers):
                components.insert(0, "workspace_symbol")
            if any(row.get("definition_status") == "success" for row in servers):
                components.insert(0, "lsp_definition")
            if profile_limit:
                degradation.append("lsp_server_limit")
            if any(row["status"] != "success" or row.get("truncated") or row.get("omitted")
                   or row.get("definition_status", "success") != "success" for row in servers):
                degradation.append("lsp_incomplete")

        seen = set()
        budget = _MAX_EXCERPT_BYTES
        results = []
        for hit in (*definitions, *(_live_evidence(self.root, row) for row in text["matches"])):
            if regex:
                hit["strategy"] = "regex"
                if hit["end_column"] > hit["content_offset"] + len(hit["content"]):
                    hit["excerpt_truncated"] = True
            locator = hit["file_path"], hit["start_line"], hit["file_revision"]
            if locator in seen:
                continue
            if len(results) == limit:
                degradation.append("result_limit")
                break
            cost = len(json.dumps(hit, ensure_ascii=False).encode("utf-8"))
            if cost > budget:
                degradation.append("output_budget")
                break
            seen.add(locator)
            budget -= cost
            results.append(hit)
        return {
            **report,
            "source_root": source.relative_to(self.root).as_posix(),
            **({"search_path": Path(path).as_posix()} if path else {}),
            "count": len(results),
            "results": results,
            "strategies_observed": list(dict.fromkeys(row["strategy"] for row in results)),
            "retrieval_components": components,
            "degradation": list(dict.fromkeys(degradation)),
            **({"skipped": text["skipped"]} if text["skipped"] else {}),
            **({"status": "error", "error": text["error"]} if "error" in text and not results else {}),
        }

    async def search_live_keywords(
        self, query: str, collection: str, *, top_k: int, target_path: str, files_config: dict,
    ) -> dict:
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.plugins.code_keywords import find_keywords, keyword_terms

        report = _search_report(query, collection, "live-keyword")
        terms = keyword_terms(query)
        if len(query) > 4096 or not terms:
            return {**report, "status": "error", "error": "Enter search terms in a query of up to 4096 characters"}
        source, roots, grants = await self._live_scope(collection, target_path)
        files = FilesPlugin(files_config)
        await files.initialize()
        deadline = SearchBudget(files.search_timeout)
        limit = max(1, min(top_k, _MAX_HITS))
        try:
            async with asyncio.timeout(files.search_timeout):
                ranked = await asyncio.to_thread(find_keywords, roots, grants, terms, limit, deadline)
        except TimeoutError:
            return {**report, "status": "unavailable", "degradation": ["search_timeout"]}
        except SearchPageError as exc:
            return {**report, "status": "unavailable", "error": str(exc), "degradation": [exc.code]}
        finally:
            deadline.stop.set()
        report["source_root"] = source.relative_to(self.root).as_posix()
        report["retrieval_components"].append("live_keyword_scan")
        report["degradation"].extend(ranked["degradation"])
        if ranked["skipped"]:
            report["skipped"] = ranked["skipped"]
        remaining = _MAX_EXCERPT_BYTES
        for match, score in ranked["matches"]:
            hit = _live_evidence(self.root, match)
            hit.update(strategy="live-keyword", score=score)
            remaining -= len(json.dumps(hit, ensure_ascii=False).encode("utf-8"))
            if remaining < 0:
                report["degradation"].append("output_budget")
                break
            report["results"].append(hit)
        report["count"] = len(report["results"])
        if report["count"]:
            report["strategies_observed"].append("live-keyword")
        return report

    async def search_cpp_symbols(
        self, query: str, collection: str, *, top_k: int, target_path: str, files_config: dict,
        settings: dict, path: str = "",
    ) -> dict:
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.plugins.code_symbols import cpp_symbol_name, find_cpp_symbols

        strategy = "cpp-symbol"
        report = _search_report(query, collection, strategy)
        name = cpp_symbol_name(query)
        if name is None:
            return {**report, "status": "error", "error": "Use a qualified C++ name such as Namespace::Type::member"}
        source, roots, grants = await self._live_scope(collection, target_path, path)
        files = FilesPlugin(files_config)
        await files.initialize()
        budget = SearchBudget(files.search_timeout)
        limit = max(1, min(top_k, _MAX_HITS))
        try:
            async with asyncio.timeout(files.search_timeout):
                matches, skipped, notes = await asyncio.to_thread(
                    find_cpp_symbols, name, roots, grants, limit, budget, settings,
                )
        except (ImportError, OSError):
            return {**report, "status": "unavailable", "degradation": ["cpp_symbol_parser_unavailable"],
                    "error": "C++ symbol search needs Semantiscan with the Tree-sitter C++ grammar"}
        except TimeoutError:
            return {**report, "status": "unavailable", "degradation": ["search_timeout"]}
        except SearchPageError as exc:
            return {**report, "status": "unavailable", "error": str(exc), "degradation": [exc.code]}
        finally:
            budget.stop.set()
        report.update(source_root=source.relative_to(self.root).as_posix(), retrieval_components=["cpp_declarations"],
                      degradation=notes, **({"skipped": skipped} if skipped else {}))
        if path:
            report["search_path"] = Path(path).as_posix()
        remaining = _MAX_EXCERPT_BYTES
        for file, row, text, revision, declaration in matches:
            match = line_match(file, row, text, revision, 0, min(1, len(text)))
            hit = _live_evidence(self.root, match)
            hit.pop("column")
            hit.pop("end_column")
            hit.update(strategy=strategy, declaration={
                "qualified_name": declaration.qualified_name,
                **({"selector": declaration.selector} if declaration.selector and len(declaration.selector) <= 256 else {}),
            })
            remaining -= len(json.dumps(hit, ensure_ascii=False).encode("utf-8"))
            if remaining < 0:
                report["degradation"].append("output_budget")
                break
            report["results"].append(hit)
        report["count"] = len(report["results"])
        if report["count"]:
            report["strategies_observed"].append(strategy)
        return report

    @staticmethod
    async def _live_symbols(navigator, source, grants, name, pattern, text_search):
        deadline = asyncio.get_running_loop().time() + navigator.timeout
        budget = SearchBudget(navigator.timeout)

        def accepts_path(path: Path) -> bool:
            if not path.is_relative_to(source) or any(
                part.lower() in {".git", ".hg", ".svn"} for part in path.relative_to(source).parts
            ):
                return False
            grant = next((root for root in grants if path.is_relative_to(root)), None)
            return grant is not None and inherited_ignore_rules(grant, path, directory=False, budget=budget) is not None

        try:
            reports, limited = await navigator.workspace_symbols(name, pattern, accepts_path, deadline)
            matches = (await text_search)["matches"]
            await navigator.find_definitions(reports, matches, pattern, accepts_path, deadline)
            return reports, limited
        finally:
            budget.stop.set()

    @staticmethod
    async def _live_text(files: FilesPlugin, pattern: str, roots: list[Path], limit: int) -> dict:
        matches: list[dict] = []
        skipped: Counter[str] = Counter()
        truncated = False
        failure = {"matches": [], "skipped": {}}
        try:
            async with asyncio.timeout(files.search_timeout):
                for root in roots:
                    if len(matches) == limit:
                        truncated = True
                        break
                    page = await files.grep(pattern, str(root), max_results=limit - len(matches), include_ignored=False)
                    if "error" in page:
                        return {
                            **failure, "error": page["error"],
                            "degradation": [page.get("code", "lexical_unavailable")],
                        }
                    matches.extend(page["matches"])
                    skipped.update(page.get("skipped", {}))
                    truncated |= page["truncated"]
        except TimeoutError:
            return {**failure, "error": "The live search ran out of time", "degradation": ["search_timeout"]}
        return {"matches": matches, "skipped": dict(skipped), "degradation": ["result_limit"] if truncated else []}

    async def search(
        self,
        api: Any,
        query: str,
        collection: str,
        *,
        top_k: int,
        strategy: str,
        retrieval_config: dict | None,
        api_factory: Callable[[], Awaitable[Any]] | None = None,
        generation: str | None = None,
        journal: SessionJournal | None = None,
        source_view: WorkspaceCodeIndex | None = None,
    ) -> dict:
        journal = journal if journal is not None else default_journal()
        report = _search_report(query, collection, strategy)
        if generation is not None:
            if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
                return {**report, "status": "error", "error": "Use a 32-character hexadecimal code index generation ID"}
            if strategy not in {"sparse", "dense", "hybrid"}:
                return {**report, "status": "error", "error": "Choose sparse, dense, or hybrid for a retained generation"}
            report["generation"] = generation
        try:
            pin = self._pin_active(journal, collection) if generation is None else self._pin_retained(
                journal, collection, generation,
            )
            async with pin as active:
                if active is None:
                    if generation is not None:
                        return {**report, "status": "generation_unavailable",
                                "error": "That generation is unavailable in this checkout and collection"}
                    return {**report, "status": "not_indexed", "degradation": ["run_index_code"]}
                report["generation"] = active.generation
                return await self._search_pinned(
                    journal,
                    active,
                    api,
                    query,
                    top_k,
                    strategy,
                    retrieval_config or {},
                    report,
                    api_factory,
                    source_view=source_view,
                )
        except CoordinatorBusy:
            return {**report, "status": "error", "degradation": ["generation_busy"]}

    async def _search_pinned(
        self,
        journal,
        active,
        api,
        query,
        top_k,
        strategy,
        retrieval_config,
        report,
        api_factory,
        *,
        source_view=None,
    ) -> dict:
        view = source_view or self
        source_root = view.root / active.source_root
        if not self._allowed(self.root / active.source_root) or not view._allowed(source_root):
            return {
                **report,
                "status": "error",
                "error": "Indexed root is outside the permitted directories",
            }
        report["source_root"] = active.source_root
        if not active.vector_index:
            report["vector_index"] = False
            if strategy not in ("sparse", "hybrid"):
                return {
                    **report, "status": "error", "degradation": ["vector_not_indexed"],
                    "error": "This generation has only a keyword index. Use sparse search or rebuild with embeddings.",
                }
            if strategy == "hybrid":
                report["degradation"].append("vector_not_indexed")
        if not active.chunks:
            return report
        limit = max(1, min(top_k, _MAX_HITS))
        candidate_limit = min(active.chunks, _CANDIDATES_PER_HIT * limit)
        results = await self._rank(
            journal,
            active,
            api,
            query,
            candidate_limit,
            strategy,
            retrieval_config,
            report,
            api_factory,
        )
        report["strategies_observed"] = sorted(
            {chunk.strategy for chunk in results if chunk.strategy != "unknown"}
        )
        budget = _MAX_EXCERPT_BYTES
        seen = set()
        for rank, chunk in enumerate(results, 1):
            evidence = await asyncio.to_thread(view._verify, source_root, chunk)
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
            evidence["candidate_rank"] = rank
            cost = len(json.dumps(evidence, ensure_ascii=False).encode("utf-8"))
            if cost > budget:
                if "output_budget" not in report["degradation"]:
                    report["degradation"].append("output_budget")
                continue
            budget -= cost
            report["results"].append(evidence)
            if len(report["results"]) == limit:
                break
        report["count"] = len(report["results"])
        if report["count"] < limit and len(results) == candidate_limit < active.chunks:
            report["degradation"].append("verification_candidate_limit")
        return report

    async def _rank(
        self,
        journal: SessionJournal,
        active: CodeGeneration,
        api: Any,
        query: str,
        limit: int,
        strategy: str,
        config: dict,
        report: dict,
        api_factory: Callable[[], Awaitable[Any]] | None,
    ) -> list:
        from semantiscan.exceptions import CollectionNotFoundError, SemantiscanError
        from semantiscan.retrieval.fusion import reciprocal_rank_fusion
        from semantiscan.retrieval.keyword_snapshot import KeywordSnapshot

        components = report["retrieval_components"]
        degraded = report["degradation"]
        keywords = []
        if strategy in ("sparse", "hybrid"):
            if active.keyword_index:
                try:
                    keyword_index = KeywordSnapshot(_keyword_path(journal, active.generation))
                    keywords = await asyncio.to_thread(
                        keyword_index.search,
                        query,
                        top_k=limit,
                        expected_count=active.chunks,
                    )
                    components.append("bm25")
                except (OSError, ValueError, sqlite3.Error) as exc:
                    logger.debug("Keyword search unavailable: %s", type(exc).__name__)
            if not components:
                degraded.append("sparse_unavailable")
            if strategy == "sparse":
                if not components:
                    report["status"] = "error"
                return keywords
            if not active.vector_index:
                if not components:
                    report["status"] = "error"
                return keywords

        dense = []
        dense_strategy = "vector" if strategy == "hybrid" else strategy
        try:
            if api is None and api_factory is not None:
                try:
                    api = await api_factory()
                except Exception as exc:
                    logger.debug("Could not open code search backend: %s", type(exc).__name__)
            if api is None:
                degraded.append("vector_unavailable")
                if not components:
                    report["status"] = "error"
                return keywords[:limit]
            info = await api.collection_info(active.physical_collection)
            if info.count != active.chunks:
                degraded.append("generation_changed")
            else:
                batch = await api.retrieve(
                    query,
                    collection=active.physical_collection,
                    top_k=limit,
                    strategy=dense_strategy,
                    retrieval_config=config,
                )
                dense = batch.results[:limit]
                components.append(dense_strategy)
        except CollectionNotFoundError:
            degraded.append("generation_unavailable")
        except (OSError, SemantiscanError):
            degraded.append("vector_unavailable")
        if not components:
            report["status"] = "error"
        if not (keywords and dense):
            return (keywords or dense)[:limit]
        return reciprocal_rank_fusion(
            keywords,
            dense,
            k=config.get("rrf_k", 60),
            weights=[config.get("keyword_weight", 0.5), config.get("semantic_weight", 0.5)],
            strategy_name="hybrid_rrf",
        )[:limit]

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
        lines = indexed_lines(data)
        if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
            return {**entry, "status": "unverifiable", "reason": "invalid_span"}
        excerpt = "\n".join(lines[start - 1 : end])
        if excerpt.strip() != chunk.content.strip():
            return {**entry, "status": "unverifiable", "reason": "span_mismatch"}
        read_offset, read_limit = indexed_read_coordinates(lines, start, end)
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
            "next_read": {
                "path": str(path),
                "offset": read_offset,
                "limit": read_limit,
                "expected_revision": current,
                "max_chars": 4096,
            },
        }
        for field in ("chunk_type", "language"):
            if isinstance(metadata.get(field), str):
                evidence[field] = metadata[field]
        return evidence
