"""Recall verified local source pages from a stable worker's settled history."""

import asyncio
import json
from itertools import pairwise
from pathlib import Path

from wairu.plugins.base import ToolDefinition
from wairu.sessions.saved_text_reads import (
    _numbered_window,
    saved_text_page,
    valid_saved_text_source,
)
from wairu.sessions.swarm_history_inputs import _worker_lineage
from wairu.sessions.swarm_reads import (
    _PAIR_BOUNDARY,
    READ_PAGE_SIZE,
    _read_table,
    _verified_row,
    _verify_feedback,
)
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT

READ_WORKER_HISTORY = "read_worker_history"


def archive_cursor(db):
    if not _read_table(db, "swarm_file_reads"):
        return 0
    return db.execute("SELECT coalesce(max(seq), 0) FROM swarm_file_reads").fetchone()[0]


def archive_positions(db, turn):
    """Resolve the exact source sessions and generation ceilings in this continuation."""
    worker = turn.worker
    manifest = db.execute(
        "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (worker.batch,),
    ).fetchone()
    lineage = _worker_lineage(db, worker, json.loads(manifest["body"]))
    positions = [
        [previous.batch, previous.member, successor.source["history"]["session_id"], successor.source["generation"]]
        for previous, successor in pairwise(lineage)
    ]
    if turn.iteration:
        positions.append([worker.batch, worker.member, worker.session, worker.generation])
    return positions


class WorkerReadArchive:
    def __init__(self, turn, allowed):
        self.turn = turn
        self.allowed = allowed

    def definition(self):
        return ToolDefinition(
            name=READ_WORKER_HISTORY,
            description=(
                "List verified source reads from your earlier assignments and iterations. Optional path filters the list. "
                "Pass a receipt to reopen its exact saved numbered lines at the recorded revision. "
                "Use line or byte_offset to select a position. Read the current file before preparing a new edit."
            ),
            parameters={"type": "object", "properties": {
                "path": {"type": "string", "description": "Exact path relative to your current workspace or worktree."},
                "before": {"type": "integer", "minimum": 1, "description": "Use next_before from a previous listing."},
                "receipt": {"type": "integer", "minimum": 1, "description": "Receipt number from the listing."},
                "line": {"type": "integer", "minimum": 1},
                "byte_offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT},
            }, "additionalProperties": False},
            handler=self.read, idempotent=True,
        )

    def _rows(self, db, *, before, path, receipt):
        turn = self.turn
        if not turn.opened["worker_read_archive_through"] or not _read_table(db, "swarm_read_feedback"):
            return []
        positions = archive_positions(db, turn)
        if not positions:
            return []
        return db.execute(
            """SELECT r.seq,r.id,r.batch,r.member,r.generation,r.body,r.confirmation
                FROM json_each(?) p JOIN swarm_file_reads r ON r.batch=json_extract(p.value,'$[0]')
                   AND r.member=json_extract(p.value,'$[1]')
                JOIN swarm_read_feedback f ON f.id=r.id
                WHERE r.seq<=? AND (? IS NULL OR r.seq<?) AND (? IS NULL OR r.seq=?)
                AND (? IS NULL OR json_extract(r.body,'$.source')=?)
                AND json_extract(r.body,'$.session')=json_extract(p.value,'$[2]')
                AND r.generation<=json_extract(p.value,'$[3]')
                AND json_extract(r.confirmation,'$.boundary')=?
                AND coalesce(json_extract(r.confirmation,'$.confirmed_generation'),r.generation)<=json_extract(p.value,'$[3]')
                AND json_type(r.body,'$.committed_source') IS NULL
                ORDER BY r.seq DESC LIMIT ?""",
            (json.dumps(positions), turn.opened["worker_read_archive_through"], before, before,
             receipt, receipt, path, path, _PAIR_BOUNDARY, 1 if receipt else READ_PAGE_SIZE + 1),
        ).fetchall()

    def _visible(self, stored):
        worker = self.turn.worker
        read = _verified_row(stored, worker.workspace, stored["batch"])
        source = read["source"]
        if not valid_saved_text_source(source):
            raise ValueError("Invalid archived source path")
        root = Path(read.get("source_root", read["workspace"]))
        checkout = worker.checkout
        target_root = checkout.root if checkout else Path(worker.workspace)
        if root != target_root or read.get("source_checkout") != (checkout.binding["assignment"] if checkout else None):
            return None
        tool = "read_file_ranges" if "range_index" in read else "read_file_lines"
        if not self.allowed(tool, source):
            return None
        public = {"receipt": read["sequence"], "batch_id": read["batch"], "member": read["member"], "path": source,
                  "revision": read["revision"], "first_line": read["first"], "last_line": read["last"]}
        if "range_index" in read:
            public["batch_index"] = read["range_index"] + 1
        return read, tool, public

    def _read(self, path, before, receipt, line, byte_offset, limit):
        with self.turn.journal.transaction() as db:
            db.execute("BEGIN")
            rows = self._rows(db, before=before, path=path, receipt=receipt)
            visible = [item for row in rows[:READ_PAGE_SIZE] if (item := self._visible(row)) is not None]
            if receipt is None:
                return {"reads": [item[2] for item in visible],
                        "next_before": rows[READ_PAGE_SIZE - 1]["seq"] if len(rows) > READ_PAGE_SIZE else None}
            if not visible:
                raise ValueError("Saved worker read is unavailable")
            [(read, tool, public)] = visible
            content = db.execute("SELECT content FROM swarm_read_feedback WHERE id=?", (read["id"],)).fetchone()["content"]
            lines = _verify_feedback(read, content)
            page = json.loads(content)
            if tool == "read_file_ranges":
                page = page["results"][read["range_index"]]
            root = read.get("source_root", read["workspace"])
            if (page.get("path"), page.get("revision"), page.get("offset"), page.get("column_offset", 0)) != (
                str(Path(root) / read["source"]), read["revision"], read["first"], read["first_column"],
            ) or not lines or len(lines) != read["last"] - read["first"] + 1:
                raise ValueError("Saved worker read differs from its recorded source")
        if byte_offset is None:
            window = _numbered_window(page, read["first"] if line is None else line, limit, None)
            if window.get("error"):
                raise ValueError(window["error"].replace("byte paging", "byte_offset"))
            window.pop("path")
        else:
            window = {"column_offset": read["first_column"], "source_page_truncated": page.get("truncated", False),
                      **saved_text_page(("\n".join(lines) + "\n").encode(), byte_offset, limit)}
        if not self.allowed(tool, read["source"]):
            raise ValueError("Saved worker read is unavailable")
        return {"scope": "historical worker source", **public, **window}

    async def read(self, path=None, before=None, receipt=None, line=None, byte_offset=None, limit=1024):
        if path is not None and not valid_saved_text_source(path):
            raise ValueError("Pass a path relative to the current source root")
        if any(value is not None and (type(value) is not int or not 0 < value < 2**63)
               for value in (before, receipt, line)):
            raise ValueError("Invalid worker history cursor or line")
        if receipt is not None and (path is not None or before is not None or (line is not None and byte_offset is not None)):
            raise ValueError("Choose a receipt with line or byte_offset, or list with path and before")
        if receipt is None and (line is not None or byte_offset is not None):
            raise ValueError("Choose a saved read receipt before selecting a position")
        return await asyncio.to_thread(self._read, path, before, receipt, line, byte_offset, limit)
