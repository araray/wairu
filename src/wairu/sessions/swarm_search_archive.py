"""Open earlier ranked source excerpts within a continuing Swarm worker's grant."""

import asyncio
import json
import re

from wairu.plugins.base import ToolDefinition
from wairu.sessions.saved_search_reads import verified_search_excerpts
from wairu.sessions.saved_text_reads import saved_text_page, valid_saved_text_source
from wairu.sessions.swarm_index import INDEX_READER, verified_review_search_in
from wairu.sessions.swarm_read_archive import archive_positions
from wairu.sessions.swarm_reads import READ_PAGE_SIZE
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT

READ_WORKER_SEARCH = "read_worker_search"
_RECEIPT = re.compile(r"([a-f0-9]{32})/([1-9][0-9]{0,18})")


def _coordinate(value):
    if value is None:
        return None, None
    match = _RECEIPT.fullmatch(value) if isinstance(value, str) else None
    if not match or int(match[2]) >= 2**63:
        raise ValueError("Use a receipt from your earlier search listing")
    return match[1], int(match[2])


class WorkerSearchArchive:
    def __init__(self, turn, allowed, grant, root):
        self.turn = turn
        self.allowed = allowed
        self.grant = grant
        self.root = root

    def definition(self):
        selector = {"type": "string", "pattern": f"^{_RECEIPT.pattern}$", "maxLength": 52}
        return ToolDefinition(
            name=READ_WORKER_SEARCH,
            description=(
                "List settled keyword searches from your earlier assignments and iterations. "
                "Pass a receipt to list its accessible hits in their original rank order. "
                "Also pass a rank to reopen the exact historical excerpt with byte offset and limit. "
                "Optional path filters by exact source path. Read the live file before editing."
            ),
            parameters={"type": "object", "properties": {
                "receipt": selector,
                "before": {**selector, "description": "Use next_before from a previous search listing."},
                "rank": {"type": "integer", "minimum": 1},
                "path": {"type": "string", "description": "Exact path relative to the indexed checkout."},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT, "default": 1024},
            }, "additionalProperties": False},
            handler=self.read, idempotent=True,
        )

    def _candidates(self, db, before, receipt):
        worker = self.turn.worker
        positions = archive_positions(db, self.turn)
        if not positions:
            return []
        before_turn, before_seq = _coordinate(before)
        selected_turn, selected_seq = _coordinate(receipt)
        return db.execute(
            """WITH candidates AS (
                SELECT r.stream, r.seq, r.rowid AS position, json_extract(p.value,'$[0]') AS batch,
                       json_extract(p.value,'$[1]') AS member, json_extract(p.value,'$[3]') AS generation,
                       finished.seq AS closed
                FROM json_each(?) p
                JOIN streams s ON s.workspace=? AND s.parent=? AND s.category='swarm-turn'
                JOIN events o ON o.stream=s.id AND o.seq=1 AND o.kind='turn.opened'
                   AND json_extract(o.body,'$.worker.batch')=json_extract(p.value,'$[0]')
                   AND json_extract(o.body,'$.worker.member')=json_extract(p.value,'$[1]')
                   AND json_extract(o.body,'$.llmcore_session_id')=json_extract(p.value,'$[2]')
                JOIN events finished ON finished.stream=s.id AND finished.kind='turn.closed'
                JOIN events boundary ON boundary.stream=? AND boundary.seq=1 AND finished.rowid<boundary.rowid
                JOIN events r ON r.stream=s.id AND r.kind='tool.result' AND r.seq<finished.seq
                   AND json_extract(r.body,'$.result.tool_name')=? AND json_extract(r.body,'$.result.success')=1
            )
            SELECT * FROM candidates
            WHERE (? IS NULL OR (stream=? AND seq=?))
              AND (? IS NULL OR position<(SELECT position FROM candidates WHERE stream=? AND seq=?))
            ORDER BY position DESC LIMIT ?""",
            (json.dumps(positions), worker.workspace, worker.parent, self.turn.id, INDEX_READER,
             selected_turn, selected_turn, selected_seq, before_turn, before_turn, before_seq,
             1 if receipt else READ_PAGE_SIZE + 1),
        ).fetchall()

    def _hits(self, db, row, path):
        from wairu.sessions.swarm_timeline import (
            require_worker_result_admission,
            resolve_worker_tool_turn_in,
        )

        worker = self.turn.worker
        try:
            source, starts = resolve_worker_tool_turn_in(
                worker.journal, db, worker.workspace, row["batch"], row["stream"], member=row["member"],
            )
        except ValueError:
            return []
        if source.worker.generation > row["generation"]:
            return []
        original_checkout = source.worker.checkout
        checkout = worker.checkout
        if (original_checkout is None) != (checkout is None) or (checkout and (
            original_checkout.root != checkout.root
            or original_checkout.binding["assignment"] != checkout.binding["assignment"]
        )):
            return []
        try:
            report, grant, step, _ = verified_review_search_in(db, source, starts, row["batch"], row["seq"])
            if grant != self.grant:
                return []
            source.load_in(db, through=row["closed"])
            if not source.closed or step + 1 not in source.steps:
                return []
            require_worker_result_admission(db, source, starts, source.step_sequences[step + 1])
        except ValueError:
            return []
        return [(rank, hit) for rank, hit in verified_search_excerpts(report, self.root)
                if (path is None or hit["file_path"] == path) and self.allowed(INDEX_READER, hit["file_path"])]

    @staticmethod
    def _coordinates(rank, hit):
        return {"rank": rank, "path": hit["file_path"], "revision": hit["file_revision"],
                "start_line": hit["start_line"], "end_line": hit["end_line"], "excerpt_revision": hit["excerpt_revision"]}

    def _read(self, receipt, before, rank, path, offset, limit):
        with self.turn.journal.transaction() as db:
            db.execute("BEGIN")
            rows = self._candidates(db, before, receipt)
            if receipt is None:
                searches = []
                for row in rows[:READ_PAGE_SIZE]:
                    if hits := self._hits(db, row, path):
                        searches.append({"receipt": f"{row['stream']}/{row['seq']}", "batch_id": row["batch"],
                                         "count": len(hits), "first_hit": self._coordinates(*hits[0])})
                cursor = rows[READ_PAGE_SIZE - 1] if len(rows) > READ_PAGE_SIZE else None
                return {"searches": searches, "next_before": f"{cursor['stream']}/{cursor['seq']}" if cursor else None}
            hits = self._hits(db, rows[0], path) if rows else []
            if not hits:
                raise ValueError("Saved worker search is unavailable")
            if rank is None:
                return {"receipt": receipt, "hits": [self._coordinates(*hit) for hit in hits]}
            hit = next((candidate for number, candidate in hits if number == rank), None)
        if hit is None or not self.allowed(INDEX_READER, hit["file_path"]):
            raise ValueError("Saved worker search hit is unavailable")
        return {"scope": "historical worker search excerpt", "receipt": receipt,
                **self._coordinates(rank, hit), **saved_text_page(hit["content"].encode(), offset, limit)}

    async def read(self, receipt=None, before=None, rank=None, path=None, offset=0, limit=1024):
        if path is not None and not valid_saved_text_source(path):
            raise ValueError("Pass a path relative to the indexed checkout")
        if rank is not None and (receipt is None or type(rank) is not int or rank < 1):
            raise ValueError("Choose a positive rank from the selected search receipt")
        if receipt is not None and before is not None:
            raise ValueError("Use before when listing searches")
        if offset and rank is None:
            raise ValueError("Choose a search receipt and rank before paging bytes")
        if not self.allowed(INDEX_READER, None):
            raise ValueError("Saved worker search is unavailable")
        return await asyncio.to_thread(self._read, receipt, before, rank, path, offset, limit)
