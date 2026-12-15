"""Give a read-only review batch one revision-checked keyword index."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import UUID

from wairu.plugins.base import ToolDefinition
from wairu.plugins.code_index import WorkspaceCodeIndex, _keyword_path
from wairu.sessions.session_plans import trusted_plan_read
from wairu.workspace_instructions import instruction_scope

INDEX_READER = "search_review_index"
INDEX_READER_RUNE = "wairu/swarm/search_review_index"
MOUNTED_SEARCH_PROOF = "mounted_index_search"
_GENERATION = re.compile(r"[a-f0-9]{32}")


def validate_index_collection(collection):
    if not isinstance(collection, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}", collection):
        raise ValueError("Choose a valid swarm code index collection")


def parse_review_index(reference: str) -> tuple[str, str | None]:
    if not isinstance(reference, str):
        raise ValueError("Use --code-index COLLECTION or COLLECTION@GENERATION")
    collection, separator, generation = reference.partition("@")
    validate_index_collection(collection)
    if separator and not _GENERATION.fullmatch(generation):
        raise ValueError("Use a 32-character hexadecimal code index generation after @")
    return collection, generation if separator else None


def reviewed_index(opened):
    grant = opened.get("code_index_grant")
    if grant is None and "code_index_grant" not in opened:
        return None
    if (not isinstance(grant, dict) or set(grant) != {"collection", "generation", "source_root"}
            or not isinstance(grant["generation"], str) or not _GENERATION.fullmatch(grant["generation"])
            or not isinstance(grant["source_root"], str) or not grant["source_root"]
            or Path(grant["source_root"]).is_absolute() or ".." in Path(grant["source_root"]).parts
            or not (opened.get("worker_checkpoint") or opened.get("worker_transport"))
            or any(name in opened for name in ("nested_binding", "wake_ancestry"))):
        raise ValueError("Invalid recorded swarm code index grant")
    validate_index_collection(grant["collection"])
    return grant


def _scoped_index(workspace, scoped):
    definition = next((td for td, source in scoped if source is None and td.name == "read_file_lines"
                       and trusted_plan_read(td)), None)
    if definition is None:
        raise ValueError("Swarm code search requires the native numbered file reader")
    cwd = Path(workspace)
    root, _ = instruction_scope(cwd)
    return WorkspaceCodeIndex(root, cwd, definition.handler.__self__.allowed_dirs)


def _review_reader(journal, index, collection, selected):
    if selected is None or not selected.keyword_index or not _keyword_path(journal, selected.generation).is_file():
        raise ValueError("The swarm requires a retained keyword index in this checkout and collection")
    source = index.root / selected.source_root
    if not index._allowed(source) or source.resolve(strict=True) != source or not source.is_dir():
        raise ValueError("The indexed directory must be within the worker's numbered file grants")
    grant = {"collection": collection, "generation": selected.generation, "source_root": selected.source_root}
    return ReviewIndexReader(journal, index, grant)


def preview_review_index(journal, workspace, scoped, reference):
    """Inspect an exact candidate without opening a retrieval backend or retaining a lease."""
    collection, generation = parse_review_index(reference)
    index = _scoped_index(workspace, scoped)
    stream = index.collection_stream(collection)
    if generation is None:
        _, selected = index._active(journal, stream)
    else:
        selected = index._retained(journal, stream, generation)
    return _review_reader(journal, index, collection, selected)


@asynccontextmanager
async def bind_review_index(journal, workspace, scoped, *, collection, generation=None, saved=None):
    index = _scoped_index(workspace, scoped)
    requested = saved["generation"] if saved is not None else generation
    pin = (index._pin_active(journal, collection) if requested is None
           else index._pin_retained(journal, collection, requested))
    async with pin as selected:
        reader = _review_reader(journal, index, collection, selected)
        if saved is not None and reader.grant != saved:
            raise ValueError("The admitted swarm code index changed")
        yield reader


class WorktreeIndexView(WorkspaceCodeIndex):
    """Verify ranked paths in the assigned checkout under its file reader's grant."""

    def __init__(self, checkout, allowed_dirs):
        super().__init__(checkout.root, checkout.root, allowed_dirs)
        self.checkout = checkout

    def _allowed(self, path):
        try:
            return super()._allowed(path) and self.checkout.resolve(str(path), self.allowed_dirs) == path
        except (OSError, ValueError, RuntimeError):
            return False


class ReviewIndexReader:
    def __init__(self, journal, index, grant, *, source_view=None):
        self.journal = journal
        self.index = index
        self.grant = grant
        self.source_view = source_view

    def mount(self, checkout, allowed_dirs):
        if self.index.root != checkout.worktrees.origin:
            raise ValueError("The retained keyword index belongs to a different source checkout")
        return ReviewIndexReader(self.journal, self.index, self.grant,
                                 source_view=WorktreeIndexView(checkout, allowed_dirs))

    def definition(self):
        return ToolDefinition(
            name=INDEX_READER,
            description=(
                f"Search the pinned keyword index {self.grant['collection']} at generation {self.grant['generation']}. "
                "Returns current source spans with revision-bound next_read arguments for read_file_lines."
                + (" Every match is checked against the assigned worktree's current revision." if self.source_view else "")
            ),
            parameters={
                "type": "object", "additionalProperties": False, "required": ["query"],
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 512},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
                },
            },
            handler=self.search, risk_level="low", idempotent=True, requires_approval=False, execution_target="local",
            rune_id=INDEX_READER_RUNE,
        )

    async def search(self, query: str, top_k: int = 10) -> dict:
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            return {"status": "error", "error": "Use a nonempty query of up to 512 characters"}
        if type(top_k) is not int or not 1 <= top_k <= 20:
            return {"status": "error", "error": "Choose 1 to 20 results"}
        report = await self.index.search(
            None, query, self.grant["collection"], top_k=top_k, strategy="sparse", retrieval_config=None,
            generation=self.grant["generation"], journal=self.journal, source_view=self.source_view,
        )
        if self.source_view is not None:
            report["worktree"] = self.source_view.checkout.binding["assignment"]
        return report


def is_review_index_reader(definition):
    return (definition.name == INDEX_READER and type(getattr(definition.handler, "__self__", None)) is ReviewIndexReader
            and getattr(definition.handler, "__func__", None) is ReviewIndexReader.search)


def is_mounted_index_reader(definition, checkout):
    return (checkout is not None and is_review_index_reader(definition)
            and getattr(definition.handler.__self__.source_view, "checkout", None) is checkout)


def verified_review_search_in(db, turn, starts, batch, sequence):
    """Bind earlier search evidence to its native call and admitted index."""
    from wairu.sessions.swarm_timeline import require_worker_result_admission
    from wairu.sessions.tool_inventory_receipts import _event_body, verified_tool_result_in

    metadata, step, call, result = verified_tool_result_in(db, turn, sequence)
    require_worker_result_admission(db, turn, starts, sequence)
    key = turn.call_key(step, call["id"])
    report = result.get("result")
    proof = {MOUNTED_SEARCH_PROOF: True} if turn.worker.checkout else {"local_read": True}
    if (call["name"] != INDEX_READER or metadata["state"] != "succeeded"
            or turn.effects.get(key, {}).get("proof") != proof
            or not isinstance(report, dict) or report.get("status") != "success"):
        raise ValueError("Choose a successful native search_review_index result receipt.")
    opening = db.execute(
        "SELECT kind, body, digest FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (batch,),
    ).fetchone()
    grant = reviewed_index(_event_body(opening, label="swarm admission"))
    if grant is None or any(report.get(field) != value for field, value in grant.items()):
        raise ValueError("The search report differs from the swarm's admitted index.")
    assignment = turn.worker.checkout.binding["assignment"] if turn.worker.checkout else None
    if report.get("worktree") != assignment or report.get("query") != call["arguments"].get("query"):
        raise ValueError("The search report differs from its recorded tool call.")
    return report, grant, step, metadata


def recorded_search_receipt(journal, directory: Path, batch, turn_id, sequence):
    """Reopen one settled, native keyword search without running the index again."""
    from wairu.sessions.code_search_receipt import code_search_receipt
    from wairu.sessions.journal import UninitializedJournal
    from wairu.sessions.swarm_timeline import resolve_worker_tool_turn_in

    workspace, batch, turn_id = str(directory), UUID(batch).hex, UUID(turn_id).hex
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            turn, starts = resolve_worker_tool_turn_in(journal, db, workspace, batch, turn_id)
            report, _, _, metadata = verified_review_search_in(db, turn, starts, batch, sequence)
            row = db.execute("SELECT at FROM events WHERE stream=? AND seq=?", (turn_id, sequence)).fetchone()
            observed_at = datetime.fromisoformat(row["at"])
            elapsed_ms = metadata.get("effect_to_result_us", 0) // 1000
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded swarm journal in this workspace.") from None
    checkout, _ = instruction_scope(directory)
    try:
        return code_search_receipt(checkout, report, elapsed_ms=elapsed_ms, observed_at=observed_at)
    except (KeyError, TypeError, UnicodeError) as exc:
        raise ValueError("The saved search result is incomplete.") from exc
