"""Recorded ranked evidence and the workspace fence for its admission."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path

from wairu.sessions.council_index import RegisteredIndex
from wairu.sessions.journal import contract_digest, default_journal

SEARCH_CATEGORY = "council-index-search"
RANKED_SEARCH_REVOKED = "ranked_search_revoked"
RANKED_SEARCH_REVOKED_NOTICE = "The ranked search grant was revoked. Further provider requests are blocked."
_KIND = "index-search.observed"
_REVOKED = "index-search.revoked"
_MAX_VECTOR_BYTES = 256 * 1024


def _vector_from_file(path: Path | str):
    with Path(path).open("rb") as source:
        data = source.read(_MAX_VECTOR_BYTES + 1)
    if len(data) > _MAX_VECTOR_BYTES:
        raise ValueError("Query vector file exceeds 256 KiB")
    return json.loads(data)


async def _embed(index, query, model, session, config):
    from llmcore.exceptions import LLMCoreError
    from semantiscan.adapters.llmcore_adapter import LLMCoreEmbedderAdapter

    from wairu.cli.commands.print_cmd import _create_llmcore

    if not query.strip() or len(query.encode()) > 8192:
        raise ValueError("Query must contain between one and 8,192 UTF-8 bytes")
    if not model or index.manifest["metadata"].get("embedding_model") != model:
        raise ValueError("--embedding-model must match the generation's declared embedding_model")
    try:
        client = session._llmcore if session is not None else await _create_llmcore(config, None, None)
    except LLMCoreError as exc:
        raise ValueError("Could not initialize llmcore for the selected embedding model") from exc
    if client is None:
        raise ValueError("Text search requires an initialized llmcore client")
    try:
        vectors = await LLMCoreEmbedderAdapter(client).embed([query], model=model)
        if not isinstance(vectors, list) or len(vectors) != 1:
            raise ValueError("The selected embedder must return one query vector")
        return vectors[0]
    finally:
        if session is None:
            await client.close()


async def search_index(
    index_id, *, allow_source, top_k, query, vector_file, embedding_model, session=None, config=None
):
    try:
        from semantiscan import search_exact_chunks
        from semantiscan.adapters import open_local_chroma
        from semantiscan.exceptions import SemantiscanError
    except ImportError as exc:
        raise ValueError("Ranked citations require the Semantiscan exact search build") from exc

    if (query is None) == (vector_file is None) or (vector_file is not None and embedding_model):
        raise ValueError("Choose --query with --embedding-model, or --vector-file")
    index = await asyncio.to_thread(RegisteredIndex, index_id)
    allowed = set(allow_source)
    scope = {
        key: index.source(key)
        for key, row in index.entries.items()
        if isinstance(row["metadata"].get("source"), str) and row["metadata"]["source"] in allowed
    }
    if not scope or {source for source, _ in scope.values()} != allowed:
        raise ValueError("Grant only source paths present in this registered index")
    if len(scope) > 4096:
        raise ValueError("Use narrower source grants to search at most 4096 chunks")
    try:
        store = await asyncio.to_thread(open_local_chroma, index.store)
        if vector_file is not None:
            vector = await asyncio.to_thread(_vector_from_file, vector_file)
        else:
            vector = await _embed(index, query, embedding_model, session, config)
        ranked = await search_exact_chunks(
            index.receipt,
            index.manifest,
            vector,
            list(scope),
            storage=store,
            top_k=top_k,
        )
    except ImportError as exc:
        raise ValueError(
            "Install Wairu's index-evidence extra to open the local Chroma store"
        ) from exc
    except SemantiscanError as exc:
        raise ValueError(f"Could not verify ranked evidence. {exc}") from exc

    candidates = []
    for rank, hit in enumerate(ranked.hits, 1):
        chunk = hit.chunk
        path, revision = scope[chunk.chunk_id]
        candidates.append(
            {
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "source": path,
                "revision": revision,
                "content_sha256": chunk.content_digest,
                "bytes": len(chunk.content.encode()),
                "score": hit.score,
            }
        )
    body = {
        "schema": "wairu.council.index-search.v1",
        "observation": uuid.uuid4().hex,
        "index": index.provenance(),
        "ranking_sha256": ranked.digest,
        "query_sha256": ranked.query_sha256,
        "scope_sha256": ranked.scope_sha256,
        "allowed_sources": sorted(allowed),
        "top_k": top_k,
        "candidates": candidates,
    }
    workspace = str(Path.cwd().resolve())
    identifier = contract_digest({"workspace": workspace, **body})
    await asyncio.to_thread(
        default_journal().append,
        stream=identifier,
        workspace=workspace,
        parent="operator",
        category=SEARCH_CATEGORY,
        expected_tail=0,
        command="observe",
        kind=_KIND,
        body=body,
    )
    return {
        "search_id": identifier,
        "index": body["index"],
        "ranking_sha256": ranked.digest,
        "candidates": [
            {**row, "snippet": hit.chunk.content[:800]}
            for row, hit in zip(candidates, ranked.hits, strict=True)
        ],
    }


def _search(journal, workspace, identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{64}", identifier):
        raise ValueError("Use a recorded search ID")
    events = list(journal.replay(workspace, SEARCH_CATEGORY, identifier))
    if not events or events[0]["kind"] != _KIND:
        raise ValueError("Expected a ranked evidence observation")
    body = events[0]["body"]
    if contract_digest({"workspace": workspace, **body}) != identifier:
        raise ValueError("Recorded search differs from its identity")
    return body, events[-1]["kind"]


class SearchGrantRevoked(ValueError):
    """The ranked observation can no longer authorize new work."""


def read_search_grant(journal, workspace, identifier):
    body, latest = _search(journal, workspace, identifier)
    if latest != _KIND:
        raise SearchGrantRevoked("The ranked search grant was revoked")
    return body


def require_search_grant(db, workspace, identifier):
    row = db.execute(
        "SELECT tail FROM streams WHERE workspace=? AND category=? AND id=?",
        (workspace, SEARCH_CATEGORY, identifier),
    ).fetchone()
    if row is None or row["tail"] != 1:
        raise SearchGrantRevoked("The ranked search grant was revoked before admission")


def inactive_search_grants(journal, workspace, identifiers):
    revoked = set()
    with journal.transaction() as db:
        db.execute("BEGIN")
        for identifier in identifiers:
            try:
                require_search_grant(db, workspace, identifier)
            except SearchGrantRevoked:
                revoked.add(identifier)
    return revoked


def revoke_search(identifier):
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    _search(journal, workspace, identifier)
    journal.append(
        stream=identifier,
        workspace=workspace,
        parent="operator",
        category=SEARCH_CATEGORY,
        expected_tail=1,
        command="revoke",
        kind=_REVOKED,
        body={},
    )
    return {"search_id": identifier, "status": "revoked"}


def selected_searches(specs, seats):
    if not specs:
        return []
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    observations, selected = {}, []
    for spec in specs:
        match = re.fullmatch(r"([\w.-]+)=([a-f0-9]{64})/([1-9][0-9]?)", spec)
        if not match:
            raise ValueError("Use --cite-search SEAT=SEARCH_ID/RANK")
        seat, identifier, number = match.groups()
        if seat not in seats:
            raise ValueError(f"Unknown citation recipient {seat}")
        if identifier not in observations:
            observations[identifier] = read_search_grant(journal, workspace, identifier)
        body = observations[identifier]
        rank = int(number)
        if rank > len(body["candidates"]):
            raise ValueError("Rank is outside the recorded search")
        selected.append(
            (
                seat,
                {
                    "search_id": identifier,
                    "index": body["index"],
                    "ranking_sha256": body["ranking_sha256"],
                    **body["candidates"][rank - 1],
                },
            )
        )
    return selected


def check_search_grants(db, workspace, packet):
    """Serialize revocation with the council opening event."""
    identifiers = {
        row["search_id"]
        for by_entry in packet.get("search_hits", {}).values()
        for rows in by_entry.values()
        for row in rows
    }
    for identifier in identifiers:
        try:
            require_search_grant(db, workspace, identifier)
        except SearchGrantRevoked as exc:
            raise ValueError("The ranked search grant was revoked before council admission") from exc
