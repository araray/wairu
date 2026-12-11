# src/wairu/plugins/builtin/research.py
"""Research Plugin — citation, source-inspection, and per-run corpus tools (F9).

Backs the F9 research preset. All tools are **opt-in**: the plugin advertises
nothing unless enabled, which the research preset does automatically
(``wairu research``) and a user can force with
``[wairu.plugins.research] enabled = true``. In plain fly / REPL it is inert.

Two families of tools:

**Citations (part A)** — read-only over the deduped ``sources`` list
accumulated by :class:`~wairu.sessions.manager.AutonomousSession`:

* ``get_sources``      — inspect the accumulated, deduped sources.
* ``format_citations`` — render them as a numbered citation list.

**Per-run corpus (part B)** — grounded synthesis over documents the run
itself fetched, gated additionally by ``[wairu.research] ingest = true``
(default OFF — it writes to a vector store / may download files):

* ``research_ingest`` — extract+chunk+index a URL/path into a **per-run,
  run-scoped** collection (``wairu-research-<run-id>``), never the user's
  main index (see :mod:`wairu.sessions.research_corpus`).
* ``research_search`` — hybrid retrieval over that per-run collection, with
  results carrying the originating source id back to part A's citations.

The per-run collection is ephemeral: it is deleted on session end unless
``[wairu.research] keep_collection = true``.

The session injects live accessors via :meth:`set_research_state` (sources),
:meth:`set_llmcore` (backend), and :meth:`set_run_id` (collection scoping).
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from inspect import isawaitable
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any, Awaitable, Callable, ClassVar, Optional

from wairu.plugins.base import WairuPlugin, tool
from wairu.sessions.journal import contract_digest
from wairu.sessions.research_claims import (
    MAX_CLAIM_CHARS,
    MAX_CLAIMS,
    WebEvidence,
    assessments,
    imported_passages,
    insufficient,
    verifier_input,
)
from wairu.sessions.research_corpus import (
    DEFAULT_MAX_INGEST_BYTES,
    assert_run_scoped,
    pick_document_extension,
    research_collection_name,
    within_size_bound,
)
from wairu.sessions.research_provenance import DocumentRevision, ImportedDocument

logger = logging.getLogger(__name__)

# Tools that are only advertised when per-run ingestion is enabled.
_INGEST_TOOL_NAMES: frozenset[str] = frozenset({"research_ingest", "research_search"})

_DEFAULT_TOP_K: int = 8
_MAX_RESEARCH_HITS: int = 50
_MAX_RESEARCH_EXCERPT_BYTES: int = 48 * 1024
_DEFAULT_FETCH_TIMEOUT: int = 30
# Per-run corpus retrieval strategy. Passed EXPLICITLY to semantiscan (its own
# default is "vector"); research grounding wants hybrid retrieval.
_RETRIEVAL_STRATEGY: str = "hybrid"
_DOWNLOAD_UA: str = "Mozilla/5.0 (compatible; WairuResearch/1.0)"


class ResearchPlugin(WairuPlugin):
    """Built-in plugin for research citations, source inspection, and per-run
    corpus ingestion + grounded retrieval (F9)."""

    name = "research"
    version = "1.1.0"
    description = "Research citation, source-inspection, and per-run corpus tools"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["research", "citations", "rag", "builtin"]

    async def initialize(self) -> None:
        self._enabled: bool = bool(self.config.get("enabled", False))
        self._sources_getter: Optional[Callable[[], list[dict[str, Any]]]] = None
        # Live accessor to the full research working memory (synthesis_draft /
        # findings), used by research_verify to auto-extract claims.
        self._memory_getter: Optional[Callable[[], dict[str, Any]]] = None
        self._evidence_observer: Callable[[str, str, list[dict]], None | Awaitable[None]] | None = None
        self._claim_judge: Callable[[str], Awaitable[str]] | None = None
        self._web_evidence = WebEvidence()
        self._imported_sources: dict[str, dict] = {}

        # F9 part B — per-run ingestion gating (all default OFF/conservative).
        self._ingest_enabled: bool = bool(self.config.get("ingest", False))
        self._keep_collection: bool = bool(self.config.get("keep_collection", False))
        self._max_ingest_bytes: int = int(
            self.config.get("max_ingest_bytes", DEFAULT_MAX_INGEST_BYTES)
        )
        self._top_k: int = int(self.config.get("top_k", _DEFAULT_TOP_K))
        self._fetch_timeout: int = int(self.config.get("fetch_timeout", _DEFAULT_FETCH_TIMEOUT))
        # The user's default index name — the run collection must never equal it.
        self._default_collection: str = str(self.config.get("default_collection", "default"))

        self._run_id: str = str(self.config.get("run_id", "") or "")
        self._llmcore: Any = None

        # Lazy per-run corpus backend + bookkeeping.
        self._corpus: Any = None
        self._corpus_override: Any = None  # test seam (an object with the corpus API)
        self._collection_created: bool = False
        self._cleaned_up: bool = False
        self._ingested: dict[str, dict[str, Any]] = {}
        self._documents: dict[str, tuple[ImportedDocument, dict[str, Any], bool]] = {}
        self._corpus_observer: Callable[[dict], Awaitable[None]] | None = None
        self._ingest_lock = asyncio.Lock()
        self._reopen_collection = False
        self._retain_for_recovery = False

        self._initialized = True

    async def shutdown(self) -> None:
        # Best-effort ephemeral-collection cleanup (backstop for on_session_end).
        await self._cleanup_collection()
        self._sources_getter = None

    async def on_session_end(self, session_id: str) -> None:
        """Delete the ephemeral per-run collection when the session ends."""
        await self._cleanup_collection()

    # ------------------------------------------------------------------
    # Injection hooks (called by the session / registry)
    # ------------------------------------------------------------------

    def set_research_state(self, sources_getter: Callable[[], list[dict[str, Any]]]) -> None:
        """Inject a live accessor returning the accumulated deduped sources."""
        self._sources_getter = sources_getter

    def set_research_memory(self, memory_getter: Callable[[], dict[str, Any]]) -> None:
        """Inject a live accessor to the full research working memory.

        Used by ``research_verify`` to auto-extract claims from the current
        ``synthesis_draft`` / ``findings`` when the caller passes none.
        """
        self._memory_getter = memory_getter

    def set_llmcore(self, llmcore: Any) -> None:
        """Inject the shared LLMCore instance (used to build the corpus backend)."""
        self._llmcore = llmcore

    def set_evidence_observer(self, observe: Callable[[str, str, list[dict]], None | Awaitable[None]]) -> None:
        """Capture passages at the tool boundary before a model sees the result."""
        self._evidence_observer = observe

    async def _observe_evidence(self, kind: str, query: str, hits: list[dict]) -> None:
        if self._evidence_observer is not None:
            observed = self._evidence_observer(kind, query, hits)
            if isawaitable(observed):
                await observed

    def set_claim_judge(self, judge: Callable[[str], Awaitable[str]]) -> None:
        self._claim_judge = judge

    def set_corpus_checkpoint(self, save: Callable[[dict], Awaitable[None]], saved: dict | None = None) -> list[dict]:
        """Keep acknowledged imports available until the study finishes."""
        if saved is not None:
            self._restore_corpus_checkpoint(saved)
        self._corpus_observer = save
        self._retain_for_recovery = True
        return [citation.copy() for citation in self._imported_sources.values()]

    def _restore_corpus_checkpoint(self, saved: dict) -> None:
        if not isinstance(saved, dict):
            raise ValueError("Invalid research corpus checkpoint")
        manifest = dict(saved)
        collection = research_collection_name(self._run_id)
        assert_run_scoped(collection, default_collection=self._default_collection)
        if (
            manifest.pop("digest", None) != contract_digest(manifest)
            or manifest.get("version") != 1 or manifest.get("run") != self._run_id
            or manifest.get("collection") != collection
            or not isinstance(manifest.get("documents"), list) or not manifest["documents"]
        ):
            raise ValueError("Invalid research corpus checkpoint for this study")
        documents = {}
        for entry in manifest["documents"]:
            document = ImportedDocument.from_checkpoint(entry["document"])
            link, downloaded = entry["link"], entry["downloaded"]
            if (
                not isinstance(link, dict) or set(link) != {"source_id", "url", "title"}
                or not all(isinstance(value, str) for value in link.values())
                or not link["source_id"] or not link["url"] or type(downloaded) is not bool
                or document.indexed_path in documents
            ):
                raise ValueError("Invalid research corpus source")
            documents[document.indexed_path] = (document, link, downloaded)
        self._documents.update(documents)
        self._imported_sources.update({link["source_id"]: self._citation(link) for _, link, _ in documents.values()})
        self._reopen_collection = True

    @staticmethod
    def _citation(link: dict) -> dict:
        return {"id": link["source_id"], "url": link["url"], "title": link["title"], "snippet": "", "fetched": True}

    async def _acknowledge_document(self, document: ImportedDocument, link: dict, downloaded: bool) -> None:
        record = (document, link, downloaded)
        documents = {**self._documents, document.indexed_path: record}
        if self._corpus_observer is not None:
            manifest = {
                "version": 1, "run": self._run_id, "collection": research_collection_name(self._run_id),
                "documents": [
                    {"document": item.checkpoint(), "link": source, "downloaded": captured}
                    for item, source, captured in documents.values()
                ],
            }
            await self._corpus_observer({**manifest, "digest": contract_digest(manifest)})
        self._documents[document.indexed_path] = record

    async def finish_corpus(self) -> None:
        """Release the recovery hold after checkpointing a terminal report."""
        self._retain_for_recovery = False
        await self._cleanup_collection()

    def corpus_retirement(self) -> dict | None:
        if self._keep_collection or not (self._collection_created or self._reopen_collection):
            return None
        config = getattr(self._llmcore, "config", None)
        if config is None:
            return None
        from wairu.sessions.research_retirement import research_retirement

        return research_retirement(config, self._run_id)

    def capture_web_fetch(self, response: dict) -> None:
        self._web_evidence.capture(response)

    def set_run_id(self, run_id: str) -> None:
        """Inject the run identifier used to scope the per-run collection."""
        self._run_id = str(run_id or "").strip()

    def get_tools(self) -> list[Any]:
        """Advertise tools only when enabled; the ingest/search tools only when
        per-run ingestion is additionally opted in ([wairu.research] ingest)."""
        if not getattr(self, "_enabled", False):
            return []
        tools = super().get_tools()
        if not getattr(self, "_ingest_enabled", False):
            return [t for t in tools if t.name not in _INGEST_TOOL_NAMES]
        return tools

    # ------------------------------------------------------------------
    # Internal — sources
    # ------------------------------------------------------------------

    def _accumulated_sources(self) -> list[dict[str, Any]]:
        """Return the accumulated sources (best-effort; never raises)."""
        from wairu.sessions.research_state import merge_sources

        getter = getattr(self, "_sources_getter", None)
        try:
            sources = (getter() or []) if callable(getter) else []
        except Exception as exc:  # never break a tool call
            logger.debug("research source accessor failed: %s", exc)
            sources = []
        gathered = [*self._web_evidence.sources(), *(record.copy() for record in self._imported_sources.values())]
        merged, _ = merge_sources([s.copy() for s in sources if isinstance(s, dict)], gathered)
        return merged

    def _research_memory(self) -> dict[str, Any]:
        """Return the current research working memory (best-effort; never raises)."""
        getter = getattr(self, "_memory_getter", None)
        if not callable(getter):
            return {}
        try:
            memory = getter() or {}
        except Exception as exc:
            logger.debug("research memory accessor failed: %s", exc)
            return {}
        return memory if isinstance(memory, dict) else {}

    def _corpus_search_available(self) -> bool:
        """True when a grounded per-run corpus can be queried for verification."""
        if not self._ingest_enabled:
            return False
        if self._corpus_override is not None:
            return True
        if self._llmcore is None:
            return False
        return self._corpus is not None or self._collection_created or self._reopen_collection

    async def _corpus_hits_for(self, query: str) -> tuple[list[dict[str, Any]], bool]:
        """Best-effort grounded retrieval for verification (never raises)."""
        try:
            corpus = await self._ensure_corpus()
            results = await corpus.retrieve(
                query=query, top_k=max(1, min(self._top_k, _MAX_RESEARCH_HITS)), strategy=_RETRIEVAL_STRATEGY
            )
        except Exception as exc:
            logger.debug("research_verify corpus retrieval failed: %s", exc)
            return [], False
        hits, withheld = await asyncio.to_thread(self._project_corpus_hits, results or [])
        await self._observe_evidence("claim", query, hits)
        return hits, not withheld

    # ------------------------------------------------------------------
    # Tools — citations (part A)
    # ------------------------------------------------------------------

    @tool(
        description=(
            "List the sources (URLs, titles, snippets) gathered so far in this "
            "research session, already deduplicated. Use this to review what "
            "has been found before writing the report or citing claims."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def get_sources(self) -> dict[str, Any]:
        """Return the accumulated, deduped research sources."""
        sources = self._accumulated_sources()
        return {"status": "success", "count": len(sources), "sources": sources}

    @tool(
        description=(
            "Render the gathered research sources as a numbered citation list "
            "([n] Title — URL (accessed ...)). The numbers are stable: cite a "
            "claim with [n] and it maps to the nth source here. Call this when "
            "assembling the final report's reference section."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def format_citations(self, accessed: str = "") -> dict[str, Any]:
        """Format the accumulated sources into a numbered citation list."""
        from wairu.sessions.research_state import render_citations

        sources = self._accumulated_sources()
        entries = render_citations(sources, accessed=str(accessed or "").strip())
        text = "\n".join(entry["text"] for entry in entries)
        return {
            "status": "success",
            "count": len(entries),
            "citations": entries,
            "text": text,
        }

    @tool(
        description=(
            "Assess up to 20 claims against fetched web text or verified imported passages before writing "
            "the report. Uses one bounded model verification call when evidence is available. "
            "Returns supported, contradicted or insufficient with exact quotes and source references. "
            "Omit claims to use the working draft."
        ),
        risk_level="low",
    )
    async def research_verify(self, claims: Optional[list[str]] = None) -> dict[str, Any]:
        """Record only assessments with quotes that the host can reopen in captured evidence."""
        from wairu.sessions.research_state import extract_claims

        resolved = [str(c).strip() for c in (claims or []) if str(c).strip()]
        if not resolved:
            memory = self._research_memory()
            resolved = extract_claims(
                synthesis_draft=str(memory.get("synthesis_draft") or ""),
                findings=list(memory.get("findings") or []),
            )
        if not resolved:
            return {"status": "success", "count": 0, "verifications": []}

        omitted = max(0, len(resolved) - MAX_CLAIMS)
        resolved = resolved[:MAX_CLAIMS]
        corpus_available = self._corpus_search_available()
        candidates = []
        reasons = []
        for claim in resolved:
            if len(claim) > MAX_CLAIM_CHARS:
                candidates.append([])
                reasons.append("claim_too_long")
                continue
            hits, corpus_searched = await self._corpus_hits_for(claim) if corpus_available else ([], False)
            documents = imported_passages(hits)
            web = self._web_evidence.passages(claim)
            candidates.append(documents[:2] + web[:2] + documents[2:] + web[2:])
            reasons.append("source_unavailable" if corpus_available and not corpus_searched else "no_captured_evidence")

        prompt, sent = verifier_input(resolved, candidates)
        judged = {}
        reason = "verifier_unavailable"
        if sent and self._claim_judge is not None:
            try:
                async with asyncio.timeout(60):
                    answer = await self._claim_judge(prompt)
            except Exception as exc:
                logger.debug("Research verifier call failed: %s", type(exc).__name__)
            else:
                try:
                    judged = assessments(answer, resolved, sent)
                    reason = "unassessed_claim"
                except (ValueError, RecursionError):
                    reason = "invalid_verdict"
        verifications = [
            judged.get(index) or insufficient(
                claim, reason if index in sent else "evidence_budget" if candidates[index] else reasons[index],
            )
            for index, claim in enumerate(resolved)
        ]
        return {
            "status": "success",
            "count": len(verifications),
            "verifications": verifications,
            **({"omitted_claims": omitted} if omitted else {}),
        }

    # ------------------------------------------------------------------
    # Tools — per-run corpus (part B)
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Fetch a document (PDF/EPUB/HTML) from a URL or local path, extract "
            "and chunk it, and index it into this research run's private, "
            "ephemeral corpus. Use for large primary sources you want to ground "
            "later claims on; then call research_search to retrieve from them. "
            "Returns {chunks_indexed, collection}."
        ),
        risk_level="medium",
        permissions=["read_fs", "network"],
    )
    async def research_ingest(self, source: str, max_bytes: int = 0) -> dict[str, Any]:
        """Ingest a URL/path into the per-run, run-scoped collection.

        Args:
            source: A URL (http/https) or local file path to a document.
            max_bytes: Per-document size cap (0 = configured default).

        Returns:
            Dict with ``status`` and, on success, ``chunks_indexed`` and
            ``collection`` (the run-scoped collection name).
        """
        if not self._ingest_enabled:
            # Opt-in guard: never write to a vector store / download when off.
            return {
                "status": "disabled",
                "reason": "per-run ingestion is off; set [wairu.research] ingest = true",
                "source": source,
            }

        src = str(source or "").strip()
        if not src:
            return {"status": "error", "error": "source is required", "source": source}

        try:
            collection = research_collection_name(self._run_id)
            assert_run_scoped(collection, default_collection=self._default_collection)
        except ValueError as exc:
            return {"status": "error", "error": str(exc), "source": src}

        if self._corpus_override is None and self._llmcore is None:
            return {
                "status": "error",
                "error": "llmcore backend not configured for research ingestion",
                "source": src,
            }

        cap = max_bytes if max_bytes > 0 else self._max_ingest_bytes
        path, err, is_temp = await self._materialize_source(src, cap)
        if err or path is None:
            return {"status": "error", "error": err or "could not resolve source", "source": src}

        try:
            async with self._ingest_lock:
                corpus = await self._ensure_corpus()
                if self._corpus_override is None:
                    document = await corpus.ingest(path, max_bytes=cap)
                    link = self._source_link(src if is_temp else str(document.original))
                    await self._acknowledge_document(document, link, is_temp)
                    count = len(document.passages)
                    citation = self._citation(link)
                    self._imported_sources[link["source_id"]] = citation
                    provenance = {"document": document.describe(), "citation_source": citation.copy()}
                else:
                    count = int(await corpus.ingest(path) or 0)
                    self._register_ingested(src, path, count)
                    provenance = {}
            return {
                "status": "success",
                "source": src,
                "collection": corpus.collection,
                "chunks_indexed": count,
                **provenance,
            }
        except Exception as exc:
            logger.warning("research_ingest failed for %s: %s", src, exc)
            return {"status": "error", "error": str(exc), "source": src}
        finally:
            if is_temp and path:
                self._safe_unlink(path)

    @tool(
        description=(
            "Search this research run's private corpus (documents added via "
            "research_ingest) for passages relevant to a query, using hybrid "
            "retrieval. Returns ranked passages, each carrying the source id/URL "
            "it came from so claims can be cited. Use this to ground synthesis "
            "in the primary sources you ingested."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def research_search(self, query: str, top_k: int = 0) -> dict[str, Any]:
        """Grounded hybrid retrieval over the per-run corpus.

        Args:
            query: Natural-language query.
            top_k: Number of passages to return (0 = configured default).

        Returns:
            Dict with ``status``, ``query``, ``collection``, ``count`` and
            ``results`` (each ``{content, score, source_file, source_id?, url?,
            title?}``).
        """
        if not self._ingest_enabled:
            return {
                "status": "disabled",
                "reason": "per-run ingestion is off; set [wairu.research] ingest = true",
                "query": query,
            }
        if self._corpus_override is None and self._llmcore is None:
            return {
                "status": "error",
                "error": "llmcore backend not configured for research retrieval",
                "query": query,
            }
        if not self._corpus_search_available():
            # Nothing has been ingested yet — no corpus to search.
            return {"status": "success", "query": query, "count": 0, "results": []}

        k = max(1, min(top_k if top_k > 0 else self._top_k, _MAX_RESEARCH_HITS))
        try:
            corpus = await self._ensure_corpus()
            results = await corpus.retrieve(
                query=query, top_k=k, strategy=_RETRIEVAL_STRATEGY
            )
        except Exception as exc:
            logger.warning("research_search failed: %s", exc)
            return {"status": "error", "error": str(exc), "query": query}

        items, withheld = await asyncio.to_thread(self._project_corpus_hits, results or [])
        await self._observe_evidence("search", query, items)
        return {
            "status": "success",
            "query": query,
            "strategy": _RETRIEVAL_STRATEGY,
            "collection": corpus.collection,
            "count": len(items),
            "results": items,
            "withheld": withheld,
        }

    # ------------------------------------------------------------------
    # Corpus backend
    # ------------------------------------------------------------------

    async def _ensure_corpus(self) -> Any:
        """Return the per-run corpus backend, creating its collection once.

        The collection name is asserted run-scoped before any backend touches
        it, so a bug can never point the run corpus at the user's index.
        """
        if self._corpus is None:
            if self._corpus_override is not None:
                self._corpus = self._corpus_override
            else:
                collection = research_collection_name(self._run_id)
                assert_run_scoped(collection, default_collection=self._default_collection)
                self._corpus = self._build_corpus(collection)
        # Guard: whatever backend we hold must be run-scoped.
        assert_run_scoped(self._corpus.collection, default_collection=self._default_collection)
        if self._corpus.collection != research_collection_name(self._run_id):
            raise ValueError("Research collection belongs to a different run")
        if not self._collection_created:
            if self._reopen_collection:
                await self._corpus.reopen()
                self._reopen_collection = False
            else:
                await self._corpus.create()
            self._collection_created = True
        return self._corpus

    def _build_corpus(self, collection: str) -> Any:
        """Construct the real semantiscan-backed corpus (lazy heavy imports)."""
        return _SemantiscanResearchCorpus(
            llmcore=self._llmcore,
            collection=collection,
            config=dict(self.config.get("semantiscan_config", {})),
        )

    async def _cleanup_collection(self) -> None:
        """Delete the ephemeral run collection (best-effort, idempotent)."""
        if self._cleaned_up or self._retain_for_recovery:
            return
        self._cleaned_up = True
        if self._keep_collection or not (self._collection_created or self._reopen_collection):
            return
        try:
            corpus = await self._ensure_corpus()
            await corpus.delete()
            logger.info("Deleted ephemeral research collection: %s", corpus.collection)
        except Exception as exc:
            logger.debug("research collection cleanup failed (non-fatal): %s", exc)

    # ------------------------------------------------------------------
    # Source materialization + linkback
    # ------------------------------------------------------------------

    async def _materialize_source(
        self, source: str, cap: int
    ) -> tuple[str | None, str | None, bool]:
        """Resolve ``source`` to a local file path, downloading URLs if needed.

        Returns ``(path, error, is_temp)`` — ``is_temp`` marks a file the caller
        must delete. Enforces the ``cap`` byte bound on both branches.
        """
        if "://" in source and not source.startswith("file://"):
            return await self._download_url(source, cap)

        raw = source[len("file://") :] if source.startswith("file://") else source
        p = Path(raw)
        if not p.is_file():  # noqa: ASYNC240 — cheap local stat, not a blocking I/O op
            return None, f"file not found: {raw}", False
        size = p.stat().st_size  # noqa: ASYNC240 — cheap local stat
        if not within_size_bound(size, cap):
            return None, f"file exceeds size bound ({size} > {cap} bytes)", False
        return str(p), None, False

    async def _download_url(self, url: str, cap: int) -> tuple[str | None, str | None, bool]:
        """Download ``url`` to a bounded temp file. Returns ``(path, err, is_temp)``."""
        ext = pick_document_extension(url)
        fd, tmp = tempfile.mkstemp(prefix="wairu-research-", suffix=ext)
        os.close(fd)
        try:
            args = ["curl", "-sSL", "--max-time", str(self._fetch_timeout), "-A", _DOWNLOAD_UA]
            if cap > 0:
                args += ["--max-filesize", str(cap)]
            args += ["-o", tmp, url]
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self._fetch_timeout + 5
            )
        except FileNotFoundError:
            self._safe_unlink(tmp)
            return None, "curl is not installed", False
        except asyncio.TimeoutError:
            self._safe_unlink(tmp)
            return None, f"download timed out after {self._fetch_timeout}s", False
        except Exception as exc:
            self._safe_unlink(tmp)
            return None, f"download failed: {exc}", False

        if proc.returncode != 0:
            err = (stderr or b"").decode("utf-8", errors="replace")[:200]
            self._safe_unlink(tmp)
            return None, f"download failed (curl {proc.returncode}): {err}", False

        size = os.path.getsize(tmp) if os.path.exists(tmp) else 0  # noqa: ASYNC240 — local stat
        if size == 0:
            self._safe_unlink(tmp)
            return None, "downloaded document is empty", False
        if not within_size_bound(size, cap):
            self._safe_unlink(tmp)
            return None, f"downloaded document exceeds size bound ({size} > {cap} bytes)", False
        return tmp, None, True

    def _register_ingested(self, source: str, path: str, chunks: int) -> None:
        """Record an exact link for an unversioned corpus adapter."""
        self._ingested[path] = self._source_link(source)

    @staticmethod
    def _source_link(source: str) -> dict[str, Any]:
        """Build a citation-linkable descriptor for an ingested source."""
        from wairu.sessions.research_state import make_source

        if "://" in source:
            rec = make_source(source)
            if rec:
                return {"source_id": rec["id"], "url": rec["url"], "title": rec.get("title", "")}
        # Local path (or unnormalizable URL): synthesize a stable id.
        import hashlib

        digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]
        return {"source_id": f"src-{digest}", "url": source, "title": ""}

    def _project_corpus_hits(self, results: list[Any]) -> tuple[list[dict], dict[str, int]]:
        """Verify the observed passage and refresh local source revisions once per document."""
        items = []
        withheld: Counter[str] = Counter()
        freshness = {}
        remaining = _MAX_RESEARCH_EXCERPT_BYTES
        if len(results) > _MAX_RESEARCH_HITS:
            withheld["result_limit"] = len(results) - _MAX_RESEARCH_HITS
        for result in results[:_MAX_RESEARCH_HITS]:
            path = getattr(result, "source_file", "") or ""
            chunk_id = getattr(result, "chunk_id", None)
            content = getattr(result, "content", "") or ""
            score = getattr(result, "score", 0.0)
            if not isinstance(path, str) or not isinstance(content, str):
                withheld["unverifiable_passage"] += 1
                continue
            if path not in self._documents:
                link = self._ingested.get(path)
                if link is None:
                    withheld["unbound_passage"] += 1
                    continue
                items.append({
                    **link, "content": content, "score": score, "source_file": path, "chunk_id": chunk_id,
                    "start_line": getattr(result, "start_line", None), "end_line": getattr(result, "end_line", None),
                    "provenance": {"status": "unversioned_source"},
                })
                continue
            document, link, downloaded = self._documents[path]
            passage = document.passages.get(chunk_id) if isinstance(chunk_id, str) else None
            excerpt = content.encode("utf-8", errors="surrogatepass")
            if passage is None or sha256(excerpt).hexdigest() != passage.sha256:
                withheld["passage_mismatch"] += 1
                continue
            if path not in freshness:
                freshness[path] = "captured" if downloaded else document.revision.check(document.original)
            status = freshness[path]
            if status not in {"current", "captured"}:
                withheld[status] += 1
                continue
            if len(excerpt) > remaining:
                withheld["output_budget"] += 1
                continue
            remaining -= len(excerpt)
            items.append({
                **link, "content": content, "score": score, "source_file": link["url"], "chunk_id": chunk_id,
                "start_line": None, "end_line": None,
                "provenance": {
                    **document.describe(), "status": status, "excerpt_sha256": passage.sha256,
                    "pages": list(passage.pages) if passage.pages is not None else None,
                    "retrieval_method": getattr(result, "strategy", "unknown"),
                },
            })
        return items, dict(withheld)

    @staticmethod
    def _safe_unlink(path: str) -> None:
        try:
            os.unlink(path)
        except OSError:
            pass


class _SemantiscanResearchCorpus:
    """Real per-run corpus backed by semantiscan (extract+chunk+index+retrieve).

    Wraps a :class:`semantiscan.ingestion.RichDocumentIngestor` (document-aware
    extraction + hierarchical chunking) and the :class:`SemantiscanAPI` facade
    (collection lifecycle + hybrid retrieval), sharing one set of llmcore-derived
    adapters. Heavy imports are deferred to first use so plain fly/REPL never
    pull in the ingestion stack.
    """

    def __init__(self, *, llmcore: Any, collection: str, config: dict[str, Any] | None = None) -> None:
        self._llmcore = llmcore
        self.collection = collection
        self._config = config or {}
        self._api: Any = None
        self._ingestor: Any = None

    def _ensure_backends(self) -> None:
        if self._api is not None:
            return
        from semantiscan.adapters.llmcore_adapter import create_adapters_from_llmcore
        from semantiscan.api import SemantiscanAPI
        from semantiscan.ingestion import RichDocumentIngestor

        adapters = create_adapters_from_llmcore(self._llmcore)
        self._api = SemantiscanAPI(
            storage=adapters["storage"],
            embedder=adapters["embedder"],
            llm=adapters.get("llm"),
            tokenizer=adapters.get("tokenizer"),
        )
        self._ingestor = RichDocumentIngestor(
            embedder=adapters["embedder"],
            storage=adapters["storage"],
            collection=self.collection,
            config=self._config,
        )

    async def create(self) -> None:
        self._ensure_backends()
        await self._api.create_collection(self.collection)

    async def reopen(self) -> None:
        self._ensure_backends()
        if self.collection not in await self._api.list_collections():
            raise ValueError("The saved research collection is unavailable on the configured vector backend.")

    async def ingest(self, path: str, *, max_bytes: int) -> ImportedDocument:
        self._ensure_backends()
        original = Path(path).resolve(strict=True)  # noqa: ASYNC240
        with tempfile.TemporaryDirectory(prefix="wairu-research-") as private:
            snapshot = Path(private) / f"document{Path(path).suffix}"

            def stage():
                with snapshot.open("xb") as destination:
                    return DocumentRevision.read(original, max_bytes if max_bytes > 0 else -1, copy=destination)

            revision = await asyncio.to_thread(stage)
            result = await self._ingestor.ingest(snapshot, incremental=False)
            return ImportedDocument.from_ingest(original, snapshot, revision, result)

    async def retrieve(self, *, query: str, top_k: int, strategy: str) -> list[Any]:
        self._ensure_backends()
        batch = await self._api.retrieve(
            query, collection=self.collection, top_k=top_k, strategy=strategy
        )
        return list(getattr(batch, "results", []) or [])

    async def delete(self) -> None:
        self._ensure_backends()
        await self._api.delete_collection(self.collection, force=True)


__all__ = ["ResearchPlugin"]
