# src/wairu/plugins/builtin/semantiscan.py
"""
Semantiscan Plugin — Built-in plugin providing RAG-based code intelligence.

Provides the agent with the ability to:

* **Index** a codebase into the vector store for semantic search.
* **Search** the indexed codebase for relevant code chunks.
* **Get context** by performing a full RAG query (retrieve + LLM answer).

These tools wrap the ``semantiscan`` library's ``IngestionPipeline``
and ``QueryPipeline``, allowing the agent to reason about codebases
without needing to read every file.

Configuration (via ``[wairu.plugins.semantiscan]``)::

    collection = "default"           # vector collection name
    target_path = "."                # default path to index
    top_k = 10                       # default number of chunks to retrieve
    strategy = "hybrid"              # retrieval strategy (vector, hybrid, hyde, ...)
    rewrite_queries = true           # enable query rewriting
    max_context_tokens = 8000        # max tokens for context assembly

Dependencies:
    Requires the ``semantiscan`` package to be importable.

References:
    - UNIFIED_ECOSYSTEM_SPECIFICATION.md §16.1 (Plugin Architecture)
    - UNIFIED_ECOSYSTEM_SPECIFICATION.md §24.8, Task 7.2
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, ClassVar

from wairu.plugins.base import WairuPlugin, tool

logger = logging.getLogger(__name__)

# Defaults
_DEFAULT_TOP_K: int = 10
_DEFAULT_MAX_CONTEXT_TOKENS: int = 8000
_DEFAULT_COLLECTION: str = "default"
# Wairu intends hybrid retrieval by default (see [wairu.semantiscan] in
# default_config.toml); semantiscan itself defaults to "vector", so the
# strategy is always passed explicitly rather than relying on that default.
_DEFAULT_STRATEGY: str = "hybrid"

# semantiscan's validated RetrievalConfig.strategy only accepts these
# literals; the retrieve() kwarg additionally accepts aliases such as
# "vector" and "multi_query".  Values written into the config dict must be
# translated to the config vocabulary or pydantic validation fails at
# pipeline construction (breaking every tool).
_CONFIG_STRATEGIES: frozenset[str] = frozenset({"dense", "sparse", "hybrid", "hyde", "multiquery"})
_CONFIG_STRATEGY_ALIASES: dict[str, str] = {
    "vector": "dense",
    "multi_query": "multiquery",
}


def _to_config_strategy(strategy: str) -> str | None:
    """Translate a retrieve()-vocabulary strategy to config vocabulary.

    Returns ``None`` when the value has no config-model equivalent (e.g.
    ``"sota"``, ``"graph_enhanced"``) — such strategies are only passed as
    the explicit ``retrieve(strategy=...)`` kwarg, never into the validated
    config.
    """
    normalized = _CONFIG_STRATEGY_ALIASES.get(strategy, strategy)
    return normalized if normalized in _CONFIG_STRATEGIES else None


class SemantiscanPlugin(WairuPlugin):
    """Built-in plugin for RAG-based code intelligence via semantiscan.

    Exposes three tools:

    - ``index_code``: Ingest a codebase into the vector store.
    - ``search_code``: Retrieve relevant code chunks by semantic query.
    - ``get_context``: Full RAG query — retrieve + LLM-generated answer.

    The plugin lazily initializes pipelines on first use, avoiding heavy
    imports and connections until actually needed.

    Configuration (via ``[wairu.plugins.semantiscan]``)::

        collection = "default"
        target_path = "."
        top_k = 10
        strategy = "hybrid"
        rewrite_queries = true
        max_context_tokens = 8000
    """

    name = "semantiscan"
    version = "1.0.0"
    description = "RAG-based code intelligence and semantic search"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["rag", "code", "search", "builtin"]

    async def initialize(self) -> None:
        """Read configuration and prepare for lazy pipeline init."""
        self.collection: str = self.config.get("collection", _DEFAULT_COLLECTION)
        self.target_path: str = self.config.get("target_path", ".")
        self.top_k: int = int(self.config.get("top_k", _DEFAULT_TOP_K))
        self.strategy: str = self._resolve_strategy()
        self.rewrite_queries: bool = self.config.get("rewrite_queries", True)
        self.max_context_tokens: int = int(
            self.config.get("max_context_tokens", _DEFAULT_MAX_CONTEXT_TOKENS)
        )

        # Lazy-loaded pipeline references
        self._ingest_pipeline: Any = None
        self._query_pipeline: Any = None
        self._llmcore: Any = None
        self._semantiscan_available: bool | None = None

        self._initialized = True
        # Log the effective retrieval strategy once per session.
        logger.info(
            "SemantiscanPlugin initialized: collection=%s, top_k=%d, strategy=%s",
            self.collection,
            self.top_k,
            self.strategy,
        )

    async def shutdown(self) -> None:
        """Cleanup pipeline references."""
        self._ingest_pipeline = None
        self._query_pipeline = None
        self._llmcore = None

    # ------------------------------------------------------------------
    # Lazy initialization
    # ------------------------------------------------------------------

    def _check_available(self) -> bool:
        """Check whether semantiscan is importable."""
        if self._semantiscan_available is not None:
            return self._semantiscan_available
        try:
            import semantiscan  # noqa: F401

            self._semantiscan_available = True
        except ImportError:
            self._semantiscan_available = False
            logger.warning(
                "semantiscan package not found — RAG tools will be unavailable. "
                "Install with: pip install semantiscan"
            )
        return self._semantiscan_available

    def _resolve_strategy(self) -> str:
        """Resolve the effective retrieval strategy from plugin config.

        Precedence: explicit plugin ``strategy`` key, then any strategy in
        the raw ``semantiscan_config.retrieval`` passthrough, then wairu's
        default (``hybrid``).  Semantiscan's own ``vector`` default is
        deliberately never relied upon.
        """
        configured = str(self.config.get("strategy") or "").strip()
        if not configured:
            passthrough = self.config.get("semantiscan_config") or {}
            retrieval = passthrough.get("retrieval") or {}
            if isinstance(retrieval, dict):
                configured = str(retrieval.get("strategy") or "").strip()
        return configured or _DEFAULT_STRATEGY

    def _get_config_dict(self) -> dict[str, Any]:
        """Build a semantiscan-compatible config dict from plugin config.

        Merges plugin-level settings with any raw semantiscan config
        passed through the ``semantiscan_config`` key.
        """
        base = dict(self.config.get("semantiscan_config", {}))
        # Ensure collection is set
        base.setdefault("collection_name", self.collection)
        # Make the retrieval strategy explicit so pipelines that read it
        # from config (e.g. QueryPipeline.run) use wairu's intended one.
        # The plugin's strategy uses the retrieve()-kwarg vocabulary
        # ("vector", "multi_query", ...); semantiscan's validated config
        # model only accepts its own literals, so translate — and skip
        # config injection entirely for untranslatable values (they are
        # still passed explicitly to retrieve()).
        config_strategy = _to_config_strategy(self.strategy)
        if config_strategy is not None:
            retrieval = dict(base.get("retrieval") or {})
            retrieval["strategy"] = config_strategy
            base["retrieval"] = retrieval
        else:
            logger.debug(
                "Retrieval strategy %r has no semantiscan config equivalent; "
                "passing it only as the explicit retrieve() argument",
                self.strategy,
            )
        return base

    def _ensure_ingest_pipeline(self) -> Any:
        """Lazily create the IngestionPipeline."""
        if self._ingest_pipeline is not None:
            return self._ingest_pipeline

        if not self._check_available():
            return None

        from semantiscan.pipelines.ingest import IngestionPipeline

        config_dict = self._get_config_dict()
        self._ingest_pipeline = IngestionPipeline(
            config_dict,
            self._llmcore,
        )
        return self._ingest_pipeline

    def _ensure_query_pipeline(self) -> Any:
        """Lazily create the QueryPipeline."""
        if self._query_pipeline is not None:
            return self._query_pipeline

        if not self._check_available():
            return None

        from semantiscan.pipelines.query import QueryPipeline

        config_dict = self._get_config_dict()
        self._query_pipeline = QueryPipeline(
            config_dict,
            self._llmcore,
        )
        return self._query_pipeline

    def set_llmcore(self, llmcore: Any) -> None:
        """Inject the llmcore instance for LLM operations.

        Called by the plugin loader or agent setup to provide the shared
        llmcore instance.  Must be called before using tools that
        require LLM operations (``index_code`` with commit analysis,
        ``get_context``).

        Args:
            llmcore: The ``LLMCore`` or ``LLMCoreProtocol`` instance.
        """
        self._llmcore = llmcore
        # Invalidate cached pipelines so they pick up the new instance
        self._ingest_pipeline = None
        self._query_pipeline = None

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Index a codebase directory into the vector store for semantic "
            "search. This must be run before search_code or get_context "
            "can return results for a given codebase."
        ),
        requires_approval=True,
        risk_level="medium",
    )
    async def index_code(
        self,
        target_path: str = "",
        collection: str = "",
    ) -> dict[str, Any]:
        """Index a codebase for semantic search.

        Scans the target directory, chunks source files, generates
        embeddings, and stores them in the vector database.

        Args:
            target_path: Path to the directory to index (default: configured path).
            collection: Collection name (default: configured collection).

        Returns:
            Dict with ``status``, ``files_processed``, ``chunks_stored``,
            and ``errors``.
        """
        pipeline = self._ensure_ingest_pipeline()
        if pipeline is None:
            return {
                "status": "error",
                "error": "semantiscan is not installed",
            }

        path = target_path or self.target_path
        resolved = Path(path).resolve()  # noqa: ASYNC240

        if not resolved.is_dir():
            return {
                "status": "error",
                "error": f"Directory not found: {resolved}",
            }

        try:
            logger.info("Indexing codebase: %s", resolved)
            result = pipeline.run(target_path=str(resolved))

            # Extract stats from the pipeline result
            stats = {}
            if hasattr(result, "to_dict"):
                stats = result.to_dict()
            elif isinstance(result, dict):
                stats = result
            else:
                stats = {"raw_result": str(result)}

            return {
                "status": "success",
                "path": str(resolved),
                "collection": collection or self.collection,
                **stats,
            }
        except Exception as exc:
            logger.error("Indexing failed: %s", exc, exc_info=True)
            return {
                "status": "error",
                "error": str(exc),
                "path": str(resolved),
            }

    @tool(
        description=(
            "Search the indexed codebase for code chunks relevant to a "
            "query. Returns ranked code snippets with file paths and "
            "relevance scores."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def search_code(
        self,
        query: str,
        top_k: int = 0,
    ) -> dict[str, Any]:
        """Search indexed code for relevant chunks.

        Performs semantic search over the vector store and returns the
        top-k most relevant code chunks.

        Args:
            query: Natural language search query.
            top_k: Number of results to return (0 = use default).

        Returns:
            Dict with ``status``, ``query``, ``results`` list, and
            ``count``.  Each result has ``content``, ``file_path``,
            ``score``, ``start_line``, ``end_line``.
        """
        pipeline = self._ensure_query_pipeline()
        if pipeline is None:
            return {
                "status": "error",
                "error": "semantiscan is not installed",
            }

        k = top_k if top_k > 0 else self.top_k

        try:
            chunks = _retrieve_chunks(pipeline, query=query, top_k=k, strategy=self.strategy)

            results = []
            for chunk in chunks:
                result_item: dict[str, Any] = {
                    "content": getattr(chunk, "content", str(chunk)),
                    "file_path": getattr(chunk, "file_path", "unknown"),
                    "score": getattr(chunk, "score", 0.0),
                    "start_line": getattr(chunk, "start_line", 0),
                    "end_line": getattr(chunk, "end_line", 0),
                }
                chunk_type = getattr(chunk, "chunk_type", None)
                if chunk_type:
                    result_item["chunk_type"] = chunk_type
                language = getattr(chunk, "language", None)
                if language:
                    result_item["language"] = language
                citation = _citation_from_chunk(chunk)
                if citation:
                    result_item["citation"] = citation
                results.append(result_item)

            return {
                "status": "success",
                "query": query,
                "count": len(results),
                "results": results,
            }
        except Exception as exc:
            logger.error("Search failed: %s", exc, exc_info=True)
            return {
                "status": "error",
                "error": str(exc),
                "query": query,
            }

    @tool(
        description=(
            "Perform a full RAG query: retrieve relevant code from the "
            "indexed codebase and generate an LLM-synthesized answer. "
            "Use this when the agent needs a natural-language explanation "
            "of how code works, not just raw snippets."
        ),
        risk_level="low",
        idempotent=True,
    )
    async def get_context(
        self,
        query: str,
        top_k: int = 0,
    ) -> dict[str, Any]:
        """Full RAG query — retrieve + LLM-generated answer.

        Retrieves relevant code chunks and uses an LLM to synthesize
        a coherent answer to the query based on the retrieved context.

        Args:
            query: Natural language question about the codebase.
            top_k: Number of chunks to retrieve (0 = use default).

        Returns:
            Dict with ``status``, ``query``, ``answer``, ``sources``,
            and ``chunks_used``.
        """
        pipeline = self._ensure_query_pipeline()
        if pipeline is None:
            return {
                "status": "error",
                "error": "semantiscan is not installed",
            }

        if self._llmcore is None:
            return {
                "status": "error",
                "error": (
                    "LLMCore instance not configured — call set_llmcore() "
                    "first or configure the plugin with an llmcore reference"
                ),
            }

        k = top_k if top_k > 0 else self.top_k

        try:
            result = _run_query_pipeline(pipeline, query=query, top_k=k)

            # Parse the pipeline result
            if isinstance(result, dict):
                return {
                    "status": "success",
                    "query": query,
                    **result,
                }
            result_dict = _plain_dict(result)
            if result_dict:
                return {
                    "status": "success",
                    "query": query,
                    **result_dict,
                }
            elif isinstance(result, str):
                return {
                    "status": "success",
                    "query": query,
                    "answer": result,
                }
            else:
                return {
                    "status": "success",
                    "query": query,
                    "answer": str(result),
                }
        except Exception as exc:
            logger.error("RAG query failed: %s", exc, exc_info=True)
            return {
                "status": "error",
                "error": str(exc),
                "query": query,
            }


def _citation_from_chunk(chunk: Any) -> dict[str, Any] | None:
    """Return a plain citation dictionary from old or new semantiscan chunks."""
    to_citation = getattr(chunk, "to_citation", None)
    citation = to_citation() if callable(to_citation) else None
    if citation is None:
        citation = getattr(chunk, "citation", None)
    return _plain_dict(citation)


def _retrieve_chunks(pipeline: Any, *, query: str, top_k: int, strategy: str) -> Any:
    """Call ``pipeline.retrieve`` passing ``strategy`` explicitly when supported.

    Older semantiscan releases lack the ``strategy`` kwarg; for those the
    pipeline falls back to its own configured strategy (which
    :meth:`SemantiscanPlugin._get_config_dict` also sets explicitly).
    """
    retrieve = pipeline.retrieve
    kwargs: dict[str, Any] = {"query": query, "top_k": top_k}
    try:
        parameters = inspect.signature(retrieve).parameters
    except (TypeError, ValueError):
        parameters = {}
    if strategy and "strategy" in parameters:
        kwargs["strategy"] = strategy
    return retrieve(**kwargs)


def _run_query_pipeline(pipeline: Any, *, query: str, top_k: int) -> Any:
    """Call old and new semantiscan query pipelines without assuming kwargs."""
    run = pipeline.run
    kwargs: dict[str, Any] = {"query": query}
    try:
        parameters = inspect.signature(run).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "top_k" in parameters:
        kwargs["top_k"] = top_k
    return run(**kwargs)


def _plain_dict(value: Any) -> dict[str, Any] | None:
    """Serialize optional semantiscan models without importing their classes."""
    if not value:
        return None
    if isinstance(value, dict):
        return dict(value)

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        for kwargs in ({"mode": "json"}, {}):
            try:
                data = model_dump(**kwargs)
            except TypeError:
                continue
            if isinstance(data, dict):
                return dict(data)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, dict):
            return dict(data)

    dict_method = getattr(value, "dict", None)
    if callable(dict_method):
        data = dict_method()
        if isinstance(data, dict):
            return dict(data)
    return None


__all__ = ["SemantiscanPlugin"]
