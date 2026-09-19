# src/wairu/sessions/research_corpus.py
"""Per-run research corpus: run-scoped collection naming + isolation guards.

F9 deep-research v2 (part B). Pure, dependency-light helpers used by the
research preset's *per-run document ingestion* path. Keeping the naming and
isolation logic here (no semantiscan / network imports) makes the
correctness+privacy boundary trivially unit-testable and importable anywhere.

The core boundary this module enforces: fetched research documents are indexed
into an **ephemeral, run-scoped** vector collection (``wairu-research-<run-id>``)
— *never* the user's main/default index. :func:`research_collection_name`
mints the name and :func:`assert_run_scoped` refuses anything that would
collapse that isolation (a blank run id, the default index, a reserved name).
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

#: Every per-run research collection carries this prefix. The prefix is part of
#: the isolation contract: retrieval/ingestion assert it, so a bug that pointed
#: the run corpus at the user's index would fail loudly instead of silently
#: writing there.
RESEARCH_COLLECTION_PREFIX: str = "wairu-research-"

#: Collection names that must NEVER be used as a per-run research collection —
#: they are (or resemble) the user's main/default index. Compared
#: case-insensitively. This is a defence-in-depth backstop on top of the
#: prefix check.
_RESERVED_INDEX_NAMES: frozenset[str] = frozenset(
    {"", "default", "main", "wairu", "memory", "code", "codebase"}
)

#: Rich-document extensions semantiscan's ingestor can extract+chunk. Mirrors
#: ``semantiscan.ingestion.RICH_DOCUMENT_EXTENSIONS`` but is duplicated so this
#: pure helper never imports the heavy ingestion stack.
_INGESTIBLE_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".epub", ".html", ".htm", ".xhtml", ".djvu"}
)

#: content-type → extension for URL downloads whose path carries no usable
#: suffix. Unknown/omitted types fall back to ``.html`` (the most forgiving
#: extractor) so text-ish pages still ingest.
_CONTENT_TYPE_EXTENSIONS: dict[str, str] = {
    "application/pdf": ".pdf",
    "application/epub+zip": ".epub",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".html",
}

#: Default per-document size ceiling (bytes) for research ingestion. Bounds the
#: download / on-disk footprint on the research path. ``<= 0`` disables the cap.
DEFAULT_MAX_INGEST_BYTES: int = 10 * 1024 * 1024  # 10 MiB


def research_collection_name(run_id: str) -> str:
    """Return the run-scoped research collection name for ``run_id``.

    The name is ``wairu-research-<sanitized-run-id>``. A blank run id raises
    :class:`ValueError` — a blank id would collapse every run onto a single
    shared collection and break the per-run isolation boundary.

    Args:
        run_id: The session / run identifier (e.g. ``AutonomousSession.session_id``).

    Returns:
        The run-scoped collection name.

    Raises:
        ValueError: If ``run_id`` is blank.
    """
    rid = str(run_id or "").strip()
    if not rid:
        raise ValueError(
            "run_id must be non-empty to mint a run-scoped research collection "
            "(a blank id would break per-run isolation)"
        )
    safe = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in rid)
    return f"{RESEARCH_COLLECTION_PREFIX}{safe}"


def assert_run_scoped(collection: str, *, default_collection: str = "default") -> str:
    """Validate ``collection`` is a per-run research collection and return it.

    Refuses any name that is not prefixed with :data:`RESEARCH_COLLECTION_PREFIX`,
    is a reserved/default index name, or equals the caller-supplied
    ``default_collection`` — the correctness+privacy guard that keeps research
    ingestion off the user's main index.

    Args:
        collection: The candidate collection name.
        default_collection: The user's configured default index (never allowed).

    Returns:
        ``collection`` (stripped) when it is safely run-scoped.

    Raises:
        ValueError: If ``collection`` is not a distinct run-scoped collection.
    """
    name = str(collection or "").strip()
    if not name.startswith(RESEARCH_COLLECTION_PREFIX):
        raise ValueError(
            f"research collection {name!r} is not run-scoped "
            f"(must start with {RESEARCH_COLLECTION_PREFIX!r})"
        )
    if name == RESEARCH_COLLECTION_PREFIX:  # prefix with an empty run id
        raise ValueError("research collection has an empty run id")
    if name.lower() in _RESERVED_INDEX_NAMES:
        raise ValueError(f"research collection {name!r} collides with a reserved index name")
    default_name = str(default_collection or "").strip().lower()
    if default_name and name.lower() == default_name:
        raise ValueError(
            f"research collection {name!r} must be distinct from the default index "
            f"{default_collection!r}"
        )
    return name


def is_run_scoped(collection: str, *, default_collection: str = "default") -> bool:
    """Boolean form of :func:`assert_run_scoped` (never raises)."""
    try:
        assert_run_scoped(collection, default_collection=default_collection)
        return True
    except ValueError:
        return False


def pick_document_extension(source: str, content_type: str = "") -> str:
    """Choose a safe, ingestible file extension for a fetched document.

    Prefers the URL/path suffix when it is a known rich-document extension,
    then the ``content_type``, then falls back to ``.html``.

    Args:
        source: The URL or local path the document came from.
        content_type: Optional HTTP ``Content-Type`` header value.

    Returns:
        A lowercase extension including the leading dot (e.g. ``".pdf"``).
    """
    text = str(source or "")
    path_part = urlsplit(text).path if "://" in text else text
    suffix = Path(path_part).suffix.lower()
    if suffix in _INGESTIBLE_EXTENSIONS:
        return suffix
    ct = str(content_type or "").split(";")[0].strip().lower()
    if ct in _CONTENT_TYPE_EXTENSIONS:
        return _CONTENT_TYPE_EXTENSIONS[ct]
    return ".html"


def within_size_bound(nbytes: int, max_bytes: int) -> bool:
    """Return ``True`` when ``nbytes`` is within ``max_bytes`` (``<= 0`` = no cap)."""
    try:
        n = int(nbytes)
        cap = int(max_bytes)
    except (TypeError, ValueError):
        return False
    return cap <= 0 or n <= cap


__all__ = [
    "DEFAULT_MAX_INGEST_BYTES",
    "RESEARCH_COLLECTION_PREFIX",
    "assert_run_scoped",
    "is_run_scoped",
    "pick_document_extension",
    "research_collection_name",
    "within_size_bound",
]
