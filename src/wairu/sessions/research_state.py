# src/wairu/sessions/research_state.py
"""Structured research working-memory: typed keys, URL dedup, and citations.

F9 deep-research v2 (part A). This module holds the *pure* data-model helpers
used by the research preset — no session/LLM/network coupling, so every helper
is trivially unit-testable and safe to import anywhere.

The research working memory is a small typed schema layered on top of the
``EnhancedAgentState.working_memory`` dict (see
:meth:`wairu.sessions.manager.AutonomousSession._accumulate_working_memory`):

* ``sources`` — deduped list of ``{id, url, title, snippet, fetched}`` dicts,
  where ``url`` is the *normalized* form (see :func:`normalize_url`);
* ``findings`` — free-text notes accumulated per iteration (managed by the
  base accumulator);
* ``open_questions`` — questions still to resolve;
* ``sub_queries`` — decomposed search queries;
* ``synthesis_draft`` — the working draft of the final report.

Only ``sources`` is populated mechanically here (from ``web_search`` /
``web_fetch`` tool results); the remaining keys are initialized so the
feedback loop can surface and the model can maintain them.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Typed research-state keys and their empty defaults. ``findings`` is owned by
# the base accumulator but listed here so the schema is discoverable in one
# place.
RESEARCH_STATE_DEFAULTS: dict[str, Any] = {
    "sources": [],
    "findings": [],
    "open_questions": [],
    "sub_queries": [],
    "synthesis_draft": "",
    "verifications": [],
}

# Query parameters that carry no semantic meaning — click/campaign trackers.
# Matched case-insensitively. Anything NOT listed here (id, q, page, v, …) is
# preserved so distinct resources never collapse.
_TRACKING_PARAMS_EXACT: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "gclsrc",
        "dclid",
        "msclkid",
        "yclid",
        "mc_eid",
        "mc_cid",
        "igshid",
        "_hsenc",
        "_hsmi",
        "vero_id",
        "oly_enc_id",
        "oly_anon_id",
        "wickedid",
        "twclid",
        "ttclid",
    }
)
_TRACKING_PARAM_PREFIXES: tuple[str, ...] = ("utm_",)

# Default ports that are stripped so ``http://x:80/`` == ``http://x/``.
_DEFAULT_PORTS: dict[str, str] = {"http": "80", "https": "443", "ftp": "21"}


def _is_tracking_param(key: str) -> bool:
    """Return ``True`` if a query-parameter key is a known tracking token."""
    lowered = key.lower()
    if lowered in _TRACKING_PARAMS_EXACT:
        return True
    return any(lowered.startswith(prefix) for prefix in _TRACKING_PARAM_PREFIXES)


def normalize_url(url: str) -> str:
    """Return a canonical form of ``url`` for dedup, preserving distinctness.

    Normalization rules (all conservative — they only fold *equivalent* URLs,
    never *distinct* ones):

    * lowercase the scheme and host (paths/queries keep their case);
    * drop a default port (``:80`` on http, ``:443`` on https, ``:21`` on ftp);
    * strip a trailing slash from the path (but never from the root);
    * drop the fragment (``#section``);
    * drop tracking query params (``utm_*``, ``fbclid``, ``gclid``, …) while
      preserving every semantically-significant param and its order.

    A blank/non-string input yields ``""``.
    """
    if not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()

    # Lowercase host; strip a default port; preserve userinfo verbatim.
    host = (parts.hostname or "").lower()
    netloc = ""
    if parts.username is not None or parts.password is not None:
        auth = parts.username or ""
        if parts.password is not None:
            auth += f":{parts.password}"
        netloc += f"{auth}@"
    netloc += host
    if parts.port is not None and str(parts.port) != _DEFAULT_PORTS.get(scheme):
        netloc += f":{parts.port}"
    # Fallback: if urlsplit could not parse a host (scheme-less input), keep the
    # original netloc lowercased so behaviour stays deterministic.
    if not host and parts.netloc:
        netloc = parts.netloc.lower()

    path = parts.path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    elif path == "/":
        path = ""

    kept_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    ]
    query = urlencode(kept_pairs)

    return urlunsplit((scheme, netloc, path, query, ""))


def _source_id(normalized_url: str) -> str:
    """Return a stable, deterministic id for a normalized URL."""
    digest = hashlib.sha1(normalized_url.encode("utf-8")).hexdigest()
    return f"src-{digest[:10]}"


def make_source(
    url: str,
    title: str = "",
    snippet: str = "",
    fetched: bool = False,
) -> dict[str, Any]:
    """Build a typed source record with a normalized URL and stable id.

    Returns an empty dict when ``url`` normalizes to blank, so callers can
    ``if src:`` to skip unusable entries.
    """
    normalized = normalize_url(url)
    if not normalized:
        return {}
    return {
        "id": _source_id(normalized),
        "url": normalized,
        "title": str(title or "").strip(),
        "snippet": str(snippet or "").strip(),
        "fetched": bool(fetched),
    }


def sources_from_tool_result(tool_name: str, result: Any) -> list[dict[str, Any]]:
    """Extract candidate source records from a tool's result payload.

    Understands the shapes emitted by the ``web`` plugin:

    * ``web_search`` → ``{"results": [{"title", "url", "snippet"}, …]}`` — each
      result becomes a source with ``fetched=False`` (discovered, not read);
    * ``web_fetch`` → ``{"status": "success", "url": …}`` — the fetched URL
      becomes a source with ``fetched=True``.

    Any other tool (or a malformed payload) yields ``[]``.
    """
    if not isinstance(result, dict):
        return []

    out: list[dict[str, Any]] = []
    if tool_name == "web_search":
        for item in result.get("results") or []:
            if not isinstance(item, dict):
                continue
            src = make_source(
                url=item.get("url", ""),
                title=item.get("title", ""),
                snippet=item.get("snippet", ""),
                fetched=False,
            )
            if src:
                out.append(src)
    elif tool_name == "web_fetch":
        if result.get("status") == "success":
            src = make_source(
                url=result.get("url", ""),
                title=result.get("title", ""),
                snippet="",
                fetched=True,
            )
            if src:
                out.append(src)
    return out


def merge_sources(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Dedup ``incoming`` sources into ``existing`` by normalized URL.

    A URL already present is *not* re-added (so it is never re-fetched), but if
    the incoming record was ``fetched`` while the stored one was not, the stored
    record is upgraded to ``fetched=True``.

    Returns ``(merged, added)`` — ``merged`` is the full deduped list (existing
    order preserved, new sources appended), ``added`` is only the newly-added
    records.
    """
    merged: list[dict[str, Any]] = []
    by_url: dict[str, dict[str, Any]] = {}
    for src in existing:
        if isinstance(src, dict) and src.get("url"):
            by_url[src["url"]] = src
            merged.append(src)

    added: list[dict[str, Any]] = []
    for src in incoming:
        if not isinstance(src, dict):
            continue
        url = src.get("url", "")
        if not url:
            continue
        if url in by_url:
            if src.get("fetched") and not by_url[url].get("fetched"):
                by_url[url]["fetched"] = True
            continue
        by_url[url] = src
        merged.append(src)
        added.append(src)
    return merged, added


def render_citations(
    sources: list[dict[str, Any]],
    accessed: str = "",
) -> list[dict[str, Any]]:
    """Render deduped sources as numbered citation entries.

    The numbering is 1-based and off-by-one-safe: entry ``n`` corresponds to
    ``sources[n - 1]``. Each entry is
    ``{"n", "title", "url", "accessed", "text"}`` where ``text`` is the
    human-facing ``[n] Title — URL (accessed …)`` line.

    Args:
        sources: Deduped source records (see :func:`make_source`).
        accessed: Optional access date to stamp on every citation.
    """
    entries: list[dict[str, Any]] = []
    for index, src in enumerate(sources, start=1):
        if not isinstance(src, dict):
            continue
        url = str(src.get("url", "") or "")
        title = str(src.get("title", "") or "").strip() or url or "Untitled"
        text = f"[{index}] {title} — {url}" if url else f"[{index}] {title}"
        if accessed:
            text += f" (accessed {accessed})"
        entries.append(
            {
                "n": index,
                "title": title,
                "url": url,
                "accessed": accessed,
                "text": text,
            }
        )
    return entries


# --------------------------------------------------------------------------
# Claim verification (F9 "Full" — grounding pass)
# --------------------------------------------------------------------------

# The three verdicts a claim can receive. ``supported`` = grounded in at least
# one gathered source / ingested passage; ``unsupported`` = a grounded corpus
# WAS searched and turned up no supporting evidence; ``uncertain`` = no corpus
# was available to ground against and no gathered source matched (we can neither
# confirm nor refute it offline).
CLAIM_STATUS_SUPPORTED: str = "supported"
CLAIM_STATUS_UNSUPPORTED: str = "unsupported"
CLAIM_STATUS_UNCERTAIN: str = "uncertain"

# Fraction of a claim's significant terms that must appear in an evidence text
# for it to count as supporting the claim. Deliberately conservative.
_SUPPORT_TERM_THRESHOLD: float = 0.5
# A corpus passage whose retrieval score clears this bar is treated as relevant
# support even if lexical overlap is thin (the retriever already judged it).
_CORPUS_SCORE_THRESHOLD: float = 0.35
# Shortest text (chars) accepted as a candidate claim during extraction.
_MIN_CLAIM_LEN: int = 20

# Common function words dropped before overlap scoring so claims are compared on
# their content terms, not their grammar.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "was", "were", "with", "that", "this",
        "from", "have", "has", "had", "not", "but", "its", "their", "them",
        "they", "which", "what", "when", "where", "who", "whom", "how", "why",
        "into", "onto", "over", "under", "than", "then", "also", "such", "some",
        "any", "all", "can", "could", "would", "should", "may", "might", "will",
        "shall", "must", "been", "being", "does", "did", "done", "these",
        "those", "there", "here", "about", "between", "because", "while",
        "however", "therefore", "thus", "hence", "each", "both", "either",
        "neither", "more", "most", "less", "least", "very", "much", "many",
        "one", "two", "three", "per", "via", "using", "used", "use",
    }
)

# Prefixes that mark a line as a citation/reference pointer rather than a claim.
_NON_CLAIM_PREFIXES: tuple[str, ...] = ("http", "www.", "see ", "source", "reference", "cite")
# Strip a leading markdown bullet / ordered-list marker.
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
# Strip the ``[iter N] `` prefix the base accumulator stamps on findings.
_ITER_PREFIX_RE = re.compile(r"^\s*\[iter\s+\d+\]\s*")
# Split a block into rough sentences on terminal punctuation.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def significant_terms(text: str) -> set[str]:
    """Return the set of content-bearing terms in ``text`` (lowercased).

    Tokens shorter than three characters and common function words
    (:data:`_STOPWORDS`) are dropped so claim/evidence comparison is driven by
    meaningful terms.
    """
    tokens = re.split(r"[^a-z0-9]+", str(text or "").lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


def _support_fraction(claim_terms: set[str], evidence_text: str) -> float:
    """Fraction of ``claim_terms`` that also appear in ``evidence_text``."""
    if not claim_terms:
        return 0.0
    evidence = significant_terms(evidence_text)
    if not evidence:
        return 0.0
    return len(claim_terms & evidence) / len(claim_terms)


def extract_claims(
    synthesis_draft: str = "",
    findings: list[Any] | None = None,
    max_claims: int = 20,
) -> list[str]:
    """Extract candidate factual claims from the working draft (or findings).

    Prefers ``synthesis_draft`` — the model's evolving report — splitting it into
    bullet lines and sentences. When the draft is empty, falls back to the
    accumulated ``findings`` (stripping their ``[iter N]`` prefix). Headings,
    blank lines, reference pointers and very short fragments are skipped, and
    the result is de-duplicated (case-insensitively) and capped at
    ``max_claims``. Pure and deterministic.
    """
    blocks: list[str] = []
    draft = str(synthesis_draft or "").strip()
    if draft:
        blocks.append(draft)
    else:
        for finding in findings or []:
            blocks.append(_ITER_PREFIX_RE.sub("", str(finding)))

    claims: list[str] = []
    seen: set[str] = set()
    for block in blocks:
        for raw_line in block.splitlines():
            line = _BULLET_RE.sub("", raw_line.strip()).strip()
            if not line or line.startswith("#") or line.startswith("|"):
                continue
            for sentence in _SENTENCE_RE.split(line):
                candidate = sentence.strip()
                if len(candidate) < _MIN_CLAIM_LEN:
                    continue
                lowered = candidate.lower()
                if lowered.startswith(_NON_CLAIM_PREFIXES):
                    continue
                if lowered in seen:
                    continue
                seen.add(lowered)
                claims.append(candidate)
                if len(claims) >= max_claims:
                    return claims
    return claims


def verify_claim(
    claim: str,
    sources: list[dict[str, Any]] | None,
    corpus_hits: list[dict[str, Any]] | None = None,
    corpus_searched: bool = False,
    threshold: float = _SUPPORT_TERM_THRESHOLD,
) -> dict[str, Any]:
    """Decide whether ``claim`` is grounded in the gathered evidence.

    Pure decision logic — the network/retrieval is the caller's job. Checks the
    claim's significant terms against every accumulated source (title + snippet)
    and against any ``corpus_hits`` (ingested-passage content, or a strong
    retrieval score). See :data:`CLAIM_STATUS_SUPPORTED` etc. for the verdict
    semantics.

    Args:
        claim: The claim text to check.
        sources: Accumulated deduped source records (``id``/``title``/``snippet``).
        corpus_hits: Grounded-retrieval results for this claim, each a dict that
            may carry ``source_id``/``url``, ``content`` and ``score``.
        corpus_searched: ``True`` when a grounded corpus was actually queried
            for this claim (distinguishes ``unsupported`` from ``uncertain``).
        threshold: Minimum claim-term overlap fraction to count as support.

    Returns:
        ``{"claim", "status", "source_ids"}`` — ``source_ids`` lists the ids of
        the supporting evidence (empty unless ``status == "supported"``).
    """
    claim_terms = significant_terms(claim)
    supporting: list[str] = []

    for src in sources or []:
        if not isinstance(src, dict):
            continue
        sid = str(src.get("id") or "")
        if not sid:
            continue
        text = f"{src.get('title', '')} {src.get('snippet', '')}"
        if _support_fraction(claim_terms, text) >= threshold and sid not in supporting:
            supporting.append(sid)

    for hit in corpus_hits or []:
        if not isinstance(hit, dict):
            continue
        sid = str(hit.get("source_id") or hit.get("url") or "")
        if not sid:
            continue
        try:
            score = float(hit.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        relevant = (
            score >= _CORPUS_SCORE_THRESHOLD
            or _support_fraction(claim_terms, hit.get("content", "")) >= threshold
        )
        if relevant and sid not in supporting:
            supporting.append(sid)

    if supporting:
        status = CLAIM_STATUS_SUPPORTED
    elif corpus_searched:
        status = CLAIM_STATUS_UNSUPPORTED
    else:
        status = CLAIM_STATUS_UNCERTAIN
    return {"claim": str(claim), "status": status, "source_ids": supporting}


def verifications_from_tool_result(tool_name: str, result: Any) -> list[dict[str, Any]] | None:
    """Extract a verification list from a ``research_verify`` tool result.

    Returns the ``verifications`` list (each ``{claim, status, source_ids}``)
    when ``tool_name`` is ``research_verify`` and the call succeeded, else
    ``None`` (so the accumulator can tell "no verify happened" from "verify
    produced an empty list").
    """
    if tool_name != "research_verify" or not isinstance(result, dict):
        return None
    if result.get("status") != "success":
        return None
    entries = result.get("verifications")
    if not isinstance(entries, list):
        return None
    return [e for e in entries if isinstance(e, dict)]


# --------------------------------------------------------------------------
# Exportable cited report (F9 "Full")
# --------------------------------------------------------------------------


def _md_cell(text: str, max_len: int = 200) -> str:
    """Sanitize free text for a single markdown-table cell."""
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) > max_len:
        collapsed = collapsed[: max_len - 1].rstrip() + "…"
    return collapsed.replace("|", "\\|")


def render_research_report(state: dict[str, Any] | None, accessed: str = "") -> str:
    """Render a structured, cited markdown research report from ``state``.

    Pure and unit-testable — ``state`` is the research working memory (see
    :data:`RESEARCH_STATE_DEFAULTS`) optionally augmented with ``title``/``goal``
    and ``verifications`` (from :func:`verify_claim`). Sections that have no
    content are omitted (e.g. the claim-verification table is dropped when no
    verification ran).

    Args:
        state: Research working-memory snapshot.
        accessed: Optional access date stamped on the report and citations.

    Returns:
        A markdown document string.
    """
    state = state or {}
    title = str(
        state.get("title") or state.get("topic") or state.get("goal") or "Research Report"
    ).strip()
    synthesis = str(state.get("synthesis_draft") or "").strip()
    findings = [str(f) for f in (state.get("findings") or []) if str(f).strip()]
    sources = [s for s in (state.get("sources") or []) if isinstance(s, dict)]
    verifications = [v for v in (state.get("verifications") or []) if isinstance(v, dict)]
    open_questions = [str(q) for q in (state.get("open_questions") or []) if str(q).strip()]
    receipt = state.get("evidence_receipt")
    claim_digests = set(receipt["claim_digests"]) if receipt is not None else set()

    citations = render_citations(sources, accessed=str(accessed or "").strip())
    # Map a source id → its 1-based citation number so the verification table
    # can reference the numbered bibliography.
    id_to_num: dict[str, int] = {}
    for src, entry in zip(sources, citations, strict=True):
        sid = str(src.get("id") or "")
        if sid:
            id_to_num[sid] = entry["n"]

    lines: list[str] = ["# Research Report", "", f"**Goal:** {title}"]
    if accessed:
        lines += ["", f"_Generated {accessed}_"]

    lines += ["", "## Executive Summary", ""]
    lines.append(synthesis if synthesis else "_No synthesis draft was produced._")

    lines += ["", "## Findings", ""]
    if findings:
        for finding in findings:
            cleaned = " ".join(_ITER_PREFIX_RE.sub("", finding).split())
            lines.append(f"- {cleaned}")
    else:
        lines.append("_No findings were recorded._")

    if verifications:
        lines += ["", "## Claim Verification", ""]
        if claim_digests:
            from wairu.sessions.research_receipt import observation_digest

        lines += (["| Claim | Status | Sources | Evidence SHA-256 |", "| --- | --- | --- | --- |"] if claim_digests else
                  ["| Claim | Status | Sources |", "| --- | --- | --- |"])
        for entry in verifications:
            claim = _md_cell(entry.get("claim", ""))
            status = _md_cell(entry.get("status", CLAIM_STATUS_UNCERTAIN))
            refs = []
            for sid in entry.get("source_ids") or []:
                num = id_to_num.get(str(sid))
                refs.append(f"[{num}]" if num else _md_cell(str(sid)))
            row = f"| {claim} | {status} | {', '.join(refs) if refs else '—'} |"
            if claim_digests:
                digest = observation_digest(str(entry.get("claim") or ""))
                row += f" `{digest}` |" if digest in claim_digests else " — |"
            lines.append(row)

    if receipt is not None:
        lines += ["", "## Imported Document Evidence", "",
                  f"Receipt SHA-256 `{receipt['sha256']}`.",
                  f"Saved {receipt['count']} passage observations. Omitted {receipt['omitted']}."]

    if open_questions:
        lines += ["", "## Open Questions", ""]
        for question in open_questions:
            lines.append(f"- {' '.join(question.split())}")

    lines += ["", "## Sources", ""]
    if citations:
        for entry in citations:
            lines.append(entry["text"])
    else:
        lines.append("_No sources were gathered._")

    return "\n".join(lines) + "\n"


__all__ = [
    "CLAIM_STATUS_SUPPORTED",
    "CLAIM_STATUS_UNCERTAIN",
    "CLAIM_STATUS_UNSUPPORTED",
    "RESEARCH_STATE_DEFAULTS",
    "extract_claims",
    "make_source",
    "merge_sources",
    "normalize_url",
    "render_citations",
    "render_research_report",
    "significant_terms",
    "sources_from_tool_result",
    "verifications_from_tool_result",
    "verify_claim",
]
