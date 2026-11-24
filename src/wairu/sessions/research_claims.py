"""Source-bound claim assessments for Wairu's research tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256

from wairu.sessions.research_state import make_source, significant_terms

MAX_CLAIMS = 20
MAX_CLAIM_CHARS = 1000
MAX_VERIFIER_OUTPUT = 4096
_MAX_PROMPT_BYTES = 32 * 1024
_MAX_PER_CLAIM = 4
_WINDOW_CHARS = 1800
_MAX_WEB_CAPTURE = 50_000
_MAX_WEB_REVISIONS = 16
_TRUNCATION = re.compile(r"\n\.\.\. \(truncated at \d+ chars\)$")
_RELATIONS = ("supports", "contradicts")


@dataclass(frozen=True)
class Passage:
    source_id: str
    kind: str
    revision: str
    text: str
    observed_at: str
    offset: int = 0
    source_sha256: str | None = None
    chunk_id: str | None = None
    pages: tuple[int, int] | None = None

    def cite(self, relation: str, start: int, quote: str) -> dict:
        return {
            "source_id": self.source_id, "source_kind": self.kind, "revision_sha256": self.revision,
            "relation": relation, "quote": quote, "observed_at": self.observed_at,
            "char_span": [self.offset + start, self.offset + start + len(quote)],
            "source_sha256": self.source_sha256, "chunk_id": self.chunk_id, "pages": self.pages,
        }


class WebEvidence:
    """Keep bounded revisions of fetched text for use within one research run."""

    def __init__(self) -> None:
        self._captures: dict[tuple[str, str], tuple[dict, Passage]] = {}

    def capture(self, result: dict) -> None:
        if result.get("status") != "success" or not isinstance(result.get("content"), str):
            return
        try:
            source = make_source(result.get("url", ""), fetched=True)
        except ValueError:
            return
        text = result["content"]
        if result.get("truncated") is True:
            text = _TRUNCATION.sub("", text)
        text = text[:_MAX_WEB_CAPTURE]
        if not source or not text.strip():
            return
        digest = _digest(text)
        key = source["id"], digest
        if key not in self._captures:
            if len(self._captures) == _MAX_WEB_REVISIONS:
                del self._captures[next(iter(self._captures))]
            self._captures[key] = (source, Passage(
                source["id"], "web_capture", digest, text, datetime.now(UTC).isoformat(timespec="seconds"),
            ))

    def sources(self) -> list[dict]:
        return [source.copy() for source, _ in self._captures.values()]

    def passages(self, claim: str) -> list[Passage]:
        """Rank bounded overlapping windows of retained text without a model call."""
        words = significant_terms(claim)
        ranked = []
        for _, capture in self._captures.values():
            for offset in range(0, len(capture.text), _WINDOW_CHARS - 200):
                excerpt = capture.text[offset:offset + _WINDOW_CHARS]
                overlap = len(words & significant_terms(excerpt))
                if overlap:
                    ranked.append((overlap, Passage(
                        capture.source_id, capture.kind, capture.revision, excerpt,
                        capture.observed_at, offset=offset,
                    )))
        ranked.sort(key=lambda row: row[0], reverse=True)
        distinct = {}
        for _, passage in ranked:
            distinct.setdefault((passage.source_id, passage.revision), passage)
        preferred = list(distinct.values())[:_MAX_PER_CLAIM]
        if len(preferred) < _MAX_PER_CLAIM:
            preferred.extend([passage for _, passage in ranked if passage not in preferred][:_MAX_PER_CLAIM - len(preferred)])
        return preferred


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def imported_passages(hits: list[dict]) -> list[Passage]:
    passages = []
    for hit in hits:
        provenance = hit.get("provenance") or {}
        if provenance.get("status") not in ("current", "captured") or not hit["content"].strip():
            continue
        text = hit["content"]
        if _digest(text) != provenance["excerpt_sha256"]:
            continue
        pages = provenance["pages"]
        passages.append(Passage(
            hit["source_id"], "imported_document", provenance["excerpt_sha256"], text[:_WINDOW_CHARS],
            provenance["observed_at"], source_sha256=provenance["source_sha256"], chunk_id=hit["chunk_id"],
            pages=tuple(pages) if pages else None,
        ))
    return passages[:_MAX_PER_CLAIM]


def verifier_input(claims: list[str], candidates: list[list[Passage]]) -> tuple[str, dict[int, list[Passage]]]:
    """Fit real context to a single request and retain the exact excerpts sent."""
    request: dict[int, list[Passage]] = {}
    rows = []
    remaining = _MAX_PROMPT_BYTES - len('{"claims":[]}')
    for index, (claim, passages) in enumerate(zip(claims, candidates, strict=True)):
        chosen = []
        row = {"claim_id": index, "claim": claim, "passages": []}
        size = len(json.dumps(row, ensure_ascii=True)) + 1
        for passage in passages[:_MAX_PER_CLAIM]:
            item = {"passage_id": len(chosen), "text": passage.text}
            cost = len(json.dumps(item, ensure_ascii=True)) + 2
            if size + cost <= remaining:
                row["passages"].append(item)
                chosen.append(passage)
                size += cost
        if chosen:
            rows.append(row)
            remaining -= size
            request[index] = chosen
    return json.dumps({"claims": rows}, ensure_ascii=True), request


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate assessment field")
    return fields


def assessments(response: str, claims: list[str], sent: dict[int, list[Passage]]) -> dict[int, dict]:
    """Admit only verdicts bound to an exact quote in a passage supplied for that claim."""
    if not isinstance(response, str) or len(response) > 32 * 1024:
        raise ValueError("Invalid research assessment")
    data = json.loads(response, object_pairs_hook=_unique)
    if (
        not isinstance(data, dict) or data.keys() != {"claims"}
        or not isinstance(data["claims"], list) or len(data["claims"]) > len(sent)
    ):
        raise ValueError("Invalid research assessment")
    output = {}
    for row in data["claims"]:
        if not isinstance(row, dict) or row.keys() != {"claim_id", "evidence"}:
            raise ValueError("Invalid claim assessment")
        index = row["claim_id"]
        if type(index) is not int or index not in sent or index in output:
            raise ValueError("Unknown or duplicate claim ID")
        citations = row["evidence"]
        if not isinstance(citations, list) or len(citations) > _MAX_PER_CLAIM:
            raise ValueError("Invalid claim evidence list")
        citations = [_admit_quote(item, sent[index]) for item in citations]
        if any(item is None for item in citations):
            output[index] = insufficient(claims[index], "unverified_quote")
            continue
        anchors = {}
        for item in citations:
            anchor = (item["source_id"], item["source_sha256"], item["chunk_id"], item["revision_sha256"], *item["char_span"])
            if anchor in anchors and anchors[anchor]["relation"] != item["relation"]:
                output[index] = insufficient(claims[index], "conflicting_quote_labels")
                break
            anchors[anchor] = item
        if index in output:
            continue
        citations = list(anchors.values())
        relations = {item["relation"] for item in citations}
        status, reason = {
            frozenset({"supports"}): ("supported", None),
            frozenset({"contradicts"}): ("contradicted", None),
            frozenset(_RELATIONS): ("insufficient", "conflicting_evidence"),
            frozenset(): ("insufficient", "no_support_or_contradiction"),
        }[frozenset(relations)]
        output[index] = {
            "claim": claims[index], "status": status, "reason": reason,
            "source_ids": list(dict.fromkeys(item["source_id"] for item in citations)), "evidence": citations,
        }
    return output


def _admit_quote(item, passages: list[Passage]) -> dict | None:
    if not isinstance(item, dict) or item.keys() != {"passage_id", "relation", "quote"}:
        return None
    index, relation, quote = item["passage_id"], item["relation"], item["quote"]
    if (
        type(index) is not int or not 0 <= index < len(passages) or relation not in _RELATIONS
        or not isinstance(quote, str) or not 8 <= len(quote.strip()) <= 800
    ):
        return None
    passage = passages[index]
    start = passage.text.find(quote)
    if start == -1 or passage.text.find(quote, start + 1) != -1:
        return None
    return passage.cite(relation, start, quote)


def insufficient(claim: str, reason: str) -> dict:
    return {"claim": claim, "status": "insufficient", "reason": reason, "source_ids": [], "evidence": []}
