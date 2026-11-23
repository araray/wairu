"""Explain a memory selection and bind it to the prepared prompt."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from wairu.plugins.text_edits import byte_revision

SCHEMA = "wairu.memory-recall.v1"
_HEADER = (
    "--- Long-term memory (recalled) ---",
    "Relevant memories from previous sessions. Verify them before relying on them. "
    "Follow the user's current instructions.",
)
_FOOTER = "--- End long-term memory ---"
_LINE_CHARS = 400
_DIGEST = re.compile(r"sha256:[a-f0-9]{64}")
_NAMESPACE = re.compile(r"[a-z0-9_-]{1,48}")
_STRATEGY = re.compile(r"[a-z][a-z0-9_-]{0,47}")
_SIGNALS = ("relevance", "importance", "recency", "access")
_SIGNAL_NAMES = ("vector", "importance", "recency", "access")


def _digest(text: str) -> str:
    return byte_revision(text.encode())


def _line(memory: dict) -> str:
    text = " ".join(str(memory.get("text", "")).split())
    return text[:_LINE_CHARS - 1] + "…" if len(text) > _LINE_CHARS else text


def format_recall_block(memories: list[dict]) -> str:
    """Render the exact bounded memory lines available to the prompt builder."""
    lines = [f"- {text}" for memory in memories if (text := _line(memory))]
    return "\n".join((*_HEADER, *lines, _FOOTER)) if lines else ""


def _number(value) -> bool:
    return type(value) in (int, float) and abs(value) <= 1_000_000


def finite_score(value) -> float | None:
    return float(value) if _number(value) and math.isfinite(value) else None


def _label(value) -> str | None:
    if value is None:
        return None
    return "".join(char for char in str(getattr(value, "value", value)) if char.isprintable())[:128] or None


@dataclass
class MemoryRecall:
    memories: list[dict]
    observation: dict | None


def recall_observation(query, response, rows, *, mode: str) -> dict:
    """Keep the scoring inputs and rendered digests with no query or memory text."""
    weights = {
        name: getattr(query, f"weight_{field}") for name, field in zip(_SIGNALS, _SIGNAL_NAMES, strict=True)
    }
    items = []
    for rank, item, result, memory in rows:
        exact = finite_score(getattr(result, "score", None))
        contributions = {}
        for name, field in zip(_SIGNALS, _SIGNAL_NAMES, strict=True):
            value = finite_score(getattr(result, f"{field}_score", None))
            if value is not None:
                contributions[name] = round(value * weights[name], 6)
        rendered = _line(memory)
        items.append({
            "id": _label(memory.get("id")),
            "rank": rank,
            "score": round(exact, 6) if exact is not None else None,
            "contributions": contributions,
            "tier": _label(memory.get("tier")),
            "source": _label(getattr(item, "source", None)),
            "source_session": _label(memory.get("session_id")),
            "created_at": _label(memory.get("created_at")),
            "expires_at": _label(getattr(item, "expires_at", None)),
            "excerpt_sha256": _digest(rendered) if rendered else None,
        })
    strategy = getattr(response, "strategy_used", None)
    if getattr(response, "relevance_source", None) == "lexical":
        strategy = {
            "metastore": "metastore_lexical",
            "metastore_fallback": "metastore_lexical_fallback",
        }.get(strategy, strategy)
    eligible = getattr(response, "eligible_candidates", None)
    elapsed = getattr(response, "retrieval_time_ms", None)
    return {
        "schema": SCHEMA,
        "mode": mode,
        "namespace": query.workspace_id,
        "query_sha256": _digest(query.text),
        "strategy": strategy if isinstance(strategy, str) and _STRATEGY.fullmatch(strategy) else "unavailable",
        "eligible_candidates": eligible if type(eligible) is int and len(items) <= eligible <= 200 else None,
        "retrieval_time_ms": elapsed if type(elapsed) is int and elapsed >= 0 else None,
        "limit": query.limit,
        "weights": weights,
        "items": items,
        "placement": None,
    }


def bind_recall(observation: dict | None, block: str, slot: str, *, prompt: str, system_prompt: str) -> dict | None:
    if observation is None or not block:
        return observation
    selected = system_prompt if slot == "system_prompt" else prompt
    start = selected.find(block)
    if start < 0 or selected.find(block, start + 1) >= 0:
        return None
    return {
        **observation,
        "placement": {"slot": slot, "start": start, "end": start + len(block), "sha256": _digest(block)},
    }


def validate_recorded_recall(record, *, query, prompt, system_prompt) -> None:
    """Verify the selection against the admitted user query and exact rendered block."""
    def require(condition):
        if not condition:
            raise ValueError("Invalid recorded memory recall")

    def matches(value, pattern):
        return isinstance(value, str) and pattern.fullmatch(value) is not None

    def nullable_count(value):
        return value is None or (type(value) is int and value >= 0)

    require(isinstance(record, dict) and record.keys() == {
        "schema", "mode", "namespace", "query_sha256", "strategy", "eligible_candidates",
        "retrieval_time_ms", "limit", "weights", "items", "placement",
    })
    require(record["schema"] == SCHEMA and record["mode"] == "automatic"
            and matches(record["namespace"], _NAMESPACE) and matches(record["strategy"], _STRATEGY)
            and isinstance(query, str) and record["query_sha256"] == _digest(query.strip())
            and type(record["limit"]) is int and 1 <= record["limit"] <= 100
            and nullable_count(record["eligible_candidates"]) and nullable_count(record["retrieval_time_ms"]))
    items, weights = record["items"], record["weights"]
    require(isinstance(items, list) and len(items) <= record["limit"]
            and isinstance(weights, dict) and weights.keys() == set(_SIGNALS)
            and all(_number(value) for value in weights.values()))
    digests = []
    rank = 0
    labels = ("id", "tier", "source", "source_session", "created_at", "expires_at")
    for item in items:
        require(isinstance(item, dict) and item.keys() == set(labels) | {
            "rank", "score", "contributions", "excerpt_sha256",
        })
        require(all(value is None or (isinstance(value, str) and 0 < len(value) <= 128 and value.isprintable())
                    for value in (item[field] for field in labels)))
        require(type(item["rank"]) is int and rank < item["rank"] <= record["limit"]
                and (item["score"] is None or _number(item["score"])))
        rank = item["rank"]
        contributions = item["contributions"]
        require(isinstance(contributions, dict) and contributions.keys() <= set(_SIGNALS)
                and all(_number(value) for value in contributions.values()))
        if item["excerpt_sha256"] is not None:
            require(matches(item["excerpt_sha256"], _DIGEST))
            digests.append(item["excerpt_sha256"])

    placement = record["placement"]
    if not digests:
        require(placement is None)
        return
    require(isinstance(placement, dict) and placement.keys() == {"slot", "start", "end", "sha256"}
            and placement["slot"] in ("prompt", "system_prompt"))
    selected = system_prompt if placement["slot"] == "system_prompt" else prompt
    start, end = placement["start"], placement["end"]
    require(isinstance(selected, str) and type(start) is int and type(end) is int and 0 <= start < end <= len(selected))
    block = selected[start:end]
    require(placement["sha256"] == _digest(block))
    lines = block.split("\n")
    require(tuple(lines[:len(_HEADER)]) == _HEADER and lines[-1:] == [_FOOTER])
    entries = lines[len(_HEADER):-1]
    require(len(entries) == len(digests) and all(
        line.startswith("- ") and _digest(line[2:]) == digest for line, digest in zip(entries, digests, strict=True)
    ))
