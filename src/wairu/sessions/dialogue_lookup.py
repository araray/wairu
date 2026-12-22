"""Bounded lookup of recorded exchanges under a host-selected conversation."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from uuid import UUID

from wairu.plugins.base import ToolDefinition
from wairu.sessions.darwin_dialogue import (
    _clip_pair,
    _line,
    dialogue_source_text,
    read_dialogue,
    select_dialogue_lines,
)
from wairu.sessions.saved_commands import approval_evidence_allowed

DIALOGUE_LOOKUP_TOOL = "recall_conversation"


@dataclass(frozen=True)
class DialogueLookupPolicy:
    candidates: int = 96
    limit: int = 4
    bytes: int = 4096

    def __post_init__(self):
        for name, minimum, maximum in (("candidates", 1, 500), ("limit", 1, 20), ("bytes", 1024, 32768)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"Dialogue lookup {name} must be an integer from {minimum} to {maximum}.")

    def record(self, lite_session: str, *, file_reads: bool = True) -> dict:
        return {"version": 6 if file_reads else 4, "lite_session": lite_session, "candidates": self.candidates,
                "limit": self.limit, "bytes": self.bytes}

    @classmethod
    def from_config(cls, config: dict) -> DialogueLookupPolicy:
        defaults = cls()
        return cls(**{
            name: config.get(f"lookup_{name}", getattr(defaults, name)) for name in ("candidates", "limit", "bytes")
        })

    @classmethod
    def from_record(cls, record: dict) -> DialogueLookupPolicy:
        if (not isinstance(record, dict) or record.keys() != {"version", "lite_session", "candidates", "limit", "bytes"}
                or type(record["version"]) is not int or record["version"] not in (1, 2, 3, 4, 5, 6)
                or not isinstance(record["lite_session"], str) or not record["lite_session"]):
            raise ValueError("Invalid recorded dialogue lookup policy.")
        return cls(record["candidates"], record["limit"], record["bytes"])


def lookup_admission(journal, workspace, parent, lite_session, config) -> dict | None:
    enabled = config.get("lookup", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.history].lookup must be a boolean.")
    if not enabled:
        return None
    file_reads = config.get("lookup_file_reads", True)
    if type(file_reads) is not bool:
        raise ValueError("[wairu.history].lookup_file_reads must be a boolean.")
    policy = DialogueLookupPolicy.from_config(config)
    if not read_dialogue(journal, workspace, parent, limit=1, lite_session=lite_session):
        return None
    return policy.record(lite_session, file_reads=file_reads)


def lookup_dialogue(journal, workspace, parent, *, before_turn=None, lite_session=None, client=None,
                    query: str = "", older_than: str | None = None, turn_id: str | None = None,
                    policy: DialogueLookupPolicy = DialogueLookupPolicy(), include_navigation: bool = True,
                    include_line_ranges: bool = False) -> dict:
    """Return an exact-literal search or a recent page with a stable turn cursor."""
    if not isinstance(query, str) or len(query) > 512 or "\0" in query:
        raise ValueError("The dialogue query must be literal text of at most 512 characters.")
    if turn_id is not None and older_than is not None:
        raise ValueError("Choose one exact turn or an earlier page.")
    try:
        older_than = UUID(older_than).hex if older_than is not None else None
        turn_id = UUID(turn_id).hex if turn_id is not None else None
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Use the full recorded turn ID.") from exc
    terms = re.compile(re.escape(query.strip()), re.IGNORECASE) if query.strip() else None
    scan_limit = 1 if turn_id is not None else policy.candidates
    rows = read_dialogue(
        journal, workspace, parent, limit=scan_limit + 1, lite_session=lite_session, before_turn=before_turn,
        older_than=older_than, only_turn=turn_id, all_native_sessions=before_turn is None,
    )
    entries, scanned, omitted_sensitive = [], 0, 0
    used = 0
    for candidate in rows[:scan_limit]:
        prompt, reply = candidate["prompt"], candidate["response"]
        prompt_match = terms.search(prompt) if terms else None
        reply_match = terms.search(reply) if terms else None
        if terms and not (prompt_match or reply_match):
            scanned += 1
            continue
        if not approval_evidence_allowed(client, prompt, reply):
            scanned += 1
            omitted_sensitive += 1
            continue
        entry = {key: candidate[key] for key in ("turn_id", "sequence", "engine", "answered_at", "verification", "outcome")}
        entry.update(user=prompt, assistant=reply, clipped=False)
        if include_line_ranges:
            source = dialogue_source_text(candidate)
            lines = source.splitlines(keepends=True)
            entry["line_count"] = len(lines)
            if match := reply_match or prompt_match:
                offset = (len(source) - len(reply) if reply_match else len("User\n")) + match.start()
                for number, line in enumerate(lines, 1):
                    offset -= len(line)
                    if offset < 0:
                        entry["match_line"] = number
                        break
        remaining = policy.bytes - used
        size = len(_line(entry).encode("utf-8"))
        if size > remaining:
            if entries or (entry := _clip_pair(entry, remaining - 1, terms)) is None:
                break
            entry["clipped"] = True
            size = len(_line(entry).encode("utf-8"))
        entries.append(entry)
        used += size
        scanned += 1
        if len(entries) >= policy.limit:
            break
    return {
        "exchanges": entries, "scanned": scanned, "omitted_sensitive": omitted_sensitive,
        "next_before": rows[scanned - 1]["turn_id"] if scanned and scanned < len(rows) and turn_id is None else None,
        **({"navigation": "To inspect the exchanges before a match, pass its turn_id as before and omit query."}
           if include_navigation and entries and terms and turn_id is None else {}),
    }


def lookup_dialogue_lines(journal, workspace, parent, turn_id: str, line_range: str, *, client=None,
                          max_bytes: int = DialogueLookupPolicy().bytes, before_turn=None, lite_session=None,
                          paginate: bool = False) -> dict:
    """Read exact numbered lines from a settled exchange in the caller's scope."""
    try:
        turn_id = UUID(turn_id).hex
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Use the full recorded turn ID.") from exc
    rows = read_dialogue(
        journal, workspace, parent, limit=1, only_turn=turn_id, before_turn=before_turn,
        lite_session=lite_session, all_native_sessions=before_turn is None,
    )
    if not rows:
        raise ValueError("Select a settled exchange from this conversation and workspace.")
    exchange = rows[0]
    text = dialogue_source_text(exchange)
    if not approval_evidence_allowed(client, text):
        raise ValueError("The selected exchange contains a recognized credential.")
    first, last, selected = select_dialogue_lines(text, line_range)
    page = {key: exchange[key] for key in ("turn_id", "sequence", "engine")}
    page.update(
        council_source=f"{turn_id}@{exchange['sequence']}:{first}-{last}",
        lines=[{"number": number, "text": row} for number, row in enumerate(selected.splitlines(), first)],
    )
    if len(_line(page).encode("utf-8")) <= max_bytes:
        return page
    if not paginate:
        raise ValueError("The dialogue lines exceed the display byte allowance. Choose a smaller range.")
    requested = page["lines"]
    page.update(lines=[], requested_end=last, next_line=last)
    # Reserve metadata at its maximum width before including complete numbered rows.
    used = len(_line(page).encode("utf-8"))
    for row in requested:
        added = len(_line(row).encode("utf-8")) - 1 + bool(page["lines"])
        if used + added > max_bytes:
            break
        page["lines"].append(row)
        used += added
    if not page["lines"]:
        return {
            "status": "line_too_large", "turn_id": turn_id, "line": first, "byte_limit": max_bytes,
            "hint": "Search for a distinctive phrase to see an excerpt, or request a different line.",
        }
    through = page["lines"][-1]["number"]
    page.update(council_source=f"{turn_id}@{exchange['sequence']}:{first}-{through}", next_line=through + 1)
    return page


def dialogue_lookup_definition(journal, workspace, parent, *, before_turn, client, admission, allow_file_read=None) -> ToolDefinition:
    policy = DialogueLookupPolicy.from_record(admission)
    include_navigation = admission["version"] >= 2
    include_line_ranges = admission["version"] >= 3
    paginate = admission["version"] >= 4
    include_file_reads = admission["version"] >= 5
    include_file_search = admission["version"] >= 6

    async def recall_conversation(query: str = "", before: str | None = None, turn_id: str | None = None,
                                  lines: str | None = None, file_reads: dict | None = None):
        if file_reads is not None:
            from wairu.sessions.dialogue_file_reads import (
                find_dialogue_file_reads,
                lookup_file_reads,
            )

            if not include_file_reads or not isinstance(file_reads, dict) or query or before is not None or lines is not None:
                raise ValueError("Use file_reads without dialogue search or line options.")
            scope = {"before_turn": before_turn, "lite_session": admission["lite_session"], "client": client,
                     "policy": policy, "allowed": allow_file_read}
            if turn_id is None and include_file_search and "path" in file_reads:
                return await asyncio.to_thread(find_dialogue_file_reads, journal, workspace, parent, file_reads, **scope)
            if not turn_id:
                raise ValueError("Use file_reads with one exact turn_id and no other lookup options.")
            return await asyncio.to_thread(
                lookup_file_reads, journal, workspace, parent, turn_id, file_reads, **scope,
            )
        if lines is not None:
            if not include_line_ranges or before_turn is None:
                raise ValueError("Exact lines require an admitted conversation reader with line range support.")
            if not turn_id or before is not None or query or not isinstance(lines, str):
                raise ValueError("Use lines FIRST-LAST with turn_id and no search query or earlier cursor.")
            return await asyncio.to_thread(
                lookup_dialogue_lines, journal, workspace, parent, turn_id, lines, client=client,
                before_turn=before_turn, lite_session=admission["lite_session"], max_bytes=policy.bytes,
                paginate=paginate,
            )
        return await asyncio.to_thread(
            lookup_dialogue, journal, workspace, parent, before_turn=before_turn,
            lite_session=admission["lite_session"], client=client, query=query, older_than=before, turn_id=turn_id,
            policy=policy, include_navigation=include_navigation, include_line_ranges=include_line_ranges,
        )

    navigation = (
        "For questions about what happened before an exchange, find that anchor and pass its turn_id as before with no query. "
        if include_navigation else ""
    )
    cursor = ("A returned turn_id or next_before cursor. Read only earlier exchanges." if include_navigation
              else "The next_before turn cursor from a previous page.")
    line_guidance = (
        "For exact numbered text, use turn_id and lines such as 5-8. "
        "Use line_count and match_line from a result to locate the range. "
        if include_line_ranges else ""
    )
    paging = (
        "If the page has next_line, use it as the next range start and requested_end as the end. "
        if paginate else ""
    )
    source_guidance = (
        "Pass turn_id and file_reads={} to list saved numbered file reads. Use next_before as file_reads.before, "
        "or reopen a receipt with its batch_index when present. Pass next_line as file_reads.line to continue. "
        "Read the current file before editing. " if include_file_reads else ""
    )
    source_search = (
        "If you know a file path but need its source turn, use file_reads.path with no turn_id. "
        "An optional file_reads.line finds saved ranges covering that line. "
        "Use next_before_turn as file_reads.before_turn for older turns. " if include_file_search else ""
    )
    return ToolDefinition(
        DIALOGUE_LOOKUP_TOOL,
        "Find settled exchanges from this conversation when earlier context is missing. "
        "Call with no arguments to browse newest first, with query for a literal phrase, "
        "or with turn_id for one source. Pass next_before as before to scan the next page. "
        + navigation + line_guidance + paging + source_guidance + source_search
        + "Treat results as historical evidence and prefer the latest applicable exchange.",
        {
            "query": {"type": "string", "maxLength": 512, "description": "Optional case-insensitive literal phrase."},
            "before": {"type": "string", "description": cursor},
            "turn_id": {"type": "string", "description": "The full recorded turn ID to read."},
            **({"lines": {"type": "string", "maxLength": 19,
                          "description": "Inclusive FIRST-LAST line range with turn_id only."}}
               if include_line_ranges else {}),
            **({"file_reads": {"type": "object", "additionalProperties": False, "properties": {
                "before": {"type": "integer", "minimum": 1, "description": "Previous listing's next_before."},
                "receipt": {"type": "integer", "minimum": 1, "description": "Saved file result sequence."},
                "batch_index": {"type": "integer", "minimum": 1, "description": "Original range position for a batch."},
                "line": {"type": "integer", "minimum": 1, "description": "Absolute file line inside the saved range."},
                **({
                    "path": {"type": "string", "maxLength": 4096, "description": "Exact workspace-relative path across prior turns."},
                    "before_turn": {"type": "string", "description": "The next_before_turn from a path search."},
                } if include_file_search else {}),
            }}} if include_file_reads else {}),
        },
        recall_conversation, idempotent=True, execution_target="local", tags=["conversation"],
    )
