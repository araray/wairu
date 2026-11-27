"""Search saved swarm reports and address each hit by its original receipt."""

import re
import shlex
from dataclasses import dataclass
from uuid import UUID

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.swarm_view import (
    WorkerResultRef, clip_swarm_text, worker_result_page_number, worker_result_text,
)

FINDING_PAGE_SIZE = 12


@dataclass(frozen=True)
class SwarmFinding:
    ref: WorkerResultRef
    page: int
    excerpt: str

    @property
    def label(self):
        ref = self.ref
        return f"{ref.batch[:8]} · worker {ref.ordinal} · g{ref.generation} · #{ref.receipt} · {self.excerpt}"


@dataclass(frozen=True)
class SwarmFindings:
    query: str
    batch: str | None
    hits: tuple[SwarmFinding, ...]
    next_before: int | None


def parse_swarm_find(arguments):
    terms = shlex.split(arguments)
    fields, words = {}, []
    options = {"--batch": "batch", "--before": "before"}
    while terms:
        word = terms.pop(0)
        if word == "--":
            words.extend(terms)
            break
        if not word.startswith("--"):
            words.append(word)
            continue
        option = options.get(word)
        if option is None or option in fields or not terms:
            raise ValueError("Use /swarm find QUERY [--batch BATCH] [--before CURSOR].")
        value = terms.pop(0)
        fields[option] = int(value) if option == "before" and value.isascii() and value.isdecimal() and len(value) < 20 else value
    return " ".join(words), fields


def search_swarm_findings(journal, workspace, query, *, batch=None, before=None):
    """List the latest matching completed findings, including superseded generations."""
    query = query.strip()
    if (not query or len(query) > 256 or any(ord(char) < 32 for char in query)
            or clip_swarm_text(query, 1024) != query):
        raise ValueError("Enter one search phrase of up to 256 characters.")
    if before is not None and (type(before) is not int or not 1 <= before < 2**63):
        raise ValueError("Use a positive receipt cursor after --before.")
    if batch is not None:
        try:
            batch = UUID(batch).hex
        except ValueError:
            raise ValueError("Enter a complete swarm batch ID after --batch.") from None
    match_text = re.compile(re.escape(query), re.IGNORECASE).search
    hits = []
    cursor = None
    try:
        with journal.transaction() as db:
            rows = db.execute("""
                SELECT e.rowid AS position, e.stream AS batch, e.seq AS receipt,
                       json_extract(e.body,'$.ordinal') AS ordinal,
                       coalesce(json_extract(e.body,'$.generation'), (
                           SELECT json_extract(retry.body,'$.generation')
                           FROM events retry JOIN json_each(retry.body,'$.ordinals') selected
                           WHERE retry.stream=e.stream AND retry.seq<e.seq AND retry.kind='batch.resumed'
                               AND selected.value=json_extract(e.body,'$.ordinal')
                           ORDER BY retry.seq DESC LIMIT 1
                       ), 1) AS generation,
                       json_extract(e.body,'$.result.summary') AS summary
                FROM events e JOIN streams s ON s.id=e.stream
                JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='batch.opened'
                WHERE s.workspace=? AND s.category='swarm' AND e.kind='member.result'
                    AND (? IS NULL OR s.id=?) AND (? IS NULL OR e.rowid < ?)
                    AND json_type(e.body,'$.result.ok')='true'
                    AND coalesce(json_extract(e.body,'$.result.cancelled'),0)=0
                    AND json_type(e.body,'$.result.summary')='text'
                ORDER BY e.rowid DESC
            """, (workspace, batch, batch, before, before))
            for row in rows:
                ordinal, generation = row["ordinal"], row["generation"]
                if type(ordinal) is not int or not 1 <= ordinal <= 128 or type(generation) is not int or generation < 1:
                    continue
                text = worker_result_text({"summary": row["summary"]})
                match = match_text(text)
                if match is None:
                    continue
                if len(hits) == FINDING_PAGE_SIZE:
                    break
                start = max(0, match.start() - 12)
                excerpt = ("… " if start else "") + " ".join(text[start:match.end() + 72].split())
                ref = WorkerResultRef(row["batch"], ordinal, generation, row["receipt"])
                hits.append(SwarmFinding(ref, worker_result_page_number(match.start()), clip_swarm_text(excerpt, 240)))
                cursor = row["position"]
            else:
                cursor = None
    except (FileNotFoundError, UninitializedJournal):
        pass
    return SwarmFindings(query, batch, tuple(hits), cursor)


def format_swarm_findings(result, *, prefix="/swarm"):
    if not result.hits:
        return "No saved swarm findings match this phrase."
    lines = []
    for hit in result.hits:
        lines.extend((hit.label, f"  {hit.ref.command(hit.page, prefix)}"))
    if result.next_before:
        scope = f" --batch {result.batch}" if result.batch else ""
        lines.append(f"Older matches · {prefix} find{scope} --before {result.next_before} -- {shlex.quote(result.query)}")
    return "\n".join(lines)
