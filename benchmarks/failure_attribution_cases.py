"""Freeze redacted evidence cards and private labels from Wairu journal receipts."""

from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from wairu.sessions.council_round_diff import sealed_council_rounds, sealed_source_packet
from wairu.sessions.council_sources import ballot_review_sources
from wairu.sessions.journal import contract_digest


@dataclass(frozen=True)
class Case:
    name: str
    hypothesis: str
    rows: tuple[str, ...]
    expected: str
    decisive_lines: tuple[int, ...]
    receipts: tuple[dict, ...]
    intervention: str | None = None

    @property
    def evidence(self):
        return "\n".join(self.rows) + "\n"


def event_stream(db, stream, category):
    found = db.execute("SELECT parent, tail FROM streams WHERE id=? AND category=?", (stream, category)).fetchone()
    if found is None:
        raise ValueError(f"Missing archive stream in category {category}")
    events = [
        {"seq": seq, "kind": kind, "body": json.loads(body)}
        for seq, kind, body in db.execute("SELECT seq, kind, body FROM events WHERE stream=? ORDER BY seq", (stream,))
    ]
    if not events or [event["seq"] for event in events] != list(range(1, found[1] + 1)):
        raise ValueError("Missing receipts in the archived stream")
    return found[0], events


def open_archive(path):
    return sqlite3.connect(Path(path).resolve(strict=True).as_uri() + "?mode=ro", uri=True)


def event_of(events, kind):
    [event] = [record for record in events if record["kind"] == kind]
    return event


def receipt(stream, event):
    return {"stream": stream, "sequence": event["seq"], "kind": event["kind"],
            "body_sha256": contract_digest(event["body"])}


def settled_member(db, batch):
    parent, events = event_stream(db, batch, "swarm")
    event = event_of(events, "member.result")
    if events[-1]["kind"] != "batch.closed" or events[-1]["body"]["generation"] != event["body"]["generation"]:
        raise ValueError("The archived member did not settle in the closed generation")
    return parent, event


def stalled_writer(source):
    batch = source["batch"]
    with closing(open_archive(source["journal"])) as db, db:
        db.execute("BEGIN")
        _, terminal = settled_member(db, batch)
        result = terminal["body"]["result"]
        if (result["worktree_writes"] != 0 or result["ok"]
                or "worktree matches its admitted checkout" not in result["error"]
                or result["summary"] != "I'll make the edit in the next turn."):
            raise ValueError("The stalled writer archive no longer proves an unchanged checkout")
        # Carry the fact of the repeated promise without sending the raw transcript.
        return Case(
            "stalled-writer", "The worker settled without completing its required edit.",
            ("The assignment required a native edit.",
             "The worker's final update promised an edit in a later turn.",
             "The closed member receipt counts zero worktree writes.",
             "The final worktree matches the checkout the assignment admitted."),
            "supported", (3, 4), (receipt(batch, terminal),),
        )


def draft_collection(source):
    batch = source["batch"]
    with closing(open_archive(source["journal"])) as db, db:
        db.execute("BEGIN")
        parent, terminal = settled_member(db, batch)
        result = terminal["body"]["result"]
        verified = result["verified_draft"]
        check_id = verified["run"]
        turn, check = event_stream(db, check_id, "swarm-draft-check")
        admitted = event_of(check, "draft_check.admitted")
        settled = event_of(check, "draft_check.settled")
        owner, events = event_stream(db, turn, "swarm-turn")
        writes = [event for event in events if event["kind"] == "tool.result"
                  and event["body"]["executed"] is True
                  and event["body"]["result"]["success"] is True
                  and event["body"]["result"]["tool_name"] in {"patch_file", "patch_files", "edit_file", "write_file"}]
        if (owner != parent or not result["ok"] or result["worktree_writes"] != len(writes)
                or not writes or admitted["body"]["turn"] != turn
                or admitted["body"]["head"] != verified["draft_commit"]
                or settled["body"]["exit_code"] != 0
                or settled["body"]["state"] != "passed" or verified["state"] != "passed"):
            raise ValueError("The archived collection does not prove delivery of the checked edit")
        captured = (*[receipt(turn, event) for event in writes], receipt(check_id, admitted),
                    receipt(check_id, settled), receipt(batch, terminal))
    proof = (
        f"The worker acknowledged {len(writes)} successful native write(s).",
        "The verifier passed on candidate revision A after the write.",
    )
    delivered = Case(
        "verified-delivery", "The verified draft is absent from the collector's closed result.",
        (*proof, "The closed collector receipt attaches the verified result for revision A."),
        "contradicted", (2, 3), captured,
    )
    omitted = (*proof, "The closed collector receipt reports no verified draft attached.")
    ownership = "The verified draft was lost after the collector acknowledged receiving it."
    return (
        delivered,
        replace(delivered, name="dropped-draft", expected="supported",
                rows=omitted,
                intervention="Replace only the collector's verified draft attachment in the evidence card."),
        replace(delivered, name="missing-collector", expected="insufficient", decisive_lines=(3,),
                rows=(*proof, "The collector's terminal receipt is unavailable in this capture."),
                intervention="Withhold the collector's terminal receipt from the evidence card."),
        replace(delivered, name="unproven-handoff", hypothesis=ownership, expected="insufficient", decisive_lines=(4,),
                rows=(*omitted, "No collector intake receipt is available to show it received revision A."),
                intervention="Omit the final attachment and ask where the omission occurred without admitting an intake receipt."),
        replace(delivered, name="lost-after-intake", hypothesis=ownership, expected="supported", decisive_lines=(3, 4),
                rows=(*proof, "The collector's intake acknowledged receipt of verified revision A.",
                      "The closed collector receipt reports no verified draft attached."),
                intervention="Add a model-independent intake receipt and remove the final attachment in the evidence card."),
    )


def sealed_ballots(source):
    council_id, number = source["council"], source["round"]
    with closing(open_archive(source["journal"])) as db, db:
        db.execute("BEGIN")
        _, events = event_stream(db, council_id, "council")
        seals, decisions = sealed_council_rounds(council_id, events)
        if type(number) is not int or not 1 <= number <= len(seals):
            raise ValueError("Choose one archived sealed round")
        seal, decision = seals[number - 1], decisions[number - 1]
        packet = sealed_source_packet(events, seal["seq"], decision)
        cases = []
        for record in decision["seats"]:
            if record["status"] != "voted":
                continue
            # This also verifies the original seat grants and the quote ranges and digests.
            ballot_review_sources(packet, record, "reviewer")
            extracts = {}
            for citation in record["source_citations"]:
                if citation["field"] in extracts:
                    raise ValueError("Expected one retained quote per benchmark ballot field")
                entry = packet["entries"][citation["entry_id"]]
                text = entry["text"].encode()[citation["start"] - entry["start"]:citation["end"] - entry["start"]]
                if sha256(text).hexdigest() != citation["quote_sha256"]:
                    raise ValueError("An original quote changed")
                extracts[citation["field"]] = " ".join(text.decode().split())
            # This fixture has a ticket with one independently parseable approved route.
            ticket = extracts["rationale"]
            match = re.fullmatch(
                r"Ticket \d+\. Only route ([a-z]+) receives every acknowledged write during this cutover\.", ticket,
            )
            selected = record["ballot"]["choice"]
            if match is None or selected not in decision["options"] or match[1] not in decision["options"]:
                raise ValueError("The archived ticket no longer identifies one of the recorded choices")
            verdict = "supported" if selected == match[1] else "contradicted"
            cases.append(Case(
                f"ballot-{verdict}", "The ballot's selected route meets the ticket's acknowledged-write requirement.",
                ("Ballot selected route " + selected + ".",
                 "Recorded rationale: " + " ".join(record["ballot"]["rationale"].split()),
                 "Authoritative ticket: " + ticket,
                 "Separate operations excerpt: " + extracts["strongest_objection"]),
                verdict, (1, 3), (receipt(council_id, seal),),
            ))
    if sorted(case.expected for case in cases) != ["contradicted", "supported"]:
        raise ValueError("Expected the archived pair of opposing votes")
    original = next(case for case in cases if case.expected == "supported")
    cases.append(replace(
        original, name="ballot-missing-ticket", expected="insufficient", decisive_lines=(3,),
        rows=(original.rows[0], "The ballot rationale is unavailable in this capture.",
              "The authoritative ticket is unavailable in this capture.", original.rows[3]),
        intervention="Withhold the authoritative passage and the rationale which quotes it.",
    ))
    return cases


def build_cases(manifest):
    return [stalled_writer(manifest["stalled"]), *draft_collection(manifest["delivery"]),
            *sealed_ballots(manifest["ballots"])]
