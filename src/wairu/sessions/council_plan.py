"""Bring a closed council decision into the ordinary session plan review."""

import json
import re

from wairu.sessions.council_history import latest_council_decision_in
from wairu.sessions.council_memo import closed_council_row_in
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.session_plans import publish_council_plan_in, read_plan_in

_ID = re.compile(r"[a-f0-9]{32}")
_SESSION = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")


def _excerpt(value: str, size: int) -> str:
    text = " ".join("".join(char if char.isprintable() else " " for char in value).split())
    raw = text.encode()
    return text if len(raw) <= size else raw[:size - 3].decode(errors="ignore") + "…"


def _draft(memo: dict, source: dict) -> str:
    lines = [
        "# Council decision plan", "", "## Decision", "",
        _excerpt(memo["question"], 1400), "",
        "Selected option · " + _excerpt(source["option"], 420),
        "Council recommendation · " + _excerpt(source["recommendation"] or "unresolved", 420),
        f"Council {source['id']} · memo #{source['memo_seq']} · final seal #{source['seal_seq']}",
    ]
    if packet := memo.get("source_packet_sha256"):
        lines.append(f"Source packet · {packet}")
    lines.extend((
        "", "## Implementation scope", "",
        "Confirm the affected files and assumptions against the current workspace. Implement the selected "
        "option within the approved scope and run the applicable checks below.",
        "", "## Recorded votes and objections", "",
    ))
    checks = []
    seats = memo["seats"]
    visible = seats if len(seats) <= 12 else sorted(
        seats, key=lambda row: (row.get("ballot") or {}).get("choice") == source["option"],
    )[:12]
    for row in visible:
        seat = _excerpt(row["seat"], 64)
        ballot = row.get("ballot")
        if not ballot:
            lines.append(f"- {seat} · {_excerpt(row['status'], 64)}")
            continue
        stance = _excerpt(ballot["choice"] or "abstained", 100)
        lines.extend((
            f"- {seat} · {stance} · {_excerpt(ballot['rationale'], 120)}",
            "  Objection · " + _excerpt(ballot["strongest_objection"], 190),
        ))
        if citations := row.get("source_citations"):
            lines.append(f"  {len(citations)} citations in the sealed memo")
        checks.append(f"- {seat} · {_excerpt(ballot['verification'], 180)}")
    if len(visible) < len(seats):
        lines.append(f"{len(seats) - len(visible)} additional seats are listed in the sealed memo.")
    seen = set()
    dissent = []
    for number, earlier in reversed(list(enumerate(memo.get("rounds", [])[:-1], 1))):
        for row in earlier["seats"]:
            ballot = row.get("ballot")
            if not ballot or ballot["choice"] == source["option"]:
                continue
            identity = (row["seat"], ballot["choice"], ballot["strongest_objection"])
            if identity not in seen:
                seen.add(identity)
                dissent.append(
                    f"- Round {number} · {_excerpt(row['seat'], 64)} · {_excerpt(ballot['choice'] or 'abstained', 100)}"
                    f" · {_excerpt(ballot['strongest_objection'], 190)}"
                )
    if dissent:
        lines.extend(("", "## Earlier disagreements", "", *dissent[:6]))
        if len(dissent) > 6:
            lines.append(f"{len(dissent) - 6} additional objections are listed in the sealed memo.")
    lines.extend(("", "## Proposed verification", "", *(checks or ["No seat supplied a verification check."])))
    lines.extend(("", f"Full ballots, citations and earlier rounds · wairu council show {source['id']}", ""))
    return "\n".join(lines)


def _sealed_memo(db, workspace, council_id):
    row = closed_council_row_in(db, workspace, council_id)
    if row is None:
        raise ValueError("A plan requires a closed council memo from this workspace")
    seal = db.execute("""
        SELECT seq,body FROM events WHERE stream=? AND seq<? AND kind='round.sealed' ORDER BY seq DESC LIMIT 1
    """, (council_id, row["seq"])).fetchone()
    if seal is None:
        raise ValueError("The council has no sealed round")
    return row, seal


def council_plan(journal, workspace, session, council_id, *, option=None, at=None, plan_at=None, memo_sha256=None):
    """Preview or publish one revision from a verified local memo in the same transaction."""
    latest = council_id == "latest"
    if (not isinstance(council_id, str) or (not latest and not _ID.fullmatch(council_id))
            or not isinstance(session, str) or not _SESSION.fullmatch(session)):
        raise ValueError("Supply a recorded council ID and destination session")
    if latest and at is not None:
        raise ValueError("Stage the plan using the exact council ID printed by the preview.")
    if at is None and plan_at is not None:
        raise ValueError("--plan-at is used when publishing with --at")
    with journal.transaction(write=at is not None) as db:
        if at is None:
            db.execute("BEGIN")
        if latest:
            council_id = latest_council_decision_in(db, workspace, session)
            if council_id is None:
                raise ValueError("No closed council decision belongs to this conversation.")
        row, seal = _sealed_memo(db, workspace, council_id)
        if at is not None and at != row["seq"]:
            raise JournalConflict("Council memo changed. Preview the current council plan.")
        memo = json.loads(row["body"])
        digest = contract_digest(memo)
        if memo_sha256 is not None and memo_sha256 != digest:
            raise JournalConflict("Council memo changed. Reopen it before staging the plan.")
        if memo.get("council_id") != council_id or memo.get("status") not in ("advisory", "unresolved"):
            raise ValueError("The closed council memo has no verified decision")
        recommended = memo["recommendation"]
        selected = recommended if option is None else option
        if selected is None:
            raise ValueError("The council is unresolved. Choose an option explicitly with --option.")
        if selected not in memo["options"]:
            raise ValueError("Choose an option from the sealed council brief")
        source = {
            "id": council_id, "memo_seq": row["seq"], "memo_sha256": digest,
            "seal_seq": seal["seq"], "seal_sha256": contract_digest(json.loads(seal["body"])),
            "option": selected, "recommendation": recommended, "status": memo["status"],
        }
        view = read_plan_in(db, workspace, session)
        markdown = _draft(memo, source)
        if at is None:
            return {
                "state": "preview", "session": session, "plan_at": view["at"], "plan_state": view["state"],
                "plan_revision": view.get("revision"), "council": source, "markdown": markdown,
            }
        return publish_council_plan_in(journal, db, workspace, session, view, markdown=markdown, source=source, plan_at=plan_at)
