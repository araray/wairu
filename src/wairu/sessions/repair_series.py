"""Find and admit the children of a bounded headless repair series."""

from uuid import UUID

from wairu.sessions.headless_repair import valid_repair_source
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.tool_inventory_receipts import _event_body


def valid_auto_repair(value: object) -> bool:
    return (isinstance(value, dict) and value.keys() == {"limit", "policy"}
            and type(value["limit"]) is int and 1 <= value["limit"] < 2**31
            and isinstance(value["policy"], str) and len(value["policy"]) == 64
            and all(c in "0123456789abcdef" for c in value["policy"]))


def valid_repair_series(value: object) -> bool:
    if not isinstance(value, dict) or value.keys() != {"root", "limit", "attempt", "policy"}:
        return False
    root, limit, attempt, policy = value["root"], value["limit"], value["attempt"], value["policy"]
    if (not isinstance(root, str) or len(root) != 32 or not valid_auto_repair({"limit": limit, "policy": policy})
            or type(attempt) is not int or not 1 <= attempt <= limit):
        return False
    try:
        return UUID(root).hex == root
    except ValueError:
        return False


def repair_series_in(db, workspace: str, root: str) -> list[dict]:
    rows = db.execute(
        """SELECT s.id, s.tail, e.kind, e.body, e.digest, tail.kind AS last_kind
           FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='turn.opened'
           JOIN events tail ON tail.stream=s.id AND tail.seq=s.tail
           WHERE s.workspace=? AND s.category='coding' AND s.parent=''
             AND json_extract(e.body,'$.headless_repair_series.root')=?
           ORDER BY json_extract(e.body,'$.headless_repair_series.attempt')""",
        (workspace, root),
    )
    children = []
    previous = root
    for ordinal, row in enumerate(rows, 1):
        opening = _event_body(row, label="repair series opening")
        series, source = opening.get("headless_repair_series"), opening.get("headless_repair_source")
        if (not valid_repair_series(series) or series["attempt"] != ordinal or row["id"] == root
                or not valid_repair_source(source) or source["turn_id"] != previous
                or (children and series != {**children[-1]["series"], "attempt": ordinal})):
            raise ValueError("The recorded repair series has inconsistent ancestry or limits.")
        children.append({"turn_id": row["id"], "source": source, "series": series, "tail": row["tail"],
                         "closed": row["last_kind"] == "turn.closed"})
        previous = row["id"]
    return children


def read_repair_series(journal, workspace: str, root: str) -> list[dict]:
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return repair_series_in(db, workspace, root)
    except (FileNotFoundError, UninitializedJournal):
        return []


def repair_followup_in(db, workspace: str, source: dict) -> dict | None:
    """Follow a verified failed verifier to the latest child of its saved series."""
    children = repair_series_in(db, workspace, source["turn_id"])
    if not children:
        return None
    if children[0]["source"] != source:
        raise ValueError("The repair series does not start at the reviewed verifier.")
    latest = children[-1]
    if UUID(latest["turn_id"]).hex != latest["turn_id"]:
        raise ValueError("The latest repair has an invalid turn ID.")
    record = db.execute(
        "SELECT kind, body, digest FROM events WHERE stream=? AND seq=?",
        (latest["turn_id"], latest["tail"]),
    ).fetchone()
    if record is None:
        raise ValueError("The latest repair receipt is unavailable.")
    body = _event_body(record, label="latest repair")
    if not isinstance(body, dict):
        raise ValueError("The latest repair receipt is invalid.")
    state = {"turn.closed": "closed", "turn.cancelled": "cancelled", "turn.archived": "archived"}.get(
        record["kind"], "open",
    )
    result = {"turn_id": latest["turn_id"], "through_seq": latest["tail"], "state": state,
              "attempt": latest["series"]["attempt"], "limit": latest["series"]["limit"]}
    if state == "closed" and isinstance(check := body.get("required_check"), dict):
        if check.get("status") in ("passed", "failed", "timed_out", "unconfirmed", "inconsistent", "denied",
                                  "missing", "superseded"):
            result["required_check"] = check["status"]
    if state == "closed" and isinstance(edits := body.get("required_edits"), dict) and edits.get("status") == "missing":
        result["required_edits"] = "missing"
    return result


def auto_repair_in(db, workspace: str, root: str) -> dict | None:
    row = db.execute(
        """SELECT e.kind, e.body, e.digest FROM streams s JOIN events e ON e.stream=s.id
           WHERE s.workspace=? AND s.id=? AND s.category='coding' AND s.parent=''
             AND e.seq=1 AND e.kind='turn.opened' AND json_type(e.body,'$.headless_auto_repair') IS NOT NULL""",
        (workspace, root),
    ).fetchone()
    if row is None:
        return None
    admission = _event_body(row, label="automatic repair opening").get("headless_auto_repair")
    if not valid_auto_repair(admission):
        raise ValueError("Invalid recorded automatic repair settings.")
    return admission


def read_auto_repair(journal, workspace: str, root: str) -> dict | None:
    try:
        with journal.transaction() as db:
            return auto_repair_in(db, workspace, UUID(root).hex)
    except (FileNotFoundError, UninitializedJournal):
        return None


def require_repair_series_in(db, workspace: str, series: dict, source: dict) -> None:
    if not valid_repair_series(series):
        raise ValueError("Invalid repair series settings.")
    admission = auto_repair_in(db, workspace, series["root"])
    if admission is not None and admission != {key: series[key] for key in ("limit", "policy")}:
        raise ValueError("The repair series differs from the automatic repair settings saved at the root.")
    children = repair_series_in(db, workspace, series["root"])
    if children:
        latest = children[-1]
        expected = {**latest["series"], "attempt": latest["series"]["attempt"] + 1}
        if not latest["closed"] or series != expected or source["turn_id"] != latest["turn_id"]:
            raise ValueError("The repair series already advanced. Rerun the series command to continue it.")
    elif series["attempt"] != 1 or source["turn_id"] != series["root"]:
        raise ValueError("The first repair in a series must use its root verifier failure.")
