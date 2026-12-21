"""Find and admit the children of a bounded headless repair series."""

from uuid import UUID

from wairu.sessions.headless_repair import valid_repair_source
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.tool_inventory_receipts import _event_body


def valid_repair_series(value: object) -> bool:
    if not isinstance(value, dict) or value.keys() != {"root", "limit", "attempt", "policy"}:
        return False
    root, limit, attempt, policy = value["root"], value["limit"], value["attempt"], value["policy"]
    if (not isinstance(root, str) or len(root) != 32 or type(limit) is not int or type(attempt) is not int
            or not 1 <= attempt <= limit < 2**31 or limit == 1
            or not isinstance(policy, str) or len(policy) != 64 or any(c not in "0123456789abcdef" for c in policy)):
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


def require_repair_series_in(db, workspace: str, series: dict, source: dict) -> None:
    if not valid_repair_series(series):
        raise ValueError("Invalid repair series settings.")
    children = repair_series_in(db, workspace, series["root"])
    if children:
        latest = children[-1]
        expected = {**latest["series"], "attempt": latest["series"]["attempt"] + 1}
        if not latest["closed"] or series != expected or source["turn_id"] != latest["turn_id"]:
            raise ValueError("The repair series already advanced. Rerun the series command to continue it.")
    elif series["attempt"] != 1 or source["turn_id"] != series["root"]:
        raise ValueError("The first repair in a series must use its root verifier failure.")
