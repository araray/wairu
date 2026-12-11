"""Metadata-only accounting lookups grouped by their original model request."""

from collections import Counter, deque

ACCOUNTING_LOOKUP = "accounting.lookup"
ACCOUNTING_PENDING = "attempt.accounting_pending"
LOOKUP_FIELDS = ("source", "outcome", "lookup_ns", "status_code")
_OUTCOMES = {"received", "refused", "unavailable", "timed_out", "interrupted"}
_MAX_NS = 2**63 - 1


def lookup_fields(row):
    source, outcome, duration, status = (row.get(key) for key in LOOKUP_FIELDS)
    if (
        source not in ("dispatch", "recovery")
        or not isinstance(outcome, str) or outcome not in _OUTCOMES
        or type(duration) is not int or not 0 <= duration <= _MAX_NS
        or (outcome == "received" and (type(status) is not int or status != 200))
        or (outcome == "refused" and (type(status) is not int or status == 200 or not 100 <= status <= 599))
        or (outcome not in ("received", "refused") and status is not None)
    ):
        raise ValueError("Invalid accounting lookup observation")
    return {key: row[key] for key in LOOKUP_FIELDS if row.get(key) is not None}


def accounting_link(row):
    step, at = row.get("step"), row.get("journal_seq")
    if type(step) is not int or not 0 <= step <= _MAX_NS or type(at) is not int or not 1 <= at <= _MAX_NS:
        raise ValueError("Invalid accounting lookup request link")
    return {"step": step, "journal_seq": at}


class AccountingProjection:
    def __init__(self):
        self._requests = {}

    def accept(self, row, *, portable=False):
        fields = lookup_fields(row)
        if portable:
            key = row.get("accounting_attempt")
            if type(key) is not int or not 1 <= key <= len(self._requests) + 1:
                raise ValueError("Invalid anonymous accounting request")
            link = {"accounting_attempt": key}
        else:
            link = accounting_link(row)
            key = link["journal_seq"]
        request = self._requests.setdefault(key, {
            **link, "lookups": 0, "lookup_ns": 0, "http_status": Counter(), "sources": Counter(),
            "recent": deque(maxlen=12),
        })
        if not portable and request["step"] != link["step"]:
            raise ValueError("Inconsistent accounting lookup request link")
        request["lookups"] += 1
        request["lookup_ns"] += fields["lookup_ns"]
        request["sources"][fields["source"]] += 1
        if status := fields.get("status_code"):
            request["http_status"][str(status)] += 1
        request["recent"].append(fields)

    def snapshot(self):
        return [
            {**row, "recent": [lookup.copy() for lookup in row["recent"]], "http_status": dict(row["http_status"]),
             "sources": dict(row["sources"])}
            for row in self._requests.values()
        ]


def format_accounting_lookup(row):
    status = f"HTTP {row['status_code']}" if "status_code" in row else row["outcome"].replace("_", " ")
    return f"{row['source'].title()} · {status} · {row['lookup_ns'] / 1_000_000:.1f} ms"


def format_accounting_handoffs(count):
    return f"Saved replies handed off for accounting · {count}"


def format_accounting(rows):
    lines = ["OpenRouter accounting"]
    for row in rows:
        if "journal_seq" in row:
            label = f"Model step {row['step'] + 1} · original journal request #{row['journal_seq']}"
        else:
            label = f"Accounting request {row['accounting_attempt']}"
        lines.append(f"{label} · {row['lookups']} lookups · {row['lookup_ns'] / 1_000_000:.1f} ms in lookups")
        if row["http_status"].get("404"):
            lines.append(f"  {row['http_status']['404']} generation records unavailable (HTTP 404)")
        if row["http_status"].get("429"):
            lines.append(f"  {row['http_status']['429']} lookups rate limited (HTTP 429)")
        lines.extend(f"  {format_accounting_lookup(lookup)}" for lookup in row["recent"])
        if len(row["recent"]) < row["lookups"]:
            lines.append(f"  Showing the latest {len(row['recent'])} lookups")
    return "\n".join(lines)
