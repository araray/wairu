"""Bounded wire outcomes for ordinary recorded turns."""

from __future__ import annotations

from wairu.sessions.trace_http import END_STATES, MAX_EXCHANGES

_STATES = {"observed", "exchange_unobserved", "unsupported"}
_ENDS = {*END_STATES, "unconfirmed"}


def summarize_wire(evidence, capability):
    if evidence is None:
        status = {"enabled": "exchange_unobserved", "unsupported": "unsupported"}.get(capability)
        return {"state": status, "exchanges": [], "missing": 0, "limited": False} if status else None
    rows = []
    for number, exchange in evidence["exchanges"].items():
        request = exchange.get("request", {})
        headers = exchange.get("headers", {})
        end = exchange.get("end", {})
        row = {"exchange": number, "outcome": end.get("outcome", "unconfirmed")}
        if "status_code" in headers:
            row["status_code"] = headers["status_code"]
        if "elapsed_ns" in request and "elapsed_ns" in end:
            row["duration_ns"] = end["elapsed_ns"] - request["elapsed_ns"]
        rows.append(row)
    return {"state": "observed", "exchanges": rows, "missing": evidence["missing_observations"],
            "limited": evidence["exchange_limit"]}


def valid_wire(result):
    if not (
        isinstance(result, dict) and result.keys() == {"state", "exchanges", "missing", "limited"}
        and isinstance(result["state"], str) and result["state"] in _STATES
        and isinstance(rows := result["exchanges"], list) and len(rows) <= MAX_EXCHANGES
        and type(result["missing"]) is int and 0 <= result["missing"] < 2**63
        and type(result["limited"]) is bool
    ):
        return False
    if result["state"] != "observed":
        return not rows and result["missing"] == 0 and not result["limited"]
    previous = 0
    for row in rows:
        if not (
            isinstance(row, dict) and {"exchange", "outcome"} <= row.keys() <=
            {"exchange", "outcome", "status_code", "duration_ns"}
            and type(row["exchange"]) is int and previous < row["exchange"] <= MAX_EXCHANGES
            and isinstance(row["outcome"], str) and row["outcome"] in _ENDS
            and ("status_code" not in row or (type(row["status_code"]) is int and 100 <= row["status_code"] <= 599))
            and ("duration_ns" not in row or (
                type(row["duration_ns"]) is int and 0 <= row["duration_ns"] < 2**63 and row["outcome"] != "unconfirmed"
            ))
        ):
            return False
        previous = row["exchange"]
    return bool(rows or result["missing"] or result["limited"])


def format_wire(result):
    if result["state"] == "unsupported":
        return "HTTP exchanges unavailable for this adapter"
    if result["state"] == "exchange_unobserved":
        return "No HTTP exchange observed"
    labels = []
    for row in result["exchanges"]:
        status = f"HTTP {row['status_code']}" if "status_code" in row else "no response headers"
        duration = f" ({row['duration_ns'] / 1_000_000_000:.2f}s)" if "duration_ns" in row else ""
        labels.append(f"#{row['exchange']} {status} · {row['outcome']}{duration}")
    if result["missing"]:
        labels.append(f"{result['missing']} missing observations")
    if result["limited"]:
        labels.append("exchange limit reached")
    return "Wire " + " / ".join(labels)
