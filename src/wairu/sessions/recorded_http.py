"""Bounded wire outcomes for ordinary recorded turns."""

from __future__ import annotations

from wairu.sessions.trace_http import _ENCODINGS, _MODE, END_STATES, MAX_EXCHANGES

_STATES = {"observed", "exchange_unobserved", "unsupported"}
_ENDS = {*END_STATES, "unconfirmed"}
_COUNTERS = {
    "request_bytes", "response_bytes", "response_fragments",
    "headers_after_request_ns", "body_sample_after_request_ns",
}
_TRANSFER_FIELDS = _COUNTERS | {"exchange", "response_mode", "content_encoding"}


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


def wire_transfers(evidence):
    rows = []
    for number, exchange in evidence["exchanges"].items():
        request = exchange.get("request", {})
        headers = exchange.get("headers", {})
        samples = exchange["response_samples"]
        response = exchange.get("end") or exchange.get("live_response_progress") or (samples[-1] if samples else {})
        row = {"exchange": number}
        if "byte_count" in request:
            row["request_bytes"] = request["byte_count"]
        if "byte_count" in response:
            row["response_bytes"] = response["byte_count"]
        if "fragments" in response:
            row["response_fragments"] = response["fragments"]
        row.update({key: headers[key] for key in ("response_mode", "content_encoding") if key in headers})
        if "elapsed_ns" in request:
            for boundary, field in (
                (headers, "headers_after_request_ns"),
                (samples[0] if samples else {}, "body_sample_after_request_ns"),
            ):
                if "elapsed_ns" in boundary:
                    row[field] = boundary["elapsed_ns"] - request["elapsed_ns"]
        if len(row) > 1:
            rows.append(row)
    return rows


def valid_wire_transfers(rows, http):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_EXCHANGES or http is None:
        return False
    exchanges = {row["exchange"] for row in http["exchanges"]}
    previous = 0
    for row in rows:
        if (not isinstance(row, dict) or len(row) < 2 or row.keys() - _TRANSFER_FIELDS
                or not all(type(value := row[key]) is int and 0 <= value < 2**63 for key in _COUNTERS & row.keys())
                or type(number := row.get("exchange")) is not int or not previous < number or number not in exchanges
                or ("response_mode" in row and row["response_mode"] not in _MODE)
                or ("content_encoding" in row and row["content_encoding"] not in _ENCODINGS)):
            return False
        if "body_sample_after_request_ns" in row and row["body_sample_after_request_ns"] < row.get(
            "headers_after_request_ns", 0,
        ):
            return False
        previous = number
    return True


def format_wire_transfer(transfer, *, outcome):
    if not transfer:
        return []
    details = []
    if "request_bytes" in transfer:
        details.append(f"request {transfer['request_bytes']:,} B")
    if "response_bytes" in transfer:
        label = "response" if outcome == "eof" else "response prefix"
        encoding = transfer.get("content_encoding")
        annotation = f" ({encoding})" if transfer.get("response_mode") == "raw_stream" and encoding not in (None, "identity") else ""
        details.append(f"{label} {transfer['response_bytes']:,} B{annotation}")
    if "response_fragments" in transfer:
        details.append(f"{transfer['response_fragments']:,} fragments")
    for key, label in (("headers_after_request_ns", "headers"),
                       ("body_sample_after_request_ns", "first body sample")):
        if key in transfer:
            details.append(f"{label} {transfer[key] / 1_000_000:,.1f} ms")
    return details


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


def format_wire(result, *, transfers=()):
    if result["state"] == "unsupported":
        return "HTTP exchanges unavailable for this adapter"
    if result["state"] == "exchange_unobserved":
        return "No HTTP exchange observed"
    labels = []
    measures = {row["exchange"]: row for row in transfers}
    for row in result["exchanges"]:
        status = f"HTTP {row['status_code']}" if "status_code" in row else "no response headers"
        duration = f" ({row['duration_ns'] / 1_000_000_000:.2f}s)" if "duration_ns" in row else ""
        parts = [f"#{row['exchange']} {status}", f"{row['outcome']}{duration}"]
        parts.extend(format_wire_transfer(measures.get(row["exchange"]), outcome=row["outcome"]))
        labels.append(" · ".join(parts))
    if result["missing"]:
        labels.append(f"{result['missing']} missing observations")
    if result["limited"]:
        labels.append("exchange limit reached")
    return "Wire " + " / ".join(labels)
