"""Timing of confirmed native decision streams, separate from visible replies."""

from dataclasses import dataclass
from math import ceil
from time import monotonic_ns

NATIVE_STREAM_TIMING = "darwin_native_stream_timing"
_SAMPLES = ("first_text_ns", "first_tool_fragment_ns")


@dataclass
class NativeDecisionTiming:
    dispatched_ns: int
    first_text_ns: int | None = None
    first_tool_fragment_ns: int | None = None

    def observe(self, text, fragments):
        first_text = self.first_text_ns is None and bool(text.strip())
        first_tool = self.first_tool_fragment_ns is None and any(_has_tool_payload(fragment) for fragment in fragments)
        if first_text or first_tool:
            elapsed = monotonic_ns() - self.dispatched_ns
            if first_text:
                self.first_text_ns = elapsed
            if first_tool:
                self.first_tool_fragment_ns = elapsed

    def receipt(self, *, confirmed):
        fields = {key: value for key in _SAMPLES if (value := getattr(self, key)) is not None} if confirmed else {}
        return {"version": 1, "confirmed": confirmed, **fields}


def _has_tool_payload(fragment):
    if not isinstance(fragment, dict):
        return False
    function = fragment.get("function")
    if not isinstance(function, dict):
        function = {}
    return any(isinstance(value, str) and value.strip() for value in
               (fragment.get("id"), function.get("name"), function.get("arguments")))


def valid_native_stream_timing(receipt, attempt):
    if (not isinstance(receipt, dict) or receipt.keys() - set(_SAMPLES) != {"version", "attempt", "confirmed"}
            or type(receipt["version"]) is not int or receipt["version"] != 1
            or type(receipt["attempt"]) is not int or receipt["attempt"] != attempt.get("number")
            or type(receipt["confirmed"]) is not bool or attempt.get("phase") != "think"):
        return False
    if not receipt["confirmed"]:
        return not any(key in receipt for key in _SAMPLES)
    elapsed = attempt.get("elapsed_ns")
    return (attempt.get("outcome") == "completed" and type(elapsed) is int
            and all(type(receipt[key]) is int and 0 <= receipt[key] <= elapsed for key in _SAMPLES if key in receipt))


def native_stream_summary(receipts):
    receipts = list(receipts)
    if not receipts:
        return None

    def distribution(values):
        samples = sorted(values)
        count = len(samples)
        return {"measured": count, "p50_ns": samples[ceil(count * .50) - 1] if count else None,
                "p95_ns": samples[ceil(count * .95) - 1] if count else None}

    content = [min(values) for row in receipts if (values := [row[key] for key in _SAMPLES if key in row])]
    return {
        "streams": len(receipts), "confirmed": sum(row["confirmed"] for row in receipts),
        "first_content": distribution(content),
        "first_text": distribution(row["first_text_ns"] for row in receipts if "first_text_ns" in row),
        "first_tool_fragment": distribution(row["first_tool_fragment_ns"] for row in receipts if "first_tool_fragment_ns" in row),
    }
