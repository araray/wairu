"""Compute the time covered by verified intervals in one turn's journal."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import cache

from wairu.sessions.journal import journal_elapsed_us, summarize_intervals


def covered_turn_timing(stamps, tail, groups):
    """Use completed windows only, on the journal's UTC clock."""
    origin = stamps.get(1)
    span = journal_elapsed_us(origin, stamps.get(tail)) if tail > 1 else None
    edges = defaultdict(Counter)
    categories = {}
    for name, pairs in groups.items():
        counts = {"measured": 0, "unmeasured": 0, "open": 0, "wall_us": None}
        categories[name] = counts
        for first, last in pairs:
            if last is None:
                counts["open"] += 1
                continue
            start, end = (journal_elapsed_us(origin, stamps.get(sequence)) for sequence in (first, last))
            if span is None or start is None or end is None or not 1 <= first < last <= tail or not start <= end <= span:
                counts["unmeasured"] += 1
                continue
            counts["measured"] += 1
            counts["wall_us"] = 0
            edges[start][name] += 1
            edges[end][name] -= 1
    covered = shared = previous = 0
    active = Counter()
    for offset, changes in sorted(edges.items()):
        width = offset - previous
        topics = [name for name, count in active.items() if count > 0]
        for name in topics:
            categories[name]["wall_us"] += width
        if topics:
            covered += width
        if len(topics) > 1:
            shared += width
        active.update(changes)
        previous = offset
    return {
        "clock": "journal_utc",
        "categories": categories,
        "covered_us": covered if edges else None,
        "cross_category_overlap_us": shared if edges else None,
        "outside_measured_windows_us": span - covered if edges else None,
    }


def request_transition_timing(stamps, requests, *, tool_starts, tool_results, close, pauses=()):
    """Measure the journal gaps at the boundaries of the recorded model/tool loop."""
    results = sorted(tool_results)
    tool_boundaries = sorted(set(tool_starts) | set(results))
    samples = defaultdict(list)
    origin = stamps.get(1)

    @cache
    def offset(sequence):
        return journal_elapsed_us(origin, stamps.get(sequence))

    def interval(first, last):
        start, end = offset(first), offset(last)
        if start is not None and end is not None and first < last and start <= end:
            return start, end
        return None

    pause_windows = [(first, last, interval(first, last)) for first, last in pauses]

    def add(stage, first, last):
        window = interval(first, last)
        if window is None:
            samples[stage].append(None)
            return
        start, end = window
        parts = [span for left, right, span in pause_windows
                 if left < last and (right is None or first < right)]
        paused = None if any(span is None for span in parts) else sum(
            max(0, min(end, right) - max(start, left)) for left, right in parts
        )
        samples[stage].append({
            "from_sequence": first, "to_sequence": last, "elapsed_us": end - start, "paused_us": paused,
        })

    def after(request, end, *, closing=False):
        boundary = request.get("boundary_sequence")
        direct = "model_to_close" if closing else "model_to_request"
        if boundary is None or (end is not None and boundary >= end) or interval(request["request_sequence"], boundary) is None:
            if end is not None:
                samples[direct].append(None)
            return
        first = bisect_right(tool_boundaries, boundary)
        if first == len(tool_boundaries) or (end is not None and tool_boundaries[first] >= end):
            if end is not None:
                add(direct, boundary, end)
            return
        add("model_to_tool", boundary, tool_boundaries[first])
        if end is None:
            return
        last = bisect_left(results, end) - 1
        stage = "tool_to_close" if closing else "tool_to_request"
        if last >= 0 and results[last] >= tool_boundaries[first]:
            add(stage, results[last], end)
        else:
            samples[stage].append(None)

    if requests:
        add("opening_to_request", 1, requests[0]["request_sequence"])
        for previous, current in zip(requests, requests[1:]):
            after(previous, current["request_sequence"])
        after(requests[-1], close, closing=close is not None)

    def summarize(rows):
        timing = summarize_intervals(row["elapsed_us"] if row is not None else None for row in rows)
        measured = [row for row in rows if row is not None]
        if measured:
            known = [row["paused_us"] for row in measured if row["paused_us"] is not None]
            timing.update(
                longest=max(measured, key=lambda row: row["elapsed_us"]),
                paused_us=sum(known) if len(known) == len(measured) else None,
            )
        return timing

    return {
        "clock": "journal_utc",
        "stages": {key: summarize(rows) for key, rows in samples.items()},
        "pauses": {
            **summarize_intervals(span[1] - span[0] if span is not None else None
                                  for _, last, span in pause_windows if last is not None),
            "open": sum(last is None for _, last, _ in pause_windows),
        },
    }
