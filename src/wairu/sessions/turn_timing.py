"""Compute the time covered by verified intervals in one turn's journal."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import cache
from itertools import pairwise
from operator import itemgetter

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


def request_transition_timing(stamps, requests, *, tools, close, pauses=(), verifiers=()):
    """Measure the journal gaps at the boundaries of the recorded model/tool loop."""
    order = itemgetter(0)
    verifiers = sorted(verifiers, key=order)
    verifier_starts = [start for start, _ in verifiers]
    work = [(first, last, kind) for kind, windows in (("tool", tools), ("verifier", verifiers))
            for first, last in windows]
    starts = sorted(((first, kind, last) for first, last, kind in work if first is not None), key=order)
    results = sorted(((last, kind) for _, last, kind in work if last is not None), key=order)
    boundaries = sorted([(first, kind) for first, kind, _ in starts] + results, key=order)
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

    def add_from_work(boundary, end, destination):
        first = bisect_right(starts, boundary, key=order)
        stop = bisect_left(starts, end, key=order)
        unfinished = [kind for _, kind, last in starts[first:stop] if last is None or last >= end]
        if unfinished:
            samples[f"{unfinished[-1]}_to_{destination}"].append(None)
            return
        index = bisect_left(results, end, key=order) - 1
        if index >= 0 and results[index][0] > boundary:
            sequence, kind = results[index]
            add(f"{kind}_to_{destination}", sequence, end)

    def after(request, end, *, closing=False):
        boundary = request.get("boundary_sequence")
        direct = "model_to_close" if closing else "model_to_request"
        if boundary is None or (end is not None and boundary >= end) or interval(request["request_sequence"], boundary) is None:
            if end is not None:
                samples[direct].append(None)
            return
        first = bisect_right(boundaries, boundary, key=order)
        if first == len(boundaries) or (end is not None and boundaries[first][0] >= end):
            if end is not None:
                add(direct, boundary, end)
            return
        sequence, kind = boundaries[first]
        add(f"model_to_{kind}", boundary, sequence)
        first_verifier = bisect_right(verifier_starts, boundary)
        last_verifier = bisect_left(verifier_starts, end) if end is not None else len(verifier_starts)
        for start in verifier_starts[first_verifier:last_verifier]:
            add_from_work(boundary, start, "verifier")
        if end is not None:
            add_from_work(boundary, end, "close" if closing else "request")

    if requests:
        add("opening_to_request", 1, requests[0]["request_sequence"])
        for previous, current in pairwise(requests):
            after(previous, current["request_sequence"])
        after(requests[-1], close, closing=close is not None)
    for first, last in verifiers:
        add("verification", first, last)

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
