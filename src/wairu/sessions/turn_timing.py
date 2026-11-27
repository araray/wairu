"""Compute the time covered by verified intervals in one turn's journal."""

from collections import Counter, defaultdict

from wairu.sessions.journal import journal_elapsed_us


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
