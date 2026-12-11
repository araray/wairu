"""Compare labeled evidence at a prepared request boundary."""

import hmac


def unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def evidence_probe(digest, rows, identity, sample_limit):
    """Bind all admitted labels and inspect a bounded prefix in admitted order."""
    admitted = [digest(identity(row)) for row in rows]
    admitted_set = set(admitted)
    if len(admitted_set) != len(admitted):
        raise ValueError("Duplicate admitted evidence")
    expected = dict(zip(admitted[:sample_limit], map(digest, rows[:sample_limit]), strict=True))

    def compare(observed):
        if not isinstance(observed, list):
            raise ValueError("Unknown evidence layout")
        positions = {}
        outside = []
        outside_count = 0
        for position, row in enumerate(observed, 1):
            label = digest(identity(row))
            if label in expected:
                positions.setdefault(label, []).append((position, row))
            elif label not in admitted_set:
                outside_count += 1
                if len(outside) < sample_limit:
                    outside.append(position)
        results = []
        for label, pin in expected.items():
            found = positions.get(label, ())
            if len(found) == 1:
                position, row = found[0]
                matches = hmac.compare_digest(digest(row), pin)
                results.append({"status": "matched" if matches else "changed", "position": position})
            else:
                results.append({"status": "ambiguous" if found else "absent"})
        return results, {"count": len(observed), "unadmitted_count": outside_count, "positions": outside}

    return compare
