"""Project bounded private-lesson evidence shared by Council and Swarm traces."""

MAX_MEMORY_ROWS = 24


def private_memory_report(count, prepared, query_status, *, empty="none_selected"):
    from wairu.sessions.trace_council_wire import validate_prepared_memory

    whole_query_matched = query_status == "matched"
    state = empty if not count else "confirmed" if whole_query_matched else "unconfirmed"
    if prepared is not None and validate_prepared_memory(prepared)["state"] == "observed":
        rows = prepared["lessons"]
        total, outside = prepared["prepared_count"], prepared["unadmitted_count"]
        if len(rows) != min(count, MAX_MEMORY_ROWS):
            raise ValueError("Prepared lessons differ from the recorded memory selection")
        if (len(rows) == count and all(row["status"] != "ambiguous" for row in rows)
                and sum("position" in row for row in rows) + outside != total):
            raise ValueError("Prepared memory coverage leaves unaccounted lessons")
        if whole_query_matched and (total != count or outside or any(
            row != {"status": "matched", "position": ordinal} for ordinal, row in enumerate(rows, 1)
        )):
            raise ValueError("Prepared lessons conflict with the verified query")
        if count and not whole_query_matched:
            matched = sum(row["status"] == "matched" for row in rows)
            if matched == count and total == count:
                state = "confirmed"
            elif matched:
                state = "partially_confirmed"
    return {"selected_count": count, "at_adapter": state,
            **({"adapter_lessons": prepared} if prepared is not None else {})}


def format_adapter_lessons(memory, refs=None):
    if not (prepared := memory.get("adapter_lessons")):
        return []
    state = prepared["state"].replace("_", " ")
    lines = [f"Adapter lessons · {state}"]
    if prepared["state"] == "observed":
        outside = prepared["unadmitted_count"]
        lines.append(f"  {prepared['prepared_count']} lessons · {outside} outside the selection")
        for ordinal, row in enumerate(prepared["lessons"], 1):
            position = f" · prepared position {row['position']}" if "position" in row else ""
            ref = refs.get(ordinal) if refs else None
            source = f" · {ref['id']}@{ref['revision']}" if ref else ""
            lines.append(f"  Lesson {ordinal} · {row['status']}{position}{source}")
        if omitted := memory["selected_count"] - len(prepared["lessons"]):
            lines.append(f"  {omitted} more selected lessons")
    return lines
