"""Safe request input evidence for a private recorded worker capture."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from wairu.plugins.line_reader import numbered_page_handoff
from wairu.sessions.journal import contract_bytes

MAX_FEEDBACK = 16
MAX_HISTORY = 32
_STATUSES = frozenset({"matched", "changed", "absent", "unavailable"})


def _number(value, minimum=1):
    return type(value) is int and minimum <= value <= 2**63 - 1


@dataclass(frozen=True)
class WorkerInputProbe:
    basis: dict
    system: str = field(repr=False)
    query: str = field(repr=False)
    feedback: tuple = field(repr=False)


def _source_pages(execution):
    result = execution.get("result") or {}
    if not isinstance(result, dict):
        return ()
    payload = result.get("result")
    if execution.get("executed") is not True or result.get("success") is not True or not isinstance(payload, dict):
        return ()
    if result.get("tool_name") == "read_file_lines" and result.get("file_page") is True:
        return (payload,)
    if result.get("tool_name") == "read_file_ranges" and result.get("classify_source_ranges") is True:
        from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

        pages = payload.get("results")
        if isinstance(pages, list) and 1 <= len(pages) <= READ_FILE_RANGES_LIMIT:
            return pages
    return ()


def _exact_source_feedback(execution, content, *, step_scoped):
    if not _source_pages(execution):
        return False
    from wairu.sessions.tool_dispatch import format_tool_result_content

    result = execution["result"]
    if step_scoped:
        # Native feedback uses journal key order, including on the first
        # dispatch when the in-memory receipt still has the tool's key order.
        result = json.loads(contract_bytes(result))
    return content == format_tool_result_content(result)


def worker_input_probe(receipts, step, system, query, options):
    if guidance := options.get("request_guidance"):
        try:
            from llmcore.context.guidance import prepend_request_guidance
        except ImportError:
            query = f"{guidance}\n\n{query}"
        else:
            query = prepend_request_guidance(query, guidance)
    messages = options.get("extra_messages") or ()
    feedback = messages[1:]
    proposal = receipts.steps.get(step - 1, {})
    request = proposal.get("request_id")
    sequences, probes, source_reads = [], [], []
    for message in feedback[:MAX_FEEDBACK]:
        wire = message.tool_call_id
        if (
            message.role == "tool" and all(isinstance(key, str) and 0 < len(key) <= 256
                                          for key in (request, wire, message.id))
            and (sequence := receipts.result_sequences.get(receipts.call_key(step - 1, wire))) is not None
            and sequence not in sequences
        ):
            key = receipts.call_key(step - 1, wire)
            sequences.append(sequence)
            probes.append((message.id, request, wire, message.content))
            if _exact_source_feedback(receipts.results[key], message.content, step_scoped=receipts.step_scoped):
                source_reads.append(sequence)
    return WorkerInputProbe({
        "query": bool(query), "feedback_count": len(feedback), "feedback_sequences": sequences,
        "projection_sequence": receipts.compact_sequences.get(step),
        **({"source_read_sequences": source_reads} if source_reads else {}),
    }, system, query, tuple(probes))


def validate_worker_input_basis(basis):
    required = {
        "query", "feedback_count", "feedback_sequences", "projection_sequence",
    }
    if not isinstance(basis, dict) or set(basis) - {"history_positions", "source_read_sequences"} != required:
        raise ValueError("Invalid worker input basis")
    sequences = basis["feedback_sequences"]
    projection = basis["projection_sequence"]
    if (
        type(basis["query"]) is not bool or not _number(basis["feedback_count"], 0)
        or not isinstance(sequences, list) or len(sequences) > min(basis["feedback_count"], MAX_FEEDBACK)
        or any(not _number(sequence) for sequence in sequences)
        or len(set(sequences)) != len(sequences)
        or (projection is not None and not _number(projection))
    ):
        raise ValueError("Invalid worker input selection")
    if "source_read_sequences" in basis:
        sources = basis["source_read_sequences"]
        if (
            not isinstance(sources, list) or not 1 <= len(sources) <= len(sequences)
            or any(not _number(sequence) for sequence in sources)
            or sources != [sequence for sequence in sequences if sequence in sources]
        ):
            raise ValueError("Invalid prepared source read selection")
    if "history_positions" in basis:
        positions = basis["history_positions"]
        if (
            not isinstance(positions, list) or not 1 <= len(positions) <= MAX_HISTORY
            or any(not _number(position) for position in positions) or positions != sorted(set(positions))
        ):
            raise ValueError("Invalid worker history selection")
    return basis


def _match(row, message_count, *, feedback=False, history=False, handoff_position=None):
    keys = {"status", "position", "request_position"} if feedback or history else {"status", "position"}
    if not isinstance(row, dict) or set(row) != keys:
        raise ValueError("Invalid prepared worker input shape")
    status, position = row["status"], row["position"]
    if status == "replaced" and history:
        if position != handoff_position or not _number(position) or position > message_count or row["request_position"] is not None:
            raise ValueError("Prepared history replacement lacks its observed handoff position")
        return position
    if (
        not isinstance(status, str) or status not in _STATUSES
        or (position is not None and (not _number(position) or position > message_count))
        or (status in ("matched", "changed") and position is None)
        or (status == "absent" and position is not None)
    ):
        raise ValueError("Invalid prepared worker input position")
    if feedback or history:
        request = row["request_position"]
        if (feedback and (request is None) != (position is None)) or (
            request is not None and (position is None or not _number(request) or request >= position)
        ):
            raise ValueError("Invalid prepared feedback request position")
    return position


def validate_worker_input_matches(matches, message_count, *, handoff_position=None):
    if (not _number(message_count, 0) or not isinstance(matches, dict)
        or set(matches) - {"history"} != {"system", "query", "feedback"}):
        raise ValueError("Invalid prepared worker input evidence")
    system, query = (_match(matches[key], message_count) for key in ("system", "query"))
    if system is not None and query == system:
        raise ValueError("System and query occupy the same prepared position")
    occupied = {system, query} - {None}
    for name, limit in (("feedback", MAX_FEEDBACK), ("history", MAX_HISTORY)):
        rows = matches.get(name)
        if rows is None:
            continue
        if not isinstance(rows, list) or len(rows) > limit:
            raise ValueError(f"Invalid prepared {name} observations")
        for row in rows:
            position = _match(row, message_count, feedback=name == "feedback", history=name == "history",
                              handoff_position=handoff_position)
            if position is not None:
                if position in occupied or (position == handoff_position and row["status"] != "replaced"):
                    raise ValueError("Duplicate prepared worker input position")
                if row["status"] != "replaced":
                    occupied.add(position)
    return matches


def worker_input_matches(manifest, count, feedback_count, history_count=0):
    text = {
        item.source: {"status": item.status, "position": item.position}
        for item in manifest.prepared_text
    }
    for name, selected in (("feedback", feedback_count), ("history", history_count)):
        if name == "history" and not selected:
            continue
        rows = getattr(manifest, f"prepared_{name}", ())
        text[name] = [{"status": item.status, "position": item.position, "request_position": item.request_position}
                      for item in rows] if len(rows) == selected else None
    handoff = getattr(manifest, "history_handoff", None)
    return validate_worker_input_matches(text, count, handoff_position=handoff.position if handoff else None)


def worker_input_origin(manifest, opening, role, continuation):
    system = opening.get("system_prompt")
    review = (manifest.get("parent_effect") or {}).get("review") or {}
    if role and role["system"] == system:
        system_source = "archived_grimoire_role"
    elif review.get("system") and review["system"] == system:
        system_source = "approved_workflow_review"
    elif manifest.get("default_system") and manifest["default_system"] == system:
        system_source = "archived_default_review"
    else:
        system_source = "recorded_worker_turn"
    origin = {"system_source": system_source}
    if continuation:
        origin["prefix"] = {"source": "continued_worker", "messages": continuation["history"]["messages"]}
    elif fork := manifest.get("fork"):
        origin["prefix"] = {"source": "parent_fork", "messages": fork["messages"]}
    return origin


def worker_history_positions(total):
    half = MAX_HISTORY // 2
    if total <= MAX_HISTORY:
        return list(range(1, total + 1))
    return [*range(1, half + 1), *range(total - half + 1, total + 1)]


def verify_worker_input_basis(basis, entry, entries, start, origin, iteration):
    step, sequence = entry["step"], entry["sequence"]
    if count := basis["feedback_count"]:
        feedback = [
            (row.get("invocation"), cursor, row.get("proposal_sequence"))
            for cursor, row in entries.items()
            if cursor < sequence and row["kind"] == "tool.result" and row.get("step") == step - 1
        ]
        problem = "Prepared feedback differs from the previous worker step's proposal and receipt order"
        if len(feedback) != count or any(
            not _number(position) or not _number(proposal) or proposal >= cursor
            for position, cursor, proposal in feedback
        ):
            raise ValueError(problem)
        # Parallel results commit as they finish. The adapter receives them
        # in proposal order, where each occurrence is scoped to its own step.
        feedback.sort()
        proposal = feedback[0][2]
        if (
            entries.get(proposal, {}).get("proposed_tools") != count
            or any(position != ordinal or owner != proposal
                   for ordinal, (position, _, owner) in enumerate(feedback, 1))
            or basis["feedback_sequences"] != [cursor for _, cursor, _ in feedback[:MAX_FEEDBACK]]
        ):
            raise ValueError(problem)
    if (projection := basis["projection_sequence"]) is not None and (
        projection >= sequence or entries.get(projection, {}).get("kind") != "feedback.compacted"
        or entries[projection].get("step") != step
    ):
        raise ValueError("Prepared feedback refers to another projection")
    if selected := basis.get("history_positions"):
        total = origin.get("prefix", {}).get("messages", 0)
        if selected != worker_history_positions(total):
            raise ValueError("Prepared history differs from the admitted prefix selection")
    elif "copied_inputs" in origin:
        origin = {key: value for key, value in origin.items() if key != "copied_inputs"}
    guarded = start.get("guarded_input") or {}
    inbox = guarded.get("sequences") or ([guarded["sequence"]] if "sequence" in guarded else [])
    return {
        **origin, **basis, "status": "verified", "turn_opening_sequence": 1,
        "inbox_sequences": inbox[:MAX_FEEDBACK], "inbox_count": len(inbox),
        "query_source": ("assignment" if iteration == 0 and step == 0
                         else "worker_followup" if basis["query"] else "feedback_only"),
    }


def worker_source_ranges(basis, receipts, root: Path) -> dict[int, list[dict]]:
    """Project complete lines from the exact feedback selected by the worker."""
    ranges = {}
    for sequence in basis.get("source_read_sequences", ()):
        kind, body = receipts.get(sequence, (None, {}))
        if kind != "tool.result":
            continue
        lines = []
        for page in _source_pages(body):
            if (checked := numbered_page_handoff(page)) is None:
                continue
            read = checked["read_again"]
            path = Path(read["path"])
            if not path.is_relative_to(root):
                continue
            relative = path.relative_to(root)
            if not relative.parts or any(part.lower() in {"..", ".git"} or "\x00" in part for part in relative.parts):
                continue
            first = read["offset"]
            last = first + read["limit"] - 1
            cursor = checked.get("next_read")
            if cursor:
                tail_count = page.get("tail_lines")
                tail_prefix = (
                    type(tail_count) is int and tail_count > read["limit"] and last == page["total_lines"]
                    and cursor["offset"] == max(1, last - tail_count + 1)
                    and cursor["offset"] + cursor["limit"] == first and cursor["column_offset"] == 0
                )
                if cursor["offset"] == last and cursor["column_offset"] > 0:
                    last -= 1
                elif (cursor["offset"], cursor["column_offset"]) != (last + 1, 0) and not tail_prefix:
                    continue
            if read["column_offset"]:
                first += 1
            if first <= last:
                lines.append({"path": relative.as_posix(), "revision": read["expected_revision"],
                              "lines": [first, last]})
        if lines:
            ranges[sequence] = lines
    return ranges


def worker_route_inputs(route, basis, *, source_ranges=None):
    matches = route.get("worker_input_matches")
    if matches is None:
        status = ("refused_before_adapter" if "required_input_tokens" in route
                  else "producer_evidence_unavailable" if "adapter_entered" in route["phases"]
                  else "adapter_entry_unobserved")
        return {"status": status}
    expected = basis["feedback_sequences"]
    feedback = matches["feedback"]
    results = None
    if feedback is not None and len(feedback) == len(expected):
        results = []
        for sequence, match in zip(expected, feedback, strict=True):
            row = {"result_sequence": sequence, **match}
            if source_ranges and match["status"] == "matched" and sequence in source_ranges:
                row["source_ranges"] = source_ranges[sequence]
            results.append(row)
    result = {"status": "observed", "system": matches["system"], "query": matches["query"], "feedback": results}
    if prefix := basis.get("prefix"):
        positions = basis.get("history_positions", [])
        rows = matches.get("history")
        history = [] if not prefix["messages"] else None
        if positions and rows is not None and len(rows) == len(positions):
            deliveries = {}
            for entry in (basis.get("copied_inputs") or {}).get("entries", ()):
                deliveries.setdefault(entry["prefix_position"], []).append(entry["sequence"])
            history = [{"prefix_position": position, **row} for position, row in zip(positions, rows, strict=True)]
            for row in history:
                if inbox := deliveries.get(row["prefix_position"]):
                    row["original_inbox_sequences"] = inbox
        result["history"] = history
    return result


def format_worker_inbox_delivery(delivery):
    if delivery["status"] == "unavailable":
        return ["  Inbox delivery evidence unavailable"]
    lines = []
    for row in delivery.get("entries", ()):
        sender = row.get("source")
        origin = f"Peer member {sender['member']} · generation {sender['generation']}" if sender else "Operator"
        lines.append(f"  Inbox #{row['sequence']} · {origin} · {row['state'].replace('_', ' ')}")
        if sender and "batch_id" in sender:
            lines.append(f"    Sender batch {sender['batch_id']} · Worker {sender['worker_id']}")
    if omitted := delivery.get("omitted"):
        lines.append(f"  More inbox receipts outside this view · {omitted}")
    return lines


def format_worker_input_basis(basis):
    if basis["status"] != "verified":
        return ["  Worker input receipt unavailable"]
    lines = [f"  Turn opening #{basis['turn_opening_sequence']} · {basis['system_source'].replace('_', ' ')}"]
    if prefix := basis.get("prefix"):
        lines.append(f"  Admitted {prefix['source'].replace('_', ' ')} · {prefix['messages']} messages")
        if selected := basis.get("history_positions"):
            lines.append(f"  Prefix occurrences selected · {len(selected)} of {prefix['messages']}")
    lines.append(f"  Query source · {basis['query_source'].replace('_', ' ')}")
    if sequences := basis["inbox_sequences"]:
        details = ", ".join(f"#{sequence}" for sequence in sequences)
        omitted = basis["inbox_count"] - len(sequences)
        lines.append(f"  Bound inbox receipts · {details}" + (f" · {omitted} more" if omitted else ""))
    if delivery := basis.get("inbox_delivery"):
        lines.extend(format_worker_inbox_delivery(delivery))
    if copied := basis.get("copied_inputs"):
        for source in copied["entries"]:
            lines.append(f"  Copied prefix {source['prefix_position']} · original batch {source['batch_id']}")
            lines.append(f"    Member {source['member']} · request #{source['attempt_sequence']}")
            lines.extend(format_worker_inbox_delivery({"status": "verified", "entries": [source]}))
        if copied["unavailable"]:
            lines.append("  Some copied inbox evidence is unavailable")
        if copied.get("truncated"):
            lines.append("  Additional copied inbox receipts are outside this view")
    if projection := basis["projection_sequence"]:
        lines.append(f"  Compacted feedback · journal #{projection}")
    if basis["feedback_count"]:
        lines.append(f"  Feedback receipts selected · {len(basis['feedback_sequences'])} of {basis['feedback_count']}")
    return lines


def format_worker_route_inputs(inputs):
    if inputs["status"] != "observed":
        return [f"      Prepared inputs · {inputs['status'].replace('_', ' ')}"]
    lines = []
    for slot in ("system", "query"):
        row = inputs[slot]
        position = f" · message {row['position']}" if row["position"] is not None else ""
        lines.append(f"      {slot.capitalize()} at adapter input · {row['status']}{position}")
    if inputs["feedback"] is None:
        lines.append("      Prepared feedback observations unavailable")
    else:
        for row in inputs["feedback"]:
            pair = (f" · assistant {row['request_position']} · result {row['position']}"
                    if row["position"] is not None else "")
            lines.append(f"      Feedback journal #{row['result_sequence']} · {row['status']}{pair}")
            for span in row.get("source_ranges", ()):
                first, last = span["lines"]
                lines.append(f"        Source {span['path']!r} · lines {first}–{last} · {span['revision']}")
    if "history" in inputs:
        if inputs["history"] is None:
            lines.append("      Prepared prefix observations unavailable")
        else:
            for row in inputs["history"]:
                position = (f" · message {row['position']}" if row["position"] is not None else "")
                if row["request_position"] is not None:
                    position += f" · assistant {row['request_position']}"
                if inbox := row.get("original_inbox_sequences"):
                    position += " · original inbox " + ", ".join(f"#{sequence}" for sequence in inbox)
                lines.append(f"      Prefix message {row['prefix_position']} · {row['status']}{position}")
    return lines
