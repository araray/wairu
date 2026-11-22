"""Safe request input evidence for a private recorded worker capture."""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_FEEDBACK = 16
_STATUSES = frozenset({"matched", "changed", "absent", "unavailable"})


def _number(value, minimum=1):
    return type(value) is int and minimum <= value <= 2**63 - 1


@dataclass(frozen=True)
class WorkerInputProbe:
    basis: dict
    system: str = field(repr=False)
    query: str = field(repr=False)
    feedback: tuple = field(repr=False)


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
    sequences, probes = [], []
    for message in feedback[:MAX_FEEDBACK]:
        wire = message.tool_call_id
        if (
            message.role == "tool" and all(isinstance(key, str) and 0 < len(key) <= 256
                                          for key in (request, wire, message.id))
            and (sequence := receipts.result_sequences.get(receipts.call_key(step - 1, wire))) is not None
            and sequence not in sequences
        ):
            sequences.append(sequence)
            probes.append((message.id, request, wire, message.content))
    return WorkerInputProbe({
        "query": bool(query), "feedback_count": len(feedback), "feedback_sequences": sequences,
        "projection_sequence": receipts.compact_sequences.get(step),
    }, system, query, tuple(probes))


def validate_worker_input_basis(basis):
    if not isinstance(basis, dict) or set(basis) != {
        "query", "feedback_count", "feedback_sequences", "projection_sequence",
    }:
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
    return basis


def _match(row, message_count, *, feedback=False):
    keys = {"status", "position", "request_position"} if feedback else {"status", "position"}
    if not isinstance(row, dict) or set(row) != keys:
        raise ValueError("Invalid prepared worker input shape")
    status, position = row["status"], row["position"]
    if (
        not isinstance(status, str) or status not in _STATUSES
        or (position is not None and (not _number(position) or position > message_count))
        or (status in ("matched", "changed") and position is None)
        or (status == "absent" and position is not None)
    ):
        raise ValueError("Invalid prepared worker input position")
    if feedback:
        request = row["request_position"]
        if (request is None) != (position is None) or (
            request is not None and (not _number(request) or request >= position)
        ):
            raise ValueError("Invalid prepared feedback request position")
    return position


def validate_worker_input_matches(matches, message_count):
    if not _number(message_count, 0) or not isinstance(matches, dict) or set(matches) != {"system", "query", "feedback"}:
        raise ValueError("Invalid prepared worker input evidence")
    system, query = (_match(matches[key], message_count) for key in ("system", "query"))
    if system is not None and query == system:
        raise ValueError("System and query occupy the same prepared position")
    feedback = matches["feedback"]
    if feedback is not None:
        if not isinstance(feedback, list) or len(feedback) > MAX_FEEDBACK:
            raise ValueError("Invalid prepared feedback observations")
        occupied = {system, query} - {None}
        for row in feedback:
            position = _match(row, message_count, feedback=True)
            if position is not None:
                if position in occupied:
                    raise ValueError("Duplicate prepared worker input position")
                occupied.add(position)
    return matches


def worker_input_matches(manifest, count, feedback_count):
    text = {
        item.source: {"status": item.status, "position": item.position}
        for item in manifest.prepared_text
    }
    feedback = getattr(manifest, "prepared_feedback", ())
    rows = None
    if len(feedback) == feedback_count:
        rows = [{"status": item.status, "position": item.position, "request_position": item.request_position}
                for item in feedback]
    return validate_worker_input_matches({**text, "feedback": rows}, count)


def worker_input_origin(manifest, opening, role, continuation, iteration):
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
    if iteration == 0 and continuation:
        origin["prefix"] = {"source": "continued_worker", "messages": continuation["history"]["messages"]}
    elif iteration == 0 and (fork := manifest.get("fork")):
        origin["prefix"] = {"source": "parent_fork", "messages": fork["messages"]}
    return origin


def verify_worker_input_basis(basis, entry, entries, start, origin, iteration):
    step, sequence = entry["step"], entry["sequence"]
    if basis["feedback_count"]:
        expected = [cursor for cursor, row in entries.items()
                    if cursor < sequence and row["kind"] == "tool.result" and row.get("step") == step - 1]
        if len(expected) != basis["feedback_count"] or basis["feedback_sequences"] != expected[:MAX_FEEDBACK]:
            raise ValueError("Prepared feedback differs from the previous worker step's receipt order")
    if (projection := basis["projection_sequence"]) is not None and (
        projection >= sequence or entries.get(projection, {}).get("kind") != "feedback.compacted"
        or entries[projection].get("step") != step
    ):
        raise ValueError("Prepared feedback refers to another projection")
    guarded = start.get("guarded_input") or {}
    inbox = guarded.get("sequences") or ([guarded["sequence"]] if "sequence" in guarded else [])
    return {
        **origin, **basis, "status": "verified", "turn_opening_sequence": 1,
        "inbox_sequences": inbox[:MAX_FEEDBACK], "inbox_count": len(inbox),
        "query_source": ("assignment" if iteration == 0 and step == 0
                         else "worker_followup" if basis["query"] else "feedback_only"),
    }


def worker_route_inputs(route, basis):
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
        results = [{"result_sequence": sequence, **match} for sequence, match in zip(expected, feedback, strict=True)]
    return {"status": "observed", "system": matches["system"], "query": matches["query"], "feedback": results}


def format_worker_input_basis(basis):
    if basis["status"] != "verified":
        return ["  Worker input receipt unavailable"]
    lines = [f"  Turn opening #{basis['turn_opening_sequence']} · {basis['system_source'].replace('_', ' ')}"]
    if prefix := basis.get("prefix"):
        lines.append(f"  Admitted {prefix['source'].replace('_', ' ')} · {prefix['messages']} messages")
    lines.append(f"  Query source · {basis['query_source'].replace('_', ' ')}")
    if sequences := basis["inbox_sequences"]:
        details = ", ".join(f"#{sequence}" for sequence in sequences)
        omitted = basis["inbox_count"] - len(sequences)
        lines.append(f"  Bound inbox receipts · {details}" + (f" · {omitted} more" if omitted else ""))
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
    return lines
