"""Safe request input evidence for a private recorded worker capture."""

from __future__ import annotations

import hmac
import json
from dataclasses import dataclass, field
from pathlib import Path

from wairu.plugins.line_reader import complete_numbered_rows, numbered_row_fragments
from wairu.sessions.evidence_probe import evidence_probe, unique_json_object
from wairu.sessions.saved_text_reads import exact_saved_numbered_feedback
from wairu.sessions.trace_private_memory import (
    MAX_MEMORY_ROWS,
    format_adapter_lessons,
    private_memory_report,
)
from wairu.sessions.worktree_read_context import (
    exact_native_numbered_feedback,
    native_numbered_pages,
)

MAX_FEEDBACK = 16
MAX_HISTORY = 32
WORKER_PREPARED_MEMORY = "worker_prepared_memory"
_STATUSES = frozenset({"matched", "changed", "absent", "unavailable"})


def _number(value, minimum=1):
    return type(value) is int and minimum <= value <= 2**63 - 1


@dataclass(frozen=True)
class WorkerInputProbe:
    basis: dict
    system: str = field(repr=False)
    query: str | None = field(repr=False)
    feedback: tuple = field(repr=False)
    memory_span: tuple[int, int] | None = field(default=None, repr=False)


def worker_input_probe(receipts, step, system, query, options, *, private_memory_count=None, private_guidance=None):
    guidance = options.get("request_guidance") or ""
    if guidance:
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
            result = receipts.results[key]
            if private_memory_count is None and (
                exact_saved_numbered_feedback(receipts, key, message.content)
                or exact_native_numbered_feedback(result, message.content, step_scoped=receipts.step_scoped)
            ):
                source_reads.append(sequence)
    basis = {
        "query": bool(query), "feedback_count": len(feedback), "feedback_sequences": sequences,
        "projection_sequence": receipts.compact_sequences.get(step),
        **({"source_read_sequences": source_reads} if source_reads else {}),
    }
    memory_span = None
    if private_memory_count is not None:
        basis["private_memory_count"] = private_memory_count
        if private_memory_count:
            padded, envelope = f"\n\n{guidance}\n\n", f"\n\n{private_guidance}\n\n"
            first = padded.find(envelope) if private_guidance else -1
            if first < 0 or padded.find(envelope, first + 1) != -1:
                query = None
            else:
                memory_span = (first, first + len(private_guidance))
    return WorkerInputProbe(basis, system, query, tuple(probes), memory_span)


def make_worker_memory_probe(key, worker_input):
    """Observe the admitted guidance segment, independently of lookalikes in the task."""
    from wairu.sessions.swarm_memory import WORKER_MEMORY_GUIDANCE_HEADER

    start, end = worker_input.memory_span
    query = worker_input.query
    before, after = query[:start], query[end:]
    header = WORKER_MEMORY_GUIDANCE_HEADER

    def lessons(section):
        if not section.startswith(header):
            raise ValueError("Missing worker lesson guidance")
        content = json.loads(section[len(header):], object_pairs_hook=unique_json_object)
        if not isinstance(content, dict) or content.keys() != {"private_owner_taught_lessons"}:
            raise ValueError("Invalid worker lesson guidance")
        return content["private_owner_taught_lessons"]

    def identity(row):
        if not isinstance(row, dict) or not isinstance(value := row.get("id"), str) or not value:
            raise ValueError("Missing worker lesson identity")
        return value

    def digest(value):
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hmac.digest(key, encoded, "sha256")

    admitted = lessons(query[start:end])
    count = worker_input.basis["private_memory_count"]
    if not isinstance(admitted, list) or len(admitted) != count:
        raise ValueError("Worker lesson guidance differs from its selection")
    compare = evidence_probe(digest, admitted, identity, MAX_MEMORY_ROWS)
    prefix, suffix = digest(before), digest(after)
    prefix_length, suffix_length = len(before), len(after)
    without = digest(before[:-2] + after if before else after[2:])

    def observe(text):
        try:
            if hmac.compare_digest(digest(text), without):
                current = []
            elif (len(text) >= prefix_length + suffix_length
                  and hmac.compare_digest(digest(text[:prefix_length]), prefix)
                  and hmac.compare_digest(digest(text[-suffix_length:]), suffix)):
                middle = text[prefix_length:len(text) - suffix_length]
                current = lessons(middle) if middle else []
            else:
                return {"state": "unrecognized_query"}
            rows, coverage = compare(current)
        except (TypeError, ValueError, RecursionError):
            return {"state": "unrecognized_query"}
        return {"state": "observed", "lessons": rows, "prepared_count": coverage.pop("count"), **coverage}

    return observe


def validate_worker_input_basis(basis):
    required = {
        "query", "feedback_count", "feedback_sequences", "projection_sequence",
    }
    optional = {"history_positions", "source_read_sequences", "private_memory_count"}
    if not isinstance(basis, dict) or set(basis) - optional != required:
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
    if "private_memory_count" in basis and (
        not _number(basis["private_memory_count"], 0) or {"history_positions", "source_read_sequences"} & basis.keys()
    ):
        raise ValueError("Invalid private worker memory selection")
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
    if basis.get("private_memory_count") != origin.get("private_memory_count"):
        raise ValueError("Private memory count differs from the recorded worker selection")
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


def source_span(path, root: Path, revision, first, last):
    if first > last:
        return None
    path = Path(path)
    if not path.is_relative_to(root):
        return None
    relative = path.relative_to(root)
    if not relative.parts or any(part.lower() in {"..", ".git"} or "\x00" in part for part in relative.parts):
        return None
    return {"path": relative.as_posix(), "revision": revision, "lines": [first, last]}


def numbered_source_span(page, root: Path, *, include_fragments=False):
    """Project a revision-bound native page, with partial rows only when requested."""
    if include_fragments:
        fragments = list(numbered_row_fragments(page))
        if not fragments:
            return None
        return source_span(page["path"], root, page["revision"], fragments[0][0], fragments[-1][0])
    if complete := complete_numbered_rows(page):
        first, rows = complete
        return source_span(page["path"], root, page["revision"], first, first + len(rows) - 1)
    return None


def worker_source_ranges(basis, receipts, root: Path, *, saved_sources=None, include_fragments=False) -> dict[int, list[dict]]:
    ranges = {}
    for sequence in basis.get("source_read_sequences", ()):
        kind, body = receipts.get(sequence, (None, {}))
        if kind != "tool.result":
            continue
        if saved_sources and (span := saved_sources.get(sequence)):
            ranges[sequence] = [span]
        elif spans := [span for _, page in native_numbered_pages(body)
                       if (span := numbered_source_span(page, root, include_fragments=include_fragments))]:
            ranges[sequence] = spans
    return ranges


def worker_route_inputs(route, basis, *, source_ranges=None):
    matches = route.get("worker_input_matches")
    private = {}
    if "private_memory_count" in basis:
        count = basis["private_memory_count"]
        private["private_memory"] = private_memory_report(
            count, route.get(WORKER_PREPARED_MEMORY), matches["query"]["status"] if matches else None,
            empty="no_lessons_selected",
        )
    elif WORKER_PREPARED_MEMORY in route:
        raise ValueError("Prepared lessons require a recorded private worker selection")
    if matches is None:
        status = ("refused_before_adapter" if "required_input_tokens" in route
                  else "producer_evidence_unavailable" if "adapter_entered" in route["phases"]
                  else "adapter_entry_unobserved")
        return {"status": status, **private}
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
    result = {"status": "observed", "system": matches["system"], "query": matches["query"],
              "feedback": results, **private}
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


def format_prepared_source_range(span):
    first, last = span["lines"]
    lines = [f"        Source {span['path']!r} · lines {first}–{last} · {span['revision']}"]
    if saved := span.get("saved_text"):
        archive = (f"          Archive receipt #{saved['receipt']} · {saved['locator'].replace('_', ' ')} · "
                   f"original read #{saved['source_receipt']}")
        if "batch_index" in saved:
            archive += f" · range {saved['batch_index']}"
        lines.append(archive)
    return lines


def format_worker_route_inputs(inputs):
    lines = []
    if memory := inputs.get("private_memory"):
        count = memory["selected_count"]
        status = memory["at_adapter"].replace("_", " ")
        detail = status if not count else f"{count} selected · {status} at adapter input"
        lines.append(f"      Private memory · {detail}")
        lines.extend(f"      {line}" for line in format_adapter_lessons(memory))
    if inputs["status"] != "observed":
        return [*lines, f"      Prepared inputs · {inputs['status'].replace('_', ' ')}"]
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
                lines.extend(format_prepared_source_range(span))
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
