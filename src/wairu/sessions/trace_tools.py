"""Audit the tool declarations observed at the normalized adapter boundary."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from wairu.sessions.trace_context import _select_attempt

_CHANGES = {
    "added": "Added",
    "removed": "Removed",
    "declaration_changed": "Declaration changed",
    "only_observed_before": "Observed only before · absence uncertain",
    "only_observed_after": "Observed only after · prior absence uncertain",
    "comparison_unavailable": "Declaration comparison unavailable",
}


@dataclass
class _Catalog:
    total: int | None
    omitted: list[int]
    rows: list[dict]
    identified: dict[str, dict]
    ambiguous: set[str]

    @property
    def complete_identity_coverage(self):
        return self.total is not None and self.total == len(self.identified)

    def report(self):
        state = "unavailable" if self.total is None else "partial" if self.omitted else "observed"
        return {
            "state": state, "total": self.total, "omitted": self.omitted, "declarations": self.rows,
            "identity_coverage_complete": self.complete_identity_coverage,
        }


def _catalog(attempt, number, references, revisions):
    collection = (attempt.get("context_manifest") or {}).get("tools", {})
    blocks = collection.get("blocks", ())
    counts = Counter(identity for _, _, identity, _ in blocks if identity is not None)
    ambiguous = {identity for identity, count in counts.items() if count > 1}
    rows, identified = [], {}
    for position, label, identity, fingerprint in blocks:
        reference = revision = None
        if identity is not None and identity not in ambiguous:
            reference = references.setdefault(identity, f"{number}.{position}")
            if fingerprint is not None:
                versions = revisions.setdefault(identity, {})
                revision = versions.setdefault(fingerprint, len(versions) + 1)
        row = {
            "position": position, "label": label, "reference": reference, "declaration_revision": revision,
            "identity": "ambiguous" if identity in ambiguous else "observed" if reference else "unavailable",
        }
        rows.append(row)
        if reference:
            identified[identity] = row
    return _Catalog(collection.get("total"), collection.get("omitted", []), rows, identified, ambiguous)


def _changes(before, after):
    result = []
    for identity, old in before.identified.items():
        new = after.identified.get(identity)
        if new is None:
            state = "removed" if after.complete_identity_coverage else "only_observed_before"
        elif old["declaration_revision"] is None or new["declaration_revision"] is None:
            state = "comparison_unavailable"
        elif old["declaration_revision"] != new["declaration_revision"]:
            state = "declaration_changed"
        else:
            continue
        if identity in after.ambiguous:
            state = "comparison_unavailable"
        result.append({"change": state, "before": old, "after": new})
    for identity, new in after.identified.items():
        if identity not in before.identified:
            if identity in before.ambiguous:
                state = "comparison_unavailable"
            else:
                state = "added" if before.complete_identity_coverage else "only_observed_after"
            result.append({"change": state, "before": None, "after": new})
    return result


def inspect_tool_surfaces(trace, selector=None):
    """Project capture-local tool references and observed declaration changes."""
    if not trace.get("context_comparison"):
        raise ValueError("Tool history requires a private trace recorded with --trace-context")
    attempts = trace.get("provider_attempts", ())
    selected = _select_attempt(attempts, selector)[0] if selector is not None else None
    references, revisions, last, views = {}, {}, {}, []
    for number, attempt in enumerate(attempts, 1):
        catalog = _catalog(attempt, number, references, revisions)
        scope = (attempt.get("participant"), attempt.get("seat"), attempt.get("round"))
        previous, before = last.get(scope, (None, None))
        last[scope] = number, catalog
        if selected is not None and number < selected:
            continue
        comparison = "baseline" if before is None else (
            "unavailable" if before.total is None or catalog.total is None else "observed"
        )
        views.append({
            "number": number,
            **{field: attempt[field] for field in (
                "attempt", "route_ordinal", "configured_instance", "provider", "model", "outcome",
                "participant", "seat", "round",
            ) if field in attempt},
            "catalog": catalog.report(), "previous_attempt": previous, "comparison": comparison,
            "changes": _changes(before, catalog) if comparison == "observed" else [],
        })
        if selected is not None:
            break
    provider_capture = trace.get("provider_capture", {})
    return {
        "schema": "wairu.trace.tools.v1", "boundary": "normalized_adapter_input",
        "capture_closed": trace.get("closed", False), "missing_events": trace.get("missing_events", 0),
        "missing_provider_observations": provider_capture.get("missing_observations", 0),
        "unavailable_provider_calls": len(provider_capture.get("unavailable_calls", ())),
        "selected_attempt": selected, "attempts": views,
    }


def _declaration_label(row):
    label = row["label"] or "Private tool"
    if row["reference"] is not None:
        label += f" #{row['reference']}"
    if row["identity"] == "ambiguous":
        label += " · ambiguous identity"
    revision = row["declaration_revision"]
    return f"{label} · revision {revision}" if revision is not None else f"{label} · revision unavailable"


def format_attempt_tools(attempt):
    """List the declarations in one browser detail with bounded work per attempt."""
    collection = attempt["context_manifest"]["tools"]
    if collection["total"] is None:
        return "Prepared tool declarations unavailable"
    lines = [f"Prepared tools · {len(collection['blocks'])} of {collection['total']} declarations observed"]
    for position, name, _, fingerprint in collection["blocks"]:
        label = name or "Private tool"
        unavailable = " · declaration fingerprint unavailable" if fingerprint is None else ""
        lines.append(f"{position}. {label}{unavailable}")
    if collection["omitted"]:
        start, end = collection["omitted"]
        lines.append(f"Unobserved positions {start} to {end}")
    return "\n".join(lines)


def format_tool_surfaces(report):
    lines = ["Tool history · normalized adapter input"]
    if not report["capture_closed"]:
        lines.append("Capture is open or incomplete")
    if report["missing_events"] or report["missing_provider_observations"]:
        lines.append(f"Missing observations · {report['missing_events']} trace records · "
                     f"{report['missing_provider_observations']} provider observations")
    if report["unavailable_provider_calls"]:
        lines.append(f"Calls without provider observations · {report['unavailable_provider_calls']}")
    if not report["attempts"]:
        lines.append("No provider attempts recorded")
    for view in report["attempts"]:
        instance = view.get("configured_instance") or view.get("provider") or "unknown provider"
        model = view.get("model") or "unknown model"
        heading = f"Attempt {view['number']} · {instance}:{model} · {view.get('outcome', 'unconfirmed')}"
        if participant := view.get("participant"):
            label = f"seat {view['seat']}" if participant == "seat" else participant
            heading += f" · round {view['round']} · {label}"
        lines.extend(["", heading])
        catalog = view["catalog"]
        if catalog["total"] is None:
            lines.append("  Tool declarations unavailable")
        else:
            lines.append(f"  {len(catalog['declarations'])} of {catalog['total']} declarations observed")
            if catalog["omitted"]:
                start, end = catalog["omitted"]
                lines.append(f"  Unobserved positions {start} to {end}")
            if not catalog["identity_coverage_complete"]:
                lines.append("  Identity coverage incomplete")
        if report["selected_attempt"] is not None or view["comparison"] != "observed":
            for row in catalog["declarations"]:
                lines.append(f"  {row['position']}. {_declaration_label(row)}")
        if (previous := view["previous_attempt"]) is not None:
            if view["comparison"] == "unavailable":
                lines.append(f"  Comparison with attempt {previous} unavailable")
            else:
                lines.append(f"  Compared with attempt {previous}")
                for change in view["changes"]:
                    label = _declaration_label(change["after"] or change["before"])
                    detail = ""
                    if change["change"] == "declaration_changed":
                        detail = f" (previous revision {change['before']['declaration_revision']})"
                    lines.append(f"  {_CHANGES[change['change']]} · {label}{detail}")
    return "\n".join(lines)
