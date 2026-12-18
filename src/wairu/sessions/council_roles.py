"""Bind advisory voting roles from the operator's effective Grimoire packs."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

from wairu.sessions.coordination_roles import (
    ROLE_REFERENCE,
    bind_coordination_role,
    catalog_personas,
    persona_receipt,
)

BALLOT = "wairu.council.ballot.v1"
BASE_SPELL = "wairu/council/independent_review"
RATIONALE_CITATION_INSTRUCTIONS = (
    'For a non-null choice, include a nonempty "citations" array with at least one rationale citation. '
    'Use "field": "rationale", the granted passage\'s exact "entry_id", and "quote" with literal text '
    'from that passage. Include its relative byte "offset" if the quote occurs more than once. '
    "An abstention can omit the citation."
)
LINE_CITATION_INSTRUCTIONS = (
    'Use numbered citations for this vote. In the top-level "citations" array, each object has exactly '
    '"field", "entry_id" and "line". Set "field" to "rationale", "strongest_objection" or "verification". '
    'Use the exact "entry_id" and an integer "line" from its displayed nonblank rows.'
)
RATIONALE_LINE_CITATION_INSTRUCTIONS = (
    LINE_CITATION_INSTRUCTIONS
    + ' For a non-null choice, include a nonempty "citations" array containing at least one object '
      'whose "field" is "rationale". Write the explanation in "rationale" and its source reference in "citations".'
)


def private_council_role_runtime(settings):
    """Read current role definitions without modifying the session's Grimoire."""
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    return build_grimoire_runtime(settings, validate=False, overlay_writable=False)


def voter_system(runtime, knowledge: str, *, evidence_requests: bool = False, decision_method: str | None = None,
                 require_citations: bool = False, line_citations: bool = False, consultation: bool = False,
                 sourced_consultation: bool = False, require_source_citations: bool = False) -> str:
    if consultation:
        from wairu.sessions.council_consultation import (
            CONSULTATION_SPELL,
            REQUIRED_SOURCE_FINDING_INSTRUCTIONS,
            SOURCE_FINDING_INSTRUCTIONS,
        )

        system = runtime.render_system(CONSULTATION_SPELL)
        if require_source_citations:
            return system + "\n\n" + REQUIRED_SOURCE_FINDING_INSTRUCTIONS
        return system + "\n\n" + SOURCE_FINDING_INSTRUCTIONS if sourced_consultation else system
    base = runtime.render_system(BASE_SPELL)
    if knowledge == "latest":
        base += "\n\n" + runtime.render_system("wairu/council/earlier_ballots")
    if evidence_requests:
        base += "\n\n" + runtime.render_system("wairu/council/request_evidence")
    if decision_method:
        base += "\n\n" + runtime.render_system("wairu/council/decision_method")
    if line_citations:
        base += "\n\n" + (RATIONALE_LINE_CITATION_INSTRUCTIONS if require_citations else LINE_CITATION_INSTRUCTIONS)
    elif require_citations:
        base += "\n\n" + RATIONALE_CITATION_INSTRUCTIONS
    return base


def facilitator_system(runtime, order: str) -> str:
    base = runtime.render_system("wairu/council/facilitate")
    if order == "facilitator":
        base += "\n\n" + runtime.render_system("wairu/council/choose_order")
    return base


def seat_roles(specs: list[str], seats) -> dict[str, str]:
    names = {seat.name for seat in seats}
    selected = {}
    for spec in specs:
        name, sep, role = spec.partition("=")
        if not sep or name not in names or name in selected:
            raise ValueError("Each --seat-role needs a distinct voting seat NAME=QUALIFIED_ID")
        if not ROLE_REFERENCE.fullmatch(role):
            raise ValueError("Choose a qualified Grimoire role or persona:ID, optionally followed by @SHA256")
        selected[name] = role
    return selected


def _book(runtime):
    book = getattr(runtime, "grimoire", None)
    if not callable(getattr(book, "bind_role", None)):
        raise ValueError("Selecting seat roles requires Grimoire with versioned role bindings")
    return book


def eligible(role) -> bool:
    return (
        role.output == BALLOT
        and not role.effects
        and not role.required_runes
        and not role.suggested_runes
        and role.output_contract_sha256 is None
        and getattr(role, "rune_export_sha256", "unknown") is None
    )


def role_catalog(runtime) -> list[dict]:
    return [asdict(role) for role in _book(runtime).list_roles(output=BALLOT) if eligible(role)]


def persona_voter_catalog(runtime, *, optional=False) -> list[dict]:
    """List possible persona references without rendering or launching them."""
    admitted_roles = {role["id"] for role in role_catalog(runtime)}
    return [
        {"selector": f"persona:{row.persona_id}@{row.sha256}", "name": row.draft.display_name,
         "revision": row.revision, "role": mode.role_id, "engine": mode.engine,
         "suggested_route": mode.route, "suggested_effort": mode.effort}
        for row in catalog_personas(runtime, optional=optional)
        for mode in row.draft.modes if mode.purpose == "council_vote" and mode.role_id in admitted_roles
    ]


def bind_voter(runtime, selector: str, base: str) -> dict[str, Any]:
    role_id = selector.partition("@")[0]
    book = _book(runtime)
    from grimoire.exceptions import GrimoireError

    try:
        bound = bind_coordination_role(runtime, book, selector, "council_vote")
    except (GrimoireError, ValueError) as exc:
        raise ValueError(f"Cannot bind voting role {role_id!r}: {exc}") from exc
    if not eligible(bound.descriptor):
        raise ValueError(
            f"Voting roles must request no tools or effects and use the host ballot contract. Check {role_id}"
        )
    system = base + "\n\n" + bound.instructions
    return {
        **asdict(bound.descriptor),
        "sha256": bound.sha256,
        "instructions": bound.instructions,
        "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
        **persona_receipt(bound),
    }


def voter_roles(runtime, selected, base: str) -> dict[str, dict]:
    bound = {
        selector: bind_voter(runtime, selector, base)
        for selector in dict.fromkeys(selected.values())
    }
    return {name: bound[selector] for name, selector in selected.items()}
