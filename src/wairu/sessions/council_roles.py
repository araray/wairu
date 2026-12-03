"""Bind advisory voting roles from the operator's effective Grimoire packs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict
from typing import Any

BALLOT = "wairu.council.ballot.v1"
BASE_SPELL = "wairu/council/independent_review"
RATIONALE_CITATION_INSTRUCTIONS = (
    'For a non-null choice, include a nonempty "citations" array with at least one rationale citation. '
    'Use "field": "rationale", the granted passage\'s exact "entry_id", and "quote" with literal text '
    'from that passage. Include its relative byte "offset" if the quote occurs more than once. '
    "An abstention can omit the citation."
)


def voter_system(runtime, knowledge: str, *, evidence_requests: bool = False, decision_method: str | None = None,
                 require_citations: bool = False) -> str:
    base = runtime.render_system(BASE_SPELL)
    if knowledge == "latest":
        base += "\n\n" + runtime.render_system("wairu/council/earlier_ballots")
    if evidence_requests:
        base += "\n\n" + runtime.render_system("wairu/council/request_evidence")
    if decision_method:
        base += "\n\n" + runtime.render_system("wairu/council/decision_method")
    if require_citations:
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
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)+(?:@[a-f0-9]{64})?", role):
            raise ValueError("Choose a qualified Grimoire role ID, optionally followed by @SHA256")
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


def bind_voter(runtime, selector: str, base: str) -> dict[str, Any]:
    role_id, _, digest = selector.partition("@")
    book = _book(runtime)
    from grimoire.exceptions import GrimoireError

    try:
        bound = book.bind_role(role_id, expected_sha256=digest or None)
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
    }


def voter_roles(runtime, selected, base: str) -> dict[str, dict]:
    bound = {
        selector: bind_voter(runtime, selector, base)
        for selector in dict.fromkeys(selected.values())
    }
    return {name: bound[selector] for name, selector in selected.items()}
