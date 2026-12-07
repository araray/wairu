"""Confine owner-taught evidence to a private Council seat."""

import json
import re
from dataclasses import dataclass

from wairu.config import load_default_config
from wairu.sessions.journal import SessionJournal
from wairu.sessions.participant_memory import (
    bound_participant_memory,
    lesson_prompt_rows,
    preview_lesson_metadata,
)


def council_memory_policy(settings, roles):
    if not isinstance(settings, dict) or set(settings) - {"spaces", "top_k", "max_bytes"}:
        raise ValueError("Council seat_memory needs a spaces table and optional top_k and max_bytes.")
    spaces = settings.get("spaces")
    if not isinstance(spaces, dict) or not spaces or any(
        not roles.get(name, "").startswith("persona:")
        or not isinstance(space, str) or not re.fullmatch(r"[0-9a-f]{32}", space)
        for name, space in spaces.items()
    ):
        raise ValueError("Council memory spaces must name persona seats and exact space IDs.")
    defaults = load_default_config()["wairu"]["coordination"]["participants"]
    top_k = settings.get("top_k", defaults["memory_top_k"])
    max_bytes = settings.get("max_bytes", defaults["memory_max_bytes"])
    if any(type(value) is not int or value < 1 for value in (top_k, max_bytes)):
        raise ValueError("Council memory recall limits must be positive integers.")
    return {"spaces": dict(spaces), "top_k": top_k, "max_bytes": max_bytes}


def check_council_memory_spaces(journal, workspace, policy, roles, *, question=None, details=0):
    seats = {}
    with journal.transaction() as db:
        db.execute("BEGIN")
        for name, space in policy["spaces"].items():
            persona = roles.get(name, {}).get("persona")
            if not persona:
                raise ValueError("Council memory requires the pinned persona for each memory seat.")
            memory = bound_participant_memory(db, workspace, persona, space)
            if question is not None:
                seats[name] = preview_lesson_metadata(memory, question, policy, details=details)
    return seats


def preview_council_memory(journal, workspace, preset, runtime, question, *, details):
    from wairu.sessions.council_roles import voter_roles

    question = question.strip()
    if not question:
        raise ValueError("Supply the private consultation question.")
    if not preset.seat_memory:
        raise ValueError("The selected Council preset has no private seat memory.")
    # Scope depends on the pinned persona, independent of the ballot's base instructions.
    roles = voter_roles(runtime, preset.roles, "")
    seats = check_council_memory_spaces(journal, workspace, preset.seat_memory, roles, question=question, details=details)
    return {"preset": preset.name, "preset_sha256": preset.snapshot()["sha256"], "seats": seats}


@dataclass(frozen=True)
class CouncilMemory:
    journal: SessionJournal
    workspace: str
    persona: dict
    space: str
    policy: dict

    def prepare(self, brief, question, pins=None, *, sort_keys):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            memory = bound_participant_memory(db, self.workspace, self.persona, self.space)
            lessons = (memory.rank(question, limit=self.policy["top_k"], max_bytes=self.policy["max_bytes"])
                       if pins is None else memory.resolve_current(pins))
        if not lessons:
            return brief, []
        body = json.loads(brief)
        body["private_owner_taught_lessons"] = lesson_prompt_rows(lessons)
        return json.dumps(body, ensure_ascii=False, sort_keys=sort_keys), [row.receipt() for row in lessons]

    def require_current(self, db, pins):
        bound_participant_memory(db, self.workspace, self.persona, self.space).resolve_current(pins)
