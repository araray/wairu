"""Confine owner-taught evidence to a private Council seat."""

import json
import re
from dataclasses import dataclass

from wairu.config import load_default_config
from wairu.sessions.journal import SessionJournal
from wairu.sessions.participant_memory import bound_participant_memory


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


def check_council_memory_spaces(journal, workspace, policy, roles):
    with journal.transaction() as db:
        db.execute("BEGIN")
        for name, space in policy["spaces"].items():
            persona = roles.get(name, {}).get("persona")
            if not persona:
                raise ValueError("Council memory requires the pinned persona for each memory seat.")
            bound_participant_memory(db, workspace, persona, space)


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
        body["private_owner_taught_lessons"] = [
            {"id": row.id, "revision": row.revision, "text": row.text} for row in lessons
        ]
        return json.dumps(body, ensure_ascii=False, sort_keys=sort_keys), [row.receipt() for row in lessons]

    def require_current(self, db, pins):
        bound_participant_memory(db, self.workspace, self.persona, self.space).resolve_current(pins)
