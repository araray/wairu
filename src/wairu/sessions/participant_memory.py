"""Bind private Semantiscan lessons to an authenticated persona invitation."""

from wairu.long_term_memory import local_memory_principal
from wairu.sessions.journal import contract_digest


def _producer():
    try:
        from semantiscan.memory.persona import PersonaMemory, PersonaMemoryScope
    except ImportError:
        raise ValueError("Install a Semantiscan build with persona memory support.") from None
    return PersonaMemory, PersonaMemoryScope


def _owner() -> str:
    return contract_digest({"principal": local_memory_principal()})


def create_participant_memory(db, workspace: str, persona: dict) -> str:
    cls, scope = _producer()
    return cls.create(db, scope(_owner(), persona["origin"], persona["id"], workspace))


def owner_participant_memory(db, workspace: str, space: str):
    cls, _ = _producer()
    return cls(db, cls.owner_scope(db, owner=_owner(), workspace=workspace, space=space), space)


def bound_participant_memory(db, workspace: str, persona: dict, space: str):
    cls, scope = _producer()
    return cls(db, scope(_owner(), persona["origin"], persona["id"], workspace), space)


def member_memory(db, workspace: str, member: dict):
    return bound_participant_memory(db, workspace, member["persona"], member["memory_space"])


def recalled_lessons(db, workspace: str, member: dict, question: str):
    limits = member["limits"]
    return member_memory(db, workspace, member).rank(
        question, limit=limits["memory_top_k"], max_bytes=limits["memory_max_bytes"],
    )
