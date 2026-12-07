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


def lesson_prompt_rows(lessons):
    """Label approved persona excerpts while keeping source coordinates local."""
    return [
        {"id": row.id, "revision": row.revision, "text": row.text,
         **({"origin": "persona_reply"} if getattr(row, "source", None) else {})}
        for row in lessons
    ]


def propose_participant_lesson(db, participants, space, reply_id, *, operation, lines=None, max_bytes):
    from wairu.sessions.session_redaction import redact_known_secrets

    memory = owner_participant_memory(db, participants.workspace, space)
    if not hasattr(memory, "propose"):
        raise ValueError("Install a Semantiscan build with persona proposal review.")
    reply = participants._read(db).outcomes.get(reply_id)
    if (not reply or reply["status"] != "returned" or reply["audience"] != "conversation"
            or reply["persona"]["id"] != memory.scope.persona or reply["persona"]["origin"] != memory.scope.catalog):
        raise ValueError("Choose a conversation-visible reply from this persona and conversation.")
    rows = reply["text"].splitlines(keepends=True)
    first, last = lines or (1, len(rows))
    if not 1 <= first <= last <= len(rows):
        raise ValueError("The proposal range is outside the saved reply.")
    text = "".join(rows[first - 1:last])
    if len(text.encode()) > max_bytes or redact_known_secrets(text) != text:
        raise ValueError(f"Choose at most {max_bytes} UTF-8 bytes of reply text without credentials.")
    return memory.propose(operation=operation, text=text, conversation=participants.conversation,
                          reply_id=reply_id, reply_sha256=contract_digest(reply), first_line=first, last_line=last)
