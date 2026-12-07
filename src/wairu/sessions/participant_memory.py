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


def persona_recall_preview(memory, query, *, limit, max_bytes, detail_limit):
    if not hasattr(memory, "preview"):
        raise ValueError("Install a Semantiscan build with persona recall previews.")
    return memory.preview(query, limit=limit, max_bytes=max_bytes, detail_limit=detail_limit)


def preview_lesson_metadata(memory, query, policy, *, details):
    limit, max_bytes = policy["top_k"], policy["max_bytes"]
    report = persona_recall_preview(memory, query, limit=limit, max_bytes=max_bytes, detail_limit=details)
    return {
        "selected": [{"id": row.id, "revision": row.revision} for row in report.selected],
        "text_bytes": report.text_bytes,
        "limits": {"top_k": limit, "max_bytes": max_bytes, "omission_details": details},
        "omitted": report.omitted,
        "omission_examples": [{"id": row.id, "revision": row.revision, "reason": row.reason}
                              for row in report.omission_examples],
    }


def preview_participant_memory(db, participants, alias, question, *, detail_limit):
    from wairu.sessions.participants import participant_alias, validate_participant_question

    name = participant_alias(alias)
    member = participants._read(db).active(name, participants.clock())
    if member is None:
        raise ValueError(f"@{name} has no active invitation.")
    if "memory_space" not in member:
        raise ValueError(f"@{name} has no private memory space.")
    question = question.strip()
    validate_participant_question(member, question)
    memory = member_memory(db, participants.workspace, member)
    limits = member["limits"]
    return member, persona_recall_preview(
        memory, question, limit=limits["memory_top_k"], max_bytes=limits["memory_max_bytes"], detail_limit=detail_limit,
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
    state = participants._read(db)
    reply = state.outcomes.get(reply_id)
    if (not reply or reply["status"] != "returned" or reply["audience"] not in {"conversation", "owner"}
            or reply["persona"]["id"] != memory.scope.persona or reply["persona"]["origin"] != memory.scope.catalog):
        raise ValueError("Choose a saved reply from this persona and conversation.")
    private = {}
    if reply["audience"] == "owner":
        invitation = state.invitations.get(reply["membership_id"], {})
        request = state.requests.get(reply_id, {})
        admitted = state.memory_admissions.get(reply_id, [])
        if (invitation.get("memory_space") != space or request.get("audience") != "owner"
                or request.get("membership_id") != reply["membership_id"]
                or request.get("memory_selection") != admitted or reply.get("memory_admitted") != admitted):
            raise ValueError("Choose a private reply admitted from the same persona memory space.")
        from semantiscan.memory import persona as producer

        if not hasattr(producer, "PersonaLessonPin"):
            raise ValueError("Install a Semantiscan build with private reply lesson provenance.")
        private = {"audience": "owner", "lesson_pins": admitted}
    rows = reply["text"].splitlines(keepends=True)
    first, last = lines or (1, len(rows))
    if not 1 <= first <= last <= len(rows):
        raise ValueError("The proposal range is outside the saved reply.")
    text = "".join(rows[first - 1:last])
    if len(text.encode()) > max_bytes or redact_known_secrets(text) != text:
        raise ValueError(f"Choose at most {max_bytes} UTF-8 bytes of reply text without credentials.")
    return memory.propose(operation=operation, text=text, conversation=participants.conversation,
                          reply_id=reply_id, reply_sha256=contract_digest(reply), first_line=first, last_line=last, **private)
