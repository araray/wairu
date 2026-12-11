"""Bind Semantiscan lessons to a persona invitation and its audience."""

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
    release = member.get("shared_memory")
    space = release["space"] if release is not None else member["memory_space"]
    return bound_participant_memory(db, workspace, member["persona"], space)


def release_participant_lessons(db, workspace, persona, space, revisions, limits):
    from wairu.sessions.session_redaction import redact_known_secrets

    if len(revisions) > limits["memory_top_k"] or len({identity for identity, _ in revisions}) != len(revisions):
        raise ValueError(f"Choose at most {limits['memory_top_k']} distinct lessons to share.")
    memory = bound_participant_memory(db, workspace, persona, space)
    if not hasattr(memory, "resolve_revisions"):
        raise ValueError("Install a Semantiscan build with exact persona revision selection.")
    lessons = memory.resolve_revisions(revisions)
    if sum(len(lesson.text.encode()) for lesson in lessons) > limits["memory_max_bytes"]:
        raise ValueError("The selected lessons exceed this invitation's memory byte allowance.")
    if any(redact_known_secrets(lesson.text) != lesson.text for lesson in lessons):
        raise ValueError("Choose shared lessons without credentials.")
    return {"space": space, "pins": [lesson.receipt() for lesson in lessons]}


def current_shared_lesson_pins(db, workspace, member):
    pins = member["shared_memory"]["pins"]
    try:
        member_memory(db, workspace, member).resolve_current(pins)
    except ValueError as exc:
        raise ValueError("A shared lesson changed before dispatch. Review the current revision before inviting again.") from exc
    return pins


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
    if not ({"memory_space", "shared_memory"} & member.keys()):
        raise ValueError(f"@{name} has no persona memory in this invitation.")
    question = question.strip()
    validate_participant_question(member, question)
    memory = member_memory(db, participants.workspace, member)
    limits = member["limits"]
    if release := member.get("shared_memory"):
        from semantiscan.memory.persona import PersonaRecallPreview

        rows = tuple(memory.resolve_current(release["pins"]))
        return member, PersonaRecallPreview(rows, sum(len(row.text.encode()) for row in rows), {}, ())
    return member, persona_recall_preview(
        memory, question, limit=limits["memory_top_k"], max_bytes=limits["memory_max_bytes"], detail_limit=detail_limit,
    )


def lesson_prompt_rows(lessons):
    """Label approved persona excerpts while keeping source coordinates local."""
    return [
        {"id": row.id, "revision": row.revision, "text": row.text,
         **({"origin": getattr(row.source, "kind", "persona_reply")} if getattr(row, "source", None) else {})}
        for row in lessons
    ]


def persona_git_source(passage, *, commit, lines, max_bytes):
    from wairu.sessions.session_redaction import redact_known_secrets

    try:
        from semantiscan.memory.persona import PersonaGitSource
    except ImportError:
        raise ValueError("Install a Semantiscan build with Git lesson provenance.") from None

    if (len(passage.text.encode()) > max_bytes or redact_known_secrets(passage.text) != passage.text
            or redact_known_secrets(passage.source) != passage.source):
        raise ValueError(f"Choose at most {max_bytes} UTF-8 bytes of committed text without credentials.")
    return PersonaGitSource(
        path=passage.source, commit=commit, blob=passage.revision, first_line=lines[0], last_line=lines[1],
        start=passage.start, end=passage.end, excerpt_sha256=passage.content_sha256,
    )


def propose_participant_git_lesson(db, participants, space, passage, *, operation, commit, lines, max_bytes):
    memory = owner_participant_memory(db, participants.workspace, space)
    source = persona_git_source(passage, commit=commit, lines=lines, max_bytes=max_bytes)
    return memory.change("propose", operation=operation, text=passage.text, source=source)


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
    if "training" in reply:
        raise ValueError("Review this extraction's original lesson proposal with /participants memory list.")
    source = {}
    invitation = state.invitations.get(reply["membership_id"], {})
    release = invitation.get("shared_memory")
    if reply["audience"] == "owner" or release:
        request = state.requests.get(reply_id, {})
        admitted = state.memory_admissions.get(reply_id, [])
        if ((release["space"] if release else invitation.get("memory_space")) != space
                or request.get("audience") != reply["audience"]
                or request.get("membership_id") != reply["membership_id"]
                or request.get("memory_selection") != admitted or reply.get("memory_admitted") != admitted
                or (release and admitted != release["pins"])):
            raise ValueError("Choose a reply with verified lessons from the same persona memory space.")
        from semantiscan.memory import persona as producer

        if not hasattr(producer, "PersonaLessonPin"):
            raise ValueError("Install a Semantiscan build with admitted lesson provenance.")
        source = {"audience": reply["audience"], "lesson_pins": admitted}
    rows = reply["text"].splitlines(keepends=True)
    first, last = lines or (1, len(rows))
    if not 1 <= first <= last <= len(rows):
        raise ValueError("The proposal range is outside the saved reply.")
    text = "".join(rows[first - 1:last])
    if len(text.encode()) > max_bytes or redact_known_secrets(text) != text:
        raise ValueError(f"Choose at most {max_bytes} UTF-8 bytes of reply text without credentials.")
    return memory.propose(operation=operation, text=text, conversation=participants.conversation,
                          reply_id=reply_id, reply_sha256=contract_digest(reply), first_line=first, last_line=last, **source)
