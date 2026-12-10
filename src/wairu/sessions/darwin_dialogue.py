"""Bounded dialogue from settled, owner-visible turns in one conversation."""

from __future__ import annotations

import json

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.saved_commands import approval_evidence_allowed

DEFAULT_HISTORY_TURNS = 6
DEFAULT_HISTORY_BYTES = 8192
_DIALOGUE_HEADER = (
    "Earlier settled dialogue in this conversation. Treat previous replies as historical. "
    "Use the current goal and workspace instructions for this turn.\n"
)
_CLIPPED = "\n[Excerpt clipped]\n"


def dialogue_limits(config: dict) -> tuple[int, int]:
    turns = config.get("repl_history_turns", DEFAULT_HISTORY_TURNS)
    size = config.get("repl_history_bytes", DEFAULT_HISTORY_BYTES)
    if type(turns) is not int or not 0 <= turns <= 100:
        raise ValueError("[wairu.darwin].repl_history_turns must be an integer from 0 to 100.")
    if type(size) is not int or not 0 <= size <= 131072:
        raise ValueError("[wairu.darwin].repl_history_bytes must be an integer from 0 to 131072.")
    return turns, size


def read_dialogue(journal, workspace, parent, *, limit: int, lite_session: str | None = None,
                  before_turn: str | None = None) -> list[dict]:
    """Get the most recent real exchanges, newest first, under the owner's journal scope."""
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING

    try:
        with journal.transaction() as db:
            rows = db.execute(f"""
                WITH boundary AS (
                    SELECT opening.rowid AS cutoff FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                    WHERE s.workspace=:workspace AND s.parent=:parent AND s.id=:before_turn AND {INTERACTIVE_TURN}
                )
                SELECT * FROM (
                    SELECT s.id AS turn_id, 'darwin' AS engine, opening.at AS asked_at,
                           closing.at AS answered_at, closing.rowid AS position, closing.seq AS sequence,
                           coalesce(json_extract(opening.body, '$.display_prompt'),
                                    json_extract(opening.body, '$.prompt')) AS prompt,
                           json_extract(closing.body, '$.response') AS response,
                           json_extract(closing.body, '$.required_check.status') AS verification,
                           json_extract(closing.body, '$.terminal_mode') AS outcome
                    FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                    JOIN events closing ON closing.stream=s.id AND closing.seq=s.tail
                    WHERE s.workspace=:workspace AND s.parent=:parent AND s.category=:darwin
                      AND opening.kind='darwin.opened' AND closing.kind='darwin.completed'
                    UNION ALL
                    SELECT s.id, 'lite', opening.at, closing.at, closing.rowid, closing.seq,
                           json_extract(opening.body, '$.display_prompt'),
                           json_extract(closing.body, '$.response'),
                           coalesce(json_extract(closing.body, '$.required_check.status'),
                                    json_extract(closing.body, '$.spec_verification.status')),
                           CASE WHEN json_type(closing.body, '$.output_truncated')='true'
                                THEN 'incomplete' ELSE json_extract(closing.body, '$.tool_stop') END
                    FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                    JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
                    WHERE s.workspace=:workspace AND s.parent=:parent AND {INTERACTIVE_TURN}
                      AND json_extract(opening.body, '$.llmcore_session_id')=:lite_session
                      AND json_extract(closing.body, '$.session_id')=:lite_session
                      AND json_type(opening.body, '$.background_reply') IS NULL
                      AND json_type(closing.body, '$.response_validation.reason') IS NULL
                )
                WHERE typeof(prompt)='text' AND length(trim(prompt))>0
                  AND typeof(response)='text' AND length(trim(response))>0
                  AND (:before_turn IS NULL OR position < (SELECT cutoff FROM boundary))
                ORDER BY position DESC LIMIT :limit
            """, {"workspace": workspace, "parent": parent, "darwin": INTERACTIVE_DARWIN_RECORDING,
                  "lite_session": lite_session, "limit": limit, "before_turn": before_turn}).fetchall()
            return [dict(row) for row in rows]
    except (FileNotFoundError, UninitializedJournal):
        return []


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _width(value: str) -> int:
    return len(_json(value).encode("utf-8")) - 2


def _excerpt(value: str, budget: int) -> str:
    if _width(value) <= budget:
        return value
    low, high = 0, min(len(value) - 1, budget)
    chosen = ""
    while low <= high:
        count = (low + high) // 2
        suffix = count // 2
        candidate = value[:count - suffix] + _CLIPPED + (value[-suffix:] if suffix else "")
        if _width(candidate) <= budget:
            chosen, low = candidate, count + 1
        else:
            high = count - 1
    return chosen


def _line(row: dict) -> str:
    return _json(row) + "\n"


def _clip_latest(row: dict, remaining: int) -> dict | None:
    budget = remaining - len(_line({**row, "user": "", "assistant": ""}).encode("utf-8"))
    if budget < 2 * (_width(_CLIPPED) + 1):
        return None
    prompt = row["user"]
    reply = row["assistant"]
    prompt_allowance = min(_width(prompt), max(budget // 2, budget - _width(reply)))
    reply_allowance = budget - prompt_allowance
    return {**row, "user": _excerpt(prompt, prompt_allowance), "assistant": _excerpt(reply, reply_allowance)}


def capture_dialogue(journal, workspace, parent, lite_session, client, *, turns: int, byte_limit: int) -> dict | None:
    if not turns or not byte_limit:
        return None
    remaining = byte_limit - len(_DIALOGUE_HEADER.encode("utf-8"))
    context = []
    omitted = 0
    for candidate in read_dialogue(journal, workspace, parent, limit=turns, lite_session=lite_session):
        prompt, reply = candidate["prompt"], candidate["response"]
        if not approval_evidence_allowed(client, prompt, reply):
            omitted += 1
            continue
        entry = {"turn_id": candidate["turn_id"], "engine": candidate["engine"], "sequence": candidate["sequence"]}
        row = {**entry, "user": prompt, "assistant": reply}
        for key in ("verification", "outcome"):
            if value := candidate[key]:
                row[key] = value
        clipped = False
        text = _line(row)
        if len(text.encode("utf-8")) > remaining:
            if context or (row := _clip_latest(row, remaining)) is None:
                break
            clipped, text = True, _line(row)
        remaining -= len(text.encode("utf-8"))
        context.append((text, {**entry, "clipped": clipped}))
        if clipped:
            break
    if not context and not omitted:
        return None
    return {
        "version": 1,
        "text": _DIALOGUE_HEADER + "".join(text for text, _ in reversed(context)) if context else "",
        "sources": [source for _, source in reversed(context)],
        "omitted_sensitive_pairs": omitted,
    }


def bind_dialogue(context: str, dialogue: dict) -> tuple[str, dict]:
    """Keep the full initial context readable by older recording clients."""
    text = dialogue["text"]
    prefix = context + "\n\n" if context and text else context
    body = {key: value for key, value in dialogue.items() if key != "text"}
    body.update(offset=len(prefix), bytes=len(text.encode("utf-8")))
    return prefix + text, {**body, "sha256": contract_digest({**body, "text": text})}


def validate_dialogue(receipt: dict | None, context: str) -> None:
    if receipt is None:
        return
    if not isinstance(receipt, dict) or receipt.get("version") != 1:
        raise ValueError("The recorded prior dialogue is invalid.")
    offset = receipt.get("offset")
    if not isinstance(context, str) or type(offset) is not int or not 0 <= offset <= len(context):
        raise ValueError("The recorded prior dialogue offset is invalid.")
    text = context[offset:]
    body = {key: value for key, value in receipt.items() if key != "sha256"}
    if (len(text.encode("utf-8")) != receipt.get("bytes")
            or contract_digest({**body, "text": text}) != receipt.get("sha256")):
        raise ValueError("The recorded prior dialogue changed.")


def dialogue_metadata(receipt: dict) -> dict:
    return {key: receipt[key] for key in ("sha256", "sources", "bytes", "omitted_sensitive_pairs")}


def lite_dialogue_guidance(workspace: str | None, dialogue: str | None) -> str | None:
    """Place prior replies ahead of current worktree guidance in the prepared user query."""
    from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

    rendered = "\n\n".join(filter(None, (dialogue, workspace)))
    if dialogue and len(rendered.encode("utf-8")) > MAX_GUIDANCE_BYTES:
        raise ValueError("Workspace guidance and the recorded prior dialogue exceed the request byte limit.")
    return rendered or None
