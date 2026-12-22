"""Bounded dialogue from settled, owner-visible turns in one conversation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from wairu.sessions.conversation_index import (
    INTERACTIVE_DARWIN_RECORDING,
    INTERACTIVE_TURN,
    pending_interactive_in,
)
from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.saved_commands import approval_evidence_allowed

DEFAULT_HISTORY_TURNS = 6
DEFAULT_HISTORY_BYTES = 8192
DIALOGUE_POLICY_KEYS = frozenset({
    "repl_history_turns", "repl_history_bytes", "repl_history_recall_turns", "repl_history_recall_candidates",
    "repl_history_recall_bytes", "repl_history_recall_min_score", "repl_history_recall_prefer_recent",
    "repl_history_recall_focus_line", "repl_history_fork_swarm",
})
_DIALOGUE_HEADER = (
    "Earlier settled dialogue in chronological order. Use later evidence when a fact changes. "
    "Use the current goal and workspace instructions for this turn.\n"
)
_CLIPPED = "\n[Excerpt clipped]\n"
_LINE_RANGE = re.compile(r"([1-9][0-9]{0,8})-([1-9][0-9]{0,8})")


@dataclass(frozen=True)
class DialogueRecall:
    turns: int = 2
    candidates: int = 96
    bytes: int = 2048
    min_score: float = 0.6
    prefer_recent: bool = True
    focus_line: bool = True

    @classmethod
    def from_config(cls, config: dict) -> DialogueRecall:
        defaults = cls()
        values = {}
        for name, maximum in (("turns", 10), ("candidates", 500), ("bytes", 32768)):
            key = f"repl_history_recall_{name}"
            value = config.get(key, getattr(defaults, name))
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f"[wairu.darwin].{key} must be an integer from 0 to {maximum}.")
            values[name] = value
        score = config.get("repl_history_recall_min_score", defaults.min_score)
        if type(score) not in (int, float) or not 0 < score <= 1:
            raise ValueError("[wairu.darwin].repl_history_recall_min_score must be greater than 0 and at most 1.")
        for name in ("prefer_recent", "focus_line"):
            key = f"repl_history_recall_{name}"
            value = config.get(key, getattr(defaults, name))
            if type(value) is not bool:
                raise ValueError(f"[wairu.darwin].{key} must be a boolean.")
            values[name] = value
        return cls(**values, min_score=score)


def dialogue_limits(config: dict) -> tuple[int, int]:
    turns = config.get("repl_history_turns", DEFAULT_HISTORY_TURNS)
    size = config.get("repl_history_bytes", DEFAULT_HISTORY_BYTES)
    if type(turns) is not int or not 0 <= turns <= 100:
        raise ValueError("[wairu.darwin].repl_history_turns must be an integer from 0 to 100.")
    if type(size) is not int or not 0 <= size <= 131072:
        raise ValueError("[wairu.darwin].repl_history_bytes must be an integer from 0 to 131072.")
    return turns, size


def read_dialogue(journal, workspace, parent, *, limit: int, lite_session: str | None = None,
                  before_turn: str | None = None, offset: int = 0, older_than: str | None = None,
                  only_turn: str | None = None, all_native_sessions: bool = False,
                  include_darwin_diagnostics: bool = False, include_forks: bool = False,
                  require_idle: bool = False, include_image_counts: bool = False, images_only: bool = False) -> list[dict]:
    """Get the most recent real exchanges, newest first, under the owner's journal scope."""
    from wairu.sessions.background_questions import background_answer_text
    from wairu.sessions.response_schema import response_failure_text

    try:
        with journal.transaction() as db:
            scopes = None
            imported = ()
            if include_forks or require_idle:
                db.execute("BEGIN")
            if require_idle:
                from wairu.sessions.coding_receipts import _archive_binding

                if pending := pending_interactive_in(db, workspace, parent, include_darwin=True):
                    raise ValueError(f"Settle or archive the pending turn {pending} before exporting the conversation.")
                archive = _archive_binding(db, workspace, parent, lite_session, fallback=True)
                if archive and archive["destination_session"] != lite_session:
                    raise ValueError("The conversation moved to an archived continuation. Reopen it before exporting.")
            if include_forks:
                from wairu.sessions.session_forks import fork_history_scopes

                scopes = fork_history_scopes(db, journal, workspace, parent, lite_session)
                imported = _imported_dialogue(db, workspace, scopes, all_native_sessions)
            rows = [dict(row) for row in _read_dialogue_in(
                db, workspace, parent, limit=limit, lite_session=lite_session, before_turn=before_turn,
                offset=offset, older_than=older_than, only_turn=only_turn, all_native_sessions=all_native_sessions,
                include_darwin_diagnostics=include_darwin_diagnostics, scopes=scopes, imported=imported,
                images_only=images_only,
            )]
        for row in rows:
            if row.pop("background_reply"):
                row["background_reply"] = True
                row["prompt"] = background_answer_text(row["prompt"])
            if reason := row.pop("response_validation_reason"):
                row.update(response=response_failure_text(reason), outcome="invalid_response")
            if not row["imported"]:
                row.pop("imported")
            if not include_image_counts and not images_only:
                row.pop("image_count")
        return rows
    except (FileNotFoundError, UninitializedJournal):
        return []


def _imported_dialogue(db, workspace, scopes, all_native_sessions):
    from wairu.sessions.portable import read_portable_import_in

    for parent, lite_session, cutoff in scopes:
        receipt = read_portable_import_in(db, workspace, parent, through=cutoff)
        if not receipt or not (dialogue := receipt.get("dialogue")):
            continue
        # An imported conversation is the root of its branch chain and precedes all local receipts.
        return [
            {**{key: value for key, value in row.items() if key != "images"}, "image_count": len(row.get("images", ())),
             "turn_id": f"archive:{parent}:{index + 1}", "position": index - len(dialogue)}
            for index, row in enumerate(dialogue)
            if row["engine"] == "darwin" or lite_session is not None or all_native_sessions
        ]
    return ()


def dialogue_source_text(exchange: dict) -> str:
    return f"User\n{exchange['prompt']}\n\nAssistant\n{exchange['response']}"


def read_dialogue_exchange_in(db, workspace: str, conversation: str, turn: str) -> dict | None:
    """Read a settled local exchange while an evidence grant is being admitted."""
    rows = _read_dialogue_in(db, workspace, conversation, limit=1, only_turn=turn, all_native_sessions=True)
    if not rows:
        return None
    row = dict(rows[0])
    if row["background_reply"]:
        from wairu.sessions.background_questions import background_answer_text

        row["prompt"] = background_answer_text(row["prompt"])
    return row


def select_dialogue_lines(text: str, line_range: str) -> tuple[int, int, str]:
    match = _LINE_RANGE.fullmatch(line_range)
    if match is None:
        raise ValueError("Use an inclusive dialogue line range FIRST-LAST, such as 5-8.")
    first, last = map(int, match.groups())
    rows = text.splitlines(keepends=True)
    if not first <= last <= len(rows):
        raise ValueError(f"Select an ordered dialogue range within lines 1-{len(rows)}.")
    return first, last, "".join(rows[first - 1:last])


def dialogue_cursor_in(db, workspace, parent, lite_session: str) -> str:
    rows = _read_dialogue_in(db, workspace, parent, limit=1, lite_session=lite_session)
    if rows:
        return f"{rows[0]['turn_id']}/{rows[0]['sequence']}"
    return ""


def dialogue_cursor(journal, workspace, parent, lite_session: str) -> str:
    try:
        with journal.transaction() as db:
            return dialogue_cursor_in(db, workspace, parent, lite_session)
    except (FileNotFoundError, UninitializedJournal):
        return ""


def dialogue_refresh_retries(config: dict) -> int:
    retries = config.get("admission_refresh_retries", 1)
    if type(retries) is not int or not 0 <= retries <= 10:
        raise ValueError("[wairu.history].admission_refresh_retries must be an integer from 0 to 10.")
    return retries


def _read_dialogue_in(db, workspace, parent, *, limit, lite_session=None, before_turn=None, offset=0,
                      older_than=None, only_turn=None, all_native_sessions=False, include_darwin_diagnostics=False,
                      source_addresses_only=False, scopes=None, imported=(), images_only=False):
    columns = "turn_id, engine, sequence" if source_addresses_only else "*"
    return db.execute(f"""
        WITH scopes AS (
            SELECT json_extract(value,'$[0]') AS parent, json_extract(value,'$[1]') AS lite_session,
                   json_extract(value,'$[2]') AS cutoff FROM json_each(:scopes)
        ), boundary AS (
            SELECT opening.rowid AS cutoff FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.workspace=:workspace AND s.parent=:parent AND s.id=:before_turn
              AND (({INTERACTIVE_TURN}) OR (s.category=:darwin AND opening.kind='darwin.opened'))
        ), settled AS NOT MATERIALIZED (
            SELECT s.id AS turn_id, 'darwin' AS engine, opening.at AS asked_at,
                   closing.at AS answered_at, closing.rowid AS position, closing.seq AS sequence,
                   coalesce(json_extract(opening.body, '$.display_prompt'),
                            json_extract(opening.body, '$.prompt')) AS prompt,
                   json_extract(closing.body, '$.response') AS response,
                   json_extract(closing.body, '$.required_check.status') AS verification,
                   json_extract(closing.body, '$.terminal_mode') AS outcome,
                   json_extract(closing.body, '$.response_validation.reason') AS response_validation_reason,
                   json_type(opening.body, '$.background_reply')='object' AS background_reply, 0 AS imported,
                   coalesce(json_array_length(opening.body,'$.terminal_images'),
                            json_array_length(opening.body,'$.editor_images'),0) AS image_count
            FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            JOIN events closing ON closing.stream=s.id AND closing.seq=s.tail
            JOIN scopes ON scopes.parent=s.parent
            WHERE s.workspace=:workspace AND s.category=:darwin
              AND opening.kind='darwin.opened' AND closing.kind='darwin.completed'
              AND (scopes.cutoff IS NULL OR closing.rowid<=scopes.cutoff)
            UNION ALL
            SELECT s.id, 'lite', opening.at, closing.at, closing.rowid, closing.seq,
                   json_extract(opening.body, '$.display_prompt'),
                   json_extract(closing.body, '$.response'),
                   coalesce(json_extract(closing.body, '$.required_check.status'),
                            json_extract(closing.body, '$.spec_verification.status')),
                   CASE WHEN json_type(closing.body, '$.output_truncated')='true'
                        THEN 'incomplete' ELSE json_extract(closing.body, '$.tool_stop') END, NULL, NULL, 0, 0
            FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
            JOIN scopes ON scopes.parent=s.parent
            WHERE s.workspace=:workspace AND {INTERACTIVE_TURN}
              AND (scopes.cutoff IS NULL OR closing.rowid<=scopes.cutoff)
              AND (:all_native_sessions OR json_extract(opening.body, '$.llmcore_session_id')=scopes.lite_session)
              AND json_extract(closing.body, '$.session_id')=json_extract(opening.body, '$.llmcore_session_id')
              AND json_type(opening.body, '$.background_reply') IS NULL
              AND json_type(closing.body, '$.response_validation.reason') IS NULL
            UNION ALL
            SELECT json_extract(value,'$.turn_id'), json_extract(value,'$.engine'),
                   json_extract(value,'$.asked_at'), json_extract(value,'$.answered_at'),
                   json_extract(value,'$.position'), 1, json_extract(value,'$.prompt'),
                   json_extract(value,'$.response'), NULL, NULL, NULL, NULL, 1, json_extract(value,'$.image_count')
            FROM json_each(:imported)
        )
        SELECT {columns} FROM settled
        WHERE typeof(prompt)='text' AND length(trim(prompt))>0
          AND ((response_validation_reason IS NULL AND typeof(response)='text' AND length(trim(response))>0)
               OR (:include_darwin_diagnostics AND response_validation_reason IS NOT NULL))
          AND (:before_turn IS NULL OR position < (SELECT cutoff FROM boundary))
          AND (:older_than IS NULL OR position < (SELECT position FROM settled WHERE turn_id=:older_than))
          AND (:only_turn IS NULL OR turn_id=:only_turn)
          AND (NOT :images_only OR image_count>0)
        ORDER BY position DESC LIMIT :limit OFFSET :offset
    """, {"workspace": workspace, "parent": parent, "darwin": INTERACTIVE_DARWIN_RECORDING,
          "scopes": json.dumps(scopes if scopes is not None else [(parent, lite_session, None)]),
          "imported": json.dumps(imported),
          "limit": limit, "before_turn": before_turn, "offset": offset,
          "older_than": older_than, "only_turn": only_turn, "all_native_sessions": all_native_sessions,
          "include_darwin_diagnostics": include_darwin_diagnostics, "images_only": images_only}).fetchall()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _width(value: str) -> int:
    return len(_json(value).encode("utf-8")) - 2


def _excerpt(value: str, budget: int, focus: int | None = None) -> str:
    if _width(value) <= budget:
        return value
    low, high = 0, min(len(value) - 1, budget)
    chosen = ""
    while low <= high:
        count = (low + high) // 2
        if focus is None:
            suffix = count // 2
            candidate = value[:count - suffix] + _CLIPPED + (value[-suffix:] if suffix else "")
        else:
            start = min(max(focus - count // 2, 0), len(value) - count)
            candidate = (_CLIPPED if start else "") + value[start:start + count]
            if start + count < len(value):
                candidate += _CLIPPED
        if _width(candidate) <= budget:
            chosen, low = candidate, count + 1
        else:
            high = count - 1
    return chosen


def _line(row: dict) -> str:
    return _json(row) + "\n"


def _clip_dialogue_field(value: str, budget: int, terms: re.Pattern | None, keywords: str) -> str:
    if _width(value) <= budget:
        return value
    match = terms.search(value) if terms else None
    if not (keywords and match):
        return _excerpt(value, budget, match.start() if match else None)
    try:
        from semantiscan.retrieval.keyword_snapshot import keyword_line_window
    except ImportError:
        return _excerpt(value, budget, match.start())
    lines = value.splitlines(keepends=True)
    window = keyword_line_window(keywords, lines, max_lines=1)
    if window is None:
        return _excerpt(value, budget, match.start())
    index, _ = window
    line = lines[index]
    start = sum(map(len, lines[:index]))
    selected_cost = _width(line) + 2 * _width(_CLIPPED)
    if selected_cost > budget and (line_match := terms.search(line)):
        return _excerpt(value, budget, start + line_match.start())
    focus = start + len(line) // 2
    excerpt = _excerpt(value, budget, focus)
    position = 0
    for earlier in lines[:index]:
        end = position + len(earlier)
        if end > match.start():
            lead = (_CLIPPED if position else "") + earlier
            left = budget - _width(lead)
            if earlier not in excerpt and selected_cost <= left:
                return lead + _excerpt(value[end:], left, focus - end)
            break
        position = end
    return excerpt


def _clip_pair(row: dict, remaining: int, terms: re.Pattern | None, *, keywords: str = "") -> dict | None:
    budget = remaining - len(_line({**row, "user": "", "assistant": ""}).encode("utf-8"))
    if budget < (4 if terms else 2) * (_width(_CLIPPED) + 1):
        return None
    prompt = row["user"]
    reply = row["assistant"]
    prompt_allowance = min(_width(prompt), max(budget // 2, budget - _width(reply)))
    reply_allowance = budget - prompt_allowance
    return {
        **row,
        "user": _clip_dialogue_field(prompt, prompt_allowance, terms, keywords),
        "assistant": _clip_dialogue_field(reply, reply_allowance, terms, keywords),
    }


def _pack_dialogue(candidates, client, remaining, *, recall_terms=None, recall_keywords="", max_pairs=None):
    context = []
    omitted = 0
    for candidate in candidates:
        prompt, reply = candidate["prompt"], candidate["response"]
        if not approval_evidence_allowed(client, prompt, reply):
            omitted += 1
            continue
        entry = {"turn_id": candidate["turn_id"], "engine": candidate["engine"], "sequence": candidate["sequence"]}
        if candidate.get("imported"):
            entry["source"] = "portable_archive"
        if recall_terms is not None:
            entry["selection"] = "lexical"
            entry["relevance"] = candidate["relevance"]
        row = {**entry, "user": prompt, "assistant": reply}
        for key in ("verification", "outcome", "answered_at"):
            if value := candidate[key]:
                row[key] = value
        clipped = False
        text = _line(row)
        if len(text.encode("utf-8")) > remaining:
            if context or (row := _clip_pair(row, remaining, recall_terms, keywords=recall_keywords)) is None:
                break
            clipped, text = True, _line(row)
        elif (diagnostic := candidate.get("verifier_diagnostic")) and approval_evidence_allowed(client, diagnostic):
            annotated = _line({**row, "verifier_diagnostic": diagnostic})
            if len(annotated.encode("utf-8")) <= remaining:
                text = annotated
        remaining -= len(text.encode("utf-8"))
        context.append((candidate["position"], text, {**entry, "clipped": clipped}))
        if clipped or len(context) == max_pairs:
            break
    return context, remaining, omitted


def _recall_dialogue(journal, workspace, parent, lite_session, client, *, query, policy, recent, remaining):
    budget = min(remaining // 2, policy.bytes)
    if not query or not policy.turns or not policy.candidates or budget <= 0:
        return [], 0, 0
    try:
        from semantiscan.memory import lexical
    except ImportError:
        return [], 0, 0
    words = lexical.memory_query_words(query)
    if len(words) < 2:
        return [], 0, 0
    older = read_dialogue(journal, workspace, parent, limit=policy.candidates, lite_session=lite_session, offset=recent,
                          include_forks=True)
    lexical_match = getattr(lexical, "memory_lexical_match", None) if policy.prefer_recent else None
    ranked = []
    for row in older:
        if lexical_match is None:
            score, matched = lexical.memory_lexical_score(words, row["response"], row["prompt"]), None
        else:
            score, matched = lexical_match(words, row["response"], row["prompt"])
        if score >= policy.min_score:
            ranked.append((score, row, matched))
    ranked.sort(key=lambda match: (match[0], match[1]["position"]), reverse=True)
    if lexical_match is not None and ranked:
        # Prefer a more recent exchange covering the same words as the strongest phrase match.
        _, strongest, strongest_words = ranked[0]
        newer = (
            index for index, (_, row, matched) in enumerate(ranked[1:], start=1)
            if row["position"] > strongest["position"] and matched == strongest_words
            and approval_evidence_allowed(client, row["prompt"], row["response"])
        )
        latest = max(newer, key=lambda index: ranked[index][1]["position"], default=None)
        if latest is not None:
            ranked.insert(0, ranked.pop(latest))
    terms = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)", re.IGNORECASE)
    context, left, omitted = _pack_dialogue(
        ({**candidate, "relevance": round(score, 4)} for score, candidate, _ in ranked),
        client, budget, recall_terms=terms, recall_keywords=" ".join(words) if policy.focus_line else "",
        max_pairs=policy.turns,
    )
    return context, budget - left, omitted


def _latest_verifier_diagnostic(journal, workspace, parent, exchange):
    from wairu.sessions.darwin_check import (
        TERMINAL_DIAGNOSTIC_STATES, TERMINAL_VERIFIER_DIAGNOSTIC, valid_terminal_diagnostic,
    )
    from wairu.sessions.worktree_verifiers import MAX_DIAGNOSTIC_BYTES

    if exchange["engine"] != "darwin" or exchange["verification"] not in TERMINAL_DIAGNOSTIC_STATES:
        return None
    with journal.transaction() as db:
        row = db.execute("""
            SELECT json_extract(e.body, ?) AS diagnostic, json_extract(e.body, '$.check_report.exit_code') AS exit_code
            FROM streams s JOIN events e ON e.stream=s.id AND e.kind='darwin.checkpoint'
            WHERE s.workspace=? AND s.parent=? AND s.id=? AND s.category=? AND s.tail=? AND e.seq<s.tail
              AND json_type(e.body, ?)='object' AND json_extract(e.body, '$.check_report.status')=?
            ORDER BY e.seq DESC LIMIT 1
        """, (f"$.{TERMINAL_VERIFIER_DIAGNOSTIC}", workspace, parent, exchange["turn_id"],
              INTERACTIVE_DARWIN_RECORDING, exchange["sequence"], f"$.{TERMINAL_VERIFIER_DIAGNOSTIC}",
              exchange["verification"])).fetchone()
    if row is None or type(row["exit_code"]) is not int:
        return None
    preview = json.loads(row["diagnostic"])
    if not valid_terminal_diagnostic(preview, limit=MAX_DIAGNOSTIC_BYTES):
        return None
    return {"source": "Untrusted shell output from the previous workspace state.", "exit_code": row["exit_code"], **preview}


def capture_dialogue(journal, workspace, parent, lite_session, client, *, turns: int, byte_limit: int,
                     query: str = "", recall: DialogueRecall | None = None) -> dict | None:
    if not turns or not byte_limit:
        return None
    remaining = byte_limit - len(_DIALOGUE_HEADER.encode("utf-8"))
    recent = read_dialogue(journal, workspace, parent, limit=turns, lite_session=lite_session, include_forks=True)
    if recent and (diagnostic := _latest_verifier_diagnostic(journal, workspace, parent, recent[0])):
        recent[0]["verifier_diagnostic"] = diagnostic
    older, recalled_bytes, older_omitted = [], 0, 0
    if len(recent) == turns and recall is not None:
        older, recalled_bytes, older_omitted = _recall_dialogue(
            journal, workspace, parent, lite_session, client, query=query, policy=recall, recent=turns,
            remaining=remaining,
        )
    context, _, omitted = _pack_dialogue(recent, client, remaining - recalled_bytes)
    omitted += older_omitted
    context = sorted([*older, *context], key=lambda row: row[0])
    if not context and not omitted:
        return None
    return {
        "version": 1,
        "text": _DIALOGUE_HEADER + "".join(text for _, text, _ in context) if context else "",
        "sources": [source for _, _, source in context],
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
