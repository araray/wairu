"""Private, workspace-scoped provider observations for interactive Darwin turns."""

import asyncio
import json
import re
from dataclasses import dataclass

from wairu.sessions.darwin_native_timing import NATIVE_STREAM_TIMING, valid_native_stream_timing
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.provider_failure import format_provider_failure, valid_provider_failure
from wairu.sessions.trace_provider import valid_native_input
from wairu.sessions.usage import nonnegative_usd

DARWIN_ATTEMPTS = "darwin_usage"
_ATTEMPT = "provider.observed"
_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:@+\-]{0,255}")
_TRACE_IDENTITY = re.compile(r"[0-9a-f]{32}")
ATTEMPT_CHECKPOINT_FAILED = "attempt_checkpoint_failed"
FLY_ATTEMPTS = "darwin_model_attempts"
NATIVE_INPUT = "darwin_native_input"
INPUT_PREFLIGHT = "darwin_input_preflight"
_RECENT_ATTEMPTS = 16


def native_context_receipts(config: dict) -> bool:
    enabled = config.get("native_context_receipts", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.darwin].native_context_receipts must be a boolean.")
    return enabled


def phase_input_limit(config: dict) -> int:
    limit = config.get("max_phase_input_tokens", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("[wairu.darwin].max_phase_input_tokens must be a nonnegative integer.")
    return limit


def format_input_refusal(receipt: dict) -> str:
    return (f"The model request was not sent. Estimated native input was {receipt['input_tokens']:,} tokens "
            f"against a limit of {receipt['input_limit']:,}.")


@dataclass(frozen=True)
class DarwinAttempt:
    turn_id: str
    number: int
    recorded_at: str
    fields: dict


async def save_darwin_attempt(writer, number: int, record: dict) -> None:
    await writer.record(str(number), _ATTEMPT, _attempt_fields(record))


def ambiguous_darwin_provider_failure(failure):
    return valid_provider_failure(failure) and (
        failure["kind"] in {"transport_connection", "transport_timeout", "stream_unconfirmed"}
        or failure.get("status_source") == "stream"
    )


def format_darwin_attempt_failure(failure):
    detail = format_provider_failure(failure["diagnosis"])
    if failure.get("request_not_sent"):
        detail = "The model request was not sent. " + detail
    return f"Provider request #{failure['request_sequence']} · {detail}"


def _attempt_fields(record: dict) -> dict:
    # Keep typed metadata only. Provider errors and response bodies can carry secrets.
    fields = {}
    for key in ("provider", "configured_instance", "model"):
        if isinstance(value := record.get(key), str) and _IDENTITY.fullmatch(value) and "://" not in value:
            fields[key] = value
    if isinstance(phase := record.get("phase"), str) and re.fullmatch(r"[a-z_]{1,40}", phase):
        fields["phase"] = phase
    if (outcome := record.get("outcome")) in ("completed", "failed", "interrupted", "unconfirmed"):
        fields["outcome"] = outcome
    if valid_provider_failure(failure := record.get("failure")):
        fields["failure"] = failure
    if outcome == "failed" and record.get("request_not_sent") is True and ambiguous_darwin_provider_failure(failure):
        fields["request_not_sent"] = True
    for key in ("elapsed_ns", "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "cache_write_tokens",
                "cache_write_12h_tokens", "reasoning_tokens"):
        if type(value := record.get(key)) is int and 0 <= value < 2**63:
            fields[key] = value
    if fields.get("phase") == "think" and fields.get("outcome") == "completed":
        if type(count := record.get("native_proposal_count")) is int and 0 < count < 2**63:
            fields["native_proposal_count"] = count
    if "cache_write_in_prompt" in record and ((scope := record["cache_write_in_prompt"]) is None or type(scope) is bool):
        fields["cache_write_in_prompt"] = scope
    if (cost := nonnegative_usd(record.get("cost"))) is not None:
        fields["cost"] = cost
    if (fee := nonnegative_usd(record.get("reported_cost_usd"))) is not None:
        fields["reported_cost_usd"] = fee
    trace = record.get("trace")
    if (
        isinstance(trace, dict) and trace.keys() == {"run", "request", "ordinal"}
        and all(isinstance(trace[key], str) and _TRACE_IDENTITY.fullmatch(trace[key]) for key in ("run", "request"))
        and type(trace["ordinal"]) is int and 0 < trace["ordinal"] < 2**63
    ):
        fields["trace"] = trace.copy()
    return fields


def attempt_budget_cost(record: dict) -> float | None:
    """Use one amount per attempt, preferring the provider's USD fee."""
    fee = nonnegative_usd(record.get("reported_cost_usd"))
    return fee if fee is not None else nonnegative_usd(record.get("cost"))


def attempt_total_tokens(record: dict) -> int:
    total = record.get("total_tokens")
    if type(total) is int and 0 < total < 2**63:
        return total
    return sum(value for key in ("prompt_tokens", "completion_tokens")
               if type(value := record.get(key)) is int and 0 <= value < 2**63)


def attempt_has_token_counts(record: dict) -> bool:
    return any(type(value := record.get(key)) is int and 0 <= value < 2**63
               for key in ("prompt_tokens", "completion_tokens", "total_tokens"))


def read_fly_attempts(extra: dict, workspace: str, session_id: str) -> dict | None:
    """Validate the saved attempt window without changing its observed outcomes."""
    saved = extra.get(FLY_ATTEMPTS)
    if saved is None:
        return None
    error = "Invalid Darwin model checkpoint. Resume in the original workspace and session."
    if (not isinstance(saved, dict) or saved.keys() != {"version", "workspace", "session", "started", "unmetered", "recent"}
            or (saved["version"], saved["workspace"], saved["session"]) != (1, workspace, session_id)):
        raise ValueError(error)
    started, unmetered, recent = (saved[key] for key in ("started", "unmetered", "recent"))
    if (type(started) is not int or type(unmetered) is not int or not 0 <= unmetered <= started < 2**63
            or not isinstance(recent, list) or len(recent) != min(started, _RECENT_ATTEMPTS)):
        raise ValueError(error)
    for number, row in enumerate(recent, started - len(recent) + 1):
        if not isinstance(row, dict) or type(row.get("number")) is not int or row["number"] != number:
            raise ValueError(error)
        outcome = row.get("outcome")
        fields = _attempt_fields(row)
        if outcome == "started" and number == started:
            fields["outcome"] = outcome
        if "outcome" not in fields or row != {"number": number, **fields}:
            raise ValueError(error)
    return saved


class FlyDarwinAttempts:
    """Checkpoint each adapter start and its observed usage under the Fly lease."""

    def __init__(self, manager, workspace, session_id, extra=None, *, engine="darwin", recorded_turn=False):
        self._manager = manager
        self._engine = engine
        self.recorded_turn = recorded_turn
        self._lock = asyncio.Lock()
        self._identity = {"version": 1, "workspace": str(workspace.resolve()), "session": session_id}
        self._snapshot = {**self._identity, "started": 0, "unmetered": 0, "recent": []}
        saved = read_fly_attempts(extra or {}, self._identity["workspace"], session_id)
        if saved is None:
            return
        self._snapshot = saved
        if saved["recent"] and saved["recent"][-1]["outcome"] == "started":
            self._snapshot = {**saved, "recent": [
                *saved["recent"][:-1], {**saved["recent"][-1], "outcome": "unconfirmed"},
            ]}

    @property
    def started(self) -> int:
        return self._snapshot["started"]

    @property
    def unmetered(self) -> int:
        return self._snapshot["unmetered"]

    async def begin(self, provider, model, *, instance, phase, trace=None, extra=None, before_insert=None) -> int:
        from wairu.sessions.darwin_stream import DarwinStop

        async with self._lock:
            recent = self._snapshot["recent"]
            if recent and recent[-1]["outcome"] == "started":
                raise DarwinStop(ATTEMPT_CHECKPOINT_FAILED, "A different Darwin model attempt is still active.")
            number = self.started + 1
            fields = _attempt_fields({
                "provider": provider, "model": model, "configured_instance": instance, "phase": phase, "trace": trace,
            })
            row = {"number": number, **fields, "outcome": "started"}
            recent = [*recent, row][-_RECENT_ATTEMPTS:]
            await self._save({**self._snapshot, "started": number, "unmetered": self.unmetered + 1, "recent": recent},
                             extra=extra, before_insert=before_insert)
            return number

    async def finish(self, number, record, *, extra=None, before_insert=None, recovering=False):
        from wairu.sessions.darwin_stream import DarwinStop

        async with self._lock:
            recent = self._snapshot["recent"]
            open_outcomes = {"started", "unconfirmed", "interrupted", "failed"} if recovering else {"started"}
            if not recent or recent[-1]["number"] != number or recent[-1]["outcome"] not in open_outcomes:
                raise DarwinStop(ATTEMPT_CHECKPOINT_FAILED, "Could not match the Darwin model attempt to its checkpoint.")
            fields = _attempt_fields(record)
            tokens = attempt_total_tokens(record)
            cost = attempt_budget_cost(fields)
            row = {**recent[-1], "outcome": "unconfirmed", **fields}
            if (stream := record.get(NATIVE_STREAM_TIMING)) is not None:
                timing = {**stream, "attempt": number}
                if valid_native_stream_timing(timing, row):
                    extra = {**(extra or {}), NATIVE_STREAM_TIMING: timing}
            if valid_native_input(estimate := record.get("native_input")):
                extra = {**(extra or {}), NATIVE_INPUT: {"attempt": number, "estimate": estimate}}
            refusal = record.get("input_refusal")
            if refusal is not None:
                extra = {**(extra or {}), INPUT_PREFLIGHT: {"attempt": number, "rejection": refusal}}
            unmetered = self.unmetered - (attempt_has_token_counts(record) or cost is not None or refusal is not None)
            snapshot = {**self._snapshot, "unmetered": unmetered, "recent": [*recent[:-1], row]}
            await self._save(snapshot, tokens=tokens, cost=cost or 0.0, extra=extra, before_insert=before_insert)

    async def _save(self, snapshot, *, tokens=0, cost=0.0, extra=None, before_insert=None):
        from wairu.sessions.darwin_stream import DarwinStop
        from wairu.sessions.turn_steering import SteeringAdvanced

        try:
            await self._manager.checkpoint(
                session_id=self._identity["session"],
                extra={**(extra or {}), "execution_engine": self._engine, FLY_ATTEMPTS: snapshot},
                tokens_used=tokens, cost_usd=cost,
                **({"before_insert": before_insert} if before_insert is not None else {}),
            )
        except SteeringAdvanced:
            raise
        except Exception as exc:
            raise DarwinStop(ATTEMPT_CHECKPOINT_FAILED, "Could not save the Darwin model attempt checkpoint.") from exc
        self._snapshot = snapshot


def read_darwin_attempt_page(journal, workspace, parent, turn_id=None, *, before=None, limit=12):
    """Read a page from one saved turn. Event sequences are attempt numbers."""
    if type(limit) is not int or not 1 <= limit <= 50 or (before is not None and (type(before) is not int or before < 1)):
        raise ValueError("Use a page size from 1 to 50 and a positive attempt number.")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            selected = db.execute("""
                SELECT id, tail FROM streams WHERE workspace=? AND parent=? AND category=?
                    AND (? IS NULL OR id=?) ORDER BY created DESC, id LIMIT 1
            """, (workspace, parent, DARWIN_ATTEMPTS, turn_id, turn_id)).fetchone()
            if selected is None:
                return None
            count = selected["tail"]
            if before is not None and before > count + 1:
                raise ValueError("The attempt number is ahead of this Darwin turn.")
            rows = db.execute("""
                SELECT seq, body FROM events WHERE stream=? AND seq<? AND kind=? ORDER BY seq DESC LIMIT ?
            """, (selected["id"], before or count + 1, _ATTEMPT, limit + 1)).fetchall()
    except (FileNotFoundError, UninitializedJournal):
        return None
    records = [(row["seq"], _attempt_fields(json.loads(row["body"]))) for row in rows[:limit]]
    return selected["id"], count, records, records[-1][0] if len(rows) > limit else None


def read_darwin_turn_summary(journal, workspace, parent):
    """Read the latest saved turn's entire attempt cohort in one snapshot.

    Selection matches read_darwin_attempt_page, but without a page limit so
    the summary covers every saved attempt, not just the newest window.
    """
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            selected = db.execute("""
                SELECT id, tail FROM streams WHERE workspace=? AND parent=? AND category=?
                    ORDER BY created DESC, id LIMIT 1
            """, (workspace, parent, DARWIN_ATTEMPTS)).fetchone()
            if selected is None:
                return None
            records = darwin_attempts_in(db, selected["id"])
    except (FileNotFoundError, UninitializedJournal):
        return None
    return selected["id"], selected["tail"], records


def darwin_attempts_in(db, turn_id):
    rows = db.execute("SELECT body FROM events WHERE stream=? AND kind=? ORDER BY seq", (turn_id, _ATTEMPT))
    return [_attempt_fields(json.loads(row["body"])) for row in rows]


def conversation_darwin_attempts(journal, workspace, parent, *, instance=None, limit=12):
    """Read the latest saved attempts across this conversation's Darwin turns."""
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Invalid provider attempt history limit")
    try:
        with journal.transaction() as db:
            rows = db.execute("""
                SELECT s.id, e.seq, e.at, e.body FROM streams s JOIN events e ON e.stream=s.id
                WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
                  AND (? IS NULL OR coalesce(json_extract(e.body,'$.configured_instance'),
                                              json_extract(e.body,'$.provider'))=?)
                ORDER BY e.rowid DESC LIMIT ?
            """, (workspace, parent, DARWIN_ATTEMPTS, _ATTEMPT, instance, instance, limit))
            return [DarwinAttempt(row["id"], row["seq"], row["at"], _attempt_fields(json.loads(row["body"])))
                    for row in rows]
    except (FileNotFoundError, UninitializedJournal):
        return []
