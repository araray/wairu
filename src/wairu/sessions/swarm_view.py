"""Bounded presentation of the workspace's verified swarm roster."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from wairu.sessions.council_blind import completed_finding
from wairu.sessions.journal import JournalWriter, UninitializedJournal, UnknownJournalStream, default_journal
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.swarm_peer_groups import read_peer_group
from wairu.sessions.swarm_evidence import format_nested_read_targets, read_evidence_summary
from wairu.sessions.swarm_receipts import operator_settlement_command, operator_settlement_offer, read_swarm
from wairu.sessions.swarm_required_paths import partial_writer_waits_for_owner, settled_partial_cutoff
from wairu.sessions.swarm_retry import (
    SAVED_ACCOUNTING_REPLY,
    SAVED_ARGUMENT_REPAIR,
    SAVED_CAPACITY_REQUEST,
    SAVED_CONTEXT_PREFLIGHT,
    SAVED_DARWIN_PHASE,
    SAVED_DARWIN_TURN,
    SAVED_PROVIDER_RETRY,
    SAVED_DRAFT_CHECK,
    SAVED_DRAFT_FEEDBACK,
    SAVED_DRAFT_REPAIR,
    SAVED_FINDING_CHECK,
    SAVED_FOCUSED_EDIT_REMINDER,
    SAVED_READ_CHECK,
    SAVED_READ_FEEDBACK,
    SAVED_SYNTHESIS,
    SAVED_TOOL_REQUEST,
    SAVED_WORKER_COMPACTION,
    SAVED_WORKER_OPENING,
    SAVED_WORKER_TURN,
    SAVED_WORKTREE_FEEDBACK,
    batch_retries,
    coordinator_available,
    fresh_reader_reason,
    needs_replay_authority,
    retry_candidate,
    settled_missing_edit,
    settled_tool_rejection,
)
from wairu.sessions.swarm_worktrees import MISSING_REQUIRED_EDIT
from wairu.sessions.usage import format_estimated_cost, format_reported_fees, nonnegative_usd

SWARM_VIEW = "wairu.swarm.view.v1"
SWARM_RESULT_READ = "swarm.result.page"
_RESULT_SCHEMA = "wairu.swarm.result.page.v1"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_RESULT_PAGE_CHARS = 1800
_SAVED_BOUNDARIES = {
    SAVED_CAPACITY_REQUEST: "saved request never dispatched",
    SAVED_CONTEXT_PREFLIGHT: "context refused before send",
    SAVED_PROVIDER_RETRY: "approved retry pending",
    SAVED_TOOL_REQUEST: "saved tool request", SAVED_SYNTHESIS: "final answer pending",
    SAVED_ARGUMENT_REPAIR: "tool argument correction pending",
    SAVED_FOCUSED_EDIT_REMINDER: "native edit reminder pending",
    SAVED_READ_CHECK: "required reads pending",
    SAVED_READ_FEEDBACK: "saved read feedback",
    SAVED_WORKTREE_FEEDBACK: "saved worktree feedback",
    SAVED_FINDING_CHECK: "required findings pending",
    SAVED_DRAFT_CHECK: "draft check pending",
    SAVED_DRAFT_FEEDBACK: "draft feedback pending",
    SAVED_DRAFT_REPAIR: "checked draft repair pending",
    SAVED_DARWIN_PHASE: "Darwin phase saved",
    SAVED_DARWIN_TURN: "Darwin turn settled",
    SAVED_WORKER_COMPACTION: "compacted context saved",
    SAVED_WORKER_OPENING: "worker turn saved before dispatch",
    SAVED_WORKER_TURN: "worker turn settled",
}
SWARM_BATCH_PAGE_SIZE = 24


def read_swarm_batch_page(
    journal, workspace: str, before: tuple[str, str] | str | None = None, *, prefix: str = "", parent: str | None = None,
) -> list[dict]:
    """List saved admissions in one checkout without replaying worker results."""
    try:
        with journal.transaction() as db:
            if isinstance(before, str):
                anchor = db.execute(
                    "SELECT created, id FROM streams WHERE id=? AND workspace=? AND category='swarm' "
                    "AND (? IS NULL OR parent=?)",
                    (before, workspace, parent, parent),
                ).fetchone()
                if anchor is None:
                    raise ValueError("The batch after --before is unavailable in this workspace.")
                before = (anchor["created"], anchor["id"])
            params = [workspace, parent, parent]
            older = matching = ""
            if before is not None:
                created, batch = before
                older = "AND (s.created < ? OR (s.created = ? AND s.id > ?))"
                params.extend((created, created, batch))
            if prefix:
                matching = "AND substr(s.id, 1, length(?)) = ?"
                params.extend((prefix, prefix))
            rows = db.execute(f"""
                SELECT s.id, s.created,
                       substr(json_extract(opening.body,'$.description'),1,256) AS description,
                       json_array_length(opening.body,'$.items') AS members,
                       CASE WHEN latest.kind='batch.closed' THEN json_extract(latest.body,'$.state') END AS settled
                FROM streams s
                JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='batch.opened'
                JOIN events latest ON latest.stream=s.id AND latest.seq=(
                    SELECT e.seq FROM events e WHERE e.stream=s.id
                        AND e.kind IN ('batch.opened','batch.resumed','batch.closed')
                    ORDER BY e.seq DESC LIMIT 1
                )
                WHERE s.workspace=? AND s.category='swarm' AND (? IS NULL OR s.parent=?) {older} {matching}
                ORDER BY s.created DESC,s.id LIMIT ?
            """, (*params, SWARM_BATCH_PAGE_SIZE + 1)).fetchall()
    except (FileNotFoundError, UninitializedJournal):
        if isinstance(before, str):
            raise ValueError("The batch after --before is unavailable in this workspace.") from None
        return []
    return [dict(row) for row in rows]


def read_swarm_member_labels(journal, workspace: str, batch: str, prefix: str) -> list[tuple[str, str]]:
    """Read matching worker ordinals and assignment labels from the admission."""
    try:
        with journal.transaction() as db:
            rows = db.execute("""
                SELECT item.key + 1 AS ordinal, substr(item.value, 1, 160) AS assignment
                FROM streams s
                JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='batch.opened'
                JOIN json_each(opening.body, '$.items') item
                WHERE s.id=? AND s.workspace=? AND s.category='swarm'
                    AND item.type='text' AND CAST(item.key + 1 AS TEXT) LIKE ?
                ORDER BY ordinal LIMIT ?
            """, (batch, workspace, prefix + "%", SWARM_BATCH_PAGE_SIZE)).fetchall()
    except (FileNotFoundError, UninitializedJournal):
        return []
    return [(str(row["ordinal"]), clip_swarm_text(" ".join(row["assignment"].split()), 64)) for row in rows]


def swarm_batch_label(row: dict, *, full_id: bool = False) -> str:
    description = clip_swarm_text(" ".join(str(row["description"] or "Review swarm").split()), 40)
    state = clip_swarm_text(str(row["settled"] or "unsettled"), 16)
    members = row["members"] or 0
    count = "1 worker" if members == 1 else f"{members} workers"
    if full_id:
        return f"{description} · {row['id']} · {count} · {state}"
    return f"{description} · {count} · {state} · {row['id'][:8]}"



PROVIDER_SLOT_HELD = "provider slot held"
BETWEEN_PROVIDER_SLOTS = "between provider slots"


def provider_scheduling_label(state: str) -> str:
    # Keep the existing watch JSON state for clients of the scheduling projection.
    return PROVIDER_SLOT_HELD if state == "request active" else state


def _provider_activity(roster: dict, now: float) -> dict[int, tuple[str, str]]:
    activity = {}
    budget_activity = {}
    paused = roster.get("dispatch_paused_at") is not None
    for route in roster.get("routes", ()):
        target = f"{route['provider']}/{route['model']}"
        account_until = route.get("account_capacity", {}).get("blocked_until", 0.0)
        probe_after = route.get("overload", {}).get("probe_after", 0.0)
        wait = math.ceil(max(route["blocked_until"], account_until) - now)
        if wait > 0:
            if account_until > route["blocked_until"]:
                label = detail = "account cooldown"
            elif probe_after == route["blocked_until"]:
                label = detail = "overload cooldown"
            else:
                label, detail = "provider cooldown", "cooldown"
            waiting = (label, f"{target} · {detail} ends in {wait}s")
        elif probe_after:
            waiting = ("waiting for overload probe", target)
        else:
            waiting = ("waiting for provider", target)
        for field, status in (
            ("queued_members", waiting),
            ("held_members", ("dispatch held", target)),
            ("active_members", ("request active", target)),
        ):
            for ordinal in route.get(field, ()):
                activity[ordinal] = status
        for waiter in route.get("peer_budget_waiters", ()):
            if paused:
                budget_activity[waiter["member"]] = ("dispatch held", target)
                continue
            denial = waiter["denial"]
            required, available = (format_usd(denial[key]) for key in ("required_nusd", "available_nusd"))
            budget_activity[waiter["member"]] = (
                "waiting for budget", f"{target} · needs {required} reserved · {available} available when the wait began",
            )
    activity.update(budget_activity)
    return activity


def format_swarm_progress(roster: dict) -> str:
    """Show the current generation's activity and its settled siblings."""
    generation = roster["generation"]
    members = roster["members"]
    activity = _provider_activity(roster, time.time())
    states = Counter()
    for member in members:
        state = member["state"]
        pending = state in {"started", "queued", "saved tool request", "stop_requested"}
        if state in {"started", "failed"} and member.get("dispatch_state") == SAVED_ACCOUNTING_REPLY:
            state = SAVED_ACCOUNTING_REPLY
        elif pending and member.get("generation", 1) != generation:
            state = "unconfirmed"
        elif state == "started" and roster.get("state", "open") != "open":
            state = ("pool input refusal saved" if member.get("pool_input_preflight")
                     else _SAVED_BOUNDARIES.get(member.get("dispatch_state"), "unconfirmed"))
        elif state == "started":
            scheduled = activity.get(member.get("ordinal"))
            if member.get("retained_completion") or member.get("result_settlement_pending"):
                state = "awaiting result publication"
            elif scheduled:
                state = provider_scheduling_label(scheduled[0])
            elif roster.get("dispatch_control"):
                state = BETWEEN_PROVIDER_SLOTS
        if state == "failed" and (member.get("result") or {}).get("timed_out") is True:
            state = "route_queue_timeout" if member.get("dispatch_state") == SAVED_CAPACITY_REQUEST else "timed_out"
        states[state] += 1
    title = "Swarm" if generation == 1 else f"Swarm g{generation}"
    parts = [title, f"{states['completed']}/{len(members)} completed"]
    if roster.get("state") == "timed_out":
        parts.append("generation deadline reached")
    if roster.get("dispatch_paused_at") is not None:
        parts.append("dispatch paused")
    for count, label in (
        (states["started"], "running"),
        (states[BETWEEN_PROVIDER_SLOTS], BETWEEN_PROVIDER_SLOTS),
        (states[PROVIDER_SLOT_HELD], PROVIDER_SLOT_HELD if states[PROVIDER_SLOT_HELD] == 1 else "provider slots held"),
        (states["waiting for provider"], "waiting for provider"),
        (states["waiting for budget"], "waiting for budget"),
        (states["provider cooldown"], "in provider cooldown"),
        (states["account cooldown"], "in account cooldown"),
        (states["overload cooldown"], "in overload cooldown"),
        (states["waiting for overload probe"], "waiting for overload probe"),
        (states["dispatch held"], "held before dispatch"),
        (states["queued"] + sum(states[label] for label in _SAVED_BOUNDARIES.values()), "queued"),
        (states[SAVED_ACCOUNTING_REPLY], "awaiting saved reply recovery"),
        (states["awaiting result publication"], "awaiting result publication"),
        (states["stop_requested"], "stopping"),
        (states["failed"], "failed"),
        (states["route_queue_timeout"], "timed out in the route queue"),
        (states["timed_out"], "timed out"),
        (states["cancelled"], "cancelled"),
        (states["stop_unconfirmed"] + states["unconfirmed"], "unconfirmed"),
    ):
        if count:
            parts.append(f"{count} {label}")
    return " · ".join(parts)


@dataclass(frozen=True)
class ActiveSwarmProgress:
    revision: tuple[str, int, int]
    roster: dict
    recheck_at: float | None


def read_swarm_roster(journal, workspace, batch, *, include_result_sequences=False) -> dict:
    from wairu.sessions.swarm_watch import observe_swarm_workers

    roster = read_swarm(journal, workspace, batch, include_result_sequences=include_result_sequences)
    roster["retry_requests"] = batch_retries(journal, workspace, batch)
    if group := roster.get("peer_group"):
        roster["peer_wake_grants"] = read_peer_group(
            journal, workspace, roster["session_id"], group,
        )["wake_grants"]
    if any(m["state"] in {"queued", "failed", "started"} for m in roster["members"]):
        roster["retry_available"] = coordinator_available(journal, workspace, batch)
    if budget_id := roster.get("budget_id"):
        try:
            balance = BudgetLedger(journal, workspace).status(budget_id)
            roster["budget_detail"] = (
                f"Budget {budget_id} · {format_usd(balance['available'])} available · "
                f"{format_usd(balance['held'])} held · {format_usd(balance['settled'])} settled"
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            roster["budget_detail"] = f"Budget {budget_id} unavailable: {exc}"
    activity = observe_swarm_workers(journal, workspace, roster)
    roster["live_worker_observation"] = activity["coordinator_active"] and activity["observation"] == "observed"
    if workers := activity["workers"]:
        roster["worker_activity"] = workers if activity["coordinator_active"] else {
            ordinal: {**row, "historical": True} for ordinal, row in workers.items()
        }
    for member in roster["members"]:
        for field in ("read_coverage", "finding_progress"):
            if current := activity.get(field, {}).get(member["ordinal"]):
                member[field] = current
    return roster


def _summary(record: dict, *, include_output=True) -> str:
    result = record.get("result") or {}
    lines = []
    if result.get("timed_out") is True:
        lines.append("Reviewer timed out")
    elif record.get("state") == "started" and (deadline := record.get("deadline")):
        lines.append(f"Reviewer deadline {datetime.fromtimestamp(deadline, timezone.utc).isoformat(timespec='seconds')}")
    if profile := record.get("worker_profile"):
        lines.append(f"Worker profile {profile}")
    if role := record.get("role"):
        if persona := role.get("persona"):
            name = _CONTROL.sub("", " ".join(persona["name"].split()))
            lines.append(f"Persona {name} · revision {persona['revision']}")
        lines.append(f"Role {role['id']} · {role['name']} {role['version']} · {role['layer']}")
        if readers := role.get("reader_tools"):
            lines.append("Readers · " + ", ".join(readers))
        lines.append(f"Role SHA256 {role['sha256']}")
        lines.append(f"System SHA256 {role['system_sha256']}")
    if worktree := record.get("worktree"):
        retirement = worktree.get("retirement") or {}
        if retirement.get("state") == "retire_pending":
            lines.append(f"Retirement pending · request #{retirement['request_seq']}")
        elif retirement.get("state") == "retired":
            lines.extend((f"Retired worktree · request #{retirement['request_seq']}", f"Retained commit {retirement['head']}"))
        if handoff := worktree.get("handoff"):
            state = handoff["state"].replace("_", " ")
            lines.append(f"Handoff {handoff['id'][:8]} · {state}")
        verification = worktree.get("verification_round")
        if verification:
            round_label = f"Verifier round {verification['round'][:8]} · {verification['state']}"
            checks = verification["checks"]
            if len(checks) == 1:
                check = checks[0]
                receipt = f" · #{check['seq']}" if "seq" in check else ""
                round_label += f" · {check['name']}{receipt}"
            lines.append(round_label)
        review = worktree.get("review")
        policy = worktree.get("reviewer_profile")
        if review:
            lines.append(f"Review #{review['seq']} · {review['decision']}")
            shown_receipts = (
                [check["seq"] for check in checks if "seq" in check]
                if verification and review.get("verification_round") == verification["round"] else []
            )
            if (receipts := review.get("verifications")) and receipts != shown_receipts:
                lines.append("Verifier receipts " + ", ".join(f"#{seq}" for seq in receipts))
            if branch := review.get("published_branch"):
                lines.extend(("Prepared branch", branch))
            if council := review.get("council"):
                voter = f" · {council['seat']}" if "seat" in council else ""
                label = f"Council advice · {policy['name']} ·" if policy else "Council advice"
                lines.append(f"{label} {council['id']} · memo #{council['seq']}{voter}")
        elif retirement.get("state") != "retired":
            lines.append("Awaiting worktree review")
            if policy:
                lines.append(f"Reviewer profile {policy['name']} · {policy['sha256'][:8]}")
        if verification and len(checks) > 1:
            for check in checks:
                receipt = f" · #{check['seq']}" if "seq" in check else ""
                lines.append(f"{check['name']} · {check['state']}{receipt}")
        lines.extend((
            f"Worktree {worktree['assignment']} · {worktree['path']}",
            f"Pinned base {worktree['base']}",
            "Owned paths " + ", ".join(worktree["owned_paths"]),
            f"wairu worktree show {worktree['assignment']}",
        ))
        if checkpoint := worktree.get("checkpoint"):
            lines.append(f"Continuation head {checkpoint['head']}")
        if result.get("worktree_checkpoint"):
            lines.append("Worktree sealed for a follow-up")
        if edits := result.get("required_edits"):
            from wairu.sessions.required_edits import required_edit_notice

            lines.append(required_edit_notice(edits))
            if retained := edits.get("retained"):
                lines.append("Verified edits retained from the previous assignment · "
                             + json.dumps([edit["path"] for edit in retained], ensure_ascii=True))
        elif record.get("required_edit"):
            lines.append("Delivery requires a recorded worktree edit")
        if (writes := result.get("worktree_writes")) is not None:
            lines.append(f"Confirmed worktree write operations · {writes}")
        if review:
            lines.append(f"Reviewed base {review['base']}")
            lines.append(f"Reviewed head {review['head']}")
    if service := result.get("last_service"):
        lines.append(f"Last service {service.get('provider') or '?'}/{service.get('model') or '?'}")
        if (instance := service.get("configured_instance")) and instance != service.get("provider"):
            lines.append(f"Configured instance {instance}")
        if reported := service.get("reported_model"):
            lines.append(f"Provider reported {reported}")
    if waits := result.get("budget_waits"):
        lines.append(f"Shared budget waits · {waits:,} · {result['budget_wait_ms'] / 1000:.2f}s")
    if spending := record.get("pool_spending"):
        recent = spending["recent"][-5:]
        lines.append(f"Pool attempts {spending['attempt_count']} · held {format_usd(spending['held_nusd'])}")
        for attempt in recent:
            lines.append(f"Generation {attempt['generation']} · {attempt['instance']}/{attempt['model']} · {attempt['state']}")
        if omitted := spending["attempt_count"] - len(recent):
            lines.append(f"Earlier attempts {omitted} · see budget history")
    for msg in record.get("sent_messages", []):
        target = msg.get("worker_id") or f"member {msg['member']}"
        if wake := msg.get("wake_id"):
            lines.append(f"Wake request {wake} for {target} · {msg['state']}")
            if msg.get("sequence"):
                lines.append(f"Message {msg['sequence']} · parked target {msg['wake_origin']}"
                             f" · generation {msg['wake_origin_generation']}")
            if msg.get("detail"):
                lines.append(msg["detail"])
        else:
            lines.append(f"Sent {msg['sequence']} to {target} · {msg['state']}")
        if msg.get("batch_id"):
            lines.append(f"Target {msg['batch_id']}/{msg['member']} · generation {msg['target_generation']}")
        if broadcast := msg.get("broadcast_id"):
            lines.append(f"Peer broadcast {broadcast}")
    for msg in record.get("messages", []):
        attempts = ", ".join(f"g{a['generation']} {a['state']}" for a in msg["attempts"])
        source = msg.get("source")
        origin = (source.get("worker_id") or f"member {source['member']}") if source else "operator"
        identity = msg.get("client_message_id", msg["message_id"])
        lines.append(f"Message {msg['sequence']} · from {origin} · {identity} · {msg['state']}" +
                     (f" · {attempts}" if attempts else ""))
        if "worker_id" in msg:
            lines.append(f"Addressed {msg['worker_id']} at {msg['target']}")
        if "wake_id" in msg:
            lines.append(f"Wake request {msg['wake_id']}")
        if broadcast := msg.get("broadcast_id"):
            lines.append(f"Peer broadcast {broadcast}")
        if source and source.get("batch_id"):
            lines.append(f"Sender {source['batch_id']}/{source['member']} · generation {source['generation']}")
    if include_output:
        if usage := _worker_cost_summary(result):
            lines.append(usage)
        lines.extend(text[:2000] for text in (result.get("summary"), result.get("error")) if text)
    return "\n".join(lines)


def _read_detail(batch, attempt, ordinal):
    lines = []
    if coverage := attempt.get("read_coverage"):
        from wairu.sessions.swarm_watch import format_read_coverage

        lines.append(format_read_coverage(coverage))
    elif evidence := (attempt.get("result") or {}).get("read_evidence"):
        summary = read_evidence_summary(evidence)
        lines.append(f"Required reads · {summary['covered']}/{summary['total']} ranges verified")
    if findings := attempt.get("finding_progress"):
        from wairu.sessions.swarm_watch import format_finding_progress

        lines.append(format_finding_progress(findings))
    if counts := attempt.get("file_reads"):
        lines.extend((
            f"File reads · {counts['confirmed']} confirmed · {counts['unconfirmed']} unconfirmed\n"
            f"/council reads {batch} --member {ordinal} --generation {attempt.get('generation', 1)}",
        ))
    return "\n".join(lines)


def clip_swarm_text(text: str, maximum: int) -> str:
    safe = _CONTROL.sub("", text).encode("utf-8", errors="replace")
    if len(safe) <= maximum:
        return safe.decode("utf-8")
    return safe[:maximum - 4].decode("utf-8", errors="ignore") + " …"


@dataclass(frozen=True)
class WorkerResultRef:
    batch: str
    ordinal: int
    generation: int
    receipt: int

    def coordinates(self) -> dict:
        return {"batch_id": self.batch, "member": self.ordinal, "generation": self.generation, "receipt": self.receipt}

    def command(self, page: int, prefix: str) -> str:
        return (f"{prefix} result {self.batch} {self.ordinal} --generation {self.generation} "
                f"--receipt {self.receipt} --page {page}")

    def draft_selector(self) -> str:
        return f"{self.batch}/{self.ordinal}@{self.generation}#{self.receipt}"


@dataclass(frozen=True)
class WorkerResultPage:
    ref: WorkerResultRef
    state: str
    number: int
    count: int
    text: str
    usage_detail: str = ""
    verified_draft: dict | None = None
    worktree_writes: int | None = None
    owner_only: bool = False

    @property
    def label(self) -> str:
        return f"Result #{self.ref.receipt} · page {self.number}/{self.count}"

    def record(self) -> dict:
        return {"schema": _RESULT_SCHEMA, **self.ref.coordinates(), "state": self.state,
                "page": self.number, "page_count": self.count, "text": self.text,
                **({"results_audience": "owner"} if self.owner_only else {}),
                **({"usage_detail": self.usage_detail} if self.usage_detail else {}),
                **({"verified_draft": self.verified_draft} if self.verified_draft is not None else {}),
                **({"worktree_writes": self.worktree_writes} if self.worktree_writes is not None else {})}

    @property
    def display_text(self) -> str:
        from wairu.sessions.swarm_draft_checks import format_verified_draft

        evidence = (f"{format_verified_draft(self.verified_draft)}\nVerified draft selector · {self.ref.draft_selector()}"
                    if self.verified_draft is not None else "")
        writes = (f"Confirmed worktree write operations · {self.worktree_writes}"
                  if self.worktree_writes is not None else "")
        summary = f"Worker summary\n{self.text}" if evidence or writes else self.text
        audience = "Owner-only finding" if self.owner_only else ""
        return "\n\n".join(filter(None, (audience, evidence, writes, self.usage_detail, summary)))

    def quote(self) -> str:
        """Quote the reviewed page as evidence in an operator's draft."""
        if self.owner_only:
            raise ValueError("Owner-only findings are available for inspection. Select a shared finding to draft.")
        ref = self.ref
        header = (f"Saved swarm finding · batch {ref.batch} · member {ref.ordinal} · generation {ref.generation} "
                  f"· receipt {ref.receipt} · page {self.number}/{self.count}")
        return "\n".join([header, *(f"> {line}" for line in self.text.split("\n"))])


def decode_worker_result_page(data: dict, ref: WorkerResultRef, page: int) -> WorkerResultPage:
    expected = {"schema": _RESULT_SCHEMA, **ref.coordinates(), "page": page}
    if (not isinstance(data, dict) or any(type(data.get(key)) is not type(value) or data[key] != value
                                          for key, value in expected.items())
            or type(data.get("page_count")) is not int or not page <= data["page_count"]
            or not isinstance(data.get("state"), str) or data["state"] not in {"completed", "failed", "cancelled", "stop_unconfirmed"}
            or not isinstance(data.get("text"), str) or not 1 <= len(data["text"]) <= _RESULT_PAGE_CHARS
            or _CONTROL.search(data["text"])):
        raise ValueError("The host returned a different worker result page.")
    usage = data.get("usage_detail", "")
    if (not isinstance(usage, str) or len(usage) > 320 or _CONTROL.search(usage)
            or "\n" in usage or "\t" in usage or (usage and page != 1)):
        raise ValueError("The host returned invalid worker usage details.")
    verdict = data.get("verified_draft")
    if "verified_draft" in data:
        from wairu.sessions.swarm_draft_checks import valid_verified_draft

        if page != 1 or data["state"] != "completed" or not valid_verified_draft(verdict):
            raise ValueError("The host returned an invalid verified draft.")
    writes = data.get("worktree_writes")
    if "worktree_writes" in data and (page != 1 or type(writes) is not int or writes < 0):
        raise ValueError("The host returned an invalid worktree write count.")
    if "results_audience" in data and data["results_audience"] != "owner":
        raise ValueError("The host returned an invalid worker result audience.")
    return WorkerResultPage(ref, data["state"], page, data["page_count"], data["text"], usage, verdict, writes,
                            owner_only=data.get("results_audience") == "owner")


def worker_result_ref(batch: str, ordinal: int, attempt: dict) -> WorkerResultRef | None:
    if (receipt := attempt.get("result_sequence")) is not None:
        return WorkerResultRef(batch, ordinal, attempt.get("generation", 1), receipt)
    return None


def worker_result_text(result: dict) -> str:
    sections = [result["summary"]] if result.get("summary") else []
    if incomplete := result.get("incomplete_draft"):
        verdict = incomplete["verification"]
        sections.append(f"Draft check {verdict['check']} passed at {verdict['draft_commit'][:12]}. "
                        "Follow this writer to continue the incomplete assignment.")
    if error := result.get("error"):
        if error in MISSING_REQUIRED_EDIT:
            sections.insert(0, f"Delivery incomplete\n{error}. Follow the saved writer to continue.")
        else:
            sections.append(f"Error\n{error}")
    return _CONTROL.sub("", "\n\n".join(sections).replace("\r\n", "\n"))


def worker_result_page_number(offset: int) -> int:
    return offset // _RESULT_PAGE_CHARS + 1


def _worker_cost_summary(result: dict) -> str:
    usage = result.get("usage")
    if not isinstance(usage, dict):
        return ""
    metered, unmetered = (usage.get(key) for key in ("metered_calls", "unmetered_calls"))
    calls = metered + unmetered if all(type(n) is int and 0 <= n < 2**63 for n in (metered, unmetered)) else 0
    estimate = nonnegative_usd(usage.get("estimated_cost_usd"))
    subtotal = nonnegative_usd(usage.get("reported_fees_usd"))
    priced, fees = (usage.get(key) for key in ("priced_calls", "fee_calls"))
    parts = []
    if estimate is not None and type(priced) is int and 0 < priced <= calls:
        parts.append(f"Estimated cost {format_estimated_cost(estimate, priced, calls)}")
    elif (legacy := nonnegative_usd(usage.get("cost_usd"))) is not None:
        parts.append(f"Estimated cost ${legacy:.6f} USD")
    if subtotal is not None and type(fees) is int and 0 < fees <= calls:
        parts.append(f"Provider fees {format_reported_fees(subtotal, fees, calls)}")
    return clip_swarm_text("Worker session · " + " · ".join(parts), 320) if parts else ""


def worker_result_page(ref: WorkerResultRef, attempt: dict, page: int, *, owner_only=False) -> WorkerResultPage:
    if (ref.generation, ref.receipt) != (attempt.get("generation", 1), attempt.get("result_sequence")):
        raise ValueError("The worker result receipt changed. Inspect the requested generation again.")
    output = worker_result_text(attempt["result"])
    count = worker_result_page_number(max(0, len(output) - 1))
    if not 1 <= page <= count:
        raise ValueError(f"Use a result page from 1 through {count}.")
    offset = (page - 1) * _RESULT_PAGE_CHARS
    return WorkerResultPage(ref, attempt["state"], page, count,
                            output[offset:offset + _RESULT_PAGE_CHARS] or "The worker saved no report text.",
                            _worker_cost_summary(attempt["result"]) if page == 1 else "",
                            attempt["result"].get("verified_draft") if page == 1 else None,
                            attempt["result"].get("worktree_writes") if page == 1 else None,
                            owner_only=owner_only)


def select_worker_attempt(roster: dict, ordinal: int, generation: int | None) -> tuple[dict, dict]:
    if not 1 <= ordinal <= len(roster["members"]):
        raise ValueError("Unknown swarm member.")
    member = roster["members"][ordinal - 1]
    attempt = next((row for row in (member, *member.get("history", []))
                    if generation is None or row.get("generation", 1) == generation), None)
    if attempt is None:
        raise ValueError("This member has no receipt in the requested generation.")
    return member, attempt


def read_worker_result_page(journal, workspace, ref: WorkerResultRef, page: int) -> WorkerResultPage:
    roster = read_swarm(journal, workspace, ref.batch, include_result_sequences=True)
    member, attempt = select_worker_attempt(roster, ref.ordinal, ref.generation)
    return worker_result_page(ref, attempt, page, owner_only=member.get("results_audience") == "owner")


@dataclass(frozen=True)
class ComparedWorkerResult:
    page: WorkerResultPage
    assignment: str
    role: str
    service: str
    reads: str

    @property
    def title(self) -> str:
        ref = self.page.ref
        return f"Worker {ref.ordinal} · generation {ref.generation} · {self.page.state.replace('_', ' ')}"

    def text(self) -> str:
        context = (self.assignment, self.role, self.service, self.reads) if self.page.number == 1 else ()
        return ("\n".join(filter(None, (f"Batch {self.page.ref.batch}", self.page.label, *context)))
                + "\n\n" + self.page.display_text)


def parse_worker_result_selector(selector: str) -> tuple[int, int | None]:
    if not re.fullmatch(r"[0-9]{1,3}(?:@[0-9]{1,12})?", selector):
        raise ValueError("Use MEMBER or MEMBER@GENERATION for each saved report.")
    number, _, selected_generation = selector.partition("@")
    return int(number), int(selected_generation) if selected_generation else None


def _comparison_result(batch, roster, ordinal, generation, page, *, receipt=None) -> ComparedWorkerResult:
    member, attempt = select_worker_attempt(roster, ordinal, generation)
    if (ref := worker_result_ref(batch, ordinal, attempt)) is None:
        raise ValueError(f"Worker {ordinal} has no saved result. Select a generation with a result.")
    if receipt is not None and ref.receipt != receipt:
        raise ValueError("The source does not match the selected worker result receipt.")
    role = (attempt.get("role") or member.get("role") or {}).get("id")
    service = (attempt.get("result") or {}).get("last_service") or {}
    instance, model = service.get("configured_instance") or service.get("provider"), service.get("model")
    route = f"Served by {instance}:{model}" if instance and model else ""
    reads = attempt.get("file_reads") or {}
    return ComparedWorkerResult(
        worker_result_page(ref, attempt, page, owner_only=member.get("results_audience") == "owner"),
        clip_swarm_text(member["item"], 480),
        clip_swarm_text(f"Role {role}", 160) if role else "", clip_swarm_text(route, 240),
        f"File reads · {reads['confirmed']} confirmed · {reads['unconfirmed']} unconfirmed" if reads else "",
    )


def _comparison_target(batch, selector):
    target, sep, member = selector.partition(":")
    if sep:
        batch = _comparison_batch(target)
    else:
        member = selector
    return batch, *parse_worker_result_selector(member)


def _comparison_batch(value):
    try:
        return UUID(value).hex
    except ValueError:
        raise ValueError("Use a complete swarm batch ID.") from None


def _previous_result(journal, workspace, member, current, page):
    from wairu.sessions.swarm_lineage import inspect_swarm_lineage

    if not member.get("source_id"):
        raise ValueError("This worker was started in this batch and has no predecessor.")
    lineage = inspect_swarm_lineage(journal, workspace, member["agent_id"])
    position = next((item for item in lineage["positions"]
                     if (item["batch_id"], item["member"]) == (current.batch, current.ordinal)), None)
    if position is None or not (source := position["continued_from"]):
        raise ValueError("The worker's predecessor could not be verified.")
    batch = source["batch_id"]
    roster = read_swarm(journal, workspace, batch, include_result_sequences=True)
    return _comparison_result(batch, roster, source["member"], source["generation"], page,
                              receipt=source["result_sequence"])


def read_worker_comparison(
    journal, workspace, batch, left: str, right: str, *,
    left_page: int = 1, right_page: int = 1, left_receipt: int | None = None,
) -> tuple[ComparedWorkerResult, ComparedWorkerResult]:
    """Compare two saved results, reusing the snapshot when both sides share a batch."""
    batch = _comparison_batch(batch)
    left_batch, left_member, left_generation = _comparison_target(batch, left)
    left_roster = read_swarm(journal, workspace, left_batch, include_result_sequences=True)
    current = _comparison_result(left_batch, left_roster, left_member, left_generation, left_page, receipt=left_receipt)
    if right == "previous":
        member = left_roster["members"][left_member - 1]
        other = _previous_result(journal, workspace, member, current.page.ref, right_page)
    else:
        right_batch, right_member, right_generation = _comparison_target(batch, right)
        right_roster = (left_roster if right_batch == left_batch else
                        read_swarm(journal, workspace, right_batch, include_result_sequences=True))
        other = _comparison_result(right_batch, right_roster, right_member, right_generation, right_page)
    if current.page.ref == other.page.ref:
        raise ValueError("Choose two different saved results.")
    return current, other


def parse_swarm_comparison(arguments: str) -> tuple[list[str], dict]:
    fields = arguments.split()
    if len(fields) == 4 and fields[3] == "--metrics":
        return fields[:3], {"metrics": True}
    options = dict(zip(fields[3::2], fields[4::2], strict=False))
    if (len(fields) < 3 or len(options) * 2 != len(fields) - 3
            or options.keys() - {"--left-page", "--right-page"}):
        raise ValueError("Use /swarm compare BATCH LEFT RIGHT [--metrics | --left-page N --right-page N].")
    try:
        pages = {side + "_page": int(options.get(f"--{side}-page", 1)) for side in ("left", "right")}
    except ValueError:
        raise ValueError("Use positive result page numbers.") from None
    return fields[:3], pages


def format_swarm_comparison(results) -> str:
    return "\n\n".join(f"{side.title}\n{side.text()}" for side in results)


def _swarm_launch_report(batch, job):
    from wairu.sessions.process_jobs import ACTIVE_JOB_STATES

    state = job["state"]
    if job.get("swarm_relaunchable"):
        return (f"Swarm launch never started · {batch}\nJob {job['id']}\n"
                f"Use /swarm relaunch {batch} to start the saved launch.")
    if state == "unknown":
        label = "Swarm launch outcome unknown"
    elif state in ACTIVE_JOB_STATES:
        label = "Waiting for swarm admission"
    else:
        label = "Swarm launch stopped before admission"
    detail = state.replace("_", " ")
    if job["returncode"] is not None:
        detail += f" · exit {job['returncode']}"
    return f"{label} · {batch}\nJob {job['id']} · {detail}\n/jobs read {job['id']} stderr"


def swarm_batch_report(action: str, arguments: str, *, conversation: str | None = None) -> str:
    """Inspect a recorded worker or publish the exact confirmed changes."""
    if action == "recovery":
        from wairu.sessions.swarm_recovery_view import format_swarm_recovery, parse_swarm_recovery, read_swarm_recovery

        batch, members = parse_swarm_recovery(arguments)
        return format_swarm_recovery(read_swarm_recovery(
            default_journal(), str(Path.cwd().resolve()), batch, members, conversation=conversation,
        ))
    if action == "list":
        fields = arguments.split()
        before = None
        if fields:
            if len(fields) != 2 or fields[0] != "--before":
                raise ValueError("Use /swarm list [--before BATCH].")
            try:
                before = UUID(fields[1]).hex
            except ValueError:
                raise ValueError("Use a batch ID from /swarm list after --before.") from None
        batches = read_swarm_batch_page(default_journal(), str(Path.cwd().resolve()), before)
        if not batches:
            return "No older saved swarms." if before else "No saved swarms in this workspace."
        page = batches[:SWARM_BATCH_PAGE_SIZE]
        lines = ["Saved swarms in this workspace", *(swarm_batch_label(row, full_id=True) for row in page)]
        if len(batches) > len(page):
            lines.append(f"Older swarms · /swarm list --before {page[-1]['id']}")
        lines.append("Inspect workers with /swarm status BATCH.")
        return "\n".join(lines)
    if action == "assignment":
        from wairu.sessions.swarm_assignments import workspace_worker_assignment

        assignment, page = workspace_worker_assignment(arguments)
        return assignment.report(page)
    if action == "compare":
        fields, pages = parse_swarm_comparison(arguments)
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        if pages.pop("metrics", False):
            from wairu.sessions.swarm_comparison import format_swarm_metrics_comparison, read_swarm_metrics_comparison

            return format_swarm_metrics_comparison(read_swarm_metrics_comparison(journal, workspace, *fields))
        results = read_worker_comparison(journal, workspace, *fields, **pages)
        return format_swarm_comparison(results)
    if action == "find":
        from wairu.sessions.swarm_finding_search import format_swarm_findings, parse_swarm_find, search_swarm_findings

        query, options = parse_swarm_find(arguments)
        return format_swarm_findings(search_swarm_findings(default_journal(), str(Path.cwd().resolve()), query, **options))
    fields = arguments.split()
    if action == "status" and len(fields) != 1:
        raise ValueError("Use /swarm status [BATCH].")
    if action in {"result", "diff", "commit"}:
        options = dict(zip(fields[2::2], fields[3::2], strict=False))
        extra = {"result": " [--page N]", "diff": " [--operation N] [--page N]", "commit": " [--apply DIGEST]"}
        allowed = {"--generation", "--receipt"} | {
            "result": {"--page"}, "diff": {"--operation", "--page"}, "commit": {"--apply"},
        }[action]
        if (len(fields) < 2 or len(options) * 2 != len(fields) - 2
                or options.keys() - allowed):
            raise ValueError(f"Use /swarm {action} BATCH MEMBER [--generation N] [--receipt SEQ]{extra[action]}.")
    try:
        batch = UUID(fields[0]).hex
    except ValueError:
        raise ValueError("Use a complete swarm batch ID.") from None
    workspace, journal = str(Path.cwd().resolve()), default_journal()
    if action == "status":
        try:
            roster = read_swarm(journal, workspace, batch)
        except (FileNotFoundError, UninitializedJournal, UnknownJournalStream):
            from wairu.sessions.process_jobs import ProcessJobs

            if not conversation or (job := ProcessJobs(journal, workspace, conversation).swarm_launch_job(batch)) is None:
                raise
            # Admission can commit while the separate job journal is being read.
            try:
                roster = read_swarm(journal, workspace, batch)
            except (FileNotFoundError, UninitializedJournal, UnknownJournalStream):
                return _swarm_launch_report(batch, job)
        rows = [f"Swarm {batch} · generation {roster['generation']} · {roster['state']}"]
        if "dispatch_paused_at" in roster:
            rows.append("Dispatch paused · admitted model requests can finish")
        interrupted = roster["state"] == "open" and not JournalWriter(
            journal, workspace, roster["session_id"], "swarm", batch,
        ).claimed()
        if interrupted and (settlement := operator_settlement_offer(roster)):
            from wairu.sessions.operator_swarm_jobs import owned_operator_manifest
            from wairu.sessions.process_jobs import ProcessJobs

            owned = conversation and owned_operator_manifest(ProcessJobs(journal, workspace, conversation), batch)
            rows.append("Swarm ready to settle from saved results.")
            rows.append(operator_settlement_command(batch, settlement["generation"], settlement["through_seq"], repl=bool(owned)))
        elif interrupted:
            rows.append("Coordinator unavailable. Started workers may have unconfirmed outcomes.")
        if budget := roster.get("budget_id"):
            rows.append(f"Workspace budget {budget}")
        for member in roster["members"]:
            route = member.get("requested_route", {}).get("grant")
            detail = f" · {route}" if route else ""
            pending = member.get("result_settlement_pending") or member.get("retained_completion")
            state = "result settlement pending" if pending else member["state"]
            rows.append(f"Member {member['ordinal']} · {state}{detail}")
        rows.append(f"Use /swarm result {batch} MEMBER to read a saved result.")
        if any(member.get("retained_completion") or retry_candidate(member) or settled_missing_edit(member)
               or settled_tool_rejection(member) or partial_writer_waits_for_owner(member.get("result") or {})
               or settled_partial_cutoff(member.get("result") or {})
               for member in roster["members"]):
            rows.append(f"Use /swarm recovery {batch} to inspect recovery options.")
        return clip_swarm_text("\n".join(rows), 16_384)

    try:
        ordinal = int(fields[1])
        generation = int(value) if (value := options.get("--generation")) else None
        receipt = int(value) if (value := options.get("--receipt")) else None
        page = int(options.get("--page", 1))
        operation = int(value) if (value := options.get("--operation")) else None
    except ValueError:
        raise ValueError("Use integer member and option numbers.") from None
    if action == "commit":
        from wairu.sessions.swarm_commits import commit_worker_result, format_worker_commit

        report = commit_worker_result(journal, workspace, batch, ordinal, generation=generation,
                                      receipt=receipt, expected=options.get("--apply"))
        return format_worker_commit(report, prefix="/swarm")
    if action == "diff":
        from wairu.sessions.swarm_diff import format_swarm_diff, read_swarm_diff

        return format_swarm_diff(read_swarm_diff(journal, workspace, batch, ordinal, generation=generation,
                                                 receipt=receipt, operation=operation, page=page), prefix="/swarm")
    return swarm_result_report(journal, workspace, batch, ordinal, generation=generation, receipt=receipt, page=page)


def swarm_result_report(journal, workspace, batch, ordinal, *, generation=None, receipt=None, page=1,
                        prefix="/swarm") -> str:
    roster = read_swarm(journal, workspace, batch, include_result_sequences=True)
    member, attempt = select_worker_attempt(roster, ordinal, generation)
    title = f"Member {ordinal} · generation {attempt.get('generation', 1)} · {attempt['state']}"
    if (recorded := attempt.get("result_sequence")) is None:
        if receipt is not None or page != 1:
            raise ValueError("No worker result recorded for the requested generation.")
        return f"{title}\nNo worker result recorded."
    ref = WorkerResultRef(batch, ordinal, attempt.get("generation", 1), recorded if receipt is None else receipt)
    result = worker_result_page(ref, attempt, page, owner_only=member.get("results_audience") == "owner")
    follow = None
    if (page == 1 and attempt is member and roster.get("submission") == "operator"
            and (member.get("result") or {}).get("transcript")
            and member["state"] in {"completed", "failed"} and not member.get("stop_requested_at")):
        follow = f'{prefix} follow {member["agent_id"]} "INSTRUCTION"'
    details = clip_swarm_text(_summary(attempt, include_output=False), 1800) if page == 1 else None
    reads = _read_detail(batch, attempt, ordinal) if page == 1 else None
    more = f"Next page · {ref.command(page + 1, prefix)}" if page < result.count else None
    return "\n".join(filter(None, (title, result.label, follow, reads, details, result.display_text, more)))


def _node(identity, label, state, detail, *, parent=None, result=None, worktree=False, worker_id=None, activity=None):
    return {
        "id": identity, "parent": parent, "label": clip_swarm_text(label, 512),
        "state": state, "detail": clip_swarm_text(detail, 4096),
        **({"result": result.coordinates()} if result else {}),
        **({"worktree_edits": True} if result and worktree else {}),
        **({"worker_id": worker_id} if worker_id else {}),
        **({"activity": activity} if activity else {}),
    }


def _retry_progress(request, roster, members_by_ordinal):
    generation = request["admitted_generation"]
    live = (
        roster["generation"] == generation
        and roster["state"] == "open"
        and not roster.get("retry_available")
    )
    counts = Counter()
    for ordinal in request["members"]:
        member = members_by_ordinal.get(ordinal, {})
        attempt = next(
            (row for row in (member, *member.get("history", ())) if row.get("generation", 1) == generation),
            None,
        )
        if attempt is None:
            counts["awaiting roster evidence"] += 1
            continue
        state = attempt["state"]
        if attempt.get("result_settlement_pending"):
            state = "settlement pending"
        elif state in {"started", "failed"} and attempt.get("dispatch_state") == SAVED_ACCOUNTING_REPLY:
            state = "awaiting saved reply recovery"
        elif state == "started":
            state = "running" if live else "outcome unknown"
        elif state == "queued" and not live:
            state = "unstarted"
        elif (attempt.get("result") or {}).get("timed_out") is True:
            state = "timed out"
        counts[state.replace("_", " ")] += 1
    completed = counts.pop("completed", 0)
    parts = [f"{completed}/{len(request['members'])} completed"]
    parts.extend(f"{number} {state}" for state, number in sorted(counts.items()))
    return f"Retry generation {generation} progress · " + " · ".join(parts)


def _batch_detail(batch, roster, requests):
    lines = [f"Batch {batch}", f"{roster['state']} · journal event {roster['through_seq']}"]
    if targets := roster.get("nested_read_targets"):
        lines.extend(format_nested_read_targets(targets))
    if commits := roster.get("review_commits"):
        lines.append(f"Committed review source · base {commits['base'][:12]} · head {commits['head'][:12]}")
    if index := roster.get("code_index_grant"):
        lines.append(f"Code index {index['collection']} · generation {index['generation']} · {index['source_root']}")
    if ancestry := roster.get("wake_ancestry"):
        lines.append(f"Wake of nested reviewer {ancestry['original_batch']}/{ancestry['original_member']} · depth {ancestry['depth']}")
        lines.append(f"Approved review root {ancestry['root_batch']}")
    if preset := roster.get("worker_preset"):
        lines.append(f"Worker preset {preset['name']} · {preset['sha256'][:12]} · default {preset['default']}")
    if grant := roster.get("peer_messages"):
        state = "revoked" if roster.get("peer_messages_revoked") else "granted"
        lines.append(f"Peer messages {state} · {grant['generation_limit']} per generation · {grant['pending_limit']} pending per member")
    if group := roster.get("peer_group"):
        state = "revoked" if roster.get("peer_group_revoked") else "granted"
        lines.extend((f"Peer group {group} · {state}", f"/revoke-peer-group {group}"))
        for grant in roster.get("peer_wake_grants", []):
            state = "revoked" if grant["revoked"] or roster.get("peer_group_revoked") else (
                "expired" if grant["expired"] else "granted"
            )
            lines.append(f"Wake grant {grant['id']} · {state} · {grant['activations']}/{grant['activation_limit']} activations")
    if deadline := roster.get("generation_deadline"):
        lines.append(f"Deadline {datetime.fromtimestamp(deadline, timezone.utc).isoformat(timespec='seconds')}")
    if timeout := roster.get("member_timeout_seconds"):
        lines.append(f"Reviewer time limit {timeout:,} seconds after start")
    if repairs := roster.get("required_evidence_retry_turns"):
        scope = "reviewer with required findings" if roster.get("required_evidence_retry_findings_only") else "reviewer with required reads"
        lines.append(f"Evidence repair allowance · {repairs:,} additional turns per {scope}")
    if balance := roster.get("budget_detail"):
        lines.append(balance)
    members_by_ordinal = {member["ordinal"]: member for member in roster["members"]} if requests else {}
    for request in requests:
        members = ",".join(map(str, request["members"]))
        text = f"Retry {request['state']} · g{request['generation']} · members {members}"
        if request["admitted_generation"]:
            text += f" · admitted as g{request['admitted_generation']}"
        lines.extend([text, f"Request {request['id']}"])
        if request["admitted_generation"]:
            lines.append(_retry_progress(request, roster, members_by_ordinal))
        if request["detail"]:
            lines.append(request["detail"])
    for route in roster.get("routes", []):
        lines.append(
            f"{route['provider']}/{route['model']} · {route['active']} active · "
            f"{route['queued']} waiting · limit {route['capacity']}{format_route_capacity(route)}"
        )
    return "\n".join(lines)


def format_route_capacity(route):
    held = f" · {route['held']} held" if route.get("held") else ""
    groups = "".join(
        f" · {group['name']} {label} {group['active']}/{group['limit']} active"
        for field, label in (("shared_capacity", "shared"), ("account_capacity", "account"))
        if (group := route.get(field))
    )
    account_wait = math.ceil(route.get("account_capacity", {}).get("blocked_until", 0.0) - time.time())
    return held + groups + (f" · account cooldown {account_wait}s" if account_wait > 0 else "")


def project_swarm_view(batch, roster, *, owner_controls=False):
    """Project the graph, action coordinates and displayed evidence together."""
    from wairu.sessions.swarm_watch import format_worker_activity

    generation = roster["generation"]
    requests = roster.get("retry_requests", [])
    paused = "dispatch_paused_at" in roster
    resume_after_parent_result = owner_controls and roster.get("owner_resume_after_parent_result") is True and not paused
    retry_available = (
        roster.get("retry_available", False)
        and not any(key in roster for key in ("delegated_by", "goal", "workflow"))
        and ("coding_result_sealed" not in roster or resume_after_parent_result)
        and not any(r["state"] == "queued" and r["generation"] == generation for r in requests)
        and not any(member.get("retained_completion") for member in roster["members"])
    )
    pause = " · dispatch paused" if paused else ""
    dispatch_action = None
    if roster.get("dispatch_control"):
        if paused:
            dispatch_action = "continue"
        elif roster["state"] == "open":
            dispatch_action = "pause"
    title = f"Generation {generation}{pause} · {roster['description'][:140]}"
    nodes = [_node(batch, title, roster["state"], _batch_detail(batch, roster, requests))]
    activity = _provider_activity(roster, time.time())
    live_observation = roster.get("live_worker_observation", True)
    eligible, retryable, restartable = {}, {}, {}
    council_receipts = []
    failed_draft_receipts = []

    for member in roster["members"]:
        ordinal, state, owner = member["ordinal"], member["state"], member["id"]
        attempt = member.get("generation", 1)
        if (
            roster.get("member_control") == 1 and roster["state"] == "open"
            and attempt == generation and state in {"queued", "started"}
        ):
            eligible[owner] = [ordinal, generation]
        display = state
        phase, route_detail, worker_detail = None, "", ""
        saved_accounting = state in {"started", "failed"} and member.get("dispatch_state") == SAVED_ACCOUNTING_REPLY
        if member.get("result_settlement_pending") or member.get("retained_completion"):
            display = "result settlement pending"
        elif saved_accounting:
            display = "saved provider reply"
        elif state == "started" and (attempt != generation or roster["state"] != "open" or roster.get("retry_available")):
            display = ("pool input refusal saved" if member.get("pool_input_preflight")
                       else _SAVED_BOUNDARIES.get(member.get("dispatch_state"), "outcome unknown"))
        elif state == "started" and live_observation:
            if ordinal in activity:
                phase, route_detail = activity[ordinal]
                phase = provider_scheduling_label(phase)
                if phase == PROVIDER_SLOT_HELD:
                    route_detail = f"{phase.capitalize()} · {route_detail}"
            elif roster.get("dispatch_control"):
                phase = BETWEEN_PROVIDER_SLOTS
        elif state == "failed" and member.get("dispatch_state") == SAVED_CAPACITY_REQUEST:
            display = "route queue deadline"
        if checkpoint := roster.get("worker_activity", {}).get(ordinal):
            worker_phase, worker_detail = format_worker_activity(checkpoint)
            if checkpoint.get("historical") or display != "started" or not live_observation:
                worker_detail = "Last observed · " + worker_detail
            elif phase in (None, PROVIDER_SLOT_HELD, BETWEEN_PROVIDER_SLOTS):
                if phase == BETWEEN_PROVIDER_SLOTS:
                    route_detail = phase.capitalize()
                phase = worker_phase
        retry_hint = ""
        buffered = member.get("pending_buffered_reply")
        pending = "Guarded provider reply unconfirmed." if member.get("pending_guarded_reply") else ""
        if saved_accounting:
            pending = "Resume to verify the original charge and recover the saved reply."
        elif buffered:
            pending = "Provider reply unconfirmed."
        if retry_available and retry_candidate(member):
            unknown = needs_replay_authority(member)
            if restart_reason := fresh_reader_reason(roster, member):
                restartable[owner] = [ordinal, unknown]
                retry_hint = restart_reason
            else:
                retryable[owner] = [ordinal, unknown]
                if resume_after_parent_result:
                    retry_hint = "Press r to stage the owner retry."
                else:
                    retry_hint = f"/retry {generation} {roster['through_seq']} {ordinal}" + (" --retry-unknown" if unknown else "")
                if buffered:
                    retry_hint = f"Use /swarm recovery {batch} --member {ordinal} to check the saved reply or authorize another send."
                elif member.get("pending_guarded_reply") and not unknown:
                    retry_hint += "\nResume to check for the saved reply. Add --retry-unknown to authorize another provider request."
            if state == "queued" and not member.get("result_settlement_pending"):
                display = "queued for recovery"
        elif settled_tool_rejection(member) and not member.get("continued_as"):
            retry_hint = f"Use /swarm recovery {batch} --member {ordinal} to inspect the rejected proposal and recovery options."
        elif partial_writer_waits_for_owner(member.get("result") or {}) and not member.get("continued_as"):
            retry_hint = f"The worker is waiting for an answer. Use /swarm recovery {batch} --member {ordinal} to continue its draft."
        elif (settled_missing_edit(member) or settled_partial_cutoff(member.get("result") or {})) and not member.get("continued_as"):
            retry_hint = f"Use /swarm recovery {batch} --member {ordinal} to inspect the saved writer's follow-up."
        detail = (
            f"Member {ordinal} · generation {attempt} · {phase or display}",
            f"Requested {member['requested_route']['grant']}" if "requested_route" in member else "",
            f"Agent {member['agent_id']}" if member.get("agent_id") else "",
            f"Head {owner} · generation {attempt}" if member.get("agent_id") and not member.get("continued_as") else "",
            (f"Continues {member['source_id']} · generation {member['source_generation']}"
             if member.get("source_id") else ""),
            f"Continued in {member['continued_as']}" if member.get("continued_as") else "",
            f"/address {member['agent_id']}" if member.get("continued_as") else "",
            _read_detail(batch, member, ordinal), pending, retry_hint, route_detail, worker_detail,
            member["item"][:1400], _summary(member),
        )
        role = member.get("role")
        label = member.get("worker_profile") or (role["name"] if role else None)
        title = f"{ordinal} · " + (f"{label} · " if label else "") + member["item"][:140]
        nodes.append(_node(owner, title, display, "\n".join(filter(None, detail)), parent=batch,
                           result=worker_result_ref(batch, ordinal, member), worktree=bool(member.get("worktree")),
                           worker_id=member.get("agent_id"), activity=phase))
        history = member.get("history", [])[-5:]
        if (member.get("result") or {}).get("failed_draft") and not member.get("continued_as") and not member.get("stop_requested_at"):
            if "result_sequence" in member:
                failed_draft_receipts.append(member["result_sequence"])
        for finding in (member, *history):
            if member.get("results_audience") != "owner" and "result_sequence" in finding and completed_finding({
                "state": finding["state"], "summary": (finding.get("result") or {}).get("summary"),
            }):
                council_receipts.append(finding["result_sequence"])
        for prior in history:
            number = prior["generation"]
            last_state = _summary(prior) or (
                "Outcome unknown after start" if prior["state"] == "started" else f"Last recorded state: {prior['state']}"
            )
            details = (_read_detail(batch, prior, ordinal), last_state)
            nodes.append(_node(f"{owner}/generation/{number}", f"Generation {number} · {prior['state']}",
                               "failed" if prior["state"] == "started" else prior["state"],
                               "\n".join(filter(None, details)), parent=owner,
                               result=worker_result_ref(batch, ordinal, prior), worktree=bool(member.get("worktree"))))
    latest_retry = requests[0] if requests else None
    return {
        "schema": SWARM_VIEW, "batch_id": batch, "generation": generation, "through_seq": roster["through_seq"],
        "nodes": nodes, "eligible": eligible, "retryable": retryable,
        **({"resume_after_parent_result": True} if resume_after_parent_result else {}),
        **({"council_receipts": sorted(council_receipts)} if council_receipts else {}),
        **({"failed_draft_receipts": sorted(failed_draft_receipts)} if failed_draft_receipts else {}),
        **({"restartable": restartable} if restartable else {}),
        **({"dispatch_action": dispatch_action} if dispatch_action else {}),
        "steering": roster.get("steering"), "peer_messages": bool(roster.get("peer_messages")),
        "peer_group": roster.get("peer_group"),
        **({"peer_group_revoked": True} if roster.get("peer_group_revoked") else {}),
        **({"peer_tree_root": roster["peer_tree_root"]} if "peer_tree_root" in roster else {}),
        **({"peer_wake_tools": roster["peer_wake_tools"]} if "peer_wake_tools" in roster else {}),
        "composer": bool(roster.get("steering") or retryable or any(
            m.get("continued_as") or (m.get("result") or {}).get("transcript") for m in roster["members"]
        )),
        "retry_notice": (
            f"Retry {latest_retry['state']} · generation "
            f"{latest_retry['admitted_generation'] or latest_retry['generation']}"
            if latest_retry else None
        ),
    }
