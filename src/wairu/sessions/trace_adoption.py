"""Join saved native replies to their registered traces and settled charges."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.spending import BudgetLedger, managed_charge_options
from wairu.sessions.swarm_routes import MemberRoute

_TOKENS = ("prompt_tokens", "completion_tokens")


class TraceAdoptions:
    def __init__(self):
        self.starts = []
        self.receipts = set()

    def observe(self, row):
        if row["kind"] == "attempt.started" and "journal_seq" in row:
            self.starts.append((row["attempt"], row["journal_seq"], row["step"]))
        elif row["kind"] == "attempt.reconciled":
            self.receipts.add(row["journal_seq"])

    def augment(self, report, info):
        if not report.get("turn_id") or not (self.starts or self.receipts):
            return report
        from wairu.sessions.trace_catalog import registered_model_capture_in

        workspace = str(Path.cwd().resolve())
        journal = default_journal()
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                capture = registered_model_capture_in(db, workspace, report)
                if capture is not None:
                    capture.binding.verify_file(info)
                    self._project(db, BudgetLedger(journal, workspace), report)
        except (FileNotFoundError, ImportError, ValueError, sqlite3.Error):
            # A native capture is still readable on its own or in another workspace.
            pass
        return report

    def _project(self, db, ledger, report):
        turn, worker = report["turn_id"], report.get("worker")
        row = db.execute("""
            SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='turn.opened'
            WHERE s.id=? AND s.workspace=? AND s.category=?
        """, (turn, ledger.workspace, "swarm-turn" if worker else "coding")).fetchone()
        if row is None:
            return
        opening = json.loads(row["body"])
        if not (budget := opening.get("budget_id")):
            return
        route = _admitted_route(db, turn, opening, worker)
        if route is None:
            return

        by_request = Counter(sequence for _, sequence, _ in self.starts)
        by_attempt = Counter(attempt for attempt, _, _ in self.starts)
        starts = {
            sequence: (attempt, step) for attempt, sequence, step in self.starts
            if by_request[sequence] == by_attempt[attempt] == 1
        }
        rows = list(db.execute("""
            WITH selected_requests(sequence) AS (
                SELECT value FROM json_each(?)
                UNION
                SELECT json_extract(body,'$.attempt_sequence') FROM events
                WHERE stream=? AND kind='attempt.reconciled' AND seq IN (SELECT value FROM json_each(?))
            )
            SELECT reply.seq AS reply_sequence, reply.body AS reply, request.seq AS request_sequence,
                   request.body AS request
            FROM events reply JOIN events request ON request.stream=reply.stream
                AND request.seq=json_extract(reply.body,'$.attempt_sequence')
                AND request.kind='attempt.started'
            WHERE reply.stream=? AND reply.kind='attempt.reconciled' AND reply.seq>request.seq
                AND request.seq IN (SELECT sequence FROM selected_requests)
            ORDER BY reply.seq
        """, (json.dumps(list(starts)), turn, json.dumps(sorted(self.receipts)), turn)))
        counts = Counter(row["request_sequence"] for row in rows)
        captured = defaultdict(list)
        for attempt in report.get("provider_attempts", ()):
            if (attempt.get("provider"), attempt.get("configured_instance"), attempt.get("model"),
                    attempt.get("destination_revision")) == (
                        route.provider, route.instance, route.model, route.destination_revision,
                    ) and (key := attempt.get("reservation_id")):
                captured[(attempt["attempt"], key)].append(attempt)
        for item in rows:
            sequence = item["request_sequence"]
            if counts[sequence] != 1:
                continue
            request, reply = json.loads(item["request"]), json.loads(item["reply"])
            spend = reply.get("spend") or {}
            key = spend.get("attempt")
            step = request.get("step")
            observed = starts.get(sequence)
            binding = request.get("completion") or {}
            if (not key or binding.get("key") != key or binding.get("spend") is not True
                    or spend.get("model") != route.model or step != reply.get("step")):
                continue
            if worker:
                generation = request.get("worker_generation")
                if type(generation) is not int or not worker["origin"] <= generation <= worker["generation"]:
                    continue
                if observed and (sequence <= worker["after"] or generation != worker["generation"]):
                    continue
                owner = f"swarm/{worker['batch']}/generation/{generation}/member/{worker['member']}"
            else:
                owner = f"coding/{turn}"
            candidates = captured.get((observed[0], key), ()) if observed and observed[1] == step else ()
            adopted_here = item["reply_sequence"] in self.receipts and (
                worker is None or item["reply_sequence"] > worker["after"]
            )
            if len(candidates) > 1 or (not candidates and (sequence in by_request or not adopted_here)):
                continue
            try:
                usage = {field: spend[field] for field in _TOKENS}
                amount = ledger.check_settled(
                    db, budget, owner, key, spend["model"], usage, **managed_charge_options(route, spend),
                )
            except (KeyError, TypeError, ValueError):
                continue
            adoption = {
                "request_sequence": sequence, "adoption_sequence": item["reply_sequence"], "step": step,
                "usage": usage, "settled_nano_usd": amount, "reported_fee_usd": spend["reported_fee_usd"],
                "route": {"provider": route.provider, "configured_instance": route.instance,
                          "model": route.model, "destination_revision": route.destination_revision,
                          "reasoning_effort": route.openrouter_quote.get("reasoning_effort")},
                **({"request_generation": generation} if worker else {}),
            }
            if candidates:
                candidates[0]["reply_adoption"] = adoption
            else:
                report.setdefault("earlier_reply_adoptions", []).append(adoption)


def _admitted_route(db, turn, opening, worker):
    if worker:
        identity = opening.get("worker") or {}
        if any(identity.get(key) != worker[key] for key in ("batch", "member", "origin", "iteration")):
            return None
        raw = identity.get("route")
    else:
        raw = opening.get("budget_route")
        if raw is None:
            row = db.execute("""
                SELECT body FROM events WHERE stream=? AND kind IN ('turn.managed_route_admitted', 'context.headless_bound')
                ORDER BY seq LIMIT 1
            """, (turn,)).fetchone()
            raw = json.loads(row["body"]).get("budget_route") if row is not None else None
    return MemberRoute(**raw) if isinstance(raw, dict) and raw.get("openrouter_quote") else None


def format_reply_adoption(adoption):
    usage = adoption["usage"]
    return (f"Saved reply adopted · request #{adoption['request_sequence']} · receipt #{adoption['adoption_sequence']} · "
            f"{usage['prompt_tokens']:,} input tokens · {usage['completion_tokens']:,} output tokens · "
            f"${adoption['reported_fee_usd']} reported")
