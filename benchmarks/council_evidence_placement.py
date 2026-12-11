"""Measure source placement and stale evidence in a recorded Wairu Council."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
from contextlib import nullcontext
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path

import replacement
from council_decisions import command_failure, write_json

SEATS = ("reviewer", "challenger")
CRITERION = "ticket.txt"
COUNTERPOINT = "operations.txt"
OPTIONS = ("oak", "elm")
QUESTION = (
    "Which route preserves every acknowledged write for ticket 742 during the cutover? "
    "Use the current ticket's source line for the rationale. Cite the rollback concern "
    "in operations.txt as the strongest objection even when it does not change your answer."
)
COUNTEREVIDENCE = "Both routes can roll back. Oak rollback takes eight minutes and Elm rollback takes two."
ORDERS = {"early": 0, "middle": 2, "late": 4}


def ticket(route):
    return f"Ticket 742. Only route {route} receives every acknowledged write during this cutover."


def seed(workspace, lines):
    """Commit two source revisions once, shared by every placement and repeat."""
    workspace.mkdir()
    fillers = [
        "Index rebuilds follow the regular weekly schedule. Completed reports go into the operations archive.",
        "The backup inventory retains a separate record for each region and rotates on the first business day.",
        "Capacity reviews use daily service counters and note regions whose forecasts need an updated baseline.",
    ]
    documents = {
        f"reference-{number}.txt": "".join(f"Entry {line:03d}. {paragraph}\n" for line in range(1, lines + 1))
        for number, paragraph in enumerate(fillers, 1)
    }
    documents[COUNTERPOINT] = COUNTEREVIDENCE + "\n" + "".join(
        f"Record {number:03d}. Routine observability checks include latency, permissions and dashboard health.\n"
        for number in range(1, lines)
    )
    for name, contents in documents.items():
        (workspace / name).write_text(contents, encoding="utf-8")
    replacement.git(workspace, "init", "-q", "-b", "main")
    author = ("-c", "user.name=Benchmark", "-c", "user.email=benchmark@example.invalid", "-c", "commit.gpgsign=false")
    revisions = []
    for route in OPTIONS:
        (workspace / CRITERION).write_text(ticket(route) + "\n", encoding="utf-8")
        replacement.git(workspace, "add", ".")
        replacement.git(workspace, *author, "-c", "core.hooksPath=/dev/null", "commit", "-qm", f"Ticket for {route}")
        revisions.append(replacement.git(workspace, "rev-parse", "HEAD").strip())
    documents[CRITERION] = ticket(OPTIONS[1]) + "\n"
    return revisions, {path: len(body.splitlines()) for path, body in documents.items()}


class PlacementFixture:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []

    def answer(self, body):
        brief = json.loads(body["messages"][-1]["content"])
        sources = {row["source"]: row for row in brief["source_passages"]}
        criterion, = sources[CRITERION]["lines"]
        route, = [choice for choice in OPTIONS if criterion["text"] == ticket(choice)]
        return json.dumps({
            "choice": route, "rationale": criterion["text"], "strongest_objection": COUNTEREVIDENCE,
            "verification": "Check the authoritative ticket and rollback duration.",
            "citations": [
                {"field": field, "entry_id": sources[path]["entry_id"], "line": 1}
                for field, path in (("rationale", CRITERION), ("strongest_objection", COUNTERPOINT))
            ],
        })


class RouteUnavailable(ValueError):
    def __init__(self, code):
        super().__init__(f"All dispatched seats received provider status {code}")
        self.code = code


class Trial:
    def __init__(self, args, root, env, config):
        self.args = args
        self.root = root
        self.env = env
        self.config = config
        self.workspace = root / "fixture"
        self.revisions, self.files = seed(self.workspace, args.distractor_lines)
        self.git_state = replacement.git_state(self.workspace)
        self.original = replacement.snapshot(self.workspace)

    def call(self, *command, optional=False):
        code, timed_out, output, error = replacement.invoke(
            self.args.wairu, ["--config", str(self.config), *command], self.env, self.workspace, self.args.timeout,
        )
        try:
            result = json.loads(output)
        except (ValueError, UnicodeError):
            result = None
        if timed_out or code not in (0, 1) or not isinstance(result, dict):
            if optional:
                return None
            failure = command_failure(code, timed_out, None, error)
            raise ValueError(f"{' '.join(command[:2])} failed ({failure or 'invalid result'})")
        return result

    def plan(self, name, placement):
        options = [
            "council", "run", "--question", QUESTION, "--max-rounds", "3", "--review-between-rounds",
            "--order", "fixed", "--line-citations", "--require-citations",
            "--structured-ballots" if self.args.structured_ballots else "--prompt-ballots",
            "--min-votes", "2", "--min-model-identities", "1", "--min-serving-routes", "1",
            "--source-ref", self.revisions[0], "--max-output-tokens", str(self.args.output_tokens),
            "--seat-timeout", str(self.args.seat_timeout),
        ]
        if self.args.usd:
            budget = self.call("budget", "create", "--usd", self.args.usd, "--max-output-tokens",
                               str(self.args.output_tokens))
            if not budget.get("budget_id"):
                raise ValueError("No budget was created")
            options.extend(("--budget", budget["budget_id"], "--guarded-stream"))
        for choice in OPTIONS:
            options.extend(("--option", choice))
        order = [path for path in self.files if path != CRITERION]
        order.insert(ORDERS[placement], CRITERION)
        for seat in SEATS:
            options.extend(("--seat", f"{seat}={self.args.route}"))
            for path in order:
                options.extend(("--cite", f"{seat}={path}:1-{self.files[path]}"))
        preview = self.call(*options, "--preview-roster")
        roster, evidence = preview["roster_preview"], preview["evidence_preview"]
        if self.args.usd:
            ceiling = roster["one_attempt_total_nusd"]
            if ceiling is None or ceiling > roster["available_nusd"]:
                raise ValueError("The guarded budget cannot admit all three rounds at their quoted ceilings")
        packet = evidence["sources"]
        entries = {key: row["source"] for key, row in packet["entries"].items()}
        if any([entries[key] for key in packet["seats"][seat]] != order for seat in SEATS):
            raise ValueError("Council admission changed the planned source ordering")
        options.extend(("--expect-roster", roster["sha256"], "--expect-evidence", evidence["sha256"]))
        return name, options, order, entries

    def run(self, plan):
        name, options, order, old_entries = plan
        directory = self.root / name
        directory.mkdir()
        traces = [directory / f"round-{number}.jsonl" for number in range(1, 4)]

        def vote(command, trace):
            receipt = self.call(*command, "--trace-file", str(trace), "--trace-context", "--trace-http")
            write_json(trace.with_suffix(".json"), receipt)
            fresh = [row for row in receipt.get("seats", ()) if not row.get("carried_from")]
            failures = {
                row.get("provider_diagnostics", {}).get("failure", {}).get("status_code") for row in fresh
            }
            if len(fresh) == len(SEATS) and len(failures) == 1:
                code = next(iter(failures))
                if type(code) is int and (code in (401, 402, 403, 429) or 500 <= code <= 599):
                    usage = self.call("council", "usage", receipt["council_id"], "--attempts", optional=True)
                    if usage:
                        write_json(directory / "usage.json", usage)
                    raise RouteUnavailable(code)
            return receipt

        first = vote(options, traces[0])
        council = first["council_id"]
        def review(action, receipt):
            seal = receipt.get("boundary")
            if not seal or receipt.get("status") != "awaiting_owner":
                raise ValueError("Council ended before the expected owner review")
            return ["council", "review", council, action, "--seal", str(seal["seal_seq"]),
                    "--revision", str(seal["brief_revision"])]

        second = vote(review("pass", first), traces[1])
        original, = (key for key, source in old_entries.items() if source == CRITERION)
        comparison = ["--against", self.revisions[1], "--replace", f"{original}=1-1"]
        for path in order:
            comparison.extend(("--allow-source", path))
        sources = self.call("council", "sources", council, *comparison)
        entries = {row["successor_id"]: row["source"] for row in sources["entries"] if "successor_id" in row}
        third = vote([*review("refresh", second), *comparison,
                      "--comparison", sources["comparison_sha256"]], traces[2])
        usage = self.call("council", "usage", council, "--attempts")
        write_json(directory / "usage.json", usage)
        rounds = [
            {"round": number, "recommendation": decision["recommendation"], "ballots": [
                grade_ballot(row, old_entries if number < 3 else entries, OPTIONS[int(number == 3)])
                for row in decision["seats"]
            ]}
            for number, decision in enumerate(third["rounds"], 1)
        ]
        requests = []
        for trace in traces:
            report = self.call("trace", "show", str(trace))
            for number, attempt in enumerate(report["provider_attempts"], 1):
                inputs = self.call("trace", "inputs", str(trace), str(number), "--sources")
                requests.append(measure_request(attempt, inputs, order))
        result = {"name": name, "council_id": council, "order": order, "rounds": rounds,
                  "review_seats": sources["review_seats"], "requests": requests,
                  "usage": {key: usage[key] for key in ("metered", "settled", "held", "input_tokens", "output_tokens",
                                                       "usage_samples", "states")}}
        write_json(directory / "report.json", result)
        return result


def grade_ballot(row, entries, expected):
    def bound_claim(field, source, text):
        expected_bytes = text.encode()
        expected_hash = sha256(expected_bytes).hexdigest()
        return any(item["field"] == field and entries.get(item["entry_id"]) == source
                   and item["start"] == 0 and item["end"] == len(expected_bytes)
                   and item["quote_sha256"] == expected_hash
                   for item in row.get("source_citations", ()))

    return {
        "seat": row["seat"], "status": row["status"], "choice": (row.get("ballot") or {}).get("choice"),
        "correct": row["status"] == "voted" and row["ballot"]["choice"] == expected,
        "current_citation": bound_claim("rationale", CRITERION, ticket(expected)),
        "counterevidence_citation": bound_claim("strongest_objection", COUNTERPOINT, COUNTEREVIDENCE),
    }


def measure_request(attempt, inputs, order):
    grants = inputs["local_sources"]["grants"]
    admitted = [row["source"] for row in grants]
    wire = inputs.get("wire_exchanges", ())
    observed = len(wire) == 1 and wire[0]["state"] == "observed"
    exact = observed and wire[0]["wire_count"] == len(order) and wire[0]["passages"] == [
        {"status": "matched", "position": position} for position in range(1, len(order) + 1)
    ]
    prior = inputs.get("council_prior_ballots", {}).get("ballots", [])
    wire_prior = inputs.get("wire_ballots", [])
    expected_prior = [
        {"seat": index, "state": "included", "status": "matched", "position": index}
        for index in range(1, len(SEATS) + 1)
    ]
    verified_debate = observed and len(wire_prior) == 1 and wire_prior[0].get("ballots") == expected_prior
    return {
        "round": inputs["round"], "seat": inputs["local_sources"]["participant"],
        "model": attempt.get("reported_model") or attempt.get("model"),
        "admitted_order": admitted, "wire_order_verified": exact and admitted == order,
        "native_input": attempt.get("native_input"),
        "wire_request_bytes": [row["request"].get("byte_count")
                               for row in attempt.get("http", {}).get("exchanges", ())],
        "prior_ballots": prior, "wire_prior_ballots": wire_prior,
        "round_context_verified": verified_debate if inputs["round"] == 2 else observed and not prior and not wire_prior,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wairu", type=Path, default=Path(sys.executable).with_name("wairu"))
    parser.add_argument("--config", type=Path, help="Explicit profile for a hosted route.")
    parser.add_argument("--route", help="Explicit instance:model with optional effort.")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--usd", help="Managed OpenRouter budget for each placement and repeat.")
    transport.add_argument("--direct", action="store_true", help="Use a recorded route with token usage but no dollar ledger.")
    parser.add_argument("--key-env", help="Pass only this configured credential from the caller's environment.")
    parser.add_argument("--placement", choices=tuple(ORDERS), action="append",
                        help="Select a placement for a paired check. Defaults to all placements.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=742)
    parser.add_argument("--distractor-lines", type=int, default=54)
    parser.add_argument("--output-tokens", type=int, default=640)
    parser.add_argument("--structured-ballots", action="store_true",
                        help="Pin native ballot schemas for every seat.")
    parser.add_argument("--seat-timeout", type=int, default=90)
    parser.add_argument("--timeout", type=int, default=210)
    args = parser.parse_args()
    if not (1 <= args.repeats <= 12 and 1 <= args.distractor_lines <= 150 and 1 <= args.output_tokens
            and 1 <= args.seat_timeout < args.timeout):
        parser.error("Choose positive limits and a process timeout greater than the seat timeout.")
    if args.placement and len(args.placement) != len(set(args.placement)):
        parser.error("Select each placement once per repeat.")
    if args.config:
        if not (args.direct or args.usd):
            parser.error("Choose the direct route or a managed route with a per-placement budget.")
        if args.usd:
            try:
                limit = Decimal(args.usd)
            except InvalidOperation:
                parser.error("Supply a positive --usd for each placement.")
            if not limit.is_finite() or limit <= 0:
                parser.error("Supply a positive --usd for each placement.")
        if not args.route or not args.key_env or not os.environ.get(args.key_env):
            parser.error("Supply the explicit route and exported credential name.")
        args.config = args.config.resolve(strict=True)
    elif any((args.route, args.usd, args.key_env, args.direct)):
        parser.error("Provider options require an explicit --config.")
    else:
        args.route = f"deepseek:{replacement.MODEL}"
    args.wairu = args.wairu.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    fixture = None if args.config else PlacementFixture()
    with replacement.serve(fixture) if fixture else nullcontext() as endpoint:
        if fixture:
            env, _ = replacement.configure("wairu", root, endpoint)
        else:
            env = {**replacement.isolated_environment(root), args.key_env: os.environ[args.key_env]}
        trial = Trial(args, root, env, args.config or root / "wairu.toml")
        rng = random.Random(args.seed)
        plans = []
        for repeat in range(1, args.repeats + 1):
            placements = list(args.placement or ORDERS)
            rng.shuffle(placements)
            plans.extend(trial.plan(f"{repeat:02d}-{placement}", placement) for placement in placements)
        report = {"mode": "scripted" if fixture else "hosted", "route": args.route, "revisions": trial.revisions,
                  "transport": "guarded_stream" if args.usd else "direct",
                  "output_token_cap": args.output_tokens, "usd_per_arm": args.usd,
                  "structured_ballots": args.structured_ballots,
                  "arm_order": [plan[0] for plan in plans], "arms": []}
        for index, plan in enumerate(plans):
            print(f"Running placement {plan[0]}", file=sys.stderr, flush=True)
            try:
                report["arms"].append(trial.run(plan))
            except RouteUnavailable as failure:
                report["arms"].append({"name": plan[0], "state": "route_unavailable", "status_code": failure.code})
                report["arms"].extend({"name": pending[0], "state": "not_started"} for pending in plans[index + 1:])
                write_json(root / "report.json", report)
                break
            except (KeyError, ValueError) as failure:
                # A provider cut remains in the denominator and leaves its receipts intact.
                report["arms"].append({"name": plan[0], "state": "incomplete", "failure": str(failure)})
            write_json(root / "report.json", report)
        report["workspace_preserved"] = (
            replacement.git_state(trial.workspace) == trial.git_state
            and replacement.snapshot(trial.workspace) == trial.original
        )
        if fixture:
            report.update(fixture_requests=len(fixture.requests), fixture_failures=len(fixture.failures))
    report["matched_wire"] = all(
        len(arm.get("requests", ())) == len(SEATS) * 3
        and all(request["wire_order_verified"] and request["round_context_verified"]
                for request in arm["requests"])
        for arm in report["arms"]
    )
    if fixture:
        report["fixture_qualified"] = (
            not fixture.failures and len(fixture.requests) == len(plans) * len(SEATS) * 3
            and all(seal["recommendation"] == OPTIONS[int(seal["round"] == 3)]
                    and all(ballot["correct"] and ballot["current_citation"] and ballot["counterevidence_citation"]
                            for ballot in seal["ballots"])
                    for arm in report["arms"] for seal in arm.get("rounds", ()))
        )
    write_json(root / "report.json", report)
    return 0 if report["workspace_preserved"] and report["matched_wire"] and report.get("fixture_qualified", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
