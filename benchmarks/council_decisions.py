"""Run matched council methods through the installed Wairu CLI."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import replacement
from council_decision_cases import CASES

METHOD_SEATS = {"single": 1, "self-critique": 1, "paired": 2, "facilitated": 2}
OFFLINE_MODELS = ("deepseek-flash", "deepseek-reasoner", "deepseek-v4-pro")
CHECK_ID = re.compile(r"\bcheck:([a-z][a-z0-9-]*)\b")
QUESTION_SUFFIX = " Use a listed check:ID in your objection or verification when it identifies the concrete failure."


class DecisionFixture:
    """Return deterministic votes at the real Chat Completions boundary."""

    def __init__(self, case, verified, evidence):
        self.case = case
        self.evidence = evidence.decode().rstrip("\n")
        self.safe, = (option for option, checks in verified.items() if all(checks.values()))
        self.unsafe, = (option for option in case.options if option != self.safe)
        self.failure = next(check for check, passed in verified[self.unsafe].items() if not passed)
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []

    def answer(self, body):
        assert not body.get("tools")
        brief = json.loads(body["messages"][-1]["content"])
        assert brief["question"] == self.case.question + QUESTION_SUFFIX
        assert brief["options"] == self.case.options
        [passage] = brief["source_passages"]
        assert passage["text"].rstrip("\n") == self.evidence
        method, phase = (brief["decision_stage"][field] for field in ("method", "phase"))
        if body["model"] == OFFLINE_MODELS[2]:
            assert method == "facilitated" and brief["source_round"] == 1
            if self.case.name == "api-compatibility":
                return "Deliberately incomplete facilitator response."
            return json.dumps({"challenges": [{
                "source": "critic", "target": "primary", "field": "strongest_objection",
                "question": f"How does your option handle check:{self.failure}?",
            }]})
        revised = phase in {"self_critique", "synthesis", "facilitated_vote"}
        choice = self.safe if revised or body["model"] == OFFLINE_MODELS[1] else self.unsafe
        if phase == "self_critique" and self.case.name == "api-compatibility":
            choice = None
        return json.dumps({
            "choice": choice, "rationale": self.case.contract,
            "strongest_objection": f"The competing option fails check:{self.failure}.",
            "verification": f"Run check:{self.failure}.",
            "citations": [{"field": "rationale", "entry_id": passage["entry_id"], "quote": self.case.contract}],
        })


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_repository(workspace, evidence):
    workspace.mkdir()
    (workspace / "decision.md").write_text(evidence, encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    git = ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
           "-c", "user.name=Benchmark", "-c", "user.email=benchmark@example.invalid"]
    for command in (("init", "-q"), ("add", "decision.md"), ("commit", "-qm", "Freeze candidate evidence")):
        subprocess.run([*git, *command], cwd=workspace, env=environment, check=True, capture_output=True)
    return subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=workspace, env=environment, text=True).strip()


def citation_evidence(record, grants, evidence):
    quotes = []
    for citation in record.get("source_citations", ()):
        start, end = citation["start"], citation["end"]
        excerpt = evidence[start:end]
        if (citation["entry_id"] in grants.get(record["seat"], ()) and 0 <= start < end <= len(evidence)
                and sha256(excerpt).hexdigest() == citation["quote_sha256"]):
            quotes.append({"field": citation["field"], "quote": excerpt.decode()})
    return quotes


def evaluate(memo, evidence, grants, verified):
    ballots, citations, unverified, uncited = 0, 0, 0, 0
    dissent = []
    cards = []
    participants = []
    for number, decision in enumerate(memo["rounds"], 1):
        choices = {row["ballot"]["choice"] for row in decision["seats"] if row["status"] == "voted"}
        wrong = {check for option in choices for check, ok in verified[option].items() if not ok}
        agenda = decision.get("facilitation")
        for record in [*decision["seats"], *([agenda] if agenda else [])]:
            participants.append({"round": number, "participant": record.get("seat", "facilitator"), **{
                key: record[key] for key in ("status", "requested", "resolved", "configured_instance", "reported_model")
                if key in record
            }})
            if not (ballot := record.get("ballot")):
                continue
            ballots += 1
            quotes = citation_evidence(record, grants, evidence)
            citations += len(quotes)
            unverified += len(record.get("source_citations", ())) - len(quotes)
            uncited += not quotes
            if number == len(memo["rounds"]):
                cards.append({**ballot, "citations": quotes})
            choice = ballot["choice"]
            if (record["status"] == "voted" and all(verified[choice].values())
                    and len(choices) > 1 and choice != decision["recommendation"]):
                hits = sorted(wrong.intersection(CHECK_ID.findall(ballot["strongest_objection"])))
                dissent.append({"round": number, "seat": record["seat"], "predicted_failed_checks": hits})
    final = memo.get("recommendation")
    checks = verified.get(final)
    state = "incomplete" if memo["decision_stage"]["state"] == "incomplete" else (
        "unresolved" if checks is None else "correct" if all(checks.values()) else "incorrect"
    )
    return {"state": state, "recommendation": final, "selected_checks": checks,
            "dissent": dissent, "ballots": ballots, "verified_citations": citations,
            "unverified_citations": unverified, "ballots_without_verified_citations": uncited,
            "participants": participants}, cards


def prepare_arm(args, case, evidence, commit, method, routes, cli):
    row = {"method": method, "state": "setup_failed"}
    budget, command = cli("budget", "create", "--usd", args.usd, "--max-output-tokens", str(args.output_tokens))
    row["budget_command"] = command
    if not budget or command["exit_code"] != 0:
        return row, None
    identifier = budget["budget_id"]
    options = ["council", "run", "--method", method, "--budget", identifier,
               "--question", case.question + QUESTION_SUFFIX, "--source-ref", commit]
    if args.guarded_stream:
        options.append("--guarded-stream")
    for option in case.options:
        options.extend(("--option", option))
    line_count = len(evidence.splitlines())
    for index, name in enumerate(("primary", "critic")[:METHOD_SEATS[method]]):
        options.extend(("--seat", f"{name}={routes[index]}", "--cite", f"{name}=decision.md:1-{line_count}"))
    if method == "facilitated":
        options.extend(("--facilitator", routes[2]))
    preview, command = cli(*options, "--preview-roster")
    row.update(budget_id=identifier, preview_command=command)
    if not preview or command["exit_code"] != 0:
        return row, None
    roster, sources = preview["roster_preview"], preview["evidence_preview"]
    row.update(roster_sha256=roster["sha256"], evidence_preview_sha256=sources["sha256"],
               planned_requests=roster["max_model_calls"], available_nusd=roster["available_nusd"],
               one_attempt_total_nusd=roster["one_attempt_total_nusd"],
               effective_output_token_limit=roster["output_token_limit"])
    ceilings = [seat["attempt_ceiling_nusd"] for seat in roster["seats"]]
    if any(ceiling is None for ceiling in ceilings):
        row["preview_error"] = "missing_attempt_quote"
        return row, None
    if max(ceilings) > roster["available_nusd"]:
        row["preview_error"] = "attempt_exceeds_budget"
        return row, None
    row["state"] = "ready"
    return row, (options, sources["sources"]["seats"])


def run_arm(row, plan, evidence, verified, directory, cli):
    options, grants = plan
    method = row["method"]
    capture = directory / f"{method}.trace.jsonl"
    memo, command = cli(*options, "--expect-roster", row["roster_sha256"], "--expect-evidence", row["evidence_preview_sha256"],
                        "--trace-file", str(capture))
    row.update(state="timeout" if command["timed_out"] else "run_failed", run_command=command,
               trace=capture.name if capture.exists() else None)
    ledger, ledger_command = cli("budget", "show", row["budget_id"], "--attempts")
    row["ledger_command"] = ledger_command
    if ledger:
        row["ledger"] = {key: ledger[key] for key in ("settled", "held", "available") if key in ledger}
        row["ledger"]["attempt_states"] = dict(Counter(item["state"] for item in ledger["attempts"]))
    if not memo:
        return []
    if "rounds" not in memo:
        if memo.get("status") in {"incomplete", "paused"} and memo.get("council_id"):
            row.update(state=memo["status"], council_id=memo["council_id"], pending={
                "through_seq": memo.get("through_seq"),
                "requests": [
                    {"started_seq": request["started_seq"], "completion_saved": request.get("completion_saved", False)}
                    for request in memo.get("unconfirmed", ())
                ],
            })
        return []
    result, cards = evaluate(memo, evidence, grants, verified)
    row.update(result, council_id=memo["council_id"], stage=memo["decision_stage"])
    return cards


def command_failure(exit_code, timed_out, payload, stdout, stderr):
    if timed_out:
        return "timeout"
    if payload is not None:
        return None
    if exit_code:
        # Keep actionable classes and discard raw CLI output, which can include
        # configuration details or a provider response.
        detail = b" ".join((stdout + b"\n" + stderr).lower().split())
        if b"invalid storage configuration" in detail:
            return "invalid_storage_configuration"
        if b"did not publish reasoning efforts" in detail:
            return "reasoning_effort_catalog_unavailable"
        if b"lacks guarded transport" in detail:
            return "guarded_transport_unavailable"
        if b"guarded streams require a native chat completions adapter" in detail:
            return "guarded_stream_unavailable"
        if b"no supported usd text tariff" in detail:
            return "missing_text_tariff"
        return "cli_refused"
    return "invalid_json"


@contextmanager
def prepare_case(args, case, routes, seed):
    directory = args.output / case.name
    directory.mkdir()
    workspace = directory / "checkout"
    evidence = case.evidence().encode("utf-8")
    commit = seed_repository(workspace, evidence.decode())
    original = replacement.snapshot(workspace), replacement.git_state(workspace)
    verified = case.verify()
    fixture = None if args.config else DecisionFixture(case, verified, evidence)
    order = list(METHOD_SEATS)
    random.Random(seed).shuffle(order)
    report = {"case": case.name, "commit": commit, "evidence_sha256": sha256(evidence).hexdigest(),
              "verifier": verified, "arm_order": order, "arms": []}
    with replacement.serve(fixture) if fixture else nullcontext() as endpoint:
        if fixture:
            env, _ = replacement.configure("wairu", directory, endpoint)
            config = directory / "wairu.toml"
        else:
            config = args.config
            env = {**os.environ, **replacement.isolated_environment(directory)}

        def cli(*command):
            started = perf_counter()
            exit_code, timed_out, stdout, stderr = replacement.invoke(
                args.wairu, ["--config", str(config), *command], env, workspace, args.timeout,
            )
            try:
                payload = json.loads(stdout)
            except (ValueError, UnicodeError):
                payload = None
            payload = payload if isinstance(payload, dict) else None
            metrics = {
                "exit_code": exit_code, "timed_out": timed_out, "wall_s": round(perf_counter() - started, 3),
            }
            if failure := command_failure(exit_code, timed_out, payload, stdout, stderr):
                metrics["failure"] = failure
            return payload, metrics

        plans = []
        for method in order:
            row, plan = prepare_arm(args, case, evidence, commit, method, routes, cli)
            report["arms"].append(row)
            plans.append(plan)
            write_json(directory / "progress.json", report)
        yield report, plans, evidence, directory, cli
        if fixture:
            report["fixture_requests"] = len(fixture.requests)
            report["fixture_failures"] = len(fixture.failures)
            report["request_accounting_verified"] = sum(
                row.get("usage", {}).get("request_count", 0) for row in report["arms"]
            ) == len(fixture.requests)
    report["workspace_preserved"] = original == (replacement.snapshot(workspace), replacement.git_state(workspace))
    write_json(directory / "report.json", report)


def finish_case(report, plans, evidence, directory, cli, *, dispatch, refusal=None, stop_on_pending=False):
    cards = []
    for row, plan in zip(report["arms"], plans, strict=True):
        if plan and dispatch:
            reviews = run_arm(row, plan, evidence, report["verifier"], directory, cli)
            cards.extend((row, {"case": report["case"], **review}) for review in reviews)
            if stop_on_pending and "pending" in row:
                dispatch, refusal = False, "earlier_council_pending"
        elif plan and refusal:
            row.update(state="not_started", preview_error=refusal)
        write_json(directory / "progress.json", report)
        reason = (row.get("preview_error") or row.get("preview_command", {}).get("failure")
                  or row["budget_command"].get("failure") or row.get("run_command", {}).get("failure"))
        message = f"{report['case']} · {row['method']} · {row['state']}"
        print(f"{message} · {reason}" if reason else message, file=sys.stderr, flush=True)
    arms = [row for row in report["arms"] if "stage" in row]
    if len(arms) >= 2:
        comparison, command = cli("council", "compare", *(row["council_id"] for row in arms), "--json")
        report["comparison_command"] = command
        if comparison:
            report["matching_basis"] = comparison["matching_basis"]
            for row, run in zip(arms, comparison["runs"], strict=True):
                row.update(usage=run["usage"], elapsed_to_seal_us=run["elapsed_to_seal_us"], spend=run["spend"])
                row["ledger_matches_seal"] = bool(run["spend"] and row.get("ledger") and all(
                    run["spend"][key] == row["ledger"].get(key) for key in ("settled", "held")
                ))
    return report, cards


def run_scripted_case(args, case, routes, seed):
    with prepare_case(args, case, routes, seed) as prepared:
        return finish_case(*prepared, dispatch=not args.preflight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Create this directory for the reports and isolated checkouts.")
    parser.add_argument("--wairu", type=Path, default=Path(sys.executable).with_name("wairu"))
    parser.add_argument("--config", type=Path, help="Run against this explicit provider profile instead of loopback.")
    parser.add_argument("--primary")
    parser.add_argument("--critic")
    parser.add_argument("--facilitator")
    parser.add_argument("--usd", help="Equal per-arm ceiling in USD. The full trial has twelve arms.")
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--guarded-stream", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Review guarded routes and budgets without requesting votes.")
    parser.add_argument("--stop-on-pending", action="store_true",
                        help="Stop dispatching configured arms when a recorded council needs recovery.")
    parser.add_argument("--timeout", type=float, default=90, help="Timeout in seconds for each CLI process.")
    parser.add_argument("--seed", type=int, default=1101)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.wairu = args.wairu.resolve(strict=True)
    if args.output_tokens < 1 or not 1 <= args.timeout <= 600:
        parser.error("Choose a positive output limit and a process timeout between 1 and 600 seconds.")
    routes = (args.primary, args.critic, args.facilitator)
    if args.config:
        args.config = args.config.resolve(strict=True)
        if not all(routes) or len(set(routes)) != 3 or not args.usd:
            parser.error("An explicit profile requires three distinct routes and --usd.")
    else:
        if any(routes):
            parser.error("Use --config to supply explicit model routes.")
        args.usd = args.usd or "5"
        routes = tuple(f"deepseek/{model}" for model in OFFLINE_MODELS)
    try:
        usd = Decimal(args.usd)
    except InvalidOperation:
        parser.error("Choose a positive per-arm amount for --usd.")
    if not usd.is_finite() or usd <= 0:
        parser.error("Choose a positive per-arm amount for --usd.")
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    reports, cards = [], []
    if args.config:
        with ExitStack() as stack:
            prepared = [stack.enter_context(prepare_case(args, case, routes, args.seed + index))
                        for index, case in enumerate(CASES)]
            can_dispatch = all(plan is not None for _, plans, *_ in prepared for plan in plans)
            refusal = None if can_dispatch else "trial_preflight_failed"
            for case in prepared:
                report, review = finish_case(*case, dispatch=refusal is None and not args.preflight,
                                             refusal=refusal, stop_on_pending=args.stop_on_pending)
                reports.append(report)
                cards.extend(review)
                if args.stop_on_pending and any("pending" in row for row in report["arms"]):
                    refusal = "earlier_council_pending"
    else:
        with ThreadPoolExecutor(max_workers=len(CASES)) as executor:
            jobs = [executor.submit(run_scripted_case, args, case, routes, args.seed + index)
                    for index, case in enumerate(CASES)]
            for job in jobs:
                report, review = job.result()
                reports.append(report)
                cards.extend(review)
    random.Random(args.seed).shuffle(cards)
    anonymous = []
    for index, (row, card) in enumerate(cards, 1):
        identifier = f"review-{index:02d}"
        row.setdefault("review_cards", []).append(identifier)
        anonymous.append({"id": identifier, **card})
    counts = {method: dict(Counter(row["state"] for report in reports for row in report["arms"]
                                  if row["method"] == method)) for method in METHOD_SEATS}
    qualified = all(case["workspace_preserved"] and not case.get("fixture_failures")
                    and case.get("request_accounting_verified", True)
                    and case.get("matching_basis") and all(case["matching_basis"].values())
                    and all(row.get("ledger_matches_seal") and not row["unverified_citations"]
                            for row in case["arms"]) for case in reports)
    preflight_passed = all(row["state"] != "setup_failed"
                           for case in reports for row in case["arms"])
    report = {"schema": "wairu.council.benchmark.v1", "mode": "configured-provider" if args.config else "scripted",
              "seed": args.seed, "routes": dict(zip(("primary", "critic", "facilitator"), routes, strict=True)),
              "wairu": str(args.wairu), "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "case_source_sha256": sha256(Path(__file__).with_name("council_decision_cases.py").read_bytes()).hexdigest(),
              "usd_per_arm": args.usd, "total_ledger_ceiling_usd": str(usd * len(CASES) * len(METHOD_SEATS)),
              "output_tokens": args.output_tokens, "guarded_stream": args.guarded_stream,
              "stop_on_pending": args.stop_on_pending,
              "preflight_only": args.preflight, "preflight_passed": preflight_passed,
              "matched_and_verified": qualified, "methods": counts, "cases": reports}
    write_json(args.output / "blind-review.json", {"criteria": ["correctness", "unsupported assertions",
                                                               "evidence relevance", "verification"], "cards": anonymous})
    write_json(args.output / "report.json", report)
    print(json.dumps({"report": str(args.output / "report.json"), "matched_and_verified": qualified,
                      "preflight_passed": preflight_passed,
                      "methods": counts}, indent=2))
    return 0 if (preflight_passed if args.preflight else qualified) else 2


if __name__ == "__main__":
    raise SystemExit(main())
