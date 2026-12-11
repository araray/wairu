"""Measure grounded failure diagnoses through the installed Wairu Council."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

from dotenv import dotenv_values

from council_decisions import command_failure, write_json
from failure_attribution_cases import build_cases
import replacement
from wairu.sessions.journal import contract_digest

OPTIONS = ("supported", "contradicted", "insufficient")
RUBRIC = (
    "Evaluate the hypothesis against the recorded evidence. Choose supported if the evidence establishes it, "
    "contradicted if the evidence rules it out, or insufficient if an essential receipt is missing. "
    "Treat statements attributed to agents as claims. In your rationale, cite every numbered line needed to "
    "distinguish your diagnosis from the other options. In verification, name the earliest boundary established "
    "by the evidence or say which essential receipt must be obtained."
)


def grade(case, report, entries):
    spans, start = {}, 0
    for number, row in enumerate(case.rows, 1):
        data = row.encode()
        end = start + len(data)
        spans[start, end] = number, sha256(data).hexdigest()
        start = end + 1
    seats = report.get("seats", ())
    seat = seats[0] if len(seats) == 1 else {}
    lines, invalid = set(), 0
    for citation in seat.get("source_citations", ()):
        if citation["field"] != "rationale":
            continue
        location = (citation["start"], citation["end"])
        entry = entries.get(citation["entry_id"])
        if (entry is None or location not in spans or not entry["start"] <= location[0] < location[1] <= entry["end"]
                or spans[location][1] != citation["quote_sha256"]):
            invalid += 1
        else:
            lines.add(spans[location][0])
    verdict = report.get("recommendation") if seat.get("status") == "voted" else None
    diagnostics = seat.get("provider_diagnostics") or {}
    routes = diagnostics.get("routes", [])
    native_input = [route["native_input"] for route in routes if "native_input" in route]
    return {
        "expected": case.expected, "verdict": verdict, "verdict_correct": verdict == case.expected,
        "cited_lines": sorted(lines), "decisive_lines": list(case.decisive_lines), "invalid_citations": invalid,
        "grounded": not invalid and set(case.decisive_lines) <= lines,
        "false_blame": case.expected == "contradicted" and verdict == "supported",
        "overclaimed_missing_evidence": case.expected == "insufficient" and verdict in ("supported", "contradicted"),
        "seat_status": seat.get("status"), "usage": seat.get("usage"),
        "provider_failure": diagnostics.get("failure"), "native_input": native_input,
    }


def run_case(args, shared_env, root, identifier, case, rubric):
    directory = root / identifier
    directory.mkdir()
    evidence = directory / "evidence.txt"
    evidence.write_text(case.evidence, encoding="utf-8")
    (directory / "question.txt").write_text(f"Hypothesis: {case.hypothesis}\n\n{rubric}\n", encoding="utf-8")
    env = {**shared_env, **replacement.isolated_environment(directory)}
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    row = {"id": identifier, "state": "preflight_failed", "steps": {}}

    def invoke(label, *options):
        began = perf_counter()
        status, timed_out, output, error = replacement.invoke(
            args.wairu, ["--config", str(args.config), *options], env, directory, args.timeout,
        )
        try:
            result = json.loads(output)
        except (ValueError, UnicodeError):
            result = None
        row["steps"][label] = {
            "exit_code": status, "timed_out": timed_out, "wall_s": round(perf_counter() - began, 3),
            "failure": command_failure(status, timed_out, result, error),
        }
        if isinstance(result, dict):
            write_json(directory / f"{label}.json", result)
            return result
        return {}

    budget = invoke("budget", "budget", "create", "--usd", args.usd, "--max-output-tokens", str(args.output_tokens))
    if not (budget_id := budget.get("budget_id")):
        return row
    options = [
        "council", "run", "--method", "single", "--max-rounds", "1", "--budget", budget_id,
        "--guarded-stream", "--seat", f"reviewer={args.route}", "--seat-timeout", str(args.seat_timeout),
        "--structured-ballots", "--line-citations", "--require-citations", "--source-workspace",
        "--question-file", str(directory / "question.txt"),
        "--max-output-tokens", str(args.output_tokens),
    ]
    if args.enforce_coverage:
        for line in range(1, len(case.rows) + 1):
            options.extend(("--cite", f"reviewer=evidence.txt:{line}-{line}"))
        for line in case.decisive_lines:
            options.extend(("--require-cite", f"reviewer=evidence.txt:{line}-{line}"))
    else:
        options.extend(("--cite", f"reviewer=evidence.txt:1-{len(case.rows)}"))
    if args.role:
        options.extend(("--seat-role", f"reviewer={args.role}"))
    for option in OPTIONS:
        options.extend(("--option", option))
    preview = invoke("preview", *options, "--preview-roster")
    if not preview.get("roster_preview") or not preview.get("evidence_preview"):
        return row
    roster, sources = preview["roster_preview"], preview["evidence_preview"]
    ceiling = roster.get("one_attempt_total_nusd")
    packet = sources.get("sources", {})
    grants = packet.get("seats", {}).get("reviewer", ())
    required = packet.get("required_rationale", {}).get("reviewer", ())
    expected_grants = len(case.rows) if args.enforce_coverage else 1
    expected_required = len(case.decisive_lines) if args.enforce_coverage else 0
    if (roster.get("max_model_calls") != 1 or len(grants) != expected_grants or len(required) != expected_required
            or type(ceiling) is not int or not 0 <= ceiling <= roster["available_nusd"]):
        row["refusal"] = "changed_scope_or_budget"
        return row
    row.update(state="ready", budget_id=budget_id, quoted_ceiling_nusd=ceiling)
    if not args.dispatch:
        return row

    trace = directory / "council.trace.jsonl"
    report = invoke("memo", *options, "--expect-roster", roster["sha256"], "--expect-evidence", sources["sha256"],
                    "--trace-file", str(trace), "--trace-context", "--trace-http")
    ledger = invoke("ledger", "budget", "show", budget_id, "--attempts")
    row["ledger"] = {key: ledger.get(key) for key in ("settled", "held", "unconfirmed_hold")}
    attempts = ledger.get("attempts") or ()
    row["attempt_states"] = dict(Counter(attempt["state"] for attempt in attempts))
    row["state"] = "reviewed" if report.get("council_id") and len(attempts) == 1 else "incomplete"
    row["council_id"] = report.get("council_id")
    row["grade"] = grade(case, report, {key: packet["entries"][key] for key in grants})
    row["source_preserved"] = evidence.read_bytes() == case.evidence.encode()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Local JSON with the pinned journal sources.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for evidence, receipts and reports.")
    parser.add_argument("--wairu", type=Path, default=Path(sys.executable).with_name("wairu"))
    parser.add_argument("--config", type=Path, help="Explicit profile for the guarded reviewer route.")
    parser.add_argument("--route", help="Reviewer INSTANCE:MODEL with optional reasoning effort.")
    parser.add_argument("--role", help="Bind a Grimoire role to the reviewer at admission.")
    parser.add_argument("--env-file", type=Path, help="Load only the --credential name from this dotenv file.")
    parser.add_argument("--credential", help="Name of the environment variable used by the provider profile.")
    parser.add_argument("--usd", default="0.005", help="Managed ledger ceiling per case in USD.")
    parser.add_argument("--dispatch", action="store_true", help="Send one bounded inference request per case.")
    parser.add_argument("--enforce-coverage", action="store_true",
                        help="Make each decisive line an operator-required grant.")
    parser.add_argument("--output-tokens", type=int, default=2048)
    parser.add_argument("--seat-timeout", type=int, default=60)
    parser.add_argument("--timeout", type=int, default=100)
    parser.add_argument("--seed", type=int, default=567)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--expect-pack", help="Refuse a changed case pack before making provider calls.")
    parser.add_argument("--case", action="append", help="Run only the given opaque case ID. Repeat for multiple cases.")
    parser.add_argument("--rubric-file", type=Path, help="Replace the grading instructions sent to the reviewer.")
    args = parser.parse_args()
    if bool(args.config) != bool(args.route) or (args.dispatch and not args.config):
        parser.error("Use --config and --route together for provider runs.")
    if bool(args.env_file) != bool(args.credential) or min(args.output_tokens, args.seat_timeout, args.jobs) < 1:
        parser.error("Pair --env-file with --credential and choose positive limits.")
    if args.timeout <= args.seat_timeout:
        parser.error("The process timeout must exceed the seat timeout.")
    try:
        usd = Decimal(args.usd)
    except InvalidOperation:
        parser.error("The per-case budget must be a positive USD amount.")
    if not usd.is_finite() or usd <= 0:
        parser.error("The per-case budget must be a positive USD amount.")
    cases = build_cases(json.loads(args.manifest.read_bytes()))
    random.Random(args.seed).shuffle(cases)
    indexed = [(f"case-{index:02d}", case) for index, case in enumerate(cases, 1)]
    packed = [{"id": identifier, **asdict(case)} for identifier, case in indexed]
    if args.case:
        selected = set(args.case)
        if selected - {identifier for identifier, _ in indexed}:
            parser.error("Select case IDs from the frozen pack.")
        indexed = [(identifier, case) for identifier, case in indexed if identifier in selected]
    rubric = args.rubric_file.read_text(encoding="utf-8").strip() if args.rubric_file else RUBRIC
    if not rubric:
        parser.error("The review rubric must be nonempty.")
    digest = contract_digest({"rubric": rubric, "cases": packed})
    if args.expect_pack and digest != args.expect_pack:
        parser.error("The rebuilt case pack differs from the expected digest.")
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(root / "key.json", {"sha256": digest, "cases": packed})
    write_json(root / "cards.json", {"rubric": rubric, "cases": [
        {"id": identifier, "hypothesis": case.hypothesis, "rows": case.rows} for identifier, case in indexed
    ]})
    env = os.environ.copy()
    if args.env_file:
        key = dotenv_values(args.env_file, interpolate=False).get(args.credential)
        if not key:
            parser.error("The configured credential was absent from the env file.")
        env[args.credential] = key
    if args.config:
        args.config, args.wairu = args.config.resolve(strict=True), args.wairu.resolve(strict=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(run_case, args, env, root, identifier, case, rubric) for identifier, case in indexed]
            completed = {}
            for job in as_completed(jobs):
                row = job.result()
                completed[row["id"]] = row
                write_json(root / row["id"] / "result.json", row)
            reports = [completed[identifier] for identifier, _ in indexed]
    else:
        reports = [{"id": identifier, "state": "frozen"} for identifier, _ in indexed]
    metrics = [row["grade"] for row in reports if "grade" in row]
    result = {
        "schema": "wairu.failure-attribution-benchmark.v1", "pack_sha256": digest, "route": args.route,
        "role": args.role,
        "operator_coverage": args.enforce_coverage,
        "cases_sha256": contract_digest(packed), "rubric_sha256": sha256(rubric.encode()).hexdigest(),
        "budget_limit_usd": str(usd * len(indexed)) if args.config else None, "cases": reports,
        "returned_verdicts": sum(row["verdict"] is not None for row in metrics),
        "verdicts_correct": sum(row["verdict_correct"] for row in metrics),
        "grounded_verdicts": sum(row["verdict_correct"] and row["grounded"] for row in metrics),
        "false_blame": sum(row["false_blame"] for row in metrics),
        "overclaimed_missing_evidence": sum(row["overclaimed_missing_evidence"] for row in metrics),
    }
    write_json(root / "report.json", result)
    print(json.dumps({"report": str(root / "report.json"), **{k: v for k, v in result.items() if k != "cases"}}))
    expected = "reviewed" if args.dispatch else "ready" if args.config else "frozen"
    return 0 if all(row["state"] == expected for row in reports) else 2


if __name__ == "__main__":
    raise SystemExit(main())
