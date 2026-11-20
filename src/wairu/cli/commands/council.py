"""Collect an independent advisory round from an operator-selected model council."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import sqlite3
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from wairu.integrations.grimoire_runtime import build_grimoire_runtime
from wairu.sessions.journal import JournalWriter, default_journal
from wairu.sessions.spending import BudgetGuard, BudgetLedger, require_guarded_chat
from wairu.sessions.swarm_receipts import read_swarm

app = typer.Typer(help="Consult an operator-selected council of model routes.")


@dataclass(frozen=True)
class Seat:
    name: str
    provider: str
    model: str

    @property
    def target(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_seats(specs: list[str]) -> list[Seat]:
    seats = []
    for spec in specs:
        match = re.fullmatch(r"([\w.-]+)=([\w.-]+)/([^?#\s]+)", spec)
        if not match:
            raise ValueError("Use --seat NAME=PROVIDER/MODEL with an explicit model.")
        seats.append(Seat(*match.groups()))
    if len(seats) < 2 or len({s.name for s in seats}) != len(seats):
        raise ValueError("Choose at least two uniquely named seats.")
    return seats


def _ballot(text: str, options: list[str]) -> dict[str, Any]:
    def fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate ballot fields")
        return result

    ballot = json.loads(text, object_pairs_hook=fields)
    required = ("rationale", "strongest_objection", "verification")
    if not isinstance(ballot, dict) or set(ballot) != {"choice", *required}:
        raise ValueError("invalid ballot fields")
    if ballot["choice"] is not None and ballot["choice"] not in options:
        raise ValueError("choice outside the supplied options")
    if any(not isinstance(ballot[k], str) or not ballot[k].strip() for k in required):
        raise ValueError("missing ballot explanation")
    return ballot


async def _consult(
    llm: Any,
    seat: Seat,
    brief: str,
    system: str,
    options: list[str],
    seat_seconds: int,
    guard: BudgetGuard | None = None,
) -> dict:
    record = {"seat": seat.name, "requested": seat.target, "resolved": None, "usage": None}
    try:
        text, usage = await asyncio.wait_for(
            llm.chat_with_usage(
                brief,
                system_message=system,
                target=seat.target,
                save_session=False,
                enable_rag=False,
                tools=None,
                max_tokens=1200,
                **({"spend_guard": guard} if guard else {}),
            ),
            timeout=seat_seconds,
        )
    except asyncio.TimeoutError:
        return {**record, "status": "timed_out"}
    except Exception as exc:
        if guard and (status := guard.failure_status(exc)):
            return {**record, "status": status, "error": str(exc)}
        return {**record, "status": "failed", "error_type": type(exc).__name__}

    provider, model = usage.provider, usage.model
    record["resolved"] = f"{provider}:{model}" if provider and model else None
    reported = getattr(usage, "reported_model", None)
    if isinstance(reported, str) and reported.strip():
        record["reported_model"] = reported
    record["usage"] = {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }
    # Keep the contribution even when its identity or ballot cannot qualify.
    record["response"] = text
    if record["resolved"] is None:
        return {**record, "status": "identity_unknown"}
    if (provider, model) != (seat.provider, seat.model):
        return {**record, "status": "route_mismatch"}
    try:
        ballot = _ballot(text, options)
    except (TypeError, ValueError):
        return {**record, "status": "invalid_ballot"}
    return {
        **record,
        "status": "abstained" if ballot["choice"] is None else "voted",
        "ballot": ballot,
    }


async def _round(
    config: Path | None,
    grimoire: dict,
    seats: list[Seat],
    question: str,
    options: list[str],
    seat_seconds: int,
    rounds: int,
    evidence: dict | None,
    writer: JournalWriter | None,
    budget_id: str | None = None,
) -> dict:
    from wairu.cli.commands.print_cmd import _create_llmcore

    runtime = build_grimoire_runtime(grimoire)
    system = runtime.render_system("wairu/council/independent_review")
    material = {"question": question, "options": options}
    if evidence is not None:
        material["review_evidence"] = evidence
    if budget_id:
        ledger = BudgetLedger(
            writer.journal if writer else default_journal(), str(Path.cwd().resolve())
        )
        await asyncio.to_thread(ledger.status, budget_id)
        council_id = writer.id if writer else uuid.uuid4().hex
    if writer:
        await writer.record(
            "open",
            "council.opened",
            {
                "version": 1,
                **({"budget_id": budget_id} if budget_id else {}),
                **material,
                "round_limit": rounds,
                "roster": [{"seat": seat.name, "target": seat.target} for seat in seats],
                "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            },
        )
    llm = await _create_llmcore(config, seats[0].provider, seats[0].model, runtime.grimoire)
    history = []
    try:
        if "target" not in inspect.signature(llm.chat).parameters or not callable(
            getattr(llm, "chat_with_usage", None)
        ):
            raise ValueError("This llmcore build must support pinned targets and chat_with_usage.")
        if budget_id:
            require_guarded_chat(llm)
        limit = asyncio.Semaphore(3)

        async def consult(seat: Seat, brief: str, number: int) -> dict:
            async with limit:
                guard = (
                    await asyncio.to_thread(
                        ledger.bind,
                        budget_id,
                        f"council/{council_id}/round/{number}/seat/{seat.name}",
                    )
                    if budget_id
                    else None
                )
                record = await _consult(llm, seat, brief, system, options, seat_seconds, guard)
                if writer:
                    await writer.record(
                        f"{number}:{seat.name}",
                        "seat.returned",
                        {"round": number, "record": record},
                    )
                return record

        for number in range(1, rounds + 1):
            brief = json.dumps(material, ensure_ascii=False)
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(consult(seat, brief, number)) for seat in seats]
            records = [task.result() for task in tasks]
            decision = summarize_round(question, options, seats, records)
            decision["publication"] = "independent" if number == 1 else "previous-round"
            if writer:
                await writer.record(
                    f"seal-{number}",
                    "round.sealed",
                    {"round": number, "brief_sha256": hashlib.sha256(brief.encode()).hexdigest()},
                )
            history.append(decision)
            material["previous_round"] = [
                {"seat": r["seat"], "status": r["status"], "ballot": r.get("ballot")}
                for r in records
            ]
    finally:
        await llm.close()
    report = dict(history[-1])
    if len(history) > 1:
        report["rounds"] = history
    if budget_id:
        report["budget"] = await asyncio.to_thread(ledger.status, budget_id)
        report["council_id"] = council_id
    if evidence:
        report["review_evidence"] = evidence
    if writer:
        report["council_id"] = writer.id
        await writer.record("memo", "council.closed", report)
    return report


def summarize_round(
    question: str, options: list[str], seats: list[Seat], records: list[dict]
) -> dict:
    votes = Counter(r["ballot"]["choice"] for r in records if r["status"] == "voted")
    recommendation = None
    support = {}
    for option in options:
        agreeing = [r for r in records if r["status"] == "voted" and r["ballot"]["choice"] == option]
        resolved = {r["resolved"] for r in agreeing}
        model_ids = {
            (r["resolved"].partition(":")[0], r.get("reported_model") or r["resolved"].partition(":")[2])
            for r in agreeing
        }
        support[option] = {
            "distinct_routes": len(resolved),
            "distinct_model_identities": len(model_ids),
            "route_only_seats": [r["seat"] for r in agreeing if not r.get("reported_model")],
        }
        if votes[option] > len(seats) // 2 and len(resolved) >= 2 and len(model_ids) >= 2:
            recommendation = option
    return {
        "schema": "wairu.council.round.v1",
        "question": question,
        "options": options,
        "publication": "independent",
        "seats": records,
        "votes": {k: votes[k] for k in options},
        "support": support,
        "recommendation": recommendation,
        "status": "advisory" if recommendation is not None else "unresolved",
    }


def swarm_evidence(batch: str, ordinals: list[int]) -> dict:
    roster = read_swarm(default_journal(), str(Path.cwd().resolve()), batch)
    known = {member["ordinal"] for member in roster["members"]}
    if len(set(ordinals)) != len(ordinals) or set(ordinals) - known:
        raise ValueError("Select each existing swarm ordinal at most once.")
    members = []
    for member in roster["members"]:
        if ordinals and member["ordinal"] not in ordinals:
            continue
        result = member.get("result") or {}
        members.append(
            {
                "id": member["id"],
                "item": member["item"],
                "state": member["state"],
                "generation": member.get("generation", 1),
                "summary": result.get("summary"),
                **({k: member[k] for k in ("agent_id", "source_id", "source_generation")} if member.get("source_id") else {}),
                **({"requested_route": member["requested_route"]} if "requested_route" in member else {}),
                **({"last_service": result["last_service"]} if "last_service" in result else {}),
            }
        )
    packet = {
        "batch_id": batch,
        "through_seq": roster["through_seq"],
        "members": members,
        "provenance": "worker-reported; source freshness unverified",
    }
    encoded = json.dumps(packet, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) > 65_536:
        raise ValueError("Review evidence exceeds 64 KiB. Select fewer ordinals with --member.")
    return {**packet, "sha256": hashlib.sha256(encoded).hexdigest()}


@app.command("list")
def list_councils() -> None:
    """List locally recorded councils for this working directory."""
    try:
        rows = default_journal().streams(str(Path.cwd().resolve()), "council")
    except FileNotFoundError:
        rows = []
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(rows))


@app.command("show")
def show(council_id: str) -> None:
    """Read a completed memo or partial seat receipts without consulting a model."""
    try:
        events = list(default_journal().replay(str(Path.cwd().resolve()), "council", council_id))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if events and events[-1]["kind"] == "council.closed":
        report = events[-1]["body"]
    else:
        report = {"council_id": council_id, "status": "incomplete", "events": events}
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


@app.command("run")
def run(
    ctx: typer.Context,
    question_file: Path = typer.Option(..., "--question-file", exists=True, dir_okay=False),
    seat: list[str] = typer.Option(..., "--seat", help="Repeat NAME=PROVIDER/MODEL for each seat."),
    option: list[str] = typer.Option(..., "--option", help="Repeat for each alternative."),
    timeout: int = typer.Option(120, "--seat-timeout", min=1, help="Seconds per seat per round."),
    budget: str | None = typer.Option(
        None,
        "--budget",
        help="Share an existing workspace spending limit across every seat and round.",
    ),
    rounds: int = typer.Option(
        1,
        "--max-rounds",
        min=1,
        max=3,
        help="Later rounds see the preceding round's sealed ballots.",
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help="Save the brief, seat replies and memo in the private local journal.",
    ),
    swarm: str | None = typer.Option(
        None, "--swarm-evidence", help="Send the selected local swarm summaries to every seat."
    ),
    member: list[int] = typer.Option(
        [], "--member", help="Include this swarm ordinal. Repeat to select a subset."
    ),
) -> None:
    """Consult the selected seats and print the decision memo, including dissent."""
    try:
        seats = parse_seats(seat)
        question = question_file.read_text(encoding="utf-8").strip()
        options = [value.strip() for value in option]
        if (
            not question
            or len(options) < 2
            or not all(options)
            or len(set(options)) != len(options)
        ):
            raise ValueError("Provide a nonempty brief and at least two distinct nonempty options.")
        if member and not swarm:
            raise ValueError("--member requires --swarm-evidence")
        evidence = swarm_evidence(swarm, member) if swarm else None
        writer = (
            JournalWriter(default_journal(), str(Path.cwd().resolve()), "operator", "council")
            if record
            else None
        )
        cfg = ctx.obj or {}
        report = asyncio.run(
            _round(
                cfg.get("config_path"),
                cfg.get("early_config", {}).get("wairu", {}).get("grimoire", {}),
                seats,
                question,
                options,
                timeout,
                rounds,
                evidence,
                writer,
                budget,
            )
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not any(r["status"] in {"voted", "abstained"} for r in report["seats"]):
        raise typer.Exit(1)
