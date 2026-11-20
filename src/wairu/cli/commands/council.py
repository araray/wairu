"""Collect an independent advisory round from an operator-selected model council."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from wairu.integrations.grimoire_runtime import build_grimoire_runtime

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
    llm: Any, seat: Seat, brief: str, system: str, options: list[str], timeout: int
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
            ),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        return {**record, "status": "timed_out"}
    except Exception as exc:
        return {**record, "status": "failed", "error_type": type(exc).__name__}

    provider, model = usage.provider, usage.model
    record["resolved"] = f"{provider}:{model}" if provider and model else None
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
    timeout: int,
) -> dict:
    from wairu.cli.commands.print_cmd import _create_llmcore

    runtime = build_grimoire_runtime(grimoire)
    system = runtime.render_system("wairu/council/independent_review")
    brief = json.dumps({"question": question, "options": options}, ensure_ascii=False)
    llm = await _create_llmcore(config, seats[0].provider, seats[0].model, runtime.grimoire)
    try:
        if "target" not in inspect.signature(llm.chat).parameters or not callable(
            getattr(llm, "chat_with_usage", None)
        ):
            raise ValueError("This llmcore build must support pinned targets and chat_with_usage.")
        limit = asyncio.Semaphore(3)

        async def consult(seat: Seat) -> dict:
            async with limit:
                return await _consult(llm, seat, brief, system, options, timeout)

        records = await asyncio.gather(*(consult(seat) for seat in seats))
    finally:
        await llm.close()
    votes = Counter(r["ballot"]["choice"] for r in records if r["status"] == "voted")
    recommendation = None
    for option, count in votes.items():
        supporters = {r["resolved"] for r in records if r.get("ballot", {}).get("choice") == option}
        if count > len(seats) // 2 and len(supporters) >= 2:
            recommendation = option
    return {
        "schema": "wairu.council.round.v1",
        "question": question,
        "options": options,
        "publication": "independent",
        "seats": records,
        "votes": {k: votes[k] for k in options},
        "recommendation": recommendation,
        "status": "advisory" if recommendation is not None else "unresolved",
    }


@app.command("run")
def run(
    ctx: typer.Context,
    question_file: Path = typer.Option(..., "--question-file", exists=True, dir_okay=False),
    seat: list[str] = typer.Option(..., "--seat", help="Repeat NAME=PROVIDER/MODEL for each seat."),
    option: list[str] = typer.Option(..., "--option", help="Repeat for each alternative."),
    timeout: int = typer.Option(120, "--seat-timeout", min=1, help="Seconds per seat."),
) -> None:
    """Run one blind round and print its JSON decision memo, including dissent."""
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
        cfg = ctx.obj or {}
        report = asyncio.run(
            _round(
                cfg.get("config_path"),
                cfg.get("early_config", {}).get("wairu", {}).get("grimoire", {}),
                seats,
                question,
                options,
                timeout,
            )
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not any(r["status"] in {"voted", "abstained"} for r in report["seats"]):
        raise typer.Exit(1)
