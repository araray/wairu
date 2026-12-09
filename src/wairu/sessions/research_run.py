"""The launch contract shared by a research study and its resumed runtime."""

import re
from pathlib import Path

from wairu.sessions.journal import contract_digest

LITE_RESEARCH_PLAN = "research_lite_plan"
_PLANNING_CONTEXT_DECISIONS = {
    "admitted": "Prompt fits the planning budget",
    "input_cap": "Prompt exceeds the configured input cap",
    "model_window": "Prompt exceeds the model context budget",
    "changed_input": "Context preparation changed the planning prompt",
    "output_cap_unavailable": "The route has no declared output cap parameter",
}
_PLANNING_CONTEXT_COUNTS = {"input_tokens", "model_window", "wairu_input_limit", "output_tokens", "safety_margin_tokens"}


def seal_lite_research_plan(session_id: str, steps: list[str], *, context: dict | None = None) -> dict:
    record = {"version": 1, "session": session_id, "steps": steps}
    if context is not None:
        if (not isinstance(context, dict) or set(context) != {"decision", "window_source", *_PLANNING_CONTEXT_COUNTS}
                or not isinstance(context["decision"], str) or context["decision"] not in _PLANNING_CONTEXT_DECISIONS
                or not isinstance(context["window_source"], str) or not re.fullmatch(r"[a-z_]{1,40}", context["window_source"])
                or any(type(context[key]) is not int or not 0 <= context[key] < 2**53 for key in _PLANNING_CONTEXT_COUNTS)
                or (context["output_tokens"] > 0) != (context["decision"] == "admitted")
                or (steps and context["decision"] != "admitted")):
            raise ValueError("Invalid Lite research planning context.")
        record.update(version=2, context=context)
    return {**record, "digest": contract_digest(record)}


def read_lite_research_plan(extra: dict, session_id: str) -> dict | None:
    saved = extra.get(LITE_RESEARCH_PLAN)
    if saved is None:
        return None
    if not isinstance(saved, dict):
        raise ValueError("Invalid saved Lite research plan.")
    steps = saved.get("steps")
    if (not isinstance(steps, list) or not all(isinstance(step, str) and step for step in steps)
            or saved != seal_lite_research_plan(session_id, steps, context=saved.get("context"))):
        raise ValueError("Invalid saved Lite research plan.")
    return saved


def describe_lite_planning_context(context: dict) -> str:
    details = [_PLANNING_CONTEXT_DECISIONS[context["decision"]]]
    if count := context["input_tokens"]:
        details.append(f"{count:,} estimated input tokens")
    if limit := context["wairu_input_limit"]:
        details.append(f"{limit:,} configured input cap")
    if window := context["model_window"]:
        details.append(f"{window:,} model context ({context['window_source'].replace('_', ' ')})")
    if margin := context["safety_margin_tokens"]:
        details.append(f"{margin:,} safety margin")
    if cap := context["output_tokens"]:
        details.append(f"{cap:,} output cap")
    return " · ".join(details)


def research_plan(
    *, topic: str, goal: str, provider: str | None, model: str | None, auto_decompose: bool,
    max_iterations: int, max_cost: float, max_hours: float, output: Path | None,
    evidence_output: Path | None, retain_artifacts: bool,
) -> dict:
    plan = {
        "version": 1,
        "topic_digest": contract_digest({"topic": topic.strip()}),
        "goal": goal, "provider": provider, "model": model, "auto_decompose": auto_decompose,
        "max_iterations": max_iterations, "max_cost": max_cost, "max_hours": max_hours,
        "output": str(output.expanduser().resolve()) if output is not None else None,
        "evidence_output": str(evidence_output.expanduser().resolve()) if evidence_output is not None else None,
        "retain_artifacts": retain_artifacts,
    }
    return {**plan, "digest": contract_digest(plan)}


def restore_research_plan(
    state, topic: str, *, output: Path | None, evidence_output: Path | None, retain: bool,
) -> tuple[dict, Path | None, Path | None]:
    record = state.extra.get("research_run")
    if not isinstance(record, dict):
        raise ValueError("No saved study or research delivery is available to resume.")
    plan = dict(record)
    if plan.pop("digest", None) != contract_digest(plan) or plan.get("version") != 1:
        raise ValueError("Invalid saved research study.")
    if plan["topic_digest"] != contract_digest({"topic": topic.strip()}):
        raise ValueError("Resume this research study with its original topic.")
    report = Path(plan["output"]) if plan["output"] else None
    evidence = Path(plan["evidence_output"]) if plan["evidence_output"] else None
    if (output is not None and output.expanduser().resolve() != report) or (retain and not plan["retain_artifacts"]):
        raise ValueError("Resume research with its original output choices.")
    if evidence_output is not None and evidence_output.expanduser().resolve() != evidence:
        if not state.extra.get("research_last_delivery"):
            raise ValueError("Resume research with its original evidence destination.")
        evidence = evidence_output.expanduser().resolve()
    if evidence is not None:
        if evidence == report:
            raise ValueError("Choose different files for the report and the evidence receipt.")
        if evidence.exists() or evidence.is_symlink():
            raise ValueError("Choose a new evidence file with --evidence-output to continue the study.")
        evidence = evidence.parent.resolve(strict=True) / evidence.name
    return plan, report, evidence
