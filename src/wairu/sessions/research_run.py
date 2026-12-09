"""The launch contract shared by a research study and its resumed runtime."""

from pathlib import Path

from wairu.sessions.journal import contract_digest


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
