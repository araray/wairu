"""Approve exact native review assignments and launch them under the local supervisor."""

from __future__ import annotations

import asyncio
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from wairu.config.resolver import resolve_config
from wairu.sessions.coding_pool import checked_destination
from wairu.sessions.journal import contract_bytes, contract_digest, default_journal
from wairu.sessions.process_jobs import (
    START_SWARM_REVIEW,
    ProcessJobs,
    job_command_digest,
    recorded_job_id,
)
from wairu.sessions.swarm_routes import MemberRoute, read_member_route, split_route
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    fresh_routes,
    operator_manifest,
    operator_swarm,
    valid_reader_grants,
    validate_submission,
    workspace_reader_roots,
)

_MODULE = "wairu.sessions.swarm_job_launch"
_INPUTS = {"description", "prompt_template", "items", "model", "member_models"}
_MAX_PROPOSAL_BYTES = 8192


def effective_review_budget(turn):
    return (turn.opened.get("swarm_scope") or {}).get("budget_id") or turn.budget_id


def review_arguments(approval):
    args = approval["arguments"]
    return {**args["manifest"], "workspace_budget": args["budget"], "reader_roots": args["reader_roots"]}


def _manifest(proposal, default):
    if not isinstance(proposal, dict) or not proposal.keys() <= _INPUTS:
        raise ValueError("Choose fresh read-only swarm assignments and configured model routes")
    args = dict(proposal)
    if not args.keys() & {"model", "member_models"}:
        args["model"] = default
    args = validate_submission(args)
    if len(contract_bytes(args)) > _MAX_PROPOSAL_BYTES:
        raise ValueError("A background review proposal must fit within 8 KiB")
    return args


def _choices(manifest):
    routes = fresh_routes(manifest, {})
    for route in routes:
        split_route(route)
    return routes if "member_models" in manifest else routes * len(manifest["items"])


@dataclass(frozen=True)
class ReviewLaunch:
    workspace: str
    turn_id: str
    step: int
    job_id: str
    arguments: dict

    @property
    def submission(self):
        return OperatorSubmission.bind(
            self.workspace, self.job_id, self.arguments["manifest"], self.arguments["budget"],
            readers=self.arguments["reader_roots"],
            destinations={grant: route["destination_revision"] for grant, route in self.arguments["routes"].items()},
        )

    @property
    def binding(self):
        submission = self.submission
        return {"batch": submission.batch, "sha256": submission.sha256}

    @property
    def argv(self):
        return [self.arguments["interpreter"], "-P", "-m", _MODULE, self.turn_id, str(self.step), self.job_id,
                contract_digest(self.arguments)]

    @property
    def label(self):
        return f"Swarm review {self.submission.batch}"

    @property
    def timeout(self):
        return self.arguments["timeout_seconds"]

    @property
    def approval(self):
        return {"command_sha256": job_command_digest(self.argv, self.workspace, self.label, self.timeout),
                "arguments": self.arguments}

    def start(self, jobs):
        if self.workspace != jobs.workspace:
            raise ValueError("The approved swarm job belongs to a different workspace")
        admission = jobs.start(
            self.argv, job_id=self.job_id, label=self.label, timeout_seconds=self.timeout, swarm_review=self.binding,
        )
        return {**admission, "batch_id": self.submission.batch}


def read_review_launch(turn, step, call, review):
    """Verify the approved plan against the original proposal and spending grant."""
    if (not turn.interactive or not turn.step_scoped or turn.planning or call["name"] != START_SWARM_REVIEW
            or not isinstance(review, dict) or review.keys() != {"command_sha256", "arguments"}):
        raise ValueError("Invalid recorded background swarm approval")
    args = review["arguments"]
    fields = {"manifest", "reader_roots", "budget", "routes", "config", "profile", "interpreter", "timeout_seconds"}
    if (not isinstance(args, dict) or args.keys() != fields
            or args["budget"] != effective_review_budget(turn)
            or not valid_reader_grants(turn.workspace, args["reader_roots"])
            or not isinstance(args["interpreter"], str) or not Path(args["interpreter"]).is_absolute()
            or type(args["timeout_seconds"]) is not int or not 1 <= args["timeout_seconds"] <= 86400
            or (args["config"] is not None and (
                not isinstance(args["config"], str) or not Path(args["config"]).is_absolute()
            ))
            or not isinstance(args["profile"], str) or not re.fullmatch(r"[0-9a-f]{64}", args["profile"])
            or not isinstance(args["manifest"], dict) or not isinstance(args["routes"], dict)):
        raise ValueError("Invalid recorded background swarm grant")
    manifest = _manifest(call["arguments"], args["manifest"].get("model"))
    if args["manifest"] != manifest or args["routes"].keys() != set(_choices(manifest)):
        raise ValueError("The background review differs from the proposed assignments")
    for grant, record in args["routes"].items():
        route = read_member_route(record)
        if (not isinstance(route, MemberRoute) or route.grant != grant or not route.destination_revision
                or route.instance != split_route(grant)[0]):
            raise ValueError("The background review has an unbound worker route")
    launch = ReviewLaunch(turn.workspace, turn.id, step, recorded_job_id(turn.id, step, call["id"]), args)
    if launch.approval != review:
        raise ValueError("The background review differs from the approved supervisor command")
    return launch


def _reader_grants(workspace, entries, config):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin

    settings = config.get("wairu", {})
    allowed = settings.get("subagents", {}).get("allow_tools")
    readers = {}
    for tool in entries:
        handler = getattr(tool, "handler", None)
        owner = getattr(handler, "__self__", None)
        if (type(owner) not in (FilesPlugin, ShellPlugin) or tool.requires_approval
                or tool.execution_target == "remote" or tool.name not in {"list_dir", "glob", "grep", "read_file", "read_file_lines"}
                or (allowed and tool.name not in allowed)
                or getattr(handler, "__func__", None) is not getattr(type(owner), tool.name, None)):
            continue
        roots = workspace_reader_roots({"allowed_dirs": owner.allowed_dirs}, Path(workspace))
        if roots:
            readers[tool.name] = roots
    if not readers:
        raise ValueError("This conversation has no local workspace readers for a background review")
    return readers


def _configuration(path):
    from wairu.sessions.code_index_job import _configuration_stamp

    effective = resolve_config(Path(path) if path else None, scope="runtime")
    if path is not None and not any(layer.source == "cli" and layer.state == "loaded" for layer in effective.layers):
        raise ValueError("The background review profile could not be loaded")
    return effective.values, _configuration_stamp(effective)


def prepare_review_launch(turn, step, call, client, service, readers):
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import GENERATION_SECONDS
    from wairu.sessions.spending import BudgetLedger

    instance, model = service.get("configured_instance"), service.get("model")
    request = turn.requests.get(turn.call_key(step, call["id"]), {}).get("swarm_job")
    default = request["arguments"]["manifest"].get("model") if request else (
        f"{instance}/{model}" if instance and model else None
    )
    manifest = _manifest(call["arguments"], default)
    grants = _choices(manifest)
    config = client.get_config_file_path()
    config = str(Path(config).resolve(strict=True)) if config else None
    effective, stamp = _configuration(config)
    budget = effective_review_budget(turn)
    cap = BudgetLedger(turn.journal, turn.workspace).status(budget)["output_token_limit"] if budget else None
    probe = SubagentsPlugin({})
    probe.set_llmcore(client)
    routes = {}
    for grant in dict.fromkeys(grants):
        route = probe.preview_member_route(grant, cap, guarded_stream=bool(budget))
        if not isinstance(route, MemberRoute) or route.instance != split_route(grant)[0]:
            raise ValueError("A background reviewer requires an exact configured instance")
        routes[grant] = replace(route, destination_revision=checked_destination(client, route.target)).record()
    return ReviewLaunch(
        turn.workspace, turn.id, step, recorded_job_id(turn.id, step, call["id"]),
        {"manifest": manifest, "reader_roots": _reader_grants(turn.workspace, readers, effective),
         "budget": budget, "routes": routes, "config": config, "profile": stamp,
         "interpreter": request["arguments"]["interpreter"] if request else sys.executable,
         "timeout_seconds": request["arguments"]["timeout_seconds"] if request else GENERATION_SECONDS + 120},
    )


def load_approved_launch(journal, workspace, turn_id, step, job_id, fingerprint):
    from wairu.sessions.coding_receipts import CodingReceipts

    with journal.transaction() as db:
        db.execute("BEGIN")
        row = db.execute("SELECT parent FROM streams WHERE workspace=? AND category='coding' AND id=?",
                         (workspace, turn_id)).fetchone()
        if row is None:
            raise ValueError("The background review has no recorded parent turn")
        owner = row["parent"]
        turn = CodingReceipts(journal, workspace, turn_id, parent=owner)
        turn.load_in(db)
    for call in turn.steps.get(step, {}).get("calls", []):
        if recorded_job_id(turn_id, step, call["id"]) != job_id:
            continue
        key = turn.call_key(step, call["id"])
        decision = turn.approvals.get(key, {})
        launch = read_review_launch(turn, step, call, decision.get("swarm_job"))
        proof = {"process_job": job_id, "command_sha256": launch.approval["command_sha256"]}
        if (owner != turn.opened.get("parent_session") or decision.get("approved") is not True
                or (turn.effects.get(key) or {}).get("proof") != proof
                or contract_digest(launch.arguments) != fingerprint):
            break
        jobs = ProcessJobs(journal, workspace, owner)
        jobs.admission(job_id, command_digest=proof["command_sha256"], terminal=False, swarm_review=launch.binding)
        return launch
    raise ValueError("The background review could not verify its original approval and job admission")


async def run_approved_launch(journal, launch):
    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    submission, prepared = launch.submission, launch.arguments
    config, stamp = await asyncio.to_thread(_configuration, prepared["config"])
    if stamp != prepared["profile"]:
        raise ValueError("The background review profile changed after approval")
    if operator_manifest(journal, launch.workspace, submission.batch, submission=submission):
        return
    args, budget = prepared["manifest"], prepared["budget"]
    routes = _choices(args)
    pins = [read_member_route(prepared["routes"][route]) for route in routes]
    runtime = await asyncio.to_thread(build_grimoire_runtime, config.get("wairu", {}).get("grimoire", {}))
    provider, model = split_route(routes[0])
    client = await _create_llmcore(prepared["config"], provider, model, grimoire_instance=runtime.grimoire)
    try:
        _, current_stamp = await asyncio.to_thread(_configuration, prepared["config"])
        if current_stamp != stamp:
            raise ValueError("The background review profile changed during startup")
        swarm = await operator_swarm(
            client, journal, launch.workspace, config, runtime, routes=routes, budget=budget,
            roles=None, reader_grants=prepared["reader_roots"],
        )
        result = await swarm.run(**args, _operator_submission=submission, _operator_route_pins=pins)
        if "batch_id" not in result:
            raise ValueError(result.get("error", "The approved background review was refused"))
    finally:
        await client.close()


def main():
    try:
        turn, step, job, fingerprint = sys.argv[1:]
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        launch = load_approved_launch(journal, workspace, turn, int(step), job, fingerprint)
        asyncio.run(run_approved_launch(journal, launch))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
