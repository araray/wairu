"""Approve exact native review assignments and launch them under the local supervisor."""

from __future__ import annotations

import asyncio
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from wairu.config.resolver import resolve_config
from wairu.exceptions import ConfigurationError
from wairu.sessions.coding_pool import checked_destination
from wairu.sessions.job_profile import job_profile_stamp, valid_job_profile_stamp
from wairu.sessions.journal import contract_bytes, contract_digest, default_journal
from wairu.sessions.process_jobs import (
    FOLLOW_SWARM_REVIEW,
    SWARM_JOB_START_TOOLS,
    JobError,
    ProcessJobs,
    job_command_digest,
    recorded_job_id,
)
from wairu.sessions.swarm_continuations import valid_source_pins
from wairu.sessions.swarm_routes import MemberRoute, read_member_route, split_worker_route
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
_OPTIONAL_EXTENSIONS = {"resume_agent_ids", "role", "member_roles"}
_INPUTS = {"description", "prompt_template", "items", "model", "member_models"} | _OPTIONAL_EXTENSIONS
_MAX_PROPOSAL_BYTES = 8192


def effective_review_budget(turn):
    return (turn.opened.get("swarm_scope") or {}).get("budget_id") or turn.budget_id


def review_arguments(approval):
    args = approval["arguments"]
    targets = [{key: row[key] for key in ("agent_id", "source_id", "generation")} for row in args.get("source_pins", ())]
    return {**args["manifest"], "workspace_budget": args["budget"], "reader_roots": args["reader_roots"],
            **({"sources": targets, "models": list(args["routes"])} if targets else {}),
            **({"role_revisions": args["role_pins"]} if "role_pins" in args else {})}


def _manifest(call, default):
    proposal = call["arguments"]
    if call["name"] == FOLLOW_SWARM_REVIEW:
        if not isinstance(proposal, dict) or proposal.keys() != {"resume_agent_ids"}:
            raise ValueError("Map stable reviewer IDs to their new instructions")
        args = {"description": "Follow up with saved reviewers", **proposal}
    else:
        if not isinstance(proposal, dict) or not proposal.keys() <= _INPUTS:
            raise ValueError("Choose fresh read-only swarm assignments and configured model routes")
        args = {name: value for name, value in proposal.items() if name not in _OPTIONAL_EXTENSIONS or value is not None}
        if not args.get("items"):
            raise ValueError("Include fresh items, or use follow_swarm_review for a continuation-only batch")
        if not args.keys() & {"model", "member_models"}:
            args["model"] = default
    args = validate_submission(args, minimum_fresh=2)
    if sources := args.get("resume_agent_ids"):
        args["resume_agent_ids"] = dict(sorted(sources.items()))
    else:
        args.pop("resume_agent_ids", None)
    if not any(args.get("member_roles", [])):
        args.pop("member_roles", None)
    if len(contract_bytes(args)) > _MAX_PROPOSAL_BYTES:
        raise ValueError("A background review proposal must fit within 8 KiB")
    return args


def _choices(manifest):
    routes = fresh_routes(manifest, {})
    for route in routes:
        split_worker_route(route)
    return routes


def _role_selectors(manifest):
    return set(filter(None, manifest.get("member_roles", [manifest.get("role")])))


def _valid_role_pins(pins, selectors):
    from wairu.sessions.coordination_roles import PINNED_ROLE_REFERENCE

    return isinstance(pins, dict) and pins.keys() == selectors and all(
        isinstance(pin, str) and PINNED_ROLE_REFERENCE.fullmatch(pin)
        and selector in (pin, pin.split("@", 1)[0]) for selector, pin in pins.items()
    )


def _review_runtime(config):
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    try:
        return build_grimoire_runtime(config.get("wairu", {}).get("grimoire", {}))
    except ConfigurationError as exc:
        raise ValueError("The configured Grimoire review runtime could not be loaded") from exc


def _pin_roles(config, manifest, reader_runes):
    from wairu.sessions.coordination_roles import pinned_role_selector
    from wairu.sessions.swarm_roles import checked_launch_roles

    runtime = _review_runtime(config)
    pins = {}
    for selector, bound in checked_launch_roles(runtime, manifest).items():
        missing = sorted(set(bound.descriptor.required_runes) - reader_runes)
        if missing:
            raise ValueError(f"{bound.descriptor.id} requires ungranted reader runes: {', '.join(missing)}")
        pins[selector] = pinned_role_selector(bound)
    return pins


@dataclass(frozen=True)
class ReviewLaunch:
    workspace: str
    turn_id: str
    step: int
    job_id: str
    arguments: dict

    @property
    def assignments(self):
        args = self.arguments["manifest"].copy()
        pins = self.arguments.get("role_pins") or {}
        if "role" in args:
            args["role"] = pins[args["role"]]
        if "member_roles" in args:
            args["member_roles"] = [pins[role] if role else None for role in args["member_roles"]]
        return args

    @property
    def submission(self):
        return OperatorSubmission.bind(
            self.workspace, self.job_id, self.assignments, self.arguments["budget"],
            readers=self.arguments["reader_roots"],
            destinations={grant: route["destination_revision"] for grant, route in self.arguments["routes"].items()},
            source_pins=self.arguments.get("source_pins"),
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

    def require_credentials(self, check):
        if check is not None:
            check(tuple(read_member_route(route) for route in self.arguments["routes"].values()))

    def start(self, jobs, *, credential_check=None):
        if self.workspace != jobs.workspace:
            raise ValueError("The approved swarm job belongs to a different workspace")
        if credential_check is not None:
            try:
                admitted = jobs.admission(
                    self.job_id, command_digest=self.approval["command_sha256"], terminal=False, swarm_review=self.binding,
                )
            except JobError:
                self.require_credentials(credential_check)
            else:
                return {**admitted, "batch_id": self.submission.batch}
        admission = jobs.start(
            self.argv, job_id=self.job_id, label=self.label, timeout_seconds=self.timeout, swarm_review=self.binding,
        )
        return {**admission, "batch_id": self.submission.batch}


def read_review_launch(turn, step, call, review):
    """Verify the approved plan against the original proposal and spending grant."""
    if (not turn.interactive or not turn.step_scoped or turn.planning or call["name"] not in SWARM_JOB_START_TOOLS
            or not isinstance(review, dict) or review.keys() != {"command_sha256", "arguments"}):
        raise ValueError("Invalid recorded background swarm approval")
    args = review["arguments"]
    fields = {"manifest", "reader_roots", "budget", "routes", "config", "profile", "interpreter", "timeout_seconds"}
    budget = effective_review_budget(turn)
    if (not isinstance(args, dict) or args.keys() - {"source_pins", "role_pins"} != fields
            or (args["budget"] is not None and (not isinstance(args["budget"], str) or not args["budget"]))
            or not valid_reader_grants(turn.workspace, args["reader_roots"])
            or not isinstance(args["interpreter"], str) or not Path(args["interpreter"]).is_absolute()
            or type(args["timeout_seconds"]) is not int or not 1 <= args["timeout_seconds"] <= 86400
            or (args["config"] is not None and (
                not isinstance(args["config"], str) or not Path(args["config"]).is_absolute()
            ))
            or not valid_job_profile_stamp(args["profile"])
            or not isinstance(args["manifest"], dict) or not isinstance(args["routes"], dict)):
        raise ValueError("Invalid recorded background swarm grant")
    manifest = _manifest(call, args["manifest"].get("model"))
    sources = manifest.get("resume_agent_ids") or {}
    selectors = _role_selectors(manifest)
    fresh = set(_choices(manifest))
    if (args["manifest"] != manifest or not args["routes"]
            or ((not sources or budget is not None) and args["budget"] != budget)
            or bool(sources) != ("source_pins" in args) or bool(selectors) != ("role_pins" in args)
            or (sources and not valid_source_pins(args["source_pins"], list(sources)))
            or (selectors and not _valid_role_pins(args["role_pins"], selectors))
            or not fresh <= args["routes"].keys() or (not sources and fresh != args["routes"].keys())):
        raise ValueError("The background review differs from the proposed assignments")
    for grant, record in args["routes"].items():
        route = read_member_route(record)
        if (not isinstance(route, MemberRoute) or route.grant != grant or not route.destination_revision
                or route.instance != split_worker_route(grant)[0]):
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
    runes = {}
    for tool in entries:
        handler = getattr(tool, "handler", None)
        owner = getattr(handler, "__self__", None)
        if (type(owner) not in (FilesPlugin, ShellPlugin) or tool.requires_approval
                or tool.execution_target == "remote"
                or tool.name not in {"list_dir", "glob", "grep", "read_file", "read_file_lines", "read_file_ranges"}
                or (tool.name == "read_file_ranges" and not (allowed and tool.name in allowed))
                or (allowed and tool.name not in allowed)
                or getattr(handler, "__func__", None) is not getattr(type(owner), tool.name, None)):
            continue
        roots = workspace_reader_roots({"allowed_dirs": owner.allowed_dirs}, Path(workspace))
        if roots:
            readers[tool.name] = roots
            runes[tool.name] = f"wairu/plugins/{owner.name}/{tool.name}"
    if not readers:
        raise ValueError("This conversation has no local workspace readers for a background review")
    return readers, runes


def _configuration(path, *, expected=None):
    effective = resolve_config(Path(path) if path else None, scope="runtime")
    if path is not None and not any(layer.source == "cli" and layer.state == "loaded" for layer in effective.layers):
        raise ValueError("The background review profile could not be loaded")
    return effective.values, job_profile_stamp(effective, expected=expected)


def prepare_review_launch(turn, step, call, client, service, readers, jobs, *, credential_check=None):
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import GENERATION_SECONDS
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_follow_up import scoped_follow_up

    instance, model = service.get("configured_instance"), service.get("model")
    request = turn.requests.get(turn.call_key(step, call["id"]), {}).get("swarm_job")
    default = request["arguments"]["manifest"].get("model") if request else (
        f"{instance}/{model}" if instance and model else None
    )
    manifest = _manifest(call, default)
    config = client.get_config_file_path()
    config = str(Path(config).resolve(strict=True)) if config else None
    effective, stamp = _configuration(config, expected=request["arguments"]["profile"] if request else None)
    budget = effective_review_budget(turn)
    roots, runes = _reader_grants(turn.workspace, readers, effective)
    follow = None
    grants = _choices(manifest)
    if instructions := manifest.get("resume_agent_ids"):
        follow = scoped_follow_up(turn.journal, turn.workspace, instructions, jobs=jobs)
        follow.require_readers(roots)
        if budget is not None and budget != follow.budget:
            raise ValueError("Follow up under the selected reviewers' original spending budget")
        budget, roots = follow.budget, follow.readers
        grants = [*follow.routes, *grants]
    cap = BudgetLedger(turn.journal, turn.workspace).status(budget)["output_token_limit"] if budget else None
    probe = SubagentsPlugin({})
    probe.set_llmcore(client)
    routes = {}
    for grant in dict.fromkeys(grants):
        route = probe.preview_member_route(grant, cap, guarded_stream=bool(budget))
        if not isinstance(route, MemberRoute) or route.instance != split_worker_route(grant)[0]:
            raise ValueError("A background reviewer requires an exact configured instance")
        routes[grant] = route
    if credential_check is not None:
        credential_check(routes.values())
    sealed = {}
    for grant, route in routes.items():
        route = replace(route, destination_revision=checked_destination(client, route.target))
        if follow is not None and grant in follow.routes and route != follow.routes[grant]:
            raise ValueError("The original background reviewer destination changed")
        sealed[grant] = route.record()
    selectors = _role_selectors(manifest)
    role_pins = _pin_roles(effective, manifest, {runes[name] for name in roots}) if selectors else {}
    return ReviewLaunch(
        turn.workspace, turn.id, step, recorded_job_id(turn.id, step, call["id"]),
        {"manifest": manifest, "reader_roots": roots,
         "budget": budget, "routes": sealed, "config": config, "profile": stamp,
         **({"source_pins": follow.sources} if follow is not None else {}),
         **({"role_pins": role_pins} if role_pins else {}),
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
        if "source_pins" in launch.arguments and not operator_manifest(
            journal, workspace, launch.submission.batch, submission=launch.submission,
        ):
            from wairu.sessions.swarm_follow_up import scoped_follow_up

            try:
                grants = scoped_follow_up(journal, workspace, launch.assignments["resume_agent_ids"], jobs=jobs)
            except ValueError as exc:
                raise ValueError("A reviewer changed after approval or its original grant was withdrawn") from exc
            routes = launch.arguments["routes"]
            if (grants.sources != launch.arguments["source_pins"] or grants.readers != launch.arguments["reader_roots"]
                    or grants.budget != launch.arguments["budget"]
                    or routes.keys() != set(_choices(launch.assignments)) | grants.routes.keys()
                    or any(routes[key] != route.record() for key, route in grants.routes.items())):
                raise ValueError("A reviewer changed after the follow-up was approved")
        return launch
    raise ValueError("The background review could not verify its original approval and job admission")


async def run_approved_launch(journal, launch):
    from wairu.cli.commands.print_cmd import _create_llmcore

    submission, prepared = launch.submission, launch.arguments
    config, stamp = await asyncio.to_thread(_configuration, prepared["config"], expected=prepared["profile"])
    if stamp != prepared["profile"]:
        raise ValueError("The background review profile changed after approval")
    if operator_manifest(journal, launch.workspace, submission.batch, submission=submission):
        return
    args, budget = launch.assignments, prepared["budget"]
    pins = {grant: read_member_route(route) for grant, route in prepared["routes"].items()}
    fresh = _choices(args)
    default = fresh[0] if fresh else next(iter(pins))
    runtime = await asyncio.to_thread(_review_runtime, config)
    provider, model, _ = split_worker_route(default)
    client = await _create_llmcore(prepared["config"], provider, model, **runtime.llmcore_options())
    try:
        _, current_stamp = await asyncio.to_thread(_configuration, prepared["config"], expected=stamp)
        if current_stamp != stamp:
            raise ValueError("The background review profile changed during startup")
        swarm = await operator_swarm(
            client, journal, launch.workspace, config, runtime, routes=list(pins), budget=budget,
            roles=sorted(_role_selectors(args)) or None, reader_grants=prepared["reader_roots"],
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
