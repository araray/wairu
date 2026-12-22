"""Submit a detached operator swarm through the existing local job supervisor."""

from __future__ import annotations

import argparse
import asyncio
import shlex
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

from llmcore.exceptions import LLMCoreError

from wairu.sessions.journal import default_journal
from wairu.sessions.operator_swarm_jobs import (
    pinned_follow_routes,
    queue_operator_swarm,
    queue_swarm_follow,
    queue_swarm_retry,
    require_detached_credentials,
)
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.swarm_follow_up import (
    bind_operator_follow,
    follow_reader_grants,
    follow_review_index,
    saved_reviewer_page,
    writer_failure_choices,
)
from wairu.sessions.swarm_retry import fresh_worker_selection, parse_retry_options
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    check_inline_template,
    comparison_routes,
    draft_check_options,
    read_manifest,
    read_submission,
    required_edit_options,
    required_edit_path_options,
    role_options,
    validate_submission,
    validate_worker_generation_budget,
    worktree_options,
    workspace_reader_roots,
)


async def operator_swarm_command(session, action: str, arguments: str) -> str:
    if action in {"settle", "withhold"}:
        from wairu.sessions.swarm_recovery_view import parse_swarm_recovery_members
        from wairu.sessions.tasks import ConversationTasks

        members = "--member N" if action == "withhold" else "[--member N ...]"
        usage = f"Use /swarm {action} BATCH --generation G --at SEQ {members}."
        fields = arguments.split()
        if (len(fields) < 5 or fields[1:5:2] != ["--generation", "--at"]
                or not all(value.isascii() and value.isdecimal() and len(value) <= 19 and int(value) > 0
                           for value in fields[2:5:2])):
            raise ValueError(usage)
        try:
            selection = parse_swarm_recovery_members(" ".join(fields[5:]))
        except ValueError:
            raise ValueError(usage) from None
        try:
            batch = UUID(fields[0]).hex
        except ValueError:
            raise ValueError("Use the complete Swarm batch ID.") from None
        store = ConversationTasks.for_session(session)
        if action == "withhold":
            from wairu.sessions.swarm_offline_settlement import withhold_saved_writer

            if len(selection) != 1:
                raise ValueError(usage)
            [member] = selection
            receipt = await asyncio.to_thread(
                withhold_saved_writer, store.journal, store.workspace, batch, member, int(fields[2]), int(fields[4]),
                conversation=store.parent,
            )
            return (f"Member {member} report withheld · generation {receipt['generation']} · "
                    f"journal #{receipt['sequence']}\nUse /resume-turn to check the parent.")
        roster = await store.settle_swarm(batch, int(fields[2]), int(fields[4]), selection=selection)
        title = "Saved results published" if roster["state"] == "open" else "Swarm settled"
        members = f" · members {', '.join(str(ordinal) for ordinal in sorted(selection))}" if selection else ""
        return f"{title} · generation {roster['generation']} · {roster['state']}{members} · {batch}"
    if action == "research-findings":
        from wairu.sessions.swarm_timeline import swarm_research_findings_command

        return await asyncio.to_thread(swarm_research_findings_command, arguments, conversation=session.session_id)
    if action == "preview-memory":
        from wairu.cli.commands.swarm import swarm_memory_command

        return await asyncio.to_thread(swarm_memory_command, session.config_path, arguments)
    if action in {"pause", "continue"}:
        from wairu.sessions.swarm_control import format_dispatch_hold, set_dispatch_hold

        fields = arguments.split()
        pause = action == "pause"
        if not fields and (swarm := getattr(session, "_swarm", None)) is not None:
            receipt = await swarm.hold_active_dispatch(pause=pause)
        elif len(fields) == 3 and fields[1] == "--generation" and fields[2].isascii() and fields[2].isdecimal():
            receipt = await asyncio.to_thread(
                set_dispatch_hold, default_journal(), str(Path.cwd().resolve()), fields[0], int(fields[2]), pause=pause,
            )
        else:
            raise ValueError(f"Use /swarm {action} BATCH --generation N, or omit the target for your active swarm.")
        return f"Swarm {receipt['batch_id']} · generation {receipt['generation']}\n{format_dispatch_hold(receipt)}"
    if action == "brief":
        from wairu.sessions.swarm_brief import swarm_brief_command

        return await asyncio.to_thread(swarm_brief_command, arguments)
    if action == "launch":
        launch = OperatorSwarmLaunch.for_session(session, arguments)
        if launch.flags.draft or launch.flags.watch or launch.flags.reuse is not None:
            raise ValueError("Open Wairu in AVUI to use --draft, --watch or --reuse.")
        await launch.capture_changes()
        return await asyncio.to_thread(launch.queue, tuple(launch.change_assignments) if launch.change_assignments else None)
    if action == "follow":
        return await asyncio.to_thread(
            follow_operator_swarm, arguments, owner=session.session_id, config_path=session.config_path,
            credential_session=session,
        )
    if action == "retry":
        return await asyncio.to_thread(
            retry_operator_swarm, arguments, owner=session.session_id, config_path=session.config_path,
            credential_session=session,
        )
    if action == "relaunch":
        return await asyncio.to_thread(relaunch_operator_swarm, arguments, owner=session.session_id)
    from wairu.sessions.swarm_view import swarm_batch_report

    return await asyncio.to_thread(swarm_batch_report, action, arguments, conversation=session.session_id)


def relaunch_operator_swarm(arguments, *, owner):
    from wairu.sessions.swarm_submissions import operator_manifest

    try:
        batch = UUID(arguments.strip()).hex
    except ValueError:
        raise ValueError("Use /swarm relaunch BATCH with the complete batch ID.") from None
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    job = jobs.swarm_launch_job(batch)
    if job is None:
        raise ValueError("No matching background swarm job in this conversation.")
    if operator_manifest(jobs.session_journal, jobs.workspace, batch) is not None:
        return f"Swarm {batch} already has a roster. Use /swarm status {batch}."
    if jobs.relaunch_swarm(job["id"], batch):
        return f"Relaunched background swarm {batch} · job {job['id']}\nUse /swarm status {batch} for progress."
    return f"Background swarm {batch} is already queued or running. Use /swarm status {batch}."


def background_swarm_budget(session) -> str | None:
    """Default budget for newly launched reviews in this conversation."""
    swarm = getattr(session, "_swarm", None)
    if getattr(swarm, "enabled", False) is True:
        if budget := getattr(swarm, "budget_id", None):
            return budget
    return getattr(session, "_recorded_budget", None)


def list_operator_indexes(config, workspace, *, before=None, prefix=""):
    """List keyword snapshots within the operator workers' numbered file scope."""
    from wairu.plugins.code_index import WorkspaceCodeIndex
    from wairu.workspace_instructions import instruction_scope

    files = config.get("wairu", {}).get("plugins", {}).get("files", {})
    roots = workspace_reader_roots(files, workspace)
    if not roots or not files.get("enabled", True):
        raise ValueError("Keyword indexes require a numbered file reader in this workspace.")
    root, _ = instruction_scope(workspace)
    return WorkspaceCodeIndex(root, workspace, roots).list_keyword_generations(
        default_journal(), before=before, prefix=prefix,
    )


def _conversation_route(session) -> str | None:
    info = session.get_session_info()
    provider, model = info["provider"], info["model"]
    if "default" not in (provider, model):
        return f"{provider}:{model}"
    client = session._llmcore
    if client is None:
        return None
    try:
        active = client.get_provider(None if provider == "default" else provider)
        instance = next((name for name in client.get_available_providers() if client.get_provider(name) is active), None)
    except LLMCoreError:
        return None
    model = active.default_model if model == "default" else model
    if instance and model and model != "default":
        return f"{instance}:{model}"
    return None


def _inline_submission(flags, default_route, tasks, continued, *, member_models=None, member_roles=None,
                       reviewed_preset=None, member_workers=None, member_worktrees=None, expected_destinations=None,
                       expected_pool_reviews=None, reviewed_checks=None, review_commits=None, finding_contract=None):
    template = flags.template
    if template is not None:
        check_inline_template(template, tasks)
    args = {"description": "Operator review", "prompt_template": template or "{{item}}", "items": list(tasks)}
    if flags.draft_check:
        args["member_draft_checks"] = draft_check_options(len(tasks), flags.draft_check)
    if flags.require_edit:
        args["member_required_edits"] = required_edit_options(flags.require_edit)
    if flags.require_edit_path:
        if continued:
            raise ValueError("Use /swarm follow --require-edit-path for a saved writer.")
        args["member_required_edit_paths"] = required_edit_path_options(len(tasks), flags.require_edit_path)
    if flags.opening_source:
        args["member_opening_sources"] = flags.opening_source
    if flags.opening_query:
        args["member_opening_queries"] = flags.opening_query
    if flags.opening_symbol:
        args["member_opening_symbols"] = flags.opening_symbol
    if flags.check_base:
        args["check_base"] = True
    if review_commits:
        args["review_commits"] = review_commits
    if flags.required_ranges:
        args["member_required_reads"] = [flags.required_ranges] * len(tasks)
    if finding_contract is not None:
        args["member_required_findings"] = [finding_contract] * len(tasks)
    if flags.stream:
        args["stream"] = True
    if flags.member_timeout is not None:
        args["member_timeout_seconds"] = flags.member_timeout
    if flags.evidence_retry_turns is not None:
        args["required_evidence_retry_turns"] = flags.evidence_retry_turns
    if flags.worker_generation_budget:
        args["worker_generation_budget"] = flags.worker_generation_budget
    if flags.code_index is not None:
        args["code_index"] = flags.code_index
    if continued:
        args["resume_agent_ids"] = continued
    if reviewed_checks:
        args["resume_verifications"] = {
            worker: {"run": check.seal.get("failure", check.seal)["run"], "recheck": check.recheck}
            for worker, check in reviewed_checks.items()
        }
    if flags.compare_models:
        if any(value is not None for value in (member_models, member_roles, reviewed_preset, member_workers, member_worktrees)):
            raise ValueError("Choose direct model routes and one shared role for a comparison.")
        args.update(description="Model comparison", compare_models=True, member_models=flags.model or [])
        if flags.role is not None:
            args["role"] = flags.role
        return validate_submission(args)
    if not tasks:
        return validate_submission(args)
    if reviewed_preset is not None:
        if any(value is not None for value in (member_models, member_roles, member_worktrees)):
            raise ValueError("The selected swarm preset supplies routes and roles for fresh workers.")
        if member_workers is not None:
            args["member_workers"] = member_workers
        return validate_submission(args, preset=f"{reviewed_preset['name']}@{reviewed_preset['sha256']}")
    if member_roles is not None:
        args["member_roles"] = member_roles
    elif flags.member_role:
        args["member_roles"] = role_options(len(tasks), flags.member_role)
    elif flags.role is not None:
        args["role"] = flags.role
    if member_models is not None:
        args["member_models"] = member_models
    elif flags.model and len(flags.model) > 1:
        args["member_models"] = flags.model
    elif flags.model or flags.preset is None:
        route = flags.model[0] if flags.model else default_route
        if route is None:
            raise ValueError("Choose a model with --model INSTANCE:MODEL or a worker preset with --preset NAME.")
        args["model"] = route
    if member_workers is not None:
        args["member_workers"] = member_workers
    if member_worktrees is not None:
        args["member_worktrees"] = member_worktrees
    if expected_destinations:
        args["expected_destinations"] = expected_destinations
    if expected_pool_reviews:
        args["expected_pool_reviews"] = expected_pool_reviews
    return validate_submission(args, preset=flags.preset)


def _request_id(value):
    try:
        return UUID(value).hex if value is not None else uuid4().hex
    except ValueError:
        raise ValueError("Use a UUID for --request-id.") from None


FOLLOW_OPTIONS = {
    "--verification": (1, False, "Continue from a saved verification"),
    "--draft-check": (1, False, "Run a pinned verifier after edits"),
    "--request-id": (1, False, "Use an explicit request ID"),
    "--recheck": (0, False, "Repeat the selected verifier after edits"),
    "--require-edit": (0, False, "Require a verified change in the saved worktree"),
    "--require-edit-path": (1, True, "Require a verified change to this owned file"),
    "--finish-partial": (0, False, "Preserve verified edits and complete the saved writer's required files"),
    "--engine": (1, False, "Select lite or retain the original Darwin worker"),
    "--member-timeout": (1, False, "Limit running time in seconds"),
}


def follow_operator_swarm(arguments: str, *, owner: str, config_path, credential_session=None) -> str:
    from wairu.sessions.swarm_member_limits import parse_member_timeout

    usage = ('Use /swarm follow WORKER "INSTRUCTION" [--engine lite|darwin] [--require-edit] '
             '[--require-edit-path PATH ...] [--finish-partial] '
             '[--draft-check NAME | --verification RUN_ID [--recheck]] [--member-timeout SECONDS] [--request-id UUID].')
    fields = shlex.split(arguments)
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    if not fields or fields[0] == "--before":
        before = None
        if fields:
            if len(fields) != 2 or len(fields[1]) > 19 or not fields[1].isascii() or not fields[1].isdecimal():
                raise ValueError("Use /swarm follow [--before CURSOR].")
            before = int(fields[1])
        return _format_saved_reviewers(saved_reviewer_page(jobs, before=before))
    if len(fields) < 2:
        raise ValueError(usage)
    options = {}
    arguments = iter(fields[2:])
    for token in arguments:
        option, separator, value = token.partition("=")
        if option not in FOLLOW_OPTIONS:
            raise ValueError(usage)
        arity, repeated, _ = FOLLOW_OPTIONS[option]
        if (option in options and not repeated) or (separator and not arity):
            raise ValueError(usage)
        if not separator:
            value = next(arguments, "") if arity else True
            if isinstance(value, str) and value.startswith("--"):
                raise ValueError(usage)
        if not value:
            raise ValueError(usage)
        if repeated:
            options.setdefault(option, []).append(value)
        else:
            options[option] = value
    request = _request_id(options.get("--request-id"))
    timeout = options.get("--member-timeout")
    return _format_launch(queue_swarm_follow(jobs, *fields[:2], request, config_path=config_path,
                                             credential_session=credential_session,
                                             verification=options.get("--verification"),
                                             draft_check=options.get("--draft-check"),
                                             recheck=options.get("--recheck", False),
                                             require_edit=options.get("--require-edit", False),
                                             required_paths=options.get("--require-edit-path", ()),
                                             finish_partial=options.get("--finish-partial", False),
                                             engine=options.get("--engine"),
                                             member_timeout=parse_member_timeout(timeout) if timeout is not None else None))


def _format_saved_reviewers(page):
    lines = ["Saved reviewers"]
    for reviewer in page["reviewers"]:
        safe = "".join(char if char.isprintable() else " " for char in reviewer.item)
        item = " ".join(safe.split())[:120]
        pin = reviewer.pin
        lines.append(f"{pin['agent_id']} · g{pin['generation']} · {reviewer.route} · {item}")
    if not page["reviewers"]:
        lines.append("No reusable results on this page.")
    if page["next_before"] is not None:
        lines.append(f"Older results · /swarm follow --before {page['next_before']}")
    lines.append('/swarm follow WORKER "INSTRUCTION" · Continue a reviewer')
    return "\n".join(lines)


def retry_operator_swarm(arguments: str, *, owner: str, config_path, credential_session=None) -> str:
    fields = arguments.split()
    options = parse_retry_options(
        fields[1:], allow_cursor=True, allow_restart_members=True, allow_unknown_members=True, allow_checkout=True,
    )
    if not fields or not {"generation", "members"} <= options.keys():
        raise ValueError("Use /swarm retry BATCH --generation G --member N [--at CURSOR] "
                         "[--retry-unknown | --retry-unknown-member N]. "
                         "Use the command from /swarm recovery for a managed restart.")
    try:
        batch = UUID(fields[0]).hex
    except ValueError:
        raise ValueError("Use the batch ID shown in /tasks or /swarm status.") from None
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    fresh = fresh_worker_selection(options["members"], options.get("restart"), options.get("restart_members"))
    receipt = queue_swarm_retry(
        jobs, batch, options["generation"], options["members"], options.get("retry_unknown", False),
        uuid4().hex, config_path=config_path, cursor=options.get("reviewed_at"),
        credential_session=credential_session, fresh_members=fresh,
        retry_unknown_members=options.get("retry_unknown_members"),
        checkout_sha256=options.get("checkout_sha256"),
    )
    job = receipt["job_id"]
    return (f"Background retry queued for swarm {batch} · job {job}\n"
            f"Use /swarm status {batch} for progress or /jobs read {job} stderr for errors.")


_LAUNCH_USAGE = ('Use /swarm launch --task "PROMPT" [--task "PROMPT" ...], '
                 'use --template "Review {{item}}" [--item ITEM ...], --manifest PATH or --changes BASE[..HEAD]. '
                 'Add --continue-worker WORKER "INSTRUCTION" to include saved reviewers. In AVUI, use --draft to write assignments '
                 'and --watch to open the roster after launch.')

LAUNCH_OPTIONS = {
    "--manifest": (1, False, "Read assignments from a local manifest"),
    "--reuse": (1, False, "Open a fresh AVUI draft from a settled swarm"),
    "--compare-models": (0, False, "Give several model routes the same read-only assignment"),
    "--changes": (1, False, "Capture tracked changes against BASE, BASE..HEAD or BASE...HEAD"),
    "--staged": (0, False, "Compare the Git index with HEAD or a selected base"),
    "--unstaged": (0, False, "Compare the tracked working tree with the Git index"),
    "--verification": (1, True, "Attach a recorded check as ASSIGNMENT/RUN_ID to a commit review"),
    "--require-read": (1, True, "Require each reviewer to read SIDE:PATH:FIRST-LAST in the reviewed commits"),
    "--require-workspace-read": (1, True, "Require each reviewer to read PATH:FIRST-LAST in the workspace"),
    "--findings": (1, False, "Check a JSON findings contract against the required read ranges"),
    "--together": (0, False, "Review the selected Git patch as one cross-file change"),
    "--change-path": (1, True, "Include a literal path or directory in a Git change review"),
    "--review": (1, False, "Set the review focus for a Git change review"),
    "--budget": (1, False, "Use a workspace spending budget"),
    "--stream": (0, False, "Stream fresh read-only reviewers on exact direct routes"),
    "--member-timeout": (1, False, "Limit the running time of each reviewer in seconds"),
    "--evidence-retry-turns": (1, False, "Reserve extra turns to repair failed required evidence"),
    "--max-output-tokens": (1, False, "Limit total generation per direct Lite worker request"),
    "--reasoning-tokens": (1, False, "Limit reasoning within that token cap, or use zero to share it"),
    "--code-index": (1, False, "Grant a keyword index as COLLECTION[@GENERATION]"),
    "--preset": (1, False, "Choose a configured swarm preset"),
    "--request-id": (1, False, "Use an explicit request ID"),
    "--role": (1, False, "Assign one Grimoire role to the workers"),
    "--member-role": (1, True, "Assign a fresh reviewer a Grimoire role as POSITION=ROLE_ID"),
    "--task": (1, True, "Add a worker assignment"),
    "--template": (1, False, "Define the shared instruction with a literal {{item}} placeholder"),
    "--item": (1, True, "Add an item to substitute into the worker template"),
    "--worktree": (1, True, "Assign an existing managed worktree as POSITION=ASSIGNMENT_ID"),
    "--opening-source": (1, True, "Quote lines from the assigned Git base as POSITION=PATH:FIRST-LAST"),
    "--opening-query": (1, True, "Select opening evidence from --code-index as POSITION=QUERY"),
    "--opening-symbol": (1, True, "Quote a declaration from the assigned Git base as POSITION=PATH#SYMBOL"),
    "--draft-check": (1, True, "Run a pinned verifier check for a fresh writer as POSITION=CHECK"),
    "--require-edit": (1, True, "Require a recorded edit and changed draft from this fresh writer position"),
    "--require-edit-path": (1, True, "Require a verified native change to an owned file as POSITION=PATH"),
    "--check-base": (0, False, "Run each selected draft check before the fresh writer's first model request"),
    "--model": (1, True, "Choose a worker route"),
    "--continue-worker": (2, True, "Continue a saved worker with a new assignment"),
    "--draft": (0, False, "Open an assignment draft in AVUI"),
    "--watch": (0, False, "Follow the launch and open its roster in AVUI"),
}


def _launch_flags(arguments):
    from wairu.sessions.swarm_changes import git_review_selector
    from wairu.sessions.swarm_evidence import parse_committed_read_ranges, parse_workspace_read_ranges
    from wairu.sessions.swarm_index import parse_review_index

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for flag, (arity, repeated, help_text) in LAUNCH_OPTIONS.items():
        options = {"help": help_text}
        if not arity:
            options["action"] = "store_true"
        elif repeated:
            options["action"] = "append"
            if arity > 1:
                options.update(nargs=arity, default=[])
        elif flag in {"--max-output-tokens", "--reasoning-tokens", "--evidence-retry-turns"}:
            options["type"] = int
        parser.add_argument(flag, **options)
    try:
        flags, rest = parser.parse_known_args(shlex.split(arguments))
    except argparse.ArgumentError as exc:
        raise ValueError(_LAUNCH_USAGE) from exc
    flags.changes = git_review_selector(
        flags.changes, staged=flags.staged, unstaged=flags.unstaged, verifications=flags.verification,
        required_reads=flags.require_read,
    )
    manifest_selected = flags.manifest is not None
    if flags.require_workspace_read and any((flags.changes is not None, manifest_selected, flags.reuse is not None,
                                            flags.worktree, flags.continue_worker)):
        raise ValueError("Use --require-workspace-read with fresh read-only workspace assignments.")
    flags.required_ranges = (parse_workspace_read_ranges(flags.require_workspace_read) if flags.require_workspace_read
                             else parse_committed_read_ranges(flags.require_read or ()))
    if flags.findings is not None and not flags.required_ranges:
        raise ValueError("Use --findings with --require-read or --require-workspace-read.")
    templated = flags.template is not None
    if flags.item and not templated:
        raise ValueError("--item requires --template with a literal {{item}} placeholder.")
    if templated:
        if any((manifest_selected, flags.task, flags.changes is not None, flags.reuse is not None, flags.compare_models)):
            raise ValueError("Use the worker template as the source of assignments for this swarm.")
        check_inline_template(flags.template, flags.item or ())
    explicit = flags.task or (flags.item if not flags.draft else None)
    if flags.reuse is not None and (manifest_selected or flags.task or flags.changes is not None or flags.compare_models
                                    or flags.continue_worker):
        raise ValueError("Use --reuse BATCH as the source of assignments for a fresh draft.")
    if flags.worktree and (not explicit or manifest_selected or flags.changes is not None or flags.compare_models):
        raise ValueError("Use --worktree POSITION=ASSIGNMENT_ID with fresh --task assignments or explicit --item values.")
    if flags.draft_check and (manifest_selected or flags.changes is not None or flags.compare_models or flags.preset):
        raise ValueError("Use --draft-check POSITION=CHECK with fresh writable assignments.")
    if flags.require_edit and not flags.worktree:
        raise ValueError("Use --require-edit POSITION with a fresh --worktree assignment.")
    if flags.require_edit_path and (
        manifest_selected or flags.changes is not None or flags.compare_models or flags.preset or flags.stream
        or flags.required_ranges or (explicit and not flags.worktree)
    ):
        raise ValueError("Use --require-edit-path POSITION=PATH with a fresh worktree assignment or an AVUI draft. "
                         "For a manifest, set member_required_edit_paths.")
    if flags.opening_source and (not flags.worktree or manifest_selected):
        raise ValueError("Use --opening-source with a fresh --worktree assignment, or member_opening_sources in a manifest.")
    if flags.opening_query and (not flags.worktree or manifest_selected):
        raise ValueError("Use --opening-query with a fresh --worktree assignment, or member_opening_queries in a manifest.")
    if flags.opening_symbol and (not flags.worktree or manifest_selected):
        raise ValueError("Use --opening-symbol with a fresh --worktree assignment, or member_opening_symbols in a manifest.")
    if flags.check_base and not flags.draft_check:
        raise ValueError("Use --check-base with --draft-check POSITION=CHECK.")
    if flags.member_role and (not explicit or manifest_selected or flags.changes is not None
                              or flags.compare_models or flags.preset is not None or flags.role is not None):
        raise ValueError("Use --member-role POSITION=ROLE_ID with explicit --task or --item assignments and individual roles.")
    if rest or (flags.draft and (manifest_selected or flags.task)) or (manifest_selected and (
        not flags.manifest or flags.task or flags.model or flags.role is not None or flags.continue_worker
    )):
        raise ValueError(_LAUNCH_USAGE)
    if flags.changes is not None:
        if manifest_selected or flags.task or flags.continue_worker:
            raise ValueError("Use --changes with its generated assignments, or choose manual assignments.")
    elif flags.change_path or flags.review is not None or flags.together:
        raise ValueError("--change-path, --review and --together require --changes.")
    if flags.preset is not None and (flags.model or flags.role is not None):
        raise ValueError("Choose a swarm preset or explicit model and role fields")
    if flags.compare_models:
        if manifest_selected or flags.preset is not None or flags.continue_worker:
            raise ValueError("Compare models on one fresh read-only assignment with direct model routes.")
        if flags.model:
            flags.model = [route.replace("/", ":", 1) for route in comparison_routes(flags.model, minimum=1)]
    if flags.code_index is not None:
        parse_review_index(flags.code_index)
    if flags.member_timeout is not None:
        from wairu.sessions.swarm_member_limits import parse_member_timeout

        flags.member_timeout = parse_member_timeout(flags.member_timeout)
    flags.worker_generation_budget = {
        key: getattr(flags, key) for key in ("max_output_tokens", "reasoning_tokens") if getattr(flags, key) is not None
    }
    if flags.worker_generation_budget:
        validate_worker_generation_budget(flags.worker_generation_budget)
    return flags


def review_launch_arguments(arguments):
    """Use the shared Git review launcher for the /review operator command."""
    terms = shlex.split(arguments)
    base = terms.pop(0) if terms and not terms[0].startswith("-") else "HEAD"
    flags = [term.replace("--focus", "--review", 1) if term.partition("=")[0] == "--focus" else term for term in terms]
    return shlex.join(["--changes", base, "--together", *flags])


@dataclass(frozen=True)
class ReviewedCheck:
    seal: dict
    evidence: dict
    recheck: bool


class OperatorSwarmLaunch:
    """Bind the launch options while the operator writes or submits assignments."""

    def __init__(self, arguments, *, owner, config_path, inherited_budget, default_route=None, session=None):
        self.flags = _launch_flags(arguments)
        self.request = _request_id(self.flags.request_id)
        self.workspace = Path.cwd().resolve()
        self.owner = owner
        self.config_path = config_path
        self.default_route = default_route
        self.inherited_budget = inherited_budget
        self.budget = self._fresh_budget = self.flags.budget or inherited_budget
        self.session = session
        self.reviewed_preset = None
        self.continued = dict(self.flags.continue_worker)
        if len(self.continued) != len(self.flags.continue_worker):
            raise ValueError("Choose each saved reviewer once")
        self.reviewed_sources = None
        self.reviewed_checks: dict[str, ReviewedCheck] = {}
        self.inherited_code_index = None
        self.change_assignments = {}
        self.review_commits = None
        self.reused = None
        self.finding_contract = None
        if self.flags.findings is not None:
            from wairu.sessions.swarm_findings import validate_member_findings

            path = self.workspace / Path(self.flags.findings).expanduser()
            if not path.is_file():
                raise ValueError("Choose a regular JSON file for --findings.")
            contract = read_manifest(path, "Swarm finding")
            validate_member_findings([contract], [self.flags.required_ranges])
            self.finding_contract = contract

    @classmethod
    def for_session(cls, session, arguments):
        worker_route = getattr(session, "worker_route", None)
        default_route = worker_route.replace("/", ":", 1) if isinstance(worker_route, str) else _conversation_route(session)
        return cls(arguments, owner=session.session_id, config_path=session.config_path,
                   inherited_budget=background_swarm_budget(session), default_route=default_route,
                   session=session)

    @property
    def guided(self):
        if self.flags.template is not None:
            return self.flags.draft or not self.flags.item
        return (self.flags.manifest is None and self.flags.task is None
                and (self.flags.draft or not self.flags.continue_worker))

    async def capture_changes(self):
        if self.flags.changes is not None and not self.change_assignments:
            from wairu.sessions.swarm_changes import capture_git_review

            captured = await capture_git_review(
                self.workspace, self.flags.changes, paths=self.flags.change_path or (), focus=self.flags.review,
                together=self.flags.together, staged=self.flags.staged, unstaged=self.flags.unstaged,
                verifications=self.flags.verification,
            )
            self.change_assignments, self.review_commits = captured.assignments, captured.commits

    async def capture_reused_assignments(self):
        if self.flags.reuse is not None:
            from wairu.sessions.swarm_assignments import read_recorded_swarm_draft

            self.reused = await asyncio.to_thread(
                read_recorded_swarm_draft, default_journal(), str(self.workspace), self.flags.reuse,
            )

    def models_for(self, count):
        if self.flags.model and len(self.flags.model) > 1:
            if len(self.flags.model) != count:
                raise ValueError("Supply one --model for all assignments or one for each assignment.")
            return list(self.flags.model)
        return [(self.flags.model or [self.default_route])[0]] * count

    def review_preset(self):
        if self.guided and self.flags.preset is not None:
            self.reviewed_preset = _configured_preset(self.config_path, self.workspace, self.flags.preset)

    def browse_presets(self):
        from wairu.sessions.swarm_presets import browse_swarm_presets

        return browse_swarm_presets(*_preset_inputs(self.config_path, self.workspace))

    def choose_preset(self, preset):
        if not self.guided:
            raise ValueError("Open a swarm draft to choose worker profiles.")
        self.flags.preset = preset["name"] if preset else None
        self.reviewed_preset = preset

    def review_sources(self):
        if not self.continued:
            return
        jobs = ProcessJobs(default_journal(), self.workspace, self.owner)
        args = _inline_submission(self.flags, self.default_route, (), self.continued)
        self.budget, submission, self.inherited_code_index = self._bind_follow_up(jobs, args)
        self.reviewed_sources = submission.source_pins

    def available_indexes(self, *, before=None):
        from wairu.config.resolver import resolve_config

        config = resolve_config(self.config_path, scope="runtime", workspace=self.workspace).values
        return list_operator_indexes(config, self.workspace, before=before)

    def choose_index(self, reference):
        if self.continued:
            raise ValueError("Saved reviewers keep their original code index.")
        self.flags.code_index = reference

    def available_budgets(self):
        from wairu.sessions.spending import BudgetLedger

        return BudgetLedger(default_journal(), str(self.workspace)).list_balances()

    def choose_budget(self, budget):
        if self.continued:
            raise ValueError("Saved reviewers keep their original workspace budget.")
        self.flags.budget = budget
        self.budget = self._fresh_budget = budget or self.inherited_budget

    def pool_names(self):
        from wairu.sessions.swarm_routes import configured_guarded_pool_names, guarded_pool_names

        if not self.budget:
            return ()
        client = getattr(self.session, "_llmcore", None)
        return guarded_pool_names(client) if client is not None else configured_guarded_pool_names(self.config_path)

    async def preview_pool(self, name):
        from llmcore.routing.reservations import SpendQuote

        from wairu.cli.commands.print_cmd import _create_llmcore
        from wairu.sessions.coding_pool import CodingPool
        from wairu.sessions.spending import BudgetLedger, format_usd

        if not self.budget:
            raise ValueError("Select a workspace budget and a configured guarded pool.")
        ledger = BudgetLedger(default_journal(), str(self.workspace))
        balance = await asyncio.to_thread(ledger.status, self.budget)
        await asyncio.to_thread(require_detached_credentials, self.session, lambda: [f"pool:{name}"])
        client = getattr(self.session, "_llmcore", None)
        owned = client is None
        try:
            if owned:
                client = await _create_llmcore(
                    self.config_path, None, None, grimoire_instance=self.session._require_grimoire_runtime().grimoire,
                    require_default_provider=False, disable_warm_up=True,
                )
            pool = await asyncio.to_thread(CodingPool.preview, client, name, balance["output_token_limit"],
                                           bind_destinations=True)
        except LLMCoreError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            if owned and client is not None:
                await client.close()
        await asyncio.to_thread(require_detached_credentials, self.session, lambda: [pool])
        offers = [(f"{row['instance']}:{row['model']}", SpendQuote(**row["quote"]).ceiling_nusd) for row in pool.offers]
        budget = f"{format_usd(balance['available'])} available · {balance['output_token_limit']:,} output tokens per attempt"
        return pool, budget, [(route, format_usd(ceiling)) for route, ceiling in offers]

    def saved_reviewers(self, *, before=None):
        jobs = ProcessJobs(default_journal(), self.workspace, self.owner)
        return saved_reviewer_page(jobs, before=before, workspace_writers=True)

    def failed_checks(self, reviewer):
        if reviewer.writer_result is None:
            raise ValueError("Choose a saved writer to review failed checks.")
        current, choices = writer_failure_choices(default_journal(), str(self.workspace), reviewer.writer_result)
        if current.pin != reviewer.pin:
            raise ValueError("The writer advanced. Reopen saved workers to review its current result.")
        if not choices:
            raise ValueError("No failed checks for this writer's current commit.")
        return choices

    def available_worktrees(self):
        """Find checkout grants a fresh writer can take in this repository."""
        from wairu.sessions.swarm_worktrees import assigned_worktrees
        from wairu.sessions.worktrees import Worktrees

        manager = Worktrees(default_journal(), self.workspace)
        rows = manager.list()
        if not rows:
            return []
        with manager.journal.transaction() as db:
            assigned = assigned_worktrees(db)
        return [
            {field: row[field] for field in ("assignment", "path", "branch", "base", "owned_paths")}
            | {"common": str(manager.common)} for row in rows
            if row["assignment"] not in assigned and row["state"] == "ready" and not row["dirty"]
            and row["head"] == row["base"]
        ]

    def create_worktree(self, draft):
        """Provision a checkout from the owner's picker input and pin its worker grant."""
        from wairu.sessions.worktrees import Worktrees

        syntax = "Use DIRECTORY OWNED_PATH [OWNED_PATH ...] [--target BRANCH]."
        try:
            terms = shlex.split(draft)
        except ValueError:
            raise ValueError(syntax) from None
        target = None
        if len(terms) >= 4 and terms[-2] == "--target":
            target = terms[-1]
            terms = terms[:-2]
            if not target or target.startswith("--"):
                raise ValueError(syntax)
        if len(terms) < 2 or any(not term or term.startswith("--") for term in terms):
            raise ValueError(syntax)
        try:
            destination = self.workspace / Path(terms[0]).expanduser()
        except RuntimeError:
            raise ValueError("Choose a directory with an existing parent.") from None
        manager = Worktrees(default_journal(), self.workspace)
        created = manager.create(destination, target, terms[1:])
        return manager.bind_worker(created["assignment"])

    def _check_draft_worktrees(self, worktrees):
        from wairu.sessions.swarm_worktrees import assigned_worktrees
        from wairu.sessions.worktrees import Worktrees

        manager = Worktrees(default_journal(), self.workspace)
        with manager.journal.transaction() as db:
            assigned = assigned_worktrees(db)
        for reviewed in worktrees:
            if reviewed["assignment"] in assigned:
                raise ValueError("The worktree already has a swarm assignment. Choose another with F4.")
            try:
                current = manager.bind_worker(reviewed["assignment"])
            except (ValueError, OSError):
                current = None
            if current != reviewed:
                raise ValueError("The selected worktree changed. Restore it or choose another with F4.")

    def select_reviewer(self, reviewer, instruction, *, check=None):
        if self.flags.required_ranges:
            raise ValueError("Required source ranges apply to fresh read-only reviewers.")
        worker = reviewer.pin["agent_id"]
        continued = {**self.continued, worker: instruction}
        pins = {pin["agent_id"]: pin for pin in self.reviewed_sources or ()}
        pins[worker] = reviewer.pin
        checks = self.reviewed_checks.copy()
        if check is None:
            checks.pop(worker, None)
        else:
            checks[worker] = check
        jobs = ProcessJobs(default_journal(), self.workspace, self.owner)
        args = _inline_submission(self.flags, self.default_route, (), continued, reviewed_checks=checks)
        budget, submission, index = self._bind_follow_up(jobs, args, expected_pins=list(pins.values()), expected_checks=checks)
        self.continued, self.reviewed_sources, self.budget = continued, submission.source_pins, budget
        self.reviewed_checks = checks
        self.inherited_code_index = index

    def submit_verified_follow_up(self, reviewer, pin, instruction, *, recheck=False):
        jobs = ProcessJobs(default_journal(), self.workspace, self.owner)
        receipt = queue_swarm_follow(
            jobs, reviewer.pin["agent_id"], instruction, self.request, config_path=self.config_path,
            credential_session=self.session, verification=pin.get("failure", pin)["run"], expected_pin=reviewer.pin,
            expected_verification=pin, recheck=recheck,
        )
        return SwarmLaunchReceipt(receipt["batch_id"], receipt.get("job_id"), receipt["budget_id"])

    def remove_reviewer(self, worker):
        self.continued.pop(worker)
        self.reviewed_checks.pop(worker, None)
        self.reviewed_sources = [pin for pin in self.reviewed_sources if pin["agent_id"] != worker] or None
        if not self.continued:
            self.budget = self._fresh_budget
            self.inherited_code_index = None

    def _bind_follow_up(self, jobs, args, *, expected_pins=None, expected_checks=None):
        budget, submission = bind_operator_follow(
            jobs.session_journal, jobs.workspace, args, self.request, budget=self.flags.budget,
            expected_pins=self.reviewed_sources if expected_pins is None else expected_pins,
        )
        checks = self.reviewed_checks if expected_checks is None else expected_checks
        if checks:
            for position, worker in enumerate(args["resume_agent_ids"], 1):
                if review := checks.get(worker):
                    bound = (submission.member_verifications or {}).get(str(position), {})
                    if review.seal != (bound.get("draft_failure") or bound.get("verification")):
                        raise ValueError("The selected verification changed. Reopen the writer's failed checks.")
        follow_reader_grants(jobs.session_journal, jobs.workspace, submission)
        index = follow_review_index(jobs.session_journal, jobs.workspace, submission, args.get("code_index"))
        return budget, submission, index

    def queue(self, assignments=None, **options) -> str:
        return self.submit(assignments, **options).message()

    def submit(self, assignments=None, *, member_models=None, member_roles=None, member_workers=None,
               reviewed_worktrees=None, route_scopes=None, expected_destinations=None,
               expected_pool_reviews=None) -> SwarmLaunchReceipt:
        if (assignments is not None) != self.guided or (
            not self.guided and any(value is not None for value in (member_models, member_roles, member_workers,
                                                                  reviewed_worktrees, route_scopes, expected_destinations,
                                                                  expected_pool_reviews))
        ):
            raise ValueError(_LAUNCH_USAGE)
        path = None
        if self.flags.manifest:
            path = (self.workspace / Path(self.flags.manifest).expanduser()).resolve(strict=True)
            if not path.is_file():
                raise ValueError("Choose a regular file for the swarm manifest.")
            args = read_submission(path, preset=self.flags.preset, code_index=self.flags.code_index,
                                   member_timeout=self.flags.member_timeout, stream=self.flags.stream,
                                   worker_generation_budget=self.flags.worker_generation_budget,
                                   evidence_retry_turns=self.flags.evidence_retry_turns)
        else:
            tasks = assignments if self.guided else self.flags.task or self.flags.item or ()
            if self.flags.template is not None and not tasks:
                raise ValueError("Supply at least one --item or open the draft in AVUI to enter items.")
            if self.flags.changes is not None:
                if any(task not in self.change_assignments for task in tasks):
                    raise ValueError("Keep or remove captured Git assignments. Use --review to change their focus.")
                if any(reviewed_worktrees or ()):
                    raise ValueError("Git change assignments use read-only workers.")
                tasks = [self.change_assignments[task] for task in tasks]
            member_worktrees = None
            if self.flags.worktree:
                member_worktrees = worktree_options(len(tasks), self.flags.worktree)
            elif reviewed_worktrees is not None:
                member_worktrees = [row["assignment"] if row else None for row in reviewed_worktrees]
            args = _inline_submission(
                self.flags, self.default_route, tasks, self.continued,
                member_models=member_models, member_roles=member_roles, member_workers=member_workers,
                reviewed_preset=self.reviewed_preset, member_worktrees=member_worktrees,
                expected_destinations=expected_destinations, expected_pool_reviews=expected_pool_reviews,
                reviewed_checks=self.reviewed_checks,
                review_commits=self.review_commits, finding_contract=self.finding_contract,
            )
        jobs = ProcessJobs(default_journal(), self.workspace, self.owner)
        if args.get("resume_agent_ids"):
            budget, submission, _ = self._bind_follow_up(jobs, args)
        else:
            budget = self.budget
            submission = OperatorSubmission.bind(jobs.workspace, self.request, args, budget)

        def preflight():
            if args.get("role") or any(args.get("member_roles", ())):
                from wairu.sessions.swarm_roles import checked_launch_roles

                _, runtime = _preset_inputs(self.config_path, self.workspace)
                checked_launch_roles(runtime, args)
            if expected_destinations:
                self._check_reused_destinations(expected_destinations)
            if route_scopes:
                from wairu.credentials import CredentialError
                from wairu.repl.model_catalog import require_provider_scopes

                try:
                    config = self._read_provider_config()
                except CredentialError as exc:
                    raise ValueError("Could not load the provider configuration for the saved worker routes.") from exc
                require_provider_scopes(config, route_scopes)
            if reviewed_worktrees:
                self._check_draft_worktrees([row for row in reviewed_worktrees if row is not None])
            preset = None
            if self.reviewed_preset is not None and "preset" in args:
                preset = _configured_preset(self.config_path, self.workspace, args["preset"])
                profiles = {worker["name"] for worker in preset["workers"]}
                if any(name not in profiles for name in args.get("member_workers", ())):
                    raise ValueError("Choose worker profiles from the reviewed preset.")
            routes = args.get("member_models") or [args.get("model", "")]
            if budget is None and any(route.startswith("pool:") for route in routes):
                raise ValueError("A provider pool requires a workspace budget. Use --budget or F7 in the AVUI draft.")
            require_detached_credentials(self.session, lambda: _operator_route_grants(
                self.session, jobs, args, preset, submission=submission,
            ))

        receipt = queue_operator_swarm(
            jobs, args, self.request, submission, config_path=self.config_path, budget=budget,
            path=path, preset=self.flags.preset, code_index=self.flags.code_index, preflight=preflight, route_scopes=route_scopes,
            **({"member_timeout": self.flags.member_timeout} if path is not None and self.flags.member_timeout is not None else {}),
            stream=self.flags.stream,
            **({"large_inline": True} if self.change_assignments else {}),
        )
        return SwarmLaunchReceipt(receipt["batch_id"], receipt.get("job_id"), budget, submission.stream)

    def _read_provider_config(self):
        from wairu.credentials import _load_provider_config

        return _load_provider_config(SimpleNamespace(
            config_path=self.config_path,
            _session_provider_keys=getattr(self.session, "_session_provider_keys", None),
        ))

    def _check_reused_destinations(self, expected):
        from wairu.credentials import CredentialError
        from wairu.repl.model_catalog import provider_config_scope, require_provider_scopes
        from wairu.sessions.coding_pool import checked_destination

        client = getattr(self.session, "_llmcore", None)
        if client is None:
            return  # The coordinator verifies the resolved routes before admission.
        scopes = {}
        message = "A saved worker destination changed. Use /reload or choose the worker's route again with F2."
        try:
            targets = {target: revision for bindings in expected.values() for target, revision in bindings.items()}
            for target, revision in targets.items():
                if checked_destination(client, target) != revision:
                    raise ValueError(message)
                instance = target.rsplit("#", 1)[1]
                if scope := provider_config_scope(client, instance):
                    scopes[instance] = scope
            if scopes:
                config = self._read_provider_config()
                require_provider_scopes(config, scopes)
        except (CredentialError, LLMCoreError, ValueError):
            raise ValueError(message) from None


def _preset_inputs(path, workspace):
    from wairu.config.resolver import resolve_config
    from wairu.exceptions import ConfigurationError
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    settings = resolve_config(path, scope="runtime", workspace=workspace).values.get("wairu", {})
    try:
        runtime = build_grimoire_runtime(settings.get("grimoire", {}), validate=False, overlay_writable=False)
    except ConfigurationError as exc:
        raise ValueError(str(exc)) from None
    return settings.get("swarm", {}), runtime


def _configured_preset(path, workspace, selector):
    from wairu.sessions.swarm_presets import resolve_swarm_preset

    section, runtime = _preset_inputs(path, workspace)
    return resolve_swarm_preset(section, runtime, selector)


def _operator_route_grants(session, jobs, args, compiled_preset=None, *, submission=None):
    from wairu.config.resolver import resolve_config
    from wairu.sessions.swarm_submissions import continuation_routes, fresh_routes

    path = getattr(session, "config_path", None)
    if selector := args.get("preset"):
        from wairu.sessions.swarm_presets import (
            preset_grants,
            resolve_swarm_preset,
            worker_profiles,
        )

        runtime = getattr(session, "_grimoire_runtime", None)
        preset = compiled_preset
        if preset is None and runtime is not None:
            settings = resolve_config(path, scope="runtime", workspace=Path(jobs.workspace)).values.get("wairu", {})
            preset = resolve_swarm_preset(settings.get("swarm", {}), runtime, selector)
        routes = preset_grants(worker_profiles(preset))[0] if preset is not None else []
    else:
        config = {} if args.keys() & {"model", "member_models"} else resolve_config(
            path, scope="cli", workspace=Path(jobs.workspace),
        ).values
        routes = fresh_routes(args.copy(), config)
    continued = (pinned_follow_routes(jobs.session_journal, jobs.workspace, submission) if submission and submission.source_pins
                 else continuation_routes(jobs.session_journal, jobs.workspace, args.get("resume_agent_ids", {})))
    return [*routes, *continued]


def launch_operator_swarm(arguments: str, *, owner: str, config_path, inherited_budget: str | None,
                          default_route: str | None = None) -> str:
    launch = OperatorSwarmLaunch(arguments, owner=owner, config_path=config_path,
                                 inherited_budget=inherited_budget, default_route=default_route)
    if launch.flags.draft or launch.flags.watch or launch.flags.reuse is not None:
        raise ValueError("Open Wairu in AVUI to use --draft, --watch or --reuse.")
    if launch.flags.changes is not None:
        asyncio.run(launch.capture_changes())
        return launch.queue(tuple(launch.change_assignments))
    return launch.queue()


@dataclass(frozen=True)
class SwarmLaunchReceipt:
    batch: str
    job: str | None
    budget: str | None
    stream: bool = False

    def message(self) -> str:
        binding = f"\nWorkspace budget {self.budget}." if self.budget else ""
        if self.job is None:
            return f"Swarm {self.batch} is already admitted. Use /swarm status {self.batch}.{binding}"
        mode = " · Native streaming" if self.stream else ""
        return (f"Background swarm {self.batch} · job {self.job}{mode}{binding}\n"
                f"Use /swarm status {self.batch} for progress. Use /jobs read {self.job} stderr for launch errors.")


def _format_launch(receipt, *, budget=None):
    return SwarmLaunchReceipt(receipt["batch_id"], receipt.get("job_id"), budget).message()
