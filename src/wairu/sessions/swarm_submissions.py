"""Swarm batches submitted by the operator without a parent model call."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.swarm_continuations import (
    continuation_records,
    continued_source_pins,
    current_member,
    member_ref,
)
from wairu.sessions.swarm_index import parse_review_index
from wairu.sessions.swarm_evidence import align_member_evidence, validate_required_reads
from wairu.sessions.swarm_findings import validate_member_findings
from wairu.sessions.swarm_member_limits import check_member_timeout
from wairu.sessions.swarm_opening_sources import (
    opening_query_specs, opening_source_specs, opening_symbol_specs, validate_opening_sources,
)
from wairu.sessions.swarm_routes import (
    OPERATOR_REPLAY_SCOPE,
    MemberRoute,
    canonical_worker_route,
    manifest_routes,
    pinned_route,
    pool_grant,
    split_worker_route,
)
from wairu.sessions.swarm_source import reviewed_commits, valid_review_commits
from wairu.sessions.swarm_worktrees import (
    ASSIGNMENT_ID, member_worktrees, validate_required_edit_baselines, validate_required_edit_policy,
)
from wairu.sessions.tool_outcomes import max_output_tokens_from_config
from wairu.sessions.worktree_verifiers import valid_draft_check_name, valid_failure_pin, valid_profile_draft_pin

_FIELDS = {
    "description", "prompt_template", "items", "resume_agent_ids", "resume_verifications", "resume_draft_check",
    "model", "member_models", "role", "member_roles",
    "preset", "worker", "member_workers", "member_worktrees", "member_draft_checks", "check_base", "code_index",
    "member_engines", "resume_engines",
    "member_timeout_seconds", "require_edit", "member_required_edits", "member_required_edit_paths", "finish_partial",
    "compare_models", "expected_destinations", "expected_pool_reviews", "member_required_reads",
    "member_required_findings", "review_commits", "stream",
    "worker_generation_budget", "member_opening_sources", "member_opening_queries", "member_opening_symbols",
    "member_tool_schema_eager",
    "required_evidence_retry_turns",
}
_EXPLICIT_CHOICES = {"model", "member_models", "role", "member_roles"}
_MAX_MANIFEST = 1024 * 1024
_READERS = {"list_dir", "glob", "grep", "read_file_lines", "read_file", "read_file_ranges"}


def require_operator_profile(path: Path | str | None) -> None:
    """Refuse a broken explicit profile before falling back to defaults."""
    from wairu.config.resolver import require_explicit_profile

    require_explicit_profile(path, label="swarm profile")


def _unique_keys(pairs, label):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate {label} manifest key {key!r}")
        result[key] = value
    return result


def _nonfinite(value, label):
    raise ValueError(f"Invalid JSON value {value} in {label} manifest")


def read_manifest(path: Path, label: str):
    with path.open("rb") as stream:
        content = stream.read(_MAX_MANIFEST + 1)
    if len(content) > _MAX_MANIFEST:
        raise ValueError(f"A {label} manifest must be at most 1 MiB")
    try:
        return json.loads(content.decode("utf-8"), object_pairs_hook=lambda pairs: _unique_keys(pairs, label),
                          parse_constant=lambda value: _nonfinite(value, label))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Use a UTF-8 JSON {label} manifest") from exc


def read_submission(path: Path, *, preset: str | None = None, code_index: str | None = None,
                    member_timeout: int | None = None, stream: bool = False,
                    worker_generation_budget: dict | None = None, evidence_retry_turns: int | None = None) -> dict:
    args = read_manifest(path, "swarm")
    if isinstance(args, dict) and "review_commits" in args:
        raise ValueError("Use --changes BASE..HEAD to capture the commits for a Git review.")
    return validate_submission(args, preset=preset, code_index=code_index,
                               member_timeout=member_timeout, stream=stream,
                               worker_generation_budget=worker_generation_budget, evidence_retry_turns=evidence_retry_turns)


def validate_worker_generation_budget(value, *, complete=False) -> None:
    fields = {"max_output_tokens", "reasoning_tokens"}
    if (not isinstance(value, dict) or not value or value.keys() - fields
            or (complete and value.keys() != fields)):
        raise ValueError("Use max_output_tokens and reasoning_tokens in the worker generation settings")
    total = max_output_tokens_from_config(value)
    reasoning = value.get("reasoning_tokens", 0)
    if type(reasoning) is not int or not 0 <= reasoning < 2**31 or (total is not None and reasoning >= total):
        raise ValueError("Worker reasoning_tokens must be a nonnegative integer below the total output limit")


def worker_generation_budget_from_config(protocol, requested=None) -> dict[str, int] | None:
    configured = protocol.get("worker_reasoning_tokens", 0)
    request = requested or {}
    reasoning = request.get("reasoning_tokens", configured)
    if not request and type(reasoning) is int and reasoning == 0:
        return None
    total = request.get("max_output_tokens")
    if total is None:
        total = max_output_tokens_from_config(protocol)
    if total is None:
        raise ValueError("Set a total worker output limit with --max-output-tokens or wairu.protocol.max_output_tokens")
    generation = {"max_output_tokens": total, "reasoning_tokens": reasoning}
    validate_worker_generation_budget(generation, complete=True)
    return generation


def comparison_routes(routes, *, minimum=2) -> list[str]:
    """Normalize the explicitly selected destinations before comparing them."""
    from wairu.plugins.swarm import MAX_MEMBERS

    if not isinstance(routes, list) or not minimum <= len(routes) <= MAX_MEMBERS:
        raise ValueError(f"Choose {minimum} to {MAX_MEMBERS} model routes for the comparison.")
    if any(not isinstance(route, str) or pool_grant(route) is not None for route in routes):
        raise ValueError("Choose exact INSTANCE:MODEL routes for the comparison.")
    normalized = [canonical_worker_route(route) for route in routes]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Choose distinct model routes for the comparison.")
    return normalized


def require_comparison_size(prompt: str, count: int) -> None:
    if len(prompt.encode("utf-8")) * count > _MAX_MANIFEST:
        raise ValueError("The repeated comparison assignment exceeds 1 MiB. Shorten it or choose fewer models.")


def check_inline_template(template: str, items) -> None:
    """Bound the expanded draft before allocating any rendered assignments."""
    from wairu.plugins.swarm import ITEM, MAX_MEMBERS

    replacements = template.count(ITEM)
    if not replacements:
        raise ValueError("Use {{item}} in the worker template.")
    if len(items) > MAX_MEMBERS:
        raise ValueError(f"A swarm accepts at most {MAX_MEMBERS} combined members")
    try:
        template_bytes = len(template.encode("utf-8"))
        values_bytes = sum(len(item.encode("utf-8")) for item in items)
    except UnicodeEncodeError as exc:
        raise ValueError("A swarm template and its items must contain valid Unicode text.") from exc
    literal_bytes = template_bytes - replacements * len(ITEM)
    if template_bytes > _MAX_MANIFEST or len(items) * literal_bytes + replacements * values_bytes > _MAX_MANIFEST:
        raise ValueError("The expanded worker assignments exceed 1 MiB. Shorten the template or choose fewer items.")


def worktree_options(count: int, options: list[str]) -> list[str | None]:
    """Map one-based fresh assignment positions to explicit managed worktrees."""
    return _positioned_options(count, options, "worktree", "--worktree POSITION=ASSIGNMENT_ID with a full managed worktree ID",
                               ASSIGNMENT_ID.fullmatch)


def draft_check_options(count: int, options: list[str]) -> list[str | None]:
    return _positioned_options(count, options, "draft check", "--draft-check POSITION=CHECK", valid_draft_check_name)


def required_edit_options(options):
    if any(not re.fullmatch(r"[1-9][0-9]{0,2}", value) for value in options):
        raise ValueError("Use --require-edit POSITION with a one-based fresh writer position.")
    return [int(value) for value in options]


def required_edit_path_options(count, options):
    from wairu.sessions.swarm_required_paths import validate_required_paths

    paths = {}
    for option in options:
        position, separator, path = option.partition("=")
        if not separator:
            raise ValueError("Use --require-edit-path POSITION=PATH with a worktree-relative file path")
        paths.setdefault(position, []).append(path)
    return validate_required_paths(paths, count)


def _required_edit_positions(positions, worktrees):
    if (
        not isinstance(positions, list) or not positions or not worktrees
        or any(type(position) is not int or not 1 <= position <= len(worktrees) or not worktrees[position - 1]
               for position in positions)
        or len(set(positions)) != len(positions)
    ):
        raise ValueError("Required edit positions must select distinct fresh managed worktree writers")
    return sorted(positions)


def engine_options(count: int, options: list[str]) -> list[str | None]:
    return _positioned_options(count, options, "engine", "--member-engine POSITION=lite|darwin",
                               lambda name: name in ("lite", "darwin"))


def role_options(count: int, options: list[str]) -> list[str | None]:
    """Map one-based fresh assignment positions to Grimoire review roles."""
    return _positioned_options(count, options, "role", "--member-role POSITION=ROLE_ID", str.strip)


def _positioned_options(count, options, label, usage, valid):
    result: list[str | None] = [None] * count
    for option in options:
        position, sep, selected = option.partition("=")
        if not sep or not re.fullmatch(r"[1-9][0-9]{0,2}", position) or not valid(selected):
            raise ValueError(f"Use {usage}.")
        index = int(position) - 1
        if index >= count:
            raise ValueError(f"{label.capitalize()} position {position} is outside the {count} fresh assignments.")
        if result[index] is not None:
            raise ValueError(f"Choose one {label} for fresh assignment {position}.")
        result[index] = selected
    return result


def eager_tool_options(count: int, options: list[str]) -> list[list[str] | None]:
    from wairu.sessions.deferred_tools import valid_tool_names

    selected = _positioned_options(count, options, "initial tool list", "--member-eager-tools POSITION=TOOL,TOOL",
                                   lambda value: valid_tool_names(value.split(",") if value else []))
    return [None if value is None else value.split(",") if value else [] for value in selected]


def validate_submission(args, *, preset: str | None = None, code_index: str | None = None,
                        member_timeout: int | None = None, minimum_fresh: int = 1, stream: bool = False,
                        worker_generation_budget: dict | None = None, evidence_retry_turns: int | None = None) -> dict:
    from wairu.plugins.swarm import _review_inputs

    if not isinstance(args, dict) or args.keys() - _FIELDS:
        raise ValueError("Use a JSON object with supported swarm manifest fields: " + ", ".join(sorted(_FIELDS)))
    if "worker_generation_budget" in args:
        validate_worker_generation_budget(args["worker_generation_budget"])
    if worker_generation_budget:
        saved = args.get("worker_generation_budget", {})
        if any(key in saved and saved[key] != value for key, value in worker_generation_budget.items()):
            raise ValueError("Worker generation options differ from the swarm manifest")
        args["worker_generation_budget"] = {**saved, **worker_generation_budget}
        validate_worker_generation_budget(args["worker_generation_budget"])
    if type(args.get("stream", False)) is not bool:
        raise ValueError("The manifest stream field must be a boolean")
    if stream and args.get("stream") is False:
        raise ValueError("The manifest stream field differs from --stream")
    if stream:
        args["stream"] = True
    elif args.get("stream") is False:
        args.pop("stream")
    if member_timeout is not None:
        if args.get("member_timeout_seconds", member_timeout) != member_timeout:
            raise ValueError("The manifest member_timeout_seconds differs from --member-timeout")
        args["member_timeout_seconds"] = member_timeout
    if "member_timeout_seconds" in args:
        check_member_timeout(args["member_timeout_seconds"])
    if "preset" in args and (not isinstance(args["preset"], str) or not args["preset"].strip()):
        raise ValueError("preset must be a nonempty swarm preset selector")
    if preset is not None:
        if "preset" in args and args["preset"] != preset:
            raise ValueError("The manifest preset differs from --preset")
        args["preset"] = preset
    if code_index is not None:
        if "code_index" in args and args["code_index"] != code_index:
            raise ValueError("The manifest code_index differs from --code-index")
        args["code_index"] = code_index
    if "code_index" in args:
        parse_review_index(args["code_index"])
    if "preset" in args:
        if args.keys() & _EXPLICIT_CHOICES:
            raise ValueError("Choose a swarm preset or explicit model and role fields")
    elif args.keys() & {"worker", "member_workers"}:
        raise ValueError("Named workers require a swarm preset")
    items, prompts, instructions = _review_inputs(
        args.get("description"), args.get("prompt_template"), args.get("items", []), args.get("resume_agent_ids", {}),
        minimum=minimum_fresh, worktrees=args.get("member_worktrees"),
    )
    if "member_tool_schema_eager" in args:
        from wairu.sessions.deferred_tools import normalize_member_eager_tools

        args["member_tool_schema_eager"] = normalize_member_eager_tools(args["member_tool_schema_eager"], len(items))
    reads = None
    if "member_required_reads" in args:
        reads = align_member_evidence(args["member_required_reads"], len(items), len(instructions), [])
        validate_required_reads(reads, len(items) + len(instructions), commits=args.get("review_commits"))
    if "member_required_findings" in args:
        if "member_worktrees" in args:
            raise ValueError("Required findings need read-only assignments")
        findings = align_member_evidence(args["member_required_findings"], len(items), len(instructions), None)
        validate_member_findings(findings, reads)
    if evidence_retry_turns is not None:
        if "required_evidence_retry_turns" in args and args["required_evidence_retry_turns"] != evidence_retry_turns:
            raise ValueError("The manifest required_evidence_retry_turns differs from --evidence-retry-turns")
        args.setdefault("required_evidence_retry_turns", evidence_retry_turns)
    if "required_evidence_retry_turns" in args:
        turns = args["required_evidence_retry_turns"]
        if type(turns) is not int or turns < 0 or not reads or "member_worktrees" in args:
            raise ValueError("Set required_evidence_retry_turns to a nonnegative integer for read-only required ranges")
    compare = "compare_models" in args
    if compare:
        if (args["compare_models"] is not True or len(items) != 1 or minimum_fresh > 1
                or args.keys() & {"model", "preset", "resume_agent_ids", "member_roles", "member_worktrees"}):
            raise ValueError("A model comparison requires one fresh read-only assignment and direct model routes.")
        args["member_models"] = comparison_routes(args.get("member_models"))
    if "resume_agent_ids" in args:
        args["resume_agent_ids"] = instructions
    if "finish_partial" in args and (args["finish_partial"] is not True or len(instructions) != 1 or args.keys() - {
        "finish_partial", "description", "resume_agent_ids", "member_timeout_seconds",
    }):
        raise ValueError("Finish one saved partial writer using its original engine, edits and checks")
    if "resume_verifications" in args:
        checks = args["resume_verifications"]
        if (not isinstance(checks, dict) or not checks or checks.keys() - instructions.keys()
                or any(not isinstance(check, dict) or not {"run"} <= check.keys() <= {"run", "recheck"}
                       or not isinstance(check["run"], str) or not re.fullmatch(r"[a-f0-9]{32}", check["run"])
                       or type(check.get("recheck", False)) is not bool for check in checks.values())):
            raise ValueError("resume_verifications must map continued worker IDs to a saved run ID and optional boolean recheck")
        args["resume_verifications"] = {
            agent: {"run": check["run"], **({"recheck": True} if check.get("recheck") else {})}
            for agent, check in checks.items()
        }
    if "member_worktrees" in args:
        choices = args["member_worktrees"]
        if (not items or not isinstance(choices, list) or len(choices) != len(items)
                or any(value is not None and (not isinstance(value, str) or not ASSIGNMENT_ID.fullmatch(value))
                       for value in choices)):
            raise ValueError("Supply one managed worktree ID or null per fresh item in member_worktrees")
        assignments = [value for value in choices if value is not None]
        if len(assignments) != len(set(assignments)):
            raise ValueError("Use a distinct managed worktree ID for each writer")
        if not assignments:
            args.pop("member_worktrees")
        elif "preset" in args:
            raise ValueError("Use explicit model and role fields for a writable swarm")
    if "member_opening_sources" in args:
        opening_source_specs(args["member_opening_sources"], args.get("member_worktrees"))
    if "member_opening_queries" in args:
        opening_query_specs(args["member_opening_queries"], args.get("member_worktrees"), args.get("code_index"))
    if "member_opening_symbols" in args:
        opening_symbol_specs(args["member_opening_symbols"], args.get("member_worktrees"))
    if "member_engines" in args:
        from wairu.sessions.swarm_darwin import fresh_worker_engines

        if compare or "preset" in args:
            raise ValueError("Choose lite or darwin for each fresh assignment in member_engines")
        engines = fresh_worker_engines(args["member_engines"], len(items), args.get("member_worktrees"))
        if "darwin" in engines:
            args["member_engines"] = engines
        else:
            args.pop("member_engines")
    if "resume_engines" in args:
        engines = args["resume_engines"]
        if (not isinstance(engines, dict) or not engines or not engines.keys() <= instructions.keys()
                or any(engine not in ("lite", "darwin") for engine in engines.values())
                or "preset" in args):
            raise ValueError("Choose lite or darwin for a saved worker named in resume_agent_ids")
        engines = {worker: engine for worker, engine in engines.items() if engine == "darwin"}
        if engines:
            args["resume_engines"] = engines
        else:
            args.pop("resume_engines")
    if "review_commits" in args and (
        not valid_review_commits(args["review_commits"]) or not items or instructions or "member_worktrees" in args
    ):
        raise ValueError("Committed source requires exact base and head commits on fresh read-only assignments.")
    if "member_draft_checks" in args:
        checks, worktrees = args["member_draft_checks"], args.get("member_worktrees")
        if (not isinstance(checks, list) or not worktrees or len(checks) != len(items) or not any(checks)
                or any(check is not None and (not worktree or not valid_draft_check_name(check))
                       for check, worktree in zip(checks, worktrees, strict=True))):
            raise ValueError("Draft checks require a named profile check for a fresh writable assignment")
    if "check_base" in args:
        if type(args["check_base"]) is not bool:
            raise ValueError("The manifest check_base field must be a boolean")
        if args["check_base"] and not args.get("member_draft_checks"):
            raise ValueError("--check-base requires a named draft check on a fresh writable assignment")
        if not args["check_base"]:
            args.pop("check_base")
    if "member_required_edit_paths" in args:
        from wairu.sessions.swarm_required_paths import validate_required_paths

        if instructions and (items or len(instructions) != 1):
            raise ValueError("Required file edits need fresh writers or one saved writer")
        paths = validate_required_paths(args["member_required_edit_paths"], len(items) or len(instructions))
        if instructions:
            args["require_edit"] = True
        else:
            positions = args.get("member_required_edits", [])
            if type(positions) is not list or any(type(position) is not int for position in positions):
                raise ValueError("Required edit positions must select fresh managed worktree writers")
            added = [int(position) for position in paths if int(position) not in positions]
            args["member_required_edits"] = positions + added
    if "require_edit" in args:
        if type(args["require_edit"]) is not bool or (args["require_edit"] and (items or len(instructions) != 1)):
            raise ValueError("require_edit needs one continued writable assignment")
        if not args["require_edit"]:
            args.pop("require_edit")
    if "resume_draft_check" in args and (
        not valid_draft_check_name(args["resume_draft_check"]) or items or len(instructions) != 1
        or args.get("resume_verifications")
    ):
        raise ValueError("Select a named draft check for one saved writer without separate verifier feedback")
    if "member_required_edits" in args:
        if instructions:
            raise ValueError("Required edit positions need fresh assignments. Use swarm follow --require-edit for a follow-up.")
        args["member_required_edits"] = _required_edit_positions(
            args["member_required_edits"], args.get("member_worktrees"),
        )
    for common, per_member in (("model", "member_models"), ("role", "member_roles"), ("worker", "member_workers")):
        if compare and per_member == "member_models":
            continue
        if not args.keys() & {common, per_member}:
            continue
        if not items or (common in args and per_member in args):
            raise ValueError(f"Choose either {common} or {per_member} for fresh items")
        if common in args:
            if not isinstance(args[common], str) or not args[common].strip():
                raise ValueError(f"{common} must be a nonempty string")
        elif (not isinstance(args[per_member], list) or len(args[per_member]) != len(items)
              or any(not (isinstance(value, str) and value.strip()) and not (common == "role" and value is None)
                     for value in args[per_member])):
            raise ValueError(f"Supply one {common} per fresh item in {per_member}")
    if "model" in args:
        args["model"] = canonical_worker_route(args["model"])
    if "member_models" in args and not compare:
        args["member_models"] = [canonical_worker_route(route) for route in args["member_models"]]
    selected = set(args.get("member_models") or [args.get("model")])
    if "expected_destinations" in args:
        expected = args["expected_destinations"]
        if (not isinstance(expected, dict) or not expected or expected.keys() - selected
                or compare or instructions or "preset" in args or any(
                    not isinstance(bindings, dict) or not bindings or any(
                        not isinstance(target, str) or len(target) > 512 or not target.isascii()
                        or not target.isprintable() or "#" not in target
                        or not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{64}", revision)
                        for target, revision in bindings.items()
                    ) for bindings in expected.values()
                )):
            raise ValueError("Expected destinations must bind explicit fresh swarm routes.")
    if "expected_pool_reviews" in args:
        reviews = args["expected_pool_reviews"]
        pools = {route for route in selected if pool_grant(route) is not None}
        if (not isinstance(reviews, dict) or not reviews or reviews.keys() - pools
                or compare or instructions or "preset" in args or any(
                    not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                    for digest in reviews.values()
                )):
            raise ValueError("Expected pool reviews must bind explicit fresh swarm pools.")
    try:
        # Refuse escaped lone surrogates before interacting with any model or journal.
        if compare:
            require_comparison_size(prompts[0], len(args["member_models"]))
        json.dumps(args, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("A swarm manifest must contain valid Unicode text") from exc
    return args


def operator_parent(workspace: str) -> str:
    return "operator-swarm-" + contract_digest({"workspace": workspace})[:24]


@dataclass(frozen=True)
class OperatorSubmission:
    batch: str
    sha256: str
    tower_plan: dict | None = None
    readers: dict | None = None
    destinations: dict | None = None
    source_pins: list | None = None
    worktrees: tuple[str, ...] = ()
    compare_models: bool = False
    expected_destinations: dict | None = None
    expected_pool_reviews: dict[str, str] | None = None
    key_destination: str | None = None
    requires_reads: bool = False
    requires_findings: bool = False
    stream: bool = False
    verification: dict | None = None
    recheck: bool = False
    draft_failure: dict | None = None
    member_verifications: dict | None = None
    review_commits: dict | None = None
    legacy_review_sha256: str | None = None
    member_draft_checks: list[str | None] | None = None
    resume_draft_check: str | None = None
    check_base: bool = False
    spec_board: dict | None = None
    require_edit: bool = False
    member_required_edits: tuple[int, ...] = ()
    member_required_edit_paths: dict | None = None
    partial_draft: dict | None = None
    member_engines: list[str | None] | None = None
    resume_engines: dict[str, str] | None = None
    worker_generation_budget: dict | None = None
    evidence_retry_turns: int | None = None
    member_tool_schema_eager: list[list[str] | None] | None = None
    opening_sources: dict | None = None
    opening_queries: dict | None = None
    opening_symbols: dict | None = None

    @property
    def verification_run(self):
        return _selected_verification_run(self.verification, self.draft_failure)

    @classmethod
    def bind(cls, workspace, request_id, args, budget, *, readers=None, destinations=None, source_pins=None,
             continued_worktrees=(), verification=None, recheck=False, draft_failure=None, member_verifications=None,
             spec_board=None, partial_draft=None):
        key = uuid.UUID(request_id).hex if request_id is not None else uuid.uuid4().hex
        batch = contract_digest({"parent": operator_parent(workspace), "request_id": key})[:32]
        ordered = {**args}
        if "resume_agent_ids" in args:
            ordered["resume_agent_ids"] = list(args["resume_agent_ids"].items())
        request = {"arguments": ordered, "budget": budget}
        if readers is not None:
            request.update(readers=readers, destinations=destinations)
        if source_pins is not None:
            request["source_pins"] = source_pins
        if spec_board is not None:
            request["spec_board"] = spec_board
        worktrees = (*continued_worktrees, *(value for value in args.get("member_worktrees", ()) if value is not None))
        if worktrees and "member_required_findings" in args:
            raise ValueError("Required findings need read-only assignments")
        if worktrees:
            if len(worktrees) != len(set(worktrees)) or readers is not None or "preset" in args:
                raise ValueError("Use distinct managed assignments and explicit routes for a writable swarm")
            request["worktrees"] = worktrees
        if partial_draft is not None:
            if args.get("finish_partial") is not True or len(source_pins or ()) != 1 or len(worktrees) != 1:
                raise ValueError("A partial draft needs one admitted writer and its original worktree")
            request["partial_draft"] = partial_draft
        stream = args.get("stream") is True
        if stream and (budget or worktrees or readers is not None or args.get("resume_agent_ids")):
            raise ValueError("--stream requires fresh read-only operator assignments without a workspace budget")
        if verification is not None:
            if (not _valid_verifier_pin(verification, draft_failure) or args.get("items") or len(source_pins or ()) != 1
                    or worktrees != (verification["assignment"],)):
                raise ValueError("Verifier feedback requires one continued writable worker")
            request["verification"] = verification
        if recheck:
            if verification is None:
                raise ValueError("--recheck requires --verification RUN_ID")
            request["recheck"] = True
        if draft_failure is not None:
            _validate_draft_failure(draft_failure, verification, recheck)
            request["draft_failure"] = draft_failure
        if member_verifications is not None:
            if verification is not None or not worktrees or not source_pins:
                raise ValueError("Per-worker verification requires continued writable workers")
            request["member_verifications"] = member_verifications
        review_commits = args.get("review_commits")
        legacy_review_sha256 = None
        if review_commits is not None:
            previous_arguments = {key: value for key, value in ordered.items() if key != "review_commits"}
            legacy_review_sha256 = contract_digest({**request, "arguments": previous_arguments})
        return cls(batch, contract_digest(request), readers=readers, destinations=destinations, source_pins=source_pins,
                   worktrees=worktrees, compare_models=args.get("compare_models") is True,
                   expected_destinations=args.get("expected_destinations"), expected_pool_reviews=args.get("expected_pool_reviews"),
                   requires_reads="member_required_reads" in args,
                   requires_findings="member_required_findings" in args,
                   stream=stream, verification=verification, recheck=recheck, draft_failure=draft_failure,
                   member_verifications=member_verifications, review_commits=review_commits,
                   legacy_review_sha256=legacy_review_sha256, member_draft_checks=args.get("member_draft_checks"),
                   resume_draft_check=args.get("resume_draft_check"),
                   check_base=args.get("check_base") is True, spec_board=spec_board,
                   require_edit=args.get("require_edit") is True or partial_draft is not None,
                   member_engines=args.get("member_engines"),
                   resume_engines=({source_pins[0]["agent_id"]: "darwin"}
                                   if partial_draft and partial_draft["engine"] == "darwin" else args.get("resume_engines")),
                   member_required_edits=tuple(args.get("member_required_edits", ())),
                   member_required_edit_paths={"1": partial_draft["paths"]} if partial_draft else args.get("member_required_edit_paths"),
                   partial_draft=partial_draft,
                   worker_generation_budget=args.get("worker_generation_budget"),
                   evidence_retry_turns=args.get("required_evidence_retry_turns"),
                   member_tool_schema_eager=args.get("member_tool_schema_eager"),
                   opening_sources=opening_source_specs(args["member_opening_sources"], args.get("member_worktrees"))
                   if "member_opening_sources" in args else None,
                   opening_queries=opening_query_specs(
                       args["member_opening_queries"], args.get("member_worktrees"), args.get("code_index"),
                   ) if "member_opening_queries" in args else None,
                   opening_symbols=opening_symbol_specs(args["member_opening_symbols"], args.get("member_worktrees"))
                   if "member_opening_symbols" in args else None)

    def record(self):
        if self.tower_plan is not None:
            return {"version": 2, "sha256": self.sha256, "tower": self.tower_plan}
        options = {"key_destination": self.key_destination} if self.key_destination is not None else {}
        if self.requires_reads:
            options["requires_reads"] = True
        if self.requires_findings:
            options["requires_findings"] = True
        if self.spec_board is not None:
            options["spec_board"] = self.spec_board
        if self.require_edit:
            options["require_edit"] = True
        if self.member_required_edits:
            options["member_required_edits"] = list(self.member_required_edits)
        if self.member_required_edit_paths is not None:
            options["member_required_edit_paths"] = self.member_required_edit_paths
        if self.partial_draft is not None:
            options["partial_draft"] = self.partial_draft
        if self.readers is not None:
            return {"version": 3, "sha256": self.sha256, "readers": self.readers, "destinations": self.destinations,
                    **({"source_pins": self.source_pins} if self.source_pins is not None else {}), **options}
        return {"version": 4 if self.worktrees else 1, "sha256": self.sha256,
                **({"worktrees": list(self.worktrees)} if self.worktrees else {}),
                **({"verification": self.verification} if self.verification is not None else {}),
                **({"recheck": True} if self.recheck else {}),
                **({"draft_failure": self.draft_failure} if self.draft_failure is not None else {}),
                **({"member_verifications": self.member_verifications} if self.member_verifications is not None else {}),
                **({"resume_draft_check": self.resume_draft_check} if self.resume_draft_check is not None else {}),
                **({"source_pins": self.source_pins} if self.source_pins is not None else {}), **options}


def _selected_verification_run(verification, draft_failure):
    return draft_failure["failure"]["run"] if draft_failure is not None else (verification or {}).get("run")


def bound_verifications(marker):
    """Return admitted check bindings keyed by the member's one-based ordinal as text."""
    if "member_verifications" in marker:
        return marker["member_verifications"]
    if "verification" in marker:
        return {"1": {key: marker[key] for key in ("verification", "recheck", "draft_failure") if key in marker}}
    return {}


def admitted_draft_check(manifest, ordinal):
    if source := manifest.get("fresh_draft_checks", {}).get(str(ordinal)):
        return source
    if source := manifest.get("continued_draft_checks", {}).get(str(ordinal)):
        return source
    check = bound_verifications(manifest.get("operator_submission", {})).get(str(ordinal), {})
    return check["verification"] if check.get("recheck") else None


def _valid_verifier_pin(pin, draft_failure):
    return valid_failure_pin(pin) or (draft_failure is not None and valid_profile_draft_pin(pin))


def _validate_draft_failure(draft, verification, recheck):
    from wairu.sessions.swarm_draft_checks import valid_failed_draft

    if (recheck is not True or not verification or not valid_failed_draft(draft)
            or (draft["checkpoint"]["head"], draft["failure"]["check"]) != (verification["head"], verification["check"])):
        raise ValueError("A failed draft continuation requires its original check and --recheck")


def _validate_member_verifications(body, marker):
    checks = marker["member_verifications"]
    if (marker["version"] != 4 or not marker.get("source_pins") or not isinstance(checks, dict) or not checks
            or marker.keys() & {"verification", "recheck", "draft_failure"}):
        raise ValueError("Invalid per-worker verifier bindings")
    sources = continuation_records(body)
    bindings = member_worktrees(body)
    if not checks.keys() <= {str(ordinal) for ordinal in range(1, len(sources) + 1)}:
        raise ValueError("Verifier feedback must address a continued worker")
    for position, check in checks.items():
        binding = bindings[int(position) - 1]
        if (not isinstance(check, dict) or check.keys() - {"verification", "recheck", "draft_failure"}
                or not _valid_verifier_pin(pin := check.get("verification"), check.get("draft_failure"))
                or ("recheck" in check and check["recheck"] is not True)
                or not binding or binding["assignment"] != pin["assignment"]
                or (binding.get("checkpoint") or {}).get("head") != pin["head"]):
            raise ValueError("Invalid verifier evidence for a continued writer")
        if "draft_failure" in check:
            _validate_draft_failure(check["draft_failure"], pin, check.get("recheck"))
            if binding["checkpoint"] != check["draft_failure"]["checkpoint"]:
                raise ValueError("The successor checkout differs from the sealed failed draft")


def valid_reader_grants(workspace, readers):
    return (isinstance(readers, dict) and bool(readers) and readers.keys() <= _READERS
            and all(isinstance(roots, list) and roots and all(
                isinstance(root, str) and Path(root).is_absolute() and Path(root).is_relative_to(workspace)
                and ".." not in Path(root).parts for root in roots
            ) and roots == sorted(set(roots)) for roots in readers.values()))


def _validate_fresh_draft_checks(body):
    checks = body["fresh_draft_checks"]
    fresh = {str(ordinal): binding for ordinal, binding in enumerate(member_worktrees(body), 1)
             if binding and "checkpoint" not in binding}
    if (not isinstance(checks, dict) or not checks or checks.keys() - fresh.keys()
            or any(not valid_profile_draft_pin(pin) or (pin["assignment"], pin["base"], pin["head"]) != (
                fresh[position]["assignment"], fresh[position]["base"], fresh[position]["base"],
            ) for position, pin in checks.items())):
        raise ValueError("Invalid pinned profile check for a fresh writer")


def _validate_continued_draft_checks(body, *, excluded=()):
    checks = body["continued_draft_checks"]
    sources = continuation_records(body)
    continued = {
        str(i): binding for i, binding in enumerate(member_worktrees(body)[:len(sources)], 1)
        if binding and "checkpoint" in binding
    }
    if (not isinstance(checks, dict) or not checks or checks.keys() - continued.keys()
            or checks.keys() & set(excluded)
            or any(not valid_profile_draft_pin(pin) or "check_base" in pin
                   or (pin["assignment"], pin["base"], pin["head"]) != (
                       continued[position]["assignment"], continued[position]["base"], continued[position]["checkpoint"]["head"],
                   ) for position, pin in checks.items())):
        raise ValueError("Invalid pinned profile check for a continued writer")


def operator_admission(body, workspace):
    commits = reviewed_commits(body)
    if "worker_replay_scope" in body and (
        type(body["worker_replay_scope"]) is not int or body["worker_replay_scope"] != OPERATOR_REPLAY_SCOPE
        or not isinstance(body.get("operator_submission"), dict) or body["operator_submission"].get("version") not in (1, 3, 4)
        or not (routes := manifest_routes(body)) or not all(pinned_route(route) for route in routes)
    ):
        raise ValueError("Invalid route-scoped worker replay admission")
    if "operator_submission" not in body:
        if body.keys() & {"model_comparison",
                          "worker_generation_budget", "opening_sources", "required_evidence_retry_turns",
                          "required_evidence_retry_findings_only"}:
            raise ValueError("This checked roster requires an operator swarm admission")
        parent = body.get("parent_effect")
        nested = isinstance(parent, dict) and "root_batch" in parent
        if "foreground_required_reads" in body:
            from wairu.sessions.swarm_evidence import validate_foreground_reads

            effect = body.get("parent_effect")
            if (body["foreground_required_reads"] is not True or not isinstance(effect, dict) or "turn" not in effect
                    or {"goal", "workflow", "review", "root_batch"} & effect.keys()
                    or body.keys() & {"spec_board", "task_board", "peer_group", "member_worktrees", "continuations"}
                    or not (body.get("worker_checkpoint") or body.get("worker_transport"))):
                raise ValueError("Required source ranges need fresh read-only workers under a recorded foreground call")
            validate_foreground_reads(body.get("member_required_reads"), len(body["items"]), admitted=True)
        elif nested and ("member_required_reads" in body or body.get("nested_read_policy") == "required"):
            from wairu.sessions.swarm_evidence import validate_foreground_reads

            if (body.get("nested_read_policy") not in {"optional", "required"} or not body.get("worker_transport")
                    or body.keys() & {"member_worktrees", "continuations", "spec_board", "task_board"}):
                raise ValueError("Required nested reads need fresh guarded read-only reviewers")
            validate_foreground_reads(body.get("member_required_reads"), len(body["items"]), admitted=True)
        elif "member_required_reads" in body:
            raise ValueError("Required reads need an operator submission or a recorded review grant")
        if "member_required_findings" in body:
            if (not nested or "nested_findings_policy" not in body or "foreground_required_reads" in body
                    or not body.get("worker_transport")):
                raise ValueError("Required findings need an operator submission or a recorded nested review grant")
            validate_member_findings(body["member_required_findings"], body.get("member_required_reads"), admitted=True)
        if "foreground_required_edits" in body:
            member_worktrees(body)
        elif body.keys() & {"required_edit_baselines", "required_edit_guidance",
                          "required_edit_retry_turns", "required_edit_read_limit_turns", "required_edit_focus_read_rounds",
                          "required_edit_count_uncapped_turns", "foreground_required_edit_paths", "required_edit_path_progress",
                          "foreground_retained_path_edits"}:
            raise ValueError("A saved required edit needs an operator submission or a recorded foreground grant")
        if "foreground_draft_checks" in body:
            effect = body.get("parent_effect")
            if (body["foreground_draft_checks"] is not True or "spec_board" in body
                    or not isinstance(effect, dict) or "turn" not in effect
                    or {"goal", "workflow", "root_batch"} & effect.keys()
                    or not (body.get("fresh_draft_checks") or body.get("continued_draft_checks"))):
                raise ValueError("Foreground draft checks require a recorded coding parent and checked worktree members")
            if "fresh_draft_checks" in body:
                _validate_fresh_draft_checks(body)
            if "continued_draft_checks" in body:
                _validate_continued_draft_checks(body)
        elif "continued_draft_checks" in body:
            raise ValueError("Continued draft checks require an operator submission or a recorded foreground grant")
        elif "fresh_draft_checks" in body:
            if "spec_board" not in body or "board_tasks" not in body.get("parent_effect", {}):
                raise ValueError("Draft checks require an approved board writer or operator submission")
            _validate_fresh_draft_checks(body)
        return None
    if {"foreground_required_edits", "foreground_required_edit_paths", "foreground_retained_path_edits"} & body.keys():
        raise ValueError("Operator and foreground required edits use separate admission records")
    if "foreground_required_reads" in body:
        raise ValueError("Operator and foreground required reads use separate admission records")
    if "foreground_draft_checks" in body:
        raise ValueError("Operator and foreground draft checks use separate admission records")
    marker = body["operator_submission"]
    if isinstance(marker, dict) and marker.get("version") == 2:
        from wairu.sessions.tower_missions import validate_launch

        if body.keys() & {"model_comparison", "member_required_reads", "member_required_findings",
                          "fresh_draft_checks", "continued_draft_checks", "required_edit_baselines", "required_edit_guidance",
                          "required_edit_retry_turns", "required_edit_read_limit_turns", "required_edit_focus_read_rounds",
                          "required_edit_count_uncapped_turns", "required_edit_path_progress",
                          "worker_generation_budget", "opening_sources", "required_evidence_retry_turns",
                          "required_evidence_retry_findings_only"}:
            raise ValueError("Invalid saved Tower roster")
        validate_launch(body, workspace, marker)
        return marker
    extra = {1: set(), 3: {"readers", "destinations"}, 4: {"worktrees"}}
    if (not isinstance(marker, dict) or type(marker.get("version")) is not int or marker["version"] not in extra
            or marker.keys() - {"source_pins", "key_destination", "requires_reads", "requires_findings", "verification",
                                "recheck", "draft_failure",
                                "member_verifications", "spec_board", "require_edit", "member_required_edits",
                                "member_required_edit_paths", "partial_draft",
                                "resume_draft_check"} !=
                {"version", "sha256"} | extra[marker["version"]]
            or not isinstance(marker["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", marker["sha256"])
            or body.get("session_id") != operator_parent(workspace)
            or not body.get("member_routes") or not (body.get("worker_checkpoint") or body.get("worker_transport"))
            or any(field in body for field in ("parent_effect", "fork", "peer_group", "peer_messages",
                                               "task_board", "wake_request", "nested_reviewers"))
            or ("member_worktrees" in body) != (marker["version"] == 4)):
        raise ValueError("Invalid operator swarm admission")
    if "opening_sources" in body:
        from wairu.sessions.swarm_index import reviewed_index

        validate_opening_sources(body["opening_sources"], member_worktrees(body), len(body.get("continuations", ())),
                                 reviewed_index(body))
    if "worker_generation_budget" in body:
        validate_worker_generation_budget(body["worker_generation_budget"], complete=True)
        if (body.get("budget_id") is not None or not body.get("worker_checkpoint")
                or any(body.get("member_engines", ())) or not all(
                    isinstance(route, MemberRoute) and not route.openrouter_quote for route in manifest_routes(body)
                )):
            raise ValueError("Invalid worker generation settings for this recorded roster")
    if "spec_board" in marker:
        from wairu.spec_board import validate_board_launch

        if marker["version"] not in (1, 4) or "continuations" in body:
            raise ValueError("A specification board launch requires fresh operator assignments")
        validate_board_launch(marker["spec_board"], len(body["items"]))
    if "member_required_reads" in body or "requires_reads" in marker:
        if marker.get("requires_reads") is not True:
            raise ValueError("Required reads need an operator submission")
        if commits and "review_source_receipts" not in body:
            raise ValueError("Required committed reads need the Git source receipt policy")
        validate_required_reads(body.get("member_required_reads"), len(body["items"]), admitted=True, commits=commits)
    if "required_evidence_retry_turns" in body and (
        type(body["required_evidence_retry_turns"]) is not int or body["required_evidence_retry_turns"] < 1
        or not any(body.get("member_required_reads", ())) or body.get("parent_effect") or body.get("member_worktrees")
        or any(body.get("member_engines", ())) or not (body.get("worker_checkpoint") or body.get("worker_transport"))
    ):
        raise ValueError("Required evidence retries need a recorded, read-only operator roster")
    if "member_required_findings" in body or "requires_findings" in marker:
        if (marker.get("requires_findings") is not True or marker.get("requires_reads") is not True
                or "member_worktrees" in body):
            raise ValueError("Required findings need a read-only operator admission")
        validate_member_findings(body.get("member_required_findings"), body.get("member_required_reads"), admitted=True)
    if "required_evidence_retry_findings_only" in body and (
        body["required_evidence_retry_findings_only"] is not True or "required_evidence_retry_turns" not in body
        or not any(body.get("member_required_findings", ()))
        or not isinstance(checkpoint := body.get("worker_checkpoint"), dict)
        or checkpoint.get("transport") is not None or body.get("budget_id") is not None
        or not all(isinstance(route, MemberRoute) and not route.openrouter_quote for route in manifest_routes(body))
    ):
        raise ValueError("The default evidence retry allowance needs buffered, direct Lite findings")
    if "key_destination" in marker:
        destination = marker["key_destination"]
        routes = manifest_routes(body)
        if (not isinstance(destination, str) or not re.fullmatch(r"[0-9a-f]{64}", destination)
                or not routes or not all(isinstance(route, MemberRoute) and route.instance for route in routes)
                or len({route.instance for route in routes}) != 1):
            raise ValueError("Invalid named key destination in the swarm admission")
    if marker["version"] == 4:
        assignments = [binding["assignment"] for binding in member_worktrees(body) if binding]
        if not assignments or assignments != marker["worktrees"]:
            raise ValueError("The writable swarm differs from its admitted worktree assignments")
    validate_required_edit_policy(body, has_required_edits=bool(marker.get("require_edit") or marker.get("member_required_edits")))
    if "required_edit_path_progress" in body:
        from wairu.sessions.swarm_required_paths import validate_required_path_progress

        validate_required_path_progress(body)
    if "require_edit" in marker:
        bindings = member_worktrees(body)
        if (marker["require_edit"] is not True or marker["version"] != 4 or len(bindings) != 1
                or not bindings[0] or "checkpoint" not in bindings[0] or len(continuation_records(body)) != 1):
            raise ValueError("A required edit needs one admitted continued writer")
    if "member_required_edit_paths" in marker:
        from wairu.sessions.swarm_required_paths import validate_required_path_grants

        required = (1,) if marker.get("require_edit") else marker.get("member_required_edits", ())
        validate_required_path_grants(marker["member_required_edit_paths"], member_worktrees(body), required)
    if "partial_draft" in marker:
        from wairu.sessions.swarm_darwin import member_engine
        from wairu.sessions.swarm_required_paths import valid_path_edit_receipts

        draft = marker["partial_draft"]
        paths = marker.get("member_required_edit_paths", {}).get("1", [])
        if (not isinstance(draft, dict) or draft.keys() != {"paths", "edits", "engine"}
                or marker.get("require_edit") is not True or not marker.get("source_pins")
                or not paths or draft["paths"] != paths or not valid_path_edit_receipts(draft["edits"], paths)
                or len(draft["edits"]) >= len(paths)
                or draft["engine"] != ("darwin" if member_engine(body, 1) else "lite")
                or marker.keys() & {"verification", "recheck", "resume_draft_check", "member_verifications"}):
            raise ValueError("The operator partial draft differs from its admitted writer scope")
    if "member_required_edits" in marker or body.keys() & {"required_edit_baselines", "required_edit_guidance"}:
        if marker["version"] != 4 or "require_edit" in marker or continuation_records(body):
            raise ValueError("Required edit positions need fresh managed worktree writers")
        bindings = member_worktrees(body)
        positions = _required_edit_positions(marker.get("member_required_edits"), bindings)
        if positions != marker["member_required_edits"]:
            raise ValueError("Required edit positions are out of order")
        validate_required_edit_baselines(body.get("required_edit_baselines"), positions, bindings)
        if "required_edit_guidance" in body and (
            not isinstance(guidance := body["required_edit_guidance"], str) or not guidance.strip() or len(guidance) > 4096
        ):
            raise ValueError("Invalid saved required edit guidance")
    if "recheck" in marker and (marker["recheck"] is not True or "verification" not in marker):
        raise ValueError("Invalid writer recheck admission")
    if "verification" in marker:
        pin = marker["verification"]
        bindings = member_worktrees(body)
        if (not _valid_verifier_pin(pin, marker.get("draft_failure")) or len(bindings) != 1 or not (binding := bindings[0])
                or binding["assignment"] != pin["assignment"]
                or (binding.get("checkpoint") or {}).get("head") != pin["head"]
                or len(continuation_records(body)) != 1):
            raise ValueError("Invalid verifier evidence for a continued writer")
    if "draft_failure" in marker:
        _validate_draft_failure(marker["draft_failure"], marker.get("verification"), marker.get("recheck"))
        if binding["checkpoint"] != marker["draft_failure"]["checkpoint"]:
            raise ValueError("The successor checkout differs from the sealed failed draft")
    if "member_verifications" in marker:
        _validate_member_verifications(body, marker)
    if "fresh_draft_checks" in body:
        if marker["version"] != 4:
            raise ValueError("Invalid pinned profile check for a fresh writer")
        _validate_fresh_draft_checks(body)
    if "continued_draft_checks" in body:
        if marker["version"] != 4:
            raise ValueError("Invalid pinned profile check for a continued writer")
        _validate_continued_draft_checks(body, excluded=bound_verifications(marker))
    if "resume_draft_check" in marker:
        selection = marker["resume_draft_check"]
        pin = body.get("continued_draft_checks", {}).get("1", {})
        if (not valid_draft_check_name(selection) or marker["version"] != 4 or len(body["items"]) != 1
                or len(continuation_records(body)) != 1 or pin.get("check") != selection):
            raise ValueError("The saved writer's draft check differs from the operator selection")
    if marker["version"] == 3:
        if not valid_reader_grants(workspace, marker["readers"]) or body.get("policy", {}).get("readers") != marker["readers"]:
            raise ValueError("The background swarm exceeds its admitted reader scope")
        destinations = marker["destinations"]
        routes = manifest_routes(body)
        if (not isinstance(destinations, dict) or not all(isinstance(r, MemberRoute) and r.instance for r in routes)
                or destinations.keys() != {route.grant for route in routes}
                or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in destinations.values())
                or any(route.destination_revision and route.destination_revision != destinations[route.grant] for route in routes)):
            raise ValueError("The background swarm differs from its admitted destinations")
    if marker["version"] == 3 or "source_pins" in marker:
        if marker.get("source_pins", []) != continued_source_pins(continuation_records(body)):
            raise ValueError("The background swarm differs from its approved continuation sources")
    if "model_comparison" in body:
        items = body["items"]
        routes = manifest_routes(body)
        if (marker["version"] != 1 or body["model_comparison"] is not True or "continuations" in body
                or not isinstance(items, list) or not items or not isinstance(items[0], str) or not items[0].strip()
                or any(item != items[0] for item in items) or len(routes) != len(items)
                or not all(isinstance(route, MemberRoute) for route in routes)
                or not isinstance(body.get("prompt_template"), str) or "{{item}}" not in body["prompt_template"]):
            raise ValueError("Invalid saved model comparison")
        comparison_routes([route.grant for route in routes])
        require_comparison_size(body["prompt_template"].replace("{{item}}", items[0]), len(items))
    return marker


def operator_manifest(journal, workspace, batch, *, submission=None):
    try:
        with journal.transaction() as db:
            row = db.execute(
                """SELECT p.workspace,p.parent,p.category,e.kind,e.body FROM streams p
                   JOIN events e ON e.stream=p.id AND e.seq=1 WHERE p.id=?""",
                (batch,),
            ).fetchone()
    except (FileNotFoundError, UninitializedJournal):
        return None
    if row is None:
        return None
    if (row["workspace"], row["parent"], row["category"], row["kind"]) != (
        workspace, operator_parent(workspace), "swarm", "batch.opened",
    ):
        raise ValueError("No operator swarm exists at that address in this workspace")
    body = json.loads(row["body"])
    marker = operator_admission(body, workspace)
    if marker is None:
        raise ValueError("Invalid operator swarm admission")
    if submission is not None:
        saved = {key: value for key, value in marker.items() if key != "key_destination"}
        expected = replace(submission, key_destination=None).record()
        legacy_match = (
            "review_commits" not in body and submission.legacy_review_sha256 is not None
            and saved == {**expected, "sha256": submission.legacy_review_sha256}
        )
        if saved != expected and not legacy_match:
            raise ValueError("This request ID already names a different swarm submission")
    return body


def fresh_routes(args, config):
    if not args.get("items"):
        return []
    if "member_models" in args:
        return args["member_models"]
    if "model" not in args:
        settings = config.get("wairu", {})
        provider = settings.get("default_provider")
        model = settings.get("default_model")
        if not provider or not model:
            raise ValueError("Choose a worker model as INSTANCE:MODEL or select a configured swarm preset")
        args["model"] = f"{provider}/{model}"
    return [args["model"]]


def _operator_worker(journal, workspace, worker):
    parent = operator_parent(workspace)
    try:
        batch, ordinal = member_ref(current_member(journal, workspace, parent, worker))
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No source operator swarm in this workspace") from None
    opening = operator_manifest(journal, workspace, batch)
    if opening is None:
        raise ValueError("No source operator swarm in this workspace")
    choices = manifest_routes(opening)
    if ordinal > len(choices) or not choices[ordinal - 1]:
        raise ValueError("The source worker has no admitted route")
    return opening, choices[ordinal - 1]


def continuation_routes(journal, workspace, instructions):
    return [_operator_worker(journal, workspace, worker)[1].grant for worker in instructions]


def workspace_reader_roots(config, workspace):
    configured = config.get("allowed_dirs", [])
    if not isinstance(configured, list) or not all(isinstance(root, str) and root.strip() for root in configured):
        raise ValueError("Reader allowed_dirs must be a list of paths")
    roots = set()
    for root in configured or [str(workspace)]:
        path = Path(root).expanduser().resolve()
        if workspace.is_relative_to(path):
            roots.add(str(workspace))
        elif path.is_relative_to(workspace):
            roots.add(str(path))
    return sorted(roots)


def _reader_roots_still_granted(granted, allowed):
    return all(Path(root).resolve() == Path(root) and any(Path(root).is_relative_to(a) for a in allowed)
               for root in granted)


async def operator_swarm(client, journal, workspace, config, runtime, *, routes, budget, roles, worker_preset=None,
                         worktrees=None, tower_survey_only=False, allow_peers=False, reader_grants=None,
                         operator_writers=False, code_index=None, worker_capture=None, cleanup=None):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_TOOLS
    from wairu.sessions.tool_dispatch import ToolDispatcher

    settings = config.get("wairu", {})
    if reader_grants is not None and ((worktrees and not operator_writers) or not valid_reader_grants(workspace, reader_grants)):
        raise ValueError("Invalid background swarm reader grants")
    tools = []
    reader_roots = {} if operator_writers else None
    plugins = [("files", FilesPlugin), ("shell", ShellPlugin)]
    if worktrees and not operator_writers:
        plugins = [("files", FilesPlugin)]
    if tower_survey_only:
        plugins = []
    names = (_READERS | WORKTREE_EDITS if operator_writers else WORKTREE_TOOLS) if worktrees else _READERS
    for name, plugin_type in plugins:
        section = settings.get("plugins", {}).get(name, {})
        if worktrees and name == "files":
            if not section.get("enabled", True):
                raise ValueError("Managed worktree writers require the native files plugin")
        else:
            roots = workspace_reader_roots(section, Path(workspace))
            if not roots:
                continue
            section = {**section, "allowed_dirs": roots}
        plugin = plugin_type(section)
        await plugin.initialize()
        if reader_roots is not None:
            roots = workspace_reader_roots({"allowed_dirs": plugin.allowed_dirs}, Path(workspace))
        for tool in plugin.get_tools():
            if tool.name not in names:
                continue
            if reader_roots is not None and tool.name in _READERS:
                granted = roots if reader_grants is None else reader_grants.get(tool.name, [])
                if not await asyncio.to_thread(_reader_roots_still_granted, granted, roots):
                    raise ValueError("The configured reader roots have changed")
                if granted:
                    reader_roots[tool.name] = granted
            elif reader_grants is not None and not operator_writers:
                granted = reader_grants.get(tool.name)
                if not granted:
                    continue
                if not await asyncio.to_thread(_reader_roots_still_granted, granted, plugin.allowed_dirs):
                    raise ValueError("The configured reader roots have changed")
                reader = copy(plugin)
                reader.allowed_dirs = granted
                tool = replace(tool, handler=getattr(reader, tool.name))
            tools.append(replace(tool, rune_id=f"wairu/plugins/{name}/{tool.name}"))
    subagent_settings = settings.get("subagents", {})
    if subagent_settings.get("research_tools"):
        if cleanup is None:
            raise ValueError("Operator research tools require a managed Swarm lifetime")
        from wairu.plugins.builtin.web import WebPlugin
        from wairu.plugins.registry import configure_host_research

        web = WebPlugin(settings.get("plugins", {}).get("web", {}))
        await web.initialize()
        cleanup.push_async_callback(web.shutdown)
        if not await configure_host_research(web, client.config, operator_parent(workspace)):
            raise ValueError("Configure wairu.research.host_store_dir before granting research tools")
        tools.extend(
            replace(tool, rune_id=f"wairu/plugins/web/{tool.name}")
            for tool in web.get_tools()
            if tool.name in subagent_settings["research_tools"]
        )
    allowed = None
    if worktrees or code_index:
        from wairu.personas import default_persona_name, resolve_persona

        persona = default_persona_name(config)
        allowed = resolve_persona(persona, config).tool_allow if persona else None
    dispatcher = ToolDispatcher(client, operator_parent(workspace), tools=tools, coding_loop=True, tool_allow=allowed)
    workers = SubagentsPlugin(subagent_settings)
    await workers.initialize()
    workers.set_llmcore(client)
    workers.configure_parent(dispatcher=dispatcher, review_reader_roots=reader_roots)
    scoped, policy = workers.review_scope()
    if reader_grants is not None and policy["readers"] != reader_grants:
        raise ValueError("The configured swarm readers have changed")
    if not tower_survey_only and not scoped:
        raise ValueError("There are no granted readers in this workspace")
    swarm = LocalSwarm(dispatcher, workers, journal=journal, runtime=runtime,
                       worker_compaction_config=settings.get("swarm_compaction", {}), worker_capture=worker_capture,
                       worker_darwin_config=settings.get("swarm_darwin", {}))
    await asyncio.to_thread(swarm.set_enabled, True, budget_id=budget, routes=routes, roles=roles,
                            guarded_streams=budget is not None, worker_preset=worker_preset, worktree_grants=worktrees,
                            allow_peers=allow_peers, code_index=code_index)
    return swarm


def bootstrap_route(routes):
    """Use an admitted native route to initialize llmcore without sending a request."""
    pooled = None
    for route in routes:
        if isinstance(route, MemberRoute):
            return route.instance or split_worker_route(route.grant)[0], route.model
        if isinstance(route, CodingPool):
            if pooled is None:
                offer = route.offers[0]
                pooled = offer["instance"], offer["model"]
        elif not pool_grant(route):
            instance, model, _ = split_worker_route(route)
            return instance, model
    return pooled or (None, None)
