# src/wairu/cli/commands/print_cmd.py
"""
Wairu Print Command — Headless/CI Mode (F11)

``wairu -p "PROMPT"`` runs ONE agentic turn (chat → tool calls → tool
results → final text) through the same :class:`ToolDispatcher` machinery
as the REPL, then exits.  No interactive UI, no prompt_toolkit: tool
approval comes from a declarative policy
(:mod:`wairu.sessions.approval_policy`) driven by ``--permission-mode``
and ``--allowed-tools``.

Usage:
    wairu -p "summarize the failing tests"
    wairu -p - < prompt.txt
    git diff | wairu -p "review this diff" --output-format json
    wairu -p "fix lint" --allowed-tools run_command --permission-mode default

Output formats:
    text  Final assistant text on stdout (default).
    json  One JSON object: {"response", "session_id", "turns",
          "tokens_used", "tool_calls": [{"name", "approved", "ok"}]}.
          Darwin turns add {"engine", "iterations", "terminal_mode",
          "termination_reason"}.
    jsonl Versioned progress records and one terminal result on stdout.

Exit codes:
    0  success
    1  fatal error (bad flags, empty prompt, turn failure)
    3  provider / llmcore unavailable
    4  response schema validation failed
    5  a recorded program needs approval
    8  the saved response is incomplete
    9  the required check or its spec input evidence did not qualify
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import signal
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional

from wairu.config.resolver import ExplicitProfileError, require_explicit_profile
from wairu.credentials import (
    CredentialError,
    ProviderStartupError,
    format_missing_provider_credential,
    provider_instance_name,
)
from wairu.exceptions import GrimoireStartupError
from wairu.sessions.stream_idle import (
    headless_retry_idle_once_from_config, stream_idle_seconds_from_config,
)
from wairu.integrations.grimoire_runtime import build_grimoire_runtime
from wairu.plugins.line_reader import compact_numbered_feedback_from_config
from wairu.plugins.mcp_bridge import build_mcp_sources, load_mcp_config
from wairu.provider_status import llmcore_startup_diagnostic
from wairu.repl.model_catalog import EFFORTS, provider_config_scope
from wairu.repl.route_picker import parse_launch_model
from wairu.repl.startup_route import (
    SavedProviderConfigurationChanged,
    StartupRoute,
    preferred_provider_route,
    read_named_launch_route,
    read_route_record,
    validate_launch_route,
)
from wairu.sessions.approval_policy import HEADLESS_APPROVAL_CATALOG_VERSION, build_approval_callback, parse_allowed_tools
from wairu.sessions.batch_patch import revisioned_line_patches_from_config
from wairu.sessions.coding_pool import bind_coding_pool
from wairu.sessions.pool_input import configured_pool_input_limit, require_pool_input_policy
from wairu.sessions.coding_program_contract import (
    EXIT_PROGRAM_APPROVAL_REQUIRED,
    HEADLESS_PROGRAM_TURN_VERSION,
)
from wairu.sessions.coding_receipts import (
    BUDGETED_CODING_RECEIPT_VERSION,
    CODING_RECEIPT_VERSION,
    FLAT_SEARCH_OUTPUT_READER_VERSION,
    GRIMOIRE_SKILLDOC_PROFILE,
    HEADLESS_ROUTE_TURN_VERSION,
    HEADLESS_BOUNDED_CONTEXT_TURN_VERSION,
    HEADLESS_TASK_CONTEXT_TURN_VERSION,
    POOLED_CODING_RECEIPT_VERSION,
    SHELL_OUTPUT_EXCERPT_VERSION,
    STRUCTURED_CODING_VERSIONS,
    CodingReceipts,
    ProgramApprovalRequired,
    UnsettledTurn,
)
from wairu.sessions.deferred_tools import (
    compact_tool_annotations_from_config, eager_tools_from_config, exact_tool_search_from_config,
    tool_schema_budget_from_config, valid_tool_names,
)
from wairu.sessions.saved_text_reads import offload_file_feedback_from_config, saved_text_requires_selector_from_config
from wairu.sessions.headless_prompt import (
    BASE_SPELL,
    CHECK_SPELL,
    CONTINUATION_SPELL,
    HEADLESS_COMPACT_PROMPT_VERSION,
    HEADLESS_COMPACT_RECALL_PROMPT_VERSION,
    HEADLESS_PROMPT_EVENT,
    HEADLESS_RECALL_PROMPT_VERSIONS,
    HEADLESS_TASK_PROMPT_VERSION,
    HEADLESS_TASK_RECALL_PROMPT_VERSION,
    REPAIR_SPELL,
    SCHEMA_SPELL,
    capture_headless_prompt,
    headless_prompt_text,
    with_headless_recall,
)
from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.mcp_output import MCP_OUTPUT_VERSION
from wairu.sessions.required_edits import (
    NATIVE_EDIT_TOOLS,
    REQUIRED_EDIT_CHECK_GUIDANCE_VERSION,
    REQUIRED_EDIT_VERSION,
    last_edit_recovery_fields,
    read_edit_recovery_fields,
    required_edit_completion,
    revisioned_file_read_fields,
)
from wairu.sessions.required_check import (
    EXIT_REQUIRED_CHECK_FAILED,
    HEADLESS_BEFORE_COMPLETION_TURN_VERSIONS,
    HEADLESS_CHECK_FINISH_TURN_VERSION,
    HEADLESS_CHECKPOINTS_TURN_VERSION,
    HEADLESS_READY_CHECKPOINTS_TURN_VERSION,
    HEADLESS_SMOKE_CHECK_TURN_VERSION,
    HEADLESS_CHECKPOINT_TURN_VERSION,
    READY_CHECKPOINT_FIELDS,
    RESERVED_CHECK_FIELDS,
    REQUIRED_CHECK_TURN_VERSION,
    RESERVED_HEADLESS_CHECK_TURN_VERSION,
    ShellTestPolicy,
    local_verifier_fallback_fields,
    pinned_verifier_arguments,
    required_check_completion,
    required_check_summary,
    reserve_final_check_after_edits,
    verified_completion_evidence,
    reserved_check_fields,
    required_check_evidence_version,
    valid_check_command,
    valid_check_tail_lines,
    valid_check_timeout,
    reserved_check_guidance,
    verifier_prompt_command,
    verifier_edit_observation_fields,
    verifier_supervision_fields,
)
from wairu.sessions.response_schema import EXIT_INVALID_RESPONSE, ResponseSchema
from wairu.sessions.spending import BudgetLedger, bind_coding_spend, guarded_turn_schedule, supports_budgeted_coding_effort
from wairu.sessions.swarm_parent import (
    coding_swarm_effects,
    headless_swarm_scope,
    prepare_headless_swarm_scope,
    validate_headless_swarm_scope,
)
from wairu.sessions.swarm_retry import parse_retry_options
from wairu.sessions.swarm_routes import worker_grant
from wairu.sessions.swarm_scheduling import recorded_capacity_schedule
from wairu.sessions.tool_dispatch import (
    ApprovalCallback,
    ToolDispatcher,
    ToolTurnResult,
    coding_loop_from_config,
    direct_output_token_options,
    keep_coding_journal_open_from_config,
    native_tool_feedback_supported,
    recorded_response_token_reserve,
    stream_text_from_config,
    supports_retry_read_timeout,
    tool_outcome_ok,
    tool_role_mode_from_config,
)
from wairu.sessions.tool_outcomes import (
    DEFAULT_TOOL_ROUNDS,
    EXIT_OUTPUT_TRUNCATED,
    EXIT_TOOL_REJECTED,
    EXIT_TOOL_STALLED,
    HEADLESS_LOCAL_STALL_POLICY,
    OUTPUT_LIMIT_NOTICE,
    REPEATED_TOOL_FAILURE_POLICY,
    TOOL_LIMIT_SYNTHESIS_POLICY,
    TOOL_REJECTED,
    TOOL_STALLED,
    TOOL_STALL_CONTINUATIONS,
    TOOL_SYNTHESIS_EMPTY,
    TRUNCATED_TOOL_NOTICE,
    foreground_argument_repair_options,
    foreground_source_validation,
    max_output_tokens_from_config,
    max_tool_rounds_from_config,
    offload_shell_feedback_from_config,
    output_limit_redraft_from_config,
    reasoning_tokens_from_config,
    shell_result_summary,
    source_range_summary,
    stalled_tool_response,
    tool_error_summary,
    tool_limit_notice,
)
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.turn_cancellation import (
    CancellationQueued,
    pending_cancellation,
    record_cancellation,
    run_cancellable,
)
from wairu.sessions.turn_pausing import (
    EXIT_HEADLESS_PAUSED,
    HeadlessPauseQueued,
    pending_pause,
    record_pause,
    resume_paused_turn,
)
from wairu.sessions.user_questions import QUESTION_FORM_VERSION

if TYPE_CHECKING:
    from wairu.cli.headless_jsonl import HeadlessJsonl
    from wairu.plugins.mcp_bridge import MCPToolSource
    from wairu.sessions.darwin_headless import DarwinHeadlessLimits

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FATAL = 1
EXIT_PROVIDER_UNAVAILABLE = 3

#: Valid values for ``--output-format``.
OUTPUT_FORMATS: tuple[str, ...] = ("text", "json", "jsonl")

#: Valid values for ``--engine`` in headless mode.
ENGINES: tuple[str, ...] = ("lite", "darwin", "auto")


def print_command(
    prompt: str,
    config: Optional[Path] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    output_format: str = "text",
    allowed_tools: str | list[str] | None = None,
    permission_mode: str | None = None,
    image: Optional[str] = None,
    engine: Optional[str] = None,
    early_config: Optional[dict[str, Any]] = None,
    trace_file: Optional[Path] = None,
    record_turn: bool = False,
    resume_turn: str | None = None,
    trace_context: bool = False,
    trace_draft: bool = False,
    budget: str | None = None,
    pool: str | None = None,
    trace_http: bool = False,
    trace_http_bodies: int | None = None,
    trace_workers: bool = False,
    trace_worker_http_bodies: int | None = None,
    trace_council: bool = False,
    stream: HeadlessJsonl | None = None,
    response_schema_path: Path | None = None,
    effort: str | None = None,
    route: str | None = None,
    tool_round_limit: int | None = None,
    tool_schema_budget_override: int | None = None,
    require_check: str | None = None,
    require_edit: list[str] | None = None,
    require_findings_path: Path | None = None,
    findings_repairs: int | None = None,
    findings_from_swarm: bool | None = None,
    reserve_check_round: bool = False,
    check_tail_lines: int | None = None,
    check_timeout: int | None = None,
    scoped_instructions_default: bool = False,
    batch_reads_default: bool = False,
    swarm: bool = False,
    swarm_readers: str | None = None,
    swarm_require_reads: bool = False,
    swarm_nested_reviewers: int | None = None,
    swarm_nested_depth: int | None = None,
    swarm_require_nested_reads: bool = False,
    swarm_max_batches: int | None = None,
    swarm_route: str | None = None,
    swarm_budget: str | None = None,
    swarm_worktrees: list[str] | None = None,
    swarm_worker_engine: str | None = None,
    swarm_required_edits: list[str] | None = None,
    swarm_required_edit_paths: list[str] | None = None,
    swarm_roles: list[str] | None = None,
    swarm_retry: str | None = None,
    council_preset: str | None = None,
    council_budget: str | None = None,
    preview_context: bool = False,
    context_text: bool = False,
    pin_task: bool = False,
    allow_steering: bool = False,
    review_tools: bool = False,
    review_only: str | None = None,
    allow_questions: bool = False,
    key_from_dotenv: tuple[Path, str] | None = None,
    retry_provider_at: int | None = None,
    retry_read_timeout: int | None = None,
    spec_workflow_scope: dict | None = None,
    tool_scope: str | None = None,
    repair_plan: dict | None = None,
    headless_auto_repair: dict | None = None,
) -> int:
    """Run one headless agentic turn and return a process exit code.

    Args:
        prompt: The user prompt; ``"-"`` reads it from stdin, and piped
            stdin content is appended to a literal prompt.
        config: Path to configuration file (same chain as ``wairu run``).
        provider: LLM provider override.
        model: Model override.
        effort: Reasoning effort for a direct model route.
        route: Profile-local named provider, model and effort.
        tool_round_limit: Tool-capable steps for a new Lite turn.
        output_format: ``"text"``, ``"json"`` or ``"jsonl"``.
        allowed_tools: Comma-separated tool names auto-approved by policy.
        permission_mode: See :data:`wairu.sessions.approval_policy.PERMISSION_MODES`.
        image: Optional local image path (F12) attached to the prompt via the
            ``inline_images`` convention so a vision model can see it.
        engine: Execution engine — ``"lite"`` (default), ``"darwin"``, or
            ``"auto"``.  ``None`` defers to ``[wairu.darwin] engine`` (else
            lite).  ``darwin`` runs one llmcore cognitive-cycle turn; ``auto``
            classifies and routes complex turns to darwin, simple ones to lite.
        early_config: Pre-loaded config dict (to avoid re-loading).

    Returns:
        Process exit code (0 ok, 1 fatal, 3 provider/llmcore unavailable).
    """
    if output_format not in OUTPUT_FORMATS:
        print(
            f"Error: invalid --output-format {output_format!r} "
            f"(choose from: {', '.join(OUTPUT_FORMATS)})",
            file=sys.stderr,
        )
        return EXIT_FATAL
    if output_format == "jsonl" and stream is None:
        print("Error: JSONL requires a headless stream writer", file=sys.stderr)
        return EXIT_FATAL
    if spec_workflow_scope is not None and not record_turn:
        print("Error: Spec workflows need a recorded Lite turn.", file=sys.stderr)
        return EXIT_FATAL
    if preview_context and (resume_turn is not None or trace_file is not None):
        print("Error: --preview-context requires a new --print prompt without --trace-file", file=sys.stderr)
        return EXIT_FATAL
    if trace_draft and (resume_turn is not None or preview_context or trace_file is None):
        print("Error: --trace-draft requires a new Lite --print prompt and --trace-file", file=sys.stderr)
        return EXIT_FATAL
    if resume_turn is None and not _require_headless_profile(config, output_format, stream):
        return EXIT_FATAL
    early_config = early_config or {}
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, find_darwin_recording

    try:
        darwin_recording = find_darwin_recording(resume_turn, include_interactive=True)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FATAL
    headless_tool_scope = None
    if tool_scope is not None:
        headless_tool_scope = sorted(name.strip() for name in tool_scope.split(","))
        if not valid_tool_names(headless_tool_scope):
            print("Error: --tool-scope requires distinct comma-separated tool names.", file=sys.stderr)
            return EXIT_FATAL
        if engine not in (None, "lite", "auto", "darwin"):
            print("Error: --tool-scope requires a headless Lite or Darwin turn.", file=sys.stderr)
            return EXIT_FATAL
        if resume_turn is None:
            engine = "darwin" if engine == "darwin" else "lite"
            record_turn |= not preview_context
    required_findings = None
    if require_findings_path is not None:
        from wairu.sessions.swarm_submissions import read_manifest
        from wairu.sessions.turn_findings import finding_contract

        if preview_context or engine not in (None, "lite", "darwin"):
            print("Error: --require-findings requires a recorded headless Lite or Darwin turn.", file=sys.stderr)
            return EXIT_FATAL
        try:
            required_findings = read_manifest(require_findings_path, "foreground finding")
            finding_contract(required_findings)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_FATAL
        if resume_turn is None:
            engine, record_turn = engine or "lite", True
    if darwin_recording is not None:
        if darwin_recording.writer.category == INTERACTIVE_DARWIN_RECORDING:
            print("Error: Reopen this interactive turn with wairu run --resume-turn ID.", file=sys.stderr)
            return EXIT_FATAL
        if engine not in (None, "darwin", "auto"):
            print("Error: Resume this recorded turn with the Darwin engine.", file=sys.stderr)
            return EXIT_FATAL
        engine = "darwin"
    wairu_config = early_config.get("wairu", {})
    darwin_section = wairu_config.get("darwin", {}) if isinstance(wairu_config, dict) else {}
    if not isinstance(darwin_section, dict):
        darwin_section = {}
    configured_engine = str(darwin_section.get("engine", "") or "").strip() or "lite"
    darwin_verifier = None
    if require_check is not None:
        if not valid_check_command(require_check):
            print("Error: --require-check requires a nonempty command of at most 8192 characters.", file=sys.stderr)
            return EXIT_FATAL
        if resume_turn is None and (engine or configured_engine) == "darwin" and route is None:
            darwin_verifier = pinned_verifier_arguments(require_check, check_tail_lines, check_timeout)
        else:
            record_turn |= resume_turn is None
    required_edit_paths = None
    darwin_edit_paths = None
    if require_edit:
        from wairu.sessions.required_edits import prepare_edit_paths

        if resume_turn is not None or preview_context or engine not in (None, "lite", "darwin"):
            print("Error: --require-edit requires a new recorded Lite or Darwin turn.", file=sys.stderr)
            return EXIT_FATAL
        try:
            required_edit_paths = prepare_edit_paths(Path.cwd(), require_edit)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_FATAL
        engine, record_turn = ("darwin" if (engine or configured_engine) == "darwin" else "lite"), True
        if engine == "darwin":
            if darwin_verifier is None:
                print("Error: Darwin --require-edit requires a local --require-check command.", file=sys.stderr)
                return EXIT_FATAL
            darwin_edit_paths, required_edit_paths = required_edit_paths, None
    # On --resume-turn these three become assertions of the exact values saved
    # in the recorded opening; no new check fields are computed from live config.
    if reserve_check_round and resume_turn is None and (require_check is None or preview_context):
        print("Error: --reserve-check-round requires a new Lite turn with --require-check.", file=sys.stderr)
        return EXIT_FATAL
    if check_tail_lines is not None and (
        resume_turn is None and (require_check is None or not valid_check_tail_lines(check_tail_lines))
    ):
        print("Error: --check-tail-lines requires a new --require-check and a preview of 1 to 2000 lines.", file=sys.stderr)
        return EXIT_FATAL
    if check_timeout is not None and (
        resume_turn is None and (require_check is None or not valid_check_timeout(check_timeout))
    ):
        print("Error: --check-timeout requires a new --require-check and a positive whole-second timeout.", file=sys.stderr)
        return EXIT_FATAL

    if engine is not None and engine not in ENGINES:
        print(
            f"Error: invalid --engine {engine!r} (choose from: {', '.join(ENGINES)})",
            file=sys.stderr,
        )
        return EXIT_FATAL

    requested_permission_mode = permission_mode
    if permission_mode is None:
        permission_mode = "default"
    review_only_names: frozenset[str] = frozenset()
    try:
        if review_tools and permission_mode == "deny-all":
            raise ValueError("--review-tools requires a permission mode that allows explicit approval")
        if review_only is not None:
            if not review_tools:
                raise ValueError("--review-only requires --review-tools")
            if permission_mode in ("deny-all", "approve-all"):
                raise ValueError("--review-only requires a permission mode that allows explicit approval")
            if any(not part.strip() for part in review_only.split(",")):
                raise ValueError("--review-only requires nonblank comma-separated tool names")
            review_only_names = parse_allowed_tools(review_only)
            if not review_only_names:
                raise ValueError("--review-only requires at least one nonblank tool name")
        approval_callback = build_approval_callback(permission_mode, allowed_tools, review_only_names)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_FATAL

    # A resume never opens a new recorded turn; --review-tools there only
    # asserts the recorded review profile after the receipt is loaded.
    record_turn |= resume_turn is None and (
        swarm or council_preset is not None or pin_task or allow_steering or review_tools or allow_questions or trace_draft
    )
    if council_budget is not None and council_preset is None:
        print("Error: --council-budget requires --council-preset", file=sys.stderr)
        return EXIT_FATAL
    if council_preset is not None and ((not council_budget and not budget) or resume_turn is not None):
        print("Error: --council-preset requires a new recorded turn and a Council budget", file=sys.stderr)
        return EXIT_FATAL
    headless_cancellation = record_turn and CODING_RECEIPT_VERSION > 1
    headless_pause = headless_cancellation
    if resume_turn is not None and (record_turn or prompt or image):
        print("Error: --resume-turn takes its prompt and attachments from the journal", file=sys.stderr)
        return EXIT_FATAL
    if retry_provider_at is not None and resume_turn is None:
        print("Error: --retry-provider-at requires --resume-turn", file=sys.stderr)
        return EXIT_FATAL
    if retry_read_timeout is not None and retry_provider_at is None:
        print("Error: --retry-read-timeout requires --retry-provider-at", file=sys.stderr)
        return EXIT_FATAL
    if budget is not None and (not record_turn or image):
        print("Error: --budget requires a new recorded text-only coding turn", file=sys.stderr)
        return EXIT_FATAL
    if pool is not None and (not budget or not pool.strip() or provider is not None or model is not None):
        print("Error: --pool requires --budget and selects the route for this recorded turn", file=sys.stderr)
        return EXIT_FATAL
    named_launch_route = None
    try:
        if repair_plan is not None:
            if repair_plan["route"] is not None:
                named_launch_route = read_route_record(repair_plan["route"])
                provider, model = named_launch_route.choice.provider, named_launch_route.choice.model
            else:
                from wairu.sessions.headless_repair import read_repair_destination

                destination = read_repair_destination(repair_plan["headless_repair_destination"])
                provider, model = destination.instance, destination.model
            qualified = True
        elif route is None:
            provider, model, qualified = parse_launch_model(
                config, provider, model, load_dotenv_file=key_from_dotenv is None,
            )
        else:
            if any(value is not None for value in (provider, model, effort, resume_turn, budget, pool)):
                raise ValueError("Use --route without --provider, --model, --effort, --resume-turn, --budget or --pool.")
            named_launch_route = read_named_launch_route(
                config, route, **({"load_dotenv_file": False} if key_from_dotenv is not None else {}),
            )
            provider, model, qualified = named_launch_route.choice.provider, named_launch_route.choice.model, True
        if key_from_dotenv is not None and resume_turn is None:
            provider = provider_instance_name(provider)
            if provider is None:
                raise ValueError("--key-from-dotenv requires --provider, --model INSTANCE:MODEL or --route.")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FATAL
    if repair_plan is not None:
        resolved_prompt = repair_plan["prompt"]
    else:
        resolved_prompt = _resolve_prompt(prompt) if resume_turn is None else ""
    if resume_turn is None and not resolved_prompt.strip():
        print("Error: empty prompt", file=sys.stderr)
        return EXIT_FATAL

    # F12: load an attached image up-front so a bad path / oversize file fails
    # fast with a clear message, before any provider or plugin wiring.
    attachments: Optional[list[dict[str, Any]]] = None
    if image:
        try:
            from wairu.plugins.builtin.media import load_inline_image

            attachments = [load_inline_image(image)]
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return EXIT_FATAL

    # Resolve provider/model exactly like the run command: CLI flag first,
    # then [wairu], then [llmcore] config sections.
    llmcore_config = early_config.get("llmcore", {})
    effective_provider = (
        provider
        or wairu_config.get("default_provider")
        or llmcore_config.get("default_provider")
    )
    configured_model = wairu_config.get("default_model") or llmcore_config.get("default_model")
    provider_default_model = provider is not None and model is None
    effective_model = None if provider_default_model else model or configured_model
    try:
        swarm_recovery = (_headless_swarm_retry(swarm_retry, resume_turn, allow_unopened=darwin_recording is not None)
                          if swarm_retry is not None else None)
        swarm_scope = None
        swarm_darwin_config = None
        nested_scope = {}
        reader_grant = None
        if swarm_readers is not None:
            from wairu.sessions.swarm_parent import validate_review_readers

            reader_grant = sorted(name.strip() for name in swarm_readers.split(","))
            validate_review_readers(reader_grant)
            if resume_turn is None and (not swarm or (headless_tool_scope is not None and "agent_swarm" not in headless_tool_scope)):
                raise ValueError("Grant --swarm and allow agent_swarm in the parent tool scope to use --swarm-readers.")
        if swarm_require_reads:
            if (not swarm or resume_turn is not None
                    or (headless_tool_scope is not None and "agent_swarm" not in headless_tool_scope)):
                raise ValueError("Use --swarm-require-reads on a new recorded prompt with agent_swarm allowed.")
            reader_grant = sorted(set(reader_grant or ()) | {"read_file_lines"})
        if swarm_nested_reviewers is not None:
            from wairu.sessions.swarm_nested import (
                nested_findings_from_config, nested_read_targets_from_config, validate_nested_depth,
                validate_nested_limit, validate_nested_read_policy,
            )

            if (not swarm or not record_turn or resume_turn is not None or preview_context
                    or (headless_tool_scope is not None and "agent_swarm" not in headless_tool_scope)):
                raise ValueError("Use --swarm-nested-reviewers on a new recorded prompt with agent_swarm allowed.")
            if swarm_require_reads or swarm_worktrees or swarm_required_edits or swarm_required_edit_paths:
                raise ValueError("Nested Swarm grants require read-only workers. Use --swarm-require-nested-reads for children.")
            settings = wairu_config.get("subagents", {})
            read_policy = validate_nested_read_policy(
                "required" if swarm_require_nested_reads else settings.get("nested_read_policy", "optional"),
            )
            nested_scope = {"nested_reviewers": validate_nested_limit(swarm_nested_reviewers), "nested_read_policy": read_policy}
            if nested_read_targets_from_config(settings, read_policy):
                nested_scope["nested_read_targets"] = True
            if swarm_nested_depth is not None:
                nested_scope["nested_depth"] = validate_nested_depth(swarm_nested_depth)
            if read_policy == "required" or (read_policy == "optional" and reader_grant is None):
                reader_grant = sorted(set(reader_grant or ()) | {"read_file_lines"})
            if "read_file_lines" in (reader_grant or ()):
                policy = nested_findings_from_config(settings, read_policy, wairu_config.get("protocol", {}))
                if policy:
                    nested_scope["nested_findings_policy"] = policy
        if swarm_worktrees or swarm_required_edits or swarm_required_edit_paths or swarm_worker_engine is not None or swarm_roles:
            if not swarm or resume_turn is not None:
                raise ValueError("Use Swarm grants with --swarm on a new --print prompt.")
            if swarm_worker_engine not in (None, "lite", "darwin"):
                raise ValueError("Choose lite or darwin for --swarm-worker-engine.")
            if swarm_worker_engine == "darwin":
                if not swarm_worktrees:
                    raise ValueError("Grant a managed checkout with --swarm-worktree ASSIGNMENT to allow Darwin writers.")
                swarm_darwin_config = wairu_config.get("swarm_darwin", {})
                if not isinstance(swarm_darwin_config, dict):
                    raise ValueError("Set [wairu.swarm_darwin] to a Darwin worker configuration table.")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FATAL

    # R-2: [wairu.protocol] tool_role guard ("auto" default).
    protocol_section = (
        wairu_config.get("protocol", {}) if isinstance(wairu_config, dict) else {}
    )
    if repair_plan is not None:
        protocol_section = dict(protocol_section or {})
        for key in ("checkpoints", "check_after_rounds", "check_checkpoint_command"):
            protocol_section.pop(key, None)
        protocol_section.update(finish_after_check=True, verifier_only_run_command=True)
        if repair_plan.get("repair_verify_after_edit") is True:
            protocol_section["check_after_rounds"] = repair_plan["check_after_rounds"]
    tool_role = tool_role_mode_from_config(protocol_section)
    round_settings = protocol_section if resume_turn is None else {}
    if tool_round_limit is not None:
        round_settings = {"max_tool_rounds": tool_round_limit}
    check_fields = {}
    try:
        if findings_from_swarm is not None and (required_findings is None or engine != "darwin" or resume_turn is not None):
            raise ValueError("--findings-from-swarm requires a new recorded Darwin --require-findings turn.")
        use_swarm_findings = False
        darwin_findings = None
        findings_repair_limit = None
        findings_repair_excerpt_bytes = None
        findings_synthesis_excerpt_bytes = None
        if required_findings is not None and resume_turn is None:
            from wairu.sessions.findings_source_guidance import DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES
            from wairu.sessions.turn_findings import (
                DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES, valid_findings_excerpt_bytes,
            )

            configured = protocol_section if isinstance(protocol_section, dict) else {}
            if engine == "darwin":
                from wairu.sessions.darwin_findings import nested_swarm_findings_enabled

                use_swarm_findings = (configured.get("headless_findings_from_swarm", False)
                                      if findings_from_swarm is None else findings_from_swarm)
                if type(use_swarm_findings) is not bool:
                    raise ValueError("headless_findings_from_swarm must be a boolean.")
                if use_swarm_findings and not (swarm and (swarm_require_reads or nested_swarm_findings_enabled(nested_scope))):
                    raise ValueError("Worker findings require --swarm and --swarm-require-reads or a checked nested Swarm grant.")
            findings_repair_limit = (configured.get("headless_findings_repairs", 1)
                                     if findings_repairs is None else findings_repairs)
            if type(findings_repair_limit) is not int or not 0 <= findings_repair_limit < 2**63:
                raise ValueError("headless_findings_repairs must be a nonnegative whole number")
            findings_repair_excerpt_bytes = configured.get(
                "headless_findings_repair_excerpt_bytes", DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES,
            )
            if not valid_findings_excerpt_bytes(findings_repair_excerpt_bytes):
                raise ValueError("headless_findings_repair_excerpt_bytes must be a bounded nonnegative byte count")
            if use_swarm_findings or required_findings.get("join_numbered_fragments", True):
                findings_synthesis_excerpt_bytes = configured.get(
                    "headless_findings_synthesis_excerpt_bytes", DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES,
                )
                if not valid_findings_excerpt_bytes(findings_synthesis_excerpt_bytes):
                    raise ValueError("headless_findings_synthesis_excerpt_bytes must be a bounded nonnegative byte count")
                if use_swarm_findings and not findings_synthesis_excerpt_bytes:
                    raise ValueError("Worker findings require a positive headless_findings_synthesis_excerpt_bytes.")
        keep_coding_journal_open = keep_coding_journal_open_from_config(protocol_section)
        stream_text = stream_text_from_config(protocol_section)
        offload_policy = offload_shell_feedback_from_config(protocol_section)
        offload_shell_feedback = record_turn and offload_policy
        offload_file_feedback = record_turn and resume_turn is None and offload_file_feedback_from_config(
            protocol_section, required_edits=bool(required_edit_paths),
        )
        tool_schema_budget = tool_schema_budget_from_config(
            protocol_section if resume_turn is None else {}, override=tool_schema_budget_override,
        )
        tool_schema_eager = eager_tools_from_config(protocol_section) if tool_schema_budget and resume_turn is None else None
        tool_search_exact_names = (
            exact_tool_search_from_config(protocol_section) if tool_schema_budget and resume_turn is None else False
        )
        max_tool_rounds = max_tool_rounds_from_config(round_settings, recorded=record_turn and resume_turn is None)
        if required_edit_paths and not max_tool_rounds:
            raise ValueError("--require-edit needs at least one tool round.")
        if required_edit_paths and require_check is not None and not reserve_check_round:
            reserve_check_round = reserve_final_check_after_edits(protocol_section, max_tool_rounds)
        if reserve_check_round and resume_turn is None:
            if spec_workflow_scope is not None and "required_check" in spec_workflow_scope:
                check_fields["verifier_only_run_command"] = True
                check_fields.update(local_verifier_fallback_fields(protocol_section, scoped=True))
            else:
                check_fields = reserved_check_fields(
                    protocol_section, max_tool_rounds, require_check, required_edit_paths=required_edit_paths or (),
                )
                if repair_plan is not None:
                    check_fields.update((key, repair_plan[key]) for key in (
                        "repair_verify_after_edit", "repair_edit_check_limit", "repair_reserve_correction",
                        "repair_correction_source_bytes", "repair_retry_correction_proposal",
                    ) if key in repair_plan)
            check_fields["reserved_check_guidance"] = True
        if check_tail_lines is not None and resume_turn is None:
            check_fields["required_check_tail_lines"] = check_tail_lines
        if check_timeout is not None and resume_turn is None:
            check_fields["required_check_timeout"] = check_timeout
        if record_turn and resume_turn is None and require_check is not None:
            settings = protocol_section if isinstance(protocol_section, dict) else {}
            check_fields.update(verifier_edit_observation_fields(settings))
        new_direct_turn = record_turn and resume_turn is None and budget is None
        output_limit = max_output_tokens_from_config(protocol_section) if new_direct_turn else None
        reasoning_tokens = reasoning_tokens_from_config(protocol_section, output_limit) if new_direct_turn else 0
        # Recorded direct streams stop being live once the model stops
        # sending progress chunks; one shared parser/default for headless
        # and interactive entry points.
        stream_idle_seconds = stream_idle_seconds_from_config(protocol_section)
        # [wairu.protocol] headless_retry_idle_once: snapshot the opt-in
        # automatic one-time idle resend into the recorded turn opening at
        # creation only; a resume reads the durable opening, never live config.
        # Managed routes keep their existing startup, first charge and HTTP 429
        # boundaries, so only a direct-eligible recorded new turn — no budget,
        # pool or swarm scope — persists the opt-in.
        headless_retry_idle_once = (
            headless_retry_idle_once_from_config(protocol_section)
            if record_turn and resume_turn is None
            and budget is None and pool is None and not swarm else False
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FATAL

    # F4 x F11: resolve the execution engine — CLI flag first, then
    # [wairu.darwin] engine, else lite.  The darwin section also carries the
    # single-turn budget and the skip_validation gate.
    if named_launch_route is not None:
        if engine not in (None, "lite"):
            print("Error: --route requires the Lite engine.", file=sys.stderr)
            return EXIT_FATAL
        engine = "lite"
    effective_engine = engine or ("lite" if resume_turn is not None else configured_engine)
    if headless_auto_repair is not None and effective_engine != "lite":
        print("Error: Automatic repair requires the Lite engine.", file=sys.stderr)
        return EXIT_FATAL
    if reserve_check_round and resume_turn is None and (effective_engine != "lite" or max_tool_rounds < 2):
        print("Error: --reserve-check-round requires Lite and at least two tool rounds.", file=sys.stderr)
        return EXIT_FATAL
    if key_from_dotenv is not None and (effective_engine not in ("lite", "darwin") or budget is not None or preview_context):
        print("Error: --key-from-dotenv requires a direct headless Lite or Darwin run, or a recorded Lite resume.", file=sys.stderr)
        return EXIT_FATAL
    darwin_limits = None
    if effective_engine in ("darwin", "auto"):
        from wairu.sessions.darwin_headless import DarwinHeadlessLimits

        try:
            darwin_limits = DarwinHeadlessLimits.from_config(darwin_section)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_FATAL
    if preview_context and effective_engine != "lite":
        print("Error: --preview-context requires --engine lite", file=sys.stderr)
        return EXIT_FATAL
    if tool_round_limit is not None and effective_engine != "lite":
        print("Error: --max-tool-rounds requires --engine lite.", file=sys.stderr)
        return EXIT_FATAL
    if tool_schema_budget_override is not None and effective_engine != "lite":
        print("Error: --tool-schema-budget requires --engine lite.", file=sys.stderr)
        return EXIT_FATAL
    asserted_effort: str | None = None
    asserts_effort = False
    if effort is not None:
        effort = effort.casefold()
        if effort not in ("default", *EFFORTS):
            print(f"Error: choose --effort from default, {', '.join(EFFORTS)}", file=sys.stderr)
            return EXIT_FATAL
        if resume_turn is None and pool is not None:
            print("Error: --effort requires a new direct route", file=sys.stderr)
            return EXIT_FATAL
        if resume_turn is not None:
            # A resume asserts the effort of the admitted exact route;
            # "default" normalizes to the stored None. No new route is chosen.
            asserts_effort = True
            asserted_effort = None if effort == "default" else effort
            effort = None
        elif budget is not None and effort == "default":
            effort = None
    explicit_instance = provider is not None and (provider_default_model or record_turn or effective_engine != "darwin")
    direct_route = resume_turn is None and (
        effort is not None
        or (budget is not None and pool is None and effective_engine == "lite")
        or (budget is None and (qualified or explicit_instance or key_from_dotenv is not None or reasoning_tokens > 0))
    )

    # F6: the memory plugin resolves its [wairu.memory] long_term gate from
    # this run's effective config (which honors --config), not from its own
    # user-config fallback.
    memory_section = wairu_config.get("memory", {}) if isinstance(wairu_config, dict) else {}
    recall_enabled = isinstance(memory_section, dict) and memory_section.get("long_term") is True
    from wairu.plugins.registry import workspace_plugin_config, apply_batch_reads_default

    plugin_config = workspace_plugin_config(
        wairu_config.get("plugins"),
        managed_execution=wairu_config.get("managed_execution") if record_turn or resume_turn is not None else None,
    )
    if "jobs" in plugin_config:
        plugin_config["jobs"]["_index_config_scope"] = "cli"
    if isinstance(memory_section, dict) and memory_section:
        plugin_config["memory"] = dict(memory_section)
    subagents_section = wairu_config.get("subagents")
    if isinstance(subagents_section, dict) and subagents_section:
        plugin_config["subagents"] = dict(subagents_section)
    # F12: honor [wairu.plugins.media] (enabled + max_bytes); default enabled.
    plugins_cfg = wairu_config.get("plugins", {}) if isinstance(wairu_config, dict) else {}
    media_section = plugins_cfg.get("media", {}) if isinstance(plugins_cfg, dict) else {}
    if isinstance(media_section, dict) and media_section:
        plugin_config["media"] = dict(media_section)

    # F3: [wairu.hooks] — headless tool execution honors the same pre/post
    # tool guard as the REPL and fly (None = hooks disabled, the default).
    # Unattended runs are exactly where a configured pre_tool veto matters
    # most, so dropping it here would silently bypass the user's guard.
    hook_runner: Optional[Any] = None
    try:
        from wairu.sessions.hooks import build_hook_runner

        hooks_section = wairu_config.get("hooks", {}) if isinstance(wairu_config, dict) else {}
        hook_runner = build_hook_runner(hooks_section, provider_config=early_config)
    except Exception as e:
        logger.warning("Hook config skipped: %s", e)
        hook_runner = None

    # SF-1: [wairu.moderation] guard (None = disabled, the default).  Unlike
    # the best-effort hooks above, an enabled-but-unbuildable gateway is NOT
    # swallowed — an unattended run must not silently proceed unmoderated when
    # moderation was requested.  It fails the run with a clear message instead.
    try:
        from wairu.sessions.moderation import build_moderation_guard

        moderation_section = (
            wairu_config.get("moderation", {}) if isinstance(wairu_config, dict) else {}
        )
        moderation_guard = build_moderation_guard(moderation_section)
    except Exception as e:
        print(f"Error: moderation enabled but unavailable: {e}", file=sys.stderr)
        return EXIT_FATAL

    # W0: [wairu.grimoire] section for the shared control plane built inside
    # the turn (fail-loud: a broken user overlay aborts the run with a clear
    # startup error instead of silently degrading to hardcoded prompts).
    grimoire_section = wairu_config.get("grimoire", {}) if isinstance(wairu_config, dict) else {}
    if not isinstance(grimoire_section, dict):
        grimoire_section = {}

    # W4: resolve the configured [wairu.persona] default so headless enforces
    # its tool allowlist too (the other surfaces already did).  Best-effort:
    # a bad name warns and leaves no restriction, matching fly/REPL.
    persona_tool_allow = _resolve_persona_tool_allow(early_config)

    recorded_darwin = darwin_recording is not None or (record_turn and effective_engine == "darwin")
    journaled = (record_turn or resume_turn is not None) and not recorded_darwin
    if (swarm_route is not None or swarm_budget is not None) and (not recorded_darwin or not swarm or resume_turn is not None):
        print("Error: Use --swarm-route and --swarm-budget on a new recorded Darwin prompt with --swarm.", file=sys.stderr)
        return EXIT_FATAL
    if nested_scope and ((recorded_darwin and swarm_budget is None) or (not recorded_darwin and budget is None)):
        flag = "--swarm-budget" if recorded_darwin else "--budget"
        print(f"Error: Nested Swarm reviewers require {flag} for guarded worker requests.", file=sys.stderr)
        return EXIT_FATAL
    if swarm:
        from wairu.sessions.deferred_tools import worker_tool_schema_from_config
        from wairu.sessions.swarm_compaction import worker_compaction_policy
        from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT, swarm_batch_limit

        # Lite shares these options with its workers. Darwin binds the
        # separate reviewer route and budget when it opens the recording.
        worker_budget = None if recorded_darwin else budget
        worker_pool = None if recorded_darwin else pool
        worker_route = f"pool:{worker_pool}" if worker_pool else None
        try:
            if worker_budget and not worker_pool:
                if effective_provider and not effective_model:
                    effective_model = early_config.get("providers", {}).get(effective_provider, {}).get("default_model")
                if not effective_provider or not effective_model:
                    raise ValueError("Choose --model INSTANCE:MODEL or --pool for a budgeted swarm.")
                worker_route = worker_grant(effective_provider, effective_model, None)
            compaction = worker_compaction_policy(wairu_config.get("swarm_compaction", {}))
            subagents = wairu_config.get("subagents", {})
            worker_tool_schema = worker_tool_schema_from_config(subagents)
            configured_batches = subagents.get(SWARM_BATCH_LIMIT, 0) if isinstance(subagents, dict) else 0
            max_batches_per_turn = swarm_batch_limit(
                configured_batches if swarm_max_batches is None else swarm_max_batches,
            )
            from wairu.sessions.swarm_required_paths import worktree_required_path_options

            swarm_scope = headless_swarm_scope(worker_budget, worker_route, compaction=compaction,
                                               worker_tool_schema=worker_tool_schema, worktrees=swarm_worktrees,
                                               required_edits=swarm_required_edits,
                                               required_worktree_paths=worktree_required_path_options(swarm_required_edit_paths or ()),
                                               review_readers=reader_grant,
                                               require_reads=swarm_require_reads,
                                               max_batches_per_turn=max_batches_per_turn,
                                               nested=None if recorded_darwin else nested_scope)
            validate_headless_swarm_scope(swarm_scope, worker_budget, worker_pool)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_FATAL
    program_opt_in = (
        journaled and isinstance(protocol_section, dict) and protocol_section.get("program_tools") is True
        and permission_mode != "deny-all"
    )
    if journaled and effective_engine != "lite":
        print("Error: recorded coding turns require the lite engine", file=sys.stderr)
        return EXIT_FATAL
    if response_schema_path is not None and effective_engine not in {"lite", "darwin"}:
        print("Error: --response-schema requires the lite or darwin engine", file=sys.stderr)
        return EXIT_FATAL
    if trace_context and trace_file is None:
        print("Error: --trace-context requires --trace-file.", file=sys.stderr)
        return EXIT_FATAL
    if trace_http and trace_file is None:
        print("Error: --trace-http requires --trace-file.", file=sys.stderr)
        return EXIT_FATAL
    if trace_http_bodies is not None and trace_file is None:
        print("Error: --trace-http-bodies requires --trace-file.", file=sys.stderr)
        return EXIT_FATAL
    capture_workers = trace_workers or trace_worker_http_bodies is not None
    if capture_workers and (trace_file is None or (not swarm and resume_turn is None)):
        print("Error: headless worker tracing requires --trace-file and a recorded swarm.", file=sys.stderr)
        return EXIT_FATAL
    if trace_council and (trace_file is None or (council_preset is None and resume_turn is None)):
        print("Error: --trace-council requires --trace-file and a recorded private Council grant.", file=sys.stderr)
        return EXIT_FATAL
    try:
        response_schema = ResponseSchema.read(response_schema_path) if response_schema_path is not None else None
        native_response_repair = (protocol_section.get("headless_native_response_repair", False)
                                  if response_schema is not None and isinstance(protocol_section, dict) else False)
        if type(native_response_repair) is not bool:
            raise ValueError("wairu.protocol.headless_native_response_repair must be a boolean")
        stall_synthesis = "local"
        if record_turn and isinstance(protocol_section, dict):
            stall_synthesis = protocol_section.get("headless_stall_synthesis", "local")
        if record_turn and stall_synthesis not in ("local", "model"):
            raise ValueError("wairu.protocol.headless_stall_synthesis must be local or model")
        local_stall = HEADLESS_LOCAL_STALL_POLICY if record_turn and response_schema is None and stall_synthesis == "local" else None
        workspace_instructions = None
        if resume_turn is None:
            from wairu.workspace_instructions import (
                capture_workspace_instructions,
                scoped_instructions_enabled,
            )

            if scoped_instructions_enabled(wairu_config.get("project", {}), default=scoped_instructions_default):
                workspace_instructions = capture_workspace_instructions(Path.cwd())
        if pin_task:
            from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

            guidance = (workspace_instructions or {}).get("text")
            available = MAX_GUIDANCE_BYTES - (len(guidance.encode()) + 2 if guidance else 0)
            if len(resolved_prompt.encode()) > available and (repair_plan or {}).get("headless_repair_saved_reads"):
                from wairu.sessions.headless_repair import omit_saved_repair_reads

                repair_plan = omit_saved_repair_reads(repair_plan)
                resolved_prompt = repair_plan["prompt"]
            if len(resolved_prompt.encode()) > available:
                raise ValueError("The task and opening project guidance exceed the native request guidance limit")
        headless_context = None
        headless_compaction = None
        recent_source_retirement = False
        source_history = {}
        direct_input_window = False
        settings = wairu_config.get("compaction")
        if record_turn:
            from wairu.sessions.headless_compaction import headless_compaction_policy, repair_compaction_settings
            from wairu.sessions.swarm_source_retirement import (
                recent_source_retirement_enabled,
                source_history_options,
            )

            if repair_plan is not None:
                settings = repair_compaction_settings(settings)
            headless_compaction = headless_compaction_policy(settings)
            recent_source_retirement = (
                resume_turn is None and effective_engine == "lite" and recent_source_retirement_enabled(settings)
            )
            if resume_turn is None and effective_engine == "lite":
                source_history = source_history_options(settings, recent_source_retirement, headless_compaction)
            if ((headless_compaction or {}).get("native_tokenizer") and resume_turn is None
                    and effective_engine == "lite" and budget is None and pool is None):
                direct_route = True
        compact_tool_annotations = (
            record_turn and direct_route and effective_engine == "lite" and budget is None and pool is None
            and compact_tool_annotations_from_config(protocol_section)
        )
        preserve_responses_tool_cache = (protocol_section or {}).get("preserve_responses_tool_cache", True)
        if type(preserve_responses_tool_cache) is not bool:
            raise ValueError("wairu.protocol.preserve_responses_tool_cache must be a boolean")
        if record_turn and resume_turn is None and effective_engine == "lite" and require_check:
            from wairu.sessions.python_failure_sites import python_verifier_site_fields
            from wairu.sessions.pytest_output import pytest_verifier_case_fields

            check_fields.update(verifier_supervision_fields(protocol_section or {}))
            check_fields.update(python_verifier_site_fields(protocol_section or {}))
            check_fields.update(pytest_verifier_case_fields(protocol_section or {}))
        if (record_turn and isinstance(settings, dict)
                and (settings.get("reactive") or "max_context_retries" in settings)):
            from wairu.sessions.automatic_compaction import compaction_policy

            headless_context = compaction_policy(settings)
        if record_turn and effective_engine == "lite" and pool is None:
            from wairu.sessions.context_retry_evidence import direct_input_window_from_config

            direct_input_window = direct_input_window_from_config(protocol_section or {}, reactive=bool(headless_context))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FATAL
    if recorded_darwin:
        from wairu.cli.commands.print_darwin_recorded import run_recorded_darwin
        from wairu.sessions.darwin_pause import headless_pause_policy
        from wairu.sessions.darwin_questions import DEFAULT_QUESTION_POLL_SECONDS, question_context_bytes, validate_question_policy

        if council_preset is not None and council_budget is None:
            print("Error: Headless Darwin private Council requires its own --council-budget.", file=sys.stderr)
            return EXIT_FATAL
        if any((route, preview_context, spec_workflow_scope,
                pin_task, allow_steering, review_tools,
                retry_read_timeout, reserve_check_round)):
            print("Error: These Lite turn options are unavailable for recorded Darwin turns.", file=sys.stderr)
            return EXIT_FATAL
        if resume_turn is not None:
            darwin_verifier = {key: value for key, value in (
                ("command", require_check), ("timeout", check_timeout), ("output_tail_lines", check_tail_lines),
            ) if value is not None}
        authority_fields = {
            "plugins": plugin_config, "hooks": hooks_section, "moderation": moderation_section,
            "persona": persona_tool_allow, "grimoire": grimoire_section,
        }
        policy_tools = sorted(parse_allowed_tools(allowed_tools)) if allowed_tools is not None else None
        try:
            if required_findings is not None and resume_turn is None:
                from wairu.sessions.darwin_findings import bind_nested_swarm_findings

                darwin_findings = bind_nested_swarm_findings({
                    "manifest": required_findings, "repairs": findings_repair_limit,
                    "excerpt_bytes": findings_repair_excerpt_bytes,
                    "synthesis_bytes": findings_synthesis_excerpt_bytes or 0,
                    **({"from_swarm": True, "include_partial_batches": True} if use_swarm_findings else {}),
                }, nested_scope, protocol_section, fenced_prose_setting="headless_nested_findings_allow_fenced_prose")
                if darwin_findings.get("from_nested_swarm") and headless_tool_scope == ["agent_swarm"]:
                    synthesize = protocol_section.get("headless_findings_synthesize_when_covered", True)
                    if type(synthesize) is not bool:
                        raise ValueError("headless_findings_synthesize_when_covered must be a boolean.")
                    darwin_findings["swarm_only"] = True
                    if synthesize:
                        darwin_findings["synthesize_when_covered"] = True
                    if nested_scope.get("nested_read_targets"):
                        target_gaps = protocol_section.get("headless_findings_target_missing", True)
                        if type(target_gaps) is not bool:
                            raise ValueError("headless_findings_target_missing must be a boolean.")
                        if target_gaps:
                            darwin_findings["target_nested_gaps"] = True
            pause_policy = headless_pause_policy(darwin_section) if resume_turn is None else None
            question_policy = validate_question_policy({
                "version": 1, "shared": darwin_section.get("headless_share_questions", True),
                "poll_seconds": darwin_section.get("headless_question_poll_seconds", DEFAULT_QUESTION_POLL_SECONDS),
                "context_bytes": question_context_bytes(darwin_section),
            }) if allow_questions else None
            verifier_supervision = (
                {**verifier_supervision_fields(protocol_section or {}),
                 **(verifier_edit_observation_fields(protocol_section or {}) if darwin_edit_paths is None else {})}
                if darwin_verifier and resume_turn is None else {}
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_FATAL
        return run_recorded_darwin(
            darwin_recording, output_format=output_format, stream=stream, trace_file=trace_file,
            trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
            policy=(permission_mode, policy_tools), authority_fields=authority_fields, route_hint=(provider, model),
            swarm_reader_assertion=reader_grant,
            findings_assertion=required_findings,
            findings_repair_assertion=findings_repairs,
            verifier_supervision=verifier_supervision,
            verify_after_edits=darwin_edit_paths,
            question_policy=question_policy,
            pause_policy=pause_policy,
            retry_provider_at=retry_provider_at, keep_journal_open=keep_coding_journal_open,
            provider_config=early_config,
            options={
                "prompt": resolved_prompt, "provider": effective_provider, "model": effective_model, "config": config,
                "approval_callback": approval_callback, "hooks": hook_runner, "moderation": moderation_guard,
                "persona_tool_allow": persona_tool_allow, "plugin_config": plugin_config, "grimoire_config": grimoire_section,
                "tool_scope": headless_tool_scope,
                "attachments": attachments, "direct_route": True, "effort": effort, "permission_mode": permission_mode,
                "darwin_config": darwin_section, "darwin_limits": darwin_limits, "darwin_verifier": darwin_verifier,
                "request_guidance": (workspace_instructions or {}).get("text"), "key_from_dotenv": key_from_dotenv,
                "response_schema": response_schema, "native_response_repair": native_response_repair,
                "darwin_swarm_scope": swarm_scope, "swarm_retry": swarm_recovery,
                "darwin_nested_swarm_scope": nested_scope,
                "swarm_darwin_config": swarm_darwin_config,
                "swarm_roles": swarm_roles,
                "darwin_swarm_route": swarm_route, "darwin_swarm_budget": swarm_budget,
                "darwin_parent_budget": budget,
                "darwin_parent_pool": pool,
                **({"darwin_findings": darwin_findings} if darwin_findings is not None else {}),
                "council_preset": council_preset, "council_budget": council_budget,
                "council_settings": wairu_config.get("council", {}),
                "coordination_settings": wairu_config.get("coordination", {}),
            },
            worker_trace=(trace_context, trace_http, trace_worker_http_bodies) if capture_workers else None,
            council_trace=(trace_context, trace_http or trace_http_bodies is not None) if trace_council else None,
        )
    direct_route |= response_schema is not None and effective_engine == "darwin"
    recorder = None
    receipts = None
    saved_route = named_launch_route
    direct_opening = None
    deferred_opening = None
    exit_code = EXIT_FATAL
    run_engine = _resolve_headless_engine(effective_engine, resolved_prompt)
    approval_catalog = HEADLESS_APPROVAL_CATALOG_VERSION if (
        run_engine == "lite" and not review_tools and (not journaled or CODING_RECEIPT_VERSION > 1)
    ) else None
    try:
        receipts = (
            CodingReceipts(
                default_journal(), str(Path.cwd().resolve()), resume_turn,
                **({"on_receipt": stream.receipt} if stream else {}),
            )
            if journaled and not preview_context
            else None
        )
        draft_context = None
        if trace_draft:
            from wairu.sessions.trace_draft import DraftContext

            draft_context = DraftContext.start((receipts.workspace, "", receipts.id), "", resolved_prompt)
        if trace_file:
            recorder = TraceRecorder(
                trace_file, turn_id=receipts.id if receipts else None, provider_attempts=True,
                trace_context=trace_context or trace_draft, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
                agent_turn=run_engine == "darwin",
                darwin_timeline=run_engine == "darwin",
                **({"draft_context": draft_context} if draft_context is not None else {}),
            )
        with receipts.coordinate(keep_wal=keep_coding_journal_open) if receipts else nullcontext():
            if receipts and resume_turn is not None:
                receipts.load()
                spec_workflow_scope = receipts.opened.get("spec_workflow_scope")
                if receipts.interactive:
                    raise ValueError("Resume an interactive turn with wairu run --resume-turn ID")
                if trace_council and not receipts.opened.get("private_council_scope"):
                    raise ValueError("--trace-council requires a recorded private Council grant")
                pinned_tool_scope = receipts.opened.get("headless_tool_scope")
                if headless_tool_scope is not None and headless_tool_scope != pinned_tool_scope:
                    raise UnsettledTurn("contract_changed", "Resume with the originally recorded --tool-scope")
                headless_tool_scope = pinned_tool_scope
                if reader_grant is not None and reader_grant != (receipts.opened.get("swarm_scope") or {}).get("review_readers"):
                    raise UnsettledTurn("contract_changed", "Resume with the originally recorded --swarm-readers")
                pinned_findings = receipts.opened.get("required_findings")
                if required_findings is not None and contract_digest(required_findings) != contract_digest(pinned_findings):
                    raise UnsettledTurn("contract_changed", "Resume with the originally recorded findings manifest")
                required_findings = pinned_findings
                findings_repair_limit = receipts.opened.get("findings_repair_limit")
                findings_repair_excerpt_bytes = receipts.opened.get("findings_repair_excerpt_bytes")
                if findings_repairs is not None and (pinned_findings is None or findings_repairs != (findings_repair_limit or 0)):
                    raise UnsettledTurn("contract_changed", "Resume with the originally recorded findings repair limit")
                headless_cancellation = receipts.cancellation_enabled
                headless_pause = receipts.opened.get("headless_pause") is True
                if review_tools and receipts.opened.get("headless_review") is not True:
                    raise UnsettledTurn("contract_changed", "Resume with the recorded review settings")
                review_tools = receipts.opened.get("headless_review") is True
                review_only_names = parse_allowed_tools(receipts.opened.get("headless_review_only") or ())
                if review_only_names and not review_tools:
                    raise ValueError("Recorded review scope requires the recorded review profile")
                if review_only is not None and parse_allowed_tools(review_only) != review_only_names:
                    raise UnsettledTurn("contract_changed", "Resume with the originally recorded --review-only scope")
                approval_catalog = receipts.opened.get("headless_approval_catalog")
                allow_questions = receipts.opened.get("headless_questions") is True
                cancellation = pending_cancellation(receipts) if headless_cancellation else None
                if receipts.cancelled or cancellation:
                    if stream:
                        stream.replay(receipts)
                        stream.replayed = bool(receipts.cancelled)
                    exit_code = asyncio.run(_finish_headless_cancel(receipts, cancellation, recorder, stream, output_format))
                    return exit_code
                pause = pending_pause(receipts) if headless_pause and receipts.paused is None else None
                if pause and pause["state"] == "queued":
                    if stream:
                        stream.replay(receipts)
                    exit_code = asyncio.run(_finish_headless_pause(receipts, recorder, stream, output_format))
                    return exit_code
                swarm_scope = receipts.opened.get("swarm_scope")
                pin_task = receipts.opened.get("pin_task") is True
                allow_steering = receipts.opened.get("headless_steering") is True
                offload_shell_feedback = receipts.opened.get("offload_shell_feedback")
                offload_file_feedback = receipts.opened.get("offload_file_feedback")
                recent_source_retirement = receipts.opened.get("retire_recent_sources") is True
                source_fields = ("whole_file_source_history", "search_source_history", "staged_search_source_history",
                                 "recent_live_source_limits", "live_rolling_source_history", "live_search_source_history",
                                 "live_grep_source_history")
                source_history = {field: receipts.opened[field] for field in source_fields if field in receipts.opened}
                if capture_workers and not swarm_scope:
                    raise ValueError("Headless worker tracing requires a recorded swarm")
                if (swarm_scope and swarm_scope["budget_id"] and not receipts.pool_name
                        and provider_default_model and not effective_model):
                    from wairu.sessions.swarm_routes import split_worker_route

                    worker_provider, worker_model, _ = split_worker_route(swarm_scope["routes"][0])
                    if worker_provider == effective_provider:
                        effective_model = worker_model
                if swarm_recovery and not any(
                    effect["batch"] == swarm_recovery[0] for effect in coding_swarm_effects(receipts, pending=True)
                ):
                    raise ValueError("Choose a batch pending in this recorded headless turn")
                if require_check is not None and require_check != receipts.opened.get("required_check"):
                    raise UnsettledTurn("contract_changed", "Resume with the originally recorded required check")
                if reserve_check_round and not receipts.check_round_reserved:
                    raise UnsettledTurn("contract_changed", "Resume with the recorded reserve-check-round setting")
                if check_tail_lines is not None and check_tail_lines != receipts.opened.get("required_check_tail_lines"):
                    raise UnsettledTurn("contract_changed", "Resume with the recorded check tail lines")
                if check_timeout is not None and check_timeout != receipts.opened.get("required_check_timeout"):
                    raise UnsettledTurn("contract_changed", "Resume with the recorded check timeout")
                require_check = receipts.opened.get("required_check")
                reserve_check_round = receipts.check_round_reserved
                check_fields = {key: receipts.opened[key] for key in RESERVED_CHECK_FIELDS if key in receipts.opened}
                if tool_round_limit is not None and tool_round_limit != receipts.opened.get(
                    "max_tool_rounds", DEFAULT_TOOL_ROUNDS,
                ):
                    print("Error: Resume with the recorded tool round limit.", file=sys.stderr)
                    return EXIT_FATAL
                tool_schema_budget = receipts.opened.get("tool_schema_budget", 0)
                if tool_schema_budget_override is not None and tool_schema_budget_override != tool_schema_budget:
                    print("Error: Resume with the recorded tool schema budget.", file=sys.stderr)
                    return EXIT_FATAL
                legacy_budget_route = None
                if "headless_route" in receipts.opened:
                    saved_route = read_route_record(receipts.opened["headless_route"])
                    selected = saved_route.choice
                    if provider not in (None, selected.provider) or model not in (None, selected.model):
                        raise UnsettledTurn("contract_changed", "Resume with the recorded provider and model")
                    direct_route = True
                    effective_provider, effective_model = selected.provider, selected.model
                elif receipts.headless_pool_scope:
                    if provider is not None or model is not None:
                        raise UnsettledTurn("contract_changed", "Resume with the recorded pool and its member routes")
                elif legacy_budget_route := receipts.headless_budget_route:
                    if provider not in (None, legacy_budget_route.instance) or model not in (None, legacy_budget_route.model):
                        raise UnsettledTurn("contract_changed", "Resume with the recorded provider and model")
                if asserts_effort and (
                    saved_route is None or saved_route.choice.effort != asserted_effort
                ):
                    raise UnsettledTurn("contract_changed", "Resume with the recorded reasoning effort")
                if response_schema is not None and (
                    not receipts.response_schema or response_schema.digest != receipts.response_schema.digest
                ):
                    raise UnsettledTurn("contract_changed", "Resume with the recorded response schema")
                response_schema = receipts.response_schema
                if stream:
                    stream.replay(receipts)
                if receipts.closed is not None:
                    if recorder:
                        recorder.receipt("turn.replayed", receipts.tail)
                    if stream:
                        stream.replayed = True
                    exit_code = _emit_headless(receipts.closed, output_format, stream, receipts=receipts, config=config,
                                               empty_catalog_rejection=_empty_catalog_rejection(receipts))
                    return exit_code
                if key_from_dotenv is not None and ("headless_route" not in receipts.opened or receipts.budget_id):
                    raise ValueError("--key-from-dotenv requires a recorded direct provider route to resume.")
                if instructions := receipts.opened.get("workspace_instructions"):
                    from wairu.workspace_instructions import instruction_scope

                    root, chain = instruction_scope(Path.cwd())
                    if (str(root), chain[-1].relative_to(root).as_posix()) != (instructions["root"], instructions["scope"]):
                        raise UnsettledTurn("instruction_scope_changed", "The admitted workspace instruction scope changed")
                if receipts.local_stall_at is not None and not receipts.paused:
                    from wairu.sessions.turn_steering import SteeringAdvanced

                    close_stall = partial(_finish_headless_stall, receipts, output_format, stream)
                    try:
                        exit_code = asyncio.run(_run_cancellable_headless(
                            receipts, close_stall, recorder, stream, output_format,
                        ) if headless_cancellation else close_stall())
                    except SteeringAdvanced:
                        pass  # A queued correction uses the ordinary recorded continuation.
                    else:
                        return exit_code
                if policy := receipts.opened.get("headless_approval_policy"):
                    mode_changed = requested_permission_mode is not None and permission_mode != policy["permission_mode"]
                    tools_changed = allowed_tools is not None and sorted(parse_allowed_tools(allowed_tools)) != policy["allowed_tools"]
                    if mode_changed or tools_changed:
                        raise UnsettledTurn("contract_changed", "Resume with the recorded headless approval policy")
                    permission_mode = policy["permission_mode"]
                    allowed_tools = policy["allowed_tools"]
                if policy or review_only_names:
                    approval_callback = build_approval_callback(permission_mode, allowed_tools, review_only_names)
            if headless_tool_scope is not None:
                effective_tool_allow = [name for name in headless_tool_scope
                                        if persona_tool_allow is None or name in persona_tool_allow]
                if not effective_tool_allow:
                    raise ValueError("No tools in --tool-scope are allowed by the configured persona")
                saved_check = receipts.opened.get("required_check") if receipts and receipts.opened else None
                if (require_check or saved_check) and "run_command" not in effective_tool_allow:
                    raise ValueError("A required check needs run_command in the effective tool scope")
                if required_edit_paths and not set(effective_tool_allow).intersection(NATIVE_EDIT_TOOLS):
                    raise ValueError("A required edit needs a native edit tool in the effective tool scope")
            # Old recorded print turns opened with the builtin catalog only.
            # Resolve configured sources for fresh turns and for their own resumes.
            mcp_sources = []
            if effective_engine != "darwin" and (resume_turn is None or receipts.opened.get("headless_mcp")):
                mcp_sources = build_mcp_sources(load_mcp_config(config))
            if receipts:
                if swarm_scope and hook_runner and (hook_runner.has_pre_tool or hook_runner.has_post_tool):
                    raise ValueError("Recorded headless swarms require a profile without pre-tool or post-tool hooks")
                if council_preset is not None and hook_runner and (hook_runner.has_pre_tool or hook_runner.has_post_tool):
                    raise ValueError("Recorded private Councils require a profile without pre-tool or post-tool hooks")
                if resume_turn is not None:
                    local_stall = receipts.opened.get("headless_local_stall")
                    tool_limits = {key: receipts.opened[key]
                                   for key in ("max_tool_rounds", "tool_limit_synthesis", "max_output_tokens",
                                               "response_token_reserve", "reasoning_tokens")
                                   if key in receipts.opened}
                    prompt_profile = receipts.opened.get("headless_prompt_version")
                    headless_compaction = receipts.opened.get("headless_compaction")
                    compact_tool_annotations = receipts.opened.get("compact_tool_annotations") is True
                else:
                    tool_limits = {"max_tool_rounds": max_tool_rounds} if max_tool_rounds != DEFAULT_TOOL_ROUNDS else {}
                    if output_limit is not None:
                        tool_limits["max_output_tokens"] = output_limit
                    if reasoning_tokens:
                        tool_limits["reasoning_tokens"] = reasoning_tokens
                    if CODING_RECEIPT_VERSION > 1:
                        tool_limits["tool_limit_synthesis"] = TOOL_LIMIT_SYNTHESIS_POLICY
                    prompt_profile = None
                    if CODING_RECEIPT_VERSION > 1:
                        prompt_profile = HEADLESS_TASK_RECALL_PROMPT_VERSION if recall_enabled else HEADLESS_TASK_PROMPT_VERSION
                        if headless_compaction:
                            prompt_profile = HEADLESS_COMPACT_RECALL_PROMPT_VERSION if recall_enabled else HEADLESS_COMPACT_PROMPT_VERSION
                pinned_pool = pool if resume_turn is None else None
                if receipts.headless_pool_scope:
                    pinned_pool = receipts.pool_name
                binding_plugins = plugin_config
                if swarm_scope and swarm_scope.get("worker_tool_schema"):
                    from wairu.sessions.deferred_tools import without_worker_tool_schema_settings

                    binding_plugins = without_worker_tool_schema_settings(plugin_config)
                repair_source = (repair_plan["source"] if repair_plan is not None
                                 else receipts.opened.get("headless_repair_source"))
                repair_series = (repair_plan if repair_plan is not None else receipts.opened).get("headless_repair_series")
                auto_repair_pin = headless_auto_repair if resume_turn is None else receipts.opened.get("headless_auto_repair")
                repair_progress = (repair_plan if repair_plan is not None
                                   else receipts.opened).get("headless_repair_progress")
                repair_destination = (repair_plan if repair_plan is not None
                                      else receipts.opened).get("headless_repair_destination")
                repair_focus = (repair_plan if repair_plan is not None else receipts.opened).get("headless_repair_focus")
                repair_compiler_sources = (repair_plan if repair_plan is not None else receipts.opened).get(
                    "headless_repair_compiler_sources",
                )
                repair_python_sources = (repair_plan if repair_plan is not None else receipts.opened).get(
                    "headless_repair_python_sources",
                )
                repair_saved_reads = (repair_plan if repair_plan is not None else receipts.opened).get(
                    "headless_repair_saved_reads",
                )
                repair_guidance = (repair_plan if repair_plan is not None else receipts.opened).get("headless_repair_guidance")
                repair_additional_edits = (repair_plan if repair_plan is not None else receipts.opened).get(
                    "headless_repair_additional_edits",
                )
                repair_revisioned_reads = (repair_plan if repair_plan is not None else receipts.opened).get(
                    "repair_revisioned_reads", False,
                )
                revisioned_reads = {}
                if resume_turn is not None:
                    if receipts.opened.get("revisioned_file_reads") is True:
                        revisioned_reads = {"revisioned_file_reads": True}
                elif (run_engine == "lite" and repair_plan is None and spec_workflow_scope is None
                      and max_tool_rounds and (headless_tool_scope is None or "read_file" in effective_tool_allow)):
                    revisioned_reads = revisioned_file_read_fields(protocol_section, named_edits=bool(required_edit_paths))
                binding_fields = {
                    "provider": None if pinned_pool else effective_provider,
                    "model": None if pinned_pool else effective_model,
                    **({"headless_pool_scope": True, "pool_name": pinned_pool} if pinned_pool else {}),
                    "tool_role": tool_role,
                    "hooks": wairu_config.get("hooks"),
                    "moderation": wairu_config.get("moderation"),
                    "plugins": binding_plugins,
                    "grimoire": grimoire_section,
                    "allowed_tools": sorted(parse_allowed_tools(allowed_tools)),
                    "permission_mode": permission_mode,
                    "persona_allow": persona_tool_allow,
                    **({"headless_tool_scope": headless_tool_scope} if headless_tool_scope is not None else {}),
                    **({"headless_repair_source": repair_source} if repair_source else {}),
                    **({"headless_repair_series": repair_series} if repair_series is not None else {}),
                    **({"headless_auto_repair": auto_repair_pin} if auto_repair_pin is not None else {}),
                    **({"headless_repair_progress": repair_progress} if repair_progress else {}),
                    **({"headless_repair_destination": repair_destination} if repair_destination else {}),
                    **({"headless_repair_focus": repair_focus} if repair_focus else {}),
                    **({"headless_repair_compiler_sources": repair_compiler_sources} if repair_compiler_sources else {}),
                    **({"headless_repair_python_sources": repair_python_sources} if repair_python_sources else {}),
                    **({"headless_repair_saved_reads": repair_saved_reads} if repair_saved_reads else {}),
                    **({"headless_repair_guidance": repair_guidance} if repair_guidance else {}),
                    **({"headless_repair_additional_edits": repair_additional_edits} if repair_additional_edits else {}),
                    **({"repair_revisioned_reads": True} if repair_revisioned_reads else {}),
                    **revisioned_reads,
                    **({"spec_workflow_scope": spec_workflow_scope} if spec_workflow_scope is not None else {}),
                    **({"headless_prompt_version": prompt_profile} if prompt_profile is not None else {}),
                    **({"headless_compaction": headless_compaction} if headless_compaction else {}),
                    **({"retire_recent_sources": True} if recent_source_retirement else {}),
                    **source_history,
                    **({"compact_tool_annotations": True} if compact_tool_annotations else {}),
                    **({"headless_local_stall": local_stall} if local_stall is not None else {}),
                    **({"required_check": require_check} if require_check is not None else {}),
                    **({"required_findings": required_findings} if required_findings is not None else {}),
                    **({"findings_repair_limit": findings_repair_limit} if findings_repair_limit is not None else {}),
                    **({"findings_repair_excerpt_bytes": findings_repair_excerpt_bytes}
                       if findings_repair_excerpt_bytes is not None else {}),
                    **({"reserve_check_round": True} if reserve_check_round else {}),
                    **check_fields,
                    **tool_limits,
                    **({"mcp_sources": [source.server.binding_record() for source in mcp_sources]} if mcp_sources else {}),
                    **({"headless_route": asdict(saved_route)} if saved_route else {}),
                    **({"llmcore_bootstrap": receipts.opened["llmcore_bootstrap"]}
                       if "llmcore_bootstrap" in receipts.opened else {}),
                    **({"swarm_scope": swarm_scope} if swarm_scope is not None else {}),
                    **({"pin_task": True} if pin_task else {}),
                    **({"headless_steering": True} if allow_steering else {}),
                    **({"headless_cancellation": True} if headless_cancellation else {}),
                    **({"headless_pause": True} if headless_pause else {}),
                    **({"headless_review": True} if review_tools else {}),
                    **({"headless_review_only": sorted(review_only_names)} if review_only_names else {}),
                    **({"headless_approval_catalog": approval_catalog} if approval_catalog is not None else {}),
                    **({"headless_questions": True} if allow_questions else {}),
                    **({"offload_shell_feedback": offload_shell_feedback} if offload_shell_feedback else {}),
                    **({"offload_file_feedback": offload_file_feedback} if offload_file_feedback else {}),
                }
                binding = contract_digest(binding_fields)
                if resume_turn is not None:
                    if binding != receipts.opened["binding"] and legacy_budget_route is not None:
                        # Earlier managed and reactive turns recorded the serving
                        # route separately. Adopt it only if the opening digest agrees.
                        original = {**binding_fields, "provider": legacy_budget_route.instance,
                                    "model": legacy_budget_route.model}
                        if (legacy_binding := contract_digest(original)) == receipts.opened["binding"]:
                            binding = legacy_binding
                            effective_provider, effective_model = original["provider"], original["model"]
                    if binding != receipts.opened["binding"] and provider_default_model and saved_route is None:
                        # Older turns may have admitted the profile model with --provider alone.
                        legacy_binding = contract_digest({**binding_fields, "model": configured_model})
                        if legacy_binding == receipts.opened["binding"]:
                            binding, effective_model = legacy_binding, configured_model
                    if receipts.opened["binding"] != binding:
                        raise UnsettledTurn(
                            "contract_changed",
                            "Resume with the original configuration, route and approval policy",
                        )
                    if retry_provider_at is not None and retry_read_timeout is None:
                        try:
                            asyncio.run(receipts.authorize_coordinated_provider_retry(retry_provider_at))
                        except ValueError as exc:
                            state = "provider_retry_refused"
                            if stream:
                                stream.state = state
                            if output_format == "json":
                                print(json.dumps({"turn_id": receipts.id, "state": state, "detail": str(exc)}))
                            else:
                                print(f"Error: {exc}", file=sys.stderr)
                            return EXIT_FATAL
                    if retry_read_timeout is None:
                        receipts.check_pending(allow_saved_completion=True)
                    resolved_prompt = receipts.opened["prompt"]
                    attachments = receipts.opened["attachments"]
                else:
                    from wairu.sessions.numbered_read_guidance import numbered_read_guidance_options
                    from wairu.sessions.provider_replay import buffered_retry_opening
                    from wairu.sessions.stored_response import stored_response_opening

                    pool_cap = configured_pool_input_limit(protocol_section or {}) if pool is not None else 0
                    version = CODING_RECEIPT_VERSION
                    if pool is not None:
                        version = POOLED_CODING_RECEIPT_VERSION
                    elif budget is not None:
                        version = BUDGETED_CODING_RECEIPT_VERSION
                    if response_schema:
                        version = STRUCTURED_CODING_VERSIONS[version]
                    profile_version = version
                    if program_opt_in:
                        version = HEADLESS_PROGRAM_TURN_VERSION
                    context_fields = {}
                    if headless_context:
                        context_fields = {
                            "headless_context_profile_version": version,
                            "headless_context_keep_recent": headless_context["keep_recent"],
                            **({"direct_input_window": True} if direct_input_window else {}),
                        }
                        version = HEADLESS_TASK_CONTEXT_TURN_VERSION
                        if retry_limit := headless_context.get("max_context_retries"):
                            context_fields["max_context_retries"] = retry_limit
                            version = HEADLESS_BOUNDED_CONTEXT_TURN_VERSION
                    if budget is not None:
                        BudgetLedger(receipts.journal, receipts.workspace).status(budget)
                    opening = dict(
                        version=version,
                        **({"headless_prompt_version": prompt_profile} if prompt_profile is not None else {}),
                        **({"headless_compaction": headless_compaction} if headless_compaction else {}),
                        **({"compact_tool_annotations": True} if compact_tool_annotations else {}),
                        **({"preserve_responses_tool_cache": True} if (
                            preserve_responses_tool_cache and direct_route and effective_engine == "lite"
                            and budget is None and pool is None and require_check
                        ) else {}),
                        **({"headless_local_stall": local_stall} if local_stall is not None else {}),
                        **({"llmcore_session_id": f"headless-{receipts.id}"}
                           if headless_compaction or headless_context or swarm_scope is not None or council_preset is not None else {}),
                        repeated_tool_failure=REPEATED_TOOL_FAILURE_POLICY,
                        host_tool_validation=foreground_source_validation(source_history),
                        **({**foreground_argument_repair_options(protocol_section),
                            "compact_numbered_feedback": compact_numbered_feedback_from_config(protocol_section),
                            "saved_text_requires_selector": saved_text_requires_selector_from_config(protocol_section)}
                           if run_engine == "lite" else {}),
                        **({"revisioned_line_patches": True} if run_engine == "lite" and spec_workflow_scope is None
                           and revisioned_line_patches_from_config(protocol_section) else {}),
                        **({"output_limit_redraft": output_limit_redraft_from_config(protocol_section)}
                           if stream and stream.publishes_frames and isinstance(protocol_section, dict)
                           and protocol_section.get("stream_tools") is True
                           and not moderation_guard and not response_schema and budget is None else {}),
                        **context_fields,
                        **({"spec_workflow_scope": spec_workflow_scope} if spec_workflow_scope is not None else {}),
                        **({"swarm_scope": swarm_scope} if swarm_scope is not None else {}),
                        **({"workspace_instructions": workspace_instructions} if workspace_instructions else {}),
                        **({"program_profile_version": profile_version} if program_opt_in else {}),
                        **({"budget_id": budget} if budget is not None else {}),
                        **({"pool_name": pool, "headless_pool_scope": True} if pool is not None else {}),
                        **({"response_schema": response_schema.record} if response_schema else {}),
                        **({"native_response_repair": True} if native_response_repair else {}),
                        **({"required_check": require_check} if require_check is not None else {}),
                        **({"required_findings": required_findings} if required_findings is not None else {}),
                        **({"findings_join_numbered_fragments": True} if required_findings is not None
                           and required_findings.get("join_numbered_fragments", True) else {}),
                        **({"findings_synthesis_excerpt_bytes": findings_synthesis_excerpt_bytes}
                           if findings_synthesis_excerpt_bytes else {}),
                        **({"findings_repair_limit": findings_repair_limit} if findings_repair_limit is not None else {}),
                        **({"findings_repair_excerpt_bytes": findings_repair_excerpt_bytes}
                           if findings_repair_excerpt_bytes is not None else {}),
                        **({"required_edit_paths": required_edit_paths,
                            "required_edit_version": REQUIRED_EDIT_CHECK_GUIDANCE_VERSION if require_check else REQUIRED_EDIT_VERSION,
                            **read_edit_recovery_fields(protocol_section),
                            **(last_edit_recovery_fields(protocol_section, reserves_check=reserve_check_round,
                                                         rounds=max_tool_rounds) if repair_focus is None else {})}
                           if required_edit_paths else {}),
                        **({"reserve_check_round": True} if reserve_check_round else {}),
                        **check_fields,
                        **({"pin_task": True} if pin_task else {}),
                        **({"headless_steering": True} if allow_steering else {}),
                        **({"headless_cancellation": True} if headless_cancellation else {}),
                        **({"headless_pause": True} if headless_pause else {}),
                        **({"headless_review": True} if review_tools else {}),
                        **({"headless_review_only": sorted(review_only_names)} if review_only_names else {}),
                        **({"headless_tool_scope": headless_tool_scope} if headless_tool_scope is not None else {}),
                        **({"headless_repair_source": repair_source} if repair_source else {}),
                        **({"headless_repair_series": repair_series} if repair_series is not None else {}),
                        **({"headless_auto_repair": headless_auto_repair} if headless_auto_repair is not None else {}),
                        **({"headless_repair_progress": repair_progress} if repair_progress else {}),
                        **({"headless_repair_destination": repair_destination} if repair_destination else {}),
                        **({"headless_repair_focus": repair_focus} if repair_focus else {}),
                        **({"headless_repair_compiler_sources": repair_compiler_sources} if repair_compiler_sources else {}),
                        **({"headless_repair_python_sources": repair_python_sources} if repair_python_sources else {}),
                        **({"headless_repair_saved_reads": repair_saved_reads} if repair_saved_reads else {}),
                        **({"headless_repair_guidance": repair_guidance} if repair_guidance else {}),
                        **({"headless_repair_additional_edits": repair_additional_edits} if repair_additional_edits else {}),
                        **({"repair_revisioned_reads": True} if repair_revisioned_reads else {}),
                        **revisioned_reads,
                        **({"headless_approval_catalog": approval_catalog} if approval_catalog is not None else {}),
                        headless_approval_policy={"permission_mode": binding_fields["permission_mode"],
                                                  "allowed_tools": binding_fields["allowed_tools"]},
                        **({"headless_questions": True, "question_version": QUESTION_FORM_VERSION}
                           if allow_questions else {}),
                        **({"offload_shell_feedback": offload_shell_feedback} if offload_shell_feedback else {}),
                        **({"offload_file_feedback": offload_file_feedback} if offload_file_feedback else {}),
                        **({"retire_recent_sources": True} if recent_source_retirement else {}),
                        **(numbered_read_guidance_options(protocol_section or {}) if run_engine == "lite" else {}),
                        **source_history,
                        **({"headless_retry_idle_once": True} if headless_retry_idle_once else {}),
                        **(buffered_retry_opening(protocol_section or {}) if new_direct_turn and pool is None else {}),
                        **(stored_response_opening(protocol_section or {}) if new_direct_turn and pool is None else {}),
                        **({"output_reader": FLAT_SEARCH_OUTPUT_READER_VERSION,
                            "shell_output_excerpt": SHELL_OUTPUT_EXCERPT_VERSION,
                            "mcp_output": MCP_OUTPUT_VERSION}
                           if CODING_RECEIPT_VERSION > 1 else {}),
                        **({"headless_mcp": True} if mcp_sources else {}),
                        local_skills=GRIMOIRE_SKILLDOC_PROFILE,
                        **({"tool_schema_budget": tool_schema_budget} if tool_schema_budget else {}),
                        **({"tool_schema_eager": sorted(tool_schema_eager)} if tool_schema_eager is not None else {}),
                        **({"tool_search_exact_names": True} if tool_search_exact_names else {}),
                        **tool_limits,
                        prompt=resolved_prompt,
                        attachments=attachments,
                        binding=binding,
                    )
                    if direct_route:
                        direct_opening = opening, binding_fields
                    else:
                        if pool_cap:
                            opening["pool_input_limit"] = pool_cap
                        deferred_opening = opening, binding_fields
            worker_capture = (headless_worker_capture(trace_file, trace_context, trace_http, trace_worker_http_bodies)
                              if capture_workers else None)
            council_capture = (headless_council_capture(trace_file, trace_context, trace_http or trace_http_bodies is not None)
                               if trace_council else None)
            # Keep plugin_config for binding; default only applies to the lite run.
            headless_plugin_config = plugin_config
            if batch_reads_default and run_engine == "lite":
                headless_plugin_config = apply_batch_reads_default(plugin_config)
            work = partial(
                _run_headless,
                prompt=resolved_prompt,
                config=config,
                provider=effective_provider,
                model=effective_model,
                output_format=output_format,
                **({"stream": stream} if stream else {}),
                **({"response_schema": response_schema} if response_schema else {}),
                native_response_repair=native_response_repair,
                approval_callback=approval_callback,
                **({"tool_catalog_permission": approval_callback.can_advertise}
                   if approval_catalog is not None or review_only_names else {}),
                tool_role=tool_role,
                coding_loop=journaled or coding_loop_from_config(protocol_section, schema_budget=tool_schema_budget),
                **({"tool_schema_budget": tool_schema_budget} if tool_schema_budget else {}),
                **({"tool_schema_eager": tool_schema_eager} if tool_schema_eager is not None else {}),
                **({"tool_search_exact_names": True} if tool_search_exact_names else {}),
                stream_idle_seconds=stream_idle_seconds,
                stream_text=stream_text,
                keep_coding_journal_open=keep_coding_journal_open,
                **({"max_tool_rounds": max_tool_rounds} if max_tool_rounds != DEFAULT_TOOL_ROUNDS else {}),
                **({"receipts": receipts} if receipts else {}),
                **({"request_guidance": workspace_instructions["text"]}
                   if not receipts and workspace_instructions and workspace_instructions["text"] else {}),
                recorder=recorder,
                **({"worker_capture": worker_capture} if worker_capture else {}),
                **({"council_capture": council_capture} if council_capture else {}),
                plugin_config=headless_plugin_config,
                hooks=hook_runner,
                moderation=moderation_guard,
                attachments=attachments,
                engine=run_engine,
                permission_mode=permission_mode,
                darwin_config=darwin_section,
                **({"darwin_verifier": darwin_verifier} if darwin_verifier is not None else {}),
                **({"darwin_limits": darwin_limits} if darwin_limits is not None else {}),
                grimoire_config=grimoire_section,
                persona_tool_allow=persona_tool_allow,
                **({"tool_scope": headless_tool_scope} if headless_tool_scope is not None else {}),
                mcp_sources=mcp_sources,
                **({"program_config": early_config} if program_opt_in else {}),
                **({"swarm_retry": swarm_recovery} if swarm_recovery else {}),
                **({"swarm_darwin_config": swarm_darwin_config} if swarm_darwin_config is not None else {}),
                **({"swarm_roles": swarm_roles} if swarm_roles else {}),
                **({"retry_timeout": (retry_provider_at, retry_read_timeout)} if retry_read_timeout is not None else {}),
                **({"deferred_opening": deferred_opening} if deferred_opening is not None else {}),
                **({"council_settings": wairu_config.get("council", {})}
                   if council_preset is not None or (receipts and receipts.opened.get("private_council_deadline")) else {}),
                **({"council_preset": council_preset, "council_budget": council_budget or budget,
                    "coordination_settings": wairu_config.get("coordination", {})} if council_preset is not None else {}),
                **({"key_from_dotenv": key_from_dotenv} if key_from_dotenv is not None else {}),
                **({"draft_context": draft_context} if draft_context is not None else {}),
                **({"output_reserve_config": protocol_section} if output_limit is not None and run_engine == "lite" else {}),
                **({"opening_preview": {
                    "recorded": journaled, "show_text": context_text, "swarm_scope": swarm_scope,
                    "required_check": require_check, "budget_id": budget, "pool_name": pool,
                    "max_output_tokens": output_limit,
                    "pool_input_limit": configured_pool_input_limit(protocol_section or {}) if pool else 0,
                    "pin_task": pin_task,
                    "offload_shell_feedback": offload_shell_feedback,
                    "offload_file_feedback": offload_file_feedback,
                    "revisioned_line_patches": (
                        journaled and run_engine == "lite" and spec_workflow_scope is None
                        and revisioned_line_patches_from_config(protocol_section)
                    ),
                    "recall": recall_enabled,
                }} if preview_context else {}),
                **({"direct_route": True, "effort": effort, "saved_route": saved_route,
                    "direct_opening": direct_opening} if direct_route else {}),
            )
            if receipts and headless_cancellation:
                exit_code = asyncio.run(_run_cancellable_headless(receipts, work, recorder, stream, output_format))
            else:
                exit_code = asyncio.run(work())
        return exit_code
    except ProgramApprovalRequired as exc:
        exit_code = EXIT_PROGRAM_APPROVAL_REQUIRED
        if recorder and receipts and receipts.tail:
            recorder.receipt("turn.suspended", receipts.tail)
        if stream:
            stream.program_approval = exc.approval
        elif output_format == "json":
            print(json.dumps({"turn_id": receipts.id, "state": exc.state, "approval": exc.approval}))
        else:
            offer = exc.approval
            print(
                f"{exc}\nInspect with wairu workflow approval {offer['workflow_id']} "
                f"{offer['step']} {offer['digest']} --review\n"
                f"After deciding, resume with wairu --resume-turn {receipts.id}",
                file=sys.stderr,
            )
        return exit_code
    except UnsettledTurn as exc:
        if recorder and receipts and receipts.tail:
            recorder.receipt("turn.suspended", receipts.tail)
        offer = _provider_retry_offer(receipts) if exc.state == "provider_outcome_unknown" else None
        cooldown = (
            receipts.pool_cooldown_status()
            if receipts and exc.state in ("budget_unconfirmed", "pool_cooling_down", "provider_outcome_unknown") else {}
        )
        if stream:
            stream.state = exc.state
            if exc.state in ("pool_cooling_down", "provider_outcome_unknown"):
                stream.detail = str(exc)
            stream.pool_cooldown = cooldown
            if offer:
                stream.recovery = offer
        if output_format == "json" and receipts is not None:
            payload = {"turn_id": receipts.id, "state": exc.state, "detail": str(exc),
                       **({"replay_changes": list(exc.replay_changes)} if exc.replay_changes else {}), **cooldown}
            if offer:
                payload["recovery"] = offer
            print(json.dumps(payload))
        else:
            print(f"{exc.state}: {exc}", file=sys.stderr)
            if "pool_retry_at_ms" in cooldown:
                deadline = datetime.fromtimestamp(cooldown["pool_retry_at_ms"] / 1000, timezone.utc)
                print(f"Earliest pool cooldown expires at {deadline.isoformat(timespec='milliseconds')}.", file=sys.stderr)
            if offer:
                print(_provider_retry_hint(receipts.id, offer["through_seq"]), file=sys.stderr)
        return EXIT_FATAL
    except KeyboardInterrupt:
        exit_code = 130
        print("Interrupted", file=sys.stderr)
        return exit_code
    except Exception as e:
        logger.exception("Headless run failed")
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_FATAL
    finally:
        if recorder:
            recorder.close(exit_code)


def _headless_swarm_retry(selection, turn_id, *, allow_unopened=False):
    parts = shlex.split(selection)
    if not turn_id or not parts:
        raise ValueError("Use --swarm-retry 'BATCH --generation G' with --resume-turn.")
    batch = uuid.UUID(parts[0]).hex
    options = parse_retry_options(parts[1:], allow_cursor=True, allow_restart_members=True, allow_unknown_members=True)
    if "generation" not in options and (options or not allow_unopened):
        raise ValueError("Include the reviewed --generation in --swarm-retry.")
    return batch, options


def headless_worker_capture(trace_file, context, http, http_bodies):
    from wairu.sessions.tool_artifacts import _private_directory
    from wairu.sessions.trace_capture import WorkerCapture

    directory = trace_file.with_name(trace_file.name + ".workers")
    _private_directory(directory, create=True)
    return WorkerCapture(directory, context=context, http=http, http_bodies=http_bodies)


def headless_council_capture(trace_file, context, http):
    from wairu.sessions.tool_artifacts import _private_directory
    from wairu.sessions.trace_capture import CouncilCapture

    directory = trace_file.absolute().with_name(trace_file.name + ".councils")
    _private_directory(directory, create=True)
    return CouncilCapture(directory, context=context, http=http)


async def _bind_headless_swarm(registry, dispatcher, provider, model, scope, journal, runtime, worker_capture, stream):
    from wairu.plugins.builtin.subagents import SubagentsPlugin
    from wairu.plugins.swarm import LocalSwarm

    plugin = registry.get("subagents") if registry is not None else None
    if not isinstance(plugin, SubagentsPlugin):
        raise UnsettledTurn("contract_changed", "The headless swarm reviewer plugin is unavailable")
    plugin.configure_parent(dispatcher=dispatcher, provider=provider, model=model)
    source = LocalSwarm(
        dispatcher, plugin, journal=journal, runtime=runtime, worker_capture=worker_capture,
        on_batch_receipt=stream.swarm_receipt if stream else None,
        on_worker_receipt=stream.worker_receipt if stream else None,
    )
    await asyncio.to_thread(source.restore_recorded_scope, scope)
    if source.worktree_grants and not (source.guarded_streams or plugin.buffered_worker_store()):
        raise ValueError("Swarm worktrees need a persistent session store with recorded native tool feedback.")
    if scope.get("worker_role_bindings") and not (source.guarded_streams or plugin.buffered_worker_store()):
        raise ValueError("Recorded Swarm roles need a persistent session store with native tool feedback.")
    return source


async def _finish_headless_cancel(receipts, request, recorder, stream, output_format):
    if not receipts.cancelled:
        await record_cancellation(receipts, request)
    result = {"turn_id": receipts.id, "state": "cancelled", "cancellation": receipts.cancelled}
    if recorder:
        recorder.receipt("turn.cancelled", receipts.cancelled["sequence"])
    if stream:
        stream.cancellation = receipts.cancelled
    elif output_format == "json":
        print(json.dumps(result))
    else:
        print(f"Turn cancelled · journal #{receipts.cancelled['sequence']}", file=sys.stderr)
    return 130


async def _run_cancellable_headless(receipts, work, recorder, stream, output_format):
    async def work_to_boundary():
        try:
            code = await work()
        except (HeadlessPauseQueued, UnsettledTurn):
            pause = await asyncio.to_thread(pending_pause, receipts) if receipts.opened.get("headless_pause") else None
            if not pause or pause["state"] != "queued":
                raise
            return await _finish_headless_pause(receipts, recorder, stream, output_format)
        if receipts.opened.get("headless_pause") and receipts.paused is None:
            pause = await asyncio.to_thread(pending_pause, receipts)
            if pause and pause["state"] == "queued":
                return await _finish_headless_pause(receipts, recorder, stream, output_format)
        return code

    request, code = await run_cancellable(receipts, work_to_boundary)
    if request:
        return await _finish_headless_cancel(receipts, request, recorder, stream, output_format)
    return code


async def _finish_headless_pause(receipts, recorder, stream, output_format):
    try:
        pause = await record_pause(receipts)
    except CancellationQueued:
        request = await asyncio.to_thread(pending_cancellation, receipts)
        return await _finish_headless_cancel(receipts, request, recorder, stream, output_format)
    if not pause or pause["state"] != "paused":
        raise UnsettledTurn("pause_boundary", "The queued pause could not be confirmed")
    if recorder:
        recorder.receipt("turn.paused", pause["pause_seq"])
    if stream:
        stream.pause = pause
    elif output_format == "json":
        print(json.dumps({"turn_id": receipts.id, "state": "paused", "pause": pause}))
    else:
        print(f"Turn paused · journal #{pause['pause_seq']}", file=sys.stderr)
    return EXIT_HEADLESS_PAUSED


async def _open_headless_turn(receipts: CodingReceipts, opening: dict[str, Any], *, files=None, read_policies=None) -> None:
    from wairu.sessions.turn_steering import install_steering_inbox

    if "required_check" in opening:
        opening = dict(opening)
        if opening.pop("reserve_check_round", False):
            if "checkpoints" in opening:
                version = (HEADLESS_READY_CHECKPOINTS_TURN_VERSION
                           if any(READY_CHECKPOINT_FIELDS & row.keys() for row in opening["checkpoints"])
                           else HEADLESS_CHECKPOINTS_TURN_VERSION)
            elif "check_checkpoint_command" in opening:
                version = HEADLESS_SMOKE_CHECK_TURN_VERSION
            elif "finish_after_check" in opening:
                version = HEADLESS_CHECK_FINISH_TURN_VERSION
            elif "check_after_rounds" in opening:
                version = HEADLESS_CHECKPOINT_TURN_VERSION
            else:
                version = RESERVED_HEADLESS_CHECK_TURN_VERSION
        else:
            version = REQUIRED_CHECK_TURN_VERSION
        opening.update(
            required_check_profile_version=opening["version"],
            required_check_evidence=required_check_evidence_version(
                version, opening.get("checkpoints", ()),
                **({"timeout": "required_check_timeout" in opening,
                    "optional_preview": "required_check_tail_lines" not in opening}
                   if "required_check_timeout" in opening else {}),
                before_completion=opening.get("finish_after_check") is True
                and version in HEADLESS_BEFORE_COMPLETION_TURN_VERSIONS,
            ),
            version=version,
        )
    before_insert = partial(install_steering_inbox, headless=True) if opening.get("headless_steering") else None
    if opening.get("headless_repair_source"):
        from wairu.sessions.headless_repair import require_repair_source_in

        def validate_repair_source(db):
            require_repair_source_in(db, receipts, opening, files=files, read_policies=read_policies)
            if opening.get("headless_steering"):
                install_steering_inbox(db, headless=True)

        before_insert = validate_repair_source
    await receipts.add("turn.opened", "", before_insert=before_insert, **opening)
    print(f"Recorded coding turn {receipts.id}", file=sys.stderr, flush=True)


async def _run_headless(
    prompt: str,
    config: Optional[Path],
    provider: Optional[str],
    model: Optional[str],
    output_format: str,
    approval_callback: ApprovalCallback,
    tool_role: str = "auto",
    plugin_config: Optional[dict[str, dict[str, Any]]] = None,
    hooks: Optional[Any] = None,
    moderation: Optional[Any] = None,
    attachments: Optional[list[dict[str, Any]]] = None,
    engine: str = "lite",
    permission_mode: str = "default",
    darwin_config: Optional[dict[str, Any]] = None,
    darwin_limits: DarwinHeadlessLimits | None = None,
    darwin_verifier: dict[str, Any] | None = None,
    grimoire_config: Optional[dict[str, Any]] = None,
    persona_tool_allow: Optional[list[str]] = None,
    tool_scope: list[str] | None = None,
    coding_loop: bool = False,
    tool_schema_budget: int = 0,
    tool_schema_eager: frozenset[str] | None = None,
    tool_search_exact_names: bool = False,
    max_tool_rounds: int = DEFAULT_TOOL_ROUNDS,
    recorder: Optional[TraceRecorder] = None,
    receipts: CodingReceipts | None = None,
    stream: HeadlessJsonl | None = None,
    response_schema: ResponseSchema | None = None,
    native_response_repair: bool = False,
    program_config: dict | None = None,
    mcp_sources: list[MCPToolSource] | None = None,
    direct_route: bool = False,
    effort: str | None = None,
    saved_route: StartupRoute | None = None,
    direct_opening: tuple[dict, dict] | None = None,
    request_guidance: str | None = None,
    swarm_retry: tuple[str, dict] | None = None,
    worker_capture=None,
    opening_preview: dict | None = None,
    output_reserve_config: dict | None = None,
    draft_context=None,
    key_from_dotenv: tuple[Path, str] | None = None,
    tool_catalog_permission: Callable[[Any], bool] | None = None,
    stream_idle_seconds: float | None = None,
    stream_text: bool = True,
    council_preset: str | None = None,
    council_capture=None,
    council_budget: str | None = None,
    deferred_opening: tuple[dict, dict] | None = None,
    council_settings: dict | None = None,
    coordination_settings: dict | None = None,
    retry_timeout: tuple[int, int] | None = None,
    keep_coding_journal_open: bool = True,
    darwin_recording: Any = None,
    darwin_opening: dict | None = None,
    darwin_swarm_scope: dict | None = None,
    darwin_nested_swarm_scope: dict | None = None,
    swarm_darwin_config: dict | None = None,
    swarm_roles: list[str] | None = None,
    darwin_swarm_route: str | None = None,
    darwin_swarm_budget: str | None = None,
    darwin_parent_budget: str | None = None,
    darwin_parent_pool: str | None = None,
    darwin_findings: dict | None = None,
    validate_config: Callable[[Any], None] | None = None,
) -> int:
    """Async core of the headless turn: wire llmcore + tools, run, print."""
    if not _require_headless_profile(config, output_format, stream, receipts):
        return EXIT_FATAL
    session_id = (darwin_recording.session_id if darwin_recording is not None
                  else f"headless-{receipts.id if receipts else uuid.uuid4().hex[:8]}")
    if (engine == "lite" and receipts and receipts.opened and (provider or receipts.pool) and moderation is None
            and not (retry_timeout or swarm_retry or key_from_dotenv)):
        recovered = await _recover_headless_locally(
            receipts, config, provider, model, saved_route, session_id,
            response_schema=response_schema, recorder=recorder, output_format=output_format, stream=stream,
        )
        if recovered is not None:
            return recovered
    pooled_lite = bool(
        (receipts and receipts.pool_name) or (deferred_opening and deferred_opening[0].get("pool_name"))
        or (opening_preview and opening_preview["pool_name"])
    )
    if pooled_lite:
        # Preserve llmcore's configured defaults in the recorded profile. The
        # pool resolves its own members and does not need the default adapter.
        provider = model = None
    if darwin_parent_pool is not None:
        from llmcore.api import LLMCore

        from wairu.sessions.darwin_parent_spending import parent_pool_anchor

        try:
            effective = LLMCore.load_config(str(config) if config else None)
            provider, model = parent_pool_anchor(effective, darwin_parent_pool)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EXIT_FATAL

    try:
        runtime = await asyncio.to_thread(build_grimoire_runtime, grimoire_config or {})
    except GrimoireStartupError as error:
        _report_startup_configuration_failure(error.diagnostic, output_format, stream, receipts)
        return EXIT_FATAL

    try:
        bootstrap = receipts.opened.get("llmcore_bootstrap") if receipts is not None else None
        repair_opening = direct_opening[0] if direct_opening else (receipts.opened if receipts else {})
        darwin_launch_defaults = {"provider": provider or None, "model": model or None}
        darwin_bootstrap = (
            darwin_recording.opening.get("llmcore_bootstrap") if darwin_recording is not None else None
        )
        llmcore = await _create_llmcore(
            config, provider, bootstrap["model"] if bootstrap is not None else model, **runtime.llmcore_options(),
            **({"pin_default_model": True} if bootstrap is not None else {}),
            **({"bootstrap_defaults": darwin_bootstrap} if darwin_bootstrap is not None else {}),
            **({"require_default_provider": False} if pooled_lite else {}),
            **({"key_from_dotenv": key_from_dotenv, "saved_scope": saved_route.scope if saved_route else None}
               if key_from_dotenv is not None else {}),
            **({"validate_config": validate_config} if darwin_recording is not None else {}),
            **({"disable_warm_up": True} if darwin_recording is not None or opening_preview
               or repair_opening.get("headless_repair_source") else {}),
        )
    except ProviderStartupError as exc:
        if exc.requirement:
            _report_missing_headless_key(exc.requirement, output_format, stream, receipts)
        elif exc.dependency:
            fields = {"state": "provider_dependency_missing", "dependency_required": exc.dependency, "detail": str(exc)}
            _report_headless_provider_failure(fields, output_format, stream, receipts)
        else:
            fields = {"state": "provider_unavailable", "detail": str(exc)}
            _report_headless_provider_failure(fields, output_format, stream, receipts)
        return EXIT_PROVIDER_UNAVAILABLE
    except CredentialError as exc:
        fields = {"state": "provider_credential_source_unavailable", "detail": str(exc)}
        _report_headless_provider_failure(fields, output_format, stream, receipts)
        return EXIT_PROVIDER_UNAVAILABLE
    except Exception as exc:
        fields = llmcore_startup_diagnostic(exc)
        if fields is None:
            logger.debug("Headless bootstrap failed (%s)", type(exc).__name__)
            fields = {"state": "provider_unavailable",
                      "detail": "Could not start llmcore. Check the installation and the selected profile."}
        if darwin_recording is not None and darwin_recording.opening:
            fields["turn_id"] = darwin_recording.writer.id
        _report_headless_provider_failure(fields, output_format, stream, receipts)
        return EXIT_PROVIDER_UNAVAILABLE
    if llmcore is None:
        if key_from_dotenv is not None:
            fields = {"state": "provider_unavailable",
                      "detail": "Unable to initialize the selected provider with its dotenv key."}
            _report_headless_provider_failure(fields, output_format, stream, receipts)
            return EXIT_PROVIDER_UNAVAILABLE
        from wairu.credentials import missing_provider_credential

        instance = provider_instance_name(provider)
        requirement = await asyncio.to_thread(
            missing_provider_credential, SimpleNamespace(config_path=config), instance,
        ) if instance else None
        if requirement:
            _report_missing_headless_key(requirement, output_format, stream, receipts)
        else:
            fields = {"state": "provider_unavailable",
                      "detail": "Could not start llmcore. Check the installation and the selected profile."}
            _report_headless_provider_failure(fields, output_format, stream, receipts)
        return EXIT_PROVIDER_UNAVAILABLE

    # F3: session_start fires once at init, matching the REPL/fly seams
    # (hook failures are logged inside the runner, never fatal).
    from wairu.sessions.hooks import HookRunner

    if isinstance(hooks, HookRunner):
        hooks.protect_provider_keys(getattr(llmcore, "config", None))
    registry: Optional[Any] = None
    try:
        from wairu.sessions.darwin_response import DARWIN_RESPONSE_VERSION, DarwinResponse

        answer_contract = darwin_recording.response_contract if darwin_recording is not None else None
        if answer_contract is None and engine == "darwin" and response_schema is not None:
            answer_contract = DarwinResponse.render(response_schema, runtime, native=native_response_repair)
        route_options = {}
        opening_to_record = deferred_opening[0] if deferred_opening is not None else None
        draft = direct_opening or deferred_opening
        preview_or_opening = draft[0] if draft else opening_preview
        if engine == "lite" and preview_or_opening:
            reserve = recorded_response_token_reserve(llmcore, preview_or_opening.get("max_output_tokens"),
                                                      output_reserve_config)
            if reserve is not None:
                preview_or_opening["response_token_reserve"] = reserve
                if draft:
                    draft[1]["response_token_reserve"] = reserve
                    draft[0]["binding"] = contract_digest(draft[1])
        scope = (preview_or_opening or {}).get("swarm_scope")
        if repair_destination := repair_opening.get("headless_repair_destination"):
            from wairu.sessions.headless_repair import require_repair_destination

            require_repair_destination(llmcore, repair_destination)
        if scope and (scope.get("worktree_grants") or swarm_roles or scope.get("nested_reviewers")):
            journal = receipts.journal if receipts else default_journal()
            scope = await asyncio.to_thread(
                prepare_headless_swarm_scope, llmcore, runtime, journal, str(Path.cwd().resolve()),
                scope, swarm_darwin_config, swarm_roles,
            )
            preview_or_opening["swarm_scope"] = scope
            if draft:
                draft[1]["swarm_scope"] = scope
                draft[0]["binding"] = contract_digest(draft[1])
        council_source = None
        budgeted_effort = None
        preview_effort = effort
        if direct_route:
            catalog = SimpleNamespace(config_path=config, _llmcore=llmcore, _model_catalogs={})
            provider = provider or llmcore.config.get("llmcore.default_provider")
            if not provider:
                raise ValueError("Select a provider with --provider or --model INSTANCE:MODEL")
            recovering_route = saved_route is not None and (receipts is not None or darwin_recording is not None) and direct_opening is None
            try:
                budgeted = bool((receipts and receipts.budget_id)
                                or (direct_opening and direct_opening[0].get("budget_id"))
                                or (opening_preview and opening_preview.get("budget_id")))
                local_model = model
                if not local_model and (budgeted or darwin_recording is not None or answer_contract is not None):
                    local_model = llmcore.get_provider(provider).default_model
                selected_effort = saved_route.choice.effort if saved_route else effort
                if opening_preview:
                    preview_effort = selected_effort
                    if local_model is None:
                        preferred = await preferred_provider_route(catalog, llmcore, provider)
                        local_model = preferred.choice.model if preferred else llmcore.get_provider(provider).default_model
                        if preferred and preview_effort is None:
                            preview_effort = preferred.choice.effort
                managed_effort = False
                if budgeted and selected_effort is not None:
                    active = llmcore.get_provider(provider)
                    if not supports_budgeted_coding_effort(active, local_model):
                        raise ValueError("The selected route cannot run a budgeted reasoning effort")
                    budgeted_effort = selected_effort
                    managed_effort = getattr(active, "requires_explicit_managed_quote", False) is True
                choice, listed_effort = await validate_launch_route(
                    catalog, llmcore, provider, local_model, None if opening_preview or managed_effort else selected_effort,
                    scope=saved_route.scope if saved_route else None,
                    listed_effort=saved_route.listed_effort if saved_route else False,
                    verify_listed_effort=not recovering_route and (
                        saved_route is not None or (local_model is None and selected_effort is None)
                    ),
                )
            except SavedProviderConfigurationChanged:
                if recovering_route:
                    raise UnsettledTurn(
                        "contract_changed",
                        f"The saved provider configuration changed. Restore the original settings for "
                        f"{provider} before resuming this turn.",
                    ) from None
                raise
            except ValueError as exc:
                if recovering_route:
                    raise UnsettledTurn("contract_changed", str(exc)) from None
                raise
            provider, model = choice.provider, choice.model
            if managed_effort:
                choice = replace(choice, effort=budgeted_effort)
            if not budgeted:
                route_options = {"provider": provider, "model": model, "manual_route": True,
                                 "effort": choice.effort, "listed_effort": listed_effort}
            if direct_opening is not None:
                opening, binding_fields = direct_opening
                if reasoning := opening.get("reasoning_tokens"):
                    direct_output_token_options(
                        llmcore, provider, model, opening["max_output_tokens"], reasoning_tokens=reasoning,
                    )
                if (scope := provider_config_scope(llmcore, provider)) is None:
                    raise ValueError("Select a configured provider instance for a recorded direct route")
                route = asdict(StartupRoute(choice, scope, listed_effort))
                route_fields = {"headless_route": route}
                if budgeted:
                    route_fields["llmcore_bootstrap"] = {
                        "provider": provider, "model": llmcore.config.get("llmcore.default_model"),
                    }
                binding = contract_digest({**binding_fields, "provider": provider, "model": model, **route_fields})
                opening_to_record = {
                    **opening, "headless_route_profile_version": opening["version"], "version": HEADLESS_ROUTE_TURN_VERSION,
                    "binding": binding, **route_fields,
                }
        if retry_timeout is not None:
            cursor, read_timeout = retry_timeout
            if not supports_retry_read_timeout(llmcore, provider):
                raise UnsettledTurn("provider_retry_refused", "The saved route cannot override its HTTP read timeout")
            try:
                await receipts.authorize_coordinated_provider_retry(cursor, http_read_timeout=read_timeout)
            except ValueError as exc:
                raise UnsettledTurn("provider_retry_refused", str(exc)) from None
            receipts.check_pending(allow_saved_completion=True)
        if council_preset is not None:
            from wairu.cli.commands.print_council import prepare_print_council

            council_source = await prepare_print_council(
                llmcore, runtime, receipts, session_id, config, council_preset, council_budget,
                council_settings or {}, coordination_settings or {},
                capture=council_capture,
                darwin=darwin_recording,
            )
            if opening_to_record is not None:
                if (council_scope := council_source.recorded_scope()) is None:
                    raise ValueError("The private Council grant expired before opening the turn")
                opening_to_record.update(
                    private_council_scope=council_scope,
                    private_council_deadline=time.time() + (council_source.admission.expires_at - time.monotonic()),
                )
        elif receipts and receipts.opened.get("private_council_deadline"):
            from wairu.cli.commands.print_council import restore_print_lite_council

            council_source = restore_print_lite_council(
                llmcore, runtime, receipts, council_settings or {}, capture=council_capture,
            )
        pending_opening = opening_to_record or (receipts.opened if receipts and not receipts.steps else {})
        saved_reads = (pending_opening or {}).get("headless_repair_saved_reads")
        open_options = {}
        if saved_reads:
            from wairu.sessions.repair_saved_reads import repair_read_scope, repair_reader_policies, saved_repair_reads_current

            read_policies = repair_reader_policies(plugin_config, persona_tool_allow, hooks)
            open_options["read_policies"] = read_policies
        if opening_to_record is not None:
            if input_limit := opening_to_record.get("pool_input_limit"):
                opening_to_record["pool_input_policy"] = require_pool_input_policy(llmcore, input_limit=input_limit)
            caller_revisions = (opening_to_record.get("headless_repair_focus") or {}).get("caller_revisions")
            if (caller_revisions or opening_to_record.get("headless_repair_compiler_sources")
                    or opening_to_record.get("headless_repair_python_sources")):
                from wairu.sessions.repair_callers import CALLER_READERS, effective_caller_files
                from wairu.sessions.repair_compiler_context import COMPILER_REPAIR_READERS

                readers = CALLER_READERS if caller_revisions else COMPILER_REPAIR_READERS
                files = effective_caller_files((plugin_config or {}).get("files"), persona_tool_allow, hooks, readers)
                open_options["files"] = files
            await _open_headless_turn(receipts, opening_to_record, **open_options)
        if (receipts and not receipts.steps
                and (python_sources := receipts.opened.get("headless_repair_python_sources"))):
            from wairu.sessions.repair_callers import caller_sources_current, effective_caller_files, repair_reads_admitted
            from wairu.sessions.repair_python_context import PYTHON_REPAIR_READERS

            files = effective_caller_files((plugin_config or {}).get("files"), persona_tool_allow, hooks,
                                           PYTHON_REPAIR_READERS)
            if (not repair_reads_admitted(receipts.opened["headless_tool_scope"], receipts.opened,
                                          files, PYTHON_REPAIR_READERS)
                    or not await asyncio.to_thread(caller_sources_current, receipts.workspace, python_sources,
                                                   files.get("allowed_dirs", ()))):
                raise UnsettledTurn("repair_source_changed", "The Python repair source or its read scope changed. "
                                   "Preview a new repair from the failed verifier.")
        if saved_reads:
            opening = receipts.opened
            scope = repair_read_scope(opening["headless_tool_scope"], opening.get("headless_repair_focus"))
            if not await asyncio.to_thread(saved_repair_reads_current, receipts.workspace, saved_reads,
                                           scope, opening, read_policies):
                raise UnsettledTurn("repair_source_changed", "A saved repair read or its scope changed. "
                                    "Preview a new repair from the failed verifier.")
        if receipts and recorder and receipts.opened:
            from wairu.sessions.trace_catalog import index_capture

            await asyncio.to_thread(index_capture, receipts, recorder.path, recorder)
        enrollment = {}
        capacity = None
        if receipts and receipts.pool_name:
            guard, pool = await bind_coding_pool(llmcore, receipts)
            schedule = await guarded_turn_schedule(llmcore, receipts, pool)
            enrollment = {"spend_guard": guard, "coding_pool": pool, "request_schedule": schedule}
        elif receipts and receipts.budget_id:
            guard, route = await bind_coding_spend(
                llmcore, receipts, receipts.budget_id, provider=provider, model=model,
                effort=budgeted_effort, reactive=receipts.headless_context,
            )
            schedule = await guarded_turn_schedule(llmcore, receipts, route)
            enrollment = {"spend_guard": guard, "member_route": route, "request_schedule": schedule}
        elif receipts:
            capacity = await recorded_capacity_schedule(llmcore, receipts)
        if receipts and receipts.headless_context:
            from wairu.sessions.reactive_compaction import bind_headless_context

            await bind_headless_context(llmcore, receipts, enrollment.get("member_route"))
        darwin_session_start = True
        parent_spend = None
        if darwin_recording is not None:
            from wairu.sessions.darwin_parent_spending import PARENT_SPEND, DarwinParentSpending, prepare_parent_pool, prepare_parent_spend
            from wairu.sessions.darwin_recording import headless_stream_decision_limit
            from wairu.sessions.fly_checkpoint import FlyDarwinRoute

            if not darwin_recording.opening:
                from llmcore.agents.cognitive.phases.cycle import CognitiveCycle

                from wairu.sessions.darwin_approval import edit_preview_bytes
                from wairu.sessions.darwin_attempts import native_context_receipts, phase_input_limit
                from wairu.sessions.darwin_history import darwin_history_limits
                from wairu.sessions.darwin_read_observation import (
                    check_read_decision_policy,
                    observe_workspace_searches,
                    read_observation_limit,
                    read_post_hook_scope,
                )
                from wairu.sessions.darwin_recording import (
                    DARWIN_HEADLESS_COUNCIL_VERSION, DARWIN_HEADLESS_GUARDED_POOL_VERSION, DARWIN_HEADLESS_GUARDED_VERSION,
                    DARWIN_HEADLESS_STREAM_RESEND_VERSION,
                    DARWIN_HEADLESS_SWARM_STREAM_VERSION, DARWIN_HEADLESS_SWARM_VERSION,
                )
                from wairu.sessions.darwin_edit_gate import (
                    DEFAULT_REPAIR_EVIDENCE_BYTES, REPAIR_EVIDENCE_LIMIT, REPAIR_FOCUS_AFTER, REPAIR_FOCUS_CONTINUE,
                    REPAIR_FOCUS_CORRECTION, REPAIR_FOCUS_RETURN, REPAIR_FOCUS_SCHEMA, REPAIR_FOCUS_SETTLE,
                    checkpoint_focused_decline, continue_after_focused_decline, correct_focused_rejection,
                    edit_focus_after, refocus_after_repair_read,
                    repair_evidence_limit, scope_focused_patch_schema,
                )
                from wairu.sessions.darwin_retry import (
                    HEADLESS_BUFFERED_RETRY, HEADLESS_BUFFERED_RETRY_BYTES, headless_buffered_retry_limit,
                    headless_stream_retry_limit, pin_headless_buffered_requests,
                )
                from wairu.sessions.darwin_source_history import (
                    LIVE_SOURCE_LIMITS,
                    UNVERIFIED_HISTORY_POLICY,
                    darwin_live_source_limits,
                    grep_source_history_enabled,
                    plain_source_history_enabled,
                    source_history_enabled,
                    withhold_unverified_history,
                )
                from wairu.sessions.darwin_state import DARWIN_RECORDED_OPTIONS, darwin_state_option
                from wairu.sessions.darwin_stream import (
                    HEADLESS_NATIVE_PROMPT,
                    headless_native_prompt,
                    reflection_context_enabled,
                    supports_native_decision_stream,
                )
                from wairu.sessions.darwin_workspace_search import SEARCH_POLICY, search_history_enabled
                from wairu.sessions.patch_undo import reviewed_file_undo_bytes

                recorded_config = dict(darwin_config or {})
                if history_limits := darwin_history_limits(recorded_config):
                    recorded_config["history_limits"] = history_limits
                recorded_config.pop("repl_swarm_result_observation_bytes", None)
                if (native_prompt := headless_native_prompt(recorded_config)) is not None:
                    recorded_config[HEADLESS_NATIVE_PROMPT] = native_prompt
                else:
                    recorded_config.pop(HEADLESS_NATIVE_PROMPT, None)
                recorded_config["native_context_receipts"] = native_context_receipts(recorded_config)
                recorded_config["max_phase_input_tokens"] = phase_input_limit(recorded_config)
                recorded_config["reviewed_edit_preview_bytes"] = edit_preview_bytes(recorded_config)
                recorded_config["reviewed_file_undo_bytes"] = reviewed_file_undo_bytes(recorded_config)
                recorded_config["reflect_initial_context"] = reflection_context_enabled(
                    recorded_config,
                    supported=getattr(CognitiveCycle, "supports_initial_context_in_reflection", False) is True,
                )
                effect_recovery = all(getattr(CognitiveCycle, feature, False) is True for feature in (
                    "supports_observe_resume", "supports_act_resume", "supports_native_decision_resume",
                ))
                for setting in ("headless_observe_shell_results", "headless_observe_file_edits"):
                    enabled = recorded_config.setdefault(setting, effect_recovery)
                    if type(enabled) is not bool or (enabled and not effect_recovery):
                        raise ValueError(f"{setting} requires a boolean and a supporting Darwin runtime.")
                edit_progress = recorded_config.pop("headless_named_edit_progress", True)
                repair_bytes = repair_evidence_limit(recorded_config, default=DEFAULT_REPAIR_EVIDENCE_BYTES)
                recorded_config.pop(REPAIR_EVIDENCE_LIMIT, None)
                focus_after = edit_focus_after(recorded_config)
                recorded_config.pop(REPAIR_FOCUS_AFTER, None)
                focus_schema = scope_focused_patch_schema(recorded_config)
                recorded_config.pop(REPAIR_FOCUS_SCHEMA, None)
                focus_correction = correct_focused_rejection(recorded_config)
                recorded_config.pop(REPAIR_FOCUS_CORRECTION, None)
                supports_repair_continuation = callable(getattr(CognitiveCycle, "with_final_answer_gate", None))
                focus_continue = continue_after_focused_decline(recorded_config, default=supports_repair_continuation)
                recorded_config.pop(REPAIR_FOCUS_CONTINUE, None)
                focus_return = refocus_after_repair_read(recorded_config, default=focus_continue)
                recorded_config.pop(REPAIR_FOCUS_RETURN, None)
                supports_decline_checkpoint = callable(getattr(CognitiveCycle, "project_deferred_answer", None))
                focus_settle = checkpoint_focused_decline(recorded_config, default=supports_decline_checkpoint)
                recorded_config.pop(REPAIR_FOCUS_SETTLE, None)
                if (darwin_opening or {}).get("verify_after_edits"):
                    if not recorded_config["headless_observe_file_edits"]:
                        raise ValueError("Darwin --require-edit requires native file-edit observation.")
                    if type(edit_progress) is not bool:
                        raise ValueError("[wairu.darwin].headless_named_edit_progress must be a boolean.")
                    if edit_progress:
                        recorded_config["headless_named_edit_progress"] = True
                    if repair_bytes:
                        recorded_config[REPAIR_EVIDENCE_LIMIT] = repair_bytes
                        if focus_after:
                            recorded_config[REPAIR_FOCUS_AFTER] = focus_after
                            if focus_correction:
                                if not callable(getattr(CognitiveCycle, "with_optional_phase_gate", None)):
                                    raise ValueError("Focused Darwin proposal correction requires llmcore's optional phase gate.")
                                recorded_config[REPAIR_FOCUS_CORRECTION] = True
                            if focus_schema:
                                from llmcore.agents.tools import ToolManager

                                if not callable(getattr(ToolManager, "project_tool_definitions", None)):
                                    raise ValueError("Scoped Darwin repair schemas require llmcore's tool definition projection.")
                                recorded_config[REPAIR_FOCUS_SCHEMA] = True
                            if focus_continue:
                                if not supports_repair_continuation:
                                    raise ValueError("Darwin repair continuation requires llmcore's final answer gate.")
                                recorded_config[REPAIR_FOCUS_CONTINUE] = True
                                if focus_return:
                                    recorded_config[REPAIR_FOCUS_RETURN] = True
                                if focus_settle:
                                    if not supports_decline_checkpoint:
                                        raise ValueError("Darwin decline checkpoints require llmcore's deferred answer projection.")
                                    recorded_config[REPAIR_FOCUS_SETTLE] = True
                recorded_config["retire_stale_tool_sources"] = source_history_enabled(
                    recorded_config, CognitiveCycle, observe_edits=recorded_config["headless_observe_file_edits"],
                )
                recorded_config["retire_whole_file_sources"] = plain_source_history_enabled(
                    recorded_config, recorded_config["retire_stale_tool_sources"],
                )
                recorded_config["retire_grep_sources"] = grep_source_history_enabled(
                    recorded_config, recorded_config["retire_stale_tool_sources"],
                )
                recorded_config.pop(LIVE_SOURCE_LIMITS, None)
                if source_limits := darwin_live_source_limits(
                    recorded_config, CognitiveCycle, recorded_config["retire_stale_tool_sources"],
                ):
                    recorded_config[LIVE_SOURCE_LIMITS] = source_limits
                if not withhold_unverified_history(recorded_config, live_checks=bool(source_limits)):
                    recorded_config.pop(UNVERIFIED_HISTORY_POLICY, None)
                for name in DARWIN_RECORDED_OPTIONS:
                    if darwin_state_option(recorded_config, name):
                        recorded_config[name] = True
                    else:
                        recorded_config.pop(name, None)
                recorded_config[SEARCH_POLICY] = search_history_enabled(recorded_config, bool(source_limits))
                grouped = recorded_config.setdefault("headless_grouped_patches", recorded_config["headless_observe_file_edits"])
                if type(grouped) is not bool or (grouped and not recorded_config["headless_observe_file_edits"]):
                    raise ValueError("headless_grouped_patches requires a boolean and headless_observe_file_edits.")
                from wairu.sessions.darwin_findings import DARWIN_FINDINGS, DEFAULT_FINDINGS_READ_BYTES

                read_bytes = read_observation_limit(recorded_config, headless=True)
                if darwin_findings is not None:
                    read_bytes = read_bytes or DEFAULT_FINDINGS_READ_BYTES
                    if darwin_findings["repairs"] and not callable(getattr(CognitiveCycle, "with_final_answer_gate", None)):
                        raise ValueError("Darwin findings corrections require llmcore's final answer gate.")
                if read_bytes and getattr(CognitiveCycle, "supports_observe_resume", False) is not True:
                    raise ValueError("headless_read_observation_bytes requires Darwin observation recovery support.")
                recorded_config["headless_read_observation_bytes"] = read_bytes
                recorded_config["observe_workspace_searches"] = (
                    observe_workspace_searches(recorded_config, default=True) and bool(read_bytes)
                )
                recorded_config.pop("read_post_hook_scope", None)
                if check_read_decision_policy(recorded_config, CognitiveCycle, headless=True):
                    if scope := read_post_hook_scope(hooks):
                        recorded_config["read_post_hook_scope"] = scope
                if (darwin_swarm_scope is not None or council_source is not None) and (
                    not effect_recovery or getattr(CognitiveCycle, "supports_unregistered_observe_resume", False) is not True
                ):
                    raise ValueError("Headless Darwin coordination requires native proposal and observation recovery.")
                version = DARWIN_RESPONSE_VERSION if answer_contract else 1
                if darwin_swarm_scope is not None:
                    version = DARWIN_HEADLESS_SWARM_VERSION
                if headless_stream_decision_limit(recorded_config):
                    if not supports_native_decision_stream(llmcore, llmcore.get_provider(provider), model):
                        raise ValueError("Select a Darwin route with verifiable native streams or disable headless_stream_decision_bytes.")
                    recorded_config["headless_stream_retry_bytes"] = headless_stream_retry_limit(recorded_config)
                    version = (DARWIN_HEADLESS_SWARM_STREAM_VERSION if darwin_swarm_scope is not None
                               else DARWIN_HEADLESS_STREAM_RESEND_VERSION)
                council_scope = None
                if council_source is not None:
                    council_scope = council_source.recorded_scope()
                    if not council_scope:
                        raise ValueError("The private Council grant expired before the Darwin turn opened.")
                    council_expires = time.time() + (council_source.admission.expires_at - time.monotonic())
                    version = DARWIN_HEADLESS_COUNCIL_VERSION
                recover_hooks = (
                    (darwin_swarm_scope is not None or council_scope is not None or any(
                        recorded_config[name] for name in ("headless_observe_shell_results", "headless_observe_file_edits")
                    ))
                    and (getattr(hooks, "has_pre_tool", False) or getattr(hooks, "has_post_tool", False))
                )
                route = FlyDarwinRoute.from_client(llmcore, provider, model)
                parent_scope = None
                if darwin_parent_pool is not None:
                    parent_scope = await asyncio.to_thread(
                        prepare_parent_pool, llmcore, darwin_recording, route, darwin_parent_budget, recorded_config,
                        stream=bool(headless_stream_decision_limit(recorded_config)), name=darwin_parent_pool,
                    )
                    version = DARWIN_HEADLESS_GUARDED_POOL_VERSION
                elif darwin_parent_budget is not None:
                    parent_scope = await asyncio.to_thread(
                        prepare_parent_spend, llmcore, darwin_recording, route, darwin_parent_budget, recorded_config,
                        stream=bool(headless_stream_decision_limit(recorded_config)),
                    )
                    version = DARWIN_HEADLESS_GUARDED_VERSION
                pin_buffered = pin_headless_buffered_requests(recorded_config, default=True)
                recorded_config.pop(HEADLESS_BUFFERED_RETRY, None)
                if pin_buffered and parent_scope is None and not headless_stream_decision_limit(recorded_config):
                    recorded_config[HEADLESS_BUFFERED_RETRY] = True
                    recorded_config[HEADLESS_BUFFERED_RETRY_BYTES] = headless_buffered_retry_limit(recorded_config)
                if darwin_swarm_route is not None or darwin_swarm_budget is not None:
                    from wairu.sessions.darwin_swarm import prepare_headless_darwin_swarm

                    darwin_swarm_scope = await prepare_headless_darwin_swarm(
                        llmcore, darwin_recording.writer, route, {**darwin_swarm_scope, **(darwin_nested_swarm_scope or {})},
                        selector=darwin_swarm_route, budget=darwin_swarm_budget,
                    )
                if darwin_swarm_scope and (darwin_swarm_scope.get("worktree_grants") or swarm_roles
                                          or darwin_swarm_scope.get("nested_reviewers")):
                    darwin_swarm_scope = await asyncio.to_thread(
                        prepare_headless_swarm_scope, llmcore, runtime, darwin_recording.writer.journal,
                        darwin_recording.writer.workspace, darwin_swarm_scope, swarm_darwin_config, swarm_roles,
                    )
                from wairu.sessions.darwin_swarm_reports import admit_swarm_report_context

                admit_swarm_report_context(recorded_config, darwin_swarm_scope)
                await darwin_recording.open({
                    **(darwin_opening or {}), "prompt": prompt, "attachments": attachments,
                    "request_guidance": request_guidance, "darwin_config": recorded_config,
                    "verifier_arguments": darwin_verifier, "effort": route_options.get("effort"),
                    "listed_effort": route_options.get("listed_effort", False), "isolated_key": key_from_dotenv is not None,
                    **({"headless_tool_scope": tool_scope} if tool_scope is not None else {}),
                    **({PARENT_SPEND: parent_scope} if parent_scope is not None else {}),
                    **({"local_hook_recovery": True} if recover_hooks else {}),
                    **({"response_contract": answer_contract.record} if answer_contract else {}),
                    **({DARWIN_FINDINGS: darwin_findings} if darwin_findings is not None else {}),
                    **({"swarm_scope": darwin_swarm_scope, "swarm_session_id": session_id,
                        "llmcore_bootstrap": darwin_launch_defaults}
                       if darwin_swarm_scope is not None else {}),
                    **({"private_council_scope": council_scope, "private_council_deadline": council_expires}
                       if council_scope is not None else {}),
                }, route, darwin_limits.timeout_seconds if darwin_limits is not None else None,
                    version=version)
                print(f"Recorded Darwin turn {darwin_recording.writer.id}", file=sys.stderr, flush=True)
                if stream:
                    stream.turn_id = darwin_recording.writer.id
                    from wairu.sessions.turn_pausing import SHARED_DARWIN_PAUSE

                    stream.emit("turn.opened", engine="darwin",
                                **({"headless_questions": True} if darwin_recording.opening.get("darwin_questions") else {}),
                                **({"headless_pause": True} if darwin_recording.opening.get(SHARED_DARWIN_PAUSE) else {}))
            if PARENT_SPEND in darwin_recording.opening:
                parent_spend = await asyncio.to_thread(
                    DarwinParentSpending, llmcore, darwin_recording, provider=provider, model=model,
                    stream=bool(headless_stream_decision_limit(darwin_recording.opening["darwin_config"])),
                )
                await parent_spend.bind_schedule()
            if recorder is not None:
                from wairu.sessions.trace_catalog import index_capture

                await asyncio.to_thread(index_capture, darwin_recording.writer, recorder.path, recorder)
            if darwin_recording.paused is not None:
                from wairu.cli.commands.print_darwin_recorded import resume_headless_darwin_pause

                await resume_headless_darwin_pause(darwin_recording, stream)
            darwin_session_start = darwin_recording.extra.get("session_start") is None
            if darwin_session_start:
                await darwin_recording.checkpoint(session_id=session_id, extra={"session_start": "started"})
        if not opening_preview and hooks is not None and (receipts is None or receipts.session_hook is None) and darwin_session_start:
            if receipts:
                await receipts.add("session_hook.started", "")
            await asyncio.to_thread(hooks.run_session_start, session_id)
            if receipts:
                await receipts.add("session_hook.settled", "")
        registry, tools = await _load_tools(llmcore, session_id, plugin_config=plugin_config,
                                            **({"start_session": False} if opening_preview or not darwin_session_start else {}))
        if darwin_recording is not None and darwin_recording.headless_grouped_patches:
            from wairu.sessions.batch_patch import headless_patch_tool

            if patch_tool := headless_patch_tool(tools, Path(darwin_recording.writer.workspace),
                                                approval_callback, persona_tool_allow):
                tools = [*tools, patch_tool]
        if darwin_recording is not None and darwin_session_start:
            await darwin_recording.checkpoint(session_id=session_id, extra={"session_start": "settled"})

        if darwin_recording is not None and (scope := darwin_recording.opening.get("private_council_scope")):
            if council_source is None:
                from wairu.cli.commands.print_council import restore_print_darwin_council

                council_source = await asyncio.to_thread(
                    restore_print_darwin_council, llmcore, runtime, darwin_recording, council_settings or {},
                    capture=council_capture,
                )
            from wairu.plugins.council_consult import LocalCouncilConsult

            tools = [*tools, *LocalCouncilConsult.recovery_catalog(scope).get_tool_definitions()]

        if darwin_recording is not None:
            opening = darwin_recording.opening
        else:
            opening = receipts.opened if receipts else opening_preview
        swarm_scope = (opening or {}).get("swarm_scope")
        darwin_swarm = None
        if darwin_recording is not None and swarm_scope is not None:
            from wairu.sessions.darwin_swarm import DarwinSwarm

            dispatcher = ToolDispatcher(llmcore, session_id, provider=provider, model=model, tools=tools,
                                        tool_allow=persona_tool_allow, coding_loop=True)
            source = await _bind_headless_swarm(
                registry, dispatcher, provider, model, swarm_scope, darwin_recording.writer.journal,
                runtime, worker_capture, stream,
            )
            if worker_capture is not None and source.plugin.buffered_worker_store() is None:
                raise ValueError("Worker tracing requires a persistent session store with native feedback recording.")
            darwin_swarm = DarwinSwarm(source, FlyDarwinRoute.from_extra(darwin_recording.opening),
                                      show_default_route="worker_default" in swarm_scope)
            [definition] = source.get_tool_definitions()
            tools = [*tools, definition]
            from wairu.sessions.darwin_swarm_reports import READ_SWARM_REPORT, DarwinSwarmReports, swarm_report_context_limit

            if swarm_report_context_limit(opening["darwin_config"]):
                if any(tool.name == READ_SWARM_REPORT for tool in tools):
                    raise ValueError("A plugin conflicts with the recorded Darwin Swarm report reader.")
                tools.append(DarwinSwarmReports(darwin_recording, can_read=True).definition())

        # W3: catalog the loaded tools ([wairu.grimoire.tool_policy] applied
        # before rune creation) so both engines enforce the same policy.
        # Archived roles refer to canonical plugin runes. Keep the earlier
        # catalog for recorded turns that were opened without role grants.
        rune_catalog = _build_rune_catalog(
            runtime, grimoire_config or {}, tools,
            plugin_names=bool(swarm_scope and swarm_scope.get("worker_role_bindings")),
        )
        if darwin_swarm is not None and darwin_swarm.source.review_readers:
            await asyncio.to_thread(darwin_swarm.source.review_scope)

        # A Darwin setup failure can fall through to Lite. Once the cycle
        # runs, its outcome ends the turn because tools may have executed.
        if engine == "darwin":
            from wairu.workspace_instructions import workspace_guidance_as_context

            handled, exit_code = await _run_headless_darwin(
                llmcore=llmcore,
                session_id=session_id,
                prompt=prompt,
                provider=provider,
                model=model,
                tools=tools,
                approval_callback=approval_callback,
                hooks=hooks,
                moderation=moderation,
                darwin_config=darwin_config or {},
                output_format=output_format,
                attachments=attachments,
                rune_catalog=rune_catalog,
                persona_tool_allow=persona_tool_allow,
                stream=stream,
                effort=route_options.get("effort"),
                listed_effort=route_options.get("listed_effort", False),
                pin_route=key_from_dotenv is not None or darwin_recording is not None or answer_contract is not None,
                limits=darwin_limits,
                recorder=recorder,
                initial_context=workspace_guidance_as_context(request_guidance) if request_guidance else "",
                **({"verifier_arguments": darwin_verifier} if darwin_verifier is not None else {}),
                **({"recording": darwin_recording} if darwin_recording is not None else {}),
                **({"parent_spend": parent_spend} if parent_spend is not None else {}),
                **({"response_contract": answer_contract} if answer_contract is not None else {}),
                **({"swarm": darwin_swarm, "swarm_retry": swarm_retry} if darwin_swarm is not None else {}),
                **({"private_council": council_source} if council_source is not None and darwin_recording is not None else {}),
            )
            if handled:
                return exit_code

        check_opening = receipts.opened if receipts else opening_preview or {}
        command = check_opening.get("required_check")
        check_tail_lines = check_opening.get("required_check_tail_lines")
        check_timeout = check_opening.get("required_check_timeout")
        scoped_verifier = check_opening.get("verifier_only_run_command") is True
        check_guidance = (reserved_check_guidance(receipts.admitted_tool_round_limit - receipts.check_round_reserved)
                          if receipts and receipts.opened.get("reserved_check_guidance") is True else None)
        saved_prompt = receipts.headless_prompt if receipts else None
        prompt_profile = receipts.opened.get("headless_prompt_version") if receipts else None
        native_tools = native_tool_feedback_supported(llmcore, tool_role)
        tools_for_prompt = [] if native_tools and not max_tool_rounds else tools
        workflow_scope = receipts.opened.get("spec_workflow_scope") if receipts else None
        if workflow_scope is not None:
            from wairu.spec_scope import scope_tool_allowed

            tools_for_prompt = [definition for definition in tools_for_prompt
                                if scope_tool_allowed(workflow_scope, definition.name)]
        if persona_tool_allow is not None:
            tools_for_prompt = [td for td in tools_for_prompt if td.name in persona_tool_allow]
        if tool_scope is not None:
            tools_for_prompt = [td for td in tools_for_prompt if td.name in tool_scope]
        if focus := check_opening.get("headless_repair_focus"):
            from wairu.sessions.repair_focus import focus_tools

            tools_for_prompt = [td for td in tools_for_prompt if td.name in focus_tools(focus)]
        if tool_catalog_permission is not None:
            tools_for_prompt = [td for td in tools_for_prompt
                                if tool_catalog_permission(rune_catalog.inspect_policy(td) if rune_catalog else td)]
        recall = None
        if not opening_preview and draft_context is None and (
            (prompt_profile in HEADLESS_RECALL_PROMPT_VERSIONS and saved_prompt is None)
            or (receipts is None and (plugin_config or {}).get("memory", {}).get("long_term") is True)
        ):
            recall = await _headless_recall(registry, prompt)
        if prompt_profile and saved_prompt is None:
            tools_text = _headless_tools_prompt(runtime, tools_for_prompt, native=native_tools)
            saved_prompt = capture_headless_prompt(
                runtime, tools_text, command, response_schema, recall=recall,
                checkpoint=("check_after_rounds" in receipts.opened and "check_checkpoint_command" not in receipts.opened),
                check_tail_lines=check_tail_lines, check_timeout=check_timeout,
                check_guidance=check_guidance, scoped_verifier=scoped_verifier,
                required_findings=receipts.opened.get("required_findings"),
            )
        continuation = saved_prompt["spells"]["continuation"]["text"] if saved_prompt else runtime.render(CONTINUATION_SPELL)
        publishes_frames = bool(stream and stream.publishes_frames)
        dispatcher = ToolDispatcher(
            llmcore,
            session_id,
            provider=provider,
            model=model,
            tools=tools,
            sources=mcp_sources,
            local_skills=True,
            skilldocs=runtime.skilldocs,
            approval_callback=approval_callback,
            tool_catalog_permission=tool_catalog_permission,
            # Single-turn mode: feed denials back so the model can still
            # produce a final answer within this turn (REPL semantics).
            defer_pending_approvals=False,
            # F3: [wairu.hooks] pre/post-tool commands (None = disabled).
            hooks=hooks,
            # R-2: [wairu.protocol] tool_role guard ("auto" default).
            tool_role=tool_role,
            coding_loop=coding_loop,
            tool_schema_budget=tool_schema_budget,
            tool_schema_eager=tool_schema_eager,
            tool_search_exact_names=tool_search_exact_names,
            max_tool_rounds=max_tool_rounds,
            tool_limit_synthesis=True,
            stream_tools=bool(publishes_frames and receipts and receipts.opened.get("output_limit_redraft")),
            stream_text=stream_text,
            stream_idle_seconds=stream_idle_seconds,
            keep_coding_journal_open=keep_coding_journal_open,
            **({"on_stream_preview": stream.token}
               if publishes_frames and receipts and not moderation and not response_schema else {}),
            **({"on_token": stream.token} if publishes_frames and not receipts and not moderation and not response_schema else {}),
            **({"on_tool_activity": partial(stream.tool_activity, progress_only=receipts is not None)} if stream else {}),
            recorder=recorder,
            # SF-1: [wairu.moderation] guard (None = disabled, the default).
            moderation=moderation,
            # Answer the user directly with the tool results — the default
            # fly continuation ("...say GOAL_COMPLETE") makes some models emit
            # ONLY the completion token instead of the actual answer.
            continuation_instruction=continuation,
            # W3: catalog policy stamping (rune-carried, same as darwin).
            rune_catalog=rune_catalog,
            # W4: the configured persona default's allowlist restricts the
            # lite headless path too (hidden from the model AND blocked at
            # dispatch), matching the darwin handler's persona gate.
            tool_allow=persona_tool_allow,
            tool_scope=tool_scope,
            program_config=program_config,
            **enrollment,
        )
        if stream and receipts:
            dispatcher.start_shell_output = stream.start_shell_output
            dispatcher.observe_foreground_shell = stream.foreground_shell_progress

        try:
            if council_source is not None:
                dispatcher.add_source(council_source)
            if swarm_scope:
                swarm_source = await _bind_headless_swarm(
                    registry, dispatcher, provider, model, swarm_scope,
                    receipts.journal if receipts else default_journal(), runtime, worker_capture, stream,
                )
                if swarm_source.review_readers or (
                    tool_scope is not None and "agent_swarm" in tool_scope and not swarm_scope.get("worktree_grants")
                ):
                    readers, _ = await asyncio.to_thread(swarm_source.review_scope)
                    if not readers:
                        raise UnsettledTurn(
                            "contract_changed", "A headless Lite Swarm needs a workspace reader allowed by "
                                                "--tool-scope, the persona and [wairu.subagents].allow_tools, "
                                                "or granted independently with --swarm-readers.",
                        )
                dispatcher.add_source(swarm_source)
            admit_tasks = receipts is not None and receipts.headless_task_profile and receipts.headless_prompt is None
            task_policy = (dispatcher.recorded_task_policy()
                           if admit_tasks and max_tool_rounds and workflow_scope is None else None)
            if draft_context is not None and saved_prompt is not None:
                from wairu.cli.context_preview import capture_opening_draft

                recall_enabled = prompt_profile in HEADLESS_RECALL_PROMPT_VERSIONS
                await capture_opening_draft(
                    draft_context, dispatcher, llmcore, registry, receipts, prompt, headless_prompt_text(saved_prompt),
                    enrollment=enrollment, swarm_scope=swarm_scope, provider=provider, model=model,
                    attachments=attachments, guidance=request_guidance, recall=recall_enabled,
                    durable_tasks=task_policy is not None,
                )
                if recall_enabled:
                    saved_prompt = with_headless_recall(saved_prompt, await _headless_recall(registry, prompt))
            if admit_tasks:
                saved_prompt = {**saved_prompt, "version": prompt_profile, "task_policy": task_policy}
            if receipts and receipts.headless_program:
                if program_config is None:
                    raise UnsettledTurn("contract_changed", "Resume with the original headless program policy")
                if receipts.program_admission is None:
                    profile = await dispatcher.program_admission(receipts.workspace)
                    await receipts.add("program.admitted", "", profile=profile)
            system_prompt = (headless_prompt_text(saved_prompt) if saved_prompt else
                             _build_system_prompt(runtime, tools_for_prompt, native=native_tools))
            if saved_prompt is None and command is not None:
                fallback_command = verifier_prompt_command(command, check_tail_lines, check_timeout, scoped=scoped_verifier)
                if check_guidance:
                    fallback_command = f"{fallback_command}\n\n{check_guidance}"
                system_prompt += "\n\n" + runtime.render(CHECK_SPELL, command=fallback_command)
            response_options = {}
            if response_schema:
                if saved_prompt is None:
                    system_prompt += "\n\n" + runtime.render(SCHEMA_SPELL, schema=response_schema.text)
                repair = saved_prompt["spells"]["repair"]["text"] if saved_prompt else runtime.render(REPAIR_SPELL)
                response_options = {
                    "response_schema": response_schema,
                    "response_repair_instruction": repair,
                    **({"native_response_repair": True} if native_response_repair else {}),
                }
            if saved_prompt is None and recall and recall[0]:
                system_prompt += "\n\n" + recall[0]
            if opening_preview:
                from wairu.cli.context_preview import show_opening_context

                if opening_preview["recall"]:
                    from wairu.long_term_memory import preview_memory_from_registry

                    memory = await preview_memory_from_registry(registry, prompt)
                    opening_preview["recall_preview"] = memory.report("system_prompt")
                    if memory.block:
                        system_prompt += "\n\n" + memory.block
                return await show_opening_context(
                    dispatcher, llmcore, prompt, system_prompt, opening_preview, provider=provider, model=model,
                    effort=preview_effort, attachments=attachments,
                    guidance=request_guidance, output_format=output_format, stream=stream, direct=direct_route,
                )
            from wairu.sessions.turn_steering import SteeringAdvanced

            if receipts and receipts.steering_enabled and not dispatcher.supports_attached_steering():
                raise UnsettledTurn("contract_changed", "This recorded headless turn requires native operator guidance")
            if receipts and receipts.paused:
                await resume_paused_turn(receipts)
                if recorder:
                    recorder.receipt("turn.resumed", receipts.tail)
            if receipts and saved_prompt is not None and receipts.headless_prompt is None:
                await receipts.add(HEADLESS_PROMPT_EVENT, "", **saved_prompt)
            last_conflict = None
            with dispatcher.recorded_capacity(capacity) if capacity is not None else nullcontext():
                while True:
                    turn = await dispatcher.run_turn(
                        prompt, system_prompt, attachments=attachments,
                        **({"receipts": receipts} if receipts else {}),
                        **({"request_guidance": request_guidance} if request_guidance else {}),
                        **({"swarm_retry": swarm_retry} if swarm_retry else {}),
                        **route_options,
                        **response_options,
                    )
                    try:
                        return await _publish_headless_result(
                            turn, receipts, llmcore, session_id, dispatcher.session_id,
                            response_schema=response_schema, output_format=output_format, stream=stream, config=config,
                        )
                    except SteeringAdvanced as exc:
                        if last_conflict == receipts.tail:
                            raise UnsettledTurn("steering_boundary", "The queued correction awaits a usable model step") from exc
                        last_conflict = receipts.tail
        except (UnsettledTurn, CancellationQueued, HeadlessPauseQueued):
            raise
        except Exception as e:
            if stream is not None:
                from llmcore.exceptions import ContextLengthError

                if isinstance(e, ContextLengthError):
                    stream.emit("model.context_limit", attempt_at=stream.attempt, **{
                        key: value for key, value in (("limit_tokens", e.limit), ("reported_tokens", e.actual))
                        if type(value) is int and 0 < value < 2**63
                    })
            logger.exception("Headless turn failed")
            print(f"Error: {e}", file=sys.stderr)
            return EXIT_PROVIDER_UNAVAILABLE if _is_provider_error(e) else EXIT_FATAL

    finally:
        if mcp_sources:
            await asyncio.gather(*(source.close() for source in mcp_sources), return_exceptions=True)
        if registry is not None:
            try:
                if not opening_preview:
                    await registry.notify_session_end(session_id)
                await registry.shutdown()
            except Exception as e:
                logger.debug("Headless plugin shutdown error: %s", e)
        try:
            await llmcore.close()
        except Exception as e:
            logger.debug("Headless llmcore close error (safe to ignore): %s", e)


async def _recover_headless_locally(
    receipts, config, provider, model, saved_route, session_id, *, response_schema, recorder, output_format, stream,
):
    from wairu.sessions.recorded_answer import (
        has_recoverable_answer_draft, recorded_answer_attempt, recover_recorded_answer,
    )

    if (attempt := recorded_answer_attempt(receipts)) is None:
        return None
    if (len(receipts.findings_repairs) < receipts.opened.get("findings_repair_limit", 0)
            and attempt["step"] not in receipts.steps):
        # An unclassified draft may still need a correction. Adopt it through the loop.
        return None
    if attempt["step"] in receipts.steps and receipts.opened.get("findings_repair_limit"):
        from wairu.sessions.turn_findings import read_findings_repair

        if await asyncio.to_thread(read_findings_repair, receipts):
            return None

    from llmcore.api import LLMCore

    from wairu.credentials import first_missing_provider_credential
    from wairu.sessions.coding_archive import session_store_client
    from wairu.sessions.turn_steering import SteeringAdvanced

    if not (getattr(LLMCore, "supports_saved_text_streams", False)
            and getattr(LLMCore, "supports_optional_default_provider", False)
            and getattr(LLMCore, "supports_scoped_provider_startup", False)):
        return None
    pool = receipts.pool
    instances = [offer["instance"] for offer in pool.offers] if pool is not None else [provider]
    retained_reply = bool(
        attempt["completion"].get("spend") and await asyncio.to_thread(has_recoverable_answer_draft, receipts)
    )
    if not retained_reply and not await asyncio.to_thread(
        first_missing_provider_credential, SimpleNamespace(config_path=config), instances,
    ):
        return None
    route = None if pool is not None else {"provider": provider, "model": model}
    async with session_store_client(config, route=route) as store:
        if pool is not None and contract_digest({"routing": store.config.get("routing", {})}) != pool.policy:
            raise UnsettledTurn("contract_changed", "The guarded pool routing policy changed")
        if saved_route is not None and provider_config_scope(store, provider) != saved_route.scope:
            raise UnsettledTurn(
                "contract_changed", f"The saved provider configuration changed. Restore the original settings for "
                f"{provider} before resuming this turn.",
            )
        was_settled = attempt["step"] in receipts.steps
        recovered = await recover_recorded_answer(store, receipts, attempt, session_id,
                                                 provider=provider_instance_name(provider), model=model,
                                                 retained_reply=retained_reply)
        if recovered is None:
            return None
        outcome, check_charge = recovered
        if recorder:
            from wairu.sessions.trace_catalog import index_capture

            await asyncio.to_thread(index_capture, receipts, recorder.path, recorder)
            if not was_settled:
                recorder.receipt("attempt.reconciled", receipts.step_sequences[attempt["step"]])
        try:
            return await _publish_headless_result(
                outcome, receipts, store, session_id, session_id,
                response_schema=response_schema, output_format=output_format, stream=stream, check_charge=check_charge,
                config=config,
            )
        except SteeringAdvanced:
            return None


async def _publish_headless_result(
    turn, receipts, llmcore, session_id, usage_session, *, response_schema, output_format, stream, config=None,
    check_charge=None,
):
    from wairu.repl.session import clean_assistant_text

    if receipts and receipts.local_stall_at is not None:
        return await _finish_headless_stall(receipts, output_format, stream, config=config)
    if response_schema and turn.structured_output is None:
        raise ValueError("The structured turn produced no validated outcome")
    text = turn.response_text.strip() if turn.response_text else ""
    answer = turn.structured_output or {"response": clean_assistant_text(text)}
    payload = {
        **answer,
        "engine": "lite",
        **({"tool_stop": turn.tool_stop} if turn.tool_stop else {}),
        **({"output_truncated": True} if turn.output_truncated else {}),
        **({"tool_round_limit_reached": turn.tool_round_limit_reached} if turn.tool_round_limit_reached else {}),
    }
    if output_format in ("json", "jsonl") or receipts or response_schema:
        tokens_used = None
        if receipts:
            from wairu.sessions.turn_usage import settled_model_tokens

            try:
                with receipts.journal.transaction() as db:
                    db.execute("BEGIN")
                    tokens_used = settled_model_tokens(db, receipts)
            except UnsettledTurn:
                raise
            except (OSError, ValueError, sqlite3.Error) as exc:
                if receipts.budget_id:
                    raise UnsettledTurn("budget_unconfirmed", "A model step has no matching within-budget settlement") from exc
                raise
        source = "settled_requests" if tokens_used is not None else "saved_session"
        payload.update({
            "session_id": session_id,
            "turns": 1,
            "tokens_used": tokens_used if tokens_used is not None else await _tokens_used(llmcore, usage_session),
            **({"tokens_used_source": source} if receipts else {}),
            "tool_calls": _summarize_tool_calls(turn),
            **({"truncated_tool_stream": True} if receipts and receipts.truncated_tool_stream else {}),
        })
        if receipts:
            if (marker := verified_completion_evidence(receipts)) is not None \
                    and _tool_stop_code(turn.tool_stop) == EXIT_TOOL_STALLED \
                    and not turn.output_truncated and not receipts.truncated_tool_stream \
                    and not answer.get("response_validation", {}).get("reason"):
                payload["verified_completion"] = marker
            await _record_headless_result(receipts, payload, **({"check_charge": check_charge} if check_charge else {}))
    return _emit_headless(payload, output_format, stream, receipts=receipts, config=config,
                          empty_catalog_rejection=_empty_catalog_rejection(receipts))


async def _finish_headless_stall(receipts, output_format, stream, *, config=None):
    from wairu.sessions.turn_usage import settled_model_tokens

    stop = receipts.local_stall_at
    saved = [receipts.results[receipts.call_key(step, call["id"])]
             for step, proposal in sorted(receipts.steps.items()) for call in proposal["calls"]]
    turn = ToolTurnResult(tools_executed=[row["result"] for row in saved if row["executed"]],
                          pending_approvals=[row["pending"] for row in saved if row.get("pending")])
    with receipts.journal.transaction() as db:
        db.execute("BEGIN")
        tokens_used = settled_model_tokens(db, receipts)
    reason = receipts.tool_stall.get("reason", TOOL_STALLED)
    payload = {
        "response": stalled_tool_response(reason, ""), "session_id": f"headless-{receipts.id}",
        "engine": "lite", "turns": 1, "tokens_used": tokens_used if tokens_used is not None else 0,
        "tokens_used_source": "settled_requests" if tokens_used is not None else "unavailable",
        "tool_calls": _summarize_tool_calls(turn), "tool_stop": reason, "local_tool_stop_at": stop,
    }
    if limit := receipts.tool_round_limit_reached:
        payload["tool_round_limit_reached"] = limit
    if receipts.truncated_tool_stream:
        payload.update(truncated_tool_stream=True, output_truncated=True)
    await _record_headless_result(receipts, payload)
    return _emit_headless(payload, output_format, stream, receipts=receipts, config=config)


def _provider_retry_offer(receipts) -> dict[str, str | int] | None:
    """Offer a native provider resend for an unsettled headless turn.

    Reuses the authoritative workspace snapshot and the existing
    owner-resend predicate so every surface shares one decision.  This is
    an offer only: nothing here retries, alters eligibility, or covers an
    active turn, a saved reply, or an ineligible recovery state.
    """
    if receipts is None:
        return None
    try:
        from wairu.sessions.turn_recovery import read_turn_recovery, resend_cursor

        snapshot = read_turn_recovery(receipts.journal, receipts.workspace, receipts.id)
        cursor = resend_cursor(snapshot or {})
    except (ValueError, OSError, sqlite3.Error):
        # UninitializedJournal is a ValueError; a missing turn raises ValueError.
        logger.debug("Recovery offer lookup failed after the unsettled turn")
        return None
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 1:
        return None
    return {"action": "retry_provider", "through_seq": cursor}


def _provider_retry_hint(turn_id, through_seq: int) -> str:
    """Human-readable owner command for the offered provider resend."""
    return (
        f"To retry the provider at this boundary, run with the same profile:\n"
        f"  wairu --resume-turn {turn_id} --retry-provider-at {through_seq}\n"
        f"Resending may incur a second provider charge."
    )


def _failed_check_repair_offer(receipts: CodingReceipts, config: Path | None) -> dict[str, Any] | None:
    """Project the same admitted repair source used by turn recovery and repair."""
    from wairu.sessions.headless_repair import repair_source_in

    try:
        with receipts.journal.transaction() as db:
            db.execute("BEGIN")
            source = repair_source_in(db, receipts)
    except (OSError, ValueError, sqlite3.Error):
        logger.debug("Repair offer lookup failed after the required check")
        return None
    if source is None:
        return None
    command = ["wairu", *(["--config", str(config)] if config is not None else []),
               "turn", "repair", source["turn_id"]]
    return {"action": "repair", "source": source, "command": command, "plan_command": [*command, "--plan"]}


async def _record_headless_result(receipts, payload, *, check_charge=None):
    from wairu.sessions.turn_steering import require_steering_drained

    payload["turn_id"] = receipts.id
    payload.update(receipts.question_markers)
    if receipts.budget_id:
        payload["budget_id"] = receipts.budget_id
    if receipts.pool_name:
        payload["pool"] = receipts.pool_name
    payload.update(await required_check_completion(receipts))
    if check := payload.get("required_check"):
        if check["status"] != "passed" and payload.pop("verified_completion", None):
            reason = receipts.tool_stall.get("reason", TOOL_STALLED)
            final_step = receipts.steps[max(receipts.steps)]
            payload["response"] = stalled_tool_response(reason, final_step["text"])
        item = receipts.opened.get("spec_workflow_scope", {}).get("verification_item", {})
        if item.get("completion_freshness") is True:
            from wairu.spec_verification import observe_spec_completion

            payload["spec_verification"] = await asyncio.to_thread(observe_spec_completion, receipts, check)
    if "required_edit_paths" in receipts.opened:
        payload.update(await asyncio.to_thread(required_edit_completion, receipts))
    if "required_findings" in receipts.opened:
        from wairu.sessions.turn_findings import corrected_findings_answer, read_required_turn_findings

        if receipts.findings_repairs and not (receipts.response_schema or payload.get("tool_stop") or payload.get("output_truncated")):
            final_step = max(receipts.steps)
            payload["response"] = corrected_findings_answer(receipts, final_step, payload["response"])
        payload["required_findings"] = await asyncio.to_thread(read_required_turn_findings, receipts, payload)
    if "findings_repair_limit" in receipts.opened:
        payload["findings_repair_attempts"] = len(receipts.findings_repairs)

    def verify(db):
        if receipts.steering_enabled:
            require_steering_drained(db, receipts)
        if check_charge is not None:
            check_charge(db)

    await receipts.add("turn.closed", "", before_insert=verify if receipts.steering_enabled or check_charge else None,
                       **payload)


def _empty_catalog_rejection(receipts) -> bool:
    """Whether the terminal saved step is a verified tools-disabled rejection.

    The journal's turn.closed validator derives the durable TOOL_REJECTED
    stop from the typed final rejected step; this inspects the same saved
    receipt (exact issue code, zero callable tools, and the deterministic
    host diagnostic) so the CLI can prefer the required-check exit code
    where the command emits its result, without changing the closed format.
    """
    if receipts is None:
        return False
    from wairu.sessions.tool_dispatch import _TOOLS_DISABLED_REJECTION_DIAGNOSTIC

    step = receipts.steps.get(max(receipts.steps, default=-1), {})
    rejection = step.get("tool_rejection")
    issue = rejection.get("issue") if isinstance(rejection, dict) else None
    return (
        isinstance(rejection, dict)
        and rejection.get("reason") == "rejected"
        and rejection.get("repair") is False
        and isinstance(issue, dict)
        and issue.get("code") == "unadvertised_tool"
        and not step.get("calls")
        and step.get("text") == _TOOLS_DISABLED_REJECTION_DIAGNOSTIC
    )


def render_headless_response(payload: dict[str, Any]) -> None:
    response = payload.get("response")
    if response is None or payload.get("response_validation", {}).get("status") == "invalid_response":
        return
    print(response)
    if limit := payload.get("tool_round_limit_reached"):
        print(tool_limit_notice(limit), file=sys.stderr)
    turn_id = payload.get("turn_id")
    if payload.get("tool_stop") in TOOL_STALL_CONTINUATIONS and isinstance(turn_id, str):
        try:
            coordinate = uuid.UUID(turn_id).hex
        except ValueError:
            return
        print(f"Saved tool results · wairu trace loops --turn {coordinate} --tree", file=sys.stderr)


def _emit_headless(
    payload: dict[str, Any], output_format: str, stream: HeadlessJsonl | None = None,
    *, empty_catalog_rejection: bool = False, receipts: CodingReceipts | None = None, config: Path | None = None,
) -> int:
    from wairu.spec_verification import spec_completion_failed, spec_completion_notices
    from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE, coverage_notices
    from wairu.sessions.required_edits import EXIT_REQUIRED_EDIT_MISSING, required_edit_notice
    from wairu.sessions.turn_findings import EXIT_REQUIRED_FINDINGS_MISSING

    validation = payload.get("response_validation", {})
    invalid = validation.get("status") == "invalid_response"
    if invalid:
        print(f"Response validation failed ({validation['reason']})", file=sys.stderr)
    check = payload.get("required_check")
    edits = payload.get("required_edits")
    missing_edits = edits and edits["status"] == "missing"
    if missing_edits:
        print(required_edit_notice(edits), file=sys.stderr)
    findings = payload.get("required_findings")
    missing_findings = findings and findings["status"] != "verified"
    if missing_findings:
        print(f"Required findings incomplete ({findings['verified']}/{findings['required']} verified).", file=sys.stderr)
    if output_format == "text":
        for notice in coverage_notices(payload.get(SWARM_REPORT_COVERAGE)):
            print(notice, file=sys.stderr)
    spec_check = payload.get("spec_verification")
    if check and (check["status"] != "passed" or check.get("reconfirmed_edit_inputs")):
        detail = (required_check_summary(check) if check.get("unconfirmed_edit_inputs") or check.get("reconfirmed_edit_inputs")
                  else check["status"].replace("_", " "))
        print(f"Required shell check {detail}.", file=sys.stderr)
        if (receipts is not None and check["status"] in {"failed", "timed_out"}
                and (offer := _failed_check_repair_offer(receipts, config)) is not None):
            payload = {**payload, "recovery": offer}
            if output_format == "text":
                from wairu.cli.headless_repair import print_repair_offer

                print_repair_offer(offer)
    if spec_check is not None:
        for notice in spec_completion_notices(spec_check, show_tasks=output_format == "text",
                                              show_verdict=not check or check["status"] == "passed"):
            print(notice, file=sys.stderr)
    empty_response = (
        payload.get("engine") == "lite" and "response_validation" not in payload
        and not payload.get("tool_stop") and not payload.get("output_truncated")
        and isinstance(response := payload.get("response"), str) and not response.strip()
    )
    if empty_response:
        payload = {**payload, "completion_issue": "empty_response"}
        print("The model returned no visible response. The answer is incomplete.", file=sys.stderr)
    if stream:
        stream.payload = payload
    elif output_format == "json":
        print(json.dumps(payload, ensure_ascii=False))
    else:
        render_headless_response(payload)
    if invalid:
        return EXIT_INVALID_RESPONSE
    if payload.get("output_truncated"):
        print(TRUNCATED_TOOL_NOTICE if payload.get("truncated_tool_stream") else OUTPUT_LIMIT_NOTICE, file=sys.stderr)
        return EXIT_OUTPUT_TRUNCATED
    stop_code = _tool_stop_code(payload.get("tool_stop"))
    if stop_code == EXIT_TOOL_STALLED and _verified_completion(payload):
        stop_code = EXIT_OK
    if stop_code == EXIT_TOOL_REJECTED and empty_catalog_rejection and check and check["status"] == "failed":
        return EXIT_REQUIRED_CHECK_FAILED
    if stop_code == EXIT_OK and missing_edits:
        return EXIT_REQUIRED_EDIT_MISSING
    if stop_code == EXIT_OK and (spec_completion_failed(spec_check) or (check and check["status"] != "passed")):
        return EXIT_REQUIRED_CHECK_FAILED
    if empty_response:
        return EXIT_OUTPUT_TRUNCATED
    if stop_code == EXIT_OK and missing_findings:
        return EXIT_REQUIRED_FINDINGS_MISSING
    return stop_code


def _verified_completion(payload: dict[str, Any]) -> bool:
    """Whether a recorded stall-recovery marker authorizes a clean exit."""
    marker = payload.get("verified_completion")
    check = payload.get("required_check")
    return (isinstance(marker, dict) and isinstance(check, dict)
            and marker.get("status") == "passed" and check.get("status") == "passed"
            and type(marker.get("step")) is int and type(marker.get("stall_step")) is int
            and marker["step"] == marker["stall_step"] + 1
            and marker["step"] == check.get("step")
            and marker.get("result_sequence") == check.get("result_sequence")
            and marker.get("command_sha256") == check.get("command_sha256"))


def _tool_stop_code(stop: str | None) -> int:
    if stop == TOOL_SYNTHESIS_EMPTY:
        return EXIT_OUTPUT_TRUNCATED
    if stop == TOOL_REJECTED:
        return EXIT_TOOL_REJECTED
    return EXIT_TOOL_STALLED if stop else EXIT_OK


def _resolve_persona_tool_allow(early_config: Optional[dict[str, Any]]) -> Optional[list[str]]:
    """Resolve the ``[wairu.persona]`` default's tool allowlist (W4).

    Headless has no interactive persona switching; the configured DEFAULT
    persona (if any) restricts the toolset exactly as it would in fly/REPL.
    Best-effort: a missing/bad persona warns and applies no restriction —
    matching the other surfaces' fail-soft persona resolution.
    """
    try:
        from wairu.personas import default_persona_name, resolve_persona

        config = early_config or {}
        name = default_persona_name(config)
        if not name:
            return None
        profile = resolve_persona(name, config)
        allow = getattr(profile, "tool_allow", None)
        return list(allow) if allow is not None else None
    except Exception as e:
        logger.warning("Headless persona resolution failed (%s) — no restriction", e)
        return None


def _build_rune_catalog(
    runtime: Any, grimoire_config: dict[str, Any], tools: list[Any], *, plugin_names: bool = False,
) -> Optional[Any]:
    """Catalog the headless toolset through the RuneCatalog (W3).

    Applies ``[wairu.grimoire.tool_policy]`` overrides before rune creation
    so both the lite dispatcher and the darwin bridge enforce the same
    policy.  Best-effort: a failure degrades to pass-through policy.
    """
    try:
        from wairu.plugins.rune_catalog import RuneCatalog

        catalog = RuneCatalog(
            runtime,
            tool_policy=grimoire_config.get("tool_policy"),
            rune_id_prefix=str(grimoire_config.get("rune_id_prefix") or "wairu/plugins"),
            tool_tags=[str(item) for item in grimoire_config.get("tool_tags", []) or []],
            overwrite=bool(grimoire_config.get("overwrite_plugin_runes", True)),
            register_runes=grimoire_config.get("register_plugin_tools", True) is not False,
        )
        if plugin_names:
            from itertools import groupby

            from wairu.plugins.base import WairuPlugin

            def origin(definition):
                plugin = getattr(definition.handler, "__self__", None)
                return (plugin.name, plugin.version) if isinstance(plugin, WairuPlugin) else ("wairu", "1.0.0")

            for (name, version), entries in groupby(tools, key=origin):
                catalog.register_plugin(name, entries, version=version)
        elif tools:
            catalog.register_plugin("wairu", tools)
        return catalog
    except Exception as e:
        logger.warning("Headless rune catalog skipped (pass-through policy): %s", e)
        return None


def _resolve_headless_engine(engine: str, prompt: str) -> str:
    """Resolve the effective engine for a headless turn (``lite`` or ``darwin``).

    ``lite``/``darwin`` pass through.  ``auto`` consults the F5 router
    classifier (best-effort): a ``complex`` classification routes to darwin,
    everything else (and any classifier unavailability) stays lite — the safe,
    cheap default for unattended runs.
    """
    if engine != "auto":
        return "darwin" if engine == "darwin" else "lite"
    try:
        from wairu.router import build_router

        router = build_router({}, enabled_override=True)
        if router is None:
            return "lite"
        classification = router.classify(prompt)
        complexity = getattr(classification, "complexity", None)
        value = str(getattr(complexity, "value", complexity) or "")
        return "darwin" if value == "complex" else "lite"
    except Exception as e:
        logger.debug("Headless auto-routing unavailable (%s) — using lite", e)
        return "lite"


@contextmanager
def _observe_headless_sigint():
    """Recognize a signal without replacing asyncio.Runner's cancellation policy."""
    received = False
    previous = signal.getsignal(signal.SIGINT)

    def handle(signum, frame):
        nonlocal received
        received = True
        previous(signum, frame)

    def claim() -> bool:
        nonlocal received
        task = asyncio.current_task()
        if not received or task is None or task.cancelling() != 1:
            return False
        received = False
        task.uncancel()
        return True

    if threading.current_thread() is not threading.main_thread() or not callable(previous):
        yield claim
        return
    signal.signal(signal.SIGINT, handle)
    try:
        yield claim
    finally:
        signal.signal(signal.SIGINT, previous)


async def _run_headless_darwin(
    *,
    llmcore: Any,
    session_id: str,
    prompt: str,
    provider: Optional[str],
    model: Optional[str],
    tools: list[Any],
    approval_callback: ApprovalCallback,
    hooks: Optional[Any],
    moderation: Optional[Any],
    darwin_config: dict[str, Any],
    output_format: str,
    attachments: Optional[list[dict[str, Any]]],
    rune_catalog: Optional[Any] = None,
    persona_tool_allow: Optional[list[str]] = None,
    stream: HeadlessJsonl | None = None,
    effort: str | None = None,
    listed_effort: bool = False,
    pin_route: bool = False,
    limits: DarwinHeadlessLimits | None = None,
    recorder: TraceRecorder | None = None,
    initial_context: str = "",
    verifier_arguments: dict[str, Any] | None = None,
    recording: Any = None,
    response_contract: Any = None,
    swarm=None,
    swarm_retry=None,
    private_council=None,
    parent_spend=None,
) -> tuple[bool, int]:
    """Run one headless Darwin turn and print the result.

    JSON output carries ``terminal_mode`` — one of ``converged`` (native
    convergence), ``forced`` (the cycle forced an answer at the budget
    edge), ``fallback``, or ``error`` (W5: the historical ``grace`` mode is
    retired — llmcore's in-cycle forced finalize guarantees an answer on
    forced paths, so wairu no longer synthesizes one).

    Returns:
        ``(handled, exit_code)``. A started Darwin cycle is always handled.
        Setup failures without host limits return ``False`` so the caller can try Lite.
    """
    from wairu.repl.session import clean_assistant_text
    from wairu.sessions.darwin_check import DarwinCompletionCheck
    from wairu.sessions.darwin_verifier_job import pending_verifier_job, restore_verifier_job

    def announce_question(kind: str, **fields) -> None:
        if stream is not None:
            stream.emit(kind, **fields)
        elif kind.endswith(".requested"):
            print(f"Operator question. Run wairu turn question {recording.writer.id}",
                  file=sys.stderr, flush=True)
    from wairu.sessions.darwin_headless import (
        DarwinHeadlessResult,
        DarwinUnavailable,
        run_headless_darwin_turn,
    )
    from wairu.sessions.darwin_attempts import phase_input_limit
    from wairu.sessions.darwin_pause import DEFAULT_DARWIN_PAUSE_POLL_SECONDS, DarwinPauseMonitor, settle_darwin_pause
    from wairu.sessions.darwin_recording import snapshot_limits
    from wairu.sessions.darwin_state import DARWIN_FOREGROUND_OPTIONS, darwin_state_option
    from wairu.sessions.darwin_stream import (
        DARWIN_INTERRUPTED_MESSAGE,
        headless_native_prompt,
        tool_argument_feedback_enabled,
    )
    from wairu.sessions.trace_darwin import HOST_STOP_MESSAGES
    from wairu.sessions.turn_pausing import SHARED_DARWIN_PAUSE

    def _as_bool(value: Any, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return default

    from wairu.sessions.darwin_history import darwin_history_limits

    skip_validation = _as_bool(darwin_config.get("skip_validation"), default=True)
    try:
        argument_feedback = tool_argument_feedback_enabled(darwin_config)
        native_prompt = headless_native_prompt(darwin_config) if recording is None else None
        state_options = {
            name: True for name in DARWIN_FOREGROUND_OPTIONS
            if recording is None and darwin_state_option(darwin_config, name)
        }
        max_phase_input_tokens = phase_input_limit(darwin_config)
        history_limits = darwin_history_limits(darwin_config) if recording is None else None
        stall_synthesis = darwin_config.get("headless_synthesis_on_progress_stall", True)
        if type(stall_synthesis) is not bool:
            raise ValueError("[wairu.darwin].headless_synthesis_on_progress_stall must be a boolean.")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return True, EXIT_FATAL
    try:
        max_iterations = max(
            1, int(darwin_config.get("headless_max_iterations", darwin_config.get("repl_max_iterations", 10)))
        )
    except (TypeError, ValueError):
        max_iterations = 10
    check = None
    if verifier_arguments is not None:
        try:
            check = DarwinCompletionCheck(
                verifier_arguments, config=darwin_config, max_iterations=max_iterations,
                on_checkpoint=partial(stream.emit, "check.checkpoint_result") if stream is not None else None,
                test_policy=ShellTestPolicy.UNITTEST if recording is None else recording.verifier_test_policy,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return True, EXIT_FATAL

    from wairu.cli.commands.print_darwin_recorded import emit_darwin_pause

    shared_pause = recording is not None and recording.opening.get(SHARED_DARWIN_PAUSE) is True
    if shared_pause and (paused := await settle_darwin_pause(recording, recorder)):
        return True, emit_darwin_pause(paused, output_format, stream)
    with _observe_headless_sigint() as claim_sigint:
        monitor = (DarwinPauseMonitor(recording.writer, recording.opening.get("pause_poll_seconds", DEFAULT_DARWIN_PAUSE_POLL_SECONDS))
                   if shared_pause else None)

        def claim_interrupt():
            return (monitor is not None and monitor.claim_interrupt()) or claim_sigint()

        try:
            if recording is not None and pending_verifier_job(recording):
                shell = check.bind_native_shell(tools).handler.__self__
                await restore_verifier_job(recording, shell=shell, hooks=hooks)
                if (saved := recording.recover_completion()) is not None:
                    saved = await recording.complete(saved)
                    return True, _emit_headless(saved, output_format, stream)
            result = await run_headless_darwin_turn(
                llmcore=llmcore,
                session_id=session_id,
                prompt=prompt,
                provider=provider,
                model=model,
                tools=tools,
                approval_callback=approval_callback,
                hooks=hooks,
                moderation=moderation,
                skip_validation=skip_validation,
                max_iterations=max_iterations,
                rune_catalog=rune_catalog,
                persona_tool_allow=persona_tool_allow,
                pin_route=pin_route,
                limits=limits,
                max_phase_input_tokens=max_phase_input_tokens,
                history_limits=history_limits,
                tool_argument_feedback=argument_feedback,
                synthesis_on_progress_stall=stall_synthesis,
                **({"native_decision_prompt": native_prompt} if native_prompt is not None else {}),
                **state_options,
                **({"reflect_initial_context": darwin_config["reflect_initial_context"]}
                   if "reflect_initial_context" in darwin_config else {}),
                claim_interrupt=claim_interrupt,
                **({"initial_context": initial_context} if initial_context else {}),
                **({"inline_images": attachments} if attachments else {}),
                **({"required_check": check} if check is not None else {}),
                **({"effort": effort, "listed_effort": listed_effort} if effort is not None else {}),
                **({"on_tool_outcome": stream.tool_outcome} if stream else {}),
                **({"on_question": announce_question}
                   if recording is not None and recording.opening.get("darwin_questions") else {}),
                **({"trace": recorder} if recorder is not None else {}),
                **({"recording": recording} if recording is not None else {}),
                **({"parent_spend": parent_spend} if parent_spend is not None else {}),
                **({"swarm": swarm, "swarm_retry": swarm_retry} if swarm is not None else {}),
                **({"private_council": private_council} if private_council is not None else {}),
                **({"response_contract": response_contract, "response_snapshot_limits": snapshot_limits(darwin_config),
                    "on_response_repair": partial(stream.emit, "response.repair_requested", engine="darwin") if stream else None}
                   if response_contract is not None else {}),
            )
        except asyncio.CancelledError:
            if not claim_interrupt():
                raise
            result = DarwinHeadlessResult("", 0, "interrupted", termination_reason="operator_interrupt")
        except DarwinUnavailable as e:
            if limits is None and not attachments and check is None and recording is None and response_contract is None:
                logger.warning("Headless darwin unavailable (%s) — falling back to lite", e)
                return False, EXIT_OK
            logger.warning("Headless Darwin unavailable (%s)", e)
            reason = "verification_unavailable" if check is not None else (
                "image_unavailable" if attachments else "limits_unavailable"
            )
            result = DarwinHeadlessResult("", 0, "interrupted", termination_reason=reason)
        finally:
            if monitor is not None:
                await monitor.close()

    if shared_pause and (paused := await settle_darwin_pause(recording, recorder)):
        return True, emit_darwin_pause(paused, output_format, stream)

    structured = getattr(result, "structured_output", None)
    response = clean_assistant_text(result.response) if response_contract is None else ""
    failure = getattr(result, "provider_failure", None)
    reason = getattr(result, "termination_reason", None)
    verification = check.report if check is not None else None
    interrupted = HOST_STOP_MESSAGES.get(reason, DARWIN_INTERRUPTED_MESSAGE)
    if reason in {"context_input_limit", "limits_unavailable", "provider_resend_source_changed"} and result.error:
        interrupted = result.error
    if not response and recorder is not None and reason in HOST_STOP_MESSAGES:
        recorder.darwin_stop(reason)
    usage = getattr(result, "usage", None)
    payload = {
        **(structured or {"response": response}), "session_id": session_id, "engine": "darwin", "turns": 1,
        "iterations": result.iterations, "terminal_mode": result.terminal_mode, "termination_reason": reason,
        "tokens_used": usage["total_tokens"] if usage else await _tokens_used(llmcore, session_id),
        **({"usage": usage} if usage else {}), "tool_calls": result.tool_calls,
        **({"required_check": verification} if verification is not None else {}),
        **({"turn_id": recording.writer.id, "native_effects": list(recording.native_effects.values())}
           if recording is not None else {}),
        **({"last_context_preflight": proof} if recording is not None and (proof := recording.last_input_preflight()) else {}),
    }
    if response or structured is not None:
        if recording is not None:
            payload = await recording.complete(payload)
        return True, _emit_headless(payload, output_format, stream)
    if recording is not None and reason in {"pool_cooling_down", "pool_phase_retry_required"}:
        from wairu.sessions.darwin_parent_spending import parent_pool_cooldown_status

        cooldown = parent_pool_cooldown_status(recording)
        payload.update(cooldown)
        if (deadline := cooldown.get("pool_retry_at_ms")) is not None:
            until = datetime.fromtimestamp(deadline / 1000, timezone.utc)
            interrupted += f" Earliest member cooldown expires at {until.isoformat(timespec='milliseconds')}."
    if output_format in ("json", "jsonl"):
        payload["error"] = interrupted
        if failure:
            payload["provider_failure"] = failure
        _emit_headless(payload, output_format, stream)
    else:
        print(interrupted, file=sys.stderr)
        if failure:
            from wairu.sessions.provider_failure import format_provider_failure

            print(format_provider_failure(failure), file=sys.stderr)
    failure_code = 130 if reason == "operator_interrupt" else EXIT_FATAL
    return True, failure_code


def _resolve_prompt(prompt: str) -> str:
    """Combine the ``-p`` argument with piped stdin content.

    ``"-"`` means the whole prompt comes from stdin.  Otherwise, when
    stdin is piped (not a TTY), its content is appended to the literal
    prompt as extra context — e.g. ``git diff | wairu -p "review this"``.
    """
    stdin_text = ""
    try:
        if prompt == "-" or not sys.stdin.isatty():
            stdin_text = sys.stdin.read()
    except Exception:  # stdin closed/unreadable — treat as no piped input
        stdin_text = ""

    if prompt == "-":
        return stdin_text.strip()
    stdin_text = stdin_text.strip()
    if stdin_text:
        return f"{prompt}\n\n{stdin_text}"
    return prompt


def _require_headless_profile(config, output_format, stream, receipts=None):
    try:
        require_explicit_profile(config)
    except ExplicitProfileError as error:
        fields = {"state": "startup_profile_unavailable", "reason": error.reason, "detail": str(error)}
        _report_startup_configuration_failure(fields, output_format, stream, receipts)
        return False
    return True


def _report_startup_configuration_failure(fields, output_format, stream, receipts):
    if stream is not None:
        stream.startup_failure = fields
    else:
        _report_headless_provider_failure(fields, output_format, None, receipts)


def _report_missing_headless_key(requirement, output_format, stream, receipts):
    fields = {"state": "provider_credentials_required", "credential_required": requirement,
              "detail": format_missing_provider_credential(requirement)}
    _report_headless_provider_failure(fields, output_format, stream, receipts)


def _report_headless_provider_failure(fields, output_format, stream, receipts):
    if stream is not None:
        stream.provider_failure = fields
    elif output_format == "json":
        print(json.dumps({**fields, **({"turn_id": receipts.id} if receipts and receipts.opened else {})}))
    else:
        print(fields["detail"], file=sys.stderr)


async def _create_llmcore(
    config: Optional[Path],
    provider: Optional[str],
    model: Optional[str],
    grimoire_instance: Any = None,
    defer_grimoire_rune_requirement: Callable[[str, Any], bool] | None = None,
    *,
    key_from_dotenv: tuple[Path, str] | None = None,
    saved_scope: str | None = None,
    expected_key_destination: str | None = None,
    validate_config: Callable[[Any], None] | None = None,
    disable_warm_up: bool = False,
    startup_providers: tuple[str, ...] | None = None,
    require_default_provider: bool = True,
    pin_default_model: bool = False,
    bootstrap_defaults: dict[str, str | None] | None = None,
) -> Any:
    """Create the LLMCore instance (module-level indirection for tests).

    Follows the same config-loading path as the REPL: LLMCore loads its
    configuration via confy internally, with CLI provider/model flags
    applied as config overrides.  The shared layered grimoire (W0) is
    passed through so llmcore's prompt registry reads the same composed
    control plane wairu renders from.
    """
    from llmcore.api import LLMCore
    from llmcore.exceptions import InitializationError

    from wairu.config import llmcore_config_path
    from wairu.credentials import (
        check_selected_provider_key,
        isolated_launch_options,
        llmcore_credential_options,
        load_launch_provider_key,
        provider_dependency_failure,
        provider_startup_error,
        require_launch_provider_key,
    )

    config_overrides: dict[str, Any] = {}
    # A recorded route identifies the adapter for the call and credential
    # lookup. Only the original CLI selection overrides bootstrap defaults.
    default_provider = bootstrap_defaults["provider"] if bootstrap_defaults is not None else provider
    default_model = bootstrap_defaults["model"] if bootstrap_defaults is not None else model
    if default_provider:
        config_overrides["llmcore.default_provider"] = default_provider
    if default_model or pin_default_model:
        config_overrides["llmcore.default_model"] = default_model
    if disable_warm_up:
        config_overrides.update({"llmcore.provider_warm_up_enabled": False, "llmcore.embedding_warm_up_enabled": False})

    keys = None
    resolved_bindings = {}
    dotenv_options = {}
    if key_from_dotenv is not None:
        if provider is None:
            raise CredentialError("--key-from-dotenv requires a selected provider.")
        dotenv_options = isolated_launch_options(LLMCore.create)
        keys = await asyncio.to_thread(
            load_launch_provider_key, SimpleNamespace(config_path=config), provider, key_from_dotenv,
            scope=saved_scope, expected_destination=expected_key_destination,
        )
        config_overrides["llmcore.provider_warm_up_enabled"] = False
    try:
        client = await LLMCore.create(
            config_file_path=llmcore_config_path(config),
            config_overrides=config_overrides or None,
            grimoire_instance=grimoire_instance,
            **llmcore_credential_options(LLMCore.create, session_keys=keys, resolved_bindings=resolved_bindings),
            **dotenv_options,
            **({"require_default_provider": False} if not require_default_provider
               and getattr(LLMCore, "supports_optional_default_provider", False) is True else {}),
            **({"startup_providers": startup_providers} if startup_providers is not None
               and getattr(LLMCore, "supports_scoped_provider_startup", False) is True else {}),
            **({"validate_config": validate_config} if validate_config is not None else {}),
            **({"defer_grimoire_rune_requirement": defer_grimoire_rune_requirement}
               if defer_grimoire_rune_requirement is not None else {}),
        )
        if keys is not None:
            await require_launch_provider_key(client, provider, keys, resolved_bindings)
    except InitializationError as exc:
        if exc.stage != "providers":
            raise
        if dependency := provider_dependency_failure(exc):
            raise dependency from None
        if key_from_dotenv is not None:
            raise ProviderStartupError("Unable to initialize the selected provider with its dotenv key.") from None
        raise await asyncio.to_thread(provider_startup_error, SimpleNamespace(config_path=config), provider) from None
    finally:
        if keys is not None:
            keys.clear()
    return await check_selected_provider_key(client, provider, require_default_provider=require_default_provider)


async def _load_tools(
    llmcore: Any,
    session_id: str,
    plugin_config: Optional[dict[str, dict[str, Any]]] = None,
    *, start_session: bool = True,
) -> tuple[Optional[Any], list[Any]]:
    """Load the builtin plugin toolset (module-level indirection for tests).

    Best-effort: returns ``(registry, tools)``, or ``(None, [])`` on any
    failure, in which case the turn runs as plain chat without tools.
    """
    registry = None
    try:
        from wairu.plugins.registry import PluginRegistry, inject_llmcore_into_plugins

        registry = PluginRegistry(auto_enable_builtin=True, plugin_config=plugin_config)
        await registry.discover_and_load()
        if start_session:
            await registry.notify_session_start(session_id)
        await inject_llmcore_into_plugins(registry, llmcore, session_id=session_id)
        return registry, registry.get_all_tools()
    except asyncio.CancelledError:
        if registry is not None:
            try:
                if start_session:
                    await registry.notify_session_end(session_id)
            finally:
                await registry.shutdown()
        raise
    except Exception as e:
        logger.warning("Headless plugin load failed (running without tools): %s", e)
        return None, []


async def _headless_recall(registry, query):
    from wairu.long_term_memory import long_term_memory_from_registry, prepare_turn_recall

    try:
        memory = await long_term_memory_from_registry(registry)
        if memory is not None:
            return await prepare_turn_recall(memory, query)
    except Exception as exc:
        logger.debug("Headless memory recall unavailable (%s)", type(exc).__name__)
    return "", None


def _build_system_prompt(runtime: Any, tools: list[Any], *, native: bool = False) -> str:
    """Compose the Grimoire headless prompt and its tool-use guidance."""
    base = runtime.render_system(BASE_SPELL)
    block = _headless_tools_prompt(runtime, tools, native=native)
    return f"{base}\n\n{block}" if block else base


def _headless_tools_prompt(runtime: Any, tools: list[Any], *, native: bool = False) -> str:
    if tools:
        try:
            from wairu.plugins.registry import format_tools_for_prompt

            return format_tools_for_prompt(tools, native_runtime=runtime if native else None) or ""
        except Exception as e:
            logger.debug("Headless tool-prompt build failed: %s", e)
    return ""


def _summarize_tool_calls(turn: ToolTurnResult) -> list[dict[str, Any]]:
    """Flatten a turn's tool activity into ``{name, approved, ok}`` records.

    Executed tools were either approval-free or policy-approved; denied
    (pending) ones were gated and rejected by the policy.
    """
    calls: list[dict[str, Any]] = [
        {
            "name": executed.get("tool_name"),
            "approved": True,
            "ok": tool_outcome_ok(executed["tool_name"], executed),
            **tool_error_summary(executed),
            **source_range_summary(executed["tool_name"], executed),
            **shell_result_summary(executed["tool_name"], executed),
            **({"recovery": executed["recovery"]} if "recovery" in executed else {}),
        }
        for executed in turn.tools_executed
    ]
    calls.extend(
        {"name": pending.get("tool_name"), "approved": False, "ok": False}
        for pending in turn.pending_approvals
    )
    return calls


async def _tokens_used(llmcore: Any, session_id: str) -> int:
    """Best-effort token count for the turn (0 when unavailable)."""
    try:
        stats = await llmcore.get_session_token_stats(session_id)
        total = int(getattr(stats, "total_tokens", 0) or 0)
        if total:
            return total
    except Exception:
        pass
    try:
        info = llmcore.get_last_interaction_context_info(session_id)
        return int(getattr(info, "total_tokens", 0) or 0)
    except Exception:
        return 0


def _is_provider_error(exc: Exception) -> bool:
    """True when *exc* is an llmcore ProviderError (exit code 3)."""
    try:
        from llmcore.exceptions import ProviderError
    except ImportError:
        return False
    return isinstance(exc, ProviderError)


__all__ = ["print_command"]
