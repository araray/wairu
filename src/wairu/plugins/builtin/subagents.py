# src/wairu/plugins/builtin/subagents.py
"""Subagents Plugin (F10) — the ``task`` / ``batch_task`` delegation tools.

Advertises tools the primary agent can call to spin up ONE (``task``) or
several concurrent (``batch_task``) short-lived, budget-bounded sub-agents,
each scoped to a restricted toolset.  All the isolation, scoping, circuit-
breaker, correlation, and usage-aggregation logic lives in
:mod:`wairu.subagents`; this plugin is the thin registry surface that wires a
call to a :class:`~wairu.subagents.SubagentRunner`.

Opt-in and conservative by design (the ``llmcore_sandbox`` gating pattern):

* Advertises **nothing** unless ``[wairu.subagents] enabled = true`` (default
  ``false``) — so a hallucinated ``task`` call on a stock install resolves to
  an unknown tool and is blocked.
* Both tools are ``requires_approval=True`` / ``risk_level="high"`` — they run
  tools autonomously on the agent's behalf.
* A child is scoped to the requested tools intersected with the parent's own
  available tools (never more), minus the delegation tools and any approval-
  gated tool.  The default allowlist (``allow_tools`` unset) is the parent's
  low-risk, read-only tools.

Configuration (via ``[wairu.subagents]``)::

    enabled = false               # master switch (default off)
    max_parallel = 3              # concurrent children for batch_task
    max_iterations_per_child = 8  # per-child turn budget (ceiling)
    max_tool_rounds_per_iteration = 6  # native tool rounds in each child iteration
    allow_tools = []              # default child allowlist (empty → low-risk)
    max_cost_per_child = 0.0      # observed USD threshold before the next model request (0 → off)

The parent session wires the live context after building its dispatcher via
:meth:`configure_parent` (the parent dispatcher supplies the tool inventory,
persona allowlist, and usage tally).
"""

from __future__ import annotations

import logging
import math
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, Optional

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.recorded_provider import DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE
from wairu.sessions.spending import DEFAULT_CARD_SETTLEMENT_BATCH_SIZE, BudgetGuard
from wairu.sessions.swarm_routes import MemberRoute, WorkerRoute, pool_grant, split_worker_route, worker_grant
from wairu.sessions.swarm_scheduling import MemberSchedule
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_READS, WORKTREE_SEARCHES, WORKTREE_TOOLS
from wairu.sessions.tool_routes import ToolRoute, current_tool_route
from wairu.sessions.usage import nonnegative_usd
from wairu.subagents import (
    DEFAULT_CHILD_TOOL_ROUNDS,
    DEFAULT_MEMBER_SETTLE_GRACE_S,
    MemberObserver,
    MemberStops,
    SubagentRunner,
    run_subagents_parallel,
    scope_tool_entries,
)

logger = logging.getLogger(__name__)

_DEFAULT_MAX_PARALLEL = 3
_DEFAULT_MAX_ITERATIONS = 8


class _ReviewFile:
    def __init__(self, binding: dict) -> None:
        self.path = Path(binding["path"])
        self.read_revision = binding["revision"]
        self.git_source = binding.get("git")

    def resolve(self, path: str, allowed_dirs: list[str], *, write: bool = False) -> Path:
        if self.git_source is not None:
            candidate = Path(path).expanduser().absolute()
            if write or candidate != self.path or not any(candidate.is_relative_to(root) for root in allowed_dirs):
                raise PermissionError("The worker can read only its assigned file from the approved Git commit")
            return candidate
        candidate = resolve_workspace_path(path, allowed_dirs)
        if write or candidate != self.path or not candidate.is_file() or candidate.stat().st_size > 16 * 1024 * 1024:
            raise PermissionError("The worker can read only its assigned regular file up to 16 MiB")
        return candidate


class SubagentsPlugin(WairuPlugin):
    """Built-in plugin exposing the F10 ``task`` / ``batch_task`` tools."""

    name = "subagents"
    version = "1.0.0"
    description = "Delegate scoped work to short-lived, budget-bounded sub-agents"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["subagents", "delegation", "fan-out", "builtin"]

    async def initialize(self) -> None:
        from wairu.plugins.builtin.web import HOST_RESEARCH_TOOLS

        self._enabled: bool = bool(self.config.get("enabled", False))
        self._max_parallel: int = self._as_positive_int(
            self.config.get("max_parallel"), _DEFAULT_MAX_PARALLEL
        )
        self._max_iterations: int = self._as_positive_int(
            self.config.get("max_iterations_per_child"), _DEFAULT_MAX_ITERATIONS
        )
        self.wait_for_peer_reservations = self.config.get("wait_for_peer_reservations", True)
        if type(self.wait_for_peer_reservations) is not bool:
            raise ValueError("Set wairu.subagents.wait_for_peer_reservations to true or false")
        self._max_tool_rounds: int = self._as_positive_int(
            self.config.get("max_tool_rounds_per_iteration"), DEFAULT_CHILD_TOOL_ROUNDS,
        )
        self.revisioned_line_patches = self.config.get("revisioned_line_patches", True)
        if type(self.revisioned_line_patches) is not bool:
            raise ValueError("Set wairu.subagents.revisioned_line_patches to true or false")
        self.keep_journal_open = self.config.get("keep_journal_open", True)
        if type(self.keep_journal_open) is not bool:
            raise ValueError("Set wairu.subagents.keep_journal_open to true or false")
        self.route_admission_batch_size = self.config.get("route_admission_batch_size", 8)
        if type(self.route_admission_batch_size) is not int or self.route_admission_batch_size < 1:
            raise ValueError("Set wairu.subagents.route_admission_batch_size to a positive integer")
        self.route_release_batch_size = self.config.get("route_release_batch_size", self.route_admission_batch_size)
        if type(self.route_release_batch_size) is not int or self.route_release_batch_size < 1:
            raise ValueError("Set wairu.subagents.route_release_batch_size to a positive integer")
        self.route_wait_batch_size = self.config.get("route_wait_batch_size", self.route_admission_batch_size)
        if type(self.route_wait_batch_size) is not int or self.route_wait_batch_size < 1:
            raise ValueError("Set wairu.subagents.route_wait_batch_size to a positive integer")
        self.journal_append_batch_size = self.config.get("journal_append_batch_size", 1)
        if type(self.journal_append_batch_size) is not int or self.journal_append_batch_size < 1:
            raise ValueError("Set wairu.subagents.journal_append_batch_size to a positive integer")
        self.memory_absence_notice = self.config.get("memory_absence_notice", True)
        if type(self.memory_absence_notice) is not bool:
            raise ValueError("Set wairu.subagents.memory_absence_notice to true or false")
        self.card_settlement_batch_size = self.config.get("card_settlement_batch_size", DEFAULT_CARD_SETTLEMENT_BATCH_SIZE)
        if type(self.card_settlement_batch_size) is not int or self.card_settlement_batch_size < 1:
            raise ValueError("Set wairu.subagents.card_settlement_batch_size to a positive integer")
        self.provider_checkpoint_batch_size = self.config.get(
            "provider_checkpoint_batch_size", DEFAULT_PROVIDER_CHECKPOINT_BATCH_SIZE,
        )
        if type(self.provider_checkpoint_batch_size) is not int or self.provider_checkpoint_batch_size < 1:
            raise ValueError("Set wairu.subagents.provider_checkpoint_batch_size to a positive integer")
        retries = self.config.get("required_edit_retry_turns", 1)
        if type(retries) is not int or retries < 0:
            raise ValueError("Set wairu.subagents.required_edit_retry_turns to a nonnegative integer")
        self.required_edit_retry_turns = retries
        evidence_retries = self.config.get("required_evidence_retry_turns")
        if evidence_retries is not None and (type(evidence_retries) is not int or evidence_retries < 0):
            raise ValueError("Set wairu.subagents.required_evidence_retry_turns to a nonnegative integer")
        self.required_evidence_retry_turns = evidence_retries
        default_checked_retries = self.config.get("default_checked_evidence_retry_turns", 1)
        if type(default_checked_retries) is not int or default_checked_retries < 0:
            raise ValueError("Set wairu.subagents.default_checked_evidence_retry_turns to a nonnegative integer")
        self.default_checked_evidence_retry_turns = default_checked_retries
        read_limit_turns = self.config.get("required_edit_read_limit_turns", 2)
        if type(read_limit_turns) is not int or read_limit_turns < 0:
            raise ValueError("Set wairu.subagents.required_edit_read_limit_turns to a nonnegative integer")
        self.required_edit_read_limit_turns = read_limit_turns
        count_uncapped_turns = self.config.get("required_edit_count_uncapped_turns", True)
        if type(count_uncapped_turns) is not bool:
            raise ValueError("Set wairu.subagents.required_edit_count_uncapped_turns to true or false")
        self.required_edit_count_uncapped_turns = count_uncapped_turns
        focus_reads = self.config.get("required_edit_focus_read_rounds", 1)
        if focus_reads is not False and (type(focus_reads) is not int or focus_reads < 0):
            raise ValueError("Set wairu.subagents.required_edit_focus_read_rounds to a nonnegative integer or false")
        self.required_edit_focus_read_rounds = None if focus_reads is False else focus_reads
        settle_grace = self.config.get("member_settle_grace_s", DEFAULT_MEMBER_SETTLE_GRACE_S)
        if type(settle_grace) not in {int, float} or not math.isfinite(settle_grace) or settle_grace < 0:
            raise ValueError("Swarm member settlement grace must be nonnegative and finite")
        self._member_settle_grace_s = settle_grace
        allow = self.config.get("allow_tools")
        self._allow_tools: Optional[list[str]] = (
            [str(x) for x in allow] if isinstance(allow, list) and allow else None
        )
        research_tools = self.config.get("research_tools", [])
        if (
            not isinstance(research_tools, list)
            or any(not isinstance(name, str)
                   or name not in HOST_RESEARCH_TOOLS
                   for name in research_tools)
        ):
            raise ValueError("Swarm research_tools must name built-in host research tools")
        self._research_tools = sorted(set(research_tools))
        try:
            self._max_cost: Optional[float] = float(self.config.get("max_cost_per_child", 0.0) or 0.0)
        except (TypeError, ValueError):
            self._max_cost = 0.0
        self._max_cost = nonnegative_usd(self._max_cost) or None

        # Live parent context (wired post-dispatcher via configure_parent).
        self._llmcore: Any = None
        self._parent_dispatcher: Any = None
        self._review_reader_roots: dict[str, list[str]] | None = None
        self._provider: Optional[str] = None
        self._model: Optional[str] = None
        self._escalation_manager: Any = None
        self._on_child_activity: Any = None
        self._child_counter: int = 0
        self._initialized = True

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def set_llmcore(self, llmcore: Any) -> None:
        """Inject the shared LLMCore instance (standard plugin hook)."""
        self._llmcore = llmcore

    def configure_parent(
        self,
        *,
        dispatcher: Any = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        escalation_manager: Any = None,
        on_child_activity: Any = None,
        review_reader_roots: dict[str, list[str]] | None = None,
    ) -> None:
        """Wire the live parent-session context (F10).

        Called by the REPL/fly session AFTER its :class:`ToolDispatcher` exists.
        The parent dispatcher is the source of truth for the tool inventory a
        child may be scoped to (:meth:`ToolDispatcher.list_tool_entries`), the
        active persona allowlist, and the usage tally children fold into.

        Args:
            dispatcher: The parent :class:`ToolDispatcher`.
            provider / model: Provider/model overrides children inherit.
            escalation_manager: Optional llmcore ``EscalationManager``.
            on_child_activity: Optional ``(child_index, tool, args, status)``
                sink for live child progress in the parent UI.
        """
        if dispatcher is not None:
            self._parent_dispatcher = dispatcher
        if review_reader_roots is not None:
            self._review_reader_roots = review_reader_roots
        self._provider = provider
        self._model = model
        if escalation_manager is not None:
            self._escalation_manager = escalation_manager
        if on_child_activity is not None:
            self._on_child_activity = on_child_activity

    def get_tools(self) -> list[ToolDefinition]:
        """Advertise the delegation tools only when enabled (default: none)."""
        if not self._enabled:
            return []
        return super().get_tools()

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Delegate ONE self-contained task to a scoped sub-agent that runs "
            "autonomously with a restricted toolset and its own budget, then "
            "returns a concise summary. Optionally pass 'tools' (a subset of "
            "your own tool names to grant the child) and 'max_iterations'. The "
            "child cannot spawn further sub-agents. Use this to parallelize "
            "independent exploration or isolate a risky multi-step subtask."
        ),
        requires_approval=True,
        risk_level="high",
    )
    async def task(
        self,
        description: str,
        tools: list = None,  # noqa: RUF013 - optional list arg for tool schema
        max_iterations: int = 0,
    ) -> dict[str, Any]:
        """Spawn one sub-agent and return its structured result.

        Args:
            description: The self-contained task for the sub-agent.
            tools: Optional list of tool names to grant (intersected with the
                parent's own tools). Omit to use the configured default.
            max_iterations: Optional per-child turn budget (capped at the
                configured ceiling). 0 uses the configured default.

        Returns:
            The :class:`~wairu.subagents.SubagentResult` as a dict
            (``ok``, ``summary``, ``iterations``, ``tools_used``, ...), or an
            ``{"error": ..., "ok": False}`` payload when unavailable.
        """
        guard = self._availability_error()
        if guard is not None:
            return guard
        requested = self._normalize_requested(tools)
        runner = self._build_runner(requested, max_iterations)
        if isinstance(runner, dict):  # scoping produced an error payload
            return runner
        result = await runner.run(str(description))
        return result.to_dict()

    @tool(
        description=(
            "Fan out SEVERAL independent tasks to concurrent sub-agents (capped "
            "by the configured max_parallel) and return all their results. Pass "
            "'tasks' as a list of objects, each with a 'description' and "
            "optional 'tools' (subset of your tools) and 'max_iterations'. Each "
            "child is scoped and budget-bounded exactly like 'task'. Use this "
            "for parallel exploration (e.g. 'summarize each of these 3 files')."
        ),
        requires_approval=True,
        risk_level="high",
    )
    async def batch_task(
        self,
        tasks: list = None,  # noqa: RUF013 - optional list arg for tool schema
    ) -> dict[str, Any]:
        """Spawn several sub-agents concurrently (capped at max_parallel).

        Args:
            tasks: A list of task specs. Each is either a plain description
                string or an object ``{"description", "tools"?, "max_iterations"?}``.

        Returns:
            ``{"count": N, "results": [<SubagentResult dict>, ...]}`` in input
            order, or an ``{"error": ...}`` payload when unavailable/invalid.
        """
        guard = self._availability_error()
        if guard is not None:
            return guard
        if not isinstance(tasks, list) or not tasks:
            return {"error": "batch_task requires a non-empty 'tasks' list", "ok": False}

        runners: list[SubagentRunner] = []
        descriptions: list[str] = []
        for index, spec in enumerate(tasks):
            description, requested, child_iters = self._parse_batch_spec(spec)
            if not description:
                return {"error": f"task {index} has no description", "ok": False}
            runner = self._build_runner(requested, child_iters)
            if isinstance(runner, dict):
                return {"error": f"task {index}: {runner.get('error')}", "ok": False}
            runners.append(runner)
            descriptions.append(description)

        results = await run_subagents_parallel(
            runners, descriptions, max_parallel=self._max_parallel
        )
        return {
            "count": len(results),
            "results": [r.to_dict() for r in results],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _availability_error(self) -> Optional[dict[str, Any]]:
        """Return an error payload when delegation cannot run, else ``None``."""
        if not self._enabled:
            return {
                "error": "sub-agents are disabled ([wairu.subagents] enabled=false)",
                "ok": False,
            }
        if self._llmcore is None or self._parent_dispatcher is None:
            return {
                "error": "sub-agent runner is not wired to a parent session",
                "ok": False,
            }
        return None

    def _build_runner(
        self,
        requested: Optional[list[str]],
        max_iterations: Any,
    ) -> "SubagentRunner | dict[str, Any]":
        """Scope tools and build a runner, or return an error payload."""
        from llmcore.exceptions import ConfigError

        try:
            parent_entries = self._parent_dispatcher.list_tool_entries()
            persona_allow = getattr(self._parent_dispatcher, "tool_allowlist", None)
        except Exception as e:  # pragma: no cover - defensive
            return {"error": f"could not read parent tools: {e}", "ok": False}

        scoped = scope_tool_entries(
            parent_entries,
            requested=requested,
            allow_default=self._allow_tools,
            persona_allow=persona_allow,
        )
        if not scoped:
            return {
                "error": "no tools available to the sub-agent after scoping",
                "ok": False,
                "summary": "",
                "iterations": 0,
                "tools_used": [],
            }

        member_route = None
        try:
            if parent_route := current_tool_route():
                member_route = self.preview_parent_worker_route(parent_route)
        except (ConfigError, ValueError) as exc:
            return {"error": str(exc), "ok": False, "summary": "", "iterations": 0, "tools_used": []}

        return self._runner_from_scope(scoped, self._resolve_iterations(max_iterations), member_route=member_route)

    async def capture_parent_history(self, provider: str | None, model: str | None):
        from wairu.sessions.swarm_history import ParentHistory

        if not self._parent_dispatcher.persists_history:
            raise ValueError("Parent-history forks require persisted llmcore session history")
        return await ParentHistory.capture(
            self._llmcore,
            self._parent_dispatcher.session_id,
            provider or self._provider,
            model or self._model,
        )

    async def freeze_parent_history(self, history, batch: str) -> dict[str, Any]:
        return await history.freeze(self._llmcore, batch)

    def _runner_from_scope(
        self, scoped: list, child_iters: int, history: dict[str, Any] | None = None,
        spend_guard: BudgetGuard | None = None,
        request_schedule: MemberSchedule | None = None,
        member_route: MemberRoute | None = None,
        *, review: bool = False, inbox=None, system_prompt=None, recorded_worker=None, hooks=None,
    ) -> SubagentRunner:
        delegation = None
        if recorded_worker and recorded_worker.can_delegate:
            from wairu.plugins.swarm import NestedReviewSource

            delegation = NestedReviewSource(self, recorded_worker)
        self._child_counter += 1
        return SubagentRunner(
            self._llmcore,
            parent_session_id=str(getattr(self._parent_dispatcher, "session_id", "wairu")),
            tool_entries=scoped,
            coding_loop=getattr(self._parent_dispatcher, "coding_loop", False) is True,
            max_iterations=child_iters,
            max_tool_rounds=self._max_tool_rounds,
            member_settle_grace_s=self._member_settle_grace_s,
            max_cost=self._max_cost,
            history=history,
            spend_guard=spend_guard,
            request_schedule=request_schedule,
            member_route=member_route,
            review=review,
            system_prompt=system_prompt,
            inbox=inbox,
            recorded_worker=recorded_worker,
            provider=member_route.provider if member_route else (history or {}).get("provider", self._provider),
            model=member_route.model if member_route else (history or {}).get("model", self._model),
            child_index=self._child_counter,
            escalation_manager=self._escalation_manager,
            parent_usage_tally=getattr(self._parent_dispatcher, "usage_tally", None),
            on_activity=self._on_child_activity,
            hooks=hooks,
            delegation=delegation,
        )

    def preview_inherited_worker_route(self) -> MemberRoute | None:
        """Use the same explicit instance and model as the normal child launch."""
        if not self._provider or not self._model:
            return None
        route = self.preview_member_route(worker_grant(self._provider, self._model, None), None)
        return route if isinstance(route, MemberRoute) and route.instance == self._provider else None

    def preview_parent_worker_route(self, parent: ToolRoute) -> MemberRoute:
        grant = worker_grant(parent.instance, parent.model, None)
        route = self.preview_member_route(grant, None)
        if not isinstance(route, MemberRoute) or route.instance != parent.instance:
            raise ValueError("Delegation requires the parent turn's configured provider")
        preview = getattr(self._llmcore, "preview_chat_destination", None)
        if callable(preview):
            destination = preview(route.target)
            if destination.status == "resolved" and destination.revision:
                route = replace(route, destination_revision=destination.revision)
        return route

    def preview_member_route(self, grant: str, output_limit: int | None, *, guarded_stream=False) -> WorkerRoute:
        if name := pool_grant(grant):
            if not guarded_stream or output_limit is None or not self.supports_guarded_worker_pools():
                raise ValueError("A swarm pool requires a budget and llmcore guarded pool streaming")
            return CodingPool.preview(self._llmcore, name, output_limit)
        return self.preview_direct_member_route(self._llmcore, grant, output_limit, guarded_stream=guarded_stream)

    @staticmethod
    def preview_direct_member_route(client, grant: str, output_limit: int | None, *, guarded_stream=False) -> MemberRoute:
        from llmcore.exceptions import ConfigError

        from wairu.credentials import unavailable_route_error
        from wairu.repl.model_catalog import openrouter_policy_scope

        instance, model, effort = split_worker_route(grant)
        preview = getattr(client, "preview_chat_target", None)
        if not callable(preview):
            raise ValueError("Model selection requires llmcore configured-target preview support")
        target_spec = f"{instance}:{model}#{instance}"
        policy_scope = openrouter_policy_scope(client, instance)
        try:
            get_provider = getattr(client, "get_provider", None)
            if guarded_stream and callable(get_provider):
                candidate = get_provider(instance)
                if getattr(candidate, "requires_explicit_managed_quote", False) is True:
                    if output_limit is None:
                        raise ValueError("Managed OpenRouter workers need a budget with an output token limit")
                    if getattr(client, "supports_saved_managed_openrouter_streams", False) is not True:
                        raise ValueError("This llmcore build cannot save managed OpenRouter worker replies")
                    destination = client.preview_chat_destination(target_spec)
                    if not destination.revision:
                        raise ValueError(
                            f'Budgeted Swarm on OpenRouter instance {instance} needs backend = "openai" '
                            'and transport = "sdk" for native Chat Completions'
                        )
                    if getattr(candidate, "supports_guarded_context_recovery", False) is not True:
                        raise ValueError(
                            f'Budgeted Swarm on OpenRouter instance {instance} needs responses_api = "never" '
                            "and an exact guarded_endpoint. Use wairu model endpoint-profile to save that route."
                        )
                    if (destination.instance, destination.model) != (instance, model):
                        raise ValueError(f"OpenRouter worker route resolved away from {instance}:{model}. Select it explicitly.")
                    return MemberRoute(grant, destination.provider, instance, destination.revision,
                                       openrouter_policy_scope=policy_scope)
            target = preview(
                target_spec, guarded_output_tokens=output_limit,
                **({"guarded_stream": True} if guarded_stream else {}),
            )
        except ConfigError as exc:
            if problem := unavailable_route_error(client, instance, exc):
                raise problem from None
            raise ValueError(str(exc)) from exc
        from llmcore.usage import ChatUsage

        listed_effort = False
        if effort is not None:
            from wairu.repl.model_catalog import native_openrouter_catalog_settings
            from wairu.repl.route_picker import model_effort_choices

            choices = model_effort_choices(client, instance, model)
            if effort not in choices:
                candidate = client.get_provider(instance)
                listed_effort = (
                    native_openrouter_catalog_settings(candidate) is not None
                    and effort in model_effort_choices(client, instance, model, advertised=(effort,))
                )
                if not listed_effort:
                    raise ValueError(f"Choose a worker effort supported by {instance}:{model} ({', '.join(choices)}).")
        instance = target.instance if hasattr(ChatUsage, "configured_instance") else None
        return MemberRoute(grant, target.provider, instance, listed_effort=listed_effort,
                           openrouter_policy_scope=policy_scope if instance else None)

    async def review_transcript(self, result: dict, *, output_pin=None) -> dict:
        from wairu.sessions.swarm_history import review_transcript
        return await review_transcript(self._llmcore, result, output_pin=output_pin)

    async def verify_review_prefix(self, history: dict) -> None:
        from wairu.sessions.swarm_history import verify_review_prefix
        await verify_review_prefix(self._llmcore, history)

    def supports_pinned_forks(self) -> bool:
        from llmcore.usage import ChatUsage
        return hasattr(ChatUsage, "configured_instance") and callable(
            getattr(self._llmcore, "preview_chat_target", None)
        )

    def supports_continuations(self) -> bool:
        import inspect
        fork = getattr(self._llmcore, "fork_session", None)
        return (
            self.supports_pinned_forks() and callable(getattr(self._llmcore, "get_session", None))
            and callable(fork) and "system_message" in inspect.signature(fork).parameters
        )

    async def prepare_steering_retry(self, inbox) -> None:
        await inbox.recover(self._llmcore)

    def supports_steering(self) -> bool:
        import inspect
        return self.supports_continuations() and "feedback_messages" in inspect.signature(
            self._llmcore.fork_session
        ).parameters

    def supports_request_scheduling(self) -> bool:
        import inspect
        for name in ("chat", "chat_with_usage"):
            call = getattr(self._llmcore, name, None)
            if not callable(call) or "request_schedule" not in inspect.signature(call).parameters:
                return False
        return True

    def supports_guarded_workers(self) -> bool:
        client = self._llmcore
        return (
            self.supports_request_scheduling()
            and getattr(client, "supports_saved_stream_tool_results", False) is True
            and getattr(client, "supports_scheduled_guarded_streams", False) is True
            and getattr(client, "supports_saved_guarded_streams", False) is True
        )

    def buffered_worker_store(self) -> str | None:
        from wairu.sessions.coding_archive import storage_binding

        client = self._llmcore
        dispatcher = self._parent_dispatcher
        if not (
            self.supports_request_scheduling()
            and dispatcher.coding_loop and dispatcher._retains_tool_requests()
            and dispatcher._supports_required_feedback()
            and all(dispatcher._supports_chat_field(field) for field in ("completion_key", "session_input_pin"))
            and all(callable(getattr(client, field, None)) for field in (
                "get_saved_chat_completion", "get_session_input_pin", "get_runtime_config",
            ))
        ):
            return None
        try:
            return storage_binding(client)
        except ValueError:
            return None

    def supports_guarded_worker_pools(self) -> bool:
        return (
            self.supports_guarded_workers()
            and getattr(self._llmcore, "supports_guarded_chat_pools", False) is True
        )

    def review_scope(
        self, *, workspace_only: str | None = None, granted_readers: tuple[str, ...] = (),
    ) -> tuple[list, dict[str, Any]]:
        """Capture the concrete readers, roots and budgets for this admission."""
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.plugins.builtin.shell import ShellPlugin
        from wairu.sessions.swarm_parent import SWARM_READERS

        parent = self._parent_dispatcher
        entries = parent.list_tool_entries()
        if granted_readers:
            readers = {name for name in granted_readers if parent.permits_tool_before_scope(name)} & SWARM_READERS
            persona_allow = None  # The separately granted names were checked against the persona above.
        else:
            readers = SWARM_READERS if self._allow_tools and "read_file_ranges" in self._allow_tools else (
                SWARM_READERS - {"read_file_ranges"}
            )
            persona_allow = parent.tool_allowlist
        scoped = scope_tool_entries(
            [
                (td, source)
                for td, source in entries
                if source is None
                and td.name in readers
                and isinstance(owner := getattr(td.handler, "__self__", None), (FilesPlugin, ShellPlugin))
                and (
                    not granted_readers or (type(owner) in (FilesPlugin, ShellPlugin)
                    and getattr(td.handler, "__func__", None) is getattr(type(owner), td.name, None))
                )
            ],
            allow_default=self._allow_tools,
            persona_allow=persona_allow,
        )
        if self._review_reader_roots is not None:
            bounded = []
            for definition, source in scoped:
                if roots := self._review_reader_roots.get(definition.name):
                    reader = copy(definition.handler.__self__)
                    reader.allowed_dirs = list(roots)
                    bounded.append((replace(definition, handler=getattr(reader, definition.name)), source))
            scoped = bounded
        if workspace_only is not None or granted_readers:
            workspace = Path(workspace_only or Path.cwd()).resolve()
            bounded = []
            for definition, source in scoped:
                if definition.execution_target == "remote":
                    continue
                reader = copy(definition.handler.__self__)
                allowed = [Path(root).expanduser().resolve() for root in reader.allowed_dirs]
                roots = [
                    str(root if root.is_relative_to(workspace) else workspace)
                    for root in allowed or [workspace]
                    if root.is_relative_to(workspace) or workspace.is_relative_to(root)
                ]
                if roots:
                    reader.allowed_dirs = sorted(set(roots))
                    bounded.append((replace(definition, handler=getattr(reader, definition.name)), source))
            scoped = bounded
        if granted_readers and (missing := set(granted_readers) - {tool.name for tool, _ in scoped}):
            raise ValueError("Swarm readers unavailable under the workspace, persona or worker policy: "
                             + ", ".join(sorted(missing)))
        policy = {
            "readers": {
                td.name: sorted(
                    str(Path(root).expanduser().resolve())
                    for root in td.handler.__self__.allowed_dirs
                )
                for td, _ in scoped
            },
            "provider": self._provider,
            "model": self._model,
            "iterations": self._max_iterations,
            "cost_limit": self._max_cost,
            "parallel": self._max_parallel,
        }
        if workspace_only is not None:
            policy["memory_workspace"] = str(workspace)
        elif self._research_tools and not granted_readers:
            from wairu.plugins.builtin.web import WebPlugin
            from wairu.sessions.journal import contract_digest

            research = scope_tool_entries(
                [
                    (td, source) for td, source in entries
                    if source is None
                    and td.name in self._research_tools
                    and (not self._allow_tools or td.name in self._allow_tools)
                    and isinstance(getattr(td.handler, "__self__", None), WebPlugin)
                    and callable(getattr(td.handler.__self__, "host_research_fingerprint", None))
                ],
                requested=self._research_tools,
                persona_allow=parent.tool_allowlist,
            )
            if {td.name for td, _ in research} != set(self._research_tools):
                raise ValueError("The requested Swarm research tools are outside the parent scope")
            web = research[0][0].handler.__self__
            try:
                fingerprint = web.host_research_fingerprint()
            except Exception as exc:
                raise ValueError("The Swarm host research policy could not be bound") from exc
            bounds = {"host_research": fingerprint}
            if {"research_read", "research_claim"}.intersection(self._research_tools):
                bounds["research_page_max_chars"] = web.research_page_max_chars
            if {"research_report_page", "research_claim"}.intersection(self._research_tools):
                bounds["research_max_report_items"] = web.research_max_report_items
            if {"research_report_page", "research_read_claim"}.intersection(self._research_tools):
                bounds["research_report_page_bytes"] = web.research_report_page_bytes
            if len(bounds) > 1:
                fingerprint = contract_digest(bounds)
            policy["research"] = {"tools": self._research_tools, "fingerprint": fingerprint}
            scoped.extend(research)
        return scoped, policy

    def worktree_scope(self, *, admitted=None, admitted_digest=None) -> tuple[list, list[dict]]:
        from wairu.plugins.builtin.files import DEFAULT_SEARCH_MATCH_BYTES, READ_FILE_RANGES, FilesPlugin
        from wairu.sessions.batch_patch import PATCH_FILES, BatchPatch
        from wairu.sessions.journal import contract_digest
        from wairu.sessions.swarm_roles import freeze_readers, reader_catalog

        parent = self._parent_dispatcher
        allowed = parent.tool_allowlist
        parent_entries = parent.list_tool_entries()
        entries = freeze_readers([
            (td, None) for td, source in parent_entries
            if source is None and td.name in WORKTREE_TOOLS
            and td.execution_target != "remote"
            and type(getattr(td.handler, "__self__", None)) is FilesPlugin
            and td.handler.__func__ is getattr(FilesPlugin, td.name)
            and td.requires_approval == (td.name in WORKTREE_EDITS)
            and (allowed is None or td.name in allowed)
            and (not self._allow_tools or td.name in self._allow_tools)
        ])
        names = {td.name for td, _ in entries}
        if not (names & WORKTREE_READS and names & WORKTREE_EDITS):
            raise ValueError("Writable worktrees require permitted built-in readers and editors")
        catalog = []
        for schema, (td, _) in zip(reader_catalog(entries), entries, strict=True):
            owner = td.handler.__self__
            policy = {
                "schema": schema, "approval": td.requires_approval,
                "roots": sorted(str(Path(root).expanduser().resolve()) for root in owner.allowed_dirs),
                "max_read_size": owner.max_read_size,
            }
            if td.name in WORKTREE_SEARCHES:
                policy["search_timeout"] = owner.search_timeout
                policy["max_results"] = owner.max_grep_results if td.name == "grep" else owner.max_glob_results
                if owner.max_search_match_bytes != DEFAULT_SEARCH_MATCH_BYTES:
                    policy["max_search_match_bytes"] = owner.max_search_match_bytes
            catalog.append(policy)

        reopening = admitted is not None or admitted_digest is not None

        def recorded_scope(tools, policies):
            pairs = list(zip(tools, policies, strict=True))
            for excluded in ((), WORKTREE_SEARCHES, (READ_FILE_RANGES,), WORKTREE_SEARCHES | {READ_FILE_RANGES}):
                scope = [(entry, row) for entry, row in pairs if entry[0].name not in excluded]
                schemas = [row for _, row in scope]
                if (admitted is None or admitted == schemas) and (admitted_digest is None or contract_digest(schemas) == admitted_digest):
                    return [entry for entry, _ in scope], schemas
            return None

        if reopening and (saved := recorded_scope(entries, catalog)):
            return saved
        if ("edit_file" in names and (allowed is None or PATCH_FILES in allowed)
                and (not self._allow_tools or PATCH_FILES in self._allow_tools)
                and not any(td.name == PATCH_FILES for td, _ in parent_entries)
                and parent._retains_tool_requests()):
            editor, = [td for td, _ in entries if td.name == "edit_file"]
            policy, = [row for row in catalog if row["schema"]["name"] == "edit_file"]

            def with_patch(line_edits):
                patch = (BatchPatch(editor.handler.__self__, Path.cwd(), line_edits=line_edits).definition(), None)
                return [*entries, patch], [*catalog, {**policy, "schema": reader_catalog([patch])[0]}]

            current = with_patch(self.revisioned_line_patches)
            if reopening:
                return (
                    recorded_scope(*current)
                    or recorded_scope(*with_patch(not self.revisioned_line_patches))
                    or current
                )
            return current
        return entries, catalog

    @staticmethod
    def _mount_worktree(checkout, entries, catalog, index_reader=None, *, line_edits=None):
        from wairu.plugins.builtin.files import DEFAULT_SEARCH_MATCH_BYTES
        from wairu.sessions.batch_patch import BatchPatch, bound_patch

        mounted = []
        for (td, _), policy in zip(entries, catalog, strict=True):
            patch = bound_patch(td)
            owner = copy(patch.files if patch is not None else td.handler.__self__)
            owner.worker_checkout = checkout
            owner.allowed_dirs = policy["roots"]
            owner.max_read_size = policy["max_read_size"]
            if td.name in WORKTREE_SEARCHES:
                owner.search_timeout = policy["search_timeout"]
                owner.max_search_match_bytes = policy.get("max_search_match_bytes", DEFAULT_SEARCH_MATCH_BYTES)
                if td.name == "grep":
                    owner.max_grep_results = policy["max_results"]
                else:
                    owner.max_glob_results = policy["max_results"]
            if patch is not None:
                enabled = patch.line_edits if line_edits is None else line_edits
                mounted_tool = BatchPatch(owner, checkout.root, line_edits=enabled).definition()
            else:
                mounted_tool = replace(td, handler=getattr(owner, td.name))
            mounted.append((mounted_tool, None))
        if index_reader is not None:
            policy, = [row for row in catalog if row["schema"]["name"] == "read_file_lines"]
            reader = index_reader.mount(checkout, policy["roots"])
            mounted.append((reader.definition(), None))
        return mounted

    @staticmethod
    def _mount_review_file(path, entries):
        mounted = []
        for td, source in entries:
            owner = copy(td.handler.__self__)
            owner.worker_checkout = _ReviewFile(path)
            mounted.append((replace(td, handler=getattr(owner, td.name)), source))
        return mounted

    async def review_items(
        self,
        description: str,
        items: list[str],
        prompts: list[str],
        *,
        scoped: list,
        observe_member: MemberObserver | None = None,
        requested_stops: MemberStops | None = None,
        history: dict[str, Any] | None = None,
        spend_guards: list[BudgetGuard] | None = None,
        request_schedules: list[MemberSchedule] | None = None,
        member_routes: list[WorkerRoute | None] | None = None,
        member_histories: list[dict | None] | None = None,
        member_systems: list[str | None] | None = None,
        member_reader_tools: list[tuple[str, ...] | None] | None = None,
        inboxes: list | None = None,
        recorded_workers: list | None = None,
        worktree_scope: tuple[list, list[dict]] | None = None,
        review_files: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Launch local review members against their admitted read-only tool snapshot."""
        from wairu.sessions.swarm_index import is_review_index_reader
        from wairu.sessions.tower_surveys import is_survey

        if not scoped and not (recorded_workers and all(is_survey(worker) for worker in recorded_workers)):
            return {"ok": False, "error": "No permitted workspace readers for this swarm."}
        member_scopes = [
            [(td, source) for td, source in scoped if td.name in names] if names is not None else scoped
            for names in (member_reader_tools or [None] * len(items))
        ]
        index_reader = next((td.handler.__self__ for td, _ in scoped if is_review_index_reader(td)), None)
        runners = [
            self._runner_from_scope(
                self._mount_worktree(worker.checkout, *worktree_scope, index_reader=index_reader,
                                     line_edits=worker.engine.get("revisioned_line_patches", False)
                                     if worker.engine is not None else None)
                if worker and worker.checkout else self._mount_review_file(review_file, readers) if review_file
                else [] if is_survey(worker) else readers,
                self._max_iterations, prefix, guard, schedule,
                route if isinstance(route, MemberRoute) else None,
                review=True, inbox=inbox, system_prompt=system, recorded_worker=worker,
                hooks=self._parent_dispatcher._hooks if review_file else None,
            )
            for readers, guard, schedule, route, prefix, inbox, system, worker, review_file in zip(
                member_scopes,
                spend_guards if spend_guards is not None else [None] * len(items),
                request_schedules if request_schedules is not None else [None] * len(items),
                member_routes if member_routes is not None else [None] * len(items),
                member_histories if member_histories is not None else [history] * len(items),
                inboxes if inboxes is not None else [None] * len(items),
                member_systems if member_systems is not None else [None] * len(items),
                recorded_workers if recorded_workers is not None else [None] * len(items),
                review_files if review_files is not None else [None] * len(items),
                strict=True,
            )
        ]
        results = await run_subagents_parallel(
            runners, prompts, max_parallel=self._max_parallel, observe_member=observe_member,
            requested_stops=requested_stops,
            **({"member_routes": member_routes} if member_routes else {}),
        )
        return {
            "description": description,
            "ok": all(result.ok for result in results),
            "count": len(results),
            "members": [
                {"ordinal": i, "item": item, **result.to_dict()}
                for i, (item, result) in enumerate(zip(items, results, strict=True), 1)
            ],
        }

    def _resolve_iterations(self, requested: Any) -> int:
        """Clamp a requested per-child budget to the configured ceiling."""
        try:
            value = int(requested)
        except (TypeError, ValueError):
            value = 0
        if value <= 0:
            return self._max_iterations
        return min(value, self._max_iterations)

    def _parse_batch_spec(
        self, spec: Any
    ) -> tuple[str, Optional[list[str]], int]:
        """Extract ``(description, requested_tools, max_iterations)`` from a spec."""
        if isinstance(spec, str):
            return spec.strip(), None, 0
        if isinstance(spec, dict):
            description = str(spec.get("description", "")).strip()
            requested = self._normalize_requested(spec.get("tools"))
            max_iters = spec.get("max_iterations", 0)
            return description, requested, max_iters if isinstance(max_iters, int) else 0
        return "", None, 0

    @staticmethod
    def _normalize_requested(tools: Any) -> Optional[list[str]]:
        """Coerce a requested-tools argument to a name list, or ``None``."""
        if isinstance(tools, list) and tools:
            names = [str(t).strip() for t in tools if str(t).strip()]
            return names or None
        return None

    @staticmethod
    def _as_positive_int(value: Any, default: int) -> int:
        """Parse a positive int config value, falling back to ``default``."""
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
        return parsed if parsed > 0 else default


__all__ = ["SubagentsPlugin"]
