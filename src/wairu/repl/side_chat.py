"""Bounded, independent side questions over a snapshot of the visible conversation."""

from __future__ import annotations

import asyncio
import logging
import math
from copy import copy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from wairu.sessions.context_window import ContextWindowPolicy
from wairu.sessions.correlation import correlation_scope
from wairu.sessions.resilience import RetryPolicy
from wairu.sessions.tool_dispatch import ToolDispatcher

logger = logging.getLogger(__name__)
_READERS = {"read_file_lines", "list_dir", "glob", "grep"}
_WINDOW = ContextWindowPolicy(max_history_turns=24, max_history_tokens=8_000, max_context_tokens=12_000)
_QUESTION_LIMIT = 8_000


def validate_question(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Enter a side question.")
    if len(text.encode("utf-8")) > _QUESTION_LIMIT:
        raise ValueError("Keep a side question within 8,000 UTF-8 bytes.")
    return text


def _completed_history(transcript):
    # Consume each final reply with its nearest prompt. A later reply cannot
    # settle an older unanswered prompt, and a diagnostic closes the pair
    # without contributing text to the side conversation.
    history = []
    answer = None
    corrections = []
    for row in reversed(transcript):
        role, kind, text = row.get("role"), row.get("kind"), row.get("content")
        if kind == "tool_text" or role not in ("user", "assistant"):
            continue
        if role == "assistant":
            answer = row if text and kind != "diagnostic" else None
            corrections.clear()
            continue
        if kind == "steering":
            if answer is not None and text:
                corrections.append(row)
            continue
        if answer is not None and text:
            asked, replied = row.get("turn_id"), answer.get("turn_id")
            if not (asked and replied and asked != replied):
                identity = asked or replied
                exchange = [
                    ("assistant", answer["content"][:_QUESTION_LIMIT]),
                    *(("user", correction["content"][:_QUESTION_LIMIT]) for correction in corrections
                      if identity is None or correction.get("turn_id") == identity),
                    ("user", text[:_QUESTION_LIMIT]),
                ]
                if len(history) + len(exchange) > _WINDOW.max_history_turns:
                    break
                history.extend(exchange)
        answer = None
        corrections.clear()
    return history[::-1]


def _workspace_readers(parent, workspace: Path):
    from wairu.plugins.builtin.files import FilesPlugin

    tools = []
    if parent is None:
        return tools
    for definition in parent.local_tool_snapshot():
        handler = definition.handler
        plugin = getattr(handler, "__self__", None)
        if (definition.name not in _READERS or type(plugin) is not FilesPlugin
                or handler.__func__ is not getattr(FilesPlugin, definition.name)
                or definition.requires_approval or definition.risk_level != "low" or definition.execution_target == "remote"):
            continue
        admitted = [Path(path).expanduser().resolve() for path in plugin.allowed_dirs] or [workspace]
        narrower = {root if root.is_relative_to(workspace) else workspace for root in admitted
                    if root.is_relative_to(workspace) or workspace.is_relative_to(root)}
        if not narrower:
            continue
        reader = copy(plugin)
        reader.allowed_dirs = [str(root) for root in sorted(narrower)]
        reader.max_read_size = min(reader.max_read_size, 8_000)
        reader.max_grep_results = min(reader.max_grep_results, 40)
        reader.max_glob_results = min(reader.max_glob_results, 100)
        tools.append(replace(definition, handler=getattr(reader, definition.name)))
    return tools


class SideConversation:
    def __init__(self, session):
        self.client = getattr(session, "_llmcore", None)
        if not callable(getattr(self.client, "discard_transient_state", None)):
            raise ValueError("A configured llmcore route with transient chat support is required for /btw.")
        self.provider, self.model = session.provider, session.model
        self.effort = session.reasoning_effort
        self.pool_name, self.admitted_pool = session.recorded_pool_name, session._recorded_pool
        self.budget = session._recorded_budget
        self.run_usage = session._side_usage
        self.parent_dispatcher = session._tool_dispatcher
        self.moderation = session._moderation_guard
        self.workspace = Path.cwd().resolve()
        self.history = _completed_history(session.get_transcript())
        settings = session._wairu_config_section("side_chat")
        self.timeout = settings.get("timeout_seconds", 90)
        if type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("[wairu.side_chat] timeout_seconds must be a positive finite number.")
        self.tool_rounds = settings.get("max_tool_rounds", 3)
        if type(self.tool_rounds) is not int or self.tool_rounds < 0:
            raise ValueError("[wairu.side_chat] max_tool_rounds must be a nonnegative integer.")
        runtime = session._require_grimoire_runtime()
        self.system = runtime.render_system("wairu/repl/side_question")
        self.continuation = runtime.render("wairu/turn/continuation_direct_answer")

    async def ask(self, question, *, on_token=None, on_tool_activity=None):
        from wairu.repl.session import clean_assistant_text

        question = validate_question(question)
        identity = f"btw-{uuid4().hex}"
        with correlation_scope(identity):
            async with asyncio.timeout(self.timeout):
                tools = []
                if self.tool_rounds:
                    tools = await asyncio.to_thread(_workspace_readers, self.parent_dispatcher, self.workspace)
                route, options = await asyncio.to_thread(self._route, identity)
                dispatcher = ToolDispatcher(
                    self.client, identity, tools=tools, coding_loop=True, context_window=_WINDOW,
                    initial_history=self.history, retry_policy=RetryPolicy(max_attempts=1), moderation=self.moderation,
                    continuation_instruction=self.continuation, on_token=on_token, on_tool_activity=on_tool_activity,
                    **options,
                )
                try:
                    turn = await dispatcher.run_turn(question, self.system, max_tool_rounds=self.tool_rounds, **route)
                finally:
                    self.run_usage.merge_session(dispatcher.usage_tally)
                    self.client.discard_transient_state(dispatcher.session_id)
        answer = clean_assistant_text(turn.response_text)
        if not answer or turn.moderation or turn.tool_stop:
            raise ValueError(answer or "The side question ended without an answer.")
        self.history = [*self.history, ("user", question), ("assistant", answer[:_QUESTION_LIMIT])][-_WINDOW.max_history_turns:]
        return answer, dispatcher.usage_tally

    def _route(self, identity):
        from wairu.sessions.coding_pool import CodingPool
        from wairu.sessions.journal import default_journal
        from wairu.sessions.spending import BudgetLedger, require_guarded_chat
        from wairu.sessions.swarm_routes import MemberRoute

        guard = None
        if self.budget:
            require_guarded_chat(self.client)
            guard = BudgetLedger(default_journal(), str(self.workspace)).bind(self.budget, identity)
        if self.pool_name:
            if guard is None:
                raise ValueError("This side question needs the workspace budget for its configured pool.")
            pool = self.admitted_pool or CodingPool.preview(self.client, self.pool_name, guard.output_limit)
            return {}, {"spend_guard": guard, "coding_pool": pool}
        provider = self.client.get_provider(self.provider if self.provider != "default" else None)
        instance = self.provider if self.provider and self.provider != "default" else provider.get_name()
        model = self.model if self.model and self.model != "default" else provider.default_model
        if guard is None:
            return {"provider": instance, "model": model, "manual_route": True, "effort": self.effort}, {}
        selected = self.client.preview_chat_target(f"{instance}:{model}#{instance}", guarded_output_tokens=guard.output_limit)
        if selected.instance != instance:
            raise ValueError("The budgeted side question requires the selected configured instance.")
        route = MemberRoute(f"{instance}/{model}", selected.provider, instance)
        return {}, {"spend_guard": guard, "member_route": route}


def side_usage(tally) -> str:
    if not tally.calls:
        return "Side usage unavailable"
    detail = f"Side usage · {tally.input_tokens:,} in / {tally.output_tokens:,} out"
    if tally.priced_calls:
        detail += f" · est. ${tally.cost_usd:.4f} ({tally.priced_calls}/{tally.calls + tally.unmetered_calls} priced)"
    if tally.unmetered_calls:
        detail += f" · {tally.unmetered_calls} unmetered"
    return detail


def side_error(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "The side question timed out."
    if isinstance(exc, ValueError):
        return str(exc)
    logger.debug("Side question failed (%s)", type(exc).__name__)
    return "The side question failed. Check the selected route or workspace budget."
