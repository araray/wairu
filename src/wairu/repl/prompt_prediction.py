"""Budgeted, transient next-prompt predictions for the AVUI composer."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from wairu.sessions.journal import default_journal
from wairu.sessions.resilience import SingleModelAttempt
from wairu.sessions.spending import BudgetLedger, require_guarded_chat
from wairu.sessions.usage import UsageTally

logger = logging.getLogger(__name__)

DEBOUNCE_SECONDS = 0.4
TIMEOUT_SECONDS = 8
VISIBLE_SECONDS = 30
_MESSAGE_BYTES = 2048
_OUTPUT_TOKENS = 64
_QUERY = "Suggest the user's next message from the completed exchange."


@dataclass(frozen=True)
class PredictionRequest:
    id: str
    conversation: str
    turn: int
    budget: str
    evidence: str


class PromptPrediction:
    def __init__(self, session):
        self.session = session
        read = getattr(session, "_wairu_config_section", None)
        config = read("prompt_prediction") if callable(read) else {}
        self.enabled = config.get("enabled") is True
        self.route = config.get("route")
        self.budget = config.get("budget")
        self.tally = UsageTally()
        self.unavailable = None
        if self.enabled:
            if not isinstance(self.route, str) or not self.route or not isinstance(self.budget, str) or not self.budget:
                self.unavailable = "Configure a prediction route and budget"
            elif self.budget == getattr(session, "_recorded_budget", None):
                self.unavailable = "Choose a separate prediction budget"

    def current(self, request):
        return (request.conversation, request.turn) == (self.session.session_id, self.session._turn_count)

    def capture(self):
        if not self.enabled or self.unavailable:
            return None
        pair = [row for row in self.session.get_transcript() if row.get("kind") != "tool_text"][-2:]
        if [row["role"] for row in pair] != ["user", "assistant"]:
            return None
        messages = []
        for row in pair:
            text = row["content"]
            if not isinstance(text, str) or not text.strip():
                return None
            abbreviated = text.encode("utf-8", errors="replace")[:_MESSAGE_BYTES].decode("utf-8", errors="ignore")
            messages.append({"role": row["role"], "text": abbreviated})
        return PredictionRequest(
            uuid4().hex, self.session.session_id, self.session._turn_count, self.budget,
            json.dumps(messages, ensure_ascii=False),
        )

    async def ask(self, request):
        from llmcore.exceptions import LLMCoreError

        client = self.session._llmcore
        schedule = None
        usage = None
        try:
            async with asyncio.timeout(TIMEOUT_SECONDS):
                require_guarded_chat(client)
                ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
                owner = f"prompt-prediction/{request.conversation}/{request.id}"
                guard = await asyncio.to_thread(ledger.bind, request.budget, owner, attempt_limit=1)
                cap = min(_OUTPUT_TOKENS, guard.output_limit)
                target = client.preview_chat_target(self.route, guarded_output_tokens=cap)
                dest = client.preview_chat_destination(target.spec())
                if not target.instance or dest.status != "resolved" or not dest.revision:
                    raise ValueError("Prediction route lacks a verifiable configured destination")
                system = self.session._require_grimoire_runtime().render_system("wairu/repl/prompt_prediction")
                schedule = SingleModelAttempt(target)
                text, usage = await client.chat_with_usage(
                    _QUERY, system_message=system, request_guidance=request.evidence,
                    target=target.spec(), expected_destinations={target.spec(): dest.revision},
                    request_schedule=schedule, spend_guard=guard, max_tokens=cap,
                    save_session=False, tools=None, enable_rag=False, native_search=False,
                )
                if (usage.configured_instance, usage.model) == schedule.route:
                    return _suggestion_text(text)
        except (LLMCoreError, AttributeError, OSError, ValueError, sqlite3.Error, TimeoutError) as exc:
            logger.debug("Prompt suggestion unavailable (%s)", type(exc).__name__)
        finally:
            if schedule is not None and schedule.used:
                if usage is not None and usage.prompt_tokens is not None and usage.completion_tokens is not None:
                    self.tally.record_call(usage.prompt_tokens, usage.completion_tokens)
                else:
                    self.tally.record_unmetered()
        return None


def _suggestion_text(text):
    if not isinstance(text, str):
        return None
    text = text.strip(" \t\r\n")
    if not text or not text.isprintable() or text.startswith(("/", "!", "`")) or len(text) > 120:
        return None
    return text
