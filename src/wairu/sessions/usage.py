# src/wairu/sessions/usage.py
"""
Session usage accounting — token/cost tally and budget warnings (F12).

:class:`UsageTally` accumulates per-call token usage (and best-effort USD
cost) across a session's LLM calls.  The
:class:`~wairu.sessions.tool_dispatch.ToolDispatcher` owns one tally per
session and records into it from llmcore's ``chat_with_usage`` return value
(or, for calls that bypass it, from the per-session introspection cache);
UIs read it back for the per-turn REPL footer, ``/cost``, and the fly
completion summary.

:class:`BudgetWatcher` implements ``[wairu.budget]``: when the tally
crosses ``warn_tokens`` / ``warn_usd`` it yields ONE warning message per
threshold (never repeated).  Both thresholds default to 0 = off, so
nothing warns unless the user opts in.

This module is dependency-free (no llmcore import) so it can be used from
tests and UIs without the full stack.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional

__all__ = [
    "BudgetWatcher",
    "UsageTally",
    "build_budget_watcher",
    "format_usage_footer",
]

logger = logging.getLogger(__name__)


class WorkerSpendStopped(RuntimeError):
    """A new model request was denied by the worker's observed-spend limit."""

    def __init__(self, message: str):
        super().__init__(message)
        self.tools: list[str] = []


class WorkerSpendLimit:
    """Track one fee or estimate per request for the worker's entire run."""

    def __init__(self, limit: float):
        self.limit = Decimal(str(limit))
        self.spent = Decimal(0)
        self.missing = False

    def record(self, fee, estimate):
        amount = nonnegative_usd(fee)
        if amount is None:
            amount = nonnegative_usd(estimate)
        if amount is None:
            self.missing = True
        else:
            self.spent += Decimal(str(amount))

    def require_next_request(self):
        if self.spent >= self.limit:
            raise WorkerSpendStopped(f"worker_cost_limit: Observed worker spend ${self.spent:f} reached ${self.limit:f}")
        if self.missing:
            raise WorkerSpendStopped("worker_cost_unavailable: A completed model request had no fee or usable estimate")

_TOKEN_SOURCE_LABELS = {
    "provider": "provider-reported", "estimate": "locally estimated", "ledger": "from spending receipts",
    "recorded": "from stored counts", "unclassified": "source unverified",
}


def format_token_sources(sources: dict) -> str:
    return " · ".join(f"{count:,} {label}" for key, label in _TOKEN_SOURCE_LABELS.items() if (count := sources.get(key)))


@dataclass(frozen=True)
class UsageRoute:
    """Identity from a usage observation that actually served a call."""

    provider: str | None
    model: str
    instance: str | None = None

    @classmethod
    def observed(cls, provider, model, instance=None) -> UsageRoute | None:
        if model and (provider or instance):
            return cls(provider or instance, model, instance if provider and provider != instance else None)
        return None


def estimate_route_cost(client, route: UsageRoute, prompt_tokens, completion_tokens, **details) -> float | None:
    """Use the instance tariff when present, then the observed adapter's card."""
    estimator = getattr(client, "estimate_cost", None)
    if not callable(estimator):
        return None
    namespaces = tuple(dict.fromkeys(name for name in (route.instance, route.provider) if name))
    get_card = getattr(client, "get_model_card", None)
    try:
        if len(namespaces) == 2 and callable(get_card):
            instance, provider = namespaces
            namespaces = (instance,) if get_card(instance, route.model) is not None else (provider,)
        for namespace in namespaces:
            estimate = estimator(
                provider_name=namespace, model_name=route.model,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, **details,
            )
            source = getattr(estimate, "pricing_source", None)
            if source == "unavailable":
                continue
            if source == "model_card" and getattr(estimate, "currency", None) == "USD":
                cost = getattr(estimate, "total_cost", None)
                if type(cost) in (int, float) and cost >= 0 and math.isfinite(cost):
                    return float(cost)
            break
    except Exception as exc:
        logger.debug("Local route pricing unavailable (%s)", type(exc).__name__)
    return None


def estimate_usage_cost(client, route: UsageRoute, usage: Mapping) -> float | None:
    """Price one complete usage sample with confirmed cache-write semantics."""
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(type(count) is not int or count < 0 for count in (prompt, completion)):
        return None
    reads = usage.get("cached_tokens") or 0
    writes = usage.get("cache_write_tokens") or 0
    extended = usage.get("cache_write_12h_tokens") or 0
    write_in_prompt = usage.get("cache_write_in_prompt")
    if not 0 <= extended <= writes or (writes and type(write_in_prompt) is not bool):
        return None
    prompt -= writes if write_in_prompt else 0
    if not 0 <= reads <= prompt:
        return None
    reasoning = usage.get("reasoning_tokens")
    return estimate_route_cost(
        client, route, prompt, completion, cached_tokens=reads, cache_write_tokens=writes,
        **({"cache_write_12h_tokens": extended} if extended else {}),
        **({"reasoning_tokens": reasoning} if type(reasoning) is int and 0 <= reasoning <= completion else {}),
    )


def nonnegative_usd(value) -> float | None:
    if type(value) in (int, float) and value >= 0:
        try:
            return float(value) if math.isfinite(value) else None
        except OverflowError:
            pass
    return None


def format_reported_fees(total: float | None, reported: int, calls: int) -> str | None:
    if not reported:
        return None
    amount = f"${total:.6f} USD" if nonnegative_usd(total) is not None else "Subtotal unavailable"
    return f"{amount} · {reported:,}/{calls:,} reported"


def format_estimated_cost(total: float | None, priced: int, calls: int) -> str | None:
    if not priced:
        return None
    amount = f"${total:.6f} USD" if nonnegative_usd(total) is not None else "Subtotal unavailable"
    return f"{amount} · {priced:,}/{calls:,} priced"


@dataclass
class TokenDetails:
    """Optional provider counts and their independent sample coverage."""

    tokens: Counter[str] = field(default_factory=Counter)
    samples: Counter[str] = field(default_factory=Counter)
    cache_read_input: int = 0

    @classmethod
    def observed(cls, usage: Mapping) -> TokenDetails:
        result = cls()
        for key, total in (
            ("cached_tokens", "prompt_tokens"),
            ("cache_write_tokens", None),
            ("cache_write_12h_tokens", "cache_write_tokens"),
            ("reasoning_tokens", "completion_tokens"),
        ):
            value = usage.get(key)
            if type(value) is not int or value < 0:
                continue
            subtotal = usage.get(total) if total else None
            if total and (type(subtotal) is not int or value > subtotal):
                continue
            result.tokens[key] = value
            result.samples[key] = 1
            if key == "cached_tokens":
                result.cache_read_input = subtotal
        return result

    def merge(self, other: TokenDetails) -> None:
        self.tokens.update(other.tokens)
        self.samples.update(other.samples)
        self.cache_read_input += other.cache_read_input


@dataclass
class RouteUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    unmetered_calls: int = 0
    partial_calls: int = 0
    priced_calls: int = 0
    cost_usd: float = 0.0
    reported_fees_usd: float = 0.0
    fee_calls: int = 0
    token_details: TokenDetails = field(default_factory=TokenDetails)
    token_sources: Counter[str] = field(default_factory=Counter)

    def merge(self, other: RouteUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.unmetered_calls += other.unmetered_calls
        self.partial_calls += other.partial_calls
        self.priced_calls += other.priced_calls
        self.cost_usd += other.cost_usd
        self.reported_fees_usd += other.reported_fees_usd
        self.fee_calls += other.fee_calls
        self.token_details.merge(other.token_details)
        self.token_sources.update(other.token_sources)


@dataclass
class UsageTally:
    """Accumulated LLM token/cost usage for one session (F12).

    Two granularities are tracked: session totals (``input_tokens`` /
    ``output_tokens`` / ``calls`` / ``cost_usd``) and a "current turn"
    slice (``turn_*``) reset by :meth:`begin_turn` — one turn corresponds
    to one ``ToolDispatcher.run_turn`` invocation, which may issue several
    LLM calls (tool rounds).

    Cost is best-effort: calls whose model has no pricing data (local
    models) or whose usage could not be read count toward the token totals
    (or ``unmetered_calls``) but not toward ``cost_usd``;
    :attr:`cost_available` is only true once at least one call was priced.

    Attributes:
        input_tokens: Total prompt tokens across metered calls.
        output_tokens: Total completion tokens across metered calls.
        calls: Number of metered LLM calls (usage was reported).
        unmetered_calls: Calls that completed without usage information.
        cost_usd: Accumulated estimated cost over priced calls only.
        priced_calls: Number of calls that contributed to ``cost_usd``.
        reported_fees_usd: Sum of observed provider fees, including fee-only calls.
        fee_calls: Number of calls with a provider-reported USD fee.
        turns: Number of :meth:`begin_turn` invocations.
        turn_*: Same counters, for the current turn only.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    unmetered_calls: int = 0
    cost_usd: float = 0.0
    priced_calls: int = 0
    turns: int = 0
    turn_input_tokens: int = 0
    turn_output_tokens: int = 0
    turn_calls: int = 0
    turn_unmetered_calls: int = 0
    turn_cost_usd: float = 0.0
    turn_priced_calls: int = 0
    partial_calls: int = 0
    turn_partial_calls: int = 0
    routes: dict[UsageRoute, RouteUsage] = field(default_factory=dict)
    turn_routes: dict[UsageRoute, RouteUsage] = field(default_factory=dict)
    provider_tools: dict[str, int] = field(default_factory=dict)
    turn_provider_tools: dict[str, int] = field(default_factory=dict)
    reported_fees_usd: float = 0.0
    fee_calls: int = 0
    turn_reported_fees_usd: float = 0.0
    turn_fee_calls: int = 0
    token_details: TokenDetails = field(default_factory=TokenDetails)
    turn_token_details: TokenDetails = field(default_factory=TokenDetails)
    token_sources: Counter[str] = field(default_factory=Counter)
    turn_token_sources: Counter[str] = field(default_factory=Counter)

    @property
    def total_tokens(self) -> int:
        """Session input + output tokens across metered calls."""
        return self.input_tokens + self.output_tokens

    @property
    def turn_total_tokens(self) -> int:
        """Current-turn input + output tokens across metered calls."""
        return self.turn_input_tokens + self.turn_output_tokens

    @property
    def cost_available(self) -> bool:
        """Whether ``cost_usd`` is meaningful (>= 1 priced call)."""
        return self.priced_calls > 0

    @property
    def turn_cost_available(self) -> bool:
        """Whether ``turn_cost_usd`` is meaningful (>= 1 priced call)."""
        return self.turn_priced_calls > 0

    def begin_turn(self) -> None:
        """Start a new turn: bump ``turns`` and reset the ``turn_*`` slice."""
        self.turns += 1
        self.turn_input_tokens = 0
        self.turn_output_tokens = 0
        self.turn_calls = 0
        self.turn_unmetered_calls = 0
        self.turn_cost_usd = 0.0
        self.turn_priced_calls = 0
        self.turn_partial_calls = 0
        self.turn_reported_fees_usd = 0.0
        self.turn_fee_calls = 0
        self.turn_token_details = TokenDetails()
        self.turn_token_sources.clear()
        self.turn_routes.clear()
        self.turn_provider_tools.clear()

    def record_provider_tool(self, name: str) -> None:
        self.provider_tools[name] = self.provider_tools.get(name, 0) + 1
        self.turn_provider_tools[name] = self.turn_provider_tools.get(name, 0) + 1

    def record_call(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        cost_usd: Optional[float] = None,
        route: UsageRoute | None = None,
        complete: bool = True,
        source: str | None = None,
    ) -> None:
        """Fold one metered LLM call into the tally.

        Args:
            input_tokens: Prompt tokens of the call.
            output_tokens: Completion tokens of the call.
            cost_usd: Estimated USD cost of the call, or ``None`` when no
                pricing was available (the call still counts its tokens).
            route: Serving identity from the usage observation, if known.
            complete: Whether both input and output counts were available.
            source: Provenance of the recorded token counts, when classified.
        """
        input_tokens = max(0, int(input_tokens))
        output_tokens = max(0, int(output_tokens))
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
        self.turn_input_tokens += input_tokens
        self.turn_output_tokens += output_tokens
        self.turn_calls += 1
        if source in _TOKEN_SOURCE_LABELS:
            self.token_sources[source] += 1
            self.turn_token_sources[source] += 1
        if not complete:
            self.partial_calls += 1
            self.turn_partial_calls += 1
            cost_usd = None
        if cost_usd is not None:
            self.cost_usd += float(cost_usd)
            self.priced_calls += 1
            self.turn_cost_usd += float(cost_usd)
            self.turn_priced_calls += 1
        if route is not None:
            self._record_route(route, RouteUsage(
                input_tokens=input_tokens, output_tokens=output_tokens, calls=1, partial_calls=int(not complete),
                priced_calls=int(cost_usd is not None), cost_usd=float(cost_usd) if cost_usd is not None else 0.0,
                token_sources=Counter({source: 1}) if source in _TOKEN_SOURCE_LABELS else Counter(),
            ))

    def record_unmetered(self, *, route: UsageRoute | None = None) -> None:
        """Count one LLM call that completed without usage information."""
        self.unmetered_calls += 1
        self.turn_unmetered_calls += 1
        if route is not None:
            self._record_route(route, RouteUsage(unmetered_calls=1))

    def record_reported_fee(self, amount, *, route: UsageRoute | None = None) -> None:
        """Attach a provider-reported USD fee to one observed call."""
        if (fee := nonnegative_usd(amount)) is None:
            return
        self.reported_fees_usd += fee
        self.fee_calls += 1
        self.turn_reported_fees_usd += fee
        self.turn_fee_calls += 1
        if route is not None:
            self._record_route(route, RouteUsage(reported_fees_usd=fee, fee_calls=1))

    def record_token_details(self, usage: Mapping, *, route: UsageRoute | None = None) -> None:
        details = TokenDetails.observed(usage)
        if not details.samples:
            return
        self.token_details.merge(details)
        self.turn_token_details.merge(details)
        if route is not None:
            self._record_route(route, RouteUsage(token_details=details))

    def _record_route(self, route: UsageRoute, usage: RouteUsage) -> None:
        self.routes.setdefault(route, RouteUsage()).merge(usage)
        self.turn_routes.setdefault(route, RouteUsage()).merge(usage)

    def merge_session(self, other: "UsageTally") -> None:
        """Fold another tally's SESSION totals into this one (F10 subagents).

        A spawned sub-agent runs on its own dispatcher with its own
        :class:`UsageTally`; when it finishes, its lifetime usage is folded
        into the parent tally so the parent's ``/cost`` and budget accounting
        reflect the work done on its behalf.  Only the session-level counters
        aggregate — the ``turn_*`` slice (which meters the parent's current
        ``run_turn``) is deliberately left untouched, so a child's cost does
        not distort the parent's per-turn footer.

        Args:
            other: The child :class:`UsageTally` to fold in.
        """
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.unmetered_calls += other.unmetered_calls
        self.cost_usd += other.cost_usd
        self.priced_calls += other.priced_calls
        self.reported_fees_usd += other.reported_fees_usd
        self.fee_calls += other.fee_calls
        self.partial_calls += other.partial_calls
        self.token_details.merge(other.token_details)
        self.token_sources.update(other.token_sources)
        for route, usage in other.routes.items():
            self.routes.setdefault(route, RouteUsage()).merge(usage)
        for name, count in other.provider_tools.items():
            self.provider_tools[name] = self.provider_tools.get(name, 0) + count


def format_usage_footer(tally: UsageTally, turn: int) -> Optional[str]:
    """Render the dim one-line per-turn usage footer (F12).

    Format: ``tokens: in 1,234 / out 56 · turn 3 · est $0.0123`` — token
    counts are session totals; the cost segment appears only when at least
    one call was priced.  Returns ``None`` when the tally holds no metered
    usage at all (footer suppressed rather than showing zeros).

    Args:
        tally: The session :class:`UsageTally`.
        turn: The UI's turn counter (1-based).

    Returns:
        The footer line without any markup, or ``None`` to skip it.
    """
    if tally.calls <= 0:
        return None
    parts = [
        f"tokens: in {tally.input_tokens:,} / out {tally.output_tokens:,}",
        f"turn {turn}",
    ]
    if tally.cost_available:
        parts.append(f"est ${tally.cost_usd:.4f}")
    return " · ".join(parts)


@dataclass
class BudgetWatcher:
    """One-shot ``[wairu.budget]`` threshold watcher (F12).

    :meth:`check` compares a :class:`UsageTally` against the configured
    thresholds and returns the warning messages for thresholds crossed for
    the FIRST time — each threshold warns at most once per watcher
    lifetime.  A threshold <= 0 is off.

    Attributes:
        warn_tokens: Warn once when ``tally.total_tokens`` reaches this.
        warn_usd: Warn once when ``tally.cost_usd`` reaches this (only
            meaningful when cost was computable for >= 1 call).
    """

    warn_tokens: int = 0
    warn_usd: float = 0.0
    _tokens_warned: bool = field(default=False, init=False, repr=False)
    _usd_warned: bool = field(default=False, init=False, repr=False)

    def check(self, tally: UsageTally) -> list[str]:
        """Return the warnings newly triggered by ``tally`` (possibly empty)."""
        warnings: list[str] = []
        if self.warn_tokens > 0 and not self._tokens_warned:
            total = tally.total_tokens
            if total >= self.warn_tokens:
                self._tokens_warned = True
                # NOTE: no literal "[...]" here — the REPL prints this via
                # Rich, which would swallow it as markup.
                warnings.append(
                    f"Budget warning: session tokens {total:,} reached the "
                    f"warn_tokens={self.warn_tokens:,} threshold (wairu.budget)"
                )
        if self.warn_usd > 0 and not self._usd_warned and tally.cost_available:
            if tally.cost_usd >= self.warn_usd:
                self._usd_warned = True
                warnings.append(
                    f"Budget warning: estimated session cost ${tally.cost_usd:.4f} "
                    f"reached the warn_usd=${self.warn_usd:.2f} threshold (wairu.budget)"
                )
        return warnings


def build_budget_watcher(section: Any) -> Optional[BudgetWatcher]:
    """Build a :class:`BudgetWatcher` from a ``[wairu.budget]`` section.

    Args:
        section: The raw config mapping (missing/non-dict tolerated).

    Returns:
        A watcher when at least one threshold is > 0, else ``None``
        (budget warnings disabled — the default).
    """
    if not isinstance(section, dict):
        return None

    def _as_number(key: str) -> float:
        try:
            value = float(section.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0.0
        return value if value > 0 else 0.0

    warn_tokens = int(_as_number("warn_tokens"))
    warn_usd = _as_number("warn_usd")
    if warn_tokens <= 0 and warn_usd <= 0:
        return None
    return BudgetWatcher(warn_tokens=warn_tokens, warn_usd=warn_usd)
