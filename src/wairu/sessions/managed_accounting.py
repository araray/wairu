"""Pace lookup-only recovery after a verified native OpenRouter reply is saved."""

import asyncio
import math
from itertools import chain, repeat

DEFAULT_ACCOUNTING_WAIT_SECONDS = 180
MAX_ACCOUNTING_WAIT_SECONDS = 900
LEGACY_ACCOUNTING_WAIT_SECONDS = 95
# Probe the publication window between the third and seventh seconds,
# then keep the original long-wait backoff.
_RECOVERY_DELAYS = (1.0, 2.0, 2.0, 2.0, 7.0, 11.0, 15.0, 20.0, 25.0)


def format_openrouter_reply_state(state: str) -> str:
    return {
        "unknown": "Saved OpenRouter reply awaiting accounting",
        "settled": "Saved OpenRouter reply ready to recover",
        "overrun": "Saved OpenRouter reply exceeded its reservation",
    }.get(state, "Saved OpenRouter reply awaiting charge verification")


def saved_reply_accounting_pending(error: BaseException):
    try:
        from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
    except ImportError:
        return None
    if isinstance(error, OpenRouterAccountingPending):
        return error
    cause = error.__cause__
    return cause if isinstance(cause, OpenRouterAccountingPending) else None


async def recover_with_accounting_wait(lookup, *, after_dispatch=False, initial_pending=None,
                                       on_wait=None, wait_seconds=None):
    """Retry the same saved generation while the provider's accounting catches up."""
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending

    seconds = LEGACY_ACCOUNTING_WAIT_SECONDS if wait_seconds is None else wait_seconds
    if seconds == 0:
        if not after_dispatch:
            return await lookup()
        if initial_pending is not None:
            raise initial_pending
        raise OpenRouterAccountingPending("OpenRouter accounting is still pending for the saved native reply")

    clock = asyncio.get_running_loop().time
    cutoff = clock() + seconds
    delays = _RECOVERY_DELAYS if after_dispatch else (0.0, *_RECOVERY_DELAYS)
    if seconds > LEGACY_ACCOUNTING_WAIT_SECONDS:
        delays = chain(delays, repeat(_RECOVERY_DELAYS[-1]))
    pending = initial_pending
    notified = False
    deadline = asyncio.timeout_at(cutoff)
    try:
        async with deadline:
            for delay in delays:
                error = pending.provider_error if pending is not None else None
                if error is not None and error.status_code == 429:
                    retry_after = error.retry_after_seconds
                    if isinstance(retry_after, (int, float)) and math.isfinite(retry_after):
                        delay = max(delay, retry_after)
                if clock() + delay >= cutoff:
                    break
                if delay:
                    if not notified and on_wait is not None:
                        on_wait("Waiting for OpenRouter to publish the charge for the saved reply.")
                        notified = True
                    await asyncio.sleep(delay)
                if clock() >= cutoff:
                    break
                try:
                    return await lookup()
                except OpenRouterAccountingPending as exc:
                    pending = exc
    except TimeoutError:
        if not deadline.expired():
            raise
    if pending is not None:
        raise pending
    raise OpenRouterAccountingPending("OpenRouter accounting is still pending for the saved native reply")
