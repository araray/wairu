"""Pace lookup-only recovery after a verified native OpenRouter reply is saved."""

import asyncio

_RECOVERY_DELAYS = (1.0, 2.0, 4.0, 7.0, 11.0, 15.0, 20.0, 25.0)
_RECOVERY_WINDOW = 95.0


async def recover_with_accounting_wait(lookup, *, after_dispatch=False, on_wait=None):
    """Retry the same saved generation while the provider's accounting catches up."""
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending

    clock = asyncio.get_running_loop().time
    cutoff = clock() + _RECOVERY_WINDOW
    delays = _RECOVERY_DELAYS if after_dispatch else (0.0, *_RECOVERY_DELAYS)
    pending = None
    notified = False
    for delay in delays:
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
    if pending is not None:
        raise pending
    raise OpenRouterAccountingPending("OpenRouter accounting is still pending for the saved native reply")
