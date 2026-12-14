"""Independent model evidence from the selected vLLM serving catalogs."""

import asyncio

from wairu.sessions.journal import contract_digest

VLLM_IDENTITY_POLICY = "vllm-serving-catalog-v1"
VLLM_IDENTITY = "vllm_model_identity_sha256"


async def vllm_council_catalogs(llm, seats, *, timeout):
    """Discover each admitted vLLM instance once, including pooled candidates."""
    from llmcore.exceptions import ConfigError, ProviderError

    get_provider = getattr(llm, "get_provider", None)
    if not callable(get_provider):
        return {}
    names = {
        name for seat in seats
        for name in ([offer["instance"] for offer in seat.pool.offers] if seat.pool else [seat.instance or seat.provider])
        if name
    }

    async def discover(name, provider):
        try:
            models = await asyncio.wait_for(provider.get_models_details(), timeout=timeout)
        except (AttributeError, ConfigError, NotImplementedError, ProviderError, TimeoutError):
            return name, {}
        aliases = {}
        for model in models:
            metadata = model.metadata or {}
            root, parent = metadata.get("root"), metadata.get("parent")
            identity = (
                contract_digest({"policy": VLLM_IDENTITY_POLICY, "root": root.strip(), "parent": (parent or "").strip()})
                if isinstance(root, str) and root.strip() and (parent is None or isinstance(parent, str)) else None
            )
            # Conflicting duplicate catalog IDs supply no identity evidence.
            aliases[model.id] = identity if aliases.get(model.id, identity) == identity else None
        return name, aliases

    requests = []
    for name in sorted(names):
        try:
            provider = get_provider(name)
        except ConfigError:
            continue  # Route admission will report the missing instance.
        if getattr(type(provider), "shared_chat_model_card_namespace", None) == "vllm":
            requests.append(discover(name, provider))
    return dict(await asyncio.gather(*requests))


def attach_vllm_identity(reply, seat, catalogs):
    """Attach catalog evidence only to an already matched serving reply."""
    if reply["status"] != "returned":
        return
    instance = reply.get("configured_instance")
    adapter, _, model = reply["resolved"].partition(":")
    reply.update(vllm_identity_fields(instance, adapter, model, reply.get("reported_model"), catalogs,
                                      requested_instance=seat.instance or seat.provider))


def vllm_identity_fields(instance, adapter, model, reported, catalogs, *, requested_instance=None):
    if instance not in catalogs and requested_instance not in catalogs and adapter != "vllm":
        return {}
    aliases = catalogs.get(instance, {})
    identity = aliases.get(model)
    return {VLLM_IDENTITY: identity if reported and aliases.get(reported) == identity else None}
