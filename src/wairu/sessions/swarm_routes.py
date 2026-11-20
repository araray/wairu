"""Exact model grants for review workers and their durable admission records."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass


class RouteEvidenceError(ValueError):
    """A completion lacks the route evidence required for its tool calls and answer."""


def split_route(grant: str) -> tuple[str, str]:
    if not isinstance(grant, str) or not re.fullmatch(r"[\w.-]+/[^?#\s]+", grant):
        raise ValueError("A swarm route must be a configured PROVIDER/MODEL")
    provider, model = grant.split("/", 1)
    return provider, model


@dataclass(frozen=True)
class MemberRoute:
    grant: str
    provider: str  # Adapter identity used in the producer's usage envelope.

    def __post_init__(self):
        split_route(self.grant)
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("Missing swarm route provider identity")

    @property
    def model(self) -> str:
        return self.grant.split("/", 1)[1]

    @property
    def target(self) -> str:
        instance, model = split_route(self.grant)
        return f"{instance}:{model}#{instance}"

    def record(self) -> dict[str, str]:
        return asdict(self)


def manifest_routes(opened: dict) -> list[MemberRoute]:
    version = opened.get("version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported swarm receipt version")
    if version == 1 and "member_routes" not in opened:
        return []
    records = opened.get("member_routes")
    if (
        version != 2 or opened.get("fork") or not isinstance(records, list)
        or len(records) != len(opened["items"]) or not records
    ):
        raise ValueError("Invalid swarm route manifest")
    if any(not isinstance(record, dict) or set(record) != {"grant", "provider"} for record in records):
        raise ValueError("Invalid swarm member route record")
    return [MemberRoute(**record) for record in records]


class RoutedWorkerSlots:
    """Prefer the least represented waiting route whenever a worker slot opens."""

    def __init__(self, routes: list[MemberRoute], limit: int):
        self.limit = limit
        self.pending = {i: (r.provider, r.model) for i, r in enumerate(routes, 1)}
        self.active = Counter()
        self.changed = asyncio.Condition()

    @asynccontextmanager
    async def slot(self, ordinal: int):
        route = self.pending[ordinal]
        acquired = False

        def eligible():
            if self.active.total() >= self.limit:
                return False
            first = min(self.pending, key=lambda i: (self.active[self.pending[i]], i))
            return ordinal == first

        try:
            async with self.changed:
                await self.changed.wait_for(eligible)
                del self.pending[ordinal]
                self.active[route] += 1
                acquired = True
                self.changed.notify_all()
            yield
        finally:
            async with self.changed:
                self.pending.pop(ordinal, None)
                if acquired:
                    self.active[route] -= 1
                self.changed.notify_all()
