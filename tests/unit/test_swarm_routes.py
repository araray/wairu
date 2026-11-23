"""Persisted route contracts survive upgrades and reject ambiguous history forks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.sessions.swarm_routes import MemberRoute, RouteEvidenceError, manifest_routes
from wairu.sessions.tool_dispatch import ToolDispatcher


def test_historical_swarm_route_receipts():
    items = ["a", "b"]
    assert manifest_routes({"version": 1, "items": items}) == []
    record = {"grant": "cfg/org/model:1", "provider": "adapter"}
    assert (
        manifest_routes({"version": 2, "items": items, "member_routes": [record, record]})
        == [MemberRoute("cfg/org/model:1", "adapter")] * 2
    )


def test_inherited_routes_require_one_matching_configured_parent():
    record = {"grant": "cfg/org/model:1", "provider": "adapter", "instance": "cfg"}
    opened = {
        "version": 2,
        "items": ["a", "b"],
        "member_routes": [record, record],
        "fork": {"provider": "adapter", "model": "org/model:1", "instance": "cfg"},
    }
    assert [r.target for r in manifest_routes(opened)] == ["cfg:org/model:1#cfg"] * 2
    for changed in [
        {"member_routes": [record]},
        {"member_routes": [record, {**record, "instance": "other"}]},
        {"fork": {**opened["fork"], "instance": "another"}},
        {"member_routes": [record, None]},
        {"version": 1},
        {"version": True},
        {"version": 3},
    ]:
        with pytest.raises(ValueError):
            manifest_routes({**opened, **changed})


@pytest.mark.parametrize(("adapter", "instance", "accepted"), [
    ("deepseek", "review-fast", True), ("another", "review-fast", False), ("deepseek", "review-slow", False),
])
async def test_buffered_worker_checks_the_serving_adapter_and_configured_instance(adapter, instance, accepted):
    usage = SimpleNamespace(provider=instance, adapter_provider=adapter, configured_instance=instance, model="m")
    client = SimpleNamespace(chat_with_usage=AsyncMock(return_value=("review complete", usage)))
    dispatcher = ToolDispatcher(client, "worker", member_route=MemberRoute("review-fast/m", "deepseek", "review-fast"))
    if accepted:
        assert await dispatcher._send_chat_request({"message": "Review the parser"}) == "review complete"
        assert dispatcher.last_service == {
            "provider": "review-fast", "adapter_provider": "deepseek", "configured_instance": "review-fast", "model": "m",
        }
    else:
        with pytest.raises(RouteEvidenceError, match="pinned route"):
            await dispatcher._send_chat_request({"message": "Review the parser"})
