"""Persisted route contracts survive upgrades and reject ambiguous history forks."""

import pytest

from wairu.sessions.swarm_routes import MemberRoute, manifest_routes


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
