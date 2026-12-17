"""Persisted route contracts survive upgrades and reject ambiguous history forks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.swarm_routes import (
    OPERATOR_REPLAY_SCOPE,
    SWARM_TOOL_SCHEMA_VERSION,
    MemberRoute,
    RouteEvidenceError,
    canonical_worker_route,
    manifest_routes,
    operator_recovery_routes,
    read_member_route,
    worker_replay_config,
)
from wairu.sessions.swarm_submissions import bootstrap_route, validate_submission
from wairu.sessions.tool_dispatch import ToolDispatcher


def test_recorded_parent_only_admits_the_selected_swarm_index_generation(tmp_path):
    from wairu.sessions.journal import SessionJournal, contract_digest
    from wairu.sessions.swarm_index import parse_review_index
    from wairu.sessions.swarm_parent import coding_parent_start

    assert parse_review_index("review") == ("review", None)
    with pytest.raises(ValueError, match="generation after @"):
        parse_review_index("review@latest")
    generation = "a" * 32
    scope = {"code_index": f"review@{generation}"}
    effect = {"turn": "turn", "batch": "batch", "step": 0, "call_id": "review", "scope_sha256": contract_digest(scope)}
    receipt = SimpleNamespace(id="batch", workspace=str(tmp_path), parent="session")
    journal = SessionJournal(tmp_path / "journal")
    bound = {"stream": "turn", "workspace": receipt.workspace, "parent": receipt.parent, "category": "coding"}
    journal.append(**bound, expected_tail=0, command="open", kind="turn.opened",
                   body={"llmcore_session_id": receipt.parent, "swarm_scope": scope})
    journal.append(**bound, expected_tail=1, command="effect.started/0/review", kind="effect.started",
                   body={"proof": {"swarm": effect}})
    grant = {"collection": "review", "generation": generation, "source_root": "."}
    with journal.transaction() as db:
        assert coding_parent_start(db, receipt, effect, opened={
            "worker_checkpoint": {"version": 1}, "code_index_grant": grant,
        }) == 2
        with pytest.raises(ValueError, match="Recorded parent grant|recorded parent grant"):
            coding_parent_start(db, receipt, effect, opened={
                "worker_checkpoint": {"version": 1}, "code_index_grant": {**grant, "generation": "b" * 32},
            })


def test_historical_swarm_route_receipts():
    items = ["a", "b"]
    assert manifest_routes({"version": 1, "items": items}) == []
    record = {"grant": "cfg/org/model:1", "provider": "adapter"}
    assert (
        manifest_routes({"version": 2, "items": items, "member_routes": [record, record]})
        == [MemberRoute("cfg/org/model:1", "adapter")] * 2
    )


@pytest.mark.parametrize("choices", [[[]], [["glob", "glob"], None], ["glob", None]])
def test_invalid_initial_tools_cannot_be_positioned_in_a_swarm_manifest(choices):
    items = ["inspect", "search"]
    with pytest.raises(ValueError, match="tool name list or null per assignment"):
        validate_submission({"description": "Review files", "prompt_template": "{{item}}", "items": items,
                             "member_tool_schema_eager": choices})
    with pytest.raises(ValueError, match="tool name list or null per assignment"):
        manifest_routes({
            "version": SWARM_TOOL_SCHEMA_VERSION,
            "items": items,
            "worker_checkpoint": {"version": 1},
            "worker_tool_schema_profile": 1,
            "worker_tool_schema": {"tool_schema_budget": 1200, "member_tool_schema_eager": choices},
        })


def test_worker_effort_is_pinned_with_the_configured_target():
    route = MemberRoute("gateway/team/model:tag?effort=high", "deepseek", "gateway")
    assert canonical_worker_route("gateway:team/model:tag?effort=high") == route.grant
    assert canonical_worker_route(route.grant) == route.grant
    assert canonical_worker_route("pool:review") == "pool:review"
    assert read_member_route(route.record()) == route
    assert bootstrap_route([route.grant]) == ("gateway", "team/model:tag")
    assert route.request_options() == {
        "target": "gateway:team/model:tag#gateway?effort=high",
        "provider_name": "deepseek",
        "model_name": "team/model:tag",
        "thinking": {"type": "enabled"},
    }
    disabled = MemberRoute("gateway/team/model:tag?effort=none", "deepseek", "gateway")
    assert disabled.request_options()["thinking"] == {"type": "disabled"}
    with pytest.raises(ValueError, match="supported .*effort"):
        canonical_worker_route("gateway:team/model?effort=high&temperature=1")
    from wairu.sessions.turn_recovery import recorded_route_row, recorded_turn_route

    turn = SimpleNamespace(pool_name=None, managed_budget_route=None, opened={"budget_route": route.record()})
    recorded = recorded_turn_route(turn)
    assert recorded == {"provider": "gateway", "model": "team/model:tag", "effort": "high"}
    assert recorded_route_row(recorded) == ("Recorded route", "gateway:team/model:tag · effort high")


def test_selected_retry_routes_preserve_legacy_bootstrap_order():
    first = MemberRoute("original/alpha", "adapter", "original")
    second = MemberRoute("review/org/beta:2", "adapter", "review")
    opening = {"version": 2, "items": ["first", "retry"], "member_routes": [first.record(), second.record()]}
    selected = {"ordinal": 2, "requested_route": second.record()}
    assert operator_recovery_routes(opening, [selected]) == [first, second]
    scoped = operator_recovery_routes({**opening, "worker_replay_scope": OPERATOR_REPLAY_SCOPE}, [selected])
    assert scoped == [second]
    assert bootstrap_route(scoped) == ("review", "org/beta:2")


def test_pool_only_retry_bootstraps_from_a_saved_offer():
    pool = CodingPool("reviews", [{"instance": "review-pool", "model": "org/model"}], "saved-policy")
    assert bootstrap_route([pool]) == ("review-pool", "org/model")


def test_worker_retry_binds_selected_provider_and_shared_context_settings():
    route = MemberRoute("review/org/beta:2", "adapter", "review")
    config = {"llmcore": {"default_provider": "original", "default_model": "alpha", "mode": "chat"},
              "providers": {"original": {"key_ref": "source"}, "review": {"thinking": "disabled"}},
              "context_management": {"max_context_tokens": 4000}, "routing": {"enabled": True}}
    switched = {**config, "llmcore": {**config["llmcore"], "default_provider": "review", "default_model": "org/beta:2"},
                "providers": {"review": config["providers"]["review"]}}
    original = worker_replay_config(config, route)
    assert worker_replay_config(switched, route) == original
    changed_route = {**switched, "providers": {"review": {"thinking": "enabled"}}}
    assert worker_replay_config(changed_route, route) != original
    changed_context = {**switched, "context_management": {"max_context_tokens": 2000}}
    assert worker_replay_config(changed_context, route) != original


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


@pytest.mark.parametrize("change", [None, "before", "while waiting"])
async def test_unbudgeted_worker_binds_destination_before_dispatch_and_before_using_reply(change):
    original = "a" * 64
    different = "b" * 64
    revision = different if change == "before" else original
    usage = SimpleNamespace(provider="review", adapter_provider="deepseek", configured_instance="review", model="m")
    route = MemberRoute("review/m?effort=high", "deepseek", "review", original)
    requests = []

    def preview(target):
        assert target == route.target
        return SimpleNamespace(status="resolved", revision=revision)

    async def reply(**options):
        nonlocal revision
        requests.append(options)
        if change == "while waiting":
            revision = different
        return "review complete", usage

    dispatcher = ToolDispatcher(
        SimpleNamespace(chat_with_usage=reply, preview_chat_destination=preview), "worker", member_route=route,
    )
    if change is None:
        assert await dispatcher._send_chat_request({"message": "Review the parser"}) == "review complete"
    else:
        with pytest.raises(UnsettledTurn, match="admitted worker destination changed") as exc:
            await dispatcher._send_chat_request({"message": "Review the parser"})
        assert exc.value.state == "contract_changed"
    assert len(requests) == (0 if change == "before" else 1)
    if requests:
        assert requests[0]["target"] == "review:m#review?effort=high"
