"""Coverage for the durable role format and the actual parent-to-worker schema boundary."""

from copy import deepcopy

import pytest

from wairu.integrations.grimoire_runtime import build_grimoire_runtime
from wairu.plugins.base import ToolDefinition
from wairu.sessions.swarm_roles import (
    bind_role_readers,
    bind_worker,
    check_readers,
    freeze_readers,
    freeze_roles,
    manifest_roles,
    reader_catalog,
    role_packet,
)


def test_scoped_role_pins_the_parent_intersection_and_requires_a_new_receipt():
    from wairu.sessions.swarm_routes import SWARM_SCOPED_ROLES_VERSION, manifest_routes

    role = role_packet(bind_worker(None, "wairu/subagents/roles/explore"), "Host review protocol")
    scope = freeze_readers([
        (ToolDefinition(name, "Read", {}, lambda **kw: kw, rune_id=f"wairu/plugins/files/{name}"), None)
        for name in ("read_file", "read_file_lines", "grep")
    ])
    admitted = bind_role_readers(role, scope, 1)
    assert admitted["reader_tools"] == ["read_file_lines", "grep"]
    assert bind_role_readers(admitted, scope, 1) == admitted
    with pytest.raises(ValueError, match="differ from its archived role"):
        bind_role_readers(admitted, scope[:-1], 1)
    with pytest.raises(ValueError, match="none of the scoped role's permitted readers"):
        bind_role_readers(role, scope[:1], 1)
    manifest = {
        "version": SWARM_SCOPED_ROLES_VERSION, "items": ["restricted", "ordinary"],
        **freeze_roles([admitted, None], "base", scope),
    }
    assert manifest_roles(manifest) == [admitted, None]
    assert manifest_routes(manifest) == []
    with pytest.raises(ValueError, match="version 6"):
        manifest_roles({**manifest, "version": 4})
    with pytest.raises(ValueError, match="archived worker reader tools"):
        manifest_roles({**manifest, "reader_catalog": manifest["reader_catalog"][:-1]})


def test_worktree_role_requires_a_paired_position_and_remains_bound_to_it():
    from wairu.sessions.swarm_roles import admit_member_role, checked_launch_roles, worktree_instructions

    coder = "wairu/subagents/roles/worktree-coder"
    reviewer = "wairu/subagents/roles/regression"
    binding = {"assignment": "a" * 32, "owned_paths": ["src/module.py"]}
    selection = {"items": ["read", "edit"], "member_roles": [reviewer, coder]}
    with pytest.raises(ValueError, match="managed worktree"):
        checked_launch_roles(None, selection)
    with pytest.raises(ValueError, match="read-only positions"):
        checked_launch_roles(None, {**selection, "member_worktrees": [binding["assignment"], None]})
    bound = checked_launch_roles(None, {**selection, "member_worktrees": [None, binding["assignment"]]})
    packet = role_packet(bound[coder], worktree_instructions("Worktree sandbox", binding))
    packet["worktree_assignment"] = binding["assignment"]
    checkout_tool = ToolDefinition("read_file_lines", "Read", {}, lambda **kw: kw)
    assert admit_member_role(packet, [], 2, checkout=binding, writer_tools=[(checkout_tool, None)]) == packet
    with pytest.raises(ValueError, match="different worktree"):
        admit_member_role(packet, [], 2, checkout={**binding, "assignment": "b" * 32})


def test_scoped_role_exposes_pinned_search_only_with_a_read_back_tool():
    from wairu.sessions.swarm_index import INDEX_READER, INDEX_READER_RUNE, ReviewIndexReader

    scope = "wairu/plugins/files/"
    grep = ToolDefinition("grep", "Find text", {}, lambda **kw: kw, rune_id=scope + "grep")
    reader = ToolDefinition("read_file_lines", "Read", {}, lambda **kw: kw, rune_id=scope + "read_file_lines")
    index = ReviewIndexReader(None, None, {"collection": "review", "generation": "a" * 32}).definition()
    assert index.rune_id == INDEX_READER_RUNE
    role = role_packet(bind_worker(None, "wairu/subagents/roles/explore"), "Host review protocol")
    assert bind_role_readers(role, [(grep, None), (index, None)], 1)["reader_tools"] == ["grep"]
    bound = bind_role_readers(role, [(grep, None), (reader, None), (index, None)], 1)
    assert bound["reader_tools"] == ["grep", "read_file_lines", INDEX_READER]
    required_index = {**role, "required_runes": [INDEX_READER_RUNE]}
    with pytest.raises(ValueError, match="requires ungranted reader runes"):
        bind_role_readers(required_index, [(grep, None), (index, None)], 1)


def test_worker_catalog_isolated_and_receipt_rejects_damaged_instructions():
    role = role_packet(bind_worker(None, "wairu/subagents/roles/recovery"), "Host review protocol")
    td = ToolDefinition("read", "Read", {"path": {"type": "string"}}, lambda **kw: kw)
    frozen = freeze_readers([(td, None)])
    assert frozen[0][0].handler is td.handler
    td.parameters["path"]["type"] = "integer"
    assert reader_catalog(frozen) != reader_catalog([(td, None)])
    manifest = {
        "version": 4,
        "items": ["a", "b", "c"],
        **freeze_roles([role, None, role], "base", frozen),
    }
    assert manifest_roles(manifest) == [role, None, role]
    assert len(manifest["role_bindings"]) == 1
    for changes in (
        {"version": 3},
        {"member_roles": [None] * 3},
        {"member_roles": ["unknown"]},
        {"reader_catalog": []},
    ):
        with pytest.raises(ValueError):
            manifest_roles({**manifest, **changes})
    damaged = deepcopy(manifest)
    next(iter(damaged["role_bindings"].values()))["system"] += "changed"
    with pytest.raises(ValueError, match="Damaged"):
        manifest_roles(damaged)
    with pytest.raises(ValueError, match="Member 2"):
        check_readers(role, [], 2)


def test_reopening_a_saved_swarm_does_not_retarget_the_live_tool(tmp_path):
    from wairu.plugins.rune_catalog import RuneCatalog
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.tool_dispatch import ToolDispatcher

    runtime = build_grimoire_runtime({"user_repo_path": str(tmp_path / "roles")})
    catalog = RuneCatalog(runtime)
    dispatcher = ToolDispatcher(None, "session", rune_catalog=catalog)
    source = LocalSwarm(dispatcher, object(), journal=SessionJournal(tmp_path / "journal"))
    dispatcher.add_source(source)
    source.set_enabled(True, roles=["wairu/subagents/roles/recovery"], archive_roles=True)
    earlier = source.admit_recorded_scope()
    source.set_enabled(True, roles=["wairu/subagents/roles/explore"], archive_roles=True)
    current = source.admit_recorded_scope()
    recovery = source.copy_for_recorded_scope(earlier)
    assert recovery.recorded_scope() == earlier
    assert source.recorded_scope() == current
    for instance, scope in ((source, current), (recovery, earlier)):
        [tool] = instance.get_tool_definitions()
        assert tool.handler.__self__ is instance
        assert tool.parameters["properties"]["role"]["enum"] == scope["roles"]
    [(saved_tool, saved_owner)] = dispatcher._aggregate_tools(swarm_recovery=(source, recovery))
    assert saved_owner is recovery and saved_tool.handler.__self__ is recovery
    assert catalog.entry_for(saved_tool.name) is None
    [(live_tool, live_owner)] = dispatcher._aggregate_tools()
    assert live_owner is source and live_tool.handler.__self__ is source
    assert saved_tool.rune_id == live_tool.rune_id == "wairu/plugins/subagents/agent_swarm"
    assert catalog.handler_for(live_tool.rune_id).__self__ is source


def test_terminal_swarm_grant_is_local_to_its_conversation_and_workspace(tmp_path, monkeypatch):
    from wairu.plugins.swarm import LocalSwarm
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_history import ParentHistory
    from wairu.sessions.tool_dispatch import ToolDispatcher

    monkeypatch.chdir(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    original = LocalSwarm(ToolDispatcher(None, "owner"), object(), journal=journal)
    original.set_enabled(True, allow_fork=True, roles=["wairu/subagents/roles/recovery"], archive_roles=True,
                         accept_attached_retries=True)
    original._history = ParentHistory("owner", ("message",), "0" * 64, "deepseek", "deepseek-flash")
    grant = original.terminal_grant()
    assert grant.scope["history"] is None
    assert original.recorded_scope()["history"]["message_ids"] == ["message"]

    other = LocalSwarm(ToolDispatcher(None, "other"), object(), journal=journal)
    with pytest.raises(ValueError, match="different workspace or conversation"):
        other.restore_terminal_grant(grant)
    assert other.recorded_scope() is None

    restored = LocalSwarm(ToolDispatcher(None, "owner"), object(), journal=journal)
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    with monkeypatch.context() as context:
        context.chdir(alternate)
        with pytest.raises(ValueError, match="different workspace or conversation"):
            restored.restore_terminal_grant(grant)
        assert restored.recorded_scope() is None

    restored.restore_terminal_grant(grant)
    assert restored.recorded_scope() == {**original.recorded_scope(), "history": None}
    assert restored.accept_attached_retries


def test_runtime_deferral_preserves_ordinary_pack_validation(tmp_path):
    from wairu.exceptions import GrimoireStartupError

    (tmp_path / "grimoire.yaml").write_text("name: user\nversion: 1.0.0\n")
    (tmp_path / "spells").mkdir()
    path = tmp_path / "spells" / "ordinary.spell.md"
    path.write_text(
        "---\nid: test/ordinary\nname: Ordinary\nrequires_runes: [missing/reader]\n"
        "---\n\n# SYSTEM\nA normal spell.\n"
    )
    with pytest.raises(GrimoireStartupError, match="test/ordinary") as error:
        build_grimoire_runtime({"user_repo_path": str(tmp_path)})
    assert error.value.diagnostic["reason"] == "layer_validation_failed"
    assert error.value.diagnostic["layer"] == "user"
    assert error.value.diagnostic["artifact_id"] == "test/ordinary"
    assert error.value.diagnostic["field"] == "requires_runes"
    assert "missing/reader" not in str(error.value)
