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


def test_runtime_deferral_preserves_ordinary_pack_validation(tmp_path):
    from wairu.exceptions import ConfigurationError

    (tmp_path / "grimoire.yaml").write_text("name: user\nversion: 1.0.0\n")
    (tmp_path / "spells").mkdir()
    path = tmp_path / "spells" / "ordinary.spell.md"
    path.write_text(
        "---\nid: test/ordinary\nname: Ordinary\nrequires_runes: [missing/reader]\n"
        "---\n\n# SYSTEM\nA normal spell.\n"
    )
    with pytest.raises(ConfigurationError, match="missing/reader"):
        build_grimoire_runtime({"user_repo_path": str(tmp_path)})
