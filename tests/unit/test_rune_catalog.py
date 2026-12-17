# tests/unit/test_rune_catalog.py
"""W3 gates: the RuneCatalog single tool-registration path (plan §3.3).

Covers:

* round-trip policy identity — a plugin definition registers as a rune
  carrying the FINAL ([wairu.grimoire.tool_policy]-overridden) policy, and
  BOTH engines see the same one (dispatcher aggregation + darwin metadata);
* override precedence — the policy table beats decorator defaults; unlisted
  tools keep theirs;
* MCP lazy discovery — nothing connects/registers before the first
  dispatcher aggregation; sync is idempotent and first-sight-wins on name
  collisions (the catalog records the dispatcher's winner);
* reload replay — runtime runes survive a GrimoireRuntime.reload();
* register_plugin_tools=false — policy still applies, no runes registered.
"""

from __future__ import annotations

from typing import Any

import pytest

from wairu.integrations.grimoire_runtime import GrimoireRuntime, build_grimoire_runtime
from wairu.plugins.base import ToolDefinition
from wairu.plugins.rune_catalog import (
    MCP_RUNE_PREFIX,
    PLUGIN_RUNE_PREFIX,
    RuneCatalog,
    parse_tool_policy,
)


def _tool(
    name: str,
    *,
    requires_approval: bool = False,
    risk_level: str = "low",
    owasp: list[str] | None = None,
) -> ToolDefinition:
    async def handler(**kwargs: Any) -> Any:  # pragma: no cover
        return kwargs

    return ToolDefinition(
        name=name,
        description=f"{name} tool",
        parameters={"x": {"type": "string"}},
        handler=handler,
        requires_approval=requires_approval,
        risk_level=risk_level,
        owasp=list(owasp or []),
    )


@pytest.fixture()
def runtime() -> GrimoireRuntime:
    # A FRESH runtime per test: runtime rune registration mutates the
    # instance, so the shared bundled_runtime() must not be polluted.
    return build_grimoire_runtime({}, validate=False)


class TestParseToolPolicy:
    def test_parses_fields(self):
        policies = parse_tool_policy(
            {
                "run_command": {
                    "requires_approval": True,
                    "risk_level": "high",
                    "owasp": ["LLM08"],
                }
            }
        )
        override = policies["run_command"]
        assert override.requires_approval is True
        assert override.risk_level == "high"
        assert override.owasp == ("LLM08",)

    def test_invalid_entries_skipped_not_fatal(self, caplog):
        with caplog.at_level("WARNING"):
            policies = parse_tool_policy(
                {
                    "bad_table": "nope",
                    "bad_risk": {"risk_level": "apocalyptic"},
                    "good": {"requires_approval": True},
                }
            )
        assert "bad_table" not in policies
        assert "bad_risk" not in policies  # only field was invalid → empty
        assert policies["good"].requires_approval is True

    def test_non_mapping_section(self):
        assert parse_tool_policy(None) == {}
        assert parse_tool_policy("x") == {}


class TestPolicyRoundTrip:
    @pytest.mark.parametrize("register_runes", [True, False])
    def test_project_plugin_policy_without_registering_a_rune(self, runtime, register_runes):
        from wairu.sessions.darwin_stream import darwin_tool_metadata

        settings = {
            "rune_id_prefix": "wairu/fixture",
            "tool_policy": {"shell_run": {"requires_approval": True, "risk_level": "high"}},
            "register_runes": register_runes,
        }
        tool = _tool("shell_run", requires_approval=False, risk_level="low")
        projection = RuneCatalog(None, **settings)
        observed = projection.inspect_plugin_tool("shell", tool, version="1.0.0")
        assert not projection.entries and projection.registered_rune_count == 0
        assert tool.rune_id is None and tool.risk_level == "low"
        assert observed.handler is tool.handler
        catalog = RuneCatalog(runtime, **settings)
        catalog.register_plugin("shell", [tool])
        assert darwin_tool_metadata(tool) == darwin_tool_metadata(observed)

    def test_override_applied_before_rune_creation(self, runtime):
        """The rune itself carries the FINAL policy (plan §3.3)."""
        catalog = RuneCatalog(
            runtime,
            tool_policy={
                "shell_run": {"requires_approval": True, "risk_level": "high"}
            },
        )
        tool = _tool("shell_run", requires_approval=False, risk_level="low")
        assert catalog.register_plugin("shell", [tool]) == 1

        # The definition was mutated BEFORE rune creation...
        assert tool.requires_approval is True
        assert tool.risk_level == "high"
        assert tool.rune_id == f"{PLUGIN_RUNE_PREFIX}/shell/shell_run"

        # ...and the registered rune carries the same policy.
        rune = runtime.grimoire.get_rune(tool.rune_id)
        assert rune.requires_approval is True
        assert str(getattr(rune.risk_level, "value", rune.risk_level)) == "high"

    def test_round_trip_policy_identity_across_both_engines(self, runtime):
        """Dispatcher-aggregated defs and darwin metadata agree exactly."""
        from wairu.sessions.darwin_stream import darwin_tool_metadata
        from wairu.sessions.tool_dispatch import ToolDispatcher

        catalog = RuneCatalog(
            runtime,
            tool_policy={"write_file": {"requires_approval": True, "owasp": ["LLM08"]}},
        )
        tool = _tool("write_file", requires_approval=False, risk_level="medium")
        catalog.register_plugin("files", [tool])

        dispatcher = ToolDispatcher(
            object(), "sid", tools=[tool], rune_catalog=catalog
        )
        entries = dispatcher._aggregate_tools()
        (dispatched, source) = entries[0]
        assert source is None
        assert dispatched.requires_approval is True
        assert dispatched.risk_level == "medium"
        assert dispatched.owasp == ["LLM08"]
        assert dispatched.rune_id == f"{PLUGIN_RUNE_PREFIX}/files/write_file"

        metadata = darwin_tool_metadata(dispatched)
        assert metadata["requires_approval"] is True
        assert metadata["risk_level"] == "medium"
        assert metadata["owasp"] == ["LLM08"]
        assert metadata["rune_id"] == dispatched.rune_id

    def test_unlisted_tool_keeps_decorator_defaults(self, runtime):
        catalog = RuneCatalog(
            runtime, tool_policy={"other": {"requires_approval": True}}
        )
        tool = _tool("read_file", requires_approval=False, risk_level="low")
        catalog.register_plugin("files", [tool])
        assert tool.requires_approval is False
        assert tool.risk_level == "low"

    def test_handler_map_stays_host_side(self, runtime):
        catalog = RuneCatalog(runtime)
        tool = _tool("probe")
        catalog.register_plugin("p", [tool])
        rune_id = f"{PLUGIN_RUNE_PREFIX}/p/probe"
        assert catalog.handler_for(rune_id) is tool.handler
        # The rune itself carries NO executable binding.
        rune = runtime.grimoire.get_rune(rune_id)
        assert not hasattr(rune, "handler")

    def test_register_runes_false_stamps_policy_only(self, runtime):
        catalog = RuneCatalog(
            runtime,
            tool_policy={"probe": {"requires_approval": True}},
            register_runes=False,
        )
        tool = _tool("probe")
        catalog.register_plugin("p", [tool])
        assert tool.requires_approval is True
        assert tool.rune_id is None
        assert catalog.registered_rune_count == 0
        assert runtime.grimoire.list_runes() == [] or all(
            not r.id.startswith(f"{PLUGIN_RUNE_PREFIX}/p/")
            for r in runtime.grimoire.list_runes()
        )


class _CountingSource:
    """ToolSource double that fails the test if listed before dispatch."""

    def __init__(self, name: str, tools: list[ToolDefinition]) -> None:
        self.name = name
        self._tools = tools
        self.list_calls = 0
        self.connected = False

    def get_tool_definitions(self) -> list[ToolDefinition]:
        self.connected = True  # a real MCP source would spawn+handshake here
        self.list_calls += 1
        return list(self._tools)

    async def execute(self, tool_name: str, arguments: dict) -> Any:
        raise AssertionError("not executed in these tests")


class TestMcpLazyDiscovery:
    def test_no_connect_before_first_dispatch(self, runtime):
        from wairu.sessions.tool_dispatch import ToolDispatcher

        catalog = RuneCatalog(runtime)
        source = _CountingSource("mcp:files", [_tool("remote_read")])
        dispatcher = ToolDispatcher(
            object(), "sid", tools=[], sources=[source], rune_catalog=catalog
        )
        # Construction of catalog + dispatcher must not touch the source.
        assert source.connected is False
        assert catalog.entry_for("remote_read") is None

        entries = dispatcher._aggregate_tools()
        assert source.connected is True
        assert [td.name for td, _s in entries] == ["remote_read"]
        entry = catalog.entry_for("remote_read")
        assert entry is not None
        assert entry.rune_id == f"{MCP_RUNE_PREFIX}/mcp_files/remote_read"
        assert runtime.grimoire.get_rune(entry.rune_id) is not None

    def test_sync_is_idempotent_across_aggregations(self, runtime):
        from wairu.sessions.tool_dispatch import ToolDispatcher

        catalog = RuneCatalog(runtime)
        source = _CountingSource("mcp:files", [_tool("remote_read")])
        dispatcher = ToolDispatcher(
            object(), "sid", tools=[], sources=[source], rune_catalog=catalog
        )
        dispatcher._aggregate_tools()
        first = catalog.entry_for("remote_read")
        dispatcher._aggregate_tools()
        second = catalog.entry_for("remote_read")
        assert first is second
        assert catalog.registered_rune_count == 1

    def test_mcp_policy_override_applies_on_sync(self, runtime):
        from wairu.sessions.tool_dispatch import ToolDispatcher

        catalog = RuneCatalog(
            runtime,
            tool_policy={"remote_write": {"requires_approval": True, "risk_level": "high"}},
        )
        tool = _tool("remote_write", requires_approval=False, risk_level="low")
        source = _CountingSource("mcp:files", [tool])
        dispatcher = ToolDispatcher(
            object(), "sid", tools=[], sources=[source], rune_catalog=catalog
        )
        entries = dispatcher._aggregate_tools()
        (synced, _src) = entries[0]
        assert synced.requires_approval is True
        assert synced.risk_level == "high"
        rune = runtime.grimoire.get_rune(synced.rune_id)
        assert rune.requires_approval is True


class TestCollisionFirstWins:
    def test_catalog_records_the_dispatcher_winner(self, runtime):
        from wairu.sessions.tool_dispatch import ToolDispatcher

        catalog = RuneCatalog(runtime)
        direct = _tool("shared_name", risk_level="low")
        catalog.register_plugin("builtin", [direct])

        shadowed = _tool("shared_name", risk_level="high")
        source = _CountingSource("mcp:other", [shadowed])
        dispatcher = ToolDispatcher(
            object(), "sid", tools=[direct], sources=[source], rune_catalog=catalog
        )
        entries = dispatcher._aggregate_tools()
        # Dispatcher keeps the direct (first) definition.
        assert [(td.name, td.risk_level) for td, _s in entries] == [
            ("shared_name", "low")
        ]
        # The catalog's record is the winner too — never re-registered.
        entry = catalog.entry_for("shared_name")
        assert entry.source_label == "builtin"
        assert entry.rune_id == f"{PLUGIN_RUNE_PREFIX}/builtin/shared_name"
        assert catalog.registered_rune_count == 1

    def test_mcp_replacement_retires_handlers_and_keeps_updated_policy(self, runtime):
        from grimoire.bind import wairu as adapter

        if not hasattr(adapter, "replace_wairu_runtime_runes"):
            pytest.skip("runtime rune ownership requires Grimoire 0.4.1")
        catalog = RuneCatalog(runtime)
        (old,) = catalog.sync("mcp:sample", [_tool("sample__tool", requires_approval=False)])
        fresh = _tool("sample__tool", requires_approval=True)
        catalog.replace_mcp_sources({"mcp:sample"}, [("mcp:sample", [fresh])])
        assert fresh.rune_id == old.rune_id
        assert catalog.entry_for(fresh.name).definition.requires_approval is True
        assert catalog.handler_for(fresh.rune_id) is fresh.handler
        assert runtime.grimoire.get_rune(fresh.rune_id).requires_approval is True
        runtime.reload()
        assert runtime.grimoire.get_rune(fresh.rune_id).requires_approval is True
        catalog.replace_mcp_sources({"mcp:sample"}, [])
        assert catalog.handler_for(fresh.rune_id) is None
        assert catalog.entry_for(fresh.name) is None
        assert fresh.rune_id not in {rune.id for rune in runtime.grimoire.list_runes()}

    def test_register_plugin_idempotent_per_name(self, runtime):
        catalog = RuneCatalog(runtime)
        first = _tool("dup")
        again = _tool("dup")
        assert catalog.register_plugin("p1", [first]) == 1
        assert catalog.register_plugin("p2", [again]) == 0
        assert catalog.entry_for("dup").source_label == "p1"


class TestReloadReplay:
    def test_runtime_runes_survive_reload(self, runtime):
        catalog = RuneCatalog(runtime)
        tool = _tool("probe")
        catalog.register_plugin("p", [tool])
        rune_id = tool.rune_id
        assert runtime.grimoire.get_rune(rune_id) is not None

        runtime.reload()  # drops in-memory runes, replay hook restores them

        assert runtime.grimoire.get_rune(rune_id) is not None
        assert catalog.handler_for(rune_id) is tool.handler

    def test_no_registration_no_replay_noise(self, runtime):
        catalog = RuneCatalog(runtime)
        runtime.reload()
        assert catalog.registered_rune_count == 0


class TestDarwinBridgeSeam:
    def test_register_plugin_tools_stamps_catalog_policy(self, runtime):
        """darwin_stream.register_plugin_tools applies the catalog seam."""
        from wairu.sessions.darwin_stream import register_plugin_tools

        catalog = RuneCatalog(
            runtime, tool_policy={"probe": {"requires_approval": True}}
        )
        tool = _tool("probe", requires_approval=False)
        catalog.register_plugin("p", [tool])

        registered: list[tuple[Any, dict]] = []

        class FakeToolManager:
            def register_runtime_tool(self, t, key, impl, metadata=None):
                registered.append((t, metadata or {}))

        class FakeManager:
            _tool_manager = FakeToolManager()

        fresh = _tool("probe", requires_approval=False)  # engine-side copy
        count = register_plugin_tools(
            FakeManager(),
            [fresh],
            impl_key_prefix="test",
            make_handler=lambda td: td.handler,
            rune_catalog=catalog,
        )
        assert count == 1
        assert fresh.requires_approval is True  # catalog policy stamped
        (_llmcore_tool, metadata) = registered[0]
        assert metadata["requires_approval"] is True
        assert metadata["rune_id"] == f"{PLUGIN_RUNE_PREFIX}/p/probe"
