"""Darwin worker capability checks and native reader grouping."""

import sys
from types import SimpleNamespace

import pytest

from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.swarm_darwin import admit_darwin_binding, combine_range_calls, run_darwin_worker


async def test_darwin_worker_checks_llmcore_capabilities_before_importing_replay(monkeypatch):
    monkeypatch.setitem(sys.modules, "llmcore.agents.cognitive.hosted_replay", None)
    client = SimpleNamespace(
        describe_hosted_tool_engine=lambda *args: pytest.fail("Incomplete runtime must be rejected before probing it"),
        supports_saved_buffered_tool_results=True,
    )
    with pytest.raises(ValueError, match="require llmcore with hosted tool replay"):
        admit_darwin_binding(client, {})
    with pytest.raises(UnsettledTurn, match="llmcore lacks the worker's hosted tool replay") as stopped:
        await run_darwin_worker(SimpleNamespace(_llmcore=client), None)
    assert stopped.value.state == "engine_changed"


def test_darwin_worker_refuses_explicit_source_retirement_with_partial_projection_support():
    def describe(engine, *, project_history_results=False):
        pytest.fail("A partial runtime must not describe the advertised worker")

    client = SimpleNamespace(
        describe_hosted_tool_engine=describe, run_hosted_tool_engine=lambda: None,
        supports_saved_buffered_tool_results=True,
    )
    with pytest.raises(ValueError, match="requires llmcore with hosted history projection"):
        admit_darwin_binding(client, {"retire_stale_tool_sources": True})


def test_native_range_groups_keep_the_order_and_the_readers_limit():
    def call(ident, *paths):
        return {"id": ident, "name": "read_file_ranges", "arguments": {
            "ranges": [{"path": path} for path in paths],
        }}

    first = call("read-1", "cli.py")
    second = call("read-2", "README.md", "tests/test_cli.py", "pyproject.toml")
    assert combine_range_calls([first, second]) == call(
        "read-1", "cli.py", "README.md", "tests/test_cli.py", "pyproject.toml",
    )
    assert combine_range_calls([first, second, call("read-3", "LICENSE")]) is None
    assert combine_range_calls([first, first]) is None
    assert combine_range_calls([first, {**second, "name": "patch_file"}]) is None
    assert combine_range_calls([first, call("empty")]) is None
    assert combine_range_calls([first, {**second, "arguments": {"ranges": ["file.txt"]}}]) is None
