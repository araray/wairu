"""Drive the session latch, parent dispatcher, parallel child loops and actual file readers."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm, expand_swarm_prompts
from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.tool_dispatch import ToolDispatcher


@pytest.mark.parametrize(
    "items", [[], ["a"], ["a", ""], ["a", 2], ["a", "a"], list(map(str, range(129)))]
)
def test_invalid_batches_are_entirely_rejected(items):
    with pytest.raises(ValueError):
        expand_swarm_prompts("Review", "Review {{item}}", items)


def test_expansion_is_literal_and_accepts_128():
    items = [str(n) for n in range(127)] + ["{{item}}"]
    assert expand_swarm_prompts("Review", "Review {{item}}", items)[-1] == "Review {{item}}"


class ReviewProvider:
    def __init__(self):
        self.raw = {}
        self.children = {}
        self.both_started = asyncio.Event()

    async def chat(self, message, *, session_id, tools=None, extra_messages=None, **kwargs):
        self.raw[session_id] = {}
        names = {t.name for t in tools or []}
        if session_id == "parent":
            if extra_messages:
                return "Reviews settled"
            assert "agent_swarm" in names
            name, args = (
                "agent_swarm",
                {
                    "description": "Review",
                    "prompt_template": "Review {{item}}",
                    "items": ["alpha.py", "beta.py"],
                },
            )
        elif extra_messages:
            actual = extra_messages[-1].content
            assert self.children[session_id].upper() in actual
            return actual + " GOAL_COMPLETE"
        else:
            assert names and names <= {"glob", "list_dir", "grep", "read_file_lines"}
            item = message.split()[-1]
            self.children[session_id] = item
            if len(self.children) == 2:
                self.both_started.set()
            await asyncio.wait_for(self.both_started.wait(), timeout=3)
            name, args = "read_file_lines", {"path": item}
        self.raw[session_id] = {
            "message": {"tool_calls": [{"id": name, "function": {"name": name, "arguments": args}}]}
        }
        return ""

    def get_last_raw_response(self, session_id):
        return self.raw[session_id]


async def test_repl_swarm_approval_scope_real_reads_and_disable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for item in ("alpha.py", "beta.py"):
        (tmp_path / item).write_text(item.upper())
    provider = ReviewProvider()
    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    plugin = SubagentsPlugin({"max_parallel": 2})
    await plugin.initialize()
    plugin.set_llmcore(provider)
    approve = AsyncMock(return_value=True)
    parent = ToolDispatcher(provider, "parent", tools=files.get_tools(), approval_callback=approve)
    plugin.configure_parent(dispatcher=parent)
    swarm = LocalSwarm(parent, plugin)
    parent.add_source(swarm)
    repl = REPLCommandHandler(SimpleNamespace(_swarm=swarm, active_engine="lite"))
    assert swarm.get_tool_definitions() == []
    await repl.handle("/swarm on")
    result = await parent.run_turn("Review both", "system")
    assert result.response_text == "Reviews settled"
    approve.assert_awaited_once()
    batch = result.tools_executed[0]["result"]
    assert batch["ok"], batch
    assert [(m["ordinal"], m["item"], m["tools_used"]) for m in batch["members"]] == [
        (1, "alpha.py", ["read_file_lines"]),
        (2, "beta.py", ["read_file_lines"]),
    ]
    from wairu.cli.main import app

    cli = CliRunner()
    listing = cli.invoke(app, ["swarm", "list"])
    assert json.loads(listing.stdout)[0]["id"] == batch["batch_id"]
    status = cli.invoke(app, ["swarm", "status", batch["batch_id"]])
    roster = json.loads(status.stdout)
    assert roster["state"] == "completed" and roster["through_seq"] == 6
    assert [m["id"] for m in roster["members"]] == [m["id"] for m in batch["members"]]
    assert all(m["state"] == "completed" for m in roster["members"])
    assert len(provider.children) == 2
    await repl.handle("/swarm off")
    assert swarm.get_tool_definitions() == []
    assert not (await swarm.run("Review", "{{item}}", ["a", "b"]))["ok"]
