"""Drive the session latch, parent dispatcher, parallel child loops and actual file readers."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from llmcore.usage import ChatUsage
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


@pytest.mark.parametrize("continuations", [False, True])
async def test_invalid_swarm_proposal_returns_missing_field_before_approval(tmp_path, monkeypatch, continuations):
    monkeypatch.chdir(tmp_path)
    approve = AsyncMock(return_value=True)
    parent = ToolDispatcher(None, "parent", approval_callback=approve)
    plugin = SubagentsPlugin({"max_parallel": 2})
    await plugin.initialize()
    plugin.configure_parent(dispatcher=parent)
    monkeypatch.setattr(plugin, "supports_continuations", lambda: continuations)
    swarm = LocalSwarm(parent, plugin)
    parent.add_source(swarm)
    repl = REPLCommandHandler(SimpleNamespace(_swarm=swarm, active_engine="lite", _wairu_config_section=lambda _name: {}))
    await repl.handle("/swarm on")
    [definition] = swarm.get_tool_definitions()
    pending = []
    executed = []
    [outcome] = await parent._execute_tool_round(
        [{"id": "malformed", "name": "agent_swarm", "arguments": {"description": "Review", "items": ["a", "b"]}}],
        [(definition, swarm)], pending_approvals=pending, tools_executed=executed,
    )
    message = "prompt_template must contain {{item}}" if continuations else "Supply prompt_template"
    assert outcome["error_code"] == "invalid_args" and message in outcome["error"]
    approve.assert_not_awaited()
    assert not pending and not executed


async def test_required_swarm_reads_allow_one_item_at_route_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = ToolDispatcher(None, "parent")
    plugin = SubagentsPlugin({})
    await plugin.initialize()
    plugin.configure_parent(dispatcher=parent)
    swarm = LocalSwarm(parent, plugin)
    repl = REPLCommandHandler(SimpleNamespace(
        _swarm=swarm, active_engine="lite", _record_coding_turns=True, _wairu_config_section=lambda _name: {},
    ))
    await repl.handle("/swarm on --require-reads")
    arguments = {"description": "Review one file", "items": ["source.txt"], "prompt_template": "Read {{item}}."}
    with pytest.raises(ValueError, match="member_required_reads"):
        swarm.review_proposal(arguments)
    arguments["member_required_reads"] = [[{"path": "source.txt", "start": 1, "end": 1}]]
    assert swarm.review_proposal(arguments) is None
    assert swarm.review_worker_routes(arguments, None) is None
    [definition] = swarm.get_tool_definitions()
    assert "member_required_reads" in definition.parameters["required"]
    await repl.handle("/swarm off")
    await repl.handle("/swarm on")
    [definition] = swarm.get_tool_definitions()
    assert "member_required_reads" not in definition.parameters["properties"]


class ReviewProvider:
    def __init__(self, slow=False):
        self.raw = {}
        self.children = {}
        self.both_started = asyncio.Event()
        self.slow = slow

    def preview_chat_target(self, target, *, guarded_output_tokens):
        assert target == "fixture:example#fixture"
        return SimpleNamespace(provider="fixture", instance="fixture")

    async def chat_with_usage(self, *, extra_messages=None, **kwargs):
        text = await self.chat(extra_messages=extra_messages, **kwargs)
        return text, ChatUsage(provider="fixture", model="example", configured_instance="fixture")

    async def chat(self, message, *, session_id, tools=None, extra_messages=None, **kwargs):
        self.raw[session_id] = {}
        names = {t.name for t in tools or []}
        if session_id == "parent":
            if extra_messages:
                if self.slow:
                    assert "Reviewer reached its wall-clock time limit." in extra_messages[-1].content
                    assert "ALPHA.PY" in extra_messages[-1].content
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
            if self.slow and item == "beta.py":
                await asyncio.Event().wait()
            name, args = "read_file_lines", {"path": item}
        self.raw[session_id] = {
            "message": {"tool_calls": [{"id": name, "function": {"name": name, "arguments": args}}]}
        }
        return ""

    def get_last_raw_response(self, session_id):
        return self.raw[session_id]


@pytest.mark.parametrize("limited", [False, True], ids=["unlimited", "member-timeout"])
async def test_repl_swarm_approval_scope_real_reads_and_disable(tmp_path, monkeypatch, capsys, limited):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for item in ("alpha.py", "beta.py"):
        (tmp_path / item).write_text(item.upper())
    provider = ReviewProvider(slow=limited)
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
    repl = REPLCommandHandler(SimpleNamespace(session_id="parent", _swarm=swarm, active_engine="lite"))
    assert swarm.get_tool_definitions() == []
    await repl.handle("/swarm on --member-timeout 1" if limited else "/swarm on")
    assert swarm.member_timeout_seconds == (1 if limited else None)
    assert "member_timeout_seconds" not in swarm.get_tool_definitions()[0].parameters["properties"]
    result = await parent.run_turn("Review both", "system")
    assert result.response_text == "Reviews settled"
    approve.assert_awaited_once()
    batch = result.tools_executed[0]["result"]
    assert batch["ok"] is not limited, batch
    assert [(m["ordinal"], m["item"], m["tools_used"]) for m in batch["members"]] == [
        (1, "alpha.py", ["read_file_lines"]),
        (2, "beta.py", [] if limited else ["read_file_lines"]),
    ]
    from wairu.cli.main import app

    cli = CliRunner()
    listing = cli.invoke(app, ["swarm", "list"])
    assert json.loads(listing.stdout)[0]["id"] == batch["batch_id"]
    capsys.readouterr()
    await repl.handle("/swarm list")
    report = capsys.readouterr().out
    assert "Saved swarms in this workspace" in report and batch["batch_id"] in report
    assert f"2 workers · {'partial' if limited else 'completed'}" in report
    await repl.handle(f"/swarm list --before {batch['batch_id']}")
    assert "No older saved swarms" in capsys.readouterr().out
    status = cli.invoke(app, ["swarm", "status", batch["batch_id"]])
    roster = json.loads(status.stdout)
    assert roster["state"] == ("partial" if limited else "completed") and roster["through_seq"] == 6
    assert [m["id"] for m in roster["members"]] == [m["id"] for m in batch["members"]]
    assert [m["state"] for m in roster["members"]] == ["completed", "failed" if limited else "completed"]
    if limited:
        assert roster["member_timeout_seconds"] == 1
        assert roster["members"][1]["result"]["timed_out"] is True
        assert roster["members"][1]["result"]["usage"]["partial"] is True
        timeline = cli.invoke(app, ["swarm", "timeline", batch["batch_id"], "--member", "2"])
        events = json.loads(timeline.stdout)["batch_events"]
        assert events[0]["member_timeout_seconds"] == 1
        start = next(event for event in events if event["kind"] == "member.started")
        outcome = next(event for event in events if event["kind"] == "member.result")
        assert start["deadline"] == roster["members"][1]["deadline"]
        assert outcome["outcome"] == "timed_out" and outcome["start_sequence"] == start["sequence"]
    assert len(provider.children) == 2
    await repl.handle("/swarm off")
    assert swarm.member_timeout_seconds is None
    assert swarm.get_tool_definitions() == []
    assert not (await swarm.run("Review", "{{item}}", ["a", "b"]))["ok"]
