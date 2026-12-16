"""Fork two workers through the REPL, the production llmcore facade and local session storage."""

import copy
import inspect
import json
from functools import wraps
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.cli.commands.print_cmd import _create_llmcore
from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm
from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import REPLSession
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.tool_dispatch import ToolDispatcher


@pytest.mark.parametrize(("retry_failed", "routed"), [(False, False), (True, False), (True, True)])
async def test_forked_workers_share_closed_parent_pairs_and_keep_their_own_tools(
    tmp_path, monkeypatch, retry_failed, routed
):
    from llmcore.api import LLMCore
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import PROVIDER_MAP

    if "system_message" not in inspect.signature(LLMCore.fork_session).parameters:
        pytest.skip("requires llmcore with history-only forks")

    from llmcore.usage import ChatUsage
    if routed and not hasattr(ChatUsage, "configured_instance"):
        pytest.skip("requires llmcore configured serving-instance receipts")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "input.txt").write_text("agreed baseline")
    provider = AsyncMock(spec=BaseProvider)
    provider.get_name.return_value = "fixture"
    provider.default_model = "review"
    provider.chat_destination_for_model.return_value = "a" * 64
    provider.get_max_context_length.return_value = 32000
    provider.get_supported_parameters.return_value = {}
    provider.count_tokens.side_effect = lambda text, model=None: len(text.split())
    provider.count_message_tokens.side_effect = lambda messages, model=None: sum(
        len((msg.content or "").split()) for msg in messages
    )
    provider.extract_response_content.side_effect = lambda raw: raw["message"]["content"]
    provider.assistant_replay_metadata.return_value = {}
    worker_tasks = []
    request_group = []

    def answer(content, calls=None):
        return {
            "message": {
                "role": "assistant",
                "content": content,
                **({"tool_calls": calls} if calls else {}),
            }
        }

    def call(name, arguments):
        return answer(
            "",
            [
                {
                    "id": name,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        )

    async def respond(*, context, tools, **kwargs):
        request_group.append(context)
        names = {t.name for t in tools or []}
        if context[-1].content.endswith("Explain the inherited choice"):
            assert any(m.role == "tool" and "agreed baseline" in m.content for m in context)
            assert any(m.role == "assistant" and "Inherited choice verified" in m.content for m in context)
            return answer("Rechecked the inherited decision. GOAL_COMPLETE")
        if "reference material from your parent" in context[-1].content:
            worker_tasks.append(context[-1].content)
            assert names and names <= {"list_dir", "glob", "grep", "read_file_lines", "read_file"}
            texts = [m.content for m in context]
            assert "Launch the reviews" not in texts
            assert sum("reference material from your parent" in t for t in texts if t) == 1
            evidence = next(m for m in context if m.role == "tool")
            assert context[context.index(evidence) - 1].tool_calls[0]["id"] == evidence.tool_call_id
            assert "agreed baseline" in evidence.content
            assert "Design choice recorded" in texts
            if (
                retry_failed
                and context[-1].content.endswith("second")
                and sum(task.endswith("second") for task in worker_tasks) == 1
            ):
                return answer("Missing review evidence. NEEDS_ESCALATION")
            return answer("Inherited choice verified. GOAL_COMPLETE")
        if context[-1].content == "Read the design choice":
            return call("read_file_lines", {"path": "input.txt"})
        if context[-1].content == "Launch the reviews":
            assert "agent_swarm" in names
            return call(
                "agent_swarm",
                {
                    "description": "review",
                    "prompt_template": "Check {{item}}",
                    "items": ["first", "second"],
                    "fork": True,
                },
            )
        last = next(m for m in reversed(context) if m.role == "tool")
        if last.tool_call_id == "read_file_lines":
            return answer("Design choice recorded")
        assert "Inherited choice verified" in last.content
        return answer("Both reviewers finished")

    provider.chat_completion.side_effect = respond

    instances = {"fixture": provider}
    if routed:
        # Both configurations expose the same adapter name. Only the routed one
        # may receive the parent conversation or its forks.
        other = copy.deepcopy(provider)
        other.chat_destination_for_model.return_value = "b" * 64
        other.chat_completion.side_effect = AssertionError("wrong configured instance")
        instances.update(fixture=other, routed=provider)

    def fixture_adapter(settings, *, log_raw_payloads):
        return instances[settings["_instance_name"]]

    monkeypatch.setitem(PROVIDER_MAP, "fixture", fixture_adapter)
    config = tmp_path / "fixture.toml"
    config.write_text(
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="review"\n'
        '[providers.fixture]\ntype="fixture"\napi_key="offline-fixture"\n'
        '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
        f"path={json.dumps(str(tmp_path / 'sessions'))}\n[embedding]\nenabled=false\n"
    )
    if routed:
        with config.open("a") as stream:
            stream.write('[providers.routed]\ntype="fixture"\napi_key="offline-fixture"\n'
                         '[routing]\nenabled=true\ndefault_pool="parent"\n'
                         '[routing.pools.parent]\ntargets=["fixture:review#routed"]\n')
    client = await _create_llmcore(config, "fixture", "review")
    calls = []
    chat_with_usage = client.chat_with_usage

    @wraps(chat_with_usage)
    async def metered(message, **kwargs):
        if "reference material from your parent" in message:
            calls.append(kwargs.get("target"))
        return await chat_with_usage(message, **kwargs)

    monkeypatch.setattr(client, "chat_with_usage", metered)
    try:
        files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
        await files.initialize()
        plugin = SubagentsPlugin({"max_parallel": 2})
        await plugin.initialize()
        plugin.set_llmcore(client)
        parent = ToolDispatcher(
            client,
            "parent",
            tools=files.get_tools(),
            approval_callback=AsyncMock(return_value=True),
        )
        plugin.configure_parent(dispatcher=parent, provider="fixture", model="review")
        journal = SessionJournal(tmp_path / "journal")
        swarm = LocalSwarm(parent, plugin, journal=journal)
        parent.add_source(swarm)
        repl = REPLSession(session_id="parent", enable_tui=False, engine="lite")
        repl._swarm, repl._tool_dispatcher, repl._llmcore = swarm, parent, client
        await REPLCommandHandler(repl).handle("/swarm on --fork")
        route = SimpleNamespace(provider="fixture", model="review")
        assert (
            await repl._run_cognitive_cycle("Read the design choice", route)
            == "Design choice recorded"
        )
        assert (
            await repl._run_cognitive_cycle("Launch the reviews", route)
            == "Both reviewers finished"
        )
        assert len(request_group) == 6 and len(worker_tasks) == 2
        (stream,) = journal.streams(str(tmp_path), "swarm")
        roster = read_swarm(journal, str(tmp_path), stream["id"])
        if retry_failed:
            assert roster["state"] == "partial"
            await REPLCommandHandler(repl).handle("/swarm on")
            assert "on --fork" in (await swarm.resume(stream["id"]))["error"]
            await REPLCommandHandler(repl).handle("/swarm on --fork")
            resumed = await swarm.resume(stream["id"])
            assert resumed["ok"]
            assert [m["ordinal"] for m in resumed["members"]] == [2]
            original = roster
            roster = read_swarm(journal, str(tmp_path), stream["id"])
            assert roster["generation"] == 2 and roster["fork"] == original["fork"]
            assert original["members"][0] == roster["members"][0]
            assert roster["members"][1]["history"][0]["state"] == "failed"
            assert [task.split()[-1] for task in worker_tasks].count("first") == 1
        assert roster["state"] == "completed"
        pin = roster["fork"]
        assert (pin["provider"], pin["model"]) == ("fixture", "review")
        if hasattr(ChatUsage, "configured_instance"):
            instance = "routed" if routed else "fixture"
            assert pin["instance"] == instance
            assert calls == [f"{instance}:review#{instance}"] * (2 + int(retry_failed))
            assert all(m["result"]["last_service"]["configured_instance"] == instance for m in roster["members"])
        children = [m["result"]["session_id"] for m in roster["members"]]
        assert len({*children, pin["session_id"], "parent"}) == 4
        snapshot = await client.get_session(pin["session_id"])
        assert len(snapshot.messages) == pin["messages"]
        assert all(m.role != "system" for m in snapshot.messages)
        for child_id in children:
            child = await client.get_session(child_id)
            assert child.messages[0].role == "system"
            assert (
                child.messages[0].content
                != (await client.get_session("parent")).messages[0].content
            )
            assert child.metadata["forked_from"] == pin["session_id"]
        # Simulate a modified template. No worker may call a model using those changed bytes.
        from wairu.sessions.swarm_history import fork_worker

        await client.delete_messages(pin["session_id"], [snapshot.messages[0].id])
        with pytest.raises(ValueError, match="differs"):
            await fork_worker(client, pin, "changed", "review only")
        assert len(request_group) == 6 + int(retry_failed)
        if routed:
            follow = {roster["members"][0]["agent_id"]: "Explain the inherited choice"}
            swarm.set_enabled(True)
            assert "--fork" in (await swarm.run("clarify", resume_agent_ids=follow))["error"]
            assert len(request_group) == 6 + int(retry_failed)
            swarm.set_enabled(True, allow_fork=True)
            continued = await swarm.run("clarify", resume_agent_ids=follow)
            assert continued["ok"], continued
            assert continued["members"][0]["last_service"]["configured_instance"] == "routed"
    finally:
        await client.close()
