"""Hard-kill a mixed continuation batch and recover its original, ordered instructions."""

import asyncio
import json
import multiprocessing
import os
from unittest.mock import AsyncMock, patch

import pytest

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.tool_dispatch import ToolDispatcher


async def open_swarm(root, started=None, *, generate_override=None, max_parallel=1):
    from llmcore.api import LLMCore
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    adapter = AsyncMock(spec=BaseProvider)
    adapter.default_model = "review"
    adapter.get_name.return_value = "fixture"
    adapter.get_max_context_length.return_value = 8192
    adapter.get_supported_parameters.return_value = {}
    adapter.count_tokens.side_effect = lambda text, **kwargs: len(text.split())
    adapter.count_message_tokens.return_value = 20
    adapter.extract_response_content.side_effect = lambda raw: raw["content"]
    adapter.assistant_replay_metadata.return_value = {}

    async def generate(*, context, **kwargs):
        prompts = [m.content for m in context if m.role == "user"]
        with (root / "sends.jsonl").open("a") as out:
            out.write(json.dumps(prompts) + "\n")
        if started is not None and prompts[-1].endswith("Check beta again"):
            started.set()
            await asyncio.Event().wait()
        return {"content": "reviewed. GOAL_COMPLETE", "model": "review"}

    adapter.chat_completion.side_effect = generate_override or generate

    def register(manager):
        manager._providers["fixture"] = adapter
        manager._default_provider_name = "fixture"

    with patch.object(ProviderManager, "_load_configured_providers", register):
        client = await LLMCore.create(
            config_overrides={
                "storage": {
                    "vector": {"type": ""},
                    "session": {"type": "json", "path": str(root / "store")},
                },
                "embedding": {"enabled": False},
            }
        )
    files = FilesPlugin({"allowed_dirs": [str(root)]})
    await files.initialize()
    plugin = SubagentsPlugin({"max_parallel": max_parallel})
    await plugin.initialize()
    plugin.set_llmcore(client)
    dispatcher = ToolDispatcher(client, "parent", tools=files.get_tools())
    plugin.configure_parent(dispatcher=dispatcher, provider="fixture", model="review")
    swarm = LocalSwarm(dispatcher, plugin, journal=SessionJournal(root / "journal"))
    swarm.set_enabled(True)
    return client, swarm


def start_original(root, started):
    async def run():
        client, swarm = await open_swarm(root, started)
        try:
            source = await swarm.run("first", "Review {{item}}", ["alpha", "beta"])
            assert source["ok"], source
            alpha, beta = source["members"]
            result = await swarm.run(
                "mixed",
                "Review {{item}}",
                ["gamma"],
                resume_agent_ids={
                    beta["agent_id"]: "Check beta again",
                    alpha["agent_id"]: "Check alpha again",
                },
            )
            assert result["ok"], result
        finally:
            await client.close()

    os.chdir(root)
    asyncio.run(run())


async def test_hard_kill_recovers_continued_and_new_workers_without_crossing_conversations(
    tmp_path, monkeypatch
):
    from llmcore.usage import ChatUsage

    if not hasattr(ChatUsage, "configured_instance"):
        pytest.skip("requires configured serving-instance receipts")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    process = ctx.Process(target=start_original, args=(tmp_path, started))
    process.start()
    try:
        assert await asyncio.to_thread(started.wait, 30), process.exitcode
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
    assert not process.is_alive()

    client, swarm = await open_swarm(tmp_path)
    try:
        mixed, origin = swarm.journal.streams(str(tmp_path), "swarm")
        before = read_swarm(swarm.journal, str(tmp_path), mixed["id"])
        assert [m["state"] for m in before["members"]] == ["started", "queued", "queued"]
        assert [m["agent_id"] for m in before["members"]] == [
            origin["id"] + "/2",
            origin["id"] + "/1",
            mixed["id"] + "/3",
        ]
        recovered = await swarm.resume(mixed["id"])
        assert recovered["unresolved_attempts"] and [
            m["ordinal"] for m in recovered["members"]
        ] == [2, 3]
        retried = await swarm.resume(mixed["id"], members=[1], generation=2, retry_unknown=True)
        assert retried["ok"], retried
        final = read_swarm(swarm.journal, str(tmp_path), mixed["id"])
        assert final["state"] == "completed" and len(final["members"][0]["history"]) == 1
        sends = [json.loads(line) for line in (tmp_path / "sends.jsonl").read_text().splitlines()]
        assert [p[-1].splitlines()[-1] for p in sends] == [
            "Task: Review alpha",
            "Task: Review beta",
            "Task: Check beta again",
            "Task: Check alpha again",
            "Task: Review gamma",
            "Task: Check beta again",
        ]
        assert sends[2] == sends[5] and sends[2][:-1] == ["Task: Review beta"]
        assert sends[3][:-1] == ["Task: Review alpha"] and len(sends[4]) == 1
    finally:
        await client.close()


async def test_kimi_swarm_admission_cases_and_ordered_followups(tmp_path, monkeypatch):
    """Replay the common input fields of the pinned Kimi AgentSwarmTool contract."""
    from llmcore.usage import ChatUsage

    if not hasattr(ChatUsage, "configured_instance"):
        pytest.skip("requires configured serving-instance receipts")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    client, swarm = await open_swarm(tmp_path)
    try:
        template = "Review {{item}}"
        invalid = [
            (template, [f"src/{i}.ts" for i in range(1, 130)]),
            (template, ["src/only.ts"]),
            (None, ["src/a.ts", "src/b.ts"]),
            ("Review files", ["src/a.ts", "src/b.ts"]),
            (template, ["same", "same"]),
        ]
        for fmt, items in invalid:
            result = await swarm.execute(
                "agent_swarm",
                {
                    "description": "Review files",
                    "items": items,
                    **({"prompt_template": fmt} if fmt is not None else {}),
                },
            )
            assert not result["ok"] and result["error"]
        assert not (tmp_path / "sends.jsonl").exists()

        prior_items = ["src/old-a.ts", "src/old-b.ts"]
        original = await swarm.run("Review files", template, prior_items)
        assert original["ok"], original
        a, b = [m["agent_id"] for m in original["members"]]
        inputs = {a: "Continue previous review A", b: "Continue previous review B"}
        joined = await swarm.execute(
            "agent_swarm",
            {
                "description": "Finish review",
                "prompt_template": template,
                "items": ["src/new.ts"],
                "resume_agent_ids": inputs,
            },
        )
        assert joined["ok"], joined
        old_a, old_b, fresh = joined["members"]
        assert [m["item"] for m in joined["members"]] == [*prior_items, "src/new.ts"]
        assert [old_a["agent_id"], old_b["agent_id"]] == [a, b]
        assert fresh["id"] == fresh["agent_id"] and "source_id" not in fresh
        prompts = [json.loads(line) for line in (tmp_path / "sends.jsonl").read_text().splitlines()]
        assert [p[-1].splitlines()[-1] for p in prompts[2:]] == [
            "Task: Continue previous review A",
            "Task: Continue previous review B",
            "Task: Review src/new.ts",
        ]
        assert [p[:-1] for p in prompts[2:]] == [[prompts[0][-1]], [prompts[1][-1]], []]
    finally:
        await client.close()
