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
from wairu.sessions.swarm_lineage import inspect_swarm_lineage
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
        if (root / "role-pack").exists():
            systems = [m.content for m in context if m.role == "system"]
            with (root / "systems.jsonl").open("a") as out:
                out.write(json.dumps(systems) + "\n")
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
            role_options = {}
            if (root / "role-pack").exists():
                from wairu.integrations.grimoire_runtime import build_grimoire_runtime
                swarm.runtime = build_grimoire_runtime({"user_repo_path": str(root / "role-pack")})
                swarm.set_enabled(True, roles=["reviews/crash"])
                role_options = {"role": swarm.role_grants[0]}
            source = await swarm.run("first", "Review {{item}}", ["alpha", "beta"], **role_options)
            assert source["ok"], source
            alpha, beta = source["members"]
            result = await swarm.run(
                "mixed",
                "Review {{item}}",
                ["gamma"],
                **role_options,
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


@pytest.mark.parametrize("with_roles", [False, True], ids=["ordinary", "role-pack"])
async def test_hard_kill_recovers_continued_and_new_workers_without_crossing_conversations(
    tmp_path, monkeypatch, with_roles
):
    from llmcore.usage import ChatUsage

    if not hasattr(ChatUsage, "configured_instance"):
        pytest.skip("requires configured serving-instance receipts")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    if with_roles:
        pack = tmp_path / "role-pack"
        (pack / "spells").mkdir(parents=True)
        (pack / "grimoire.yaml").write_text("name: personal\nversion: 1.0.0\n")
        role_file = pack / "spells" / "crash.spell.md"
        role_file.write_text(
            "---\nid: reviews/crash\nname: Interruptions\nversion: 1.0.2\nattributes:\n"
            "  grimoire_role:\n    schema: grimoire.role.v1\n    output: wairu.swarm.review.v1\n"
            "    effects: [read_fs]\n---\n\n# SYSTEM\nInspect the durable cursor.\n"
        )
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
    if with_roles:
        role_file.unlink()
        monkeypatch.setattr("wairu.subagents.subagent_system_prompt", lambda: "Changed generic instructions")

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
        stable_beta = before["members"][0]["agent_id"]
        paused = inspect_swarm_lineage(swarm.journal, str(tmp_path), stable_beta)
        assert [position["member"] for position in paused["positions"]] == [2, 1]
        assert paused["head"] == mixed["id"] + "/1"
        assert paused["positions"][-1]["batch_events"][-1]["kind"] == "member.started"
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
        if with_roles:
            import hashlib
            systems = [json.loads(line) for line in (tmp_path / "systems.jsonl").read_text().splitlines()]
            assert len(systems) == 6 and all(s == systems[0] for s in systems)
            instruction, = systems[0]
            assert "Inspect the durable cursor." in instruction and "GOAL_COMPLETE" in instruction
            for m in final["members"]:
                assert m["role"]["system_sha256"] == hashlib.sha256(instruction.encode()).hexdigest()
                assert m["role"]["id"] == "reviews/crash" and m["role"]["layer"] == "user"
        else:
            third = await swarm.run(
                "third", "Review {{item}}", [],
                resume_agent_ids={before["members"][1]["agent_id"]: "Check alpha third",
                                  stable_beta: "Check beta third"},
            )
            assert third["ok"], third
            plan = (tmp_path / "sends.jsonl").read_bytes()
            report = inspect_swarm_lineage(swarm.journal, str(tmp_path), stable_beta)
            assert [position["member"] for position in report["positions"]] == [2, 1, 2]
            assert report["head"] == third["members"][1]["id"]
            assert report["positions"][2]["continued_from"]["through_seq"] == final["through_seq"]
            assert report["positions"][2]["continued_from"]["generation"] == 3
            assert (tmp_path / "sends.jsonl").read_bytes() == plan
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
