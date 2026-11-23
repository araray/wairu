"""Exercise portable Agent Skills through the real local catalog and Lite hosts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from threading import Lock

import pytest

from wairu.agent_skills import AgentSkills


def write_skill(root, name, body, extra=""):
    path = root / ".agents" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: Review project evidence\n{extra}---\n\n{body}\n", encoding="utf-8")
    return path


async def test_skill_catalog_visibility_and_contained_references(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    workspace = tmp_path / "project"
    nested = workspace / "src"
    nested.mkdir(parents=True)
    (workspace / ".git").mkdir()
    skill = write_skill(workspace, "review", "Check the workspace evidence.", "when-to-use: Audit changes\n")
    write_skill(home, "review", "Check the account evidence.")
    dotfiles = tmp_path / "dotfiles"
    (home / ".agents").rename(dotfiles)
    (home / ".agents").symlink_to(dotfiles, target_is_directory=True)
    write_skill(workspace, "manual", "Manual instructions.", "disableModelInvocation: true\n")
    write_skill(workspace, "model", "Model instructions.", "user-invocable: false\n")
    reference = skill.parent / "references"
    reference.mkdir()
    (reference / "checks.md").write_text("Original checks.")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside content")
    (reference / "symlink.md").symlink_to(outside)
    (skill.parent.parent / "linked-skill").symlink_to(home / ".agents" / "skills" / "review", target_is_directory=True)
    write_skill(workspace, "bad", "Malformed", "metadata: !!python/object/apply:builtins.str []\n")

    catalog = AgentSkills.discover(nested)
    assert {entry.id for entry in catalog.visible(model=False)} == {"workspace/manual", "workspace/review", "user/review"}
    assert {entry.id for entry in catalog.visible(model=True)} == {"workspace/model", "workspace/review", "user/review"}
    assert await catalog.invoke(query="audit") == {"skills": [{
        "id": "workspace/review", "description": "Review project evidence", "tags": [], "when_to_use": "Audit changes",
    }]}
    assert (await catalog.invoke(name="review"))["instructions"] == "Check the workspace evidence."
    assert (await catalog.invoke(name="user/review"))["instructions"] == "Check the account evidence."
    assert (await catalog.invoke(name="review", resource="references/checks.md"))["text"] == "Original checks."
    for resource in ("../outside.txt", str(outside), "references/symlink.md"):
        with pytest.raises(ValueError):
            await catalog.invoke(name="review", resource=resource)
    with pytest.raises(ValueError, match="unavailable skill"):
        await catalog.invoke(name="manual")
    write_skill(workspace, "review", "New instructions.")
    with pytest.raises(ValueError, match="changed since discovery"):
        await catalog.invoke(name="review")


def test_lite_hosts_use_local_skills_and_replay_original_body(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").mkdir()
    body = "Use the original evidence checklist."
    manual = "Use the owner-selected review checklist."
    write_skill(workspace, "evidence", body)
    write_skill(workspace, "approval", manual, "disable-model-invocation: true\n")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, message):
            messages = message["messages"]
            text = json.dumps(messages)
            if fixture.TITLE in text and not message.get("tools"):
                return "Local skill fixture"
            if "Apply the manual checklist" in text:
                assert manual in text
                assert "Explicitly selected local skill" in text
                return "The selected checklist arrived."
            reply = fixture.native_feedback(messages, "load-skill")
            if reply:
                payload = json.loads(reply[-1][1])
                assert payload["instructions"] == body
                assert "sha256" in payload
                return "The original skill arrived."
            reply = fixture.native_feedback(messages, "search-skill")
            if reply:
                assert json.loads(reply[-1][1]) == {
                    "skills": [{"id": "workspace/evidence", "description": "Review project evidence", "tags": []}],
                }
                return "load-skill", "skill", {"name": "workspace/evidence"}
            assert any(tool["function"]["name"] == "skill" for tool in message["tools"])
            assert body not in text and manual not in text
            return "search-skill", "skill", {"query": "review"}

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add_call = CodingReceipts.add_call
async def checkpoint(self, kind, step, wire_id, **body):
    await add_call(self, kind, step, wire_id, **body)
    if kind == "tool.result" and wire_id == "load-skill":
        os._exit(75)
CodingReceipts.add_call = checkpoint
main()
"""
    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        root = ["--config", str(tmp_path / "wairu.toml")]
        route = ["--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL]
        output = ["--output-format", "json"]
        entry = Path(sys.executable).with_name("wairu")
        code, timed_out, _, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *root, *route, *output, "--record-turn", "-p", "Review the evidence."],
            env, workspace, 45,
        )
        assert not timed_out and code == 75, stderr.decode()
        code, timed_out, stdout, stderr = fixture.invoke(entry, [*root, "turn", "list"], env, workspace, 30)
        assert not timed_out and code == 0, stderr.decode()
        [turn] = json.loads(stdout)
        write_skill(workspace, "evidence", "Changed instructions after capture.")
        code, timed_out, stdout, stderr = fixture.invoke(
            entry, [*root, *route, *output, "--resume-turn", turn["id"]], env, workspace, 45,
        )
        assert not timed_out and code == 0, stderr.decode()
        assert json.loads(stdout)["response"] == "The original skill arrived."

        launch = [str(entry), *root, "run", *route, "--tui-backend", "avui", "--session", "skill-owner"]
        with Peer(launch, env, workspace, 45, tmp_path / "repl.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/skills use approval Apply the manual checklist\r")
            peer.terminal(b"The selected checklist arrived.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert not script.failures
