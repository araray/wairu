"""Exercise portable Agent Skills through the real local catalog and Lite hosts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from threading import Lock

import pytest

from wairu.agent_skills import AgentSkills
from wairu.integrations.grimoire_runtime import build_grimoire_runtime
from wairu.sessions.journal import SessionJournal
from wairu.sessions.skill_packs import SkillPacks, review_groups


def write_skill(root, name, body, extra=""):
    path = root / ".agents" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: Review project evidence\n{extra}---\n\n{body}\n", encoding="utf-8")
    return path


def write_skilldoc(root, sections):
    folder = root / "skills"
    folder.mkdir(parents=True, exist_ok=True)
    (root / "grimoire.yaml").write_text(
        'name: knowledge-overlay\nversion: "1.0.0"\nskilldoc_paths: [skills/]\n', encoding="utf-8",
    )
    path = folder / "review.skilldoc.md"
    path.write_text(
        '---\nid: skills/llmcore/cost\nname: Evidence review\nversion: "2.0.0"\n'
        'description: Review a precise evidence ledger\ntags: [evidence]\n---\n\n'
        + "\n\n".join(f"## {heading}\n\n{text}" for heading, text in sections) + "\n",
        encoding="utf-8",
    )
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


async def test_grimoire_skills_use_layers_and_bounded_section_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    overlay = tmp_path / "overlay"
    document_id = "grimoire/skills/llmcore/cost"
    sections = [(f"Appendix {n}", "x" * 2200) for n in range(13)]
    sections.append(("Verified scope", "The original scope."))
    path = write_skilldoc(overlay, sections)
    runtime = build_grimoire_runtime({"user_repo_path": str(overlay)})
    catalog = AgentSkills.discover(tmp_path, skilldocs=runtime.skilldocs)
    matches = (await catalog.invoke(query="verified scope"))["skills"]
    summary = next(row for row in matches if row["id"] == document_id)
    assert summary["layer"] == "user" and summary["version"] == "2.0.0"
    assert summary["sections"][0] == {"id": "verified_scope", "heading": "Verified scope"}
    assert summary["section_count"] == 14 and len(summary["sections"]) == 12
    assert "instructions" not in summary
    original = await catalog.invoke(name=f"{document_id}#verified_scope")
    assert original["instructions"] == "## Verified scope\n\nThe original scope."
    with pytest.raises(ValueError, match="Select a section"):
        await catalog.invoke(name=document_id)
    with pytest.raises(ValueError, match="section ID"):
        await catalog.invoke(name=document_id, resource="references/evidence.md")
    with pytest.raises(ValueError, match="Unknown Grimoire section"):
        await catalog.invoke(name=f"{document_id}#missing")

    path.unlink()
    runtime.reload()
    refreshed = AgentSkills.discover(tmp_path, skilldocs=runtime.skilldocs)
    assert (await refreshed.invoke(name=document_id))["layer"] == "llmcore-builtin"
    assert await catalog.invoke(name=f"{document_id}#verified_scope") == original


async def test_skill_pack_snapshots_preserve_reviewed_origins_and_selected_revisions(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    workspace = tmp_path / "workspace"
    nested = workspace / "src"
    nested.mkdir(parents=True)
    (workspace / ".git").mkdir()
    body = "Review task evidence from the original source."
    rejected = "Account-wide instructions that stay outside this pack."
    source = write_skill(workspace, "review", body, "disable-model-invocation: true\nallowed-tools: [terminal]\n")
    write_skill(home, "review", rejected)
    write_skill(workspace, "hidden", "Model-only skill.", "user-invocable: false\n")
    overlay = tmp_path / "overlay"
    write_skilldoc(overlay, [("Verified scope", "Review the exact scope."), ("Other section", "Other text.")])
    runtime = build_grimoire_runtime({"user_repo_path": str(overlay)})
    section = "grimoire/skills/llmcore/cost#verified_scope"
    catalog = AgentSkills.discover(nested, skilldocs=runtime.skilldocs)
    packs = SkillPacks(nested)
    assert packs.list_versions() == []
    assert not packs.journal.path.exists()

    group = next(row for row in review_groups(catalog) if "Same name · review" in row["reasons"])
    assert group["sources"] == ("user/review", "workspace/review")
    with pytest.raises(ValueError, match="already in this draft"):
        packs.draft(catalog, "audit", ["review", "workspace/review"])
    with pytest.raises(ValueError, match="unavailable"):
        packs.draft(catalog, "audit", ["workspace/hidden"])

    candidates = ["workspace/review", "user/review", section]
    revision, draft = packs.draft(catalog, "audit", candidates)
    assert packs.draft(catalog, "audit", candidates) == (revision, draft)
    first, second, third = packs.read_draft(revision)["entries"]
    assert first["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert first["instructions"] == body and first["model_invocable"] is False
    assert first["authority_fields"] == ["allowed-tools"]
    assert first["conflicts"][0]["id"] == "user/review"
    assert second["instructions"] == rejected
    assert third["layer"] == "user" and third["version"] == "2.0.0" and third["section"] == "verified_scope"
    assert third["instructions"] == "## Verified scope\n\nReview the exact scope."
    with pytest.raises(ValueError, match="No published skill pack"):
        packs.selected_skill("pack/audit#1")
    with pytest.raises(ValueError, match="distinct entry numbers"):
        packs.publish(revision, [1, 1])

    old, pack = packs.publish(revision, [3, 1])
    assert packs.publish(revision, [1, 3]) == (old, pack)
    assert pack["entries"] == [1, 3]
    with pytest.raises(ValueError, match="was not published"):
        packs.selected_skill("pack/audit#2")
    with pytest.raises(ValueError, match="unavailable skill"):
        await catalog.invoke(name="pack/audit#1")
    selected = packs.selected_skill("pack/audit#1")
    assert selected["id"] == f"pack/audit@{old}#1" and selected["instructions"] == body
    assert "authority_fields" not in selected and "allowed-tools" not in json.dumps(selected)

    write_skill(workspace, "review", "Updated source instructions.")
    next_draft, _ = packs.draft(AgentSkills.discover(workspace), "audit", ["workspace/review"])
    new, _ = packs.publish(next_draft, [1])
    assert new != old
    source.unlink()
    reopened = SkillPacks(workspace)
    assert reopened.selected_skill("pack/audit#1")["instructions"] == "Updated source instructions."
    assert reopened.selected_skill(f"pack/audit@{old}#1") == selected
    assert {row["revision"] for row in reopened.list_versions()} == {revision, next_draft, old, new}
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="unavailable in this workspace"):
        SkillPacks(other).selected_skill(f"pack/audit@{old}#1")


def test_terminal_skill_pack_review_survives_restart_without_granting_source_tools(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    child = workspace / "src"
    child.mkdir(parents=True)
    (workspace / ".git").mkdir()
    accepted = "Compare the original evidence rows."
    rejected = "Use the alternative checklist instead."
    review = write_skill(
        workspace, "review", accepted,
        "disable-model-invocation: true\nallowed-tools: [restricted_pack_tool]\n",
    )
    write_skill(workspace, "alternate", rejected)
    store = SkillPacks(workspace, journal=SessionJournal(tmp_path / "home/.local/share/wairu/journal"))

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, message):
            text = json.dumps(message["messages"])
            if fixture.TITLE in text and not message.get("tools"):
                return "Pack review"
            assert "Apply the published review" in text
            assert "Explicitly selected skill" in text and accepted in text
            assert rejected not in text and "restricted_pack_tool" not in text
            assert pack_reference in text
            assert {tool["function"]["name"] for tool in message["tools"]} == {"read_file_lines"}
            return "The published checklist arrived."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = tmp_path / "wairu.toml"
        with config.open("a", encoding="utf-8") as stream:
            stream.write('\n[wairu.personas.reader]\ndescription="Read only"\ntool_allow=["read_file_lines"]\n')
        entry = Path(sys.executable).with_name("wairu")
        launch = [
            str(entry), "--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
            "--model", fixture.MODEL, "--persona", "reader", "--tui-backend", "avui", "--session", "skill-pack-owner",
        ]
        with Peer(launch, env, workspace, 45, tmp_path / "draft.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/skills draft audit workspace/review workspace/alternate\r")
            peer.terminal(b"Skill pack draft")
            [draft] = store.list_versions()
            revision = draft["revision"]
            peer.send(f"/skills review {revision} 1\r".encode())
            peer.terminal(accepted.encode())
            peer.send(f"/skills publish {revision} 1\r".encode())
            peer.terminal(b"Published skill pack")
            [pack, _] = store.list_versions()
            pack_reference = f"pack/audit@{pack['revision']}#1"
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert not script.requests

        review.unlink()
        with Peer(launch, env, child, 45, tmp_path / "reopen.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/skills show pack/audit#2\r")
            peer.terminal(b"That entry was not published")
            peer.send(b"/skills pick pack/audit\r")
            peer.terminal(pack_reference.encode())
            peer.send(b"\r")
            peer.terminal(accepted.encode())
            peer.send(b" ")
            peer.terminal(b"Skill staged")
            assert not script.requests
            peer.send(b"Apply the published review\r")
            peer.terminal(b"The published checklist arrived.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert not script.failures


@pytest.mark.parametrize("use_grimoire", [False, True], ids=["prior-portable", "grimoire"])
def test_lite_hosts_use_local_skills_and_replay_original_body(tmp_path, monkeypatch, use_grimoire):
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
    overlay = tmp_path / "grimoire"
    section_name = "Verified scope"
    document_id = "grimoire/skills/llmcore/cost"
    selection = f"{document_id}#verified_scope" if use_grimoire else "workspace/evidence"
    expected_body = f"## {section_name}\n\n{body}" if use_grimoire else body
    manual_selection = f"{document_id}#owner_choice" if use_grimoire else "workspace/approval"
    if use_grimoire:
        write_skilldoc(overlay, [(section_name, body), ("Owner choice", manual)])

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
                if not use_grimoire:
                    assert "Revised for this draft." in text
                assert "Explicitly selected skill" in text
                return "The selected checklist arrived."
            reply = fixture.native_feedback(messages, "load-skill")
            if reply:
                payload = json.loads(reply[-1][1])
                assert payload["instructions"] == expected_body
                assert "sha256" in payload
                return "The original skill arrived."
            reply = fixture.native_feedback(messages, "search-skill")
            if reply:
                summaries = json.loads(reply[-1][1])["skills"]
                if use_grimoire:
                    row = next(row for row in summaries if row["id"] == document_id)
                    assert row["layer"] == "user" and row["version"] == "2.0.0"
                    assert row["sections"][0]["id"] == "verified_scope"
                    assert body not in reply[-1][1] and manual not in reply[-1][1]
                else:
                    assert summaries == [{"id": "workspace/evidence", "description": "Review project evidence", "tags": []}]
                return "load-skill", "skill", {"name": selection}
            (tool,) = (item["function"] for item in message["tools"] if item["function"]["name"] == "skill")
            assert tool["parameters"]["properties"]["name"]["maxLength"] == (240 if use_grimoire else 96)
            assert body not in text and manual not in text
            return "search-skill", "skill", {"query": "verified scope" if use_grimoire else "review"}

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
"""
    if not use_grimoire:
        cut += "from wairu.cli.commands import print_cmd\nprint_cmd.GRIMOIRE_SKILLDOC_PROFILE = True\n"
    cut += "main()\n"
    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = tmp_path / "wairu.toml"
        if use_grimoire:
            with config.open("a", encoding="utf-8") as stream:
                stream.write(f'\n[wairu.grimoire]\nuser_repo_path = {json.dumps(str(overlay))}\n')
        root = ["--config", str(config)]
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
        if use_grimoire:
            write_skilldoc(overlay, [(section_name, "Changed instructions after capture."), ("Owner choice", manual)])
        else:
            write_skill(workspace, "evidence", "Changed instructions after capture.")
        code, timed_out, stdout, stderr = fixture.invoke(
            entry, [*root, *route, *output, "--resume-turn", turn["id"]], env, workspace, 45,
        )
        assert not timed_out and code == 0, stderr.decode()
        assert json.loads(stdout)["response"] == "The original skill arrived."

        launch = [str(entry), *root, "run", *route, "--tui-backend", "avui", "--session", "skill-owner"]
        with Peer(launch, env, workspace, 45, tmp_path / "repl.log") as peer:
            peer.terminal(b"Enter sends")
            before = len(script.requests)
            peer.send(b"Apply the manual checklist")

            def stage(body):
                peer.send(b"\x1b[20~")  # F9
                peer.terminal(b"Choose a skill")
                peer.terminal(b"Enter previews")
                peer.send(b"\t" + manual_selection.encode() + b"\r")
                peer.terminal(body.encode())
                peer.send(b" ")
                peer.terminal(b"Skill staged")

            stage(manual)
            if not use_grimoire:
                changed = manual + " Revised for this draft."
                write_skill(workspace, "approval", changed, "disable-model-invocation: true\n")
                peer.send(b"\r")
                peer.terminal(b"Skill changed since preview")
                assert len(script.requests) == before
                stage(changed)
            assert len(script.requests) == before
            peer.send(b"\r")
            peer.terminal(b"The selected checklist arrived.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert not script.failures
