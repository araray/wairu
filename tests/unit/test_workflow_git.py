import subprocess
from pathlib import Path

import pytest

from tests.unit.test_workflows import plan, step
from wairu.git_environment import repository_environment
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal
from wairu.sessions.workflow_git import prepare_git_roster, read_review_git_blob
from wairu.sessions.workflow_plan import GIT_CHANGED, READ, REVIEW
from wairu.sessions.workflows import Workflows, WorkflowTools


def git(root, *args):
    return subprocess.run(
        ["git", "--no-replace-objects", "-C", str(root), *args], check=True, capture_output=True,
        env=repository_environment(),
    ).stdout.strip().decode()


def repo_history(repo, *, object_format="sha1"):
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "--quiet", f"--object-format={object_format}")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "user.name", "Workflow Fixture")
    source = repo / "src"
    source.mkdir()
    for name in ("a.txt", "b.txt", "deleted.txt", "link"):
        (source / name).write_text("base\n")
    (repo / "outside.txt").write_text("base\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    (source / "a.txt").write_text("head A\n")
    (source / "b.txt").write_text("head B\n")
    (source / "deleted.txt").unlink()
    (source / "link").unlink()
    (source / "link").symlink_to("a.txt")
    (repo / "outside.txt").write_text("head\n")
    git(repo, "add", "-A")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{base},src/module")
    git(repo, "commit", "-qm", "head")
    return source, base, git(repo, "rev-parse", "HEAD")


def compare(base, head, **extra):
    return step("changes", GIT_CHANGED, {"base": base, "head": head, **extra},
                exports=["files", "count", "base", "head", "omitted"])


async def test_workflow_git_reader_uses_the_approved_linked_worktree_git_directory(tmp_path):
    repo = tmp_path / "project"
    _, base, head = repo_history(repo)
    checkout = tmp_path / "review-checkout"
    git(repo, "worktree", "add", "--detach", str(checkout), head)
    host = await WorkflowTools.load(checkout, {})
    plan = await prepare_git_roster(host, {"base": base, "head": head})
    source = {key: plan["arguments"][key] for key in ("repository", "git_dir")}
    source.update(head=head, blob=git(repo, "rev-parse", f"{head}:src/b.txt"))
    (checkout / "src" / "b.txt").unlink()
    assert await read_review_git_blob(source, byte_revision(b"head B\n")) == b"head B\n"


@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
async def test_git_roster_pins_commit_bytes_and_bounds_a_nested_workspace(tmp_path, monkeypatch, object_format):
    repo = tmp_path / "project"
    root, base, head = repo_history(repo, object_format=object_format)
    git(repo, "replace", head, base)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "unrelated"))
    (root / "b.txt").write_text("uncommitted drift\n")
    (root / "untracked.txt").write_text("not in comparison\n")
    host = await WorkflowTools.load(root, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), root)
    roster = {"step": "changes", "output": "files"}
    definition = plan(host, [
        compare(base, head),
        step("pages", READ, {"path": {"item": True}}, for_each=roster, exports=["text"], collect=["items"]),
    ])
    assert definition["version"] == 9 and definition["maximum_mapped_calls"] == 16
    run = store.open(definition)["id"]
    report = await store.run(run, host)
    changes = report["steps"]["changes"]
    assert changes["outputs"] == {"files": ["a.txt", "b.txt"], "count": 2, "base": base, "head": head, "omitted": 3}
    assert changes["collection"]["omitted"] == {"deleted": 1, "non_regular": 2, "unsupported_path": 0}
    assert changes["collection"]["items"][0]["revision"] == byte_revision(b"head A\n")
    assert changes["collection"]["items"][1]["blob"] == git(repo, "rev-parse", f"{head}:src/b.txt")
    assert report["steps"]["pages"]["expansion"]["source"]["git"]["sha256"] == changes["collection"]["sha256"]
    assert report["steps"]["pages:1"]["outputs"] == {"text": "head A"}
    assert report["steps"]["pages:2"]["reason"] == "mapped_revision_differs_from_git_head"
    assert report["state"] == "partial"


async def test_git_roster_refuses_dynamic_revisions_and_partial_exports(tmp_path):
    root, base, head = repo_history(tmp_path)
    host = await WorkflowTools.load(root, {})
    with pytest.raises(ValueError, match="full base and head commit IDs"):
        plan(host, [compare(base, "HEAD")])
    with pytest.raises(ValueError, match="Git workflow commits and scope"):
        plan(host, [
            step("source", READ, {"path": "a.txt"}, exports=["text"]),
            compare({"step": "source", "output": "text"}, head),
        ])
    limited = await WorkflowTools.load(
        root, {"wairu": {"plugins": {"files": {"max_glob_results": 1}}}},
    )
    store = Workflows(SessionJournal(tmp_path / "journal"), root)
    run = store.open(plan(limited, [compare(base, head)]))["id"]
    refused = (await store.run(run, limited))["steps"]["changes"]
    assert refused["state"] == "failed" and "roster limit" in refused["reason"]
    assert "outputs" not in refused and "collection" not in refused
    blob = git(tmp_path, "rev-parse", f"{head}:src/a.txt")
    run = store.open(plan(host, [compare(base, blob)]))["id"]
    wrong_type = (await store.run(run, host))["steps"]["changes"]
    assert wrong_type["state"] == "failed" and "Git rev-parse failed" in wrong_type["reason"]


async def test_git_roster_obeys_the_effective_file_enumeration_grant(tmp_path):
    repo = tmp_path / "repo"
    _, base, head = repo_history(repo)
    host = await WorkflowTools.load(repo, {"wairu": {
        "plugins": {"files": {"allowed_dirs": [str(repo / "src")]}},
        "grimoire": {"tool_policy": {"glob": {"requires_approval": True}}},
    }})
    with pytest.raises(PermissionError, match="outside allowed directories"):
        plan(host, [compare(base, head)])
    store = Workflows(SessionJournal(tmp_path / "journal"), repo)
    run = store.open(plan(host, [compare(base, head, path="src")]))["id"]
    offered = (await store.run(run, host))["steps"]["changes"]
    assert offered["state"] == "awaiting_approval"
    assert "outputs" not in offered and offered["request"]["arguments"]["head"] == head
    await store.decide(run, offered["approval"], True)
    result = (await store.run(run, host))["steps"]["changes"]["outputs"]
    assert result["files"] == ["src/a.txt", "src/b.txt"]


async def test_native_swarm_offer_keeps_its_git_comparison_and_refuses_drift(tmp_path):
    root, base, head = repo_history(tmp_path)
    host = await WorkflowTools.load(root, {})
    store = Workflows(SessionJournal(tmp_path / "journal"), root)
    authority = {
        "instance": "fixture", "provider": "fixture", "model": "review-model", "destination_revision": "a" * 64,
        "budget": "budget", "target": "fixture:review-model#fixture", "store": "store", "output_limit": 40,
    }
    definition = plan(host, [
        compare(base, head),
        step("review", REVIEW, {
            "description": "Review the committed candidate", "prompt_template": "Read {{item}}",
            "items": {"step": "changes", "output": "files"},
        }),
    ], model=authority)
    run = store.open(definition)["id"]

    def provider_not_called(*args):
        pytest.fail("Preparing the offer or encountering Git drift must not call a provider")

    offered = await store.run(run, host, model_client=provider_not_called)
    review = offered["steps"]["review"]
    assert review["state"] == "awaiting_approval", review
    request = review["request"]["review"]
    assert [Path(entry["path"]).name for entry in request["files"]] == ["a.txt", "b.txt"]
    assert request["discovery"]["git"]["head"] == head
    assert request["discovery"]["git"]["sha256"] == offered["steps"]["changes"]["collection"]["sha256"]
    assert request["files"][1]["revision"] == byte_revision(b"head B\n")
    await store.decide(run, review["approval"], True)
    (root / "b.txt").write_text("working version changed after approval\n")
    report = await store.run(run, host, model_client=provider_not_called)
    assert report["steps"]["review"]["state"] == "failed"
    assert "differs from its committed Git revision" in report["steps"]["review"]["reason"]
