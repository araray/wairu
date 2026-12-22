import hashlib
import json
import subprocess

import pytest
from typer.testing import CliRunner

from wairu.cli.commands.swarm import app
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_assignments import read_worker_assignment
from wairu.sessions.swarm_changes import capture_git_assignments, capture_git_review
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_view import swarm_batch_report


@pytest.mark.parametrize(("selectors", "message"), [
    (["1=src/core.py:5-8"], "fresh managed worktree"),
    (["2=../src/core.py:5-8"], "repository-relative"),
    (["2=src/core.py:8-5"], "ascending line range"),
    (["2=src/core.py:5-8", "2=src/core.py:5-8"], "must be distinct"),
])
def test_opening_source_manifest_rejects_invalid_grants(selectors, message):
    from wairu.sessions.swarm_submissions import validate_submission

    with pytest.raises(ValueError, match=message):
        validate_submission({
            "description": "Review and implement", "prompt_template": "{{item}}",
            "items": ["Review", "Fix"], "member_worktrees": [None, "a" * 32],
            "member_opening_sources": selectors,
        })


def test_mixed_review_validates_evidence_in_roster_order():
    from wairu.sessions.swarm_submissions import OperatorSubmission, validate_submission

    source = "a" * 32 + "/1"
    engine_range = {"path": "engine.cpp", "start": 8, "end": 12}
    api_range = {"path": "api.py", "start": 20, "end": 26}
    finding = {
        "checks": [{"id": "rule", "question": "Which rule is implemented here?", "ranges": [1]}],
        "correction_excerpt_bytes": 500,
    }
    args = {
        "description": "Check the engine and API", "prompt_template": "{{item}}",
        "items": ["Review API"], "resume_agent_ids": {source: "Recheck the engine"},
        "member_required_reads": [[engine_range], [api_range]],
        "member_required_findings": [finding, None],
    }
    assert validate_submission(args) == args
    with pytest.raises(ValueError, match="read-only assignments"):
        OperatorSubmission.bind("/workspace", None, args, None, continued_worktrees=("b" * 32,))

    legacy = {**args, "member_required_reads": [[api_range]], "member_required_findings": [finding]}
    assert validate_submission(legacy) == legacy
    with pytest.raises(ValueError, match="one-based required read ranges"):
        validate_submission({**legacy, "member_required_findings": [finding, None]})


def test_slash_launch_pairs_a_draft_check_with_its_fresh_writer():
    from wairu.repl.swarm_launch import _inline_submission, _launch_flags
    from wairu.sessions.swarm_submissions import worktree_options

    assignment = "a" * 32
    flags = _launch_flags(
        f'--task "Review the candidate" --task "Fix the candidate" '
        f'--worktree 2={assignment} --draft-check 2=regressions --check-base --require-edit 2 '
        '--opening-source 2=src/core.py:5-8 --opening-symbol "2=src/core.py#Parser.parse" '
        '--max-output-tokens 2048 --reasoning-tokens 512',
    )
    worktrees = worktree_options(len(flags.task), flags.worktree)
    args = _inline_submission(flags, "deepseek:fixture", flags.task, {}, member_worktrees=worktrees)
    assert args["member_worktrees"] == [None, assignment]
    assert args["member_draft_checks"] == [None, "regressions"]
    assert args["member_required_edits"] == [2]
    assert args["member_opening_sources"] == ["2=src/core.py:5-8"]
    assert args["member_opening_symbols"] == ["2=src/core.py#Parser.parse"]
    assert args["check_base"] is True
    assert args["worker_generation_budget"] == {"max_output_tokens": 2048, "reasoning_tokens": 512}
    with pytest.raises(ValueError, match="below the total output limit"):
        _launch_flags('--task "Review the candidate" --max-output-tokens 512 --reasoning-tokens 512')
    with pytest.raises(ValueError, match="Use --check-base with --draft-check"):
        _launch_flags(f'--task "Fix the candidate" --worktree 1={assignment} --check-base')
    flags.draft_check = ["1=regressions"]
    with pytest.raises(ValueError, match="named profile check for a fresh writable assignment"):
        _inline_submission(flags, "deepseek:fixture", flags.task, {}, member_worktrees=worktrees)
    flags.draft_check = ["2=regressions"]
    for invalid in (["1"], ["3"], ["2", "2"]):
        flags.require_edit = invalid
        with pytest.raises(ValueError, match="distinct fresh managed worktree writers"):
            _inline_submission(flags, "deepseek:fixture", flags.task, {}, member_worktrees=worktrees)


@pytest.mark.parametrize(("arguments", "message"), [
    ("--draft --findings checks.json", "Use --findings with"),
    ("--draft --changes HEAD --require-workspace-read src.py:1-2", "fresh read-only workspace assignments"),
    ("--manifest reviews.json --require-workspace-read src.py:1-2", "fresh read-only workspace assignments"),
    ("--task Review --worktree 1=writer --require-workspace-read src.py:1-2", "fresh read-only workspace assignments"),
])
def test_slash_launch_requires_an_explicit_read_only_scope_for_findings(arguments, message):
    from wairu.repl.swarm_launch import _launch_flags

    with pytest.raises(ValueError, match=message):
        _launch_flags(arguments)


def test_slash_launch_binds_named_edits_to_their_fresh_worktree():
    from uuid import uuid4

    from wairu.repl.swarm_launch import _inline_submission, _launch_flags

    assignment = uuid4().hex
    flags = _launch_flags('--draft --require-edit-path "2=regression check.txt" --require-edit-path 2=src/core.py')
    args = _inline_submission(flags, "deepseek:fixture", ("Review", "Fix"), {},
                              member_worktrees=[None, assignment])
    assert args["member_required_edits"] == [2]
    assert args["member_required_edit_paths"] == {"2": ["regression check.txt", "src/core.py"]}
    with pytest.raises(ValueError, match="existing writer positions"):
        _inline_submission(flags, "deepseek:fixture", ("Fix",), {}, member_worktrees=[assignment])
    with pytest.raises(ValueError, match="fresh managed worktree writers"):
        _inline_submission(flags, "deepseek:fixture", ("Review", "Fix"), {},
                           member_worktrees=[assignment, None])
    with pytest.raises(ValueError, match="member_required_edit_paths"):
        _launch_flags("--manifest batch.json --require-edit-path 2=src/core.py")


def test_manifest_job_forwards_the_reviewed_worker_limits(tmp_path):
    from types import SimpleNamespace
    from uuid import uuid4

    from wairu.repl.swarm_launch import _launch_flags
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.operator_swarm_jobs import queue_operator_swarm
    from wairu.sessions.swarm_submissions import OperatorSubmission, read_submission

    path = tmp_path / "swarm.json"
    path.write_text(json.dumps({"description": "Review", "prompt_template": "{{item}}", "items": ["Audit this"],
                                "model": "vllm:fixture", "worker_generation_budget": {"max_output_tokens": 1024},
                                "member_required_reads": [[{"path": "settings.txt", "start": 1, "end": 1}]]}))
    flags = _launch_flags(f'--manifest "{path}" --reasoning-tokens 256 --evidence-retry-turns 0')
    args = read_submission(path, worker_generation_budget=flags.worker_generation_budget,
                           evidence_retry_turns=flags.evidence_retry_turns)
    workspace, request = str(tmp_path), uuid4().hex
    submission = OperatorSubmission.bind(workspace, request, args, None)
    launches = []

    def start(argv, **options):
        launches.append(argv)
        return {"job_id": options["job_id"]}

    jobs = SimpleNamespace(session_journal=SessionJournal(tmp_path / "journal"), workspace=workspace,
                           owner="owner", start=start)
    queue_operator_swarm(jobs, args, request, submission, config_path=None, budget=None, path=path)
    [argv] = launches
    assert "--max-output-tokens=1024" in argv and "--reasoning-tokens=256" in argv
    assert "--evidence-retry-turns=0" in argv
    with pytest.raises(ValueError, match="differ from the swarm manifest"):
        read_submission(path, worker_generation_budget={"max_output_tokens": 2048})


async def test_template_assignment_reopens_expanded_text_and_preserves_old_item_links(tmp_path):
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    batch = SwarmReceipts(journal, workspace, "owner")
    item = "src/parser.py {{item}}"
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Review", "items": [item],
        "prompt_template": "Inspect {{item}}. Verify {{item}}.",
    })
    prompt = f"Inspect {item}. Verify {item}."
    assignment = read_worker_assignment(journal, workspace, batch.id, 1)
    assert assignment.record(1)["text"] == prompt
    assert assignment.digest == hashlib.sha256(prompt.encode()).hexdigest()
    old_digest = hashlib.sha256(item.encode()).hexdigest()
    assert read_worker_assignment(journal, workspace, batch.id, 1, digest=old_digest).record(1)["text"] == item


async def test_git_review_scopes_keep_index_worktree_and_merge_base_diffs_distinct(tmp_path):
    from benchmarks.replacement import git
    from wairu.repl.swarm_launch import _launch_flags, review_launch_arguments

    git(tmp_path, "init", "-q", "-b", "main")
    source, upstream = tmp_path / "feature.py", tmp_path / "upstream.py"
    source.write_text("base feature\n")
    upstream.write_text("base upstream\n")
    git(tmp_path, "add", ".")

    def commit(name):
        git(tmp_path, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", name)

    commit("base")
    base = git(tmp_path, "rev-parse", "HEAD").strip()
    git(tmp_path, "checkout", "-qb", "feature")
    source.write_text("staged feature\n")
    git(tmp_path, "add", "feature.py")
    source.write_text("unstaged feature\n")
    upstream.write_text("working upstream only\n")
    (tmp_path / "untracked.py").write_text("untracked data\n")

    staged = _launch_flags(review_launch_arguments("--staged"))
    assert staged.changes == "HEAD" and staged.staged and staged.together
    [index_patch] = (await capture_git_assignments(tmp_path, staged.changes, staged=True, together=True)).values()
    assert "+staged feature" in index_patch and "captured index" in index_patch
    assert "unstaged feature" not in index_patch and "upstream.py" not in index_patch
    [worktree_patch] = (await capture_git_assignments(tmp_path, "HEAD", unstaged=True, together=True)).values()
    assert "-staged feature" in worktree_patch and "+unstaged feature" in worktree_patch
    assert "+working upstream only" in worktree_patch and "untracked data" not in worktree_patch
    with pytest.raises(ValueError, match="either --staged or --unstaged"):
        _launch_flags(review_launch_arguments("--staged --unstaged"))
    with pytest.raises(ValueError, match="Omit the base"):
        _launch_flags(review_launch_arguments("main --unstaged"))
    with pytest.raises(ValueError, match="one base commit"):
        _launch_flags(review_launch_arguments("main...HEAD --staged"))

    source.write_text("staged feature\n")
    upstream.write_text("base upstream\n")
    commit("feature")
    git(tmp_path, "checkout", "-q", "main")
    upstream.write_text("upstream branch only\n")
    git(tmp_path, "add", "upstream.py")
    commit("upstream")
    git(tmp_path, "checkout", "-q", "feature")
    branch_review = await capture_git_review(tmp_path, "main...HEAD", together=True)
    endpoint_review = await capture_git_review(tmp_path, "main..HEAD", together=True)
    [branch] = branch_review.assignments.values()
    [endpoints] = endpoint_review.assignments.values()
    head = git(tmp_path, "rev-parse", "HEAD").strip()
    assert branch_review.commits == {"base": base, "head": head}
    assert endpoint_review.commits == {"base": git(tmp_path, "rev-parse", "main").strip(), "head": head}
    assert f"merge base {base}" in branch and "+staged feature" in branch
    assert "upstream.py" not in branch and "-upstream branch only" in endpoints


@pytest.mark.parametrize("together", [False, True], ids=["per-file", "complete-change"])
async def test_git_assignment_pages_reopen_the_admitted_patch_after_the_checkout_changes(tmp_path, monkeypatch, together):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    subprocess.run(["git", "init", "-q"], check=True)
    source = workspace / "a.py"
    sibling = workspace / "other.py"
    for file in (source, sibling):
        file.write_text("original\n")
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "original"], check=True)
    source.write_text("fixture = 1\n" * 500 + "# captured end\x1b[7m\n")
    sibling.write_text("other change\n")
    assignments = list((await capture_git_assignments(workspace, "HEAD", together=together)).values())
    assert len(assignments) == (1 if together else 2)
    assert ("+other change" in assignments[0]) is together
    if together:
        from wairu.sessions import swarm_changes

        read = swarm_changes.read_git_output

        async def change_during_capture(*args, **kwargs):
            captured = await read(*args, **kwargs)
            if "--patch" in args:
                source.write_text("# new content with the same Git status\n")
            return captured

        with monkeypatch.context() as drift:
            drift.setattr(swarm_changes, "read_git_output", change_during_capture)
            with pytest.raises(ValueError, match="Git patch changed during capture"):
                await capture_git_assignments(workspace, "HEAD", together=True)
    batch = SwarmReceipts(default_journal(), str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Frozen change review", "items": assignments,
    })

    source.write_text("# different checkout\n")
    cli = CliRunner()
    args = ["assignment", batch.id, "1"]
    first = cli.invoke(app, [*args, "--json"])
    assert first.exit_code == 0, first.output
    first_page = json.loads(first.output)
    expected = assignments[0]
    digest = hashlib.sha256(expected.encode()).hexdigest()
    assert first_page["sha256"] == digest and first_page["page_count"] > 1
    pages = [first_page["text"]]
    for number in range(2, first_page["page_count"] + 1):
        result = cli.invoke(app, [*args, "--sha256", digest, "--page", str(number), "--json"])
        assert result.exit_code == 0, result.output
        pages.append(json.loads(result.output)["text"])
    assert "".join(pages) == expected and "different checkout" not in expected
    last = swarm_batch_report("assignment", f"{batch.id} 1 --page {first_page['page_count']}")
    assert "captured end\\x1b[7m" in last and "\x1b" not in last
    wrong = cli.invoke(app, [*args, "--sha256", "0" * 64])
    assert wrong.exit_code == 2 and "does not match" in wrong.output
    monkeypatch.chdir(tmp_path)
    foreign = cli.invoke(app, args)
    assert foreign.exit_code == 2 and "Unknown stream in this workspace" in foreign.output
