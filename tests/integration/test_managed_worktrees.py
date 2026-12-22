"""Real Git worktrees, durable assignment state and isolation at the CLI boundary."""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import worktree as commands
from wairu.cli.main import app
from wairu.sessions import worktrees
from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal
from wairu.sessions.swarm_view import _summary
from wairu.sessions.swarm_worktrees import WorkerCheckout, reserve_worktrees, worktree_progress
from wairu.sessions.worktree_verifiers import verifier_output
from wairu.sessions.worktrees import Worktrees


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args]).decode().strip()


def repo(path):
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.name", "Worktree Fixture")
    git(path, "config", "user.email", "worktree@example.invalid")
    for name in ("left.txt", "right.txt"):
        (path / name).write_text("base\n")
    git(path, "add", ".")
    git(path, "commit", "-qm", "base")
    return path


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    origin = repo(tmp_path / "source")
    journal = SessionJournal(tmp_path / "local-state")
    monkeypatch.setattr(commands, "default_journal", lambda: journal)
    monkeypatch.chdir(origin)
    return origin, journal


def call(*args):
    return CliRunner().invoke(app, ["worktree", *map(str, args)])


def command(*args):
    result = call(*args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def force_git_234(monkeypatch):
    """Emulate stock Git 2.34, which rejects 'worktree list --porcelain -z'."""
    real_git = worktrees._git

    def old_git(cwd, *args, **kwargs):
        if args == ("worktree", "list", "--porcelain", "-z"):
            return subprocess.CompletedProcess(args, 129, b"", b"error: unknown switch `z'")
        return real_git(cwd, *args, **kwargs)

    monkeypatch.setattr(worktrees, "_git", old_git)


def test_worktree_create_survives_git_without_nul_listing_support(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    force_git_234(monkeypatch)
    destination = tmp_path / "writer"
    assignment = command("create", destination, "--target", "main")
    assert assignment["state"] == "ready" and assignment["path"] == str(destination)


def test_listing_falls_back_to_administrative_data_for_exact_paths(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    tricky = tmp_path / "tricky\nworktree"
    git(origin, "worktree", "add", "--detach", os.fsdecode(tricky))
    force_git_234(monkeypatch)
    # The newline path must register exactly and still protect nesting.
    result = call("create", tricky / "nested", "--target", "main")
    assert result.exit_code == 2 and "outside existing worktrees" in result.output
    assert not (tricky / "nested").exists()
    assignment = command("create", tmp_path / "sibling", "--target", "main")
    assert assignment["state"] == "ready"
    git(origin, "worktree", "lock", os.fsdecode(tricky))
    rows = [row for row in _registered_rows(origin) if "locked" in row]
    assert [os.fsdecode(row["worktree"]) for row in rows] == [os.fsdecode(tricky)]


def _registered_rows(origin):
    from wairu.sessions.git_worktree_listing import registered_worktrees

    common = Path(git(origin, "rev-parse", "--git-common-dir"))
    return registered_worktrees(worktrees._git, origin, common)


def test_swarm_draft_file_review_resolves_exact_literal_paths(workspace, tmp_path):
    origin, journal = workspace
    (origin / "node").write_text("Obsolete single file.\n")
    git(origin, "add", "node")
    git(origin, "commit", "-qm", "Add a file that will become a directory")
    base = git(origin, "rev-parse", "HEAD")
    checkout = tmp_path / "writer"
    assignment = command("create", checkout, "--target", "main")["assignment"]
    (checkout / "node").unlink()
    (checkout / "node").mkdir()
    (checkout / "node/child.txt").write_text("Unselected descendant.\n")
    (checkout / "left.txt").write_text("Selected edit.\n")
    (checkout / "literal [?].txt").write_text("Selected literal file.\n")
    (checkout / "literal x.txt").write_text("Unselected similar name.\n")
    git(checkout, "add", "-A")
    git(checkout, "commit", "-qm", "Create saved draft")
    head = git(checkout, "rev-parse", "HEAD")
    verifier = "a" * 32
    coordinates = assignment, base, head, verifier
    git(origin, "update-ref", f"refs/wairu/worktrees/{assignment}/draft-checks/{verifier}", head)
    manager = Worktrees(journal, origin)
    assert manager.swarm_draft_review_paths(*coordinates) == (
        "left.txt", "literal [?].txt", "literal x.txt", "node", "node/child.txt",
    )
    patch, scope = manager.review_swarm_draft_files(*coordinates, ("literal [?].txt", "left.txt"))
    assert scope == {"selected": ["left.txt", "literal [?].txt"], "omitted": ["literal x.txt", "node", "node/child.txt"]}
    assert "Selected literal file." in patch and "Selected edit." in patch and "Unselected" not in patch
    with pytest.raises(ValueError, match="absent from the selected comparison"):
        manager.review_swarm_draft_files(*coordinates, ("literal *.txt",))
    with pytest.raises(ValueError, match="file-to-directory transition"):
        manager.review_swarm_draft_files(*coordinates, ("node",))
    complete, _ = manager.review_swarm_draft_files(*coordinates, ("node", "node/child.txt"))
    assert "Unselected descendant." in complete and "Obsolete single file." in complete


def test_two_assignments_keep_the_dirty_origin_and_each_others_files(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    (origin / "left.txt").write_text("owner's staged change\n")
    git(origin, "add", "left.txt")
    (origin / "owner.txt").write_text("untracked\n")
    baseline = git(origin, "status", "--porcelain")
    base = git(origin, "rev-parse", "HEAD")

    assert command("list") == []
    left = command("create", tmp_path / "left branch", "--target", "main", "--owns", "left.txt")
    right = command("create", tmp_path / "right", "--target", "refs/heads/main", "--owns", "right.txt")
    assert left["base"] == right["base"] == base
    assert left["state"] == right["state"] == "ready"
    assert left["origin_dirty"] and left["origin_status_sha256"] == right["origin_status_sha256"]
    assert left["owned_paths"] == ["left.txt"] and right["owned_paths"] == ["right.txt"]
    assert left["branch"] != right["branch"]
    assert git(origin, "status", "--porcelain") == baseline
    assert git(origin, "symbolic-ref", "HEAD") == "refs/heads/main"
    first, second = tmp_path / "left branch", tmp_path / "right"
    (first / "left.txt").write_text("worker left\n")
    (second / "right.txt").write_text("worker right\n")
    assert (first / "right.txt").read_text() == (second / "left.txt").read_text() == "base\n"
    assert not (first / "owner.txt").exists()

    monkeypatch.chdir(second)
    assert command("show", left["assignment"])["dirty"]
    assert {row["assignment"] for row in command("list")} == {left["assignment"], right["assignment"]}
    assert command("retry", left["assignment"])["through_seq"] == 2


def test_worker_cannot_write_through_a_hard_link_to_the_origin(workspace, tmp_path):
    origin, journal = workspace
    worktrees = Worktrees(journal, origin)
    path = tmp_path / "writer"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt")["assignment"]
    checkout = WorkerCheckout(worktrees, worktrees.bind_worker(assignment))
    file = path / "left.txt"
    file.unlink()
    os.link(origin / "left.txt", file)
    assert checkout.resolve("left.txt", []) == file
    with pytest.raises(PermissionError):
        checkout.resolve("left.txt", [], write=True)
    assert (origin / "left.txt").read_bytes() == b"base\n"


def test_writer_continuation_refuses_staging_and_reverted_out_of_scope_commits(workspace, tmp_path):
    origin, journal = workspace
    worktrees = Worktrees(journal, origin)
    path = tmp_path / "writer"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt")["assignment"]
    binding = worktrees.bind_worker(assignment)
    (path / "left.txt").write_text("worker edit\n")
    seal = worktrees.worker_checkpoint(binding)
    git(path, "add", "left.txt")
    with pytest.raises(ValueError, match="unstaged or committed"):
        worktrees.continue_worker(binding, seal)
    git(path, "commit", "-qm", "owned edit")
    assert worktrees.continue_worker(binding, seal)["checkpoint"] == {
        **seal, "head": git(path, "rev-parse", "HEAD"),
    }
    for content in ("out of scope\n", "base\n"):
        (path / "right.txt").write_text(content)
        git(path, "add", "right.txt")
        git(path, "commit", "-qm", "touch an unowned file")
    with pytest.raises(ValueError, match="outside the assignment"):
        worktrees.continue_worker(binding, seal)


def test_reserved_assignment_retries_without_claiming_an_existing_directory(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    path = tmp_path / "reserved"
    worktrees = Worktrees(journal, origin)
    original = worktrees._provision

    def interrupt(manifest):
        real_append = worktrees._append
        with monkeypatch.context() as scoped:
            def one_interrupted_write(saved, tail, name, kind, body):
                if kind == "worktree.ready":
                    raise ValueError("interrupted before the ready record")
                return real_append(saved, tail, name, kind, body)
            scoped.setattr(worktrees, "_append", one_interrupted_write)
            original(manifest)

    monkeypatch.setattr(worktrees, "_provision", interrupt)
    with pytest.raises(ValueError, match="was reserved"):
        worktrees.create(path, "main", [])
    reserved, = command("list")
    assert reserved["state"] == "reserved" and reserved["through_seq"] == 1
    assignment = reserved["assignment"]
    (path / "owner.txt").write_text("preserve this\n")
    result = call("retry", assignment)
    assert result.exit_code != 0 and "pinned base" in result.output
    assert (path / "owner.txt").read_text() == "preserve this\n"
    (path / "owner.txt").unlink()
    assert command("retry", assignment)["state"] == "ready"
    git(origin, "worktree", "remove", str(path))
    assert command("retry", assignment)["state"] == "missing"
    assert not path.exists()


def test_repository_and_path_binding(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    other = repo(tmp_path / "another")
    path = tmp_path / "reserved"
    created = command("create", path, "--target", "main")
    for forbidden in (other, origin / "nested", path / "nested"):
        failure = call("create", forbidden, "--target", "main")
        assert failure.exit_code != 0 and "directory" in failure.output
    assert call("create", tmp_path / "outside", "--target", "main", "--owns", "../anything").exit_code != 0
    monkeypatch.chdir(other)
    assert command("list") == []
    assert "Unknown stream" in call("show", created["assignment"]).output
    monkeypatch.setenv("GIT_DIR", str(origin / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(origin))
    assert command("list") == []


def write_commit(path, filename, content):
    (path / filename).write_text(content)
    git(path, "add", filename)
    git(path, "commit", "-qm", f"edit {filename}")
    return git(path, "rev-parse", "HEAD")


def review(assignment, base, head, decision="approve"):
    return command(
        "review", assignment, "--base", base, "--head", head, "--reviewer", "separate reviewer",
        "--decision", decision, "--check", "fixture verifier passed",
    )


def test_reviewed_handoffs_integrate_two_distinct_changes_after_refresh(workspace, tmp_path):
    origin, _ = workspace
    (origin / "untracked.txt").write_text("keep\n")
    git(origin, "branch", "release")
    integration = tmp_path / "release"
    git(origin, "worktree", "add", str(integration), "release")
    left_path = tmp_path / "left"
    right_path = tmp_path / "right"
    left = command("create", left_path, "--target", "release", "--owns", "left.txt")
    right = command("create", right_path, "--target", "release", "--owns", "right.txt")
    base = left["base"]
    left_head = write_commit(left_path, "left.txt", "reviewed left\n")
    right_head = write_commit(right_path, "right.txt", "reviewed right\n")
    first = review(left["assignment"], base, left_head)
    second = review(right["assignment"], base, right_head)
    assert first["checks"] == ["fixture verifier passed"]
    assert review(left["assignment"], base, left_head) == first

    prepared = command("prepare", left["assignment"], "--review", first["seq"])
    assert prepared["head"] == left_head
    assert git(integration, "rev-parse", "HEAD") == base
    git(integration, "merge", "--ff-only", prepared["branch"])
    assert git(integration, "rev-parse", "HEAD") == left_head
    denied = call("prepare", right["assignment"], "--review", second["seq"])
    assert denied.exit_code != 0 and "Target advanced" in denied.output
    assert git(right_path, "rev-parse", "HEAD") == right_head
    assert command("prepare", left["assignment"], "--review", first["seq"]) == prepared

    git(right_path, "rebase", "release")
    new_right_head = git(right_path, "rev-parse", "HEAD")
    renewed = review(right["assignment"], left_head, new_right_head)
    handoff = command("prepare", right["assignment"], "--review", renewed["seq"])
    git(integration, "merge", "--ff-only", handoff["branch"])
    assert (integration / "left.txt").read_text() == "reviewed left\n"
    assert (integration / "right.txt").read_text() == "reviewed right\n"
    assert git(origin, "rev-parse", "HEAD") == base
    assert git(origin, "status", "--porcelain") == "?? untracked.txt"
    assert command("show", right["assignment"])["reviews"] == [second, renewed]


async def test_terminal_worktree_diff_does_not_follow_a_moved_target(workspace, tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from wairu.repl.commands import REPLCommandHandler
    from wairu.sessions.workspace_diff import worktree_diff_command

    origin, journal = workspace
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    checkout = tmp_path / "candidate"
    opened = command("create", checkout, "--target", "main", "--owns", "left.txt")
    assignment, base = opened["assignment"], opened["base"]
    head = write_commit(checkout, "left.txt", "candidate\n")
    args = f"{assignment} --path left.txt"
    first, read = await worktree_diff_command(args)
    assert first["candidate"] == (base, head) and "+candidate" in first["selected"]["reviewed_diff"]
    write_commit(origin, "right.txt", "advanced\n")
    assert read(operation=1) == first
    with pytest.raises(ValueError, match="commit changed"):
        await worktree_diff_command(f"{args} --base {base} --head {head}")
    terminal = REPLCommandHandler(SimpleNamespace())
    assert await terminal.handle(f"/worktree review {assignment} {base} {head} approve")
    assert "Target advanced" in capsys.readouterr().out
    assert not Worktrees(journal, origin).show(assignment)["reviews"]


def test_retirement_retains_the_reviewed_commit_and_refuses_stale_or_locked_selection(workspace, tmp_path):
    origin, _ = workspace
    path = tmp_path / "retire candidate"
    tools = origin / "tools"
    tools.mkdir()
    script = tools / "verify.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    (tools / "dangling").symlink_to("../optional.txt")
    git(origin, "add", "tools")
    git(origin, "commit", "-qm", "nested executable and symlink")
    (origin / "owner.txt").write_text("keep this unrelated file\n")
    record = command("create", path, "--target", "main", "--owns", "left.txt")
    assignment = record["assignment"]
    head = write_commit(path, "left.txt", "retained review\n")
    approved = review(assignment, record["base"], head)
    prepared = command("prepare", assignment, "--review", approved["seq"])
    current = command("show", assignment)
    assert "current provisioned worktree sequence" in call(
        "retire", assignment, "--head", head, "--at", record["through_seq"],
    ).output
    assert "selected commit" in call(
        "retire", assignment, "--head", record["base"], "--at", current["through_seq"],
    ).output
    options = ("retire", assignment, "--head", head, "--at", current["through_seq"])
    git(origin, "worktree", "lock", str(path))
    assert "original unlocked worktree" in call(*options).output
    git(origin, "worktree", "unlock", str(path))
    retired = command(*options)
    assert retired["state"] == "retired" and retired["head"] == head and retired["dirty"] is None
    assert retired["reviews"] == [approved] and len(retired["prepared"]) == 1
    assert git(origin, "rev-parse", retired["retirement"]["ref"]) == head
    assert git(origin, "rev-parse", retired["branch"]) == git(origin, "rev-parse", prepared["branch"]) == head
    assert git(origin, "show", f"{retired['retirement']['ref']}:left.txt") == "retained review"
    assert git(origin, "show", f"{retired['retirement']['ref']}:tools/dangling") == "../optional.txt"
    assert git(origin, "status", "--porcelain") == "?? owner.txt"
    assert not path.exists() and str(path) not in git(origin, "worktree", "list", "--porcelain")
    assert command(*options) == retired
    assert command("prepare", assignment, "--review", approved["seq"]) == prepared
    assert command("retry", assignment) == retired
    path.mkdir()
    (path / "new-owner.txt").write_text("unrelated checkout location\n")
    assert command(*options) == retired
    assert (path / "new-owner.txt").read_text() == "unrelated checkout location\n"


@pytest.mark.parametrize("local_entry", ["ignored", "assume-unchanged", "staged", "empty", "nested-git", "filtered"])
def test_retirement_preserves_data_even_when_git_reports_clean(workspace, tmp_path, local_entry):
    origin, _ = workspace
    path = tmp_path / "protected"
    if local_entry == "filtered":
        write_commit(origin, ".gitattributes", "left.txt text eol=crlf\n")
    record = command("create", path, "--target", "main")
    if local_entry == "ignored":
        (origin / ".git/info/exclude").write_text("keep.log\n")
        extra = path / "keep.log"
    elif local_entry == "nested-git":
        extra = path / "subdir" / ".git"
        extra.parent.mkdir()
    elif local_entry == "empty":
        extra = path / "empty"
        extra.mkdir()
    else:
        extra = path / "left.txt"
    if local_entry == "assume-unchanged":
        git(path, "update-index", "--assume-unchanged", "left.txt")
    content = b"checkout only\n"
    if local_entry == "filtered":
        content = b"base\r\n"
        assert extra.read_bytes() == content
    elif local_entry != "empty":
        extra.write_bytes(content)
    if local_entry == "staged":
        git(path, "add", "left.txt")
    if local_entry in ("ignored", "assume-unchanged", "empty", "filtered"):
        assert git(path, "status", "--porcelain") == ""
    result = call("retire", record["assignment"], "--at", record["through_seq"], "--head", record["head"])
    assert result.exit_code != 0 and any(term in result.output for term in ("entry", "staged changes"))
    assert command("show", record["assignment"])["through_seq"] == record["through_seq"]
    assert extra.is_dir() if local_entry == "empty" else extra.read_bytes() == content


@pytest.mark.parametrize("cut", ["before-pin", "after-remove"])
def test_retirement_recovers_from_a_process_kill(workspace, tmp_path, cut):
    origin, journal = workspace
    path = tmp_path / "recover retirement"
    record = command("create", path, "--target", "main")
    worker = """
import os
import signal
import sys
from pathlib import Path
from wairu.sessions.journal import SessionJournal
from wairu.sessions.worktrees import Worktrees
from wairu.sessions.worktree_retirement import RETIRED

w = Worktrees(SessionJournal(Path(sys.argv[1])), Path.cwd())
def cut():
    os.kill(os.getpid(), signal.SIGKILL)
append = w._append
def before_receipt(manifest, tail, command, kind, body, **kwargs):
    if kind == RETIRED:
        cut()
    return append(manifest, tail, command, kind, body, **kwargs)
if sys.argv[5] == "before-pin":
    w._transaction = lambda *_: cut()
else:
    w._append = before_receipt
w.retire(sys.argv[2], int(sys.argv[3]), sys.argv[4])
"""
    stopped = subprocess.run(
        [sys.executable, "-c", worker, str(journal.path.parent), record["assignment"], str(record["through_seq"]),
         record["head"], cut], cwd=origin, check=False, timeout=30,
    )
    assert stopped.returncode == -signal.SIGKILL
    pending = command("show", record["assignment"])
    assert pending["state"] == "retire_pending" and pending["through_seq"] == record["through_seq"] + 1
    assert path.exists() == (cut == "before-pin")
    ref = pending["retirement"]["ref"]
    worktrees = Worktrees(journal, origin)
    assert worktrees._ref(ref) == (None if cut == "before-pin" else record["head"])
    if cut == "after-remove":
        failed = call("cancel-retirement", record["assignment"], "--at", pending["through_seq"])
        assert failed.exit_code != 0 and "must still exist" in failed.output
    retired = command("retire", record["assignment"], "--at", record["through_seq"], "--head", record["head"])
    assert retired["state"] == "retired" and retired["through_seq"] == pending["through_seq"] + 1
    assert not path.exists() and worktrees._ref(ref) == record["head"]


def test_pending_retirement_preserves_a_missing_checkouts_git_registration(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    path, moved = tmp_path / "original", tmp_path / "moved"
    record = command("create", path, "--target", "main")
    options = record["assignment"], record["through_seq"], record["head"]
    worktrees = Worktrees(journal, origin)
    transaction = worktrees._transaction
    with monkeypatch.context() as scope:
        def move_after_pin(*commands):
            transaction(*commands)
            path.rename(moved)
        scope.setattr(worktrees, "_transaction", move_after_pin)
        with pytest.raises(ValueError, match="no longer points to"):
            worktrees.retire(*options)
    pending = worktrees.show(options[0])
    assert pending["state"] == "retire_pending"
    git_pointer = (moved / ".git").read_text()
    with pytest.raises(ValueError, match="no longer points to"):
        worktrees.retire(*options)
    assert Path(git_pointer.removeprefix("gitdir: ").strip()).exists()
    assert str(path) in git(origin, "worktree", "list", "--porcelain")
    assert (moved / "left.txt").read_bytes() == b"base\n"
    moved.rename(path)
    assert worktrees.retire(*options)["state"] == "retired"


def test_cancel_releases_a_reservation_and_journal_fences_do_not_assume_a_new_client(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    worktrees = Worktrees(journal, origin)
    path = tmp_path / "pending"
    record = command("create", path, "--target", "main")
    assignment = record["assignment"]
    binding = worktrees.bind_worker(assignment)
    batch, job, schedule = (uuid.uuid4().hex for _ in range(3))

    def append(stream, category, kind, body, *, parent="", tail=0, name=None, before_insert=None):
        return journal.append(stream=stream, workspace=worktrees.workspace, parent=parent, category=category,
                              expected_tail=tail, command=name or kind, kind=kind, body=body,
                              before_insert=before_insert)

    admitted = {"member_worktrees": [None, binding], "generation": 1}
    target = {"target": {"assignment": assignment}, "state": "active"}
    append(schedule, "worktree-handoff-schedule", "schedule.opened", target)
    with pytest.raises(ValueError, match="Pause the active"):
        worktrees.retirement_candidate(assignment)
    with pytest.raises(ValueError, match="Pause the active"):
        worktrees.retire(assignment, record["through_seq"], record["head"])
    append(schedule, "worktree-handoff-schedule", "schedule.paused", {**target, "state": "paused"}, tail=1)
    append(job, "worktree-handoff", "handoff.opened", {"due_utc": 100}, parent=assignment)
    with pytest.raises(ValueError, match="pending worktree handoff"):
        worktrees.retirement_candidate(assignment)
    with pytest.raises(ValueError, match="pending worktree handoff"):
        worktrees.retire(assignment, record["through_seq"], record["head"])
    append(job, "worktree-handoff", "handoff.disposition", {"state": "cancelled"}, parent=assignment, tail=1)
    append(batch, "swarm", "batch.opened", admitted,
           before_insert=lambda db: reserve_worktrees(db, batch, [None, binding], [], admitted))
    with pytest.raises(ValueError, match="swarm batch is still open"):
        worktrees.retirement_candidate(assignment)
    with pytest.raises(ValueError, match="swarm batch is still open"):
        worktrees.retire(assignment, record["through_seq"], record["head"])
    append(batch, "swarm", "member.result", {"generation": 1, "ordinal": 2, "result": {"ok": True}},
           tail=1, name="1:result-2")
    append(batch, "swarm", "batch.closed", {"generation": 1}, tail=2, name="1:close")
    with JournalWriter(journal, worktrees.workspace, "", "swarm", batch).claim():
        with pytest.raises(CoordinatorBusy):
            worktrees.retire(assignment, record["through_seq"], record["head"])

    # A local writer appeared after the Git pin. Preserve it and release the reservation.
    original = worktrees._transaction
    scratch = path / "operator-note"
    with monkeypatch.context() as scope:
        def write_after_pin(*commands):
            original(*commands)
            scratch.write_text("keep this local note\n")
        scope.setattr(worktrees, "_transaction", write_after_pin)
        with pytest.raises(ValueError, match="Unretained worktree entry"):
            worktrees.retire(assignment, record["through_seq"], record["head"])
    shown = command("show", assignment)
    assert shown["state"] == "retire_pending"
    assert shown["retirement"]["ref"]
    progress = worktree_progress(journal, [binding])[assignment]
    assert "Retirement pending" in _summary({"worktree": {**binding, **progress}})
    with pytest.raises(ValueError, match="retirement is pending"):
        worktrees.check_worker_checkout(binding)
    with pytest.raises(sqlite3.IntegrityError, match="retirement is pending"):
        append(uuid.uuid4().hex, "swarm", "batch.opened", admitted)
    with pytest.raises(sqlite3.IntegrityError, match="retirement is pending"):
        append(uuid.uuid4().hex, "worktree-handoff", "handoff.opened", {}, parent=assignment)
    with pytest.raises(sqlite3.IntegrityError, match="retirement is pending"):
        append(schedule, "worktree-handoff-schedule", "schedule.resumed", target, tail=2)
    with pytest.raises(sqlite3.IntegrityError, match="retirement is pending"):
        append(batch, "swarm", "batch.resumed", {"ordinals": [2], "generation": 2}, tail=3)
    append(batch, "swarm", "batch.resumed", {"ordinals": [1], "generation": 2}, tail=3)
    append(batch, "swarm", "batch.closed", {"generation": 2}, tail=4, name="2:close")
    cancelled = command("cancel-retirement", assignment, "--at", shown["through_seq"])
    assert cancelled["state"] == "ready" and cancelled["retirement"]["state"] == "cancelled"
    assert command("cancel-retirement", assignment, "--at", shown["through_seq"]) == cancelled
    assert scratch.read_text() == "keep this local note\n"
    assert git(origin, "rev-parse", shown["retirement"]["ref"]) == record["head"]
    scratch.unlink()
    retired = command("retire", assignment, "--at", cancelled["through_seq"], "--head", record["head"])
    progress = worktree_progress(journal, [binding])[assignment]
    assert retired["retirement"]["ref"] != shown["retirement"]["ref"]
    assert f"Retained commit {record['head']}" in _summary({"worktree": {**binding, **progress}})


def test_review_fences_scope_head_and_supersession(workspace, tmp_path):
    path = tmp_path / "owned"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "first\n")
    first = review(aid, base, head)
    review(aid, base, head, "changes-requested")
    superseded = call("prepare", aid, "--review", first["seq"])
    assert superseded.exit_code != 0 and "superseded" in superseded.output
    approved = review(aid, base, head)
    next_head = write_commit(path, "right.txt", "outside the assignment\n")
    changed = call("prepare", aid, "--review", approved["seq"])
    assert changed.exit_code != 0 and "Assignment head changed" in changed.output
    escaped = call(
        "review", aid, "--base", base, "--head", next_head, "--reviewer", "reviewer",
        "--decision", "approve",
    )
    assert escaped.exit_code != 0 and "outside the assignment" in escaped.output
    reverted = write_commit(path, "right.txt", "base\n")
    assert git(path, "diff", "--name-only", base, reverted) == "left.txt"
    retained = call(
        "review", aid, "--base", base, "--head", reverted, "--reviewer", "reviewer",
        "--decision", "approve",
    )
    assert retained.exit_code != 0 and "outside the assignment" in retained.output
    assert command("show", aid)["prepared"] == []


def test_rebase_conflict_keeps_both_worktrees_and_pinned_heads(workspace, tmp_path):
    origin, _ = workspace
    path = tmp_path / "conflict"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "worker\n")
    approved = review(aid, base, head)
    current = write_commit(origin, "left.txt", "owner\n")
    rebase = subprocess.run(["git", "-C", str(path), "rebase", "main"], capture_output=True)
    assert rebase.returncode != 0 and b"CONFLICT" in rebase.stdout
    state = command("show", aid)
    assert state["state"] == "rebasing" and state["dirty"]
    assert state["base"] == base and state["target_head"] == current
    assert state["reviews"] == [approved]
    assert "<<<<<<<" in (path / "left.txt").read_text()
    assert (origin / "left.txt").read_text() == "owner\n"
    assert call("prepare", aid, "--review", approved["seq"]).exit_code != 0
    git(path, "rebase", "--abort")
    assert command("show", aid)["head"] == head


def test_prepare_checks_git_refs_atomically_and_recovers_a_committed_publication(
    workspace, tmp_path, monkeypatch,
):
    origin, journal = workspace
    path = tmp_path / "publish"
    git(origin, "branch", "target")
    assignment = command("create", path, "--target", "target")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "approved\n")
    approved = review(aid, base, head)
    worktrees = Worktrees(journal, origin)
    new_target = write_commit(origin, "right.txt", "target raced\n")
    transaction = worktrees._transaction

    def race(*commands):
        git(origin, "update-ref", "refs/heads/target", new_target, base)
        transaction(*commands)

    with monkeypatch.context() as scoped:
        scoped.setattr(worktrees, "_transaction", race)
        with pytest.raises(ValueError, match="update-ref failed"):
            worktrees.prepare(aid, approved["seq"])
    assert command("show", aid)["prepared"] == []
    assert not git(origin, "branch", "--list", "wairu/reviewed/*")
    git(origin, "update-ref", "refs/heads/target", base, new_target)

    def interrupted(*args):
        raise ValueError("interrupted before journal publication")

    with monkeypatch.context() as scoped:
        scoped.setattr(worktrees, "_append", interrupted)
        with pytest.raises(ValueError, match="interrupted before journal"):
            worktrees.prepare(aid, approved["seq"])
    after_publish = command("show", aid)
    retirement = call("retire", aid, "--at", after_publish["through_seq"], "--head", head)
    assert retirement.exit_code != 0 and "Recover the interrupted publication" in retirement.output
    assert path.is_dir() and command("show", aid) == after_publish
    git(origin, "update-ref", "refs/heads/target", new_target, base)
    monkeypatch.chdir(path)
    restored = command("prepare", aid, "--review", approved["seq"])
    assert restored["head"] == head
    assert git(origin, "rev-parse", restored["branch"]) == head
    assert git(origin, "rev-parse", "refs/heads/target") == new_target
    assert command("show", aid)["prepared"] == [restored]


def verification_args(assignment, base, head, *argv, options=()):
    return ("verify", assignment, "--base", base, "--head", head, *options, "--", *argv)


def approval_args(assignment, base, head, *verification):
    receipts = [arg for seq in verification for arg in ("--verification", str(seq))]
    return ("review", assignment, "--base", base, "--head", head, "--reviewer", "release reviewer",
            "--decision", "approve", *receipts)


def test_verifier_runs_from_pinned_clean_snapshot_and_gates_publication(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    (origin / "owner-note").write_text("keep")
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt", "--require-verification")
    aid, base = assignment["assignment"], assignment["base"]
    assert assignment["version"] == 2 and assignment["require_verification"]
    assert command("list")[0]["assignment"] == aid
    worktrees = Worktrees(journal, origin)
    binding = worktrees.bind_worker(aid)
    (path / "left.txt").write_text("verified candidate\n")
    submission = worktrees.seal_task_submission(binding)
    head = write_commit(path, "left.txt", "verified candidate\n")
    missing = call(*approval_args(aid, base, head), "--check", "operator said yes")
    assert missing.exit_code != 0 and "passing verification" in missing.output

    # Check the exact argv and immutable bytes and create a disposable test artifact.
    candidate = "verified candidate\n"
    argv = (sys.executable, "-c", "import os, sys; from pathlib import Path; "
            "assert sys.argv[1] == '$KEEP;literal'; "
            f"assert Path('left.txt').read_text() == {candidate!r}; "
            "assert not Path('owner-note').exists(); "
            "Path('test-cache').write_text('disposable'); "
            "print('verifier marker'); print('x' * 20_000); "
            "raise SystemExit(int(os.getenv('WAIRU_CHECK_FAIL', '0')))", "$KEEP;literal")
    passed = command(*verification_args(aid, base, head, *argv))
    assert passed["state"] == "passed" and passed["returncode"] == 0
    with worktrees.task_verification(submission) as evidence:
        assert evidence["state"] == "passed"
        assert evidence["checks"] == [{"run": passed["run"], "state": "passed", "seq": passed["seq"]}]
    assert passed["argv"] == list(argv)
    assert passed["stdout"].startswith("verifier marker") and "chars omitted" in passed["stdout"]
    assert command("verification", aid, passed["run"]) == passed
    assert "stdout" not in command("show", aid)["verifications"][0]
    assert not (path / "test-cache").exists() and not (origin / "test-cache").exists()
    assert (origin / "owner-note").read_text() == "keep"
    assert git(path, "rev-parse", "HEAD") == head
    assert git(path, "status", "--porcelain") == ""
    first = command(*approval_args(aid, base, head, passed["seq"]))

    monkeypatch.setenv("WAIRU_CHECK_FAIL", "7")
    failed = call(*verification_args(aid, base, head, *argv))
    assert failed.exit_code == 1
    failure = json.loads(failed.output)
    assert failure["returncode"] == 7
    with worktrees.task_verification(submission) as evidence:
        assert evidence["state"] == "failed" and evidence["checks"][0]["seq"] == failure["seq"]
    stale = call("prepare", aid, "--review", first["seq"])
    assert stale.exit_code != 0 and "Verification is stale" in stale.output
    assert not git(origin, "branch", "--list", "wairu/reviewed/*")
    rejected_verdict = command(
        "review", aid, "--base", base, "--head", head, "--reviewer", "release reviewer",
        "--decision", "changes-requested", "--verification", failure["seq"],
    )
    assert rejected_verdict["verifications"] == [failure["seq"]]

    monkeypatch.delenv("WAIRU_CHECK_FAIL")
    replacement = command(*verification_args(aid, base, head, *argv))
    rejected = call(*approval_args(aid, base, head, passed["seq"]))
    assert rejected.exit_code != 0 and "Verification is stale" in rejected.output
    renewed = command(*approval_args(aid, base, head, replacement["seq"]))
    prepared = command("prepare", aid, "--review", renewed["seq"])
    assert prepared["verifications"] == [replacement["seq"]]
    assert git(origin, "rev-parse", prepared["branch"]) == head

    new_head = write_commit(path, "left.txt", "new change\n")
    rejected = call(*approval_args(aid, base, new_head, replacement["seq"]))
    assert rejected.exit_code != 0 and "Verification is stale" in rejected.output


@pytest.mark.parametrize("scenario", ["timed_out", "snapshot_changed", "unavailable"])
def test_unqualified_verifier_outcomes_remain_inspectable(workspace, tmp_path, scenario):
    path = tmp_path / "checkout"
    assignment = command("create", path, "--target", "main", "--require-verification")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "new file contents\n")
    argv = {
        "timed_out": (sys.executable, "-c", "import time; time.sleep(45)"),
        "snapshot_changed": (sys.executable, "-c", "from pathlib import Path; Path('left.txt').write_text('not tested')"),
        "unavailable": (str(tmp_path / "missing-executable"),),
    }[scenario]
    result = call(*verification_args(aid, base, head, *argv, options=("--timeout", "1")))
    assert result.exit_code == 1
    receipt = json.loads(result.output)
    assert receipt["state"] == scenario
    assert command("verification", aid, receipt["run"]) == receipt
    assert call(*approval_args(aid, base, head, receipt["seq"])).exit_code != 0
    assert (path / "left.txt").read_text() == "new file contents\n"


def test_profile_retains_launcher_failure_and_rechecks_the_same_candidate(workspace, tmp_path):
    from wairu.sessions.swarm_draft_checks import _feedback, _run_draft_verifier

    ready = tmp_path / "verifier-ready"
    argv = [sys.executable, "-B", "-c",
            f"from pathlib import Path; raise SystemExit(0 if Path({str(ready)!r}).exists() else 125)"]
    profile = tmp_path / "checks.toml"
    profile.write_text('version = 1\n[[checks]]\nname = "acceptance"\n'
                       f'argv = {json.dumps(argv)}\ntimeout_seconds = 10\nunavailable_exit_codes = [125]\n')
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt",
                         "--require-verification", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "new file contents\n")
    verify = ("verify-profile", aid, "--base", base, "--head", head)
    result = call(*verify)
    assert result.exit_code == 1, result.output
    unavailable = json.loads(result.output)
    [check] = unavailable["checks"]
    receipt = command("verification", aid, check["run"])
    assert unavailable["state"] == check["state"] == receipt["state"] == "unavailable"
    assert receipt["returncode"] == 125 and receipt["unavailable_exit_codes"] == [125]
    assert call(*approval_args(aid, base, head, check["seq"])).exit_code != 0
    origin, journal = workspace
    manager = Worktrees(journal, origin)
    pinned = assignment["verification_profile"]["checks"][0]
    draft = _run_draft_verifier(manager, head, pinned, {})
    feedback = _feedback({"check": "acceptance"}, check["run"], head, draft)
    assert (feedback["state"], feedback["exit_code"]) == ("unavailable", 125)
    assert "The configured launcher could not run this check" in feedback["guidance"]
    assert "source_excerpts" not in feedback
    ordinary_check = {key: value for key, value in pinned.items() if key != "unavailable_exit_codes"}
    assert _run_draft_verifier(manager, head, ordinary_check, {})["state"] == "failed"

    ready.touch()
    assert json.loads(call(*verify).output) == unavailable
    rechecked = command(*verify, "--round-id", "c" * 32)
    [passing] = rechecked["checks"]
    assert rechecked["state"] == passing["state"] == "passed"
    assert rechecked["head"] == unavailable["head"] == head
    assert command(*approval_args(aid, base, head, passing["seq"]))["verifications"] == [passing["seq"]]


@pytest.mark.parametrize("test_summaries", [True, False])
@pytest.mark.parametrize("runner", ["pytest", "unittest"])
def test_verifier_profile_handles_masked_test_failure(workspace, tmp_path, test_summaries, runner):
    origin, _ = workspace
    if runner == "pytest":
        source = "def test_candidate():\n    assert False\n"
        run_args = ["-q", "-p", "no:cacheprovider", "test_candidate.py"]
        channel = "stdout"
    else:
        source = (
            "import unittest\n"
            "class CandidateTests(unittest.TestCase):\n"
            "    def test_candidate(self):\n"
            "        self.assertEqual(1, 2)\n"
        )
        run_args = ["test_candidate"]
        channel = "stderr"
    write_commit(origin, "test_candidate.py", source)
    # The wrapper exits zero while preserving the test runner's real output.
    native = [sys.executable, "-B", "-m", runner, *run_args]
    argv = [sys.executable, "-B", "-c", f"import subprocess; assert subprocess.run({native!r}).returncode == 1"]
    profile = tmp_path / "checks.toml"
    profile.write_text(f'version=1\n[[checks]]\nname="tests"\nargv={json.dumps(argv)}\ntimeout_seconds=30\n'
                       + ("" if test_summaries else "test_summaries=false\n"))
    checkout = tmp_path / "candidate"
    assignment = command("create", checkout, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(checkout, "left.txt", "changed\n")
    args = ("verify-profile", aid, "--base", base, "--head", head)
    result = call(*args)
    assert result.exit_code == int(test_summaries), result.output
    round_ = json.loads(result.output)
    [check] = round_["checks"]
    receipt = command("verification", aid, check["run"])
    assert receipt["returncode"] == 0 and "test_candidate" in receipt[channel]
    assert check["state"] == receipt["state"] == ("inconsistent" if test_summaries else "passed")
    if test_summaries:
        assert round_["state"] == "failed" and check["test_summary_conflicts"] == [runner]
        assert verifier_output(receipt)["test_summary_conflicts"] == [runner]
    else:
        assert round_["state"] == "passed" and "test_summary_conflicts" not in receipt
    assert json.loads(call(*args).output) == round_
    assert (call(*approval_args(aid, base, head, check["seq"])).exit_code != 0) == test_summaries


@pytest.mark.parametrize(("mode", "check_state", "shell_exit"), [
    ("default", "unconfirmed", 0), ("pipefail", "failed", 1), ("exit-only", "passed", 0),
])
def test_committed_worktree_check_preserves_the_package_script_pipeline_verdict(
    workspace, tmp_path, monkeypatch, mode, check_state, shell_exit,
):
    from shutil import which

    bash = which("bash")
    if os.name != "posix" or not bash or not all(which(binary) for binary in ("npm", "node", "tee", "tail")):
        pytest.skip("requires Bash and the local npm toolchain")
    monkeypatch.setenv("HOME", str(tmp_path))
    origin, _ = workspace
    ledger = tmp_path / "invocations"
    write_commit(origin, "package.json", json.dumps({"scripts": {"test": "node --test --test-reporter=tap quote.test.cjs"}}))
    write_commit(origin, "quote.test.cjs", (
        'const test = require("node:test");\n'
        'const assert = require("node:assert/strict");\n'
        'test("checks total", () => {\n'
        f'  require("node:fs").appendFileSync({json.dumps(str(ledger))}, "verified\\n");\n'
        '  assert.equal(3 * 7, 22);\n'
        '});\n'
    ))
    native = subprocess.run(["npm", "test", "--silent"], cwd=origin, capture_output=True, text=True, timeout=20)
    assert native.returncode == 1 and "# fail 1" in native.stdout
    argv = [bash, "--noprofile", "--norc"]
    if mode == "pipefail":
        argv.extend(["-o", "pipefail"])
    argv.extend(["-c", "npm test --silent 2>&1 | tee verifier.log | tail -n 1"])
    profile = tmp_path / "checks.toml"
    profile.write_text(f'version=1\n[[checks]]\nname="tests"\nargv={json.dumps(argv)}\ntimeout_seconds=30\n'
                       + ("test_summaries=false\n" if mode == "exit-only" else ""))
    checkout = tmp_path / "candidate"
    assignment = command("create", checkout, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(checkout, "left.txt", "changed\n")
    args = ("verify-profile", aid, "--base", base, "--head", head)
    result = call(*args)
    round_ = json.loads(result.output)
    [check] = round_["checks"]
    receipt = command("verification", aid, check["run"])
    assert (receipt["returncode"], receipt["state"], check["state"]) == (shell_exit, check_state, check_state), receipt
    assert "# duration_ms" in receipt["stdout"] and "# fail 1" not in receipt["stdout"]
    if mode == "default":
        assert check["test_pipeline_runner"] == receipt["test_pipeline_runner"] == "package_test"
        assert round_["state"] == "unconfirmed"
    else:
        assert "test_pipeline_runner" not in receipt
    assert result.exit_code == (0 if check_state == "passed" else 1)
    assert (call(*approval_args(aid, base, head, check["seq"])).exit_code == 0) is (check_state == "passed")
    assert json.loads(call(*args).output) == round_ and ledger.read_text().splitlines() == ["verified", "verified"]


@pytest.mark.parametrize("test_summaries", [True, False], ids=("observed", "exit-only"))
def test_verifier_uses_the_native_output_tail_when_the_summary_is_outside_the_preview(
    workspace, tmp_path, test_summaries,
):
    origin, _ = workspace
    write_commit(origin, "check.py", """\
print("Preparing verifier output: " + "x" * 5000)
print("0% tests passed, 160 tests failed out of 160")
print("Total Test time (real) =   0.08 sec")
print("The following tests FAILED:")
for index in range(160):
    print(f" {index + 1} - test_{index}_" + "description_" * 9 + " (Failed)")
print("Errors while running CTest")
""")
    argv = [sys.executable, "-B", "check.py"]
    profile = tmp_path / "checks.toml"
    profile.write_text(f'version=1\n[[checks]]\nname="tests"\nargv={json.dumps(argv)}\ntimeout_seconds=30\n'
                       + ("" if test_summaries else "test_summaries=false\n"))
    checkout = tmp_path / "candidate"
    assignment = command("create", checkout, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(checkout, "left.txt", "changed\n")
    args = ("verify-profile", aid, "--base", base, "--head", head)
    result = call(*args)
    assert result.exit_code == int(test_summaries), result.output
    round_ = json.loads(result.output)
    [check] = round_["checks"]
    receipt = command("verification", aid, check["run"])
    assert receipt["returncode"] == 0
    assert "160 tests failed out of 160" not in receipt["stdout"]
    assert "Errors while running CTest" in receipt["stdout"]
    if test_summaries:
        assert round_["state"] == "failed" and receipt["state"] == "inconsistent"
        assert check["test_summary_conflicts"] == ["ctest"]
        assert receipt["captured_test_counts"] == {"ctest": {"stdout": {"total": 160, "passed": 0, "failed": 160}}}
    else:
        assert round_["state"] == "passed" and receipt["state"] == "passed"
        assert "captured_test_counts" not in receipt
    assert json.loads(call(*args).output) == round_
    assert (call(*approval_args(aid, base, head, check["seq"])).exit_code != 0) == test_summaries


def test_profile_counter_report_preserves_only_admitted_results(workspace, tmp_path, monkeypatch):
    inherited = tmp_path / "inherited.json"
    monkeypatch.setenv("WAIRU_VERIFIER_REPORT", str(inherited))
    prelude = "import os; from pathlib import Path; p = Path(os.environ['WAIRU_VERIFIER_REPORT']); "
    report = '{"version": 1, "counters": {"tests_passed": 2}}'
    duplicate = '{"version": 1, "counters": {"tests_passed": 2, "tests_passed": 3}}'
    checks = [
        ("legacy", "import os; assert 'WAIRU_VERIFIER_REPORT' not in os.environ", False),
        ("missing", prelude + "assert not p.exists()", True),
        ("duplicate", prelude + f"p.write_text({duplicate!r})", True),
        ("symlink", prelude + "p.symlink_to('untrusted.json')", True),
        ("failed", prelude + f"p.write_text({report!r}); print('private execution output'); raise SystemExit(3)", True),
    ]
    profile = tmp_path / "checks.toml"
    profile.write_text("version = 1\n" + "".join(
        f"\n[[checks]]\nname = {json.dumps(name)}\nargv = {json.dumps([sys.executable, '-c', script])}\ntimeout_seconds = 10\n"
        + ('report = "counters-v1"\n' if structured else "") for name, script, structured in checks
    ) + 'review_purpose = "Exercise the importer contract. token=fixture-value"\n')
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    head = write_commit(path, "left.txt", "candidate\n")
    result = call("verify-profile", assignment["assignment"], "--base", assignment["base"], "--head", head)
    assert result.exit_code == 1
    legacy, missing, duplicate, symlink, failed = json.loads(result.output)["checks"]
    assert legacy["state"] == "passed" and "counters" not in legacy and "report_error" not in legacy
    assert (missing["state"], missing["report_error"]) == ("unavailable", "missing")
    for invalid in (duplicate, symlink):
        assert (invalid["state"], invalid["report_error"]) == ("unavailable", "invalid")
    assert failed["state"] == "failed" and failed["counters"] == {"tests_passed": 2}
    assert not inherited.exists()
    origin, journal = workspace
    packet = Worktrees(journal, origin).council_packet(assignment["assignment"], assignment["base"], head, [])
    received = {check["check"]: check for check in packet["verifications"]}
    assert "review_purpose" not in received["legacy"] and "report_error" not in received["missing"]
    assert received["failed"]["state"] == "failed" and received["failed"]["returncode"] == 3
    assert received["failed"]["review_purpose"] == "Exercise the importer contract. token=[REDACTED]"
    assert received["failed"]["counters"] == {"tests_passed": 2}
    packed = json.dumps(packet)
    assert "private execution output" not in packed and "fixture-value" not in packed


def kill_before_verifier_receipt(origin, journal, args):
    cut = """
import os
import signal
from pathlib import Path
from wairu.cli.commands import worktree
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal
from wairu.sessions.worktrees import Worktrees
worktree.default_journal = lambda: SessionJournal(Path(os.environ["WAIRU_TEST_JOURNAL"]))
append = Worktrees._append
def terminate_before_receipt(self, manifest, tail, command, kind, body):
    if kind == "worktree.verification_finished":
        os.kill(os.getpid(), signal.SIGKILL)
    return append(self, manifest, tail, command, kind, body)
Worktrees._append = terminate_before_receipt
main()
"""
    import wairu

    env = {**os.environ, "WAIRU_TEST_JOURNAL": str(journal.path.parent),
           "PYTHONPATH": str(Path(wairu.__file__).resolve().parents[1])}
    interrupted = subprocess.run(
        [sys.executable, "-c", cut, "worktree", *args], cwd=origin, env=env, capture_output=True, timeout=20,
    )
    assert interrupted.returncode == -signal.SIGKILL, interrupted.stderr.decode()


@pytest.mark.skipif(os.name != "posix", reason="exercises a real SIGKILL cut")
def test_interrupted_verifier_keeps_its_identity_and_never_runs_twice(workspace, tmp_path):
    origin, journal = workspace
    path = tmp_path / "checkout"
    assignment = command("create", path, "--target", "main", "--require-verification")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "new candidate\n")
    counter = tmp_path / "invocations"
    run = "a" * 32
    argv = (sys.executable, "-c", "import sys; from pathlib import Path; "
            "with_log = Path(sys.argv[1]); "
            "with_log.write_text((with_log.read_text() if with_log.exists() else '') + 'ran' + chr(10))",
            str(counter))
    args = verification_args(aid, base, head, *argv, options=("--run-id", run))
    kill_before_verifier_receipt(origin, journal, args)
    unapplied = command("verification", aid, run)
    assert unapplied["state"] == "unconfirmed" and "seq" not in unapplied
    reopened = call(*args)
    assert reopened.exit_code == 1 and json.loads(reopened.output) == unapplied
    assert counter.read_text() == "ran\n"
    assert call(*approval_args(aid, base, head, unapplied["admitted_seq"])).exit_code != 0
    recorded = command(*verification_args(aid, base, head, *argv))
    assert recorded["state"] == "passed" and counter.read_text() == "ran\nran\n"
    assert command(*approval_args(aid, base, head, recorded["seq"]))["verifications"] == [recorded["seq"]]


def two_check_profile(tmp_path):
    counter = tmp_path / "check-order"
    path = tmp_path / "checks.toml"
    entries = []
    for name in ("first", "second"):
        argv = [sys.executable, "-c",
                "import os, sys; assert open('left.txt').read() == 'candidate\\n'; "
                "with_log = open(sys.argv[1], 'a'); with_log.write(sys.argv[2] + chr(10)); "
                "raise SystemExit(int(os.getenv('WAIRU_FAIL_SECOND', '0')) if sys.argv[2] == 'second' else 0)",
                str(counter), name]
        entries.append(f"[[checks]]\nname = {json.dumps(name)}\nargv = {json.dumps(argv)}\ntimeout_seconds = 5")
    path.write_text("version = 1\n" + "\n".join(entries))
    return path, counter


@pytest.mark.parametrize(("head_bytes", "diagnostic_bytes"), [(None, None), (0, None), (381, None), (381, 6144)])
def test_profile_verifier_preserves_bounded_diagnostics(workspace, tmp_path, head_bytes, diagnostic_bytes):
    origin, journal = workspace
    marker = "NameError: missing declaration"
    later_failure = "AssertionError: second verifier finding"
    summary = "1 failed, 11 passed\n"
    secret = "sk-fixture-verifier-secret-12345678"
    counter = tmp_path / "executions"
    code = (
        "import sys\nwith open(sys.argv[1], 'a') as log:\n    log.write('x')\n"
        f"print({marker!r}); print('é' * 20000); print({later_failure!r}); print('z' * 2800); print({summary.strip()!r}); "
        f"print('α' * 20000, file=sys.stderr); print({f'Bearer {secret}'!r}, file=sys.stderr); "
        "raise SystemExit(9)"
    )
    profile = tmp_path / "diagnostics.toml"
    profile.write_text(
        "version = 1\n[[checks]]\nname = 'boundary'\ntimeout_seconds = 10\n"
        f"argv = {json.dumps([sys.executable, '-B', '-c', code, str(counter)])}\n"
        + (f"diagnostic_head_bytes = {head_bytes}\n" if head_bytes is not None else "")
        + (f"diagnostic_bytes = {diagnostic_bytes}\n" if diagnostic_bytes is not None else ""),
    )
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    profile.unlink()
    head = write_commit(path, "left.txt", "candidate\n")
    manager = Worktrees(journal, origin)
    round_ = manager.verify_profile(aid, base, head)
    assert manager.verify_profile(aid, base, head) == round_
    assert counter.read_bytes() == b"x"
    [check] = round_["checks"]
    run = command("verification", aid, check["run"])
    preview = verifier_output(run)
    assert preview["state"] == "failed" and preview["exit_code"] == 9
    assert run.get("diagnostic_head_bytes") == head_bytes
    assert run.get("diagnostic_bytes") == diagnostic_bytes
    assert run["stdout"].startswith(marker) and run["stdout"].endswith(summary)
    assert (marker in preview["stdout"]) is (head_bytes != 0)
    assert preview["stdout"].endswith(summary)
    assert (later_failure in preview["stdout"]) is (diagnostic_bytes is not None)
    if head_bytes:
        opening, _, _ = preview["stdout"].partition("\n... (middle omitted) ...\n")
        assert head_bytes - 1 <= len(opening.encode()) <= head_bytes
    assert "Bearer [REDACTED]" in preview["stderr"] and secret not in preview["stderr"]
    for stream in ("stdout", "stderr"):
        limit = diagnostic_bytes or 2048
        assert limit - 2 <= len(preview[stream].encode()) <= limit
        assert preview[f"{stream}_truncated"] is True
    earlier_run = {key: value for key, value in run.items() if key not in {"diagnostic_preview", "diagnostic_bytes"}}
    earlier = verifier_output(earlier_run)
    assert marker not in earlier["stdout"] and earlier["stdout"].endswith(summary)
    if head_bytes == 0:
        assert preview == earlier


@pytest.mark.parametrize(("setting", "error"), [
    ("diagnostic_bytes = 127", "diagnostic_bytes"),
    ("diagnostic_bytes = 8193", "diagnostic_bytes"),
    ("diagnostic_bytes = true", "diagnostic_bytes"),
    ("diagnostic_bytes = 128\ndiagnostic_head_bytes = 128", "diagnostic_head_bytes"),
])
def test_worktree_create_rejects_invalid_verifier_diagnostic_capacity(workspace, tmp_path, setting, error):
    profile = tmp_path / "checks.toml"
    profile.write_text(
        "version = 1\n[[checks]]\nname = 'boundary'\ntimeout_seconds = 10\n"
        f"argv = {json.dumps([sys.executable, '-B', '-c', 'pass'])}\n{setting}\n",
    )
    destination = tmp_path / "writer"
    result = call("create", destination, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    assert result.exit_code == 2 and error in result.output
    assert not destination.exists()


def test_verifier_checkout_recovers_from_git_alternate_depth(workspace, tmp_path, monkeypatch):
    origin, _ = workspace
    source = origin
    for depth in range(6):
        child = tmp_path / f"shared-{depth}"
        git(tmp_path, "clone", "--quiet", "--shared", str(source), str(child))
        source = child
    for key in ("user.name", "user.email"):
        git(source, "config", key, git(origin, "config", key))
    monkeypatch.chdir(source)
    destination = tmp_path / "writer"
    assignment = command("create", destination, "--target", "main", "--owns", "left.txt")
    base = assignment["base"]
    head = write_commit(destination, "left.txt", "candidate\n")
    script = (
        "import subprocess; from pathlib import Path; "
        "assert Path('left.txt').read_text() == 'candidate\\n'; "
        "assert not Path('.git/objects/info/alternates').exists(); "
        f"assert subprocess.check_output(['git', 'rev-parse', 'HEAD^']).decode().strip() == {base!r}"
    )
    result = command(*verification_args(assignment["assignment"], base, head, sys.executable, "-B", "-c", script))
    assert result["state"] == "passed", result
    assert git(source, "rev-parse", "HEAD") == base
    assert git(destination, "rev-parse", "HEAD") == head
    assert git(source, "status", "--porcelain") == git(destination, "status", "--porcelain") == ""


def test_frozen_verifier_profile_requires_one_complete_latest_round(workspace, tmp_path, monkeypatch):
    from wairu.repl.worktree_commands import worktree_report

    origin, journal = workspace
    monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: journal)
    profile, counter = two_check_profile(tmp_path)
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--owns", "left.txt", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    assert assignment["version"] == 3 and assignment["require_verification"]
    profile.unlink()
    head = write_commit(path, "left.txt", "candidate\n")
    args = ("verify-profile", aid, "--base", base, "--head", head)
    manual = call(*verification_args(aid, base, head, sys.executable, "-c", "raise SystemExit(0)"))
    assert manual.exit_code != 0 and "Use verify-profile" in manual.output
    assert call(*approval_args(aid, base, head)).exit_code != 0
    report = worktree_report(f"verify-profile {aid} {base} {head}")
    assert "first · passed · #" in report and "second · passed · #" in report
    first = command(*args)
    assert command(*args) == first
    assert counter.read_text().splitlines() == ["first", "second"]
    assert [check["name"] for check in first["checks"]] == ["first", "second"]
    seqs = [check["seq"] for check in first["checks"]]
    assert call(*approval_args(aid, base, head, seqs[0])).exit_code != 0
    reviewed = command(*approval_args(aid, base, head))
    assert reviewed["verifications"] == seqs
    assert reviewed["verification_round"] == first["round"]
    assert reviewed["profile_sha256"] == assignment["verification_profile"]["sha256"]

    monkeypatch.setenv("WAIRU_FAIL_SECOND", "9")
    admitted = threading.Event()
    release = threading.Event()
    worktrees = Worktrees(journal, origin)
    execute = worktrees._execute_verifier

    def pause_first(check_head, argv, timeout):
        if argv[-1] == "first":
            admitted.set()
            assert release.wait(timeout=10)
        return execute(check_head, argv, timeout)

    monkeypatch.setattr(worktrees, "_execute_verifier", pause_first)
    with ThreadPoolExecutor(max_workers=1) as executor:
        active = executor.submit(worktrees.verify_profile, aid, base, head, "b" * 32)
        try:
            assert admitted.wait(timeout=10)
            assert call("prepare", aid, "--review", reviewed["seq"]).exit_code != 0
            busy = call(*args, "--round-id", "d" * 32)
            assert busy.exit_code != 0 and "Another coordinator owns" in busy.output
        finally:
            release.set()
        failed_round = active.result(timeout=15)
    assert failed_round["state"] == "failed"
    assert [check["state"] for check in failed_round["checks"]] == ["passed", "failed"]
    assert call("prepare", aid, "--review", reviewed["seq"]).exit_code != 0
    assert not git(origin, "branch", "--list", "wairu/reviewed/*")
    superseded = call(*args)
    assert superseded.exit_code == 1 and json.loads(superseded.output)["state"] == "superseded"
    assert counter.read_text().splitlines() == ["first", "second"] * 2

    monkeypatch.delenv("WAIRU_FAIL_SECOND")
    final = command(*args, "--round-id", "c" * 32)
    history = command("show", aid)["verification_rounds"]
    assert [row["state"] for row in history] == ["superseded", "superseded", "passed"]
    assert history[-1] == final
    renewed = command(*approval_args(aid, base, head))
    prepared = command("prepare", aid, "--review", renewed["seq"])
    assert prepared["verification_round"] == final["round"]
    assert git(origin, "rev-parse", prepared["branch"]) == head
    outside = write_commit(path, "right.txt", "changed outside\n")
    rejected = call("verify-profile", aid, "--base", base, "--head", outside)
    assert rejected.exit_code != 0 and "Path outside the assignment" in rejected.output
    assert counter.read_text().splitlines() == ["first", "second"] * 3


@pytest.mark.skipif(os.name != "posix", reason="exercises a real SIGKILL cut")
def test_frozen_verifier_round_resumes_without_repeating_unknown_check(workspace, tmp_path):
    origin, journal = workspace
    profile, counter = two_check_profile(tmp_path)
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--verifier-profile", profile)
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "candidate\n")
    args = ("verify-profile", aid, "--base", base, "--head", head)
    kill_before_verifier_receipt(origin, journal, args)
    [interrupted] = command("show", aid)["verification_rounds"]
    assert [check["state"] for check in interrupted["checks"]] == ["unconfirmed", "pending"]
    resumed = call(*args)
    assert resumed.exit_code == 1
    resumed_round = json.loads(resumed.output)
    assert resumed_round["round"] == interrupted["round"]
    assert [check["state"] for check in resumed_round["checks"]] == ["unconfirmed", "passed"]
    assert call(*args).output == resumed.output
    assert counter.read_text().splitlines() == ["first", "second"]
    assert call(*approval_args(aid, base, head)).exit_code != 0
    new_round = command(*args, "--round-id", "a" * 32)
    assert new_round["state"] == "passed"
    assert counter.read_text().splitlines() == ["first", "second"] * 2


def test_newer_verifier_admission_wins_even_if_an_older_pass_finishes_last(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    path = tmp_path / "checkout"
    assignment = command("create", path, "--target", "main", "--require-verification")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "candidate change\n")
    original = Worktrees(journal, origin)
    newer = Worktrees(journal, origin)
    running, release = threading.Event(), threading.Event()

    def held(*_):
        running.set()
        if not release.wait(8):
            raise TimeoutError("The later verifier did not finish while the first was running")
        return {"state": "passed", "returncode": 0, "stdout": "", "stderr": "", "timed_out": False}

    monkeypatch.setattr(original, "_execute_verifier", held)
    argv = [sys.executable, "-c", "raise SystemExit(1)"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(original.verify, aid, base, head, argv, 10)
        try:
            assert running.wait(5)
            latest = newer.verify(aid, base, head, argv, 10)
        finally:
            release.set()
        previous = future.result(timeout=10)
    assert latest["state"] == "failed" and previous["state"] == "passed"
    assert previous["admitted_seq"] < latest["admitted_seq"] < latest["seq"] < previous["seq"]
    denied = call(*approval_args(aid, base, head, previous["seq"]))
    assert denied.exit_code != 0 and "Verification is stale" in denied.output


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (b"binary\0content\n", "requires a textual diff"),
        ((b"Large line for review evidence\n" * 3000), "exceeds 48 KiB"),
    ],
)
def test_worktree_council_rejects_a_diff_it_cannot_deliver_in_full(workspace, tmp_path, content, error):
    origin, journal = workspace
    path = tmp_path / "checkout"
    assignment = command("create", path, "--target", "main")
    (path / "left.txt").write_bytes(content)
    git(path, "add", "left.txt")
    git(path, "commit", "-qm", "unsupported review diff")
    head = git(path, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match=error):
        Worktrees(journal, origin).council_packet(assignment["assignment"], assignment["base"], head, [])
    prefix = f"refs/wairu/worktrees/{assignment['assignment']}/advice"
    assert not git(origin, "for-each-ref", prefix)


def test_worktree_council_pins_configured_limits_and_delivers_the_full_patch(workspace, tmp_path):
    origin, journal = workspace
    profile = tmp_path / "review.toml"
    profile.write_text("[wairu.worktree_review]\nmax_diff_bytes = 1024\nmax_packet_bytes = 131072\n")
    path = tmp_path / "large-review"
    created = CliRunner().invoke(app, [
        "--config", str(profile), "worktree", "create", str(path), "--target", "main",
        "--review-diff-bytes", "98304",
    ])
    assert created.exit_code == 0, created.output
    assignment = json.loads(created.output)
    assert assignment["review_limits"] == {"max_diff_bytes": 98_304, "max_packet_bytes": 131_072}
    content = "Requested text for the complete patch.\n" * 1800 + "Last changed line\n"
    head = write_commit(path, "left.txt", content)
    profile.write_text("[wairu.worktree_review]\nmax_diff_bytes = 2048\n")

    manager = Worktrees(journal, origin)
    packet = manager.council_packet(assignment["assignment"], assignment["base"], head, [])
    assert packet["review_limits"] == assignment["review_limits"]
    assert 48 * 1024 < len(packet["diff"].encode()) < assignment["review_limits"]["max_diff_bytes"]
    assert packet["diff"].endswith("+Last changed line\n")
    assert manager.council_packet(assignment["assignment"], assignment["base"], head, []) == packet


@pytest.mark.parametrize("limit", ["--review-diff-bytes", "--review-packet-bytes"])
def test_worktree_council_keeps_complete_patch_when_extended_context_does_not_fit(workspace, tmp_path, limit):
    origin, journal = workspace
    preserved = "unchanged " + "x" * 180 + "\n"
    contents = preserved * 12 + "A\nB\nC\nbase\n"
    base = write_commit(origin, "left.txt", contents)
    config = tmp_path / "worktree.toml"
    config.write_text("[wairu.worktree_review]\ncontext_lines = 5\n")
    candidate = tmp_path / "candidate"
    result = CliRunner().invoke(app, ["--config", str(config), "worktree", "create", str(candidate), "--target",
                                     "main", "--review-context-lines", "9", limit, "1024"])
    assert result.exit_code == 0, result.output
    assignment = json.loads(result.output)
    assert assignment["review_context_lines"] == 9
    head = write_commit(candidate, "left.txt", contents.replace("base\n", "changed\n"))
    manager = Worktrees(journal, origin)
    packet = manager.council_packet(assignment["assignment"], base, head, [], focus={"reviewer": ["left.txt"]})
    assert "context_lines" not in packet
    assert preserved not in packet["diff"] and packet["diff"].endswith("-base\n+changed\n")
    start, end = packet["focus"]["sections"]["left.txt"]
    assert packet["diff"][start:end] == packet["diff"]


def test_worktree_councils_prepare_independently_and_wait_to_pin(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    manager = Worktrees(journal, origin)
    inputs = []
    for name in ("left", "right"):
        path = tmp_path / name
        assignment = command("create", path, "--target", "main", "--owns", f"{name}.txt")
        head = write_commit(path, f"{name}.txt", f"Review {name}\n")
        inputs.append((assignment["assignment"], assignment["base"], head, []))

    prepared = {item[0]: threading.Event() for item in inputs}
    original = manager._council_evidence

    def observe(manifest, *args):
        packet = original(manifest, *args)
        prepared[manifest["assignment"]].set()
        return packet

    monkeypatch.setattr(manager, "_council_evidence", observe)
    with ThreadPoolExecutor(max_workers=2) as executor:
        with manager.coordinator.claim():
            futures = [executor.submit(manager.council_packet, *item) for item in inputs]
            assert all(event.wait(5) for event in prepared.values())
            assert all(not future.done() for future in futures)
        packets = [future.result(timeout=10) for future in futures]

    for (assignment, base, head, _), packet in zip(inputs, packets, strict=True):
        assert (packet["assignment"], packet["base"], packet["head"]) == (assignment, base, head)
        assert git(origin, "rev-parse", f"refs/wairu/worktrees/{assignment}/advice/{packet['sha256']}") == head


def test_worktree_council_rechecks_verification_after_building_the_packet(workspace, tmp_path, monkeypatch):
    origin, journal = workspace
    path = tmp_path / "candidate"
    assignment = command("create", path, "--target", "main", "--require-verification")
    aid, base = assignment["assignment"], assignment["base"]
    head = write_commit(path, "left.txt", "Candidate\n")
    manager = Worktrees(journal, origin)
    check = [sys.executable, "-B", "-c", "pass"]
    first = manager.verify(aid, base, head, check, 10)
    prepared = threading.Event()
    release = threading.Event()
    original = manager._council_evidence

    def pause(*args):
        packet = original(*args)
        prepared.set()
        assert release.wait(10)
        return packet

    monkeypatch.setattr(manager, "_council_evidence", pause)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(manager.council_packet, aid, base, head, [first["seq"]])
        try:
            assert prepared.wait(5)
            latest = manager.verify(aid, base, head, check, 10)
        finally:
            release.set()
        with pytest.raises(ValueError, match="Verification is stale"):
            pending.result(timeout=10)
    assert not git(origin, "for-each-ref", f"refs/wairu/worktrees/{aid}/advice")
    assert manager.council_packet(aid, base, head, [latest["seq"]])["verifications"][0]["seq"] == latest["seq"]


def test_worktree_council_honors_configured_fail_fast_pin_wait(workspace, tmp_path):
    origin, journal = workspace
    profile = tmp_path / "review.toml"
    profile.write_text("[wairu.worktree_review]\npin_wait_seconds = 0\n")
    path = tmp_path / "candidate"
    created = CliRunner().invoke(app, [
        "--config", str(profile), "worktree", "create", str(path), "--target", "main",
    ])
    assert created.exit_code == 0, created.output
    assignment = json.loads(created.output)
    assert assignment["review_pin_wait_seconds"] == 0
    head = write_commit(path, "left.txt", "Candidate\n")
    args = assignment["assignment"], assignment["base"], head, []
    manager = Worktrees(journal, origin)
    with manager.coordinator.claim():
        preview = manager.council_packet(*args, pin=False)
        with pytest.raises(CoordinatorBusy):
            manager.council_packet(*args)
    assert manager.council_packet(*args) == preview


def test_worktree_council_enforces_pinned_packet_limit_before_creating_advice(workspace, tmp_path):
    origin, journal = workspace
    path = tmp_path / "small-packet"
    assignment = command("create", path, "--target", "main", "--review-packet-bytes", "1024")
    head = write_commit(path, "left.txt", "Patch line\n" * 150)
    manager = Worktrees(journal, origin)
    with pytest.raises(ValueError, match="review packet exceeds 1 KiB"):
        manager.council_packet(assignment["assignment"], assignment["base"], head, [])
    prefix = f"refs/wairu/worktrees/{assignment['assignment']}/advice"
    assert not git(origin, "for-each-ref", prefix)


def test_worktree_council_rejects_hidden_gitlinks(workspace, tmp_path):
    origin, journal = workspace
    path = tmp_path / "checkout"
    assignment = command("create", path, "--target", "main")
    base = assignment["base"]
    git(origin, "config", "diff.ignoreSubmodules", "all")
    git(path, "update-index", "--add", "--cacheinfo", f"160000,{base},module")
    git(path, "-c", "diff.ignoreSubmodules=none", "commit", "-qm", "linked repository")
    (path / "module").mkdir()
    head = git(path, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="submodule changes"):
        Worktrees(journal, origin).council_packet(assignment["assignment"], base, head, [])


def test_worktree_packet_keeps_full_object_ids_and_stable_diff_across_git_display_changes(workspace, tmp_path):
    origin, journal = workspace
    path = tmp_path / "checkout"
    assignment = command("create", path, "--target", "main")
    head = write_commit(path, "left.txt", "candidate change\n")
    repo = Worktrees(journal, origin)
    inputs = (assignment["assignment"], assignment["base"], head, [])
    frozen = repo.council_packet(*inputs)
    blob_ids = next(line.split()[1] for line in frozen["diff"].splitlines() if line.startswith("index "))
    assert all(len(oid) == len(head) for oid in blob_ids.split(".."))
    git(origin, "config", "core.abbrev", "4")
    git(origin, "config", "diff.mnemonicPrefix", "true")
    assert repo.council_packet(*inputs) == frozen
