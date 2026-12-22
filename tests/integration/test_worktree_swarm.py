"""Exercise private writable swarm assignments through the native AVUI parent."""

import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import wairu

PROMPT = "Run two independent fixes using the granted worktrees."
FINAL = "WORKTREE_SWARM_COMPLETE"
HOST = """
import asyncio
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add

async def cut_after_sibling(self):
    while True:
        events = self.worker.journal.replay(self.worker.workspace, "swarm", self.worker.batch)
        if any(e["kind"] == "member.result" and e["body"]["ordinal"] == 1 for e in events):
            os.killpg(os.getpid(), signal.SIGKILL)
        await asyncio.sleep(0.02)

async def add(self, kind, key, **body):
    if (os.getenv("CUT_WRITER_RESULT") and kind == "tool.result"
        and self.worker.member == 2 and body["result"]["tool_name"] == "patch_file"):
        await cut_after_sibling(self)
    await original(self, kind, key, **body)
    if (os.getenv("CUT_WRITER_READ_RESULT") and kind == "tool.result" and self.worker.member == 2
        and body["result"]["call_id"] == os.getenv("CUT_WRITER_READ_RESULT")):
        await cut_after_sibling(self)
    if (kind == "approval.decided" and body["approved"]
        and body["call_id"] == os.getenv("CUT_WORKTREE_APPROVAL")):
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("DRIFT_REVIEWED_FILES") and kind == "approval.decided" and body.get("approved"):
        if body.get("call_id") == "stale":
            for relative in os.environ["DRIFT_REVIEWED_FILES"].split(","):
                file = self.worker.checkout.root / relative
                with file.open("a") as stream:
                    stream.write("Preserve the operator's new line.\\n")
    if (os.getenv("CUT_REQUIRED_EDIT_RETRY") and kind == "turn.opened"
        and body["prompt"].startswith(("Wairu has recorded no successful edit",
                                       "The worktree matches its admitted checkout after the earlier edits."))):
        os.killpg(os.getpid(), signal.SIGKILL)
    if (os.getenv("CUT_REQUIRED_PATH_RETRY") and kind == "turn.opened"
        and body["prompt"].startswith("Continue the task. The host has no settled net edit for")):
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("CUT_CHECKED_SUMMARY") and body.get("checked_draft_summary"):
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("CUT_BUFFERED_LENGTH") and kind == "attempt.settled" and body.get("buffered_finish_reason") == "length":
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("CUT_VERIFIED_LITE_CLOSE") and kind == "turn.closed" and body.get("lite_verified_draft_cutoff"):
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("CUT_CHECKED_WRITER_REPORT") and kind == "turn.closed" and self.worker.member == 2:
        await cut_after_sibling(self)
    if os.getenv("CUT_TOOL_CORRECTION") and (body.get("tool_rejection") or {}).get("repair"):
        os.killpg(os.getpid(), signal.SIGKILL)
    if (os.getenv("CUT_FOCUSED_READ") and kind == "tool.result"
        and (body["result"].get("error_code") == os.getenv("CUT_FOCUSED_READ") or (
            os.getenv("CUT_FOCUSED_READ") == "read_file_ranges"
            and body["result"]["tool_name"] == "read_file_ranges" and body["result"].get("success") is True
        ) or (
            os.getenv("CUT_FOCUSED_READ") == "read_file_lines" and body["result"]["tool_name"] == "read_file_lines"
            and body["result"]["call_id"] == "reopened" and body["result"].get("success") is True
        ))):
        os.killpg(os.getpid(), signal.SIGKILL)
    if ((patch_status := os.getenv("CUT_PATCH_STATUS")) and kind == "tool.result" and body["executed"]
        and body["result"]["tool_name"] == "patch_files"
        and (body["result"].get("result") or {}).get("status") == patch_status):
        os.killpg(os.getpid(), signal.SIGKILL)
    if (os.getenv("CUT_SINGLE_EDIT_RESULT") and kind == "tool.result" and body["executed"]
        and body["result"]["call_id"] == os.getenv("CUT_SINGLE_EDIT_RESULT")
        and (body["result"].get("result") or {}).get("revision")):
        os.killpg(os.getpid(), signal.SIGKILL)
    if (os.getenv("CUT_LOCAL_READ_EFFECT") and kind == "effect.started" and body.get("proof") == {"local_read": True}
        and body["call_id"] == os.getenv("CUT_LOCAL_READ_EFFECT")):
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("CUT_FOCUSED_OPENING") and kind == "turn.opened" and "required_edit_opening_read_rounds" in body:
        os.killpg(os.getpid(), signal.SIGKILL)
    if os.getenv("CUT_FOCUSED_EDIT_REMINDER") and kind == "worker.edit_reminder":
        os.killpg(os.getpid(), signal.SIGKILL)
    if (os.getenv("CUT_FOCUSED_EDIT_REPLY") and kind == "attempt.settled"
        and body.get("text") == "I have read the source and will edit it next."):
        os.killpg(os.getpid(), signal.SIGKILL)

RecordedWorkerTurn.add = add

if os.getenv("DRIFT_BEFORE_TRAILING_READ"):
    from wairu.sessions.tool_dispatch import ToolDispatcher

    recorded_call = ToolDispatcher._recorded_call

    async def drift_before_read(self, receipts, step, call, *args, **kwargs):
        if call["id"] == "read" and receipts.call_key(step, "read") not in receipts.results:
            (receipts.worker.checkout.root / "target.txt").write_bytes(b"operator edit\\n")
        return await recorded_call(self, receipts, step, call, *args, **kwargs)

    ToolDispatcher._recorded_call = drift_before_read

if remaining_writes := os.getenv("CUT_SINGLE_EDIT_WRITE"):
    from wairu.plugins import patch_files

    write = patch_files.write_revision
    remaining_writes = int(remaining_writes)

    def cut_write(*args, **kwargs):
        global remaining_writes
        revision = write(*args, **kwargs)
        remaining_writes -= 1
        if remaining_writes == 0:
            os.killpg(os.getpid(), signal.SIGKILL)
        return revision

    patch_files.write_revision = cut_write

if os.getenv("CUT_SINGLE_EDIT_ADMISSION"):
    from wairu.plugins import patch_files

    enter = patch_files._enter_file_stage

    def cut_admission(stop):
        enter(stop)
        os.killpg(os.getpid(), signal.SIGKILL)

    patch_files._enter_file_stage = cut_admission

if remaining_installs := os.getenv("CUT_NATIVE_PATCH_INSTALL"):
    from wairu.plugins.patch_files import _Target

    install = _Target.install
    remaining_installs = int(remaining_installs)

    def cut_install(self, staged, edit):
        global remaining_installs
        install(self, staged, edit)
        remaining_installs -= 1
        if remaining_installs == 0:
            os.killpg(os.getpid(), signal.SIGKILL)

    _Target.install = cut_install

if os.getenv("CUT_FOREGROUND_FAILED_CHECK"):
    from wairu.sessions.journal import SessionJournal

    append = SessionJournal.append

    def cut_after_failed_check(self, **kwargs):
        receipt = append(self, **kwargs)
        if kwargs["kind"] == "draft_check.settled" and kwargs["body"]["state"] == "failed":
            os.killpg(os.getpid(), signal.SIGKILL)
        return receipt

    SessionJournal.append = cut_after_failed_check

if busy_settlement := os.getenv("BUSY_DRAFT_SETTLEMENT"):
    import sqlite3
    from wairu.sessions.journal import SessionJournal

    append = SessionJournal.append
    failed_once = False

    def transient_settlement_lock(self, **kwargs):
        global failed_once
        if kwargs["kind"] == "draft_check.settled" and not failed_once:
            failed_once = True
            if busy_settlement == "settle-after-commit":
                append(self, **kwargs)
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return append(self, **kwargs)

    SessionJournal.append = transient_settlement_lock

if busy_file_admission := os.getenv("BUSY_FILE_ADMISSION"):
    import sqlite3
    from pathlib import Path
    from wairu.sessions.file_effect import FileEffectAdmission
    from wairu.sessions.journal import JournalConflict, SessionJournal

    append = SessionJournal.append
    check_admission = FileEffectAdmission._check
    file_busy_injected = False

    def fail_file_admission(self, **kwargs):
        global file_busy_injected
        proof = kwargs["body"].get("proof") or {}
        native_file = kwargs["kind"] == "effect.started" and ("path" in proof or "patch_files" in proof)
        if native_file and not file_busy_injected:
            if busy_file_admission != "before":
                append(self, **kwargs)
            file_busy_injected = True
            Path(os.environ["WAIRU_FILE_BUSY_MARKER"]).touch()
            error = sqlite3.OperationalError("fixture SQLite lock at file admission")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return append(self, **kwargs)

    def check_after_busy(self, db):
        check_admission(self, db)
        if busy_file_admission == "authority-changed" and file_busy_injected:
            raise JournalConflict("fixture changed the turn at file admission")

    SessionJournal.append = fail_file_admission
    FileEffectAdmission._check = check_after_busy

if os.getenv("CUT_WORKTREE_MOVE_LINK"):
    from wairu.plugins import patch_files

    link = patch_files.os.link
    def cut_link(source, destination, *args, **kwargs):
        result = link(source, destination, *args, **kwargs)
        if os.path.basename(destination) == "moved.txt":
            os.killpg(os.getpid(), signal.SIGKILL)
        return result
    patch_files.os.link = cut_link

if os.getenv("LEGACY_WORKTREE_CATALOG"):
    from wairu.plugins.builtin.subagents import SubagentsPlugin

    worktree_scope = SubagentsPlugin.worktree_scope
    def edit_only(self, **options):
        entries, catalog = worktree_scope(self, **options)
        return ([entry for entry in entries if entry[0].name != "patch_files"],
                [row for row in catalog if row["schema"]["name"] != "patch_files"])
    SubagentsPlugin.worktree_scope = edit_only

record = JournalWriter.record
async def before_memo(self, command, kind, body, **options):
    if os.getenv("CUT_COUNCIL_MEMO") and kind == "council.closed":
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **options)

JournalWriter.record = before_memo
from wairu.sessions.swarm_receipts import SwarmReceipts

swarm_record = SwarmReceipts.record
async def before_continuation_dispatch(self, command, kind, body, **options):
    result = await swarm_record(self, command, kind, body, **options)
    if os.getenv("CUT_WRITER_CONTINUATION") and kind == "batch.opened" and body.get("continuations"):
        os.killpg(os.getpid(), signal.SIGKILL)
    return result

SwarmReceipts.record = before_continuation_dispatch
if os.getenv("LEGACY_WORKER_PUBLICATION"):
    from wairu.sessions.swarm_streams import WORKER_FILE_PUBLICATION_BY_POLICY

    WORKER_FILE_PUBLICATION_BY_POLICY.update({policy: policy for policy in WORKER_FILE_PUBLICATION_BY_POLICY})
main()
"""


@pytest.mark.parametrize("launch_form", ["manifest", "typed"])
def test_operator_launch_recovers_and_continues_an_isolated_writer(tmp_path, launch_form):
    from benchmarks import replacement as fixture

    coder = "wairu/subagents/roles/worktree-coder"
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            users = [row["content"] for row in messages if row["role"] == "user"]
            names = {tool["function"]["name"] for tool in body.get("tools") or []}
            if any("Review the origin" in user for user in users):
                assert "patch_file" not in names
                assert not any("Delivery requires a successful native edit" in user for user in users)
                if pair := fixture.native_feedback(messages, "outside"):
                    assert "original" not in pair[-1][1]
                    return "Read-only reviewer verified. GOAL_COMPLETE"
                return "outside", "read_file_lines", {"path": str(checkout / "source.txt")}
            assert "patch_file" in names
            instruction = next(message["content"] for message in messages if message["role"] == "system")
            assert "Read the assigned source before editing" in instruction
            assert "Your editable paths are ['source.txt']" in instruction
            assert names <= {"glob", "grep", "read_file_lines", "patch_file", "edit_file", "patch_files"}
            if any("Inspect your saved checkout" in user for user in users):
                if pair := fixture.native_feedback(messages, "follow-read"):
                    assert "writer output" in pair[-1][1]
                    return "Confirmed the original checkout. GOAL_COMPLETE"
                return "follow-read", "read_file_lines", {"path": "source.txt"}
            assert any("Delivery requires a successful native edit" in user for user in users)
            if pair := fixture.native_feedback(messages, "edit"):
                assert "post_image_observed" in pair[-1][1]
                return "Edited the isolated checkout. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "before"):
                return "edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "writer output",
                    "expected_revision": json.loads(pair[-1][1])["revision"],
                }
            return "before", "read_file_lines", {"path": "source.txt"}

    script = Script()
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')

        def command(args, *, cut=False):
            options = {**env, **({"CUT_WRITER_RESULT": "1"} if cut else {})}
            outcome = fixture.invoke(host, ["--config", str(config), *args], options, origin, 45)
            code, expired, stdout, stderr = outcome
            assert not expired and code == (-signal.SIGKILL if cut else 0), (stdout + stderr).decode(errors="replace")
            return None if cut else json.loads(stdout)

        assignment = command(["worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt"])["assignment"]
        manifest = tmp_path / "swarm.json"
        manifest.write_text(json.dumps({
            "description": "Operator review", "prompt_template": "{{item}}",
            "items": ["Review the origin", "Edit your assigned source"],
            "model": f"deepseek:{fixture.MODEL}", "member_worktrees": [None, assignment],
            "member_roles": [None, coder], "member_required_edits": [2],
        }))
        run = ["swarm", "run", "--request-id", uuid.uuid4().hex]
        forms = {"manifest": ["--manifest", str(manifest)],
                 "typed": ["--task", "Review the origin", "--task", "Edit your assigned source",
                           "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"2={assignment}",
                           "--member-role", f"2={coder}", "--require-edit", "2"]}
        settings = config.read_text()
        config.write_text(settings.replace(
            f'allowed_dirs=[{json.dumps(str(tmp_path))}]', f'allowed_dirs=[{json.dumps(str(origin))}]',
        ))
        code, expired, _, stderr = fixture.invoke(
            host, ["--config", str(config), *run, *forms[launch_form]], env, origin, 45,
        )
        assert not expired and code == 2
        assert "Worker 2's managed worktree is outside" in stderr.decode().replace("│", "")
        assert not script.requests
        assert command(["swarm", "list"]) == []
        config.write_text(settings)
        command([*run, *forms[launch_form]], cut=True)
        assert (checkout / "source.txt").read_text() == "writer output\n"
        assert (origin / "source.txt").read_text() == "original\n"
        [batch] = command(["swarm", "list"])
        retry = ["swarm", "resume", batch["id"], "--generation", "1", "--member", "2", "--retry-unknown"]
        roster = command(retry)
        reader, writer = roster["members"]
        assert reader.get("generation", 1) == 1 and writer["generation"] == 2
        assert writer["worktree"]["assignment"] == assignment and writer["state"] == "completed"
        assert writer["required_edit"] is True and "required_edit" not in reader
        assert writer["role"]["id"] == coder and writer["role"]["worktree_assignment"] == assignment
        requests = len(script.requests)
        equivalent = forms["manifest" if launch_form == "typed" else "typed"]
        replay = command([*run, *equivalent])
        assert replay["submission_reused"] and len(script.requests) == requests
        follow = command(["swarm", "follow", writer["agent_id"], "Inspect your saved checkout"])
        [continued] = follow["members"]
        assert continued["agent_id"] == writer["agent_id"] and continued["worktree"]["assignment"] == assignment
        assert continued["state"] == "completed"
        assert continued["role"] == writer["role"]
        assert continued["result"]["worktree_writes"] == 0

    assert not script.failures


@pytest.mark.skipif(os.name != "posix", reason="cuts the publishing process with SIGKILL")
@pytest.mark.parametrize("cut", ["before-admission", "admitted", "index", "published", "legacy-admitted"])
def test_swarm_commit_retains_its_candidate_through_a_process_cut(tmp_path, cut):
    from benchmarks import replacement as fixture

    program = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal
from wairu.sessions import worktree_commits

phase = os.environ["COMMIT_CUT"]
def kill():
    os.kill(os.getpid(), signal.SIGKILL)

append = SessionJournal.append
def cut_admission(self, **kwargs):
    selected = kwargs["kind"] == "swarm.commit_admitted"
    if selected and phase == "before-admission":
        kill()
    receipt = append(self, **kwargs)
    if selected and phase in {"admitted", "legacy-admitted"}:
        kill()
    return receipt

git = worktree_commits._git
def cut_index(checkout, *args, **kwargs):
    result = git(checkout, *args, **kwargs)
    if phase == "index" and "read-tree" in args:
        kill()
    return result

SessionJournal.append = cut_admission
worktree_commits._git = cut_index
if phase == "published":
    worktree_commits.WorkerCommit._record = lambda *args: kill()
main()
"""
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "config", "user.name", "fixture")
    fixture.git(origin, "config", "user.email", "fixture@example.invalid")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "commit", "-qm", "base")
    base = fixture.git(origin, "rev-parse", "HEAD").strip()

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if fixture.native_feedback(messages, "edit"):
                return "Edited the original file. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "read"):
                return "edit", "patch_file", {"path": "source.txt", "old_string": "original",
                                               "new_string": "worker output",
                                               "expected_revision": json.loads(pair[-1][1])["revision"]}
            return "read", "read_file_lines", {"path": "source.txt"}

    script = Writer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        with Path(flags[1]).open("a") as config:
            config.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')
        cli = Path(sys.executable).with_name("wairu")

        def command(*args, status=0):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 50)
            assert not expired and code == status and not script.failures, (output, error, script.failures)
            return json.loads(output) if status == 0 else error.decode()

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt")
        roster = command("swarm", "run", "--task", "Edit the assigned file", "--model", f"deepseek:{fixture.MODEL}",
                         "--worktree", f"1={assignment['assignment']}", "--require-edit", "1")
        [member] = roster["members"]
        assert member["state"] == "completed" and member["result"]["worktree_writes"] == 1
        commit = ("swarm", "commit", roster["batch_id"], "1", "--json")
        preview = command(*commit)
        apply = (*commit, "--apply", preview["sha256"])
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", program, *flags[:2], *apply], {**env, "COMMIT_CUT": cut}, origin, 50,
        )
        assert not expired and code == -signal.SIGKILL, (output, error)
        if cut == "index":
            assert fixture.git(checkout, "diff", "--cached", "--name-only").strip() == "source.txt"
            lock = Path(fixture.git(checkout, "rev-parse", "--path-format=absolute", "--git-path",
                                    preview["branch"] + ".lock").strip())
            deadline = time.monotonic() + 5
            while lock.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not lock.exists()
        database = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"

        def receipts():
            with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as journal:
                return [(kind, json.loads(body)) for kind, body in journal.execute(
                    "SELECT kind,body FROM events WHERE kind LIKE 'swarm.commit_%' ORDER BY seq"
                )]

        if cut == "before-admission":
            assert receipts() == []
            [row] = fixture.git(origin, "for-each-ref", "--format=%(objectname) %(refname)",
                                f"refs/wairu/worktrees/{assignment['assignment']}/commits").splitlines()
            head, pending = row.split()
            assert pending.endswith("-pending") and command(*commit) == preview
            tree = fixture.git(origin, "rev-parse", f"{head}^{{tree}}").strip()
            different = fixture.git(origin, "commit-tree", tree, "-p", base, "-m", "Different message").strip()
            fixture.git(origin, "update-ref", pending, different, head)
            assert "pending worker commit" in command(*apply, status=2).lower()
            assert receipts() == []
            fixture.git(origin, "update-ref", pending, head, different)
        else:
            [(kind, operation)] = receipts()
            assert kind == "swarm.commit_admitted"
            head, pending = operation["head"], operation["ref"] + "-pending"
        assert fixture.git(checkout, "rev-parse", "HEAD").strip() == (head if cut == "published" else base)
        if cut == "legacy-admitted":
            fixture.git(origin, "update-ref", "-d", pending)
        else:
            fixture.git(origin, "gc", "--prune=now")
            assert head == fixture.git(origin, "rev-parse", "--verify", head + "^{commit}").strip()
        committed = command(*apply)
        assert committed["state"] == "committed" and committed["head"] == head
        assert command(*apply) == committed and command(*commit) == committed
        admitted, settled = receipts()
        assert [admitted[0], settled[0]] == ["swarm.commit_admitted", "swarm.commit_settled"]
        assert admitted[1] == settled[1] and admitted[1]["head"] == head
        assert fixture.git(origin, "for-each-ref", "--format=%(refname)", pending) == ""
        assert fixture.git(checkout, "rev-list", "--parents", "-n", "1", "HEAD").split() == [head, base]
        assert fixture.git(checkout, "status", "--porcelain") == ""
        assert (checkout / "source.txt").read_text() == "worker output\n"
        assert (origin / "source.txt").read_text() == "original\n"
        assert len(script.requests) == 3


@pytest.mark.parametrize(
    ("boundary", "guarded"),
    [("closed-interim", False), ("closed-terminal", False), ("closed-terminal", True),
     ("unknown-reply", False), ("closed-reader", False)],
    ids=["between-turns", "before-publication", "guarded-publication", "unconfirmed-request", "reader-publication"],
)
def test_operator_recovers_a_settled_lite_worker_turn(tmp_path, boundary, guarded):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("state=pending\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")
    entry = Path(sys.executable).with_name("wairu")
    reader = boundary == "closed-reader"
    cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def add(self, kind, key, **options):
    boundary = os.environ["LITE_TEST_CUT"]
    if (boundary == "unknown-reply" and self.iteration == 1 and kind == "attempt.settled"
            and options["step"] == 0):
        os.kill(os.getpid(), signal.SIGKILL)
    settled = await original(self, kind, key, **options)
    if kind == "turn.closed" and (
        (boundary in {"closed-interim", "closed-reader"} and self.iteration == 0)
        or (boundary == "closed-terminal" and self.iteration == 1)
    ):
        os.kill(os.getpid(), signal.SIGKILL)
    return settled
RecordedWorkerTurn.add = add
main()
"""

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, wire):
            messages = wire["messages"]
            if (phase := len(self.requests)) == 1:
                return "read-source", "read_file_lines", {"path": "source.txt"}
            _, (_, feedback, failed) = fixture.native_feedback(messages, "read-source")
            assert not failed
            if phase == 2:
                if reader:
                    return "Observed the pending state. GOAL_COMPLETE"
                return "Inspected the source. The edit is still pending."
            if phase == 3:
                revision = json.loads(feedback)["revision"]
                return "edit-source", "patch_file", {
                    "path": "source.txt", "old_string": "state=pending", "new_string": "state=approved",
                    "expected_revision": revision,
                }
            assert phase == 4 and fixture.native_feedback(messages, "edit-source")
            return "Updated the state. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env["LITE_TEST_CUT"] = boundary
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write("\n[wairu.subagents]\nmax_iterations_per_child=2\nrequired_edit_retry_turns=0\n")

        def command(*args, interrupted=False, expected=0):
            launch = (sys.executable, ["-c", cut]) if interrupted else (entry, [])
            code, expired, out, err = fixture.invoke(launch[0], [*launch[1], *flags[:2], *args], env, origin, 55)
            assert not expired and code == (-signal.SIGKILL if interrupted else expected), (
                (out + err).decode(errors="replace"), writer.failures,
            )
            assert not writer.failures, writer.failures
            if interrupted:
                return None
            if expected:
                return (out + err).decode()
            return json.loads(out)

        worktree_args = ()
        if not reader:
            prepared = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt")
            worktree_args = ("--worktree", f"1={prepared['assignment']}", "--require-edit", "1")
        budget = None
        if guarded:
            budget = command("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
        task = "Read the state." if reader else "Update the state in the isolated checkout."
        command("swarm", "run", "--task", task, "--model", f"deepseek:{fixture.MODEL}", *worktree_args,
                *(("--budget", budget) if budget else ()), interrupted=True)
        requests = {"closed-interim": 2, "closed-terminal": 4, "unknown-reply": 3, "closed-reader": 2}[boundary]
        assert len(writer.requests) == requests
        if not reader:
            expected_state = "state=approved\n" if boundary == "closed-terminal" else "state=pending\n"
            assert (checkout / "source.txt").read_text() == expected_state
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(origin), "swarm")
        [recovery] = command("swarm", "recovery", batch["id"])["workers"]
        assert recovery["action"] == "resume"
        resume = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        if boundary == "unknown-reply":
            assert recovery["retry_unknown"] is True
            assert "Ineligible swarm members" in command(*resume, expected=2)
            assert len(writer.requests) == requests and (checkout / "source.txt").read_text() == "state=pending\n"
            return
        assert recovery["retry_unknown"] is False
        assert "Worker turn is settled" in recovery["reason"]
        [worker] = command(*resume)["members"]
        assert worker["state"] == "completed"
        if reader:
            assert worker["result"]["summary"] == "Observed the pending state."
            assert len(writer.requests) == 2
        else:
            assert worker["result"]["worktree_writes"] == 1 and worker["result"]["summary"] == "Updated the state."
            assert len(writer.requests) == 4 and (checkout / "source.txt").read_text() == "state=approved\n"
        if budget:
            ledger = command("budget", "show", budget, "--attempts")
            assert ledger["held"] == 0 and len(ledger["attempts"]) == 4
            assert {row["state"] for row in ledger["attempts"]} == {"settled"}

    assert (origin / "source.txt").read_text() == "state=pending\n"


@pytest.mark.parametrize(("repair", "failure"), [(True, "create"), (False, "create"), (True, "anchor"),
                                                (True, "unchanged"), (True, "scope")],
                         ids=["creation-repaired", "false-creation-claim", "missing-anchor", "unchanged",
                              "missing-owned-prefix"])
def test_worker_gets_actionable_feedback_after_denied_patch(tmp_path, repair, failure):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "existing.txt").write_text("base\n")
    target = {"create": "new.txt", "scope": "prototypes/ledger/intake.py"}.get(failure, "existing.txt")
    owned = "prototypes/ledger" if failure == "scope" else target
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if fixture.native_feedback(messages, "fixed-create"):
                return "Edited the assigned file. GOAL_COMPLETE"
            if failure == "scope":
                patch = {"old_string": "", "new_string": "worker result\n", "expected_revision": "absent"}
                if pair := fixture.native_feedback(messages, "wrong-path"):
                    assert "outside your editable worktree scope" in pair[-1][1]
                    assert owned in pair[-1][1]
                    assert not (checkout / "intake.py").exists()
                    assert not (checkout / owned).exists()
                    return "fixed-create", "patch_file", {**patch, "path": target}
                return "wrong-path", "patch_file", {**patch, "path": "intake.py"}
            if failure == "unchanged":
                if pair := fixture.native_feedback(messages, "unchanged-edit"):
                    assert "identical file bytes" in pair[-1][1]
                    assert (checkout / target).read_bytes() == b"base\n"
                    return "fixed-create", "edit_file", {
                        "path": target, "edits": [{"old": "base\n", "new": "worker result\n"}],
                        "expected_revision": byte_revision(b"base\n"), "atomic": True,
                    }
                return "unchanged-edit", "patch_file", {
                    "path": target, "old_string": "base\n", "new_string": "base\n",
                    "expected_revision": byte_revision(b"base\n"),
                }
            if failure == "anchor":
                if pair := fixture.native_feedback(messages, "fresh-read"):
                    return "fixed-create", "patch_file", {
                        "path": target, "old_string": "base\n", "new_string": "worker result\n",
                        "expected_revision": json.loads(pair[-1][1])["revision"],
                    }
                if pair := fixture.native_feedback(messages, "missing-anchor"):
                    assert "old_string not found" in pair[-1][1]
                    assert "read_file_lines" in pair[-1][1]
                    assert (checkout / target).read_text() == "base\n"
                    return "fresh-read", "read_file_lines", {"path": target}
                return "missing-anchor", "patch_file", {
                    "path": target, "old_string": "missing line\n", "new_string": "worker result\n",
                    "expected_revision": byte_revision(b"base\n"),
                }
            if pair := fixture.native_feedback(messages, "reversed-create"):
                assert 'old_string=""' in pair[-1][1]
                assert 'expected_revision="absent"' in pair[-1][1]
                if not repair:
                    return "Created the assigned file. GOAL_COMPLETE"
                return "fixed-create", "patch_file", {
                    "path": "new.txt", "old_string": "", "new_string": "worker result\n", "expected_revision": "absent",
                }
            return "reversed-create", "patch_file", {
                "path": "new.txt", "old_string": "worker result\n", "new_string": "",
            }

    with fixture.serve(Script()) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')

        def command(args):
            exit_code, expired, out, err = fixture.invoke(host, ["--config", str(config), *args], env, origin, 45)
            assert exit_code == 0 and not expired, (out + err).decode(errors="replace")
            return json.loads(out)

        assignment = command(["worktree", "create", str(checkout), "--target", "main", "--owns", owned])
        roster = command([
            "swarm", "run", "--task", "Write the assigned file.", "--model", f"deepseek:{fixture.MODEL}",
            "--worktree", f"1={assignment['assignment']}", "--member-role", "1=wairu/subagents/roles/worktree-coder",
        ])
        assert roster["members"][0]["state"] == "completed"
        assert roster["members"][0]["result"]["worktree_writes"] == int(repair)
        exit_code, expired, out, err = fixture.invoke(
            host, ["--config", str(config), "swarm", "result", roster["batch_id"], "1"], env, origin, 45,
        )
        assert exit_code == 0 and not expired, (out + err).decode(errors="replace")
        assert f"Confirmed worktree write operations · {int(repair)}" in out.decode()
        if repair:
            assert (checkout / target).read_text() == "worker result\n"
        else:
            assert not (checkout / "new.txt").exists()
        assert not (origin / "new.txt").exists()
        assert not (origin / "intake.py").exists()
        assert not (checkout / "intake.py").exists()
        assert (origin / "existing.txt").read_text() == "base\n"


@pytest.mark.parametrize("case", ["repair", "false-completion", "restart", "stop", "select-check", "read-ceiling",
                                  "early-read", "early-read-restart", "early-read-disabled",
                                  "revert", "revert-restart", "revert-exhausted", "revert-checkout-changed",
                                  "revert-progress", "revert-progress-restart", "revert-progress-exhausted",
                                  "focus-reads", "unfocused", "disabled", "escalate",
                                  "cutoff-restart", "cutoff-exhausted", "cutoff-disabled", "generation-restart",
                                  "settle-before-commit", "settle-after-commit"])
def test_required_lite_edit_has_a_bounded_continuation(tmp_path, monkeypatch, case):
    from benchmarks import replacement as fixture

    stops = case in ("stop", "select-check")
    focused_read = case == "focus-reads"
    early_read = case.startswith("early-read")
    reverted = case.startswith("revert")
    revert_progress = case.startswith("revert-progress")
    exhausted = case == "revert-progress-exhausted"
    generation = case == "generation-restart"
    checkout_changed = case == "revert-checkout-changed"
    restart = case in ("restart", "cutoff-restart", "early-read-restart", "revert-restart",
                       "revert-progress-restart") or generation or checkout_changed
    cutoff = case.startswith("cutoff-") or generation
    settle_contention = case.startswith("settle-")
    check_invocations = tmp_path / "check-invocations.txt"
    retries = int(case not in ("disabled", "cutoff-disabled"))
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "base.txt").write_text("base\n")
    if reverted:
        (origin / "assigned.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)

    if cutoff:
        original_completion = fixture.completion

        def completion(body, answer):
            kind, payload = original_completion(body, answer)
            if answer in ("", "GOAL_COMPLETE"):
                assert kind == "application/json"
                reply = json.loads(payload)
                reply["choices"][0]["finish_reason"] = "length"
                reply["usage"]["completion_tokens_details"] = {"reasoning_tokens": 5}
                payload = json.dumps(reply)
            return kind, payload

        monkeypatch.setattr(fixture, "completion", completion)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.pending_early_read = None
            self.reported_temporary_edit = False

        def answer(self, body):
            if generation:
                assert body["max_tokens"] == 512 and body["thinking_token_budget"] == 128
            messages = body["messages"]
            names = {tool["function"]["name"] for tool in body.get("tools") or ()}
            if edit := fixture.native_feedback(messages, "edit"):
                if focused_read or settle_contention:
                    assert json.loads(edit[-1][1])["draft_check"]["state"] == "passed"
                return "Created the file. GOAL_COMPLETE"
            if reverted:
                if exhausted:
                    if fixture.native_feedback(messages, "retry-revert"):
                        return "The actual edit is coming next."
                    if changed := fixture.native_feedback(messages, "retry-write"):
                        return "retry-revert", "patch_file", {
                            "path": "assigned.txt", "old_string": "another temporary value", "new_string": "original",
                            "expected_revision": json.loads(changed[-1][1])["revision"],
                        }
                if "The worktree matches its admitted checkout after the earlier edits." in messages[-1]["content"]:
                    assert "read_file_lines" in names and "patch_file" in names
                    if case == "revert-exhausted":
                        return "The change is complete. GOAL_COMPLETE"
                    before = json.loads(fixture.native_feedback(messages, "revert-write")[-1][1])["revision"]
                    if exhausted:
                        return "retry-write", "patch_file", {
                            "path": "assigned.txt", "old_string": "original", "new_string": "another temporary value",
                            "expected_revision": before,
                        }
                    return "edit", "patch_file", {
                        "path": "assigned.txt", "old_string": "original", "new_string": "worker output",
                        "expected_revision": before,
                    }
                if fixture.native_feedback(messages, "revert-write"):
                    if revert_progress:
                        return "I am about to make the required change in the next turn."
                    return "The change is complete. GOAL_COMPLETE"
                if forward := fixture.native_feedback(messages, "temporary-write"):
                    if case == "revert-restart" and not self.reported_temporary_edit:
                        self.reported_temporary_edit = True
                        return "I made a temporary change while checking the assignment."
                    return "revert-write", "patch_file", {
                        "path": "assigned.txt", "old_string": "temporary", "new_string": "original",
                        "expected_revision": json.loads(forward[-1][1])["revision"],
                    }
                return "temporary-write", "patch_file", {
                    "path": "assigned.txt", "old_string": "original", "new_string": "temporary",
                }
            if fixture.native_feedback(messages, "focus-read"):
                assert names and names <= {"patch_file", "patch_files", "edit_file"}
                assert "patch_file" in names
                return "edit", "patch_file", {
                    "path": "assigned.txt", "old_string": "", "new_string": "worker output\n",
                    "expected_revision": "absent",
                }
            if stops and "Add the agreed line now" in messages[-1]["content"]:
                return "edit", "patch_file", {
                    "path": "assigned.txt", "old_string": "", "new_string": "worker output\n",
                    "expected_revision": "absent",
                }
            if "Wairu has recorded no successful edit" in messages[-1]["content"]:
                assert case != "early-read-disabled"
                assert "assigned.txt" in messages[-1]["content"]
                assert ("previous reply reached the model's output limit" in messages[-1]["content"]) is cutoff
                if case == "unfocused":
                    assert {"read_file_lines", "grep", "patch_file"} <= names
                elif case == "read-ceiling":
                    assert names == names & {"patch_file", "patch_files", "edit_file"}
                else:
                    assert {"read_file_lines", "patch_file"} <= names
                    assert not names.intersection({"read_file_ranges", "glob", "grep"})
                if focused_read:
                    return "focus-read", "read_file_lines", {"path": "base.txt", "offset": 1, "limit": 1}
                if restart or settle_contention or early_read or case in ("repair", "false-completion", "read-ceiling", "unfocused"):
                    return "edit", "patch_file", {
                        "path": "assigned.txt", "old_string": "", "new_string": "worker output\n",
                        "expected_revision": "absent",
                    }
                if case == "cutoff-exhausted":
                    return "GOAL_COMPLETE"
                assert stops
                return "I'll make the edit in the next turn."
            if case == "read-ceiling":
                if body.get("tools"):
                    return f"read-{len(self.requests)}", "read_file_lines", {"path": "base.txt"}
                return "I inspected the source. I'll make the edit in the next turn."
            if early_read:
                # The tool catalog still has editors. The writer voluntarily ends each iteration after a read.
                assert "patch_file" in names
                if self.pending_early_read:
                    assert fixture.native_feedback(messages, self.pending_early_read)
                    self.pending_early_read = None
                    return "I inspected the source. I'll make the edit in the next turn."
                if case == "early-read-disabled" and len(self.requests) == 5:
                    return "edit", "patch_file", {
                        "path": "assigned.txt", "old_string": "", "new_string": "worker output\n",
                        "expected_revision": "absent",
                    }
                self.pending_early_read = f"read-{len(self.requests)}"
                return self.pending_early_read, "read_file_lines", {"path": "base.txt", "offset": 1, "limit": 1}
            if case == "escalate":
                return "NEEDS_ESCALATION: The owner must resolve conflicting requirements."
            if cutoff:
                return ""
            if case in ("disabled", "false-completion"):
                return "The change is complete. GOAL_COMPLETE"
            return "I'll make the edit in the next turn."

    script = Script()
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        if settle_contention:
            env["BUSY_DRAFT_SETTLEMENT"] = case
        config = tmp_path / "wairu.toml"
        if generation:
            config.write_text(config.read_text().replace('default_provider="deepseek"', 'default_provider="vllm"')
                              .replace('[providers.deepseek]', '[providers.vllm]\ntype="vllm"\ntransport="httpx"')
                              .replace('thinking="disabled"', 'supports_thinking_token_budget=true')
                              .replace('tool_loop="coding"', 'tool_loop="coding"\nmax_output_tokens=700\nworker_reasoning_tokens=200'))
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')
            stream.write(f'\n[wairu.subagents]\nrequired_edit_retry_turns={retries}\n')
            if case == "read-ceiling":
                stream.write("max_tool_rounds_per_iteration=1\n")
            if case == "early-read-disabled":
                stream.write("required_edit_count_uncapped_turns=false\n")
            if restart or case == "unfocused":
                stream.write(f'required_edit_focus_read_rounds={"false" if case == "unfocused" else "1"}\n')

        def command(*args, expected_code=0):
            code, expired, out, err = fixture.invoke(host, ["--config", str(config), *args], env, origin, 90)
            assert not expired and code == expected_code, (out + err).decode(errors="replace")
            return json.loads(out)

        check_options = draft_options = ()
        if stops or focused_read or (cutoff and restart) or settle_contention:
            profile = tmp_path / "verify.toml"
            check = "from pathlib import Path; assert Path('assigned.txt').read_text().splitlines() == ['worker output']"
            if settle_contention:
                check += f"\nwith Path({str(check_invocations)!r}).open('a') as runs: runs.write('checked\\n')"
            argv = [sys.executable, "-B", "-c", check]
            profile.write_text(f'version=1\n[[checks]]\nname="must-edit"\nargv={json.dumps(argv)}\ntimeout_seconds=30\n')
            if case == "select-check":
                alternate = [sys.executable, "-B", "-c",
                             "from pathlib import Path; assert Path('assigned.txt').is_file() and Path('base.txt').is_file()"]
                with profile.open("a") as stream:
                    stream.write(f'[[checks]]\nname="inspect-base"\nargv={json.dumps(alternate)}\ntimeout_seconds=30\n')
            check_options = ("--require-verification", "--verifier-profile", str(profile))
            draft_options = ("--draft-check", "1=must-edit")
        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt",
                             *check_options)
        instance = "vllm" if generation else "deepseek"
        if generation:
            draft_options += ("--max-output-tokens", "512", "--reasoning-tokens", "128")
        launch = ("swarm", "run", "--task", "Create assigned.txt.", "--model", f"{instance}:{fixture.MODEL}",
                  "--worktree", f"1={assignment['assignment']}", "--require-edit", "1", *draft_options)
        if restart:
            code, expired, out, err = fixture.invoke(
                host, ["--config", str(config), *launch], {**env, "CUT_REQUIRED_EDIT_RETRY": "1"}, origin, 90,
            )
            assert not expired and code == -signal.SIGKILL, (out + err).decode(errors="replace")
            attempts_before_resume = 4 if early_read or case == "revert-restart" else 3 if reverted else 1
            assert len(script.requests) == attempts_before_resume
            if reverted:
                assert (checkout / "assigned.txt").read_text() == "original\n"
            else:
                assert not (checkout / "assigned.txt").exists()
            config.write_text(config.read_text().replace("required_edit_retry_turns=1", "required_edit_retry_turns=0")
                              .replace("required_edit_focus_read_rounds=1", "required_edit_focus_read_rounds=false")
                              .replace("worker_reasoning_tokens=200", "worker_reasoning_tokens=300")
                              .replace("max_output_tokens=700", "max_output_tokens=800"))
            if early_read:
                with config.open("a") as stream:
                    stream.write("required_edit_count_uncapped_turns=false\n")
            if checkout_changed:
                (checkout / "assigned.txt").write_text("external change\n")
            [batch] = command("swarm", "list")
            [recovery] = command("swarm", "recovery", batch["id"])["workers"]
            assert recovery["retry_unknown"] is False and "before starting its model request" in recovery["reason"]
            roster = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1",
                             expected_code=1 if checkout_changed else 0)
        else:
            roster = command(*launch)
        result = roster["members"][0]["result"]
        if reverted:
            timeline = command("swarm", "timeline", roster["batch_id"])
            matched = [row for row in timeline["worker_events"] if row.get("required_edit_reverted")]
            expected = [0, 1] if exhausted else [int(case == "revert-restart")]
            assert [row["iteration"] for row in matched] == expected
            assert all(row["kind"] == "turn.closed" for row in matched)
        if checkout_changed:
            assert len(script.requests) == 3 and not result["ok"]
            assert result["recovery_state"] == "worktree_changed"
            assert result["worktree_writes"] == 2 and (checkout / "assigned.txt").read_text() == "external change\n"
            return
        repaired = restart or settle_contention or case in (
            "repair", "false-completion", "read-ceiling", "early-read", "early-read-disabled", "focus-reads",
            "unfocused", "revert", "revert-progress",
        )
        expected_requests = {"read-ceiling": 6, "early-read": 6, "early-read-restart": 6,
                             "early-read-disabled": 6,
                             "revert": 5, "revert-restart": 6, "revert-exhausted": 4,
                             "revert-progress": 5, "revert-progress-restart": 5, "revert-progress-exhausted": 6,
                             "repair": 3, "false-completion": 3, "restart": 3,
                             "stop": 2, "select-check": 2, "disabled": 1, "escalate": 1,
                             "focus-reads": 4, "unfocused": 3,
                             "cutoff-restart": 3, "cutoff-exhausted": 2, "cutoff-disabled": 1,
                             "generation-restart": 3, "settle-before-commit": 3, "settle-after-commit": 3}
        assert len(script.requests) == expected_requests[case]
        assert result["worktree_writes"] == int(repaired) + (2 if reverted else 0) + (2 if exhausted else 0)
        if reverted:
            assert (origin / "assigned.txt").read_text() == "original\n"
        else:
            assert not (origin / "assigned.txt").exists()
        if cutoff:
            timeline = command("swarm", "timeline", roster["batch_id"])
            cutoffs = [row for row in timeline["worker_events"] if row.get("outcome") == "output limit reached"]
            assert [row["iteration"] for row in cutoffs] == ([0, 1] if case == "cutoff-exhausted" else [0])
            assert all(row["proposed_tools"] == 0 for row in cutoffs)
            if generation:
                expected = {"max_output_tokens": 512, "reasoning_tokens": 128}
                assert roster["worker_generation_budget"] == expected
                assert [row["worker_generation_budget"] for row in timeline["worker_events"] if "worker_generation_budget" in row] == [
                    expected, expected,
                ]
                config.write_text(config.read_text().replace("supports_thinking_token_budget=true",
                                                             "supports_thinking_token_budget=false"))
                refusal = ["--config", str(config), "swarm", "run", "--task", "Review the fixture.",
                           "--model", f"vllm:{fixture.MODEL}", "--reasoning-tokens", "128"]
                code, expired, out, err = fixture.invoke(host, refusal, env, origin, 90)
                assert not expired and code == 2 and b"cannot set a separate reasoning limit" in err, (out + err)
                assert len(script.requests) == 3
        if repaired:
            assert result["ok"] and (checkout / "assigned.txt").read_text() == "worker output\n"
            assert "output_truncated" not in result
            if cutoff and restart:
                assert result["verified_draft"]["state"] == "passed"
            if settle_contention:
                assert result["verified_draft"]["state"] == "passed"
                assert check_invocations.read_text().splitlines() == ["checked"]
                root = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal"
                with sqlite3.connect(root / "sessions.sqlite3") as db:
                    assert db.execute("SELECT count(*) FROM events WHERE kind='draft_check.settled'").fetchone()[0] == 1
            if focused_read:
                assert result["verified_draft"]["state"] == "passed"
                timeline = command("swarm", "timeline", roster["batch_id"])
                [focus] = [row for row in timeline["worker_events"] if "edit_focus_read_rounds" in row]
                assert focus["iteration"] == 1 and focus["edit_focus_read_rounds"] == 1
            if early_read:
                root = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal"
                with sqlite3.connect(root / "sessions.sqlite3") as db:
                    closes = [json.loads(body) for (body,) in db.execute("""
                        SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
                        WHERE s.category='swarm-turn' AND e.kind='turn.closed'
                    """)]
                    [opened] = db.execute("SELECT body FROM events WHERE stream=? AND seq=1",
                                          (roster["batch_id"],)).fetchone()
                assert len(closes) == 3 and all("tool_round_limit_reached" not in body for body in closes)
                assert json.loads(opened).get("required_edit_count_uncapped_turns", False) == (case != "early-read-disabled")
                timeline = command("swarm", "timeline", roster["batch_id"])
                focus = [row["iteration"] for row in timeline["worker_events"] if "edit_focus_read_rounds" in row]
                assert focus == ([] if case == "early-read-disabled" else [2])
        else:
            assert not result["ok"]
            if reverted:
                assert (checkout / "assigned.txt").read_text() == "original\n"
            else:
                assert not (checkout / "assigned.txt").exists()
            if case == "escalate":
                assert result["error"] == "subagent requested escalation"
            elif cutoff:
                from wairu.sessions.tool_outcomes import OUTPUT_LIMIT_NOTICE

                assert result["output_truncated"] is True and result["error"] == OUTPUT_LIMIT_NOTICE
            else:
                assert "required an edit" in result["error"]
                assert result["worktree_checkpoint"] and result["transcript"]
                if case == "revert-exhausted":
                    recovery = command("swarm", "recovery", roster["batch_id"])
                    assert recovery["workers"][0]["action"] == "follow"
        if stops:
            batch = roster["batch_id"]
            worker = roster["members"][0]["agent_id"]
            before = roster["through_seq"]
            recovery = command("swarm", "recovery", batch)
            assert recovery["workers"][0]["action"] == "follow"
            [choice] = recovery["choices"]
            assert choice["command"] == f"wairu swarm follow {worker} <instruction> --require-edit"
            code, expired, _, err = fixture.invoke(
                host, ["--config", str(config), "swarm", "resume", batch, "--generation", "1",
                       "--member", "1", "--retry-unknown"], env, origin, 90,
            )
            assert not expired and code == 2 and b"settled without changes" in err
            assert len(script.requests) == 2 and command("swarm", "status", batch)["through_seq"] == before
            follow = ("swarm", "follow", worker, "Add the agreed line now", "--require-edit")
            selected = "must-edit"
            if case == "select-check":
                code, expired, _, err = fixture.invoke(
                    host, ["--config", str(config), *follow, "--draft-check", "unregistered"], env, origin, 90,
                )
                assert not expired and code == 2 and b"no check named unregistered" in err, err.decode()
                assert len(script.requests) == 2
                selected = "inspect-base"
                follow += ("--draft-check", selected, "--request-id", uuid.uuid4().hex)
            follow_up = command(*follow)
            [continued] = follow_up["members"]
            assert continued["agent_id"] == worker and continued["result"]["ok"]
            assert continued["result"]["worktree_writes"] == 1
            assert continued["result"]["verified_draft"]["check"] == selected
            assert (checkout / "assigned.txt").read_text() == "worker output\n"
            assert command("swarm", "recovery", batch)["choices"] == []
            if case == "select-check":
                requests = len(script.requests)
                code, expired, _, err = fixture.invoke(
                    host, ["--config", str(config), *follow[:-3], "must-edit", *follow[-2:]], env, origin, 90,
                )
                assert not expired and code == 2 and b"different --draft-check" in err, err.decode()
                assert len(script.requests) == requests


@pytest.mark.parametrize("case", ["verified-restart", "converted-checkout", "disabled", "symbol-restart"])
def test_opening_source_provides_revision_for_an_owned_checkout_file(tmp_path, case):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    declaration = case == "symbol-restart"
    if declaration:
        pytest.importorskip("semantiscan.analysis")
        filename, first, last = "assigned.py", 3, 4
        original = b"# Keep this heading.\n\ndef target():\n    return 'Before.'\n\n# Keep this tail.\n"
    else:
        filename, first, last = "assigned.txt", 2, 2
        original = b"Keep this heading.\nBefore.\nKeep this tail.\n"
    (origin / filename).write_bytes(original)
    (origin / "reference.txt").write_text("Read-only sample.\n")
    if case == "converted-checkout":
        (origin / ".gitattributes").write_text("*.txt text eol=crlf\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    can_pin = case in {"verified-restart", "symbol-restart"}
    expected = byte_revision(original if case != "converted-checkout" else original.replace(b"\n", b"\r\n"))

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            messages = body["messages"]
            tools = {row["function"]["name"] for row in body.get("tools", [])}
            step = len(self.requests) - 1
            if step == 0:
                lines = messages[-1]["content"].splitlines()
                source = next(line for line in lines if line.startswith(f"{filename}:{first}-{last}"))
                reference = next(line for line in lines if line.startswith("reference.txt:1-1"))
                assert "expected_revision" not in reference
                assert all("Keep this tail." not in line for line in lines)
                if declaration:
                    assert "declaration target" in source and "> 4|    return 'Before.'" in lines
                else:
                    assert "> 2|Before." in lines
                if not can_pin:
                    assert "expected_revision" not in source and "read_file_lines" in tools
                    return "read", "read_file_lines", {"path": filename, "offset": 2, "limit": 1}
                assert f"expected_revision={expected}" in source and "read_file_lines" not in tools
            if step == int(not can_pin):
                if not can_pin:
                    _, reply = fixture.native_feedback(messages, "read")
                    assert json.loads(reply[1])["revision"] == expected
                return "edit", "patch_file", {"path": filename, "old_string": "Before.", "new_string": "After.",
                                              "expected_revision": expected}
            assert fixture.native_feedback(messages, "edit")
            return "Updated the assigned line. GOAL_COMPLETE"

    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    with fixture.serve(script := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + f"required_edit_opening_read_rounds={int(not can_pin)}\n"
                           + f"[wairu.subagents]\nopening_source_edit_revisions={str(case != 'disabled').lower()}\n")

        def cli(*args, cut=False):
            code, expired, output, error = fixture.invoke(
                host, [*flags[:2], *args], {**env, **({"CUT_FOCUSED_OPENING": "1"} if cut else {})}, origin, 50,
            )
            assert not expired and not script.failures, (error.decode(), script.failures, output.decode())
            return code, json.loads(output) if output else None, error.decode()

        code, assignment, error = cli("worktree", "create", str(checkout), "--target", "main", "--owns", filename)
        assert code == 0, error
        assert byte_revision((checkout / filename).read_bytes()) == expected
        selector = ("--opening-symbol", f"1={filename}#target") if declaration else ("--opening-source", f"1={filename}:2-2")
        code, report, error = cli("swarm", "run", "--task", f"Change Before to After in {filename}.",
                                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                                  "--require-edit", "1", "--opening-source", "1=reference.txt:1-1", *selector, cut=can_pin)
        if can_pin:
            assert code == -signal.SIGKILL and not script.requests, error
            profile.write_text(profile.read_text().replace("opening_source_edit_revisions=true",
                                                           "opening_source_edit_revisions=false"))
            _, [batch], _ = cli("swarm", "list")
            code, report, error = cli("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert code == 0, error
        [member] = report["members"]
        assert member["state"] == "completed" and member["result"]["iterations"] == 1
        assert len(script.requests) == 2 + int(not can_pin)
        assert (checkout / filename).read_bytes() == (
            original if case != "converted-checkout" else original.replace(b"\n", b"\r\n")
        ).replace(b"Before.", b"After.")
        assert (origin / filename).read_bytes() == original
        _, saved, _ = cli("swarm", "assignment", report["batch_id"], "1", "--json")
        assert (f"expected_revision={expected}" in saved["text"]) == can_pin
        [reference, editable] = saved["opening_sources"]
        assert (editable["path"], editable["first"], editable["last"]) == (filename, first, last)
        if declaration:
            assert editable["symbol"] == {"selector": "target", "qualified_name": "target"}
        assert editable.get("expected_revision") == (expected if can_pin else None)
        assert reference["path"] == "reference.txt" and "expected_revision" not in reference


@pytest.mark.parametrize("opening_reads", [0, 1], ids=["edit-only", "restart-read"])
def test_fresh_required_writer_can_start_focused(tmp_path, opening_reads):
    from benchmarks import replacement as fixture

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "note.txt").write_text("Existing evidence.\nAdjacent private text.\n")
    (origin / "badge.py").write_text("def statusBadge():\n    return 'INDEXED_PRIVATE_ADJACENT'\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    checkout = tmp_path / "writer"
    base = fixture.git(origin, "rev-parse", "HEAD").strip()

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            names = {row["function"]["name"] for row in body.get("tools", [])}
            assert "patch_file" in names and names <= {"read_file_lines", "patch_file", "edit_file", "patch_files"}
            if step == 0:
                assert "Start with the scoped file tools" in messages[-1]["content"]
                assert f"note.txt:1-1 (commit {base}, blob " in messages[-1]["content"]
                assert "> 1|Existing evidence." in messages[-1]["content"]
                assert "Adjacent private text." not in messages[-1]["content"]
                assert "Uncommitted replacement." not in messages[-1]["content"]
                if opening_reads:
                    assert "keyword generation " in messages[-1]["content"]
                    assert "> 1|def statusBadge():" in messages[-1]["content"]
                    assert "INDEXED_PRIVATE_ADJACENT" not in messages[-1]["content"]
            assert ("read_file_lines" in names) == (step < opening_reads)
            if step < opening_reads:
                return "numbered", "read_file_lines", {"path": "note.txt", "limit": 1}
            if step == opening_reads:
                if opening_reads:
                    _, reply = fixture.native_feedback(messages, "numbered")
                    assert json.loads(reply[1])["lines"] == ["1|Existing evidence."]
                return "wrong-editor", "edit_file", {"path": "output.txt", "edits": [
                    {"old": "", "new": "Done.\n"},
                ]}
            if step == opening_reads + 1:
                _, reply = fixture.native_feedback(messages, "wrong-editor")
                assert 'old_string=""' in reply[1] and 'expected_revision="absent"' in reply[1]
                assert "Re-read" not in reply[1]
                assert not (checkout / "output.txt").exists()
                return "create", "patch_file", {"path": "output.txt", "old_string": "", "new_string": "Done.\n",
                                                "expected_revision": "absent"}
            assert step == opening_reads + 2 and fixture.native_feedback(messages, "create")
            return "Created output.txt. GOAL_COMPLETE"

    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    with fixture.serve(script := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + f"required_edit_opening_read_rounds={opening_reads}\n")
        if opening_reads:
            profile.write_text(profile.read_text() + "\n[wairu.subagents]\nopening_query_lines=1\n")

        def cli(*args, cut=False):
            code, expired, output, error = fixture.invoke(
                host, [*flags[:2], *args], {**env, **({"CUT_FOCUSED_OPENING": "1"} if cut else {})}, origin, 50,
            )
            assert not expired and not script.failures, (error.decode(), script.failures, output.decode())
            return code, json.loads(output) if output else None, error.decode()

        code, assignment, error = cli("worktree", "create", str(checkout), "--target", "main", "--owns", "output.txt")
        assert code == 0, error
        query = []
        if opening_reads:
            code, index, error = cli("index", "build", ".", "--keyword-only", "--foreground", "--collection", "opening")
            assert code == 0 and index["status"] == "success", (error, index)
            query = ["--code-index", f"opening@{index['generation']}", "--opening-query", "1=statusBadge"]
            (origin / "badge.py").write_text("def originDirty():\n    return 'DIRTY'\n")
        (origin / "note.txt").write_text("Uncommitted replacement.\n")
        code, report, error = cli("swarm", "run", "--task", "Create output.txt containing Done.",
                                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                                  "--require-edit", "1", "--opening-source", "1=note.txt:1-1", *query,
                                  cut=bool(opening_reads))
        if opening_reads:
            assert code == -signal.SIGKILL and not script.requests, error
            profile.write_text(profile.read_text().replace("required_edit_opening_read_rounds=1",
                                                           "required_edit_opening_read_rounds=false")
                               + "opening_source_max_bytes=1\n")
            _, [batch], _ = cli("swarm", "list")
            _, recovery, _ = cli("swarm", "recovery", batch["id"])
            assert recovery["workers"][0]["retry_unknown"] is False
            code, report, error = cli("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert code == 0, error
        [member] = report["members"]
        assert member["state"] == "completed" and member["result"]["iterations"] == 1
        assert len(script.requests) == opening_reads + 3
        assert (checkout / "output.txt").read_text() == "Done.\n"
        assert not (origin / "output.txt").exists()
        _, timeline, _ = cli("swarm", "timeline", report["batch_id"])
        [opened] = [event for event in timeline["worker_events"] if event["kind"] == "turn.opened"]
        assert opened["required_edit_opening_read_rounds"] == opening_reads
        _, saved, _ = cli("swarm", "assignment", report["batch_id"], "1", "--json")
        assert "> 1|Existing evidence." in saved["text"]
        assert "Adjacent private text." not in saved["text"]


@pytest.mark.parametrize("case", ["edit", "restart", "restart-before-reminder", "disabled", "blocked", "still-prose"])
def test_focused_lite_writer_corrects_a_progress_only_reply_in_the_same_turn(tmp_path, case):
    import wairu

    from benchmarks import replacement as fixture

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "note.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", "note.txt")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    checker = "from pathlib import Path; assert Path('note.txt').read_text() == 'verified\\n'"
    checks = tmp_path / "checks.toml"
    checks.write_text('version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=10\n'
                      f'argv={json.dumps([sys.executable, "-B", "-c", checker])}\n')

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            tools = {row["function"]["name"] for row in body.get("tools", [])}
            if step == 0:
                assert "read_file_lines" in tools
                return "source", "read_file_lines", {"path": "note.txt", "limit": 1}
            if step in (1, 2):
                _, reply = fixture.native_feedback(messages, "source")
                page = json.loads(reply[1])
                assert page["lines"] == ["1|original"]
            if step == 1:
                return ("NEEDS_ESCALATION: The owner has to confirm the new value." if case == "blocked"
                        else "I have read the source and will edit it next.")
            if step == 2:
                assert messages[-1]["content"].startswith("The last reply did not perform the required edit.")
                assert "patch_file" in tools and "read_file_lines" not in tools
                if case == "still-prose":
                    return "I still intend to edit the file."
                return "scoped-edit", "patch_file", {
                    "path": "note.txt", "old_string": "original", "new_string": "verified",
                    "expected_revision": page["revision"],
                }
            assert step == 3 and fixture.native_feedback(messages, "scoped-edit")
            return "The file now has the verified marker. GOAL_COMPLETE"

    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    with fixture.serve(script := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        setting = f"worker_focused_edit_reminder={'false' if case == 'disabled' else 'true'}"
        with profile.open("a") as stream:
            stream.write("required_edit_opening_read_rounds=1\n" + setting
                         + "\n[wairu.subagents]\nmax_iterations_per_child=1\nmax_tool_rounds_per_iteration=4\n")

        def cli(*args, expected=0, **stage):
            code, expired, out, err = fixture.invoke(host, [*flags[:2], *args], {**env, **stage}, origin, 50)
            assert not expired and code == expected and not script.failures, (out.decode(), err.decode(), script.failures)
            return json.loads(out) if out else None

        assignment = cli("worktree", "create", str(checkout), "--target", "main", "--owns", "note.txt",
                         "--require-verification", "--verifier-profile", str(checks))
        launch = ("swarm", "run", "--task", "Replace the original marker with verified.",
                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                  "--require-edit", "1", "--draft-check", "1=candidate")
        if case.startswith("restart"):
            cut = "CUT_FOCUSED_EDIT_REMINDER" if case == "restart" else "CUT_FOCUSED_EDIT_REPLY"
            cli(*launch, expected=-signal.SIGKILL, **{cut: "1"})
            assert len(script.requests) == 2 and (checkout / "note.txt").read_text() == "original\n"
            [batch] = cli("swarm", "list")
            [worker] = cli("swarm", "recovery", batch["id"])["workers"]
            assert worker["retry_unknown"] is False
            profile.write_text(profile.read_text().replace(setting, "worker_focused_edit_reminder=false"))
            result = cli("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        else:
            result = cli(*launch)
        [member] = result["members"]
        timeline = cli("swarm", "timeline", result["batch_id"])["worker_events"]
        reminders = [entry for entry in timeline if entry["kind"] == "worker.edit_reminder"]
        if case in {"disabled", "blocked"}:
            assert not reminders and member["state"] == "failed" and len(script.requests) == 2
        else:
            [reminder] = reminders
            assert reminder["iteration"] == 0 and reminder["step"] == 2
            [source_reply] = [entry for entry in timeline if entry.get("step") == 1 and entry["kind"] == "attempt.settled"]
            assert reminder["reply_sequence"] == source_reply["sequence"]
        if case == "edit" or case.startswith("restart"):
            assert member["state"] == "completed" and len(script.requests) == 4
            assert member["result"]["verified_draft"]["state"] == "passed"
            assert (checkout / "note.txt").read_text() == "verified\n"
        else:
            assert (checkout / "note.txt").read_text() == "original\n"
            if case == "still-prose":
                assert member["state"] == "failed" and len(script.requests) == 3
        assert member["result"]["iterations"] == 1


@pytest.mark.parametrize("case", [
    "restart", "patch", "different-path", "disabled",
    "stale-single", "stale-batch", "stale-restart", "stale-disabled",
    "stale-batch-single-read-restart", "stale-batch-single-drop-restart", "stale-batch-single-drift-restart",
    "stale-batch-single-correction-restart", "stale-batch-single-correction-drift-restart",
    "stale-batch-single-legacy-restart",
    "batch-anchor", "batch-anchor-ambiguous", "batch-anchor-restart", "batch-anchor-disabled",
    "batch-anchor-line-restart", "batch-anchor-line-installed-restart", "batch-anchor-line-read-restart",
    "zero-anchor", "zero-stale-restart", "zero-disabled", "zero-different-path",
    "zero-missing-restart", "zero-missing-disabled", "zero-missing-different-path", "zero-missing-unowned",
    "zero-blob-revision",
    "zero-multi-revision-restart", "zero-multi-revision-read-restart", "zero-multi-revision-inline-read-restart",
    "zero-multi-revision-correction-restart",
    "zero-multi-revision-keep-sibling-restart", "zero-multi-revision-drop-sibling-restart",
    "zero-multi-revision-unscoped-sibling-restart",
    "zero-multi-revision-applied-restart", "zero-multi-revision-applied-drift-restart",
    "zero-multi-revision-installed-restart", "zero-multi-revision-partial-restart",
    "zero-multi-revision-partial-twice-restart", "zero-multi-revision-partial-replaced-restart",
    "zero-multi-revision-duplicate", "zero-multi-revision-different-path",
    "reviewed-single", "reviewed-batch-restart", "reviewed-disabled",
])
def test_focused_worker_can_reread_the_rejected_edit_target(tmp_path, case):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    origin = tmp_path / "origin"
    origin.mkdir()
    assigned_text = "Unrelated first line.\nExact existing anchor.\n"
    line_patch = case in {"batch-anchor-line-restart", "batch-anchor-line-installed-restart", "batch-anchor-line-read-restart"}
    ambiguous = case == "batch-anchor-ambiguous" or line_patch
    line_catalog = case != "batch-anchor-restart"
    if ambiguous:
        assigned_text += "Separate paragraph.\nExact existing anchor.\n"
    (origin / "assigned.txt").write_text(assigned_text)
    other_text = "Another file in the ordinary workspace.\n"
    (origin / "other.txt").write_text(other_text)
    reviewed = case.startswith("reviewed-")
    drift = "Preserve the operator's new line.\n" if reviewed else ""
    zero_opening = case.startswith("zero-") or reviewed
    phase_offset = 2 if zero_opening else 0
    multi_revision = case.startswith("zero-multi-revision-") or case == "reviewed-batch-restart"
    reject_sibling_drop = case == "zero-multi-revision-drop-sibling-restart"
    unscoped_sibling = case == "zero-multi-revision-unscoped-sibling-restart"
    check_sibling = reject_sibling_drop or unscoped_sibling or case == "zero-multi-revision-keep-sibling-restart"
    read_restart = check_sibling or case in {"zero-multi-revision-read-restart", "zero-multi-revision-inline-read-restart"}
    single_read_restart = case.startswith("stale-batch-single-") or case == "batch-anchor-line-read-restart"
    single_drop = case == "stale-batch-single-drop-restart"
    correction_restart = case.endswith(("-correction-restart", "-correction-drift-restart"))
    single_drift = case in {"stale-batch-single-drift-restart", "stale-batch-single-correction-drift-restart"}
    single_legacy = case == "stale-batch-single-legacy-restart"
    reject_incomplete = single_drop or reject_sibling_drop
    projected_guidance = case == "zero-multi-revision-read-restart"
    operator_notice = "Keep both current revisions tied to the approved edit."
    applied_restart = case.startswith("zero-multi-revision-applied-")
    applied_drift = case == "zero-multi-revision-applied-drift-restart"
    installed_restart = case in {"zero-multi-revision-installed-restart", "batch-anchor-line-installed-restart"}
    partial_restart = case.startswith("zero-multi-revision-partial-")
    replaced_partial = case == "zero-multi-revision-partial-replaced-restart"
    partial_twice = replaced_partial or case == "zero-multi-revision-partial-twice-restart"
    duplicate = case.endswith("duplicate")
    different_path = case.endswith("different-path") or duplicate
    missing = case.startswith("zero-missing-")
    blob_revision = case == "zero-blob-revision"
    unowned = case == "zero-missing-unowned"
    stale = missing or multi_revision or blob_revision or reviewed or case.startswith("stale-") or case == "zero-stale-restart"
    batch_anchor = case.startswith("batch-anchor")
    batch_edit = (missing or multi_revision or blob_revision or batch_anchor or single_read_restart
                  or case in {"stale-batch", "stale-restart", "stale-disabled"})
    disabled = case.endswith("disabled")
    other_edit = {
        "path": "other.txt", "expected_revision": byte_revision(other_text.encode()),
        "edits": [{"old": "Another file", "new": "Updated file"}],
    }
    sibling_text = "A fresh source that still needs its edit.\n"
    sibling_edit = {
        "path": "sibling.txt", "expected_revision": byte_revision(sibling_text.encode()),
        "edits": [{"old": "still needs", "new": "now has"}],
    }
    if check_sibling:
        (origin / "sibling.txt").write_text(sibling_text)

    def assigned_edit(revision, old="Exact existing anchor.", new="Updated anchor."):
        return {
            "path": "assigned.txt", "expected_revision": revision,
            "edits": [{"old": old, "new": new}],
        }

    def revision_edit(call_id, revision):
        if batch_edit:
            return call_id, "patch_files", {"files": [other_edit, assigned_edit(revision)]}
        return call_id, "edit_file", assigned_edit(revision)

    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    blob = fixture.git(origin, "rev-parse", "HEAD:assigned.txt").strip() if blob_revision else None

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            step = len(self.requests) + phase_offset
            messages = body["messages"]
            catalog = {row["function"]["name"]: row["function"]["parameters"] for row in body.get("tools", [])}
            if "patch_files" in catalog:
                patch_row = catalog["patch_files"]["properties"]["files"]["items"]["properties"]
                assert ("line_edits" in patch_row) is line_catalog
            if step == 1:
                return "I will apply the requested change."
            if step == 2:
                assert "read_file_lines" in catalog and "grep" not in catalog
                return "opening", "read_file_lines", {"path": "assigned.txt", "offset": 1, "limit": 1}
            if step == 3:
                assert "read_file_lines" not in catalog
                if zero_opening:
                    assert set(catalog) == {"edit_file", "patch_file", "patch_files"}
                if reviewed:
                    return revision_edit("stale", byte_revision(assigned_text.encode()))
                if multi_revision:
                    first = {**other_edit, "expected_revision": "sha256:" + "f" * 64}
                    second = assigned_edit(None)
                    del second["expected_revision"]
                    return "stale", "patch_files", {"files": [first, second, *([sibling_edit] if check_sibling else [])]}
                if missing:
                    target = assigned_edit(None)
                    if disabled:
                        target["expected_revision"] = "invalid"
                    else:
                        del target["expected_revision"]
                    return "stale", "patch_files", {"files": [other_edit, target]}
                if stale:
                    return revision_edit("stale", blob or "sha256:" + "f" * 64)
                if batch_anchor:
                    anchor = "Exact existing anchor."
                    if not ambiguous:
                        anchor += "\nDeleted following line."
                    return "stale", "patch_files", {
                        "files": [other_edit, assigned_edit(byte_revision(assigned_text.encode()), old=anchor)],
                    }
                if case == "patch":
                    return "stale", "patch_file", {"path": "assigned.txt", "old_string": "Retired anchor.",
                                                   "new_string": "Updated anchor."}
                return "stale", "edit_file", {"path": "assigned.txt",
                                              "edits": [{"old": "Retired anchor.", "new": "Updated anchor."}]}
            if step == 4:
                pair = fixture.native_feedback(messages, "stale")
                assert (checkout / "other.txt").read_text() == other_text + (drift if multi_revision else "")
                assert (checkout / "assigned.txt").read_text().splitlines()[1] == "Exact existing anchor."
                if multi_revision:
                    assert "One read_file_lines call" not in pair[-1][1] and "read_file_lines" not in catalog
                    ranges = catalog["read_file_ranges"]["properties"]["ranges"]
                    assert ranges["minItems"] == ranges["maxItems"] == 2
                    assert ranges["items"]["properties"]["path"]["enum"] == ["other.txt", "assigned.txt"]
                    path = "other.txt" if duplicate else "reference.txt" if different_path else "assigned.txt"
                    return "reopened", "read_file_ranges", {"ranges": [
                        {"path": "other.txt", "offset": 1, "limit": 1}, {"path": path, "offset": 2, "limit": 1},
                    ]}
                if unowned:
                    assert "outside the admitted worktree scope" in pair[-1][1]
                    assert "read_file_lines" not in catalog
                    return "NEEDS_ESCALATION: The proposed file is outside this assignment."
                if (missing or blob_revision) and not disabled:
                    assert "requires expected_revision" in pair[-1][1]
                elif stale:
                    assert "revision" in pair[-1][1]
                else:
                    assert "Retired anchor" not in pair[-1][1]
                if disabled:
                    assert "read_file_lines" not in catalog and "One read_file_lines call" not in pair[-1][1]
                    return "NEEDS_ESCALATION: The exact anchor is missing."
                if batch_anchor:
                    lines = "2, 4" if ambiguous else "2"
                    assert f"Candidate lines at the rejected edit's revision include {lines}." in pair[-1][1]
                    assert "Deleted following line." not in pair[-1][1]
                    if line_patch:
                        assert "use line_edits with the current revision" in pair[-1][1]
                assert "One read_file_lines call" in pair[-1][1]
                assert catalog["read_file_lines"]["properties"]["path"]["enum"] == ["assigned.txt"]
                path = "other.txt" if different_path else "assigned.txt"
                return "reopened", "read_file_lines", {"path": path, "offset": 2, "limit": 1}
            if single_drop and step == 7:
                assert not fixture.native_feedback(messages, "still-incomplete")
                return "NEEDS_ESCALATION: The incomplete grouped proposal was rejected."
            assert "read_file_lines" not in catalog and "read_file_ranges" not in catalog
            if different_path:
                assert not fixture.native_feedback(messages, "reopened")
                return "NEEDS_ESCALATION: The attempt to read a different file was rejected."
            if step == 5:
                pair = fixture.native_feedback(messages, "reopened")
                read = json.loads(pair[-1][1])
                if single_legacy:
                    assert "The one-time read is complete" not in json.dumps(messages[-2:])
                    assert {"patch_files", "edit_file"} <= set(catalog)
                elif single_read_restart:
                    assert "The one-time read is complete" in json.dumps(messages[-2:])
                    patch_schema = catalog["patch_files"]["properties"]["files"]
                    assert set(catalog) == {"patch_files"}
                    assert patch_schema["minItems"] == patch_schema["maxItems"] == 2
                    assert patch_schema["items"]["properties"]["path"]["enum"] == ["other.txt", "assigned.txt"]
                    if correction_restart:
                        return "incomplete", "patch_files", {"files": [assigned_edit(read["revision"])]}
                    if single_drop:
                        return "fixed", "patch_files", {"files": [assigned_edit(read["revision"])]}
                if multi_revision:
                    assert "The one-time read is complete" in json.dumps(messages[-2:])
                    if read_restart:
                        assert operator_notice in messages[-1]["content"]
                    first, second = read["results"]
                    assert first["lines"] == ["1|Another file in the ordinary workspace."]
                    assert second["lines"] == ["2|Exact existing anchor."]
                    corrected = [{**other_edit, "expected_revision": first["revision"]}, assigned_edit(second["revision"])]
                    if correction_restart:
                        return "incomplete", "patch_files", {"files": corrected[1:]}
                    if check_sibling and not unscoped_sibling:
                        files = catalog["patch_files"]["properties"]["files"]
                        assert set(catalog) == {"patch_files"}
                        assert files["minItems"] == files["maxItems"] == 3
                        assert files["items"]["properties"]["path"]["enum"] == ["other.txt", "assigned.txt", "sibling.txt"]
                        if not reject_sibling_drop:
                            corrected.append(sibling_edit)
                    return "fixed", "patch_files", {"files": corrected}
                assert read["lines"] == ["2|Exact existing anchor."]
                if stale:
                    return revision_edit("fixed", read["revision"])
                if batch_anchor:
                    edit = assigned_edit(read["revision"])
                    if line_patch:
                        row = int(read["lines"][0].split("|", 1)[0])
                        edit.pop("edits")
                        edit["line_edits"] = [{"start_line": row, "end_line": row, "lines": ["Updated anchor."]}]
                    elif ambiguous:
                        edit = assigned_edit(read["revision"], "Unrelated first line.\nExact existing anchor.",
                                             "Unrelated first line.\nUpdated anchor.")
                    return "fixed", "patch_files", {"files": [other_edit, edit]}
                return "fixed", "patch_file", {"path": "assigned.txt", "old_string": "Exact existing anchor.",
                                               "new_string": "Updated anchor.", "expected_revision": read["revision"]}
            if correction_restart and step == 6:
                assert not fixture.native_feedback(messages, "incomplete")
                assert set(catalog) == {"patch_files"}
                files = catalog["patch_files"]["properties"]["files"]
                assert files["minItems"] == files["maxItems"] == 2
                assert files["items"]["properties"]["path"]["enum"] == ["other.txt", "assigned.txt"]
                read = json.loads(fixture.native_feedback(messages, "reopened")[-1][1])
                if multi_revision:
                    first, second = read["results"]
                    return "fixed", "patch_files", {"files": [
                        {**other_edit, "expected_revision": first["revision"]}, assigned_edit(second["revision"]),
                    ]}
                return revision_edit("fixed", read["revision"])
            if correction_restart and step == 7:
                result = json.loads(fixture.native_feedback(messages, "fixed")[-1][1])
                assert result["status"] == "applied"
                return "Updated both files. GOAL_COMPLETE"
            if partial_twice and step == 7:
                assert json.loads(fixture.native_feedback(messages, "finish-partial")[-1][1])["status"] == "applied"
                return "Updated the remaining file. GOAL_COMPLETE"
            if reject_incomplete:
                assert not fixture.native_feedback(messages, "fixed")
                if step == 6:
                    assert catalog["patch_files"]["properties"]["files"]["minItems"] == (2 if single_drop else 3)
                    read = json.loads(fixture.native_feedback(messages, "reopened")[-1][1])
                    if single_drop:
                        return "still-incomplete", "patch_files", {"files": [assigned_edit(read["revision"])]}
                    first, second = read["results"]
                    return "still-incomplete", "patch_files", {"files": [
                        {**other_edit, "expected_revision": first["revision"]}, assigned_edit(second["revision"]),
                    ]}
                assert step == 7 and not fixture.native_feedback(messages, "still-incomplete")
                return "NEEDS_ESCALATION: The incomplete grouped proposal was rejected."
            assert step == 6
            if line_patch:
                result = json.loads(fixture.native_feedback(messages, "fixed")[-1][1])
                assert result["status"] == "applied" and [file["state"] for file in result["files"]] == ["after", "after"]
                if installed_restart:
                    assert result["recovery"] == "observed"
            if multi_revision:
                pair = fixture.native_feedback(messages, "fixed")
                result = json.loads(pair[-1][1])
                if read_restart:
                    earlier_queries = [row["content"] for row in messages[:-1] if row["role"] == "user"]
                    assert any("The one-time read is complete" in text for text in earlier_queries) != projected_guidance
                if partial_restart:
                    assert "The corrected patch was applied" not in json.dumps(messages[-2:])
                    assert result["status"] == "stopped" and result["recovery"] == "observed"
                    assert [row["state"] for row in result["files"]] == ["after", "before"]
                    if partial_twice:
                        assert not replaced_partial
                        remaining = result["files"][1]
                        return "finish-partial", "patch_files", {"files": [assigned_edit(remaining["before"])]}
                    return "NEEDS_ESCALATION: The interrupted patch applied only the first operand."
                assert "The corrected patch was applied to all refreshed sources" in json.dumps(messages[-2:])
                assert result["status"] == "applied" and len(result["files"]) == (3 if check_sibling and not unscoped_sibling else 2)
                assert all(row["state"] == "after" for row in result["files"])
                if installed_restart:
                    assert result["recovery"] == "observed"
            return "Updated the intended line. GOAL_COMPLETE"

    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    with fixture.serve(script := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + ("required_edit_opening_read_rounds=0\n" if zero_opening else "")
                           + f"focused_anchor_read_retry={str(case not in {'disabled', 'zero-disabled'}).lower()}\n"
                           f"focused_revision_read_retry={str(not (stale and disabled)).lower()}\n"
                           f"focused_batch_anchor_read_retry={str(case != 'batch-anchor-disabled').lower()}\n"
                           f"focused_batch_revision_read_retry={str(not single_read_restart).lower()}\n"
                           + ("focused_patch_repair_scope=false\n" if unscoped_sibling or single_legacy else "")
                           + (f"worker_feedback_guidance_after_bytes={int(projected_guidance)}\n" if read_restart else "")
                           + "[wairu.subagents]\nrequired_edit_retry_turns=1\nmax_tool_rounds_per_iteration=5\n"
                           + f"revisioned_line_patches={str(line_catalog).lower()}\n"
                           + ("[wairu.plugins.files]\nbatch_reads=true\n" if multi_revision else ""))
        checkout = tmp_path / "writer"
        if reviewed:
            env["DRIFT_REVIEWED_FILES"] = "assigned.txt,other.txt" if multi_revision else "assigned.txt"

        def cli(*args, cut=False):
            cut_env = {"CUT_FOCUSED_READ": cut} if cut else {}
            if cut in {"applied", "stopped"}:
                cut_env = {"CUT_PATCH_STATUS": cut}
            elif cut in {"partial", "installed"}:
                cut_env = {"CUT_NATIVE_PATCH_INSTALL": "1" if cut == "partial" else "2"}
            elif cut == "argument":
                cut_env = {"CUT_TOOL_CORRECTION": "1"}
            code, expired, output, error = fixture.invoke(
                host, [*flags[:2], *args], {**env, **cut_env}, origin, 60,
            )
            assert not expired and not script.failures, (error.decode(), script.failures, output.decode())
            try:
                result = json.loads(output) if output else None
            except json.JSONDecodeError as exc:
                raise AssertionError((args, output.decode(), error.decode())) from exc
            return code, result, error.decode()

        code, assignment, error = cli("worktree", "create", str(checkout), "--target", "main",
                                      "--owns", "other.txt", *([] if unowned else ["--owns", "assigned.txt"]),
                                      *(["--owns", "sibling.txt"] if check_sibling else []))
        assert code == 0, error
        repair = "focused_revision_read" if stale else "focused_anchor_read"
        restart = case.endswith("restart")
        cut, cut_step = (repair, 3)
        if correction_restart:
            cut, cut_step = "argument", 5
        elif read_restart:
            cut, cut_step = "read_file_ranges", 4
        elif single_read_restart:
            cut, cut_step = "read_file_lines", 4
        elif applied_restart or installed_restart or partial_restart:
            cut, cut_step = ("partial" if partial_restart else "installed" if installed_restart else "applied"), 5
        code, result, error = cli("swarm", "run", "--task", "Update the second line of assigned.txt.",
                                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                                  "--require-edit", "1", cut=cut if restart else False)
        if restart:
            assert code == -signal.SIGKILL and len(script.requests) == cut_step - phase_offset
            option = ("focused_batch_revision_read_retry" if multi_revision else
                      "focused_batch_anchor_read_retry" if batch_anchor else f"{repair}_retry")
            updated = profile.read_text().replace(f"{option}=true", f"{option}=false")
            if unscoped_sibling or single_legacy:
                updated = updated.replace("focused_patch_repair_scope=false", "focused_patch_repair_scope=true")
            elif check_sibling or single_read_restart or correction_restart:
                updated = updated.replace("[wairu.protocol]\n", "[wairu.protocol]\nfocused_patch_repair_scope=false\n")
            if line_patch or case == "batch-anchor-restart":
                updated = updated.replace(f"revisioned_line_patches={str(line_catalog).lower()}",
                                          f"revisioned_line_patches={str(not line_catalog).lower()}")
            profile.write_text(updated)
            if read_restart:
                profile.write_text(profile.read_text().replace(
                    f"worker_feedback_guidance_after_bytes={int(projected_guidance)}",
                    f"worker_feedback_guidance_after_bytes={int(not projected_guidance)}",
                ))
            _, [batch], _ = cli("swarm", "list")
            _, recovery, _ = cli("swarm", "recovery", batch["id"])
            assert recovery["workers"][0]["retry_unknown"] is False
            if correction_restart:
                assert recovery["workers"][0]["action"] == "resume", recovery
                assert "saved argument correction" in recovery["workers"][0]["reason"], recovery
                assert (checkout / "other.txt").read_text() == other_text
                assert (checkout / "assigned.txt").read_text() == assigned_text
            if read_restart:
                code, _, error = cli("swarm", "steer", batch["id"], operator_notice, "--member", "1",
                                     "--generation", "1", "--parent", recovery["session_id"])
                assert code == 0, error
            if applied_drift:
                (checkout / "other.txt").write_text("Changed by the operator after the patch.\n")
            if single_drift:
                (checkout / "assigned.txt").write_text(assigned_text + "Changed during the interruption.\n")
            if reviewed:
                unrelated = checkout / "unrelated.txt"
                unrelated.write_text("Unadmitted content.\n")
                code, _, error = cli("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
                assert code == 2 and "checkout changed after admission" in error
                assert len(script.requests) == cut_step - phase_offset
                unrelated.unlink()
            args = ("swarm", "resume", batch["id"], "--member", "1", "--generation")
            if partial_twice:
                code, _, error = cli(*args, "1", cut="stopped")
                assert code == -signal.SIGKILL and len(script.requests) == cut_step - phase_offset, error
                if replaced_partial:
                    target = checkout / "other.txt"
                    saved = target.stat()
                    editor_file = target.with_suffix(".save")
                    editor_file.write_bytes(target.read_bytes())
                    editor_file.chmod(saved.st_mode & 0o7777)
                    editor_file.replace(target)
                    editor_inode = target.stat().st_ino
                    assert editor_inode != saved.st_ino
                _, recovery, _ = cli("swarm", "recovery", batch["id"])
                assert recovery["workers"][0]["retry_unknown"] is False, recovery
            code, result, error = cli(*args, "2" if partial_twice else "1")
        incomplete = applied_drift or replaced_partial or (partial_restart and not partial_twice)
        if single_drift:
            assert code == 2 and "checkout changed after admission" in error
            assert len(script.requests) == cut_step
            assert (checkout / "assigned.txt").read_text() == assigned_text + "Changed during the interruption.\n"
            assert (checkout / "other.txt").read_text() == other_text
            return
        assert code == (1 if incomplete or reject_incomplete else 0), error
        [member] = result["members"]
        if single_drop:
            assert member["state"] == "failed"
            assert (checkout / "other.txt").read_text() == other_text
            assert (checkout / "assigned.txt").read_text() == assigned_text
            journal = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
            with sqlite3.connect(journal) as db:
                assert db.execute("SELECT count(*) FROM events WHERE kind='approval.decided'").fetchone() == (0,)
            return
        if check_sibling:
            journal = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
            with sqlite3.connect(journal) as db:
                approvals = db.execute("SELECT json_extract(body, '$.call_id') FROM events WHERE kind='approval.decided'").fetchall()
            assert approvals == ([] if reject_sibling_drop else [("fixed",)])
            assert (origin / "sibling.txt").read_text() == sibling_text
            if reject_sibling_drop:
                assert member["state"] == "failed"
                for path in ("assigned.txt", "other.txt", "sibling.txt"):
                    assert (checkout / path).read_bytes() == (origin / path).read_bytes()
                return
            expected = sibling_text if unscoped_sibling else sibling_text.replace("still needs", "now has")
            assert (checkout / "sibling.txt").read_text() == expected
        if applied_drift:
            assert member["state"] == "failed"
            assert member["result"]["recovery_state"] == "worker_source_changed"
            assert len(script.requests) == cut_step - phase_offset
            assert (checkout / "other.txt").read_text() == "Changed by the operator after the patch.\n"
            assert (checkout / "assigned.txt").read_text().splitlines()[1] == "Updated anchor."
            assert (origin / "other.txt").read_text() == other_text
            return
        if replaced_partial:
            assert member["result"]["recovery_state"] == "worker_source_changed"
            assert len(script.requests) == cut_step - phase_offset
            assert target.stat().st_ino == editor_inode
        if partial_restart and incomplete:
            assert member["state"] == "failed"
            assert len(script.requests) == (5 if replaced_partial else 6) - phase_offset
            assert (checkout / "other.txt").read_text() == other_text.replace("Another file", "Updated file")
            assert (checkout / "assigned.txt").read_text() == assigned_text
            assert set(path.name for path in checkout.iterdir()) == {".git", "assigned.txt", "other.txt"}
            assert (origin / "assigned.txt").read_text() == assigned_text
            assert (origin / "other.txt").read_text() == other_text
            return
        if partial_twice:
            assert member["state"] == "completed" and len(script.requests) == 7 - phase_offset
            assert (checkout / "assigned.txt").read_text() == assigned_text.replace("Exact existing anchor.", "Updated anchor.")
            assert (checkout / "other.txt").read_text() == other_text.replace("Another file", "Updated file")
            journal = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
            with sqlite3.connect(journal) as db:
                approvals = db.execute("SELECT json_extract(body, '$.call_id') FROM events WHERE kind='approval.decided'").fetchall()
                results = db.execute("SELECT json_extract(body, '$.result.result.status') FROM events WHERE kind='tool.result' "
                                     "AND json_extract(body, '$.result.tool_name')='patch_files' AND json_extract(body, '$.executed')=1").fetchall()
            assert approvals == [("fixed",), ("finish-partial",)] and results == [("stopped",), ("applied",)]
            return
        complete = not disabled and not different_path and not unowned
        assert member["state"] == ("completed" if complete else "failed")
        expected_requests = 7 if correction_restart else 6 if complete else 5 if different_path else 4
        assert len(script.requests) == expected_requests - phase_offset
        assert (checkout / "assigned.txt").read_text().splitlines()[1] == (
            "Updated anchor." if complete else "Exact existing anchor."
        )
        if reviewed:
            from wairu.sessions.journal import SessionJournal

            assert (checkout / "assigned.txt").read_text().endswith(drift)
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [turn] = journal.streams(str(origin), "swarm-turn")
            events = list(journal.replay(str(origin), "swarm-turn", turn["id"]))
            [old_edit] = [row for row in events if row["kind"] == "tool.result" and row["body"]["result"]["call_id"] == "stale"]
            assert old_edit["body"]["executed"] is False
            assert all(row["body"].get("call_id") != "stale" for row in events if row["kind"] == "effect.started")
            assert [row["body"]["call_id"] for row in events if row["kind"] == "approval.decided"] == (
                ["stale", "fixed"] if complete else ["stale"]
            )
            failure = old_edit["body"]["result"]
            if complete:
                assert failure["focused_after_review"] and failure["focused_review_checkpoint"]["head"]
            else:
                assert failure["error_code"] == "stale_target" and "focused_after_review" not in failure
        assert (origin / "assigned.txt").read_text().splitlines()[1] == "Exact existing anchor."
        if ambiguous:
            assert (checkout / "assigned.txt").read_text().splitlines()[3] == "Exact existing anchor."
        assert (checkout / "other.txt").read_text() == (
            other_text.replace("Another file", "Updated file") if complete and batch_edit else other_text
        ) + (drift if multi_revision else "")
        assert (origin / "other.txt").read_text() == other_text
        if correction_restart:
            journal = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
            with sqlite3.connect(journal) as db:
                approvals = db.execute("SELECT json_extract(body, '$.call_id') FROM events WHERE kind='approval.decided'").fetchall()
                results = db.execute("SELECT json_extract(body, '$.result.call_id') FROM events WHERE kind='tool.result' "
                                     "AND json_extract(body, '$.executed')=1").fetchall()
            assert approvals == [("fixed",)]
            assert results == ([] if zero_opening else [("opening",)]) + [("reopened",), ("fixed",)]
        if read_restart:
            session = tmp_path / "sessions" / f"{member['result']['session_id']}.json"
            saved = json.loads(session.read_text())
            user_queries = [row["content"] for row in saved["messages"] if row["role"] == "user"]
            assert any("The one-time read is complete" in text for text in user_queries) != projected_guidance
            assert any("Update the second line of assigned.txt." in text for text in user_queries)
            assert sum(operator_notice in text for text in user_queries) == 1
            assert [message["state"] for message in member["messages"]] == ["delivered"]
            code, timeline, error = cli("swarm", "timeline", result["batch_id"])
            assert code == 0, error
            shifted = [row["feedback_guidance_bytes"] for row in timeline["worker_events"] if "feedback_guidance_bytes" in row]
            assert bool(shifted) == projected_guidance


@pytest.mark.parametrize("case", [
    "patch-result", "edit-written", "edit-replaced", "legacy-written", "patch-drift", "edit-admitted",
    "two-results", "two-last-written", "two-first-written", "two-first-result", "two-first-result-drift",
    "two-first-result-unpinned", "single-approved", "single-approved-two-cuts",
    "two-last-approved", "two-last-approved-drift",
])
def test_resume_lite_single_file_edits(tmp_path, case):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    origin = tmp_path / "origin"
    origin.mkdir()
    checkout = tmp_path / "writer"
    paths = ("first.txt", "second.txt") if case.startswith("two-") else ("first.txt",)
    before, after = b"original\n", b"updated\n"
    unpinned = case == "two-first-result-unpinned"
    replaced = case == "edit-replaced"
    approved = "-approved" in case
    two_cuts = case == "single-approved-two-cuts"
    pending_drift = case in {"two-first-result-drift", "two-last-approved-drift"}
    calls = []
    for index, path in enumerate(paths, 1):
        (origin / path).write_bytes(before)
        arguments = {"path": path, "expected_revision": byte_revision(before)}
        if index == 1 and not case.startswith("edit-"):
            name = "patch_file"
            arguments.update(old_string="original", new_string="updated")
        else:
            name = "edit_file"
            arguments["edits"] = [{"old": "original", "new": "updated"}]
        if (unpinned or approved) and index == len(paths):
            del arguments["expected_revision"]
        calls.append((f"edit-{index}", name, arguments))
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            if len(self.requests) == 1:
                catalog = {entry["function"]["name"] for entry in body["tools"]}
                assert all(name in catalog for _, name, _ in calls)
                return calls
            assert len(self.requests) == 2 and case not in {"patch-drift", "edit-admitted"} and not (
                pending_drift or two_cuts or replaced
            )
            for call_id, name, arguments in calls:
                [proposal, reply] = fixture.native_feedback(body["messages"], call_id)
                assert proposal == ("call", name)
                result = json.loads(reply[1])
                assert result["path"] == str(checkout / arguments["path"])
                assert result["revision"] == byte_revision(after)
                recovered_call = calls[0 if case == "two-first-written" else -1][0]
                assert (result.get("recovery") == "post_image_observed") == (
                    case.endswith("-written") and call_id == recovered_call
                )
            return "Verified the approved edits. GOAL_COMPLETE"

    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    with fixture.serve(script := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])

        def run(*args, cut=None):
            code, expired, out, err = fixture.invoke(host, [*flags[:2], *args], {**env, **(cut or {})}, origin, 60)
            assert not expired and not script.failures, (out, err, script.failures)
            return code, json.loads(out) if out else None, err.decode()

        owned = [entry for path in paths for entry in ("--owns", path)]
        code, assignment, error = run("worktree", "create", str(checkout), "--target", "main", *owned)
        assert code == 0, error
        if case.endswith("-written") or replaced:
            cut = {"CUT_SINGLE_EDIT_WRITE": "1" if case == "two-first-written" else str(len(calls))}
        elif case == "edit-admitted":
            cut = {"CUT_SINGLE_EDIT_ADMISSION": "1"}
        elif approved:
            cut = {"CUT_WORKTREE_APPROVAL": calls[-1][0]}
        elif case.startswith("two-first-result"):
            cut = {"CUT_SINGLE_EDIT_RESULT": calls[0][0]}
        else:
            cut = {"CUT_SINGLE_EDIT_RESULT": calls[-1][0]}
        if case == "legacy-written":
            cut["LEGACY_WORKER_PUBLICATION"] = "1"
        code, _, error = run("swarm", "run", "--task", "Update the assigned file contents.",
                             "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                             cut=cut)
        assert code == -signal.SIGKILL and len(script.requests) == 1, error
        if approved:
            assert (checkout / paths[-1]).read_bytes() == before
        code, [batch], error = run("swarm", "list")
        assert code == 0, error
        code, recovery, error = run("swarm", "recovery", batch["id"])
        assert code == 0, error
        assert recovery["workers"][0]["retry_unknown"] is unpinned, recovery
        if case == "patch-drift":
            (checkout / paths[0]).write_bytes(b"operator edit\n")
        if replaced:
            target = checkout / paths[0]
            same_bytes = target.with_suffix(".editor-save")
            assert target.read_bytes() == after
            installed = target.stat()
            same_bytes.write_bytes(after)
            same_bytes.chmod(installed.st_mode & 0o777)
            same_bytes.replace(target)
            editor_inode = target.stat().st_ino
            assert editor_inode != installed.st_ino
        if pending_drift:
            (checkout / paths[1]).write_bytes(b"operator edit\n")
        resume = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        if two_cuts:
            code, _, error = run(*resume, cut={"CUT_SINGLE_EDIT_ADMISSION": "1"})
            assert code == -signal.SIGKILL, error
            assert len(script.requests) == 1 and (checkout / paths[0]).read_bytes() == before
            resume = ("swarm", "resume", batch["id"], "--generation", "2", "--member", "1")
        if unpinned:
            assert any("--retry-unknown" in choice["command"] for choice in recovery["choices"])
            code, _, error = run(*resume)
            assert code == 2, error
            assert len(script.requests) == 1 and (checkout / "second.txt").read_bytes() == before
            resume += ("--retry-unknown",)
        code, result, error = run(*resume)
        [member] = result["members"]
        if case == "patch-drift":
            assert code == 1 and member["result"]["recovery_state"] == "worker_source_changed"
        elif pending_drift:
            assert code == 1 and member["result"]["recovery_state"] == "worker_source_changed"
        elif case == "edit-admitted" or two_cuts:
            assert code == 1 and member["result"]["recovery_state"] == "outcome_unknown"
            assert "approved post-image is absent" in member["result"]["error"]
        elif replaced:
            assert code == 1 and member["result"]["recovery_state"] == "outcome_unknown"
            assert "could not confirm that its staged file was installed" in member["result"]["error"]
            assert target.stat().st_ino == editor_inode
        else:
            assert code == 0 and member["state"] == "completed", (result, error)
        assert len(script.requests) == (1 if case in {"patch-drift", "edit-admitted"} or pending_drift or two_cuts or replaced else 2)
        expected = {"patch-drift": b"operator edit\n", "edit-admitted": before}.get(case, before if two_cuts else after)
        if pending_drift:
            assert [(checkout / path).read_bytes() for path in paths] == [after, b"operator edit\n"]
        else:
            assert all((checkout / path).read_bytes() == expected for path in paths)
        assert all((origin / path).read_bytes() == before for path in paths)

        with sqlite3.connect(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3") as db:
            effects, = db.execute(
                "SELECT count(*) FROM events WHERE kind='effect.started' AND json_type(body, '$.proof.path')='text'"
            ).fetchone()
            pinned, = db.execute(
                "SELECT count(*) FROM events WHERE kind='effect.started' AND json_extract(body, '$.proof.publication')=1"
            ).fetchone()
            assert pinned == (0 if case == "legacy-written" else effects)
            if approved:
                decisions, = db.execute(
                    "SELECT count(*) FROM events WHERE kind='approval.decided' AND json_extract(body, '$.call_id')=?",
                    (calls[-1][0],),
                ).fetchone()
                assert decisions == 1
        assert effects == len(calls) - int(pending_drift)


@pytest.mark.parametrize("case", [
    "read-first", "read-last", "batch-range", "write-before-result", "read-drift", "interrupted-write-read-drift", "budgeted",
    "trailing-line", "trailing-range", "trailing-drift", "trailing-cut-after-drift",
    "trailing-write", "trailing-write-range", "trailing-write-unapplied", "trailing-write-prior-drift",
    "trailing-write-two-cuts",
    "read-before-edit-cut", "read-before-edit-drift", "read-before-edit-budget",
])
def test_resume_a_mixed_read_and_edit_round(tmp_path, case):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_view import project_swarm_view, read_swarm_roster

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    before, after, source = b"original\n", b"updated\n", b"Reference for the edit.\n"
    (origin / "target.txt").write_bytes(before)
    (origin / "source.txt").write_bytes(source)
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")

    trailing = case.startswith("trailing-")
    trailing_write = case.startswith("trailing-write")
    batch_read = case in {"batch-range", "trailing-range", "trailing-write-range"}
    unapplied = case == "trailing-write-unapplied"
    prior_drift = case == "trailing-write-prior-drift"
    read_before_edit = case.startswith("read-before-edit-")
    read_path = "target.txt" if trailing or case == "read-last" else "source.txt"
    read = (("read", "read_file_ranges", {"ranges": [{"path": read_path, "offset": 1, "limit": 1}]})
            if batch_read else ("read", "read_file_lines", {"path": read_path}))
    edit = "edit", "patch_file", {"path": "target.txt", "old_string": "original", "new_string": "updated",
                                    "expected_revision": byte_revision(before)}
    if case == "trailing-write-range":
        edit = "edit", "edit_file", {"path": "target.txt", "edits": [{"old": "original", "new": "updated"}],
                                       "expected_revision": byte_revision(before)}
    calls = [edit, read] if read_path == "target.txt" else [read, edit]
    if prior_drift:
        calls.insert(0, ("source-read", "read_file_lines", {"path": "source.txt"}))
    target_drift = case in {"trailing-drift", "trailing-cut-after-drift"}
    drift = target_drift or prior_drift or case in {"read-drift", "interrupted-write-read-drift", "read-before-edit-drift"}
    interrupt_write = trailing_write or case in {"write-before-result", "interrupted-write-read-drift"}

    class Writer:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return calls
            assert not (drift or unapplied) and len(self.requests) == 2
            messages = body["messages"]
            replies = [row["tool_call_id"] for row in messages if row["role"] == "tool"]
            assert replies == [call_id for call_id, _, _ in calls]
            for call_id, name, _ in calls:
                proposal, reply = fixture.native_feedback(messages, call_id)
                payload = json.loads(reply[1])
                path = read_path if call_id == "read" else "target.txt"
                expected = after if path == "target.txt" else source
                if name == "read_file_ranges":
                    [payload] = payload["results"]
                assert proposal == ("call", name)
                assert payload["path"] == str(checkout / path)
                assert payload["revision"] == byte_revision(expected)
                if call_id == "read":
                    assert payload["lines"] == ["1|" + expected.decode().strip()]
                if interrupt_write and call_id == "edit":
                    assert payload["recovery"] == "post_image_observed"
            return "Verified the update and its source. GOAL_COMPLETE"

    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    with fixture.serve(script := Writer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        if batch_read:
            with Path(flags[1]).open("a") as profile:
                profile.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\nbatch_reads=true\n')

        def run(*args, cut=None, status=0):
            code, expired, out, err = fixture.invoke(host, [*flags[:2], *args], {**env, **(cut or {})}, origin, 65)
            assert code == status and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out) if out else None

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "target.txt")["assignment"]
        budget = None
        if case in {"budgeted", "trailing-range", "trailing-write-range", "read-before-edit-budget"}:
            budget = run("budget", "create", "--usd", "1", "--max-output-tokens", "320")["budget_id"]
        if case == "trailing-range":
            cut = {"CUT_LOCAL_READ_EFFECT": "read"}
        elif unapplied:
            cut = {"CUT_SINGLE_EDIT_ADMISSION": "1"}
        elif interrupt_write:
            cut = {"CUT_SINGLE_EDIT_WRITE": "1"}
        else:
            cut = {"CUT_SINGLE_EDIT_RESULT": "read" if read_before_edit else "edit" if trailing else calls[-1][0]}
        run("swarm", "run", "--task", "Update the target and check the source.", "--model", f"deepseek:{fixture.MODEL}",
            "--worktree", f"1={assignment}", *(("--budget", budget) if budget else ()), cut=cut, status=-signal.SIGKILL)
        initial_target = before if unapplied or read_before_edit else after
        assert len(script.requests) == 1 and (checkout / "target.txt").read_bytes() == initial_target
        [batch] = run("swarm", "list")
        recovery = run("swarm", "recovery", batch["id"])
        [worker] = recovery["workers"]
        assert worker["retry_unknown"] is False, recovery
        assert "next model request remains unsent" in worker["reason"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        roster = read_swarm_roster(journal, str(origin), batch["id"])
        view = project_swarm_view(batch["id"], roster)
        worker_id = f"{batch['id']}/1"
        assert view["retryable"][worker_id] == [1, False]
        assert next(row for row in view["nodes"] if row["id"] == worker_id)["state"] == "saved worktree feedback"
        resume = ("swarm", "resume", batch["id"], "--member", "1")
        generation = "1"
        if case == "trailing-drift":
            (checkout / "target.txt").write_bytes(b"operator edit\n")
        elif case == "trailing-cut-after-drift":
            run(*resume, "--generation", generation, status=-signal.SIGKILL,
                cut={"DRIFT_BEFORE_TRAILING_READ": "1", "CUT_SINGLE_EDIT_RESULT": "read"})
            generation = "2"
            assert len(script.requests) == 1
        elif case == "trailing-write-two-cuts":
            run(*resume, "--generation", generation, status=-signal.SIGKILL, cut={"CUT_SINGLE_EDIT_RESULT": "edit"})
            generation = "2"
            assert len(script.requests) == 1
        elif drift:
            (checkout / "source.txt").write_text("Changed since the original read.\n")
        stopped = drift or unapplied
        result = run(*resume, "--generation", generation, status=int(stopped))
        [member] = result["members"]
        assert len(script.requests) == (1 if stopped else 2)
        if drift:
            assert member["result"]["recovery_state"] == "worker_source_changed"
        elif unapplied:
            assert member["result"]["recovery_state"] == "outcome_unknown"
        else:
            assert member["state"] == "completed"
        expected_target = b"operator edit\n" if target_drift else before if unapplied or (read_before_edit and drift) else after
        assert (checkout / "target.txt").read_bytes() == expected_target
        assert (origin / "target.txt").read_bytes() == before

        [turn] = journal.streams(str(origin), "swarm-turn")
        events = journal.events(str(origin), "swarm-turn", turn["id"])
        assert sum(row["kind"] == "effect.started" and row["body"].get("call_id") == "edit" for row in events) == (
            0 if read_before_edit and drift else 1
        )
        assert not any(row["kind"] == "attempt.owner_retry" for row in events)
        if trailing:
            reads = [row for row in events if row["kind"] == "tool.result" and row["body"]["result"]["call_id"] == "read"]
            assert len(reads) == (0 if unapplied or prior_drift or case == "trailing-drift" else 1)
        if case == "trailing-range":
            assert sum(row["kind"] == "effect.started" and row["body"].get("call_id") == "read" for row in events) == 1
        if budget:
            charges = BudgetLedger(journal, str(origin)).status(budget, attempts=True)["attempts"]
            assert [charge["state"] for charge in charges] == ["settled", "settled"]


@pytest.mark.parametrize(("reason", "retry", "recover"), [
    ("Tool round limit reached before edit could be applied.", True, False),
    ("Tool round limit reached — the assigned patch still needs to be applied.", True, False),
    ("None — this is a tool-round cutoff, not a blocker; the next iteration should proceed.", True, False),
    ("not applicable — the remaining edits are straightforward within the owned files "
     "and can be executed in the next iteration.", True, False),
    ("Cannot confirm the repair in this response. Need file edit access to add the regression.", True, True),
    ("None of the required credentials is available.", False, False),
    ("Not applicable until the owner expands the write grant.", False, False),
    ("Not applicable — the owner still needs to expand the write grant.", False, False),
    ("An owner decision is required.", False, False),
], ids=["tool-limit", "tool-limit-with-dash", "tool-cutoff-without-blocker", "tool-cutoff-not-applicable",
        "recover-editor-claim", "missing-prerequisite", "conditional-not-applicable", "conflicting-not-applicable",
        "owner-blocker"])
def test_worktree_worker_continues_when_it_reports_the_host_tool_limit(tmp_path, reason, retry, recover):
    from benchmarks import replacement as fixture

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    writer = tmp_path / "writer"
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if fixture.native_feedback(messages, "edit"):
                return "The assigned file was edited. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "read"):
                if not body.get("tools"):
                    assert (writer / "source.txt").read_text() == "original\n"
                    return f"I inspected the source.\nNEEDS_ESCALATION: {reason}"
                if recover:
                    assert "The tools for your original worktree are available in this iteration." in messages[-1]["content"]
                return "edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "edited",
                    "expected_revision": json.loads(pair[-1][1])["revision"],
                }
            return "read", "read_file_lines", {"path": "source.txt"}

    script = Script()
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                         '\n[wairu.subagents]\nmax_tool_rounds_per_iteration=1\nmax_iterations_per_child=2\n')

        def command(args):
            code, expired, out, err = fixture.invoke(entry, ["--config", str(config), *args], env, origin, 60)
            assert not expired and code == 0, (out + err).decode(errors="replace")
            return json.loads(out)

        assignment = command(["worktree", "create", str(writer), "--target", "main", "--owns", "source.txt"])
        launch = ["swarm", "run", "--task", "Edit the assigned file.", "--model", f"deepseek:{fixture.MODEL}",
                  "--worktree", f"1={assignment['assignment']}", "--member-role", "1=wairu/subagents/roles/worktree-coder"]
        if recover:
            previous_host = (
                "import wairu.subagents as workers\n"
                "from wairu.cli.main import main\n"
                "workers.worker_requested_file_edit_access = lambda reason: False\n"
                "main()\n"
            )
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", previous_host, "--config", str(config), *launch], env, origin, 60,
            )
            assert not expired and code == 0, (out + err).decode(errors="replace")
            settled = json.loads(out)
            assert settled["members"][0]["result"]["error"] == "subagent requested escalation"
            assert len(script.requests) == 2
            roster = command(["swarm", "resume", settled["batch_id"], "--generation", "1", "--member", "1"])
            assert len(script.requests) == 4
        else:
            roster = command(launch)
    [member] = roster["members"]
    assert not script.failures
    assert member["state"] == ("completed" if retry else "failed")
    assert member["result"]["worktree_writes"] == int(retry)
    assert (writer / "source.txt").read_text() == ("edited\n" if retry else "original\n")
    assert (origin / "source.txt").read_text() == "original\n"


@pytest.mark.parametrize("recover_before_publication", [False, True])
def test_worktree_writer_keeps_batched_read_pages_in_a_verified_draft(tmp_path, recover_before_publication):
    from benchmarks import replacement as fixture

    origin, writer = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\ntwo\nthree\nfour\nfive\n")
    spec = origin / "specs/001-source"
    spec.mkdir(parents=True)
    (origin / ".specify").mkdir()
    (origin / ".specify/feature.json").write_text('{"feature_directory":"specs/001-source"}')
    (spec / "spec.md").write_text("# Source\nUse verified as the first line.\n")
    checklist = b"- [ ] T001 Batch the reads and fix the first line.\r\n- [ ] T002 Independent work.\r\n"
    (spec / "tasks.md").write_bytes(checklist)
    (tmp_path / "outside.txt").write_text("outside the assignment\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    cli = Path(sys.executable).with_name("wairu-next")
    if not cli.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    profile = tmp_path / "checks.toml"
    checker = "from pathlib import Path; assert Path('source.txt').read_text().splitlines()[0] == 'verified'"
    check_runs = tmp_path / "verifier-runs"
    if recover_before_publication:
        checker += f"; Path({str(check_runs)!r}).open('a').write('verified\\n')"
    profile.write_text('version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=10\n'
                       f'argv={json.dumps([sys.executable, "-B", "-c", checker])}\n')

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.council_packets = []

        def answer(self, body):
            messages = body["messages"]
            user = messages[-1]["content"]
            if isinstance(user, str) and user.startswith("{"):
                brief = json.loads(user)
                evidence = brief["review_evidence"]
                draft = evidence["draft"]
                if evidence["schema"] == "wairu.council.spec-draft.v1":
                    assert draft["assignment"]["task"]["id"] == "T001"
                    assert draft["assignment"]["sources"][0]["lines"] == ["Use verified as the first line."]
                else:
                    assert evidence["schema"] == "wairu.council.swarm-draft.v1"
                    assert "T001" in draft["assignment"] and "Use verified as the first line." in draft["assignment"]
                assert "+verified" in draft["diff"] and "LIVE_ONLY" not in user
                assert draft["verification"]["state"] == "passed" and not body.get("tools")
                self.council_packets.append(draft)
                return json.dumps({"choice": "approve", "rationale": "The first line matches the requirement.",
                                   "strongest_objection": "The check covers the first line only.",
                                   "verification": "Compare the remaining lines with the base."})
            if pair := fixture.native_feedback(messages, "edit"):
                assert json.loads(pair[-1][1])["draft_check"]["state"] == "passed"
                return "Verified the assigned edit. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "ranges"):
                first, denied, middle, last = json.loads(pair[-1][1])["results"]
                assert [page["lines"] for page in (first, middle, last)] == [
                    ["1|original"], ["3|three"], ["5|five"],
                ]
                assert "error" in denied and "outside the assignment" not in json.dumps(denied)
                assert first["revision"] == middle["revision"] == last["revision"]
                assert all(page["path"] == str(writer / "source.txt") for page in (first, middle, last))
                return "edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "verified",
                    "expected_revision": first["revision"],
                }
            assert "read_file_ranges" in {tool["function"]["name"] for tool in body["tools"]}
            return "ranges", "read_file_ranges", {"ranges": [
                {"path": "source.txt", "offset": 1, "limit": 1},
                {"path": "../outside.txt", "offset": 1, "limit": 1},
                {"path": "./source.txt", "offset": 3, "limit": 1},
                {"path": "source.txt", "offset": 5, "limit": 1},
            ]}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                         '\nbatch_reads=true\n[wairu.subagents]\n'
                         'allow_tools=["read_file_lines", "read_file_ranges", "patch_file"]\n')

        def run(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 70)
            assert not expired and code == 0 and not script.failures, (output, error, script.failures)
            return json.loads(output)

        board = run("spec", "board", "speckit", "--parent", "operator",
                    "--source", "T001=specs/001-source/spec.md:2-2", "--depends", "T002=T001")["board"]
        board_show = ("swarm", "board", "show", board, "--parent", "operator")
        assignment = run("worktree", "create", str(writer), "--target", "main", "--owns", "source.txt",
                         "--verifier-profile", str(profile))["assignment"]
        command = ("spec", "swarm", "speckit", "--task", "T001", "--model", f"deepseek:{fixture.MODEL}",
                   "--board", board, "--parent", "operator", "--worktree", f"T001={assignment}",
                   "--draft-check", "T001=candidate")
        if recover_before_publication:
            host = """
import json
import os
from pathlib import Path
from wairu.cli.main import next_main
from wairu.sessions.swarm_receipts import SwarmReceipts

record = SwarmReceipts.record
async def cut(self, command, kind, body, **kwargs):
    if kind == 'member.result' and body['result'].get('verified_draft'):
        Path('../retained-draft.json').write_text(json.dumps(body['result']))
        os._exit(74)
    return await record(self, command, kind, body, **kwargs)
SwarmReceipts.record = cut
next_main()
"""
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", host, *flags[:2], *command], env, origin, 70,
            )
            assert not expired and code == 74 and not script.failures, (output, error, script.failures)
            assert check_runs.read_text().splitlines() == ["verified"]
            from wairu.sessions.journal import SessionJournal

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [saved] = journal.streams(str(origin), "swarm")
            batch = saved["id"]
            configuration = config.read_text()
            config.write_text(configuration.replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
            try:
                recovery = run("swarm", "recovery", batch)
                assert recovery["choices"][0]["action"] == "settle"
                roster = run("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(recovery["through_seq"]))
            finally:
                config.write_text(configuration)
            assert roster["state"] == "completed"
            assert roster["members"][0]["result"] == json.loads((tmp_path / "retained-draft.json").read_text())
            assert check_runs.read_text().splitlines() == ["verified"]
        else:
            roster = run(*command)
        assert roster["spec_board"]["tasks"][0]["revision"] == 1
        assert len(script.requests) == 3
        args = ("council", "run", "--spec-draft", f"{roster['batch_id']}/1@1",
                "--seat", f"reader=deepseek:{fixture.MODEL}", "--seat", f"checker=deepseek:{fixture.MODEL}",
                "--max-rounds", "1")
        preview = run(*args, "--preview-roster")
        info = preview["evidence_preview"]["swarm"]["draft"]
        assert info["task_id"] == "T001" and "diff" not in info and "assignment" not in info
        assert info["board"] == {"id": board, **roster["spec_board"]["tasks"][0]}
        assert len(script.requests) == 3
        if recover_before_publication:
            return

        original_spec = (spec / "spec.md").read_bytes()
        writer_bytes = (writer / "source.txt").read_bytes()
        try:
            (spec / "spec.md").write_text("LIVE_ONLY spec content.\n")
            (writer / "source.txt").write_text("LIVE_ONLY checkout content.\n")
            result = run(*args, "--expect-evidence", preview["evidence_preview"]["sha256"])
            assert len(script.council_packets) == 2
            assert result["review_evidence"]["draft"]["verification"] == roster["members"][0]["result"]["verified_draft"]
            assert all(row["diff_sha256"] == info["diff_sha256"] for row in script.council_packets)
            draft_args = ("council", "run", "--swarm-draft", f"{roster['batch_id']}/1@1#{info['receipt']}",
                          "--seat", f"reviewer=deepseek:{fixture.MODEL}", "--seat", f"checker=deepseek:{fixture.MODEL}",
                          "--min-votes", "2", "--min-model-identities", "1", "--min-serving-routes", "1")
            inspected = run(*draft_args, "--preview-roster")
            summary = inspected["evidence_preview"]["swarm"]["draft"]
            assert summary == {key: info[key] for key in summary}
            assert "assignment" not in summary and "diff" not in summary
            assert len(script.council_packets) == 2
            review = run(*draft_args, "--expect-roster", inspected["roster_preview"]["sha256"],
                         "--expect-evidence", inspected["evidence_preview"]["sha256"])
            assert review["recommendation"] == "approve" and len(script.council_packets) == 4
            assert script.council_packets[-1]["diff_sha256"] == info["diff_sha256"]
            memo = run("council", "memo", review["council_id"], "--format", "json")
            assert memo["recorded_swarm_draft"] == {"batch_id": roster["batch_id"], **summary}
            inventory = run("council", "draft-files", draft_args[3])
            assert inventory["paths"] == ["source.txt"] and inventory["head"] == summary["head"]
            scoped = run(*draft_args, "--draft-path", "source.txt", "--cite", "reviewer=source.txt:1-1", "--preview-roster")
            evidence = scoped["evidence_preview"]
            assert evidence["swarm"]["draft"]["path_scope"] == {"selected": ["source.txt"], "omitted": []}
            assert evidence["sources"]["commit"] == summary["head"]
            assert evidence["sha256"] != inspected["evidence_preview"]["sha256"] and len(script.council_packets) == 4
        finally:
            (spec / "spec.md").write_bytes(original_spec)
            (writer / "source.txt").write_bytes(writer_bytes)

        def refuse(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 40)
            assert not expired and code == 2, (output, error)
            return json.loads(output)

        batch = roster["batch_id"]
        coordinate = f"{batch}/1@1"
        for selector, message in ((coordinate + "#99999", b"exact result receipt"), ("", b"writer selector")):
            command = ["council", "run", f"--swarm-draft={selector}", "--seat", f"reviewer=deepseek:{fixture.MODEL}",
                       "--seat", f"checker=deepseek:{fixture.MODEL}", "--preview-roster"]
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *command], env, origin, 40)
            assert not expired and code == 2 and message in error, (output, error)
            assert len(script.council_packets) == 4
        code, expired, output, error = fixture.invoke(cli, [*flags[:2], *draft_args, "--repair-only", "--preview-roster"],
                                                      env, origin, 40)
        assert not expired and code == 2 and b"no recorded failed draft" in error, (output, error)
        code, expired, output, error = fixture.invoke(cli, [*flags[:2], *draft_args, "--draft-path", "unknown.txt",
                                                              "--preview-roster"], env, origin, 40)
        assert not expired and code == 2 and b"'unknown.txt' is absent" in error, (output, error)
        assert len(script.council_packets) == 4
        reconcile = ("spec", "reconcile", coordinate)
        assert "settled Wairu landing" in refuse(*reconcile)["message"]
        assert (spec / "tasks.md").read_bytes() == checklist
        assert (origin / "source.txt").read_text().startswith("original\n")
        fixture.git(origin, "config", "user.name", "fixture")
        fixture.git(origin, "config", "user.email", "fixture@example.invalid")
        commit_args = ("swarm", "commit", batch, "1", "--generation", "1", "--json")
        commit_preview = run(*commit_args)
        committed = run(*commit_args, "--apply", commit_preview["sha256"])
        base, head = committed["source"]["checkpoint"]["head"], committed["head"]
        revision_args = ("--base", base, "--head", head)
        run("worktree", "verify-profile", assignment, *revision_args)
        approved = run("worktree", "review", assignment, *revision_args, "--reviewer", "fixture", "--decision", "approve")
        land = ("worktree", "land", assignment, str(approved["seq"]))
        landing = run(*land)
        assert run(*land, "--apply", landing["digest"])["state"] == "integrated"

        (origin / "disjoint.txt").write_text("A later, disjoint change.\n")
        fixture.git(origin, "add", "disjoint.txt")
        fixture.git(origin, "commit", "-qm", "Disjoint follow-up")
        plan = run(*reconcile)
        assert plan["landing"]["digest"] == landing["digest"] and plan["source"]["task_id"] == "T001"
        assert (spec / "tasks.md").read_bytes() == checklist
        assert refuse(*reconcile, "--apply", "0" * 64)["code"] == "plan_changed"
        (origin / "source.txt").write_text("Changed the landed path.\n")
        try:
            assert "reviewed path" in refuse(*reconcile, "--apply", plan["sha256"])["message"]
        finally:
            (origin / "source.txt").write_bytes(writer_bytes)
        assert (spec / "tasks.md").read_bytes() == checklist

        cut_program = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal

append = SessionJournal.append
def cut(self, **kwargs):
    if kwargs.get("kind") == "spec.task_reconciliation_settled":
        os.kill(os.getpid(), signal.SIGKILL)
    return append(self, **kwargs)

SessionJournal.append = cut
main()
"""
        apply = (*reconcile, "--apply", plan["sha256"])
        code, expired, output, error = fixture.invoke(
            Path(sys.executable), ["-B", "-c", cut_program, *flags[:2], *apply], env, origin, 55,
        )
        assert not expired and code == -signal.SIGKILL, (output, error)
        assert (spec / "tasks.md").read_bytes() == checklist.replace(b"[ ] T001", b"[x] T001")
        delivered = run(*apply)
        assert delivered["state"] == "reconciled" and delivered["target_head"] != head
        assert run(*apply) == delivered

        [first, second] = run(*board_show)["tasks"]
        assert first["ready"] and not second["ready"] and second["blocked_by"] == ["T001"]
        complete = ("spec", "board-complete", board, delivered["sha256"], "--parent", "operator", "--revision")
        assert "at revision 1" in refuse(*complete, "2")["message"]
        (spec / "tasks.md").write_bytes(checklist)
        try:
            assert refuse(*complete, "1")["code"] == "task_changed"
        finally:
            (spec / "tasks.md").write_bytes(checklist.replace(b"[ ] T001", b"[x] T001"))
        completion = run(*complete, "1")
        assert not completion["reused"]
        [first, second] = run(*board_show)["tasks"]
        assert first == completion["task"] and first["state"] == "completed" and first["revision"] == 2
        assert first["decision"]["reconciliation"]["sha256"] == delivered["sha256"]
        assert second["ready"] and not second["blocked_by"]
        assert run(*complete, "1") == {**completion, "reused": True}

    [member] = roster["members"]
    assert member["state"] == "completed" and member["result"]["worktree_writes"] == 1
    assert member["result"]["verified_draft"]["state"] == "passed"
    assert len(script.requests) == 3 + len(script.council_packets) == 7
    assert (origin / "source.txt").read_text().startswith("verified\n")
    assert (writer / "source.txt").read_text().startswith("verified\n")
    database = Path(env["XDG_DATA_HOME"]) / "wairu" / "journal" / "sessions.sqlite3"
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as journal:
        [row] = journal.execute(
            "SELECT body FROM events WHERE kind='tool.result' AND json_extract(body,'$.result.tool_name')=?",
            ("read_file_ranges",),
        ).fetchall()
        metered = journal.execute(
            "SELECT body FROM events WHERE kind='attempt.settled' AND json_extract(body,'$.model_usage.source')=?",
            ("provider-reported",),
        ).fetchall()
    receipt = json.loads(row[0])["result"]
    assert receipt["compact_range_feedback"] and receipt["classify_source_ranges"]
    assert len(metered) == 3
    for raw, in metered:
        settled = json.loads(raw)
        native = settled["model_usage"]["fields"]
        measured = settled["worker_usage"]
        assert native["completion_tokens"] == measured["completion_tokens"] == 5
        assert native["prompt_tokens"] == measured["prompt_tokens"] == 20
        assert measured["total_tokens"] == 25


@pytest.mark.parametrize("case", [
    "restart", "steered", "exhausted", "disabled", "failed-check", "tool-offer", "follow-cutoff",
    "guarded-restart", "guarded-tool-restart", "guarded-tool-drift", "guarded-tool-exhausted",
    "host-restart", "host-close", "host-no-retry-restart", "guarded-tool-host-restart", "guarded-tool-host-drift", "host-steered",
    "host-failed-check", "host-missing-file", "host-publish-before", "guarded-tool-host-publish-after",
])
def test_checked_writer_retries_only_the_truncated_summary(tmp_path, monkeypatch, case):
    from benchmarks import replacement as fixture

    guarded = case.startswith("guarded-")
    clipped_tool = case.startswith("guarded-tool-")
    host_policy = "host-" in case
    archive_failure = case.rsplit("-", 1)[-1] if "-publish-" in case else None
    host_completed = bool(archive_failure) or case in {
        "host-restart", "host-close", "host-no-retry-restart", "guarded-tool-host-restart",
    }
    steered = case in {"steered", "host-steered"}
    drifted = case.endswith("drift")
    missing_file = case == "host-missing-file"
    if guarded:
        from llmcore import LLMCore

        if not hasattr(LLMCore, "can_recover_guarded_tool_cutoff"):
            pytest.skip("Installed llmcore predates guarded DeepSeek tool cutoff receipts")
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "base.txt").write_text("base\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    host = tmp_path / "host"
    archive_fault = r"""
from llmcore import LLMCore
from llmcore.exceptions import StorageUnavailableError

original_import = LLMCore.import_session
original_create = LLMCore.create

async def import_session(self, *args, **kwargs):
    metadata = kwargs.get("destination_metadata") or {}
    if metadata.get("schema") != "wairu.swarm.verified-lite-cutoff-transcript.v1":
        return await original_import(self, *args, **kwargs)
    stage = os.environ.get("FIXTURE_TRANSCRIPT_UNAVAILABLE")
    if stage == "reopen":
        raise AssertionError("Recovery tried to import an already committed transcript")
    if stage == "before":
        raise StorageUnavailableError("fixture")
    ident = await original_import(self, *args, **kwargs)
    if stage == "after":
        raise StorageUnavailableError("fixture")
    return ident

LLMCore.import_session = import_session

async def create_session_store(cls, *args, **kwargs):
    if os.environ.get("FIXTURE_SESSIONS_ONLY"):
        assert kwargs.get("startup_providers") == ()
        assert kwargs.get("require_default_provider") is False
    return await original_create(*args, **kwargs)

LLMCore.create = classmethod(create_session_store)

if os.environ.get("FIXTURE_DRAFT_CHANGED_AT_PUBLICATION"):
    from pathlib import Path
    from wairu.sessions import swarm_offline_settlement

    original_settle = swarm_offline_settlement.commit_offline_swarm_settlement

    def settle_changed_draft(*args, **kwargs):
        Path(os.environ["FIXTURE_DRAFT_CHANGED_AT_PUBLICATION"]).write_text("owner edit\n")
        return original_settle(*args, **kwargs)

    swarm_offline_settlement.commit_offline_swarm_settlement = settle_changed_draft
"""
    host.write_text(f"#!{sys.executable}\n" + (HOST.replace("\nmain()", archive_fault + "\nmain()") if archive_failure else HOST))
    host.chmod(0o700)

    truncated = "An incomplete reply. GOAL_COMPLETE"
    clip_id = "clipped-duplicate-edit"
    steering = "Confirm the existing check result in a fresh reply."
    failed_check = case in {"failed-check", "follow-cutoff", "host-failed-check"}
    original_completion = fixture.completion
    command_timeout = 180

    def completion(body, answer):
        clipped = isinstance(answer, tuple) and answer[0] == clip_id
        kind, payload = original_completion(body, answer, fragment_tools=clipped)
        if answer == truncated:
            assert (kind == "text/event-stream") is guarded and '"finish_reason": "stop"' in payload
            payload = payload.replace('"finish_reason": "stop"', '"finish_reason": "length"')
        if clipped:
            prefix, tail, terminal = payload.split("\n\n", 2)
            assert kind == "text/event-stream" and '"arguments"' in tail and '"finish_reason": "tool_calls"' in terminal
            payload = prefix + "\n\n" + terminal.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
        if isinstance(answer, tuple) and answer[0] == "duplicate-edit":
            reply = json.loads(payload)
            reply["choices"][0]["message"]["content"] = "An unadvertised edit. GOAL_COMPLETE"
            payload = json.dumps(reply)
        return kind, payload

    monkeypatch.setattr(fixture, "completion", completion)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if "Confirm the saved native edit." in messages[-1]["content"]:
                assert fixture.native_feedback(messages, "edit")
                assert any(message.get("role") == "assistant" and "named draft check `sdk-values` passed"
                           in (message.get("content") or "") for message in messages)
                return "The archived edit is verified. GOAL_COMPLETE"
            if case == "follow-cutoff" and len(self.requests) == 1:
                return "Inspected the assignment. GOAL_COMPLETE"
            proposal = {"path": "assigned.txt", "old_string": "", "new_string": "verified output\n",
                        "expected_revision": "absent"}
            if "previous answer was cut off" in messages[-1]["content"]:
                assert not body.get("tools") and not failed_check and case != "disabled"
                assert clip_id not in json.dumps(messages)
                assert steering not in messages[-1]["content"]
                assert "sdk-values passed after your edit" in messages[-1]["content"]
                assert fixture.native_feedback(messages, "edit")
                if case == "tool-offer":
                    return "duplicate-edit", "patch_file", proposal
                return truncated if case.endswith("exhausted") else "The verified edit is ready. GOAL_COMPLETE"
            if steering in messages[-1]["content"]:
                assert steered and body.get("tools")
                return "The existing check passed. GOAL_COMPLETE"
            if edit := fixture.native_feedback(messages, "edit"):
                assert json.loads(edit[-1][1])["draft_check"]["state"] == ("failed" if failed_check else "passed")
                if clipped_tool:
                    assert body.get("tools")
                    return clip_id, "patch_file", proposal
                return truncated
            return "edit", "patch_file", proposal

    script = Script()
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        retry_setting = "false" if case in {"disabled", "host-no-retry-restart"} else "true"
        iterations = 2 if steered else 1
        config.write_text(config.read_text().replace('tool_loop="coding"',
                                                     f'tool_loop="coding"\nchecked_draft_summary_retry={retry_setting}\n'
                                                     f'finish_after_verified_lite_cutoff={str(host_policy).lower()}') +
                          f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                          f'\n[wairu.subagents]\nmax_iterations_per_child={iterations}\n'
                          f'max_tool_rounds_per_iteration={2 if clipped_tool else 1}\n')
        checks = tmp_path / "checks.toml"
        check_log = tmp_path / "check.log"
        code = f"from pathlib import Path\nwith Path({str(check_log)!r}).open('a') as log: log.write('checked\\n')\n"
        code += "assert Path('assigned.txt').read_text() == " + repr("incorrect" if failed_check else "verified output\n")
        checks.write_text('version=1\n[[checks]]\nname="sdk-values"\ntimeout_seconds=25\n'
                          f'argv={json.dumps([sys.executable, "-B", "-c", code])}\n')

        def command(*args, expected=0, extra_env=None):
            code, expired, out, err = fixture.invoke(
                host, ["--config", str(config), *args], {**env, **(extra_env or {})}, origin, command_timeout,
            )
            assert not expired and code == expected, (out + err).decode(errors="replace")
            return json.loads(out)

        extra_ownership = ("--owns", "second.txt") if missing_file else ()
        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "assigned.txt", *extra_ownership,
                             "--require-verification", "--verifier-profile", str(checks))["assignment"]
        launch = ("swarm", "run", "--task", "Write assigned.txt.", "--model", f"deepseek:{fixture.MODEL}",
                  "--worktree", f"1={assignment}", "--require-edit", "1", "--draft-check", "1=sdk-values")
        if guarded or host_policy:
            launch += ("--require-edit-path", "1=assigned.txt")
        if missing_file:
            launch += ("--require-edit-path", "1=second.txt")
        if guarded:
            budget = command("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
            launch += ("--budget", budget)
        if case.endswith(("restart", "drift")) or steered or case == "host-close":
            cut = {
                "host-close": "CUT_VERIFIED_LITE_CLOSE", "host-no-retry-restart": "CUT_BUFFERED_LENGTH",
            }.get(case, "CUT_CHECKED_SUMMARY")
            code, expired, out, err = fixture.invoke(
                host, ["--config", str(config), *launch], {**env, cut: "1"}, origin, command_timeout,
            )
            assert not expired and code == -signal.SIGKILL, (out + err).decode(errors="replace")
            assert len(script.requests) == 2 and check_log.read_text().splitlines() == ["checked"]
            if guarded:
                saved_charges = command("budget", "show", budget, "--attempts")["attempts"]
                assert len(saved_charges) == 2 and all(row["state"] == "settled" for row in saved_charges)
            config.write_text(config.read_text()
                              .replace("checked_draft_summary_retry=true", "checked_draft_summary_retry=false")
                              .replace("finish_after_verified_lite_cutoff=true", "finish_after_verified_lite_cutoff=false"))
            [batch] = command("swarm", "list")
            [recovery] = command("swarm", "recovery", batch["id"])["workers"]
            assert recovery["retry_unknown"] is False
            if guarded or case == "host-no-retry-restart":
                expected_reason = "saved draft" if host_policy else "summary"
                assert recovery["action"] == "resume" and expected_reason in recovery["reason"]
            if steered:
                existing = command("swarm", "status", batch["id"])
                command("swarm", "steer", batch["id"], steering, "--member", "1", "--generation", "1",
                        "--parent", existing["session_id"])
            if drifted:
                (checkout / "assigned.txt").write_text("owner edit\n")
            report = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1",
                             expected=1 if drifted else 0)
        elif archive_failure:
            unavailable = command(*launch, extra_env={"FIXTURE_TRANSCRIPT_UNAVAILABLE": archive_failure})
            [waiting] = unavailable["members"]
            assert unavailable["state"] == "open" and waiting["state"] == "started"
            assert waiting["saved_lite_cutoff"] and "result" not in waiting
            assert len(script.requests) == 2 and check_log.read_text().splitlines() == ["checked"]
            batch = unavailable["batch_id"]
            inspection = command("swarm", "recovery", batch)
            [recovery] = inspection["workers"]
            assert recovery["action"] == "settle" and not recovery["retry_unknown"] and "offline" in recovery["reason"]
            if archive_failure == "before":
                from importlib.util import find_spec

                from tests.unit.test_avui_app import run_terminal_case

                profile = config.read_bytes()
                lookup = f"/swarm recovery {batch}"
                reason = "The worker finished and its delivery is pending."
                classic = subprocess.run(
                    [str(Path(sys.executable).with_name("wairu")), "--config", str(config)],
                    cwd=origin, env={**env, "COLUMNS": "80"}, input=f"{lookup}\n/quit\n",
                    text=True, capture_output=True, timeout=25,
                )
                assert classic.returncode == 0 and reason in " ".join(classic.stdout.split()), classic.stderr
                if find_spec("avui") is not None:
                    terminal_env = {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
                    terminal_env.pop("NO_COLOR", None)
                    draft = b"Review the sealed check"
                    run_terminal_case(
                        [str(Path(sys.executable).with_name("wairu-next")), "--config", str(config)],
                        terminal_env,
                        [("Enter sends", f"{lookup}\r".encode()),
                         (reason, draft + b"\x1bv"),
                         (("FAROL", draft.decode()), b"\x7f" * len(draft) + b"/quit\r")],
                        cwd=origin, dimensions=(24, 80), visible=True, line_input=False,
                    )
                assert config.read_bytes() == profile and len(script.requests) == 2
            if guarded:
                saved_charges = command("budget", "show", budget, "--attempts")["attempts"]
            config.write_text(config.read_text().replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
            offline_env = {"FIXTURE_SESSIONS_ONLY": "1"}
            if archive_failure == "after":
                offline_env["FIXTURE_TRANSCRIPT_UNAVAILABLE"] = "reopen"
            resume = ("swarm", "resume", batch, "--generation", "1")
            settle = (*resume, "--settle", "--at", str(inspection["through_seq"]))
            if archive_failure == "before":
                target = checkout / "assigned.txt"
                status, expired, out, err = fixture.invoke(
                    host, ["--config", str(config), *settle],
                    {**env, **offline_env, "FIXTURE_DRAFT_CHANGED_AT_PUBLICATION": str(target)}, origin, command_timeout,
                )
                assert not expired and status == 2, (out + err).decode(errors="replace")
                assert target.read_text() == "owner edit\n" and len(script.requests) == 2
                retained = command("swarm", "status", batch)
                assert retained["through_seq"] == inspection["through_seq"]
                assert retained["members"][0]["retained_completion"] and "result" not in retained["members"][0]
                target.write_text("verified output\n")
            report = command(*(resume if archive_failure == "after" else settle), extra_env=offline_env)
            [delivered] = report["members"]
            assert report["state"] == "completed" and report["generation"] == 1
            assert delivered["stream_origin"] == waiting["stream_origin"]
            assert command(*settle, extra_env=offline_env) == report
        elif case == "follow-cutoff":
            seed = command("swarm", "run", "--task", "Inspect the assignment.", "--model", f"deepseek:{fixture.MODEL}",
                           "--worktree", f"1={assignment}")
            [member] = seed["members"]
            assert member["state"] == "completed"
            report = command("swarm", "follow", member["agent_id"], "Write assigned.txt.", "--require-edit",
                             "--draft-check", "sdk-values")
            assert report["members"][0]["agent_id"] == member["agent_id"]
        else:
            report = command(*launch)
        result = report["members"][0]["result"]
        if drifted:
            assert not result["ok"] and "draft_check_changed" in result["error"]
            assert len(script.requests) == 2 and not script.failures
            assert (checkout / "assigned.txt").read_text() == "owner edit\n"
            assert check_log.read_text().splitlines() == ["checked"]
            assert command("budget", "show", budget, "--attempts")["attempts"] == saved_charges
            return
        retried = not host_completed and (guarded or steered or missing_file or case in {"restart", "exhausted", "tool-offer"})
        assert len(script.requests) == 2 + int(retried) + int(steered) + int(case == "follow-cutoff")
        assert not script.failures
        assert result["iterations"] == iterations and result["worktree_writes"] == 1
        assert check_log.read_text().splitlines() == ["checked"]
        assert (checkout / "assigned.txt").read_text() == "verified output\n"
        assert not (origin / "assigned.txt").exists()
        timeline = command("swarm", "timeline", report["batch_id"], "--member", "1")
        followups = [row for row in timeline["worker_events"] if row.get("worker_synthesis") == "checked_draft_summary"]
        assert len(followups) == int(retried)
        verified_cutoffs = [row for row in timeline["worker_events"] if row.get("lite_verified_draft_cutoff")]
        assert len(verified_cutoffs) == int(host_completed)
        if guarded:
            charges = command("budget", "show", budget, "--attempts")["attempts"]
            assert len(charges) == 2 + int(retried) and all(row["state"] == "settled" for row in charges)
            if case.endswith("restart") or archive_failure:
                by_id = {row["id"]: row for row in charges}
                assert all(by_id[row["id"]] == row for row in saved_charges)
            assert clip_id not in json.dumps(timeline)
        if host_completed:
            [close] = verified_cutoffs
            assert result["ok"] and result["verified_draft"]["state"] == "passed"
            assert close["verified_draft_completion"]["run"] == result["verified_draft"]["run"]
            assert result["summary"] == "Wairu verified the required file edits. The named draft check `sdk-values` passed."
            assert not result.get("output_truncated")
            assert result["lite_verified_draft_cutoff"] is True
            assert result["transcript"]["session_id"] == result["session_id"]
            if case == "host-close":
                from tests.unit.test_avui_app import run_terminal_case

                config_before = config.read_bytes()
                lookup = f"/swarm timeline {report['batch_id']} --member 1"
                receipt = "Completed from passing draft check"
                classic = subprocess.run(
                    [str(Path(sys.executable).with_name("wairu")), "--config", str(config)],
                    cwd=origin, env={**env, "COLUMNS": "80"}, input=f"{lookup}\n/quit\n",
                    text=True, capture_output=True, timeout=25,
                )
                assert classic.returncode == 0, classic.stderr
                classic_text = " ".join(classic.stdout.split())
                assert receipt in classic_text and "after output cutoff" in classic_text

                import importlib.util

                if importlib.util.find_spec("avui") is not None:
                    row = len(timeline["captures"]) + len(timeline["batch_events"]) + timeline["worker_events"].index(close)
                    terminal_env = {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
                    terminal_env.pop("NO_COLOR", None)
                    run_terminal_case(
                        [str(Path(sys.executable).with_name("wairu-next")), "--config", str(config)],
                        terminal_env,
                        [("Enter sends", f"{lookup}\r".encode()),
                         ("Swarm timeline · member 1", b"\x1b[B" * row + b"\r"),
                         (receipt, b"\x1b"), ("Enter sends", b"/quit\r")],
                        cwd=origin, dimensions=(24, 80), visible=True, line_input=False,
                    )
                assert config.read_bytes() == config_before
                assert len(script.requests) == 2
                [worker] = report["members"]
                followed = command("swarm", "follow", worker["agent_id"], "Confirm the saved native edit.")
                [follow] = followed["members"]
                assert follow["result"]["ok"] and follow["result"]["worktree_writes"] == 0
                assert follow["result"]["summary"] == "The archived edit is verified."
                assert len(script.requests) == 3 and check_log.read_text().splitlines() == ["checked"]
        elif case.endswith("restart") or steered:
            assert result["ok"] and result["verified_draft"]["state"] == "passed"
            assert result["summary"] == ("The existing check passed." if steered else "The verified edit is ready.")
            assert not result.get("output_truncated")
        elif missing_file:
            assert not result["ok"] and result["required_edits"]["missing"] == ["second.txt"]
            assert not (checkout / "second.txt").exists()
        else:
            assert not result["ok"] and "verified_draft" not in result
            if failed_check:
                assert result["failed_draft"]["failure"]["state"] == "failed"
            else:
                assert result["incomplete_draft"]["verification"]["state"] == "passed"
            if case != "tool-offer":
                assert result["output_truncated"] is True


@pytest.mark.parametrize("mode", ["before", "after", "batch", "authority-changed"])
def test_worktree_file_admission_recovers_only_its_original_approved_write(tmp_path, mode):
    from benchmarks import replacement as fixture

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "source")
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    marker, checked = tmp_path / "injected", tmp_path / "checked"
    check = (
        "from pathlib import Path\n"
        "assert Path('assigned.txt').read_text() == 'verified\\n'\n"
        + ("assert Path('other.txt').read_text() == 'second\\n'\n" if mode == "batch" else "")
        + f"with Path({str(checked)!r}).open('a') as log: log.write('checked\\n')"
    )
    profile = tmp_path / "checks.toml"
    profile.write_text(f'version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=25\n'
                       f'argv={json.dumps([sys.executable, "-B", "-c", check])}\n')

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                if mode == "batch":
                    return "write", "patch_files", {"files": [
                        {"path": "assigned.txt", "expected_revision": "absent", "content": "verified\n"},
                        {"path": "other.txt", "expected_revision": "absent", "content": "second\n"},
                    ]}
                return "write", "patch_file", {
                    "path": "assigned.txt", "old_string": "", "new_string": "verified\n", "expected_revision": "absent",
                }
            assert len(self.requests) == 2 and mode != "authority-changed"
            [_, result] = fixture.native_feedback(body["messages"], "write")
            assert json.loads(result[1])["draft_check"]["state"] == "passed"
            return "The verified edit is ready. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(BUSY_FILE_ADMISSION=mode, WAIRU_FILE_BUSY_MARKER=str(marker))
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')

        def command(*args):
            code, expired, stdout, stderr = fixture.invoke(host, [*flags[:2], *args], env, origin, 90)
            assert code == 0 and not expired and not script.failures, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout)

        owns = ["--owns", "assigned.txt"] + (["--owns", "other.txt"] if mode == "batch" else [])
        assignment = command("worktree", "create", str(checkout), "--target", "main", *owns,
                             "--require-verification", "--verifier-profile", str(profile))["assignment"]
        report = command("swarm", "run", "--task", "Write the assigned files.", "--model", f"deepseek:{fixture.MODEL}",
                         "--worktree", f"1={assignment}", "--draft-check", "1=candidate", "--require-edit", "1")
        [member] = report["members"]
        result = member["result"]
        assert marker.is_file()
        assert not (origin / "assigned.txt").exists()
        journal = Path(env["XDG_DATA_HOME"]) / "wairu/journal/sessions.sqlite3"
        with sqlite3.connect(journal) as db:
            assert db.execute("SELECT count(*) FROM events WHERE kind='effect.started'").fetchone()[0] == 1
        if mode == "authority-changed":
            assert member["state"] == "failed" and result["recovery_state"] == "file_admission_unavailable"
            assert result.get("worktree_writes", 0) == 0
            assert not (checkout / "assigned.txt").exists() and not checked.exists()
            assert len(script.requests) == 1
        else:
            assert member["state"] == "completed" and result["verified_draft"]["state"] == "passed"
            assert result["worktree_writes"] == 1 and checked.read_text() == "checked\n"
            assert (checkout / "assigned.txt").read_text() == "verified\n"
            assert len(script.requests) == 2


@pytest.mark.parametrize("boundary", ["single-stop-first", "group-stop-first", "single-install-first", "group-install-first"])
def test_managed_file_install_and_operator_stop_share_the_publication_boundary(tmp_path, boundary):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.patch_undo import PatchUndo

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    filenames = ("first.txt", "second.txt")
    for name in filenames:
        (origin / name).write_text("original\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    revision = byte_revision(b"original\n")
    install_first = boundary.endswith("install-first")
    grouped = boundary.startswith("group")

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert len(self.requests) == 1
            if boundary.startswith("single"):
                return "write", "patch_file", {"path": filenames[0], "expected_revision": revision,
                                               "old_string": "original", "new_string": "edited"}
            return "write", "patch_files", {"files": [
                {"path": name, "expected_revision": revision, "edits": [{"old": "original", "new": "edited"}]}
                for name in filenames
            ]}

    writer_gate = """
import os
import time
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins import patch_files

gates = Path(os.environ['WAIRU_TEST_INSTALL_GATES'])
install_first = os.environ['WAIRU_TEST_INSTALL_ORDER'].endswith('install-first')

def wait_for(name):
    until = time.monotonic() + 45
    while not (gates / name).exists():
        if time.monotonic() >= until:
            raise AssertionError(name)
        time.sleep(0.01)

original_publish = patch_files._Target.publish
original_replace = patch_files.os.replace

def replace_file(source, dest, *args, **kwargs):
    if Path(source).name.startswith('.wairu-patch-') and Path(dest).name == 'first.txt':
        (gates / 'writer-ready').touch()
        wait_for('release-install')
    return original_replace(source, dest, *args, **kwargs)

def publish(self, staged, *, create):
    if self.path.name != 'first.txt':
        return original_publish(self, staged, create=create)
    if not install_first:
        (gates / 'writer-ready').touch()
        wait_for('release-install')
    original_publish(self, staged, create=create)
    if install_first:
        (gates / 'file-published').touch()
        wait_for('release-writer')
        os._exit(74)

patch_files._Target.publish = publish
if install_first:
    patch_files.os.replace = replace_file
main()
"""
    stop_gate = """
import os
from contextlib import contextmanager
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions import swarm_control

original = swarm_control._stop_transaction
@contextmanager
def observe_stop(journal):
    Path(os.environ['WAIRU_TEST_INSTALL_GATES'], 'stop-ready').touch()
    with original(journal) as admitted:
        yield admitted

swarm_control._stop_transaction = observe_stop
main()
"""
    script = Writer()
    cli = Path(sys.executable).with_name("wairu")
    with fixture.serve(script) as endpoint, ThreadPoolExecutor(max_workers=2) as pool:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        env.update(WAIRU_TEST_INSTALL_GATES=str(tmp_path), WAIRU_TEST_INSTALL_ORDER=boundary)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def run(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 55)
            assert code == 0 and not expired, (output, error)
            return json.loads(output)

        def wait_for(name):
            deadline = time.monotonic() + 40
            while not (tmp_path / name).exists() and time.monotonic() < deadline:
                time.sleep(0.025)
            assert (tmp_path / name).exists(), name

        assignment = run("worktree", "create", str(checkout), "--target", "main",
                         "--owns", filenames[0], "--owns", filenames[1])["assignment"]
        writer = pool.submit(fixture.invoke, sys.executable, [
            "-B", "-c", writer_gate, *flags[:2], "swarm", "run", "--task", "Edit the assigned source.",
            "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}",
        ], env, origin, 85)
        try:
            wait_for("writer-ready")
            [batch] = run("swarm", "list")
            stopping = pool.submit(fixture.invoke, sys.executable, [
                "-B", "-c", stop_gate, *flags[:2], "swarm", "stop", batch["id"], "--generation", "1", "--member", "1",
            ], env, origin, 55)
            wait_for("stop-ready")
            if install_first:
                with sqlite3.connect(journal.path, timeout=0) as db:
                    with pytest.raises(sqlite3.OperationalError, match="locked"):
                        db.execute("BEGIN IMMEDIATE")
                assert not stopping.done()
                assert all((checkout / name).read_text() == "original\n" for name in filenames)
                (tmp_path / "release-install").touch()
                wait_for("file-published")
            stopped, expired, output, error = stopping.result(timeout=55)
            assert (stopped, expired) == (0, False), (output, error)
            if install_first:
                active = run("swarm", "recovery", batch["id"], "--member", "1")
                [member] = active["workers"]
                assert "coordinator_active" in active["blockers"]
                assert member["state"] == "stop_requested" and "file_observations" not in member
        finally:
            (tmp_path / "release-install").touch()
            (tmp_path / "release-writer").touch()
        code, expired, output, error = writer.result(timeout=85)
        assert not expired and not script.failures and len(script.requests) == 1, (output, error, script.failures)
        assert all((origin / name).read_text() == "original\n" for name in filenames)
        assert (checkout / filenames[1]).read_text() == "original\n"
        if install_first:
            assert code == 74 and (checkout / filenames[0]).read_text() == "edited\n"
            [stream] = journal.streams(str(origin), "swarm-turn")
            events = list(journal.replay(str(origin), "swarm-turn", stream["id"]))
            [effect] = [event for event in events if event["kind"] == "effect.started"]
            assert not any(event["kind"] == "tool.result" for event in events)
            if grouped:
                observed = PatchUndo(journal, checkout).observe(
                    effect["body"]["proof"]["patch_files"], lambda path, **_: Path(path), cleanup_stages=False,
                )
                assert {Path(row["path"]).name: row["state"] for row in observed} == {
                    filenames[0]: "after", filenames[1]: "before",
                }
            affected = filenames if grouped else filenames[:1]

            def recovery_files():
                report = run("swarm", "recovery", batch["id"], "--member", "1")
                [member] = report["workers"]
                assert member["state"] == "stop_unconfirmed" and member["action"] is None
                [operation] = member["file_observations"]
                assert operation["turn_id"] == stream["id"] and operation["sequence"] == effect["seq"]
                assert operation["tool"] == ("patch_files" if grouped else "patch_file")
                return {row["path"]: row["state"] for row in operation["files"]}

            stages = sorted(checkout.glob(".wairu-patch-*"))
            assert bool(stages) == grouped
            expected = {name: "before" for name in affected}
            expected[filenames[0]] = "installed"
            assert recovery_files() == expected
            assert sorted(checkout.glob(".wairu-patch-*")) == stages
            status, expired, output, error = fixture.invoke(
                cli, [*flags[:2], "swarm", "recovery", batch["id"], "--member", "1", "--text"], env, origin, 30,
            )
            assert status == 0 and not expired, error
            assert b"first.txt \xc2\xb7 verified installed image" in output
            replacement = checkout / "owner-copy"
            replacement.write_text("edited\n")
            replacement.replace(checkout / filenames[0])
            expected[filenames[0]] = "unconfirmed"
            assert recovery_files() == expected
            fixture.git(checkout, "switch", "--detach")
            assert recovery_files() == dict.fromkeys(affected, "unavailable")
            assert len(script.requests) == 1
        else:
            assert (checkout / filenames[0]).read_text() == "original\n"
            [member] = run("swarm", "status", batch["id"])["members"]
            assert member["state"] in {"cancelled", "stop_unconfirmed"} and member["stop_requested_at"] > 0


@pytest.mark.parametrize(("finish", "cutoffs"), [("length", 1), ("length", 2), ("content_filter", 1)])
def test_buffered_worker_redrafts_only_a_tool_group_cut_at_its_output_limit(tmp_path, monkeypatch, finish, cutoffs):
    import llmcore
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_watch import format_worker_activity, swarm_watch_snapshot

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    writer = tmp_path / "writer"
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    original_completion = fixture.completion
    cutoff_id = "cutoff-patch"

    def completion(body, answer):
        kind, payload = original_completion(body, answer)
        if isinstance(answer, tuple) and answer[0] == cutoff_id:
            assert kind == "application/json"
            reply = json.loads(payload)
            reply["choices"][0]["finish_reason"] = finish
            payload = json.dumps(reply)
        return kind, payload

    monkeypatch.setattr(fixture, "completion", completion)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.cutoff_count = 0
            self.repaired = False
            self.read_snapshot = None
            self.correction_snapshot = None

        def watch(self):
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [stream] = list(journal.streams(str(origin), "swarm"))
            return swarm_watch_snapshot(journal, str(origin), stream["id"])

        def answer(self, body):
            messages = body["messages"]
            if fixture.native_feedback(messages, "valid-patch"):
                return "The assigned file was edited. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "read"):
                revision = json.loads(pair[-1][1])["revision"]
                if self.cutoff_count < cutoffs:
                    if not self.cutoff_count:
                        self.read_snapshot = self.watch()
                    self.cutoff_count += 1
                    return cutoff_id, "patch_file", {
                        "path": "source.txt", "expected_revision": revision, "old_string": "original",
                        "new_string": "discarded edit",
                    }
                assert finish == "length"
                assert "output limit" in messages[-1]["content"]
                if cutoffs == 2:
                    assert "one small complete edit per tool call" in messages[-1]["content"]
                assert "discarded edit" not in json.dumps(messages)
                assert (writer / "source.txt").read_text() == "original\n"
                self.correction_snapshot = self.watch()
                self.repaired = True
                return "valid-patch", "patch_file", {
                    "path": "source.txt", "expected_revision": revision, "old_string": "original",
                    "new_string": "edited",
                }
            return "read", "read_file_lines", {"path": "source.txt"}

    script = Script()
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        env["PYTHONPATH"] = str(Path(llmcore.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                         '\n[wairu.subagents]\nmax_tool_rounds_per_iteration=5\n')

        def command(args):
            code, expired, out, err = fixture.invoke(entry, ["--config", str(config), *args], env, origin, 80)
            assert not expired and code == 0, (out + err).decode(errors="replace")
            return json.loads(out)

        assignment = command(["worktree", "create", str(writer), "--target", "main", "--owns", "source.txt"])
        roster = command(["swarm", "run", "--task", "Edit the assigned file.", "--model", f"deepseek:{fixture.MODEL}",
                          "--worktree", f"1={assignment['assignment']}",
                          "--member-role", "1=wairu/subagents/roles/worktree-coder"])
    [member] = roster["members"]
    repaired = finish == "length"
    assert not script.failures
    assert script.cutoff_count == cutoffs and script.repaired == repaired
    assert member["state"] == ("completed" if repaired else "failed")
    assert member["result"]["worktree_writes"] == int(repaired)
    assert (writer / "source.txt").read_text() == ("edited\n" if repaired else "original\n")
    assert (origin / "source.txt").read_text() == "original\n"
    [reading] = script.read_snapshot["members"]
    read_group = reading["activity"]["previous_tool_group"]
    assert read_group["step"] == 0 and read_group["settled"] == read_group["calls"] == 1
    [saved_read] = read_group["saved_results"]
    assert saved_read["tool"] == "read_file_lines" and saved_read["at"] > read_group["proposal_at"]
    if repaired and cutoffs == 2:
        assert member["result"]["iterations"] == 2
        assert len(script.requests) == 5
    elif repaired:
        [observed] = script.correction_snapshot["members"]
        activity = observed["activity"]
        assert activity["phase"] == "model_request"
        preceding = activity["previous_tool_rejection"]
        assert preceding == {
            "reason": "rejected", "repair": True, "code": "output_limit",
            "step": 1, "proposal_at": preceding["proposal_at"],
        }
        assert preceding["proposal_at"] < activity["at"]
        assert "tool proposal reached its output limit" in format_worker_activity(activity)[1]
        assert cutoff_id not in json.dumps(activity) and "discarded edit" not in json.dumps(activity)


@pytest.mark.parametrize("repair", ["resume", "correct", "full", "disabled", "nested-edit", "nested-batch", "nested-legacy"])
def test_rejected_swarm_writer_recovers_its_exact_checkout_and_can_be_followed(tmp_path, repair):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot

    nested = repair.startswith("nested-")
    correct = nested or repair in {"correct", "full"}
    tool_name = "patch_files" if repair == "nested-batch" else "edit_file" if nested else "patch_file"
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "source")
    verifier = [sys.executable, "-B", "-c", "from pathlib import Path; assert Path('source.txt').read_text() == 'verified\\n'"]
    profile = tmp_path / "checks.toml"
    profile.write_text(f'version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=10\nargv={json.dumps(verifier)}\n')
    entry = Path(sys.executable).with_name("wairu")
    wrapper = tmp_path / "cut-rejected-writer"
    wrapper.write_text(f"#!{sys.executable}\n" + """
import os
import signal
from llmcore.api import LLMCore
from wairu.cli.main import main

original = LLMCore.import_session

async def cut(self, *args, **kwargs):
    result = await original(self, *args, **kwargs)
    if kwargs.get("destination_metadata", {}).get("schema") == "wairu.swarm.rejected-proposal-transcript.v1":
        os.kill(os.getpid(), signal.SIGKILL)
    return result

LLMCore.import_session = cut
main()
""")
    wrapper.chmod(0o700)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            step = len(self.requests)
            if step == 3:
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                [batch] = journal.streams(str(origin), "swarm")
                snapshot = swarm_watch_snapshot(journal, str(origin), batch["id"])
                [worker] = snapshot["members"]
                activity = worker["activity"]
                assert activity["phase"] == "model_request"
                rejection = activity["previous_tool_rejection"]
                assert rejection["code"] == "argument_schema" and rejection["tool"] == tool_name
                assert rejection["proposal_at"] < activity["at"] and rejection["repair"] is True
                assert f"{tool_name} · invalid arguments" in format_swarm_watch(snapshot)
                assert "never applied" not in json.dumps(snapshot)
            if step == 1:
                return "original-read", "read_file_lines", {"path": "source.txt"}
            if step == 2 or (step == 3 and not correct):
                if step == 3:
                    prompt = messages[-1]["content"]
                    assert "new_string" in prompt
                    assert ("exact top-level JSON argument names" in prompt) == (repair != "disabled")
                if repair == "nested-batch":
                    return f"discarded-{step}", tool_name, {"files": "never applied"}
                if nested:
                    return f"discarded-{step}", tool_name, {
                        "path": "source.txt", "edits": [{"old_string": "never applied", "new_string": "never applied"}],
                    }
                return f"discarded-{step}", "patch_file", {"path": "source.txt", "edits": ["never applied"]}
            if step == (3 if correct else 4):
                evidence = fixture.native_feedback(messages, "original-read")
                assert evidence
                assert "discarded-" not in json.dumps(messages) and "never applied" not in json.dumps(messages)
                prompt = messages[-1]["content"]
                if correct:
                    offered = [tool["function"]["name"] for tool in body["tools"]]
                    if repair == "correct":
                        assert offered == [tool_name]
                    else:
                        assert "patch_file" in offered and tool_name in offered
                    if repair == "nested-batch":
                        assert "`files` must be a JSON array using brackets." in prompt
                        assert "At `files[]`, supply a JSON object. Required `expected_revision` (string), `path` (string)." in prompt
                        assert "At `files[].edits[]`, supply a JSON object. Required `new` (string), `old` (string)." in prompt
                    elif nested:
                        assert ("At `edits[]`, supply a JSON object." in prompt) == (repair == "nested-edit")
                        if repair == "nested-edit":
                            assert "Required `new` (string), `old` (string)." in prompt
                    else:
                        assert "Required `new_string` (string), `old_string` (string), `path` (string)." in prompt
                        assert "Optional `expected_revision` (string)." in prompt
                        assert "`edits`" not in prompt
                    assert (checkout / "source.txt").read_text() == "original\n"
                else:
                    assert any("Tool round rejected" in str(message.get("content")) for message in messages)
                    assert "Finish the original edit" in prompt
                revision = json.loads(evidence[-1][1])["revision"]
                if nested:
                    arguments = {
                        "path": "source.txt", "edits": [{"old": "original", "new": "verified"}],
                        "expected_revision": revision,
                    }
                    return "verified-edit", tool_name, {"files": [arguments]} if repair == "nested-batch" else arguments
                return "verified-edit", tool_name, {
                    "path": "source.txt", "old_string": "original", "new_string": "verified",
                    "expected_revision": revision,
                }
            assert step == (4 if correct else 5)
            if correct:
                assert "edit_file" in [tool["function"]["name"] for tool in body["tools"]]
            edited = json.loads(fixture.native_feedback(messages, "verified-edit")[-1][1])
            assert edited["draft_check"]["state"] == "passed"
            return "The named check passed after the edit. GOAL_COMPLETE"

    writer = Writer()
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        if repair == "disabled":
            config.write_text(config.read_text().replace(
                "[wairu.protocol]\n", "[wairu.protocol]\nnative_argument_repair_hint=false\n",
            ))
        if repair == "full":
            config.write_text(config.read_text().replace(
                "[wairu.protocol]\n", '[wairu.protocol]\nnative_argument_repair_scope="full"\n',
            ))
        if repair == "nested-legacy":
            config.write_text(config.read_text().replace(
                "[wairu.protocol]\n", "[wairu.protocol]\nnative_argument_nested_repair_hint=false\n",
            ))
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')

        def command(*args, code=0, launch=entry):
            actual, expired, stdout, stderr = fixture.invoke(launch, [*flags[:2], *args], env, origin, 90)
            assert not writer.failures, writer.failures
            assert not expired and actual == code, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else stderr.decode()

        assignment = command("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt",
                             "--verifier-profile", str(profile))["assignment"]
        run = ("swarm", "run", "--task", "Edit source.txt", "--model", f"deepseek:{fixture.MODEL}",
               "--worktree", f"1={assignment}", "--draft-check", "1=candidate", "--require-edit", "1")
        if correct:
            host = tmp_path / "cut-before-tool-correction"
            host.write_text(f"#!{sys.executable}\n" + HOST)
            host.chmod(0o700)
            env["CUT_TOOL_CORRECTION"] = "1"
            command(*run, launch=host, code=-signal.SIGKILL)
            env.pop("CUT_TOOL_CORRECTION")
            assert len(writer.requests) == 2 and (checkout / "source.txt").read_text() == "original\n"
            if repair == "correct":
                config.write_text(config.read_text().replace(
                    "[wairu.protocol]\n", "[wairu.protocol]\nnative_argument_repair_hint=false\n",
                ))
            elif repair == "full":
                config.write_text(config.read_text().replace('native_argument_repair_scope="full"\n', ""))
            else:
                config.write_text(config.read_text().replace(
                    "[wairu.protocol]\n", "[wairu.protocol]\nnative_argument_nested_repair_hint=false\n",
                ) if repair != "nested-legacy" else config.read_text().replace("native_argument_nested_repair_hint=false\n", ""))
            [batch] = command("swarm", "list")
            [member] = command(
                "swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown",
            )["members"]
            assert member["state"] == "completed"
            assert member["result"]["verified_draft"]["state"] == "passed"
            assert member["result"]["worktree_writes"] == 1
            assert len(writer.requests) == 4
            assert (checkout / "source.txt").read_text() == "verified\n"
            assert (origin / "source.txt").read_text() == "original\n"
            return
        command(*run, launch=wrapper, code=-signal.SIGKILL)
        [batch] = command("swarm", "list")
        recovered = command("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown", code=1)
        [failed] = recovered["members"]
        result = failed["result"]
        assert failed["state"] == "failed" and result["error"] == "invalid_tool_proposal"
        assert result["transcript"]["session_id"] == result["session_id"] and result["worktree_writes"] == 0
        assert result["worktree_checkpoint"] and "verified_draft" not in result
        assert len(writer.requests) == 3 and (checkout / "source.txt").read_text() == "original\n"
        recovery = command("swarm", "recovery", batch["id"])
        [choice] = recovery["choices"]
        assert choice["command"] == f"wairu swarm follow {failed['agent_id']} <instruction> --require-edit"
        denied = command("swarm", "resume", batch["id"], "--generation", str(recovered["generation"]),
                         "--member", "1", "--retry-unknown", code=2)
        assert "settled after a rejected tool proposal" in denied and len(writer.requests) == 3
        command("swarm", "commit", batch["id"], "1", "--json", code=2)
        (checkout / "source.txt").write_text("external\n")
        command("swarm", "follow", failed["agent_id"], "Finish the original edit", "--require-edit", code=2)
        assert len(writer.requests) == 3 and (checkout / "source.txt").read_text() == "external\n"
        (checkout / "source.txt").write_text("original\n")
        follow = command("swarm", "follow", failed["agent_id"], "Finish the original edit", "--require-edit")
        [member] = follow["members"]
        assert member["agent_id"] == failed["agent_id"] and member["state"] == "completed", member
        assert member["result"]["verified_draft"]["state"] == "passed"
        assert len(writer.requests) == 5
        assert (checkout / "source.txt").read_text() == "verified\n"
        assert (origin / "source.txt").read_text() == "original\n"


@pytest.mark.parametrize("case", [
    "follow", "follow-required", "automatic", "base", "watch", "resume", "target-advanced", "draft-blocked", "inherit", "inherit-rebased",
    "incomplete", "required-edit", "no-auto-context",
    "partial-repair", "partial-exclusive", "partial-restart", "partial-no-edit", "partial-blocker",
    "partial-cutoff", "partial-cutoff-restart", "partial-cutoff-disabled", "partial-cutoff-last-round",
    "partial-cutoff-stream", "partial-cutoff-stream-restart",
    "partial-cutoff-stream-tool-restart", "partial-cutoff-stream-tool-reconcile",
    "partial-cutoff-stream-tool-responses-kimi-reconcile", "partial-cutoff-stream-tool-responses-deepseek-restart",
    "timeout-repair-restart", "timeout-repair-disabled", "timeout-no-location",
])
def test_fresh_writer_repairs_against_a_named_draft_check(tmp_path, monkeypatch, case):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_compaction import DEFAULT_WORKTREE_ROLLING_TOKENS
    from wairu.sessions.swarm_follow_up import writer_failure_choices
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_view import worker_result_ref

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "config", "user.name", "fixture")
    fixture.git(origin, "config", "user.email", "fixture@example.invalid")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "commit", "-qm", "base")
    base = fixture.git(origin, "rev-parse", "HEAD").strip()
    inherit = case in {"inherit", "inherit-rebased", "required-edit"}
    parallel_target = case in {"target-advanced", "inherit-rebased"}
    check_base = inherit or parallel_target or case in {"base", "watch", "draft-blocked", "incomplete"}
    gates = [tmp_path / f"allow-check-{i}" for i in range(1, 3)]
    follow_failure = case in {"follow", "follow-required"}
    focused_failure = case.startswith("partial-")
    draft_timeout = case.startswith("timeout-")
    cutoff = case.startswith("partial-cutoff")
    guarded_cutoff = case.startswith("partial-cutoff-stream")
    clipped_tool = case.startswith("partial-cutoff-stream-tool-")
    reconcile_cutoff = clipped_tool and case.endswith("-reconcile")
    responses_provider = case.split("-responses-")[1].split("-")[0] if "-responses-" in case else None
    provider = responses_provider or "deepseek"
    model = {"kimi": "kimi-k2.5", "deepseek": "deepseek-v4-flash"}[provider] if responses_provider else fixture.MODEL
    launcher = "wairu-next" if responses_provider == "deepseek" else "wairu"
    resume_launcher = ("wairu" if launcher == "wairu-next" else "wairu-next") if responses_provider else launcher
    if clipped_tool:
        from llmcore import LLMCore

        if not hasattr(LLMCore, "can_recover_guarded_tool_cutoff"):
            pytest.skip("Installed llmcore predates guarded tool cutoff receipts")
    limit = 1 if follow_failure or case == "partial-cutoff-last-round" else 3 if focused_failure else 2
    case_timeout = 90 if cutoff else 45
    clipped_text = "I started the repair. GOAL_COMPLETE"
    clipped_call = "cutoff-unpublished-edit"
    responses = None
    if responses_provider:
        from tests.integration.test_openai_responses_recovery import responses_completion

        def responses(body, answer):
            assert body["model"] == model and body["store"] is False and body["stream"] is True
            clipped = isinstance(answer, tuple) and answer[0] == clipped_call
            return responses_completion(body, answer, truncate_tool="patch_file" if clipped else None,
                                        partial_arguments=clipped)
    elif cutoff:
        complete = fixture.completion

        def clipped_reply(body, answer):
            truncated_args = isinstance(answer, tuple) and answer[0] == clipped_call
            mime, content = complete(body, answer, fragment_tools=truncated_args)
            if answer == clipped_text:
                assert bool(body.get("stream")) is guarded_cutoff
                content = content.replace('"finish_reason": "stop"', '"finish_reason": "length"')
            elif truncated_args:
                prefix, tail, terminal = content.split("\n\n", 2)
                assert mime == "text/event-stream" and '"arguments"' in tail and '"finish_reason": "tool_calls"' in terminal
                content = prefix + "\n\n" + terminal.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
            return mime, content

        monkeypatch.setattr(fixture, "completion", clipped_reply)
    diagnostic_source = follow_failure or case in {"resume", "timeout-repair-restart", "timeout-repair-disabled"}
    verbose_failure = case == "resume"
    location = "source.txt:1: expected verified"
    count = tmp_path / "check-count.txt"
    reading, release_read = threading.Event(), threading.Event()
    secret = "sk-" + "fixture_base_check_secret_1234567890"
    gate_script = (
        f"check_number = len(Path({str(count)!r}).read_text().splitlines())\n"
        f"gate = Path({str(tmp_path)!r}) / ('allow-check-' + str(check_number))\n"
        "while check_number <= 2 and not gate.exists():\n"
        "    time.sleep(0.02)\n"
    ) if case == "watch" else ""
    checker = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        f"with Path({str(count)!r}).open('a') as log:\n"
        "    log.write('checked\\n')\n"
        + gate_script
        + "passing = Path('source.txt').read_text().strip() == 'verified'\n"
        "if report := os.environ.get('WAIRU_VERIFIER_REPORT'):\n"
        "    Path(report).write_text(json.dumps({'version': 1, 'counters': {'faults_rejected': 9 if passing else 0}}))\n"
        "if not passing:\n"
        "    print('Expected the text verified.', flush=True)\n"
        + (f"    print({location!r}, flush=True)\n" if diagnostic_source else "")
        + ("    print('é' * 20_000)\n    print('1 failed, 4 passed')\n" if verbose_failure else "")
        + f"    print('authorization: Bearer {secret}', file=sys.stderr, flush=True)\n"
        + ("    time.sleep(30)\n" if draft_timeout else "")
        + "    raise SystemExit(9)\n"
    )
    profile = tmp_path / "checks.toml"
    timeout = 30 if case == "watch" else 3 if draft_timeout else 10
    profile.write_text(f'version=1\n[[checks]]\nname="candidate"\ntimeout_seconds={timeout}\n'
                       f'argv={json.dumps([sys.executable, "-B", "-c", checker])}\n'
                       + ("diagnostic_source_bytes=512\n" if case == "resume" else "")
                       + ("diagnostic_head_bytes=383\ndiagnostic_bytes=6144\n" if verbose_failure else "")
                       + ('report="counters-v1"\n' if check_base else ""))

    def responses_as_messages(body):
        assert "messages" not in body
        messages = [{"role": "system", "content": body["instructions"]}] if body.get("instructions") else []
        calls = set()
        for item in body["input"]:
            kind = item.get("type", "message")
            if kind == "message":
                text = item["content"]
                if isinstance(text, list):
                    text = "".join(part["text"] for part in text)
                messages.append({"role": item["role"], "content": text})
            elif kind == "function_call":
                call = item["call_id"]
                assert call not in calls and call != clipped_call
                calls.add(call)
                messages.append({"role": "assistant", "tool_calls": [{"id": call, "function": {"name": item["name"]}}]})
            elif kind == "function_call_output":
                assert item["call_id"] in calls
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
            else:
                assert kind == "reasoning"
        return {"messages": messages, "tools": [{"function": tool} for tool in body.get("tools", [])]}

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.repair_reviews = []
            self.required_edit_retries = 0

        def answer(self, body):
            if responses_provider:
                body = responses_as_messages(body)
            messages = body["messages"]
            if not body.get("tools") and messages[-1]["content"].startswith("{"):
                evidence = json.loads(messages[-1]["content"])["review_evidence"]
                draft = evidence["draft"]
                assert draft["repair_base"]["failure"]["run"] == self.failed["run"]
                assert self.failed["draft_commit"] == draft["repair_base"]["failure"]["draft_commit"]
                assert draft["repair_base"]["exit_code"] == 9 and draft["verification"]["state"] == "passed"
                assert "-incomplete\n+verified" in draft["diff"] and "-original" not in draft["diff"]
                assert secret not in messages[-1]["content"]
                self.repair_reviews.append(draft)
                return json.dumps({"choice": "approve", "rationale": "The required text is now verified.",
                                   "strongest_objection": "Only the named verifier was run.",
                                   "verification": "The pinned check passed."})
            step = len(self.requests) - 1
            if step == 0:
                system = messages[0]["content"]
                assert 'create an owned file with old_string=""' in system
                assert 'expected_revision="absent"' in system
                assert "the host runs it after each successful edit group" in system
                assert "Do not search for or run the pinned verifier yourself." in system
                assert "Use draft_check in the edit tool feedback" in system
                task = messages[-1]["content"]
                assert "Wairu runs the pinned draft check candidate" in task
                if check_base:
                    assert "Recorded base check" in task and secret not in task
                    self.base_check = json.loads(task.splitlines()[-1])
                    assert self.base_check["draft_commit"] == base and self.base_check["exit_code"] == 9
                    assert self.base_check["stdout"] == "Expected the text verified.\n"
                    assert self.base_check["counters"] == {"faults_rejected": 0}
                    assert "[REDACTED]" in self.base_check["stderr"]
                    assert count.read_text().splitlines() == ["checked"]
                if case == "draft-blocked":
                    reading.set()
                    assert release_read.wait(20)
                return "read", "read_file_lines", {"path": "source.txt"}
            if step == 1:
                read = json.loads(fixture.native_feedback(messages, "read")[-1][1])
                if parallel_target:
                    (origin / "parallel.txt").write_text("independent delivery\n")
                    fixture.git(origin, "add", "parallel.txt")
                    fixture.git(origin, "commit", "-qm", "Land a sibling assignment")
                return "edit", "patch_file", {"path": "source.txt", "old_string": "original",
                                              "new_string": "verified" if check_base else "incomplete",
                                              "expected_revision": read["revision"]}
            if step == 2:
                edit = json.loads(fixture.native_feedback(messages, "edit")[-1][1])
                if check_base:
                    passing = edit["draft_check"]
                    assert passing["state"] == "passed" and passing["run"] != self.base_check["run"]
                    assert passing["counters"] == {"faults_rejected": 9}
                    assert any("Recorded base check" in (message.get("content") or "") and self.base_check["run"] in message["content"]
                               for message in messages)
                    if case == "incomplete":
                        self.passing = passing
                        return "The first edit passed.\n\nNEEDS_ESCALATION: There is still a second requested edit."
                    return "Ten faults rejected. GOAL_COMPLETE"
                self.failed = edit["draft_check"]
                if draft_timeout:
                    assert self.failed["state"] == "timed_out"
                    assert "[REDACTED]" in self.failed["stderr"] and secret not in self.failed["stderr"]
                else:
                    assert self.failed["state"] == "failed" and self.failed["exit_code"] == 9
                opening = "Expected the text verified.\n" + (f"{location}\n" if diagnostic_source else "")
                if verbose_failure:
                    assert self.failed["stdout"].startswith(opening)
                    assert self.failed["stdout"].endswith("1 failed, 4 passed\n")
                    head, _, _ = self.failed["stdout"].partition("\n... (middle omitted) ...\n")
                    assert len(head.encode()) in (382, 383)
                    assert 6142 <= len(self.failed["stdout"].encode()) <= 6144
                    assert self.failed["stdout_truncated"] is True
                    assert "[REDACTED]" in self.failed["stderr"] and secret not in self.failed["stderr"]
                else:
                    assert self.failed["stdout"] == opening
                if diagnostic_source and not draft_timeout:
                    assert self.failed["source_excerpts"] == [{
                        "path": "source.txt", "revision": edit["revision"], "line": 1, "offset": 1, "lines": ["1|incomplete"],
                    }]
                if case == "resume":
                    return "repair", "patch_file", {"path": "source.txt", "old_string": "incomplete",
                                                    "new_string": "verified", "expected_revision": edit["revision"]}
                if focused_failure:
                    if clipped_tool:
                        return clipped_call, "patch_file", {"path": "source.txt", "old_string": "incomplete",
                                                           "new_string": "discard me", "expected_revision": edit["revision"]}
                    if cutoff:
                        return clipped_text
                    if case == "partial-blocker":
                        return "NEEDS_ESCALATION: The owner must choose the expected output."
                    if case == "partial-exclusive":
                        revision = edit["revision"]
                        args = {"path": "source.txt", "old_string": "incomplete", "new_string": "unverified group",
                                "expected_revision": revision}
                        batch_args = {"files": [{"path": "source.txt", "expected_revision": revision,
                                                 "edits": [{"old": "incomplete", "new": "unverified group"}]}]}
                        return [("exclusive-1", "patch_files", batch_args), ("exclusive-2", "patch_file", args)]
                    return "The check failed. I will make the next change in another iteration."
                return "Candidate ready. GOAL_COMPLETE"
            if case == "incomplete":
                if step in (3, 4):
                    assert "Wairu runs the pinned draft check candidate after successful edits." in messages[-1]["content"]
                if step == 3:
                    return "The prior edit is in the worktree. GOAL_COMPLETE"
                if step == 4:
                    return "continue-read", "read_file_lines", {"path": "source.txt"}
                if step == 5:
                    read = json.loads(fixture.native_feedback(messages, "continue-read")[-1][1])
                    return "continue-edit", "patch_file", {"path": "source.txt", "old_string": "verified\n",
                                                            "new_string": "verified\n\n", "expected_revision": read["revision"]}
                assert step == 6
                edit = json.loads(fixture.native_feedback(messages, "continue-edit")[-1][1])
                assert edit["draft_check"]["state"] == "passed"
                return "Ten faults rejected. GOAL_COMPLETE"
            if inherit:
                if edit_feedback := fixture.native_feedback(messages, "follow-edit"):
                    result = json.loads(edit_feedback[-1][1])
                    assert result["draft_check"]["state"] == "passed"
                    return "The follow-up draft passed. GOAL_COMPLETE"
                if read_feedback := fixture.native_feedback(messages, "follow-read"):
                    read = json.loads(read_feedback[-1][1])
                    return "follow-edit", "patch_file", {"path": "source.txt", "old_string": "verified\n",
                                                          "new_string": "verified\n\n", "expected_revision": read["revision"]}
                prompt = messages[-1]["content"]
                if case == "required-edit" and "Wairu has recorded no successful edit" in prompt:
                    assert "source.txt" in prompt
                    assert {"patch_file", "read_file_lines"} <= {tool["function"]["name"] for tool in body["tools"]}
                    self.required_edit_retries += 1
                    return "I already made the edit and the check passed. GOAL_COMPLETE"
                assert "Wairu runs the pinned draft check candidate after successful edits." in prompt
                if case == "required-edit":
                    assert "The owner requires a real change to an owned file" in prompt
                    if "Add the requested change" in prompt:
                        return "I already made the edit and the check passed. GOAL_COMPLETE"
                elif "Explain the next change without editing" in prompt:
                    return "Read-only advice. GOAL_COMPLETE"
                assert "Add a blank line and verify it" in prompt
                return "follow-read", "read_file_lines", {"path": "source.txt"}
            if case == "resume":
                first = json.loads(fixture.native_feedback(messages, "edit")[-1][1])
                last = json.loads(fixture.native_feedback(messages, "repair")[-1][1])
                assert first["draft_check"] == self.failed and last["draft_check"]["state"] == "passed"
                assert count.read_text().splitlines() == ["checked", "checked"]
                if step == 3:
                    return None
                assert step == 4
                return "Verified candidate. GOAL_COMPLETE"
            if step == 3 or (follow_failure and step == 4):
                prompt = messages[-1]["content"]
                expected = ("Recorded failed draft check" if limit == 1 else
                            "timed out on the latest edited draft" if draft_timeout else "still fails on the latest edited draft")
                assert expected in prompt
                evidence = json.loads(prompt.splitlines()[-1])
                assert evidence["run"] == self.failed["run"]
                if draft_timeout:
                    assert "Draft the candidate" in prompt
                    assert evidence["diagnostics"]["timeout_seconds"] == timeout
                else:
                    assert evidence["diagnostics"]["exit_code"] == 9
                if diagnostic_source and draft_timeout:
                    revision = json.loads(fixture.native_feedback(messages, "edit")[-1][1])["revision"]
                    assert evidence["diagnostics"]["source_excerpts"] == [{
                        "path": "source.txt", "revision": revision, "line": 1, "offset": 1, "lines": ["1|incomplete"],
                    }]
                    assert evidence["diagnostics"]["source_excerpts"] == self.failed["source_excerpts"]
                elif diagnostic_source:
                    assert evidence["diagnostics"]["source_excerpts"] == self.failed["source_excerpts"]
                if verbose_failure:
                    assert evidence["diagnostics"]["stdout"] == self.failed["stdout"]
                if focused_failure:
                    names = {tool["function"]["name"] for tool in body["tools"]}
                    assert {"patch_file", "read_file_lines"} <= names
                    assert names <= {"patch_file", "patch_files", "edit_file", "read_file_lines"}
                    assert "Submit one edit tool call per round" in prompt
                    assert (checkout / "source.txt").read_text() == "incomplete\n"
                    if case == "partial-no-edit":
                        return "I have the failure and still need to edit."
                if case == "follow-required" and step == 3:
                    return "The draft is ready. GOAL_COMPLETE"
                if follow_failure and step == 3:
                    return "No file changes.\n\nNEEDS_ESCALATION: Pause this repair."
                edit = json.loads(fixture.native_feedback(messages, "edit")[-1][1])
                return "repair", "patch_file", {"path": "source.txt", "old_string": "incomplete", "new_string": "verified",
                                                "expected_revision": edit["revision"]}
            assert step == (5 if follow_failure else 4)
            repair = json.loads(fixture.native_feedback(messages, "repair")[-1][1])
            assert repair["draft_check"]["state"] == "passed"
            assert fixture.git(checkout, "rev-parse", "HEAD").strip() == base
            assert fixture.git(checkout, "diff", "--cached").strip() == ""
            return "Verified candidate. GOAL_COMPLETE"

    script = Writer()
    with fixture.serve(script, responses=responses) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if responses_provider and (pythonpath := os.environ.get("PYTHONPATH")):
            env["PYTHONPATH"] = pythonpath
        if draft_timeout:
            env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        if responses_provider:
            cards = tmp_path / "cards"
            cards.mkdir()
            (cards / "writer.json").write_text(json.dumps({
                "provider": provider, "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 32768, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
            config.write_text(config.read_text().replace('default_provider="deepseek"', f'default_provider="{provider}"')
                              .replace('[providers.deepseek]', f'[providers.{provider}]\nresponses_api="always"')
                              .replace(f'default_model="{fixture.MODEL}"', f'default_model="{model}"')
                              + f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n')
        if case == "resume":
            config.write_text(config.read_text().replace(
                '[providers.deepseek]\n', '[providers.deepseek]\ntype="vllm"\ntransport="httpx"\n',
            ).replace('thinking="disabled"\n', ''))
        config.write_text(config.read_text() + f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                          f"\n[wairu.subagents]\nmax_iterations_per_child={limit}\n"
                          + ("max_tool_rounds_per_iteration=3\n" if case == "partial-exclusive" else "")
                          + ('\n[wairu.swarm_compaction]\nauto=false\n' if case == "no-auto-context" else ""))
        if case == "partial-cutoff-disabled":
            config.write_text(config.read_text().replace(
                '[wairu.protocol]\n', '[wairu.protocol]\nrepair_failed_draft_after_cutoff=false\n',
            ))
        if case == "timeout-repair-disabled":
            config.write_text(config.read_text().replace(
                '[wairu.protocol]\n', '[wairu.protocol]\nrepair_timed_out_draft=false\n',
            ))
        cli = Path(sys.executable).with_name(launcher)

        def run(*args, status=0, app=launcher):
            code, expired, output, error = fixture.invoke(cli.with_name(app), [*flags[:2], *args], env, origin, case_timeout)
            assert code == status and not expired and not script.failures, (
                expired, error.decode(), output.decode(), script.failures,
            )
            return json.loads(output) if output else error.decode()

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt",
                         "--verifier-profile", str(profile))["assignment"]
        budget = (run("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
                  if guarded_cutoff else None)
        launch = ("swarm", "run", "--task", "Draft the candidate", "--model", f"{provider}:{model}",
                  "--worktree", f"1={assignment}", *(("--require-edit", "1") if focused_failure else ()),
                  *(("--budget", budget) if budget else ()))
        assert "no check named missing" in run(*launch, "--draft-check", "1=missing", status=2)
        assert not script.requests and not count.exists()
        request = (*launch, "--draft-check", "1=candidate", *(("--check-base",) if check_base else ()),
                   "--request-id", uuid.uuid4().hex)
        if case == "watch":
            from wairu.sessions.swarm_view import project_swarm_view, read_swarm_roster
            from wairu.sessions.swarm_watch import format_swarm_watch

            journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(run, *request)
                try:
                    for number, (scope, gate) in enumerate(zip(("base", "draft"), gates, strict=True), 1):
                        deadline = time.monotonic() + 20
                        while not count.exists() or len(count.read_text().splitlines()) < number:
                            assert not pending.done() and time.monotonic() < deadline
                            time.sleep(0.025)
                        [active] = journal.streams(str(origin), "swarm")
                        batch = active["id"]
                        snapshot = run("swarm", "watch", batch, "--once", "--json")
                        [row] = snapshot["members"]
                        activity = row["activity"]
                        check = activity["draft_check"]
                        assert snapshot["coordinator_active"] and activity["phase"] == "draft_check"
                        assert check["check"] == "candidate" and check["scope"] == scope and check["state"] == "running"
                        if scope == "base":
                            assert activity["through_seq"] == 0 and "at" not in activity
                        assert set(check["timing"]) == {"started_at"}
                        assert not {"stdout", "stderr", "argv"}.intersection(check)
                        assert len(script.requests) == (0 if scope == "base" else 2)
                        label = "Baseline check" if scope == "base" else "Draft check"
                        assert f"{label} candidate · running" in format_swarm_watch(snapshot)
                        roster = read_swarm_roster(journal, str(origin), batch)
                        view = project_swarm_view(batch, roster)
                        assert any(f"{label} candidate · running" in node["detail"] for node in view["nodes"])
                        gate.touch()
                    started = pending.result(timeout=30)
                finally:
                    for gate in gates:
                        gate.touch()
            timeline = run("swarm", "timeline", started["batch_id"])
            for label in ("base_check", "draft_check"):
                [event] = [row for row in timeline["worker_events"] if label in row]
                assert event[f"{label}_timing"]["duration_ms"] > 0
        elif case == "base":
            cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal

original = SessionJournal.append

def append(self, **kwargs):
    sequence = original(self, **kwargs)
    if kwargs["kind"] == "draft_check.settled":
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

SessionJournal.append = append
main()
"""
            def cut_after_check(*args):
                code, expired, output, error = fixture.invoke(
                    sys.executable, ["-B", "-c", cut, *flags[:2], *args], env, origin, 45,
                )
                assert code == -signal.SIGKILL and not expired and not script.failures, (output, error, script.failures)

            cut_after_check(*request)
            assert not script.requests and count.read_text().splitlines() == ["checked"]
            [interrupted] = run("swarm", "list")
            watcher = run("swarm", "watch", interrupted["id"], "--once", "--json")
            [member] = watcher["members"]
            check = member["activity"]["draft_check"]
            assert not watcher["coordinator_active"] and check["scope"] == "base" and check["state"] == "failed"
            timing = check["timing"]
            assert timing["duration_ms"] >= 0 and timing["started_at"] <= timing["settled_at"]
            resume = ("swarm", "resume", interrupted["id"], "--member", "1", "--retry-unknown")
            cut_after_check(*resume, "--generation", "1")
            assert len(script.requests) == 2 and count.read_text().splitlines() == ["checked", "checked"]
            started = run(*resume, "--generation", "2")
            trace = run("swarm", "timeline", started["batch_id"])
            [entry] = [row for row in trace["worker_events"] if "base_check" in row]
            assert entry["base_check"]["run"] == script.base_check["run"] and entry["base_check"]["state"] == "failed"
        elif case == "draft-blocked":
            blocked_check = """
from wairu.cli.main import main
from wairu.sessions import swarm_draft_checks as checks

original = checks._check_round
def block_draft(turn, step, *args, **kwargs):
    if step == 1:
        raise ValueError("fixture interrupted local draft check")
    return original(turn, step, *args, **kwargs)

checks._check_round = block_draft
main()
"""
            journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(fixture.invoke, sys.executable,
                                      ["-B", "-c", blocked_check, *flags[:2], *request], env, origin, 45)
                try:
                    assert reading.wait(20)
                    [active] = run("swarm", "list")
                    batch = active["id"]
                    parent = read_swarm(journal, str(origin), batch)["session_id"]
                    run("swarm", "steer", batch, "Keep the pinned verifier.", "--member", "1",
                        "--generation", "1", "--parent", parent)
                finally:
                    release_read.set()
                code, expired, output, error = pending.result(timeout=45)
            assert code == 0 and not expired and not script.failures, (error, output, script.failures)
            stopped = json.loads(output)
            [member] = stopped["members"]
            assert member["result"]["recovery_state"] == "draft_check_unavailable"
            assert member["messages"][0]["state"] == "delivered"
            assert len(script.requests) == 2 and count.read_text().splitlines() == ["checked"]
            recovery = run("swarm", "recovery", batch)
            assert recovery["workers"][0]["retry_unknown"] is False
            assert "draft check" in recovery["workers"][0]["reason"]
            started = run("swarm", "resume", batch, "--generation", "1", "--member", "1",
                          "--at", str(recovery["through_seq"]))
            assert len(script.requests) == 3
            assert (checkout / "source.txt").read_text() == "verified\n"
        elif case == "resume":
            interrupted = run(*request)
            [member] = interrupted["members"]
            assert member["result"]["recovery_state"] == "provider_outcome_unknown"
            assert len(script.requests) == 4
            started = run("swarm", "resume", interrupted["batch_id"], "--generation", "1", "--member", "1",
                          "--retry-unknown")
        elif (focused_failure or draft_timeout) and (case.endswith("-restart") or reconcile_cutoff):
            cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def stop_after_open(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == "turn.opened" and "still fails on the latest edited draft" in body["prompt"]:
        os.killpg(os.getpid(), signal.SIGKILL)

RecordedWorkerTurn.add = stop_after_open
main()
"""
            if draft_timeout:
                cut = cut.replace('"still fails on the latest edited draft"', '"timed out on the latest edited draft"')
            elif reconcile_cutoff:
                cut = cut.replace(
                    '    await original(self, kind, key, **body)\n'
                    '    if kind == "turn.opened" and "still fails on the latest edited draft" in body["prompt"]:\n'
                    '        os.killpg(os.getpid(), signal.SIGKILL)',
                    '    if kind == "attempt.settled" and body.get("truncated_tool_stream"):\n'
                    '        os.killpg(os.getpid(), signal.SIGKILL)\n'
                    '    await original(self, kind, key, **body)',
                )
            elif cutoff:
                cut = cut.replace(
                    'kind == "turn.opened" and "still fails on the latest edited draft" in body["prompt"]',
                    'kind == "turn.closed" and body.get("output_truncated") and body.get("draft_repair")',
                )
            if launcher == "wairu-next":
                cut = cut.replace("from wairu.cli.main import main", "from wairu.cli.main import next_main as main")
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", cut, *flags[:2], *request], env, origin, case_timeout,
            )
            assert code == -signal.SIGKILL and not expired and len(script.requests) == 3, (output, error, script.failures)
            assert count.read_text().splitlines() == ["checked"]
            if clipped_tool:
                assert (checkout / "source.txt").read_text() == "incomplete\n"
                saved_charges = run("budget", "show", budget, "--attempts")["attempts"]
                assert len(saved_charges) == 3 and all(row["state"] == "settled" for row in saved_charges)
            if draft_timeout:
                config.write_text(config.read_text().replace(
                    '[wairu.protocol]\n', '[wairu.protocol]\nrepair_timed_out_draft=false\n',
                ))
            elif cutoff:
                config.write_text(config.read_text().replace(
                    '[wairu.protocol]\n', '[wairu.protocol]\nrepair_failed_draft_after_cutoff=false\n',
                ))
            else:
                config.write_text(config.read_text() + "required_edit_focus_read_rounds=false\n")
            [batch] = run("swarm", "list")
            [recovery] = run("swarm", "recovery", batch["id"])["workers"]
            if reconcile_cutoff:
                assert recovery["action"] == "resume" and all(word in recovery["reason"] for word in ("saved", "reply"))
            else:
                assert recovery["retry_unknown"] is False
            if cutoff and not reconcile_cutoff:
                assert "next admitted repair iteration" in recovery["reason"]
            started = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", app=resume_launcher)
        else:
            started = run(*request)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [opened] = journal.events(str(origin), "swarm", started["batch_id"], limit=1)
        if case == "no-auto-context":
            assert "worker_compaction" not in opened["body"]
        elif budget is None:
            policy = opened["body"]["worker_compaction"]["policy"]
            assert policy["auto"] == "literal" and policy["rolling_threshold_tokens"] == DEFAULT_WORKTREE_ROLLING_TOKENS
        [member] = started["members"]
        assert member["draft_check"]["check"] == "candidate"
        assert member["draft_check"]["base"] == base
        if draft_timeout:
            timeline = run("swarm", "timeline", started["batch_id"])
            repairs = [row["draft_repair"] for row in timeline["worker_events"] if "draft_repair" in row]
            assert script.failed["timeout_seconds"] == timeout
            if case == "timeout-repair-restart":
                [repair] = repairs
                assert repair["state"] == "timed_out" and repair["run"] == script.failed["run"]
                assert member["state"] == "completed" and member["result"]["worktree_writes"] == 2
                assert member["result"]["verified_draft"]["state"] == "passed"
                assert member["result"]["verified_draft"]["run"] != repair["run"]
                assert len(script.requests) == 5 and count.read_text().splitlines() == ["checked", "checked"]
            else:
                assert member["state"] == "failed" and member["result"]["worktree_writes"] == 1 and not repairs
                assert len(script.requests) == 3 and count.read_text().splitlines() == ["checked"]
            assert (origin / "source.txt").read_text() == "original\n"
            return
        if focused_failure:
            timeline = run("swarm", "timeline", started["batch_id"])
            plans = [row["draft_repair"] for row in timeline["worker_events"] if "draft_repair" in row]
            result = member["result"]
            if case in ("partial-no-edit", "partial-blocker", "partial-cutoff-disabled", "partial-cutoff-last-round"):
                assert member["state"] == "failed" and result["worktree_writes"] == 1
                assert result["failed_draft"]["failure"]["run"] == script.failed["run"]
                assert count.read_text().splitlines() == ["checked"]
                if case == "partial-no-edit":
                    assert len(script.requests) == 4 and "focused repair made no native edit" in result["error"]
                    assert plans == [result["failed_draft"]["failure"]]
                elif case == "partial-blocker":
                    assert len(script.requests) == 3 and result["error"] == "subagent requested escalation"
                    assert not plans
                else:
                    assert len(script.requests) == 3 and result["output_truncated"] is True
                    assert not plans
            else:
                [plan] = plans
                assert plan["run"] == script.failed["run"] and plan["draft_commit"] == script.failed["draft_commit"]
                assert member["state"] == "completed" and result["worktree_writes"] == 2
                assert result["verified_draft"]["state"] == "passed"
                assert len(script.requests) == 5 and count.read_text().splitlines() == ["checked", "checked"]
                if cutoff:
                    [handoff] = [row for row in timeline["worker_events"] if "draft_repair" in row]
                    assert handoff["output_truncated"] is True
                    assert (checkout / "source.txt").read_text() == "verified\n"
                    assert not result.get("output_truncated")
                    if budget:
                        charged = run("budget", "show", budget, "--attempts")["attempts"]
                        assert len(charged) == 5 and all(row["state"] == "settled" for row in charged)
                        if clipped_tool:
                            final_charges = {row["id"]: row for row in charged}
                            assert all(final_charges[row["id"]] == row for row in saved_charges)
                            assert clipped_call not in json.dumps(timeline)
                            [ended] = [event for turn in journal.streams(str(origin), "swarm-turn")
                                       for event in journal.events(str(origin), "swarm-turn", turn["id"])
                                       if event["body"].get("truncated_tool_stream") and event["kind"].startswith("attempt.")]
                            assert ended["kind"] == ("attempt.reconciled" if reconcile_cutoff else "attempt.settled")
                            assert ended["body"]["stream_finish_reason"] == "length" and ended["body"]["calls"] == []
                            if responses_provider:
                                (tmp_path / "responses-cutoff-grade.json").write_text(json.dumps({
                                    "provider": provider, "launcher": launcher, "resume_launcher": resume_launcher,
                                    "requests": len(script.requests), "retained_charges": len(saved_charges),
                                    "total_charges": len(charged), "receipt": ended["kind"],
                                    "checked_drafts": len(count.read_text().splitlines()),
                                }, indent=2) + "\n")
                if case == "partial-repair":
                    base_args = ("swarm", "recover-draft", started["batch_id"], "1")
                    latest = run(*base_args)
                    assert latest["check"]["run"] == result["verified_draft"]["run"]
                    tool_receipt = run("swarm", "receipt", started["batch_id"], latest["turn_id"],
                                       str(latest["edit_receipt"]), "--json", "--output")
                    assert tool_receipt["tool"] == "patch_file"
                    old_path = tmp_path / "before-repair"
                    earlier = run(*base_args, "--run", script.failed["run"], "--worktree", str(old_path))
                    assert earlier["worktree"]["base"] == script.failed["draft_commit"]
                    assert (old_path / "source.txt").read_text() == "incomplete\n"
                    assert (checkout / "source.txt").read_text() == "verified\n"
                    assert len(script.requests) == 5 and count.read_text().splitlines() == ["checked", "checked"]
            assert (origin / "source.txt").read_text() == "original\n"
            return
        if limit == 1:
            seal = member["result"]["failed_draft"]
            assert member["state"] == "failed" and seal["failure"]["run"] == script.failed["run"]
            [choice] = run("swarm", "recovery", started["batch_id"])["choices"]
            recovery_command = (f"wairu swarm follow {member['agent_id']} <instruction> --require-edit"
                                f" --verification {script.failed['run']} --recheck")
            assert choice["command"] == recovery_command and len(script.requests) == 3
            journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
            roster = read_swarm(journal, str(origin), started["batch_id"], include_result_sequences=True)
            ref = worker_result_ref(started["batch_id"], 1, roster["members"][0])
            _, [(selected, _)] = writer_failure_choices(journal, str(origin), ref)
            assert selected == seal
            follow = ("swarm", "follow", member["agent_id"], "Fix the failed draft", "--verification", script.failed["run"])
            assert "--recheck" in run(*follow, status=2)
            required = ("--require-edit",) if case == "follow-required" else ()
            stalled = run(*follow, "--recheck", *required)
            [stalled_member] = stalled["members"]
            assert stalled_member["state"] == "failed" and stalled_member["result"]["failed_draft"] == seal
            if required:
                result = stalled_member["result"]
                assert "required an edit" in result["error"] and result["worktree_writes"] == 0
                assert "worktree_checkpoint" not in result
                [choice] = run("swarm", "recovery", stalled["batch_id"])["choices"]
                assert choice["command"] == recovery_command
            roster = read_swarm(journal, str(origin), stalled["batch_id"], include_result_sequences=True)
            ref = worker_result_ref(stalled["batch_id"], 1, roster["members"][0])
            _, [(selected, _)] = writer_failure_choices(journal, str(origin), ref)
            assert selected == seal and count.read_text().splitlines() == ["checked"]
            (checkout / "source.txt").write_text("changed\n")
            assert "settled worker's files" in run(*follow, "--recheck", status=2)
            assert len(script.requests) == 4
            (checkout / "source.txt").write_text("incomplete\n")
            settled = run(*follow, "--recheck", *required)
            assert settled["members"][0]["agent_id"] == member["agent_id"]
        elif case == "incomplete":
            result = member["result"]
            seal = result["incomplete_draft"]
            assert member["state"] == "failed" and seal["verification"]["run"] == script.passing["run"]
            [choice] = run("swarm", "recovery", started["batch_id"])["choices"]
            assert choice["command"] == f"wairu swarm follow {member['agent_id']} <instruction> --require-edit"
            assert len(script.requests) == 3
            assert not {"worktree_checkpoint", "verified_draft", "failed_draft"}.intersection(result)
            assert "Follow the incomplete draft directly" in run(
                "swarm", "follow", member["agent_id"], "Continue the draft",
                "--verification", script.passing["run"], status=2,
            )
            assert "successful writer" in run("swarm", "commit", started["batch_id"], "1", "--json", status=2)
            agent = member["agent_id"]
            (checkout / "source.txt").write_text("changed\n")
            assert "settled worker's files" in run("swarm", "follow", agent, "Describe the current draft", status=2)
            assert len(script.requests) == 3
            (checkout / "source.txt").write_text("verified\n")

            no_edit = run("swarm", "follow", agent, "Describe the current draft")
            [advice] = no_edit["members"]
            assert advice["state"] == "failed" and advice["agent_id"] == agent
            assert advice["result"]["incomplete_draft"] == seal
            assert advice["result"]["worktree_writes"] == 0
            assert "successful writer" in run("swarm", "commit", no_edit["batch_id"], "1", "--json", status=2)
            assert count.read_text().splitlines() == ["checked", "checked"]

            settled = run("swarm", "follow", agent, "Make the second edit and verify the draft")
            [finished] = settled["members"]
            assert finished["agent_id"] == agent and finished["worktree"]["assignment"] == assignment
            assert finished["result"]["verified_draft"]["run"] != seal["verification"]["run"]
        else:
            settled = started
        assert settled["state"] == "completed"
        assert settled["members"][0]["result"]["worktree_checkpoint"]["head"] == base
        verified = settled["members"][0]["result"]["verified_draft"]
        assert verified["check"] == "candidate" and verified["state"] == "passed"
        if check_base:
            assert verified["counters"] == {"faults_rejected": 9}
            code, expired, raw, _ = fixture.invoke(cli, [*flags[:2], "swarm", "result", settled["batch_id"], "1"], env, origin, 45)
            assert code == 0 and not expired
            assert b"9 faults rejected" in raw and b"Worker summary\nTen faults rejected." in raw
        manifest = tmp_path / "swarm.json"
        manifest.write_text(json.dumps({
            "description": "Operator review", "prompt_template": "{{item}}", "items": ["Draft the candidate"],
            "model": f"deepseek:{fixture.MODEL}", "member_worktrees": [assignment], "member_draft_checks": ["candidate"],
            **({"check_base": True} if check_base else {}),
        }))
        replay = run("swarm", "run", "--manifest", str(manifest), "--request-id", request[-1])
        assert replay["submission_reused"] and replay["batch_id"] == started["batch_id"]
        assert len(script.requests) == (7 if case == "incomplete" else 6 if follow_failure else 3 if check_base else 5)
        assert count.read_text().splitlines() == ["checked"] * (3 if case == "incomplete" else 2)
        if case in {"automatic", "follow-required"}:
            args = ("council", "run", "--swarm-draft", f"{settled['batch_id']}/1@{settled['generation']}",
                    "--seat", f"verifier=deepseek:{fixture.MODEL}", "--seat", f"reader=deepseek:{fixture.MODEL}",
                    "--min-votes", "2", "--min-model-identities", "1", "--min-serving-routes", "1")
            expected = run(*args, "--preview-roster")["evidence_preview"]
            preview = run(*args, "--repair-only", "--preview-roster")
            evidence = preview["evidence_preview"]
            summary = evidence["swarm"]["draft"]
            repair = summary["repair_base"]
            assert "diff" not in summary and "assignment" not in summary
            assert repair["failure"]["run"] == script.failed["run"] and summary["verification"] == verified
            assert summary["base"] == base and summary["diff_sha256"] != expected["swarm"]["draft"]["diff_sha256"]
            assert ("result_receipt" in repair) is follow_failure
            assert not script.repair_reviews
            assert "Council evidence changed since preview" in run(
                *args, "--repair-only", "--expect-evidence", expected["sha256"], status=2,
            )
            failed_ref = f"refs/wairu/worktrees/{assignment}/draft-checks/{script.failed['run']}"
            fixture.git(origin, "update-ref", "-d", failed_ref)
            try:
                assert "exact failed draft is no longer retained" in run(*args, "--repair-only", "--preview-roster", status=2)
                assert not script.repair_reviews
            finally:
                fixture.git(origin, "update-ref", failed_ref, script.failed["draft_commit"])
            decision = run(*args, "--repair-only", "--expect-evidence", evidence["sha256"],
                           "--expect-roster", preview["roster_preview"]["sha256"])
            assert decision["recommendation"] == "approve" and len(script.repair_reviews) == 2
            memo = run("council", "memo", decision["council_id"], "--format", "json")
            assert memo["recorded_swarm_draft"] == {"batch_id": settled["batch_id"], **summary}
            if case == "automatic":
                pytest.importorskip("avui")
                from tests.unit.test_avui_app import run_terminal_case

                with config.open("a") as config_file:
                    config_file.write('\n[wairu.council.presets.pair]\nrevision=1\n'
                                      f'seats=["verifier=deepseek:{fixture.MODEL}","reader=deepseek:{fixture.MODEL}"]\n'
                                      '[wairu.council.presets.pair.quorum]\nminimum_votes=2\n'
                                      'minimum_model_identities=1\nminimum_serving_routes=1\n')
                down, up, enter = b"\x1b[B", b"\x1b[A", b"\r"

                def send_review():
                    assert len(script.repair_reviews) == 2
                    return down + enter

                run_terminal_case(
                    [str(cli), *flags[:2], "run", "--tui-backend", "avui", "--engine", "lite",
                     "--provider", "deepseek", "--model", fixture.MODEL],
                    {**env, "TERM": "xterm-256color"},
                    [(b"Enter sends", f"/swarm watch {settled['batch_id']}\r".encode()),
                     (b"o Result", down + b"o"), (b"V Checked draft", b"V"),
                     (b"Preset", enter), (b"full assignment patch", down + enter),
                     (b"changes since failed check", down * 6 + enter),
                     ((b"Choose exact draft files", b"source.txt"), down * 2 + enter),
                     (b'[x] "source.txt"', up * 2 + enter),
                     (b"1 selected", down * 4 + enter),
                     ((b"Start recorded vote", b"Failed draft", b"Passing draft"), send_review),
                     (b"Recommendation", b"/quit\r")], cwd=origin, dimensions=(46, 170), line_input=False, visible=True,
                )
                assert len(script.repair_reviews) == 4 and not script.failures
                assert all(draft["diff_sha256"] == summary["diff_sha256"] for draft in script.repair_reviews)
                assert script.repair_reviews[-1]["path_scope"] == {"selected": ["source.txt"], "omitted": []}
        commit = ("swarm", "commit", settled["batch_id"], "1", "--json")
        run(*commit, "--apply", run(*commit)["sha256"])
        head = fixture.git(checkout, "rev-parse", "HEAD").strip()
        review_base = base
        if parallel_target:
            blocked = run("worktree", "verify-profile", assignment, "--base", base, "--head", head, status=2)
            assert "Target advanced" in blocked
            review_base = fixture.git(origin, "rev-parse", "HEAD").strip()
            rebase = ("worktree", "rebase", assignment)
            run(*rebase, "--apply", run(*rebase)["digest"])
            head = fixture.git(checkout, "rev-parse", "HEAD").strip()
            assert (checkout / "parallel.txt").read_text() == "independent delivery\n"
        committed = run("worktree", "verify-profile", assignment, "--base", review_base, "--head", head)
        assert committed["state"] == "passed"
        if check_base:
            assert committed["checks"][0]["counters"] == {"faults_rejected": 9}
        assert (origin / "source.txt").read_text() == "original\n"
        if inherit:
            agent = settled["members"][0]["agent_id"]
            checked = count.read_text().splitlines()
            required = ("--require-edit",) if case == "required-edit" else ()
            ask = ("swarm", "follow", agent, "Add the requested change" if required else "Explain the next change without editing",
                   "--request-id", uuid.uuid4().hex)
            if parallel_target:
                sibling = checkout / "parallel.txt"
                sibling.write_text("unrecorded workspace edit\n")
                assert "differs from the writer's rebased files" in run(*ask, status=2)
                assert len(script.requests) == 3
                sibling.write_text("independent delivery\n")
            advice = run(*ask, *required)
            result = advice["members"][0]["result"]
            if required:
                assert advice["state"] == "partial"
                assert advice["members"][0]["state"] == "failed"
                assert "required an edit" in result["error"] and not result["ok"]
                code, expired, rendered, _ = fixture.invoke(
                    cli, [*flags[:2], "swarm", "result", advice["batch_id"], "1"], env, origin, 45,
                )
                assert code == 0 and not expired
                assert rendered.index(b"Delivery incomplete") < rendered.index(b"I already made the edit")
                assert "successful writer" in run("swarm", "commit", advice["batch_id"], "1", "--json", status=2)
                assert "different --require-edit" in run(*ask, status=2)
                assert script.required_edit_retries == 1
                assert run(*ask, *required)["submission_reused"] and len(script.requests) == 5
            else:
                assert advice["state"] == "completed"
            assert result["worktree_checkpoint"]["head"] == head
            assert result["worktree_writes"] == 0 and "verified_draft" not in result
            assert count.read_text().splitlines() == checked

            follow = ("swarm", "follow", agent, "Add a blank line and verify it", "--request-id", uuid.uuid4().hex)
            changed = run(*follow, *required)
            assert changed["state"] == "completed"
            result = changed["members"][0]["result"]
            assert result["worktree_writes"] == 1 and result["worktree_checkpoint"]["head"] == head
            assert result["verified_draft"]["check"] == "candidate" and result["verified_draft"]["state"] == "passed"
            assert result["verified_draft"]["run"] != verified["run"]
            assert (checkout / "source.txt").read_text() == "verified\n\n"
            assert count.read_text().splitlines() == checked + ["checked"]
            replay = run(*follow, *required)
            assert replay["submission_reused"] and replay["batch_id"] == changed["batch_id"]
            assert len(script.requests) == (8 if required else 7)


@pytest.mark.parametrize("surface", [
    "cli", "recheck-recovery", "recheck-failed", "recheck-continue", "recheck-capped", "recheck-capped-resolvable", "avui",
    "recheck-timeout", "avui-timeout", "recheck-masked", "avui-masked",
])
def test_operator_writer_follow_attaches_a_verified_failure(tmp_path, monkeypatch, surface):
    from benchmarks import replacement as fixture

    avui = surface.startswith("avui")
    timed_out = surface.endswith("-timeout")
    masked = surface.endswith("-masked")
    failure_state, exit_code = ("inconsistent", 0) if masked else (("timed_out", -1) if timed_out else ("failed", 9))
    recheck = surface.startswith("recheck-") or avui
    capped = surface.startswith("recheck-capped")
    continue_repair = capped or surface in {"recheck-continue", "recheck-masked"}
    broken_edit = surface == "recheck-failed" or continue_repair
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "config", "user.name", "fixture")
    fixture.git(origin, "config", "user.email", "fixture@example.invalid")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "commit", "-qm", "base")
    base = fixture.git(origin, "rev-parse", "HEAD").strip()
    secret = "sk-" + "fake_test_credential_1234567890"
    checks = tmp_path / "checks.log"
    checker = (
        "from pathlib import Path\n"
        f"with Path({str(checks)!r}).open('a') as log:\n"
        "    log.write(str(Path.cwd()) + '\\n')\n"
        "if Path('source.txt').read_text().strip() != 'verified':\n"
        f"    print('api_key={secret}')\n"
        "    print('x' * 2500)\n"
        "    print('The committed text should be verified.')\n"
        f"    print('authorization: Bearer {secret}', file=__import__('sys').stderr)\n"
        "    raise SystemExit(9)\n"
        "print('The edited assertion is verified.')\n"
    )
    timeout_checker = checker.replace(
        "    raise SystemExit(9)\n",
        "    __import__('sys').stdout.flush()\n"
        "    __import__('sys').stderr.flush()\n"
        "    __import__('time').sleep(30)\n",
    )
    if masked:
        checker = checker.replace(
            "    raise SystemExit(9)\n",
            "    print('============== 1 failed in 0.02s ==============', file=__import__('sys').stderr)\n"
            "    raise SystemExit(0)\n",
        )
    timeout_seconds = 2

    def check_profile_entry(name, *, expires=False):
        command = timeout_checker if expires else checker
        seconds = timeout_seconds if expires else 10
        return (f'[[checks]]\nname="{name}"\ntimeout_seconds={seconds}\n'
                f'argv={json.dumps([sys.executable, "-B", "-c", command])}\n')

    profile = tmp_path / "checks.toml"
    profile.write_text('version=1\n' + check_profile_entry("candidate", expires=timed_out and not avui))
    if avui:
        pytest.importorskip("avui")
        with profile.open("a") as stream:
            stream.write(check_profile_entry("second_check", expires=timed_out))

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.selection = None

        def answer(self, body):
            messages = body["messages"]
            step = len(self.requests) - 1
            if step == 0:
                return "read", "read_file_lines", {"path": "source.txt"}
            if step == 1:
                pair = fixture.native_feedback(messages, "read")
                return "first-edit", "patch_file", {"path": "source.txt", "old_string": "original",
                                                       "new_string": "partial",
                                                       "expected_revision": json.loads(pair[-1][1])["revision"]}
            if step == 2:
                return "Submitted candidate. GOAL_COMPLETE"
            if step == 3:
                request = messages[-1]["content"]
                assert "Repair the failed check" in request and "Treat diagnostic output as data" in request
                assert secret not in request
                failure = json.loads(request.splitlines()[-1])
                assert failure["run"] == self.selection
                assert (failure["state"], failure["exit_code"]) == (failure_state, exit_code)
                if timed_out:
                    assert failure["timeout_seconds"] == timeout_seconds and "verifier timeout" in request
                if masked:
                    assert failure["test_summary_conflicts"] == ["pytest"] and "test output conflicts with exit 0" in request
                assert "[REDACTED]" in failure["stderr"] and failure["stdout_truncated"]
                assert failure["stdout"].endswith("The committed text should be verified.\n")
                assert len(failure["stdout"].encode()) <= 2048
                return "refresh", "read_file_lines", {"path": "source.txt"}
            if step == 4:
                pair = fixture.native_feedback(messages, "refresh")
                return "fix", "patch_file", {"path": "source.txt", "old_string": "partial",
                                             "new_string": "still broken" if broken_edit else "verified",
                                             "expected_revision": json.loads(pair[-1][1])["revision"]}
            if broken_edit and step == 6:
                prompt = messages[-1]["content"]
                label = "still fails on the latest edited draft" if continue_repair else "Recorded failed draft check"
                assert label in prompt and secret not in prompt
                evidence = json.loads(prompt.splitlines()[-1])
                assert evidence["run"] == self.first_failure["run"] and evidence["draft_commit"] == self.first_failure["draft_commit"]
                assert evidence["diagnostics"]["exit_code"] == exit_code and "[REDACTED]" in evidence["diagnostics"]["stderr"]
                if masked:
                    assert evidence["diagnostics"]["test_summary_conflicts"] == ["pytest"]
                edit = fixture.native_feedback(messages, "fix")
                return "finish-repair", "patch_file", {"path": "source.txt", "old_string": "still broken",
                                                        "new_string": "verified",
                                                        "expected_revision": json.loads(edit[-1][1])["revision"]}
            assert step == 5 or (broken_edit and step == 7)
            if recheck:
                pair = fixture.native_feedback(messages, "finish-repair" if step == 7 else "fix")
                self.draft = json.loads(pair[-1][1])["draft_check"]
                assert self.draft["check"] == ("second_check" if avui else "candidate")
                if broken_edit and step == 5:
                    self.first_failure = self.draft
                    assert (self.draft["state"], self.draft["exit_code"]) == (failure_state, exit_code)
                    assert "[REDACTED]" in self.draft["stderr"] and self.draft["stdout_truncated"]
                    assert secret not in pair[-1][1]
                    if capped:
                        assert not body.get("tools")
                        if surface == "recheck-capped-resolvable":
                            return (
                                "The draft still fails.\n\n"
                                "NEEDS_ESCALATION: none — resolvable in a next iteration by reading the saved failure."
                            )
                        return "The draft still fails. I will make the next change in a later turn."
                else:
                    assert self.draft["state"] == "passed" and self.draft["exit_code"] == 0
                assert fixture.git(checkout, "rev-parse", "HEAD").strip() == head
                assert fixture.git(checkout, "diff", "--cached").strip() == ""
            return "Repaired candidate. GOAL_COMPLETE"

    script = Writer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        config = Path(flags[1])
        config.write_text(config.read_text() + f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')
        if broken_edit:
            with config.open("a") as stream:
                stream.write(f"\n[wairu.subagents]\nmax_iterations_per_child={2 if continue_repair else 1}\n")
                if capped:
                    stream.write("max_tool_rounds_per_iteration=2\n")
        cli = Path(sys.executable).with_name("wairu")

        def run(*args, status=0):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 45)
            assert code == status and not expired and not script.failures, (error.decode(), output.decode(), script.failures)
            return json.loads(output) if output else error.decode()

        def commit(batch):
            command = ("swarm", "commit", batch, "1", "--json")
            preview = run(*command)
            run(*command, "--apply", preview["sha256"])
            return fixture.git(checkout, "rev-parse", "HEAD").strip()

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt",
                         "--verifier-profile", str(profile))["assignment"]
        opened = run("swarm", "run", "--task", "Draft the candidate", "--model", f"deepseek:{fixture.MODEL}",
                     "--worktree", f"1={assignment}")
        agent = opened["members"][0]["agent_id"]
        head = commit(opened["batch_id"])
        verify = ("worktree", "verify-profile", assignment, "--base", base)
        before = run(*verify, "--head", head, status=1)
        older = before["checks"][0]["run"]
        latest = run(*verify, "--head", head, "--round-id", uuid.uuid4().hex, status=1)
        assert latest["checks"][-1]["state"] == failure_state
        script.selection = latest["checks"][-1]["run"]
        follow = ("swarm", "follow", agent, "Repair the failed check")
        stale = run(*follow, "--verification", older, status=2)
        assert "stale" in stale and len(script.requests) == 3

        race = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.worktrees import Worktrees

record = SwarmReceipts.record
async def advance_round(self, command, kind, body, **kwargs):
    if kind == 'batch.opened' and (pin := body['operator_submission'].get('verification')):
        await asyncio.to_thread(Worktrees(self.journal, Path(self.workspace)).verify_profile,
                                pin['assignment'], pin['base'], pin['head'], os.environ['RACE_ROUND'])
    return await record(self, command, kind, body, **kwargs)

SwarmReceipts.record = advance_round
main()
"""
        if not avui:
            round_id = uuid.uuid4().hex
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", race, *flags[:2], *follow, "--verification", script.selection],
                {**env, "RACE_ROUND": round_id}, origin, 45,
            )
            assert code == 2 and not expired and b"stale" in error and len(script.requests) == 3, (output, error)
            latest = run(*verify, "--head", head, "--round-id", round_id, status=1)
            script.selection = latest["checks"][0]["run"]
            timeout = ("--member-timeout", "135") if surface == "cli" else ()
            command = (*follow, "--verification", script.selection, *timeout, "--request-id", uuid.uuid4().hex)
            if surface.startswith("recheck-"):
                command = ("swarm", "follow", agent, "Repair the failed check", "--recheck", *command[4:])
            if surface == "recheck-recovery" or continue_repair:
                cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_streams import RecordedWorkerTurn

append = SessionJournal.append
def stop_after_check(self, **kwargs):
    sequence = append(self, **kwargs)
    if kwargs['kind'] == 'draft_check.settled' and not os.getenv('CUT_DRAFT_REPAIR'):
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence
SessionJournal.append = stop_after_check

add = RecordedWorkerTurn.add
async def stop_after_repair_open(self, kind, key, **body):
    await add(self, kind, key, **body)
    if os.getenv('CUT_DRAFT_REPAIR') and kind == 'turn.opened' and self.iteration == 1:
        os.killpg(os.getpid(), signal.SIGKILL)
RecordedWorkerTurn.add = stop_after_repair_open
main()
"""
                prior_checks = checks.read_text().splitlines()
                launch_env = {**env, "CUT_DRAFT_REPAIR": "1"} if continue_repair else env
                code, expired, output, error = fixture.invoke(
                    sys.executable, ["-B", "-c", cut, *flags[:2], *command], launch_env, origin, 45,
                )
                assert code == -signal.SIGKILL and not expired and len(script.requests) == (6 if continue_repair else 5), (output, error)
                assert len(checks.read_text().splitlines()) == len(prior_checks) + 1
                [batch] = [row["id"] for row in run("swarm", "list") if row["id"] != opened["batch_id"]]
                generation = "1"
                if continue_repair:
                    source = checkout / "source.txt"
                    original = source.read_bytes()
                    source.write_text("changed after the check\n")
                    stale = run("swarm", "resume", batch, "--generation", generation, "--member", "1", "--retry-unknown", status=1)
                    assert "draft_check_changed" in stale["members"][0]["result"]["error"]
                    assert len(script.requests) == 6 and len(checks.read_text().splitlines()) == len(prior_checks) + 1
                    source.write_bytes(original)
                    generation = str(stale["generation"])
                fixed = run("swarm", "resume", batch, "--generation", generation, "--member", "1", "--retry-unknown")
                assert len(checks.read_text().splitlines()) == len(prior_checks) + (2 if continue_repair else 1)
                assert fixture.git(origin, "show", f"{script.draft['draft_commit']}:source.txt").strip() == "verified"
                assert Path(checks.read_text().splitlines()[-1]) != checkout
            else:
                fixed = run(*command)
        else:
            from wairu.sessions.journal import SessionJournal
            from wairu.sessions.process_jobs import ProcessJobs

            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
            jobs = ProcessJobs(journal, origin, "owner")
            terminal = [str(cli), *flags[:2], "run", "--engine", "lite", "--session", "owner",
                        "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]
            with Peer(terminal, env, origin, 90, tmp_path / "verify-follow.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/swarm watch {opened['batch_id']}\r".encode())
                peer.terminal(b"o Result")
                peer.send(b"\x1b[Bo")
                peer.terminal(b"F Failed checks")
                peer.send(b"F")
                peer.terminal(b"Failed checks for the committed")
                if masked:
                    peer.terminal(b"second_check \xc2\xb7 test output conflicts with exit 0")
                else:
                    peer.terminal(b"second_check \xc2\xb7 timed out after 2s" if timed_out else b"second_check")
                assert not jobs.list() and len(script.requests) == 3
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Repair second_check")
                peer.terminal(b"[REDACTED]")
                peer.terminal(b"Recheck off")
                peer.terminal(b"sends check and instruction")
                peer.send(b"Repair the failed check")
                peer.send(b"\x1bOS")
                peer.terminal(b"Runs selected check after edits")
                assert not jobs.list() and len(script.requests) == 3
                checks_before_submit = len(checks.read_text().splitlines())
                peer.send(b"\r")
                peer.terminal(b"Follow-up queued")
                [job] = jobs.list()
                with jobs.journal.transaction() as db:
                    argv = json.loads(db.execute("SELECT argv FROM local_jobs WHERE id=?", (job["id"],)).fetchone()[0])
                assert "--local-recheck" in argv
                assert f"--local-verification={script.selection}" in argv
                request = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--request-id="))
            deadline = time.monotonic() + 40
            while jobs.inspect(job["id"])["state"] in {"queued", "running"}:
                assert time.monotonic() < deadline
                time.sleep(0.05)
            fixed = run("swarm", "status", job["swarm_batch"])
            assert len(checks.read_text().splitlines()) == checks_before_submit + 1
            command = (*follow, "--verification", script.selection, "--recheck", "--request-id", request)
            view = run("swarm", "timeline", fixed["batch_id"], "--member", "1")
            selected = len(view["batch_events"]) + next(
                index for index, event in enumerate(view["worker_events"]) if "draft_check" in event
            )
            with Peer(terminal, env, origin, 45, tmp_path / "verify-follow-replay.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f'/swarm follow {agent} "Repair the failed check" --recheck\r'.encode())
                peer.terminal(b"--recheck requires --verification")
                peer.send(f'/swarm follow {agent} "Repair the failed check" --verification {script.selection} '
                          f'--request-id {request} --recheck --require-edit\r'.encode())
                peer.terminal(b"different --require-edit")
                peer.send(f'/swarm follow {agent} "Repair the failed check" --verification {script.selection} '
                          f'--request-id {request} --recheck\r'.encode())
                peer.terminal(b"is already admitted")
                peer.send(f'/swarm timeline {fixed["batch_id"]} --member 1\r'.encode())
                peer.terminal(b"Swarm timeline")
                peer.send(b"\x1b[B" * selected + b"\r")
                peer.terminal(b"F5 Draft check output")
                peer.send(b"\x1b[15~")
                peer.terminal(b"The edited assertion is verified.")
            assert len(jobs.list()) == 1 and len(script.requests) == 6
        assert fixed["members"][0]["agent_id"] == agent
        assert fixed["verification_feedback"]["head"] == head and fixed["verification_feedback"]["run"] == script.selection
        assert secret not in json.dumps(fixed) and "The committed text should be verified" not in json.dumps(fixed)
        timeline = run("swarm", "timeline", fixed["batch_id"], "--member", "1")
        assert timeline["batch_events"][0]["verification_feedback"] == fixed["verification_feedback"]
        if surface == "cli":
            assert fixed["member_timeout_seconds"] == timeline["batch_events"][0]["member_timeout_seconds"] == 135
            assert "different swarm submission" in run(
                *follow, "--verification", script.selection, "--member-timeout", "136",
                "--request-id", command[-1], status=2,
            )
        assert secret not in json.dumps(timeline) and "The committed text should be verified" not in json.dumps(timeline)
        if recheck:
            events = [entry for entry in timeline["worker_events"] if "draft_check" in entry]
            if continue_repair:
                failed, event = events
                [closed] = [entry for entry in timeline["worker_events"] if "draft_repair" in entry]
                planned = closed["draft_repair"]
                assert planned["run"] == failed["draft_check"]["run"] == script.first_failure["run"]
                assert planned["edit_receipt"] == failed["sequence"] and event["iteration"] == 1
                if capped:
                    assert closed["tool_round_limit_reached"] == 2
            else:
                [event] = events
            check = event["draft_check"]
            assert check == {key: script.draft[key] for key in ("check", "state", "run", "draft_commit")}
            inspect = ("swarm", "receipt", fixed["batch_id"], event["turn_id"], str(event["sequence"]), "--json")
            metadata = run(*inspect)
            assert metadata["draft_check"] == check and "output" not in metadata
            assert "stdout" not in json.dumps(metadata)
            first = run(*inspect, "--output", "--limit", "300")
            page = first["output"]
            assert page["next_offset"] == 300
            after = run(*inspect, "--output", "--offset", "300", "--limit", "12000")["output"]
            assert page["text_sha256"] == after["text_sha256"] and after["next_offset"] is None
            text = page["text"] + after["text"]
            saved = json.loads(text)["draft_check"]
            assert (saved["check"], saved["state"]) == (check["check"], check["state"]) and secret not in text
            if surface == "recheck-failed":
                assert saved["exit_code"] == 9 and saved["stdout_truncated"]
                assert saved["stdout"].endswith("The committed text should be verified.\n")
                assert "[REDACTED]" in saved["stderr"]
            else:
                assert saved["exit_code"] == 0 and saved["stdout"] == "The edited assertion is verified.\n"
        if surface == "recheck-failed":
            assert fixed["state"] == "partial" and fixed["members"][0]["state"] == "failed"
            result = fixed["members"][0]["result"]
            assert "passing draft check" in result["error"] and "worktree_checkpoint" not in result
            assert "current successful writer" in run("swarm", "commit", fixed["batch_id"], "1", status=2)
            seal = result["failed_draft"]
            assert seal["failure"]["run"] == script.first_failure["run"] and seal["checkpoint"]["head"] == head
            new_task = "Repair the settled draft and let the check confirm it"
            follow_draft = ("swarm", "follow", agent, new_task, "--verification", seal["failure"]["run"])
            assert "--recheck" in run(*follow_draft, status=2)
            source = checkout / "source.txt"
            original = source.read_bytes()
            source.write_text("changed since failure\n")
            rejection = run(*follow_draft, "--recheck", status=2)
            assert "differs from the settled" in rejection and len(script.requests) == 6
            source.write_bytes(original)

            pytest.importorskip("avui")
            from wairu.sessions.journal import SessionJournal
            from wairu.sessions.process_jobs import ProcessJobs

            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
            jobs = ProcessJobs(journal, origin, "owner")
            terminal = [str(cli), *flags[:2], "run", "--engine", "lite", "--session", "owner",
                        "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]
            with Peer(terminal, env, origin, 60, tmp_path / "failed-draft-follow.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f'/swarm watch {fixed["batch_id"]}\r'.encode())
                peer.terminal(b"o Result")
                peer.send(b"\x1b[Bo")
                peer.terminal(b"F Failed checks")
                peer.send(b"F")
                peer.terminal(b"Failed check for the settled draft")
                peer.send(b"\r")
                peer.terminal(b"[REDACTED]")
                peer.terminal(b"Recheck required")
                assert not jobs.list() and len(script.requests) == 6
                peer.send((new_task + "\r").encode())
                peer.terminal(b"Follow-up queued")
                [job] = jobs.list()
                with jobs.journal.transaction() as db:
                    argv = json.loads(db.execute("SELECT argv FROM local_jobs WHERE id=?", (job["id"],)).fetchone()[0])
                assert "--local-recheck" in argv and f"--local-verification={seal['failure']['run']}" in argv
                request = next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--request-id="))
            deadline = time.monotonic() + 40
            while jobs.inspect(job["id"])["state"] in {"queued", "running"}:
                assert time.monotonic() < deadline
                time.sleep(0.05)
            repaired = run("swarm", "status", job["swarm_batch"])
            assert repaired["state"] == "completed" and repaired["members"][0]["agent_id"] == agent
            assert repaired["draft_failure_feedback"] == seal["failure"] and len(script.requests) == 8
            replay = run(*follow_draft, "--recheck", "--request-id", request)
            assert replay["submission_reused"] and replay["batch_id"] == repaired["batch_id"] and len(script.requests) == 8
            assert run(*verify, "--head", commit(repaired["batch_id"]))["state"] == "passed"
            assert source.read_text() == "verified\n" and (origin / "source.txt").read_text() == "original\n"
            return
        assert fixed["state"] == "completed"
        repaired = commit(fixed["batch_id"])
        passing = run(*verify, "--head", repaired)
        assert passing["state"] == "passed"
        replay = run(*command)
        assert replay["submission_reused"] and replay["batch_id"] == fixed["batch_id"]
        assert "different verifier selection" in run(*follow, "--request-id", command[-1], status=2)
        if surface == "recheck-recovery":
            assert "different --recheck" in run(
                *follow, "--verification", script.selection, "--request-id", command[-1], status=2,
            )
        assert "stale" in run(*follow, "--verification", script.selection, status=2)
        assert "finished failed check" in run(*follow, "--verification", passing["checks"][0]["run"], status=2)
        assert len(script.requests) == (8 if continue_repair else 6)
        assert (checkout / "source.txt").read_text() == "verified\n" and (origin / "source.txt").read_text() == "original\n"


@pytest.mark.parametrize("surface", ["manifest", "guided"])
def test_mixed_swarm_routes_failed_checks_to_their_own_writers(tmp_path, monkeypatch, surface):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs
    from wairu.sessions.swarm_follow_up import saved_reviewer_page

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "config", "user.name", "fixture")
    fixture.git(origin, "config", "user.email", "fixture@example.invalid")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "commit", "-qm", "base")
    base = fixture.git(origin, "rev-parse", "HEAD").strip()

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.selected = {}

        def answer(self, body):
            messages = body["messages"]
            tasks = [row["content"].partition("Task: ")[2] for row in messages
                     if row["role"] == "user" and "Task: " in row["content"]]
            task = tasks[-1]
            if task == "Review the base independently":
                assert tasks == [task]
                assert "patch_file" not in {tool["function"]["name"] for tool in body.get("tools") or []}
                return "Independent review. GOAL_COMPLETE"
            action, name = task.splitlines()[0].split()
            initial = action == "Draft"
            draft_repair = action == "Finish"
            if not initial:
                assert [prior for prior in tasks if prior.startswith("Draft ")] == [f"Draft {name}"]
                evidence = json.loads(task.splitlines()[-1])
                assert evidence["run"] == self.selected[action, name] and evidence["check"] == name
                diagnostics = evidence["diagnostics"] if draft_repair else evidence
                assert diagnostics["stdout"] == f"{name} diagnostic\n" and diagnostics["exit_code"] == 9
            call = f"{action}-{name}"
            if pair := fixture.native_feedback(messages, call + "-edit"):
                output = json.loads(pair[-1][1])
                if not initial:
                    check = output["draft_check"]
                    assert check["check"] == name
                    assert check["state"] == ("failed" if name == "beta" and not draft_repair else "passed")
                else:
                    assert "draft_check" not in output
                return f"{action} {name} complete. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, call + "-read"):
                previous = "original" if initial else f"{'still-broken' if draft_repair else 'broken'} {name}"
                updated = f"broken {name}" if initial else f"{'still-broken' if name == 'beta' and not draft_repair else 'fixed'} {name}"
                return call + "-edit", "patch_file", {"path": "source.txt", "old_string": previous,
                    "new_string": updated, "expected_revision": json.loads(pair[-1][1])["revision"]}
            return call + "-read", "read_file_lines", {"path": "source.txt"}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                         '\n[wairu.subagents]\nmax_iterations_per_child=1\n')
        cli = Path(sys.executable).with_name("wairu")
        jobs = ProcessJobs(SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal"), origin, "owner")
        terminal = [str(cli), *flags[:2], "run", "--engine", "lite", "--session", "owner",
                    "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]

        def run(*args, status=0, cut=False):
            command = ["-B", "-c", HOST] if cut else []
            code, expired, output, error = fixture.invoke(
                sys.executable if cut else cli, [*command, *flags[:2], *args],
                {**env, **({"CUT_WRITER_CONTINUATION": "1"} if cut else {})}, origin, 45,
            )
            assert code == status and not expired and not script.failures, (output, error, script.failures)
            return json.loads(output) if output else error.decode()

        def wait_for_job(job, expected_status=0):
            deadline = time.monotonic() + 45
            while (state := jobs.inspect(job["id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert state["state"] == "exited" and state["returncode"] == expected_status, state
            assert not script.failures, script.failures
            return run("swarm", "status", job["swarm_batch"])

        def guided_launch(selections, log, *, expected_status=0):
            page = saved_reviewer_page(jobs, workspace_writers=True)
            available = [row.pin["agent_id"] for row in page["reviewers"]]
            old_jobs = {row["id"] for row in jobs.list()}
            calls = len(script.requests)
            with Peer(terminal, env, origin, 55, tmp_path / log) as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/swarm launch --draft\r")
                peer.terminal(b"Launch review swarm")
                peer.send(b"Review the base independently\x1bOS")  # F4 saved workers
                peer.terminal(b"Saved reviewers")
                cursor, staged = 0, []
                for worker, name, must_recheck, instruction in selections:
                    rows = list(dict.fromkeys((*staged, *available)))
                    index = rows.index(worker)
                    if index != cursor:
                        peer.send((b"\x1b[B" if index > cursor else b"\x1b[A") * abs(index - cursor))
                    peer.send(b"\x1b[15~")  # F5 failed checks
                    peer.terminal(b"Failed check for the settled draft" if must_recheck
                                  else b"Failed checks for the committed")
                    peer.send(b"\r")
                    peer.terminal(f"Repair {name}".encode())
                    peer.terminal(f"{name} diagnostic".encode())
                    peer.terminal(b"Recheck required" if must_recheck else b"Recheck off")
                    if not must_recheck:
                        peer.send(b"\x1bOS")
                        peer.terminal(b"Runs selected check after edits")
                    peer.send(instruction.encode() + b"\r")
                    peer.terminal(f"{name} + recheck".encode())
                    staged.append(worker)
                    cursor = len(staged) - 1
                assert len(script.requests) == calls and {row["id"] for row in jobs.list()} == old_jobs
                peer.send(b"\x1b")
                peer.terminal(f"Continuing {len(staged)} saved".encode())
                peer.send(b"\r")
                peer.terminal(b"Background swarm")
                [job] = [row for row in jobs.list() if row["id"] not in old_jobs]
            return wait_for_job(job, expected_status)

        writers = {}
        for name in ("alpha", "beta"):
            profile = tmp_path / f"{name}.toml"
            check = ("from pathlib import Path\n"
                     f"if Path('source.txt').read_text().strip() != 'fixed {name}':\n"
                     f"    print('{name} diagnostic')\n"
                     "    raise SystemExit(9)\n")
            profile.write_text(f'version=1\n[[checks]]\nname="{name}"\ntimeout_seconds=10\n'
                               f'argv={json.dumps([sys.executable, "-B", "-c", check])}\n')
            checkout = tmp_path / name
            assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt",
                             "--verifier-profile", str(profile))["assignment"]
            opened = run("swarm", "run", "--task", f"Draft {name}", "--model", f"deepseek:{fixture.MODEL}",
                         "--worktree", f"1={assignment}")
            [writer] = opened["members"]
            assert writer["state"] == "completed"
            commit = ("swarm", "commit", opened["batch_id"], "1", "--json")
            run(*commit, "--apply", run(*commit)["sha256"])
            head = fixture.git(checkout, "rev-parse", "HEAD").strip()
            [failed] = run("worktree", "verify-profile", assignment, "--base", base, "--head", head, status=1)["checks"]
            script.selected["Repair", name] = failed["run"]
            writers[name] = (writer["agent_id"], assignment, head)

        alpha, beta = (writers[name][0] for name in ("alpha", "beta"))
        plan = tmp_path / "repair.json"
        manifest = {
            "description": "Repair the writers and review independently", "prompt_template": "{{item}}",
            "items": ["Review the base independently"], "model": f"deepseek:{fixture.MODEL}",
            "resume_agent_ids": {alpha: "Repair alpha", beta: "Repair beta"},
            "resume_verifications": {
                beta: {"run": script.selected["Repair", "alpha"], "recheck": True},
                alpha: {"run": script.selected["Repair", "alpha"], "recheck": True},
            },
        }
        launch = ("swarm", "run", "--manifest", str(plan), "--request-id", uuid.uuid4().hex)
        plan.write_text(json.dumps(manifest))
        assert "finished failed check" in run(*launch, status=2)
        assert len(script.requests) == 6 and len(run("swarm", "list")) == 2
        manifest["resume_verifications"][beta]["run"] = script.selected["Repair", "beta"]
        plan.write_text(json.dumps(manifest))
        if surface == "manifest":
            run(*launch, cut=True, status=-signal.SIGKILL)
            assert len(script.requests) == 6
            [batch] = [row["id"] for row in run("swarm", "list") if row["id"] not in {
                alpha.split("/")[0], beta.split("/")[0],
            }]
            report = run("swarm", "resume", batch, "--generation", "1", status=1)
        else:
            report = guided_launch([(alpha, "alpha", False, "Repair alpha"), (beta, "beta", False, "Repair beta")],
                                   "guided-repairs.log", expected_status=1)
            batch = report["batch_id"]
        first, second, fresh = report["members"]
        for name, member in (("alpha", first), ("beta", second)):
            worker, assignment, head = writers[name]
            assert (member["agent_id"], member["worktree"]["assignment"]) == (worker, assignment)
            assert member["verification_feedback"]["run"] == script.selected["Repair", name] and member["recheck"]
            assert fixture.git(tmp_path / name, "rev-parse", "HEAD").strip() == head
        assert first["state"] == fresh["state"] == "completed"
        assert second["state"] == "failed" and "verification_feedback" not in fresh
        seal = second["result"]["failed_draft"]["failure"]
        assert seal["check"] == "beta"
        timeline = run("swarm", "timeline", batch, "--member", "2")
        [check] = timeline["batch_events"][0]["member_verifications"]
        assert check["member"] == 2 and check["verification_feedback"] == second["verification_feedback"]
        [edit] = [row for row in timeline["worker_events"] if "draft_check" in row]
        assert edit["draft_check"]["run"] == seal["run"]
        receipt = run("swarm", "receipt", batch, edit["turn_id"], str(edit["sequence"]), "--json", "--output")
        assert json.loads(receipt["output"]["text"])["draft_check"]["stdout"] == "beta diagnostic\n"
        assert "member_verifications" not in run("swarm", "timeline", batch, "--member", "3")["batch_events"][0]
        if surface == "manifest":
            calls = len(script.requests)
            assert run(*launch)["submission_reused"] and len(script.requests) == calls
            manifest["resume_verifications"][beta].pop("recheck")
            plan.write_text(json.dumps(manifest))
            assert "other verifier selections" in run(*launch, status=2)

        script.selected["Finish", "beta"] = seal["run"]
        manifest["resume_agent_ids"] = {beta: "Finish beta"}
        manifest["resume_verifications"] = {beta: {"run": seal["run"], "recheck": True}}
        plan.write_text(json.dumps(manifest))
        if surface == "manifest":
            with Peer(terminal, env, origin, 60, tmp_path / "mixed-repair.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/swarm launch --manifest {plan}\r".encode())
                peer.terminal(b"Background swarm")
                [job] = jobs.list()
            recovered = wait_for_job(job)
        else:
            recovered = guided_launch([(beta, "beta", True, "Finish beta")], "guided-draft-repair.log")
        writer, reviewer = recovered["members"]
        assert writer["agent_id"] == beta and writer["source_id"] == second["id"]
        assert writer["draft_failure_feedback"] == seal and writer["state"] == reviewer["state"] == "completed"
        assert (tmp_path / "alpha" / "source.txt").read_text() == "fixed alpha\n"
        assert (tmp_path / "beta" / "source.txt").read_text() == "fixed beta\n"
        assert (origin / "source.txt").read_text() == "original\n"


@pytest.mark.parametrize("policy", [
    "configured", "default", "reported", "reuse", "reuse-disabled", "reuse-partial", "reuse-partial-disabled",
])
def test_writer_recovers_exact_patch_source_from_a_rolling_handoff(tmp_path, monkeypatch, policy):
    from benchmarks import replacement as fixture

    from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
    from wairu.sessions.journal import SessionJournal

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    anchor = "    parámetro = 'old value'"
    partial = policy.startswith("reuse-partial")
    overlap = policy.startswith("reuse")
    reuse = overlap and not policy.endswith("-disabled")
    before_anchor = 27 if partial else 19
    source = "header\n" + "line of code\n" * before_anchor + anchor + "\n" + "another line\n" * (38 - before_anchor)
    fresh_end = 22 if partial else 40
    (origin / "owned.txt").write_text(source)
    repeats = 5500 if policy == "default" else 250
    reference = "Long read-only reference " * repeats + "UNOWNED_MIDDLE" + " reference footer" * 250
    (origin / "reference.txt").write_text(reference + "\n")
    (origin / "marker.txt").write_text("A small current read\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            step = len(self.requests) - 1
            if step < 3:
                path = ("owned.txt", "reference.txt", "marker.txt")[step]
                if overlap and step == 0:
                    return "owned.txt", "read_file_lines", {"path": path, "offset": 2, "limit": 38}
                if overlap and step == 2:
                    return "marker.txt", "read_file_lines", {"path": "owned.txt", **({"limit": fresh_end} if partial else {})}
                return path, "read_file_lines", {"path": path}
            if step == 3:
                pair = fixture.native_feedback(messages, "marker.txt")
                current = json.loads(pair[-1][1])
                assert current["lines"] == ([f"{i}|{line}" for i, line in enumerate(source.splitlines()[:fresh_end], 1)]
                                            if overlap else ["1|A small current read"])
                assert not fixture.native_feedback(messages, "owned.txt")
                [self.handoff] = [row["content"] for row in messages if (row.get("content") or "").startswith(
                    "Handoff from settled conversation history",
                )]
                assert "UNOWNED_MIDDLE" not in self.handoff
                rows = [json.loads(line) for line in self.handoff.splitlines() if line.startswith("{")]
                [quote] = [row for row in rows if row.get("result_for") == "owned.txt"]
                assert quote["result_for"] == "owned.txt"
                old = anchor
                if reuse:
                    reference = {"call": "marker.txt", **({"lines": [2, 22]} if partial else {})}
                    assert quote["covered_by_required_feedback"] == [reference]
                    assert "numbered_read" not in quote and quote["read_again"]["offset"] == 2
                    if partial:
                        [retained] = quote["retained_numbered_ranges"]
                        assert retained == {
                            "offset": 23, "lines": [f"{i}|{line}" for i, line in enumerate(source.splitlines()[22:39], 23)],
                        }
                        [anchor_row] = [line for line in retained["lines"] if line.startswith("29|")]
                        assert not any(line.startswith("29|") for line in current["lines"])
                        old = anchor_row.partition("|")[2]
                    page = current
                else:
                    page = quote["numbered_read"]
                    start = 2 if overlap else 1
                    saved_rows = source.splitlines()[1:39] if overlap else source.splitlines()
                    assert page["lines"] == [f"{i}|{line}" for i, line in enumerate(saved_rows, start)]
                assert page["path"] == str(checkout / "owned.txt")
                [non_owned] = [row for row in rows if row.get("result_for") == "reference.txt"]
                assert non_owned["read_again"]["path"] == str(checkout / "reference.txt")
                return "patch", "patch_file", {"path": "owned.txt", "old_string": old,
                                              "new_string": old.replace("old", "new"),
                                              "expected_revision": page["revision"]}
            assert step == 4
            pair = fixture.native_feedback(messages, "patch")
            assert json.loads(pair[-1][1])["replaced"] == 1
            assert not any('"numbered_read"' in (row.get("content") or "") for row in messages)
            return "Applied the assigned revision. GOAL_COMPLETE"

    cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_cut(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == WORKER_COMPACTION_EVENT and kwargs['step'] == 3:
        os._exit(74)

RecordedWorkerTurn.add = stop_after_cut
main()
"""
    script = Writer()
    if policy == "reported":
        fixture_completion = fixture.completion

        def completion(body, answer):
            mime, data = fixture_completion(body, answer)
            if isinstance(answer, tuple) and answer[0] == "marker.txt":
                payload = json.loads(data)
                payload["usage"].update(prompt_tokens=25_000, total_tokens=25_005)
                data = json.dumps(payload)
            return mime, data

        monkeypatch.setattr(fixture, "completion", completion)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        settings = f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
        if policy == "configured" or overlap:
            settings += '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=2\nrolling_threshold_tokens=1300\n'
        if overlap and not reuse:
            settings += "reuse_required_source_feedback=false\n"
        config.write_text(config.read_text() + settings)
        cli = Path(sys.executable).with_name("wairu")
        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "worktree", "create", str(checkout), "--target", "main", "--owns", "owned.txt"],
            env, origin, 45,
        )
        assert code == 0 and not expired, error
        assignment = json.loads(output)["assignment"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", cutoff, *flags[:2], "swarm", "run", "--task", "Repair the assignment.",
                             "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment}"],
            env, origin, 45,
        )
        assert code == 74 and not expired and len(script.requests) == 3, (error, output, script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(origin), "swarm")
        [turn] = journal.streams(str(origin), "swarm-turn")
        before = list(journal.replay(str(origin), "swarm-turn", turn["id"]))
        [cut] = [row for row in before if row["kind"] == WORKER_COMPACTION_EVENT and row["body"]["step"] == 3]
        assert cut["body"]["exact_read_pages"] == 1
        assert cut["body"]["after_tokens"] < cut["body"]["before_tokens"]
        if policy == "default":
            assert cut["body"]["after_tokens"] < cut["body"]["watermark_tokens"] < cut["body"]["before_tokens"]
        elif policy == "reported":
            assert cut["body"]["before_tokens"] < cut["body"]["watermark_tokens"] == 24_000
            assert cut["body"]["prior_provider_prompt_tokens"] == 25_000
        trace_dir = tmp_path / "worker-traces"
        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown",
                  "--trace-dir", str(trace_dir)],
            env, origin, 45,
        )
        assert code == 0 and not expired and not script.failures, (error.decode(), output.decode(), script.failures)
        assert json.loads(output)["state"] == "completed" and len(script.requests) == 5
        if reuse:
            assert len(script.handoff.encode()) < len(cut["body"]["text"].encode())
        else:
            assert script.handoff == cut["body"]["text"]
        after = list(journal.replay(str(origin), "swarm-turn", turn["id"]))
        [refresh] = [row["body"] for row in after if row["kind"] == WORKER_COMPACTION_EVENT and row["body"]["step"] == 4]
        [saved_page] = [json.loads(line) for line in cut["body"]["text"].split("\n")
                        if line.startswith("{") and '"numbered_read"' in line]
        assert refresh["retired_read_sources"] == [saved_page["source"]]
        assert refresh["exact_read_pages"] == 0
        if policy in {"default", "reported"}:
            assert refresh["before_tokens"] < refresh["watermark_tokens"]
        assert (checkout / "owned.txt").read_text() == source.replace(anchor, anchor.replace("old", "new"))
        assert (origin / "owned.txt").read_text() == source
        [capture] = trace_dir.glob("swarm-*.jsonl")
        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "swarm", "timeline", batch["id"], "--capture", str(capture)], env, origin, 45,
        )
        assert code == 0 and not expired, error
        timeline = json.loads(output)["worker_events"]
        cut_entry = next(row for row in timeline if row["sequence"] == cut["seq"])
        assert cut_entry["exact_read_pages"] == 1
        assert cut_entry["handoff_bytes"] == len(cut["body"]["text"].encode())
        assert cut_entry["handoff_source_messages"] == len(cut["body"]["source_ids"])
        if policy == "reported":
            assert cut_entry["prior_provider_prompt_tokens"] == 25_000
        assert sum(row.get("retired_read_count", 0) for row in timeline) == 1
        [first_edit] = [row for row in timeline if row["kind"] == "attempt.started" and row["step"] == 3]
        [observed] = first_edit["observed_in"]
        [route] = observed["routes"]
        handoff = route["prepared_handoff"]
        assert handoff["scope"] == "local" and handoff["sequence"] == cut["seq"]
        assert handoff["status"] == "verified"
        if reuse:
            assert handoff["source_ranges"] == ([{
                "path": "owned.txt", "revision": saved_page["numbered_read"]["revision"], "lines": [23, 39],
            }] if partial else [])
            assert first_edit["handoff_feedback_reuse"] == {
                "pages": 1, "lines": 21 if partial else 38,
                "saved_bytes": len(cut["body"]["text"].encode()) - len(script.handoff.encode()),
            }
            ranges = [span for feedback in route["prepared_inputs"]["feedback"] for span in feedback.get("source_ranges", ())]
            assert ranges == [{"path": "owned.txt", "revision": saved_page["numbered_read"]["revision"],
                               "lines": [1, fresh_end]}]
        else:
            assert "handoff_feedback_reuse" not in first_edit
            assert handoff["source_ranges"] == [{
                "path": "owned.txt", "revision": saved_page["numbered_read"]["revision"],
                "lines": [2, 39] if overlap else [1, len(source.splitlines())],
            }]
        assert anchor not in output.decode()


@pytest.mark.parametrize("mode", [
    "literal", "literal-tuned", "literal-relative", "literal-live-drift", "native-live-drift", "model", "provider", "provider-fit",
    "provider-refuse",
])
def test_writer_continuation_keeps_exact_pages_after_process_cut(tmp_path, mode):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    from wairu.sessions.journal import SessionJournal

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    anchor = "    parameter = 'uncompacted middle of the owned page'"
    source = "line of code\n" * 16 + anchor + "\n" + "another line\n" * 16
    live_drift = mode.endswith("-live-drift")
    native_drift = mode == "native-live-drift"
    current_anchor = "    parameter = 'changed by the operator between worker turns'"
    current_source = source.replace(anchor, current_anchor)
    (origin / "owned.txt").write_text(source)
    for i in range(5):
        (origin / f"reference-{i}.txt").write_text(f"{i} " + "long reference line " * 650 + "\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    task = "Repair the assignment after examining its references."
    partial = "The references are verified. Apply the pending change to the owned file."
    tokenizer_counts = []
    rendered = mode.startswith("provider")
    literal = mode != "model"
    handoff_lengths = []

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.worker_calls = self.summary_calls = 0
            self.following = False

        def answer(self, body):
            messages = body["messages"]
            if any("Prepare an advisory handoff" in (row.get("content") or "") for row in messages):
                self.summary_calls += 1
                assert not body.get("tools")
                serial = "\n".join(row["content"] or "" for row in messages)
                assert anchor not in serial and '"numbered_read"' not in serial
                [assignment] = [json.loads(line) for line in serial.splitlines() if line.startswith('{"source":')
                                and json.loads(line).get("text") == f"Task: {task}"]
                return json.dumps({"entries": [{"kind": "objective", "text": "Repair the assigned file",
                                                "citations": [{"source": assignment["source"], "quote": task}]}]})
            step = self.worker_calls
            self.worker_calls += 1
            if self.following:
                assert step == 10
                if mode == "literal-relative":
                    pair = fixture.native_feedback(messages, "verify-patch")
                    assert "17|updated" in json.loads(pair[-1][1])["lines"]
                    return "Verified the current page from the saved read. GOAL_COMPLETE"
                [handoff] = [row["content"] for row in messages if (row.get("content") or "").startswith(
                    "Handoff from settled conversation history",
                )]
                [quote] = [json.loads(line) for line in handoff.splitlines() if line.startswith('{"source":')
                           and "numbered_read" in json.loads(line)]
                assert quote["result_for"] == "verify-patch"
                assert "17|updated" in quote["numbered_read"]["lines"]
                assert not fixture.native_feedback(messages, "verify-patch")
                return "Verified the current page from the handoff. GOAL_COMPLETE"
            if step < 6:
                return f"read-{step}", "read_file_lines", {"path": "owned.txt" if step == 0 else f"reference-{step-1}.txt"}
            if step == 6:
                assert not body.get("tools")
                return partial
            if step == 7:
                assert messages[-2]["content"] == partial
                if native_drift:
                    prior = json.loads(fixture.native_feedback(messages, "read-0")[-1][1])
                    assert prior == {"source_revision_superseded": True, "read_current": {
                        "path": str(checkout / "owned.txt"), "expected_revision": byte_revision(current_source.encode()),
                    }}
                    return "fresh", "read_file_lines", {**prior["read_current"], "offset": 17, "limit": 1}
                if rendered:
                    assert messages[-1]["content"].startswith("Continue working toward the task.")
                else:
                    assert task in messages[-1]["content"]
                [handoff] = [row["content"] for row in messages if "handoff from settled conversation history"
                             in (row.get("content") or "").lower()]
                assert handoff.startswith("Automatic handoff" if mode == "model" else "Handoff from settled")
                assert task in handoff
                if live_drift:
                    [quote] = [json.loads(line) for line in handoff.splitlines() if line.startswith('{"source":')
                               and json.loads(line).get("result_for") == "read-0"]
                    assert anchor not in handoff and quote["source_revision_superseded"] is True
                    assert quote["read_current"] == {"path": str(checkout / "owned.txt"),
                                                     "expected_revision": byte_revision(current_source.encode())}
                    return "fresh", "read_file_lines", {**quote["read_current"], "offset": 17, "limit": 1}
                [quote] = [json.loads(line) for line in handoff.splitlines() if line.startswith('{"source":')
                           and "numbered_read" in json.loads(line)]
                assert quote["result_for"] == "read-0"
                page = quote["numbered_read"]
                assert page["lines"] == [f"{i}|{line}" for i, line in enumerate(source.splitlines(), 1)]
                return "patch", "patch_file", {"path": "owned.txt", "old_string": anchor, "new_string": "updated",
                                              "expected_revision": page["revision"]}
            if live_drift and step == 8:
                [_, read] = fixture.native_feedback(messages, "fresh")
                page = json.loads(read[1])
                assert page["lines"] == [f"17|{current_anchor}"]
                return "patch", "patch_file", {"path": "owned.txt", "old_string": current_anchor,
                                              "new_string": "updated", "expected_revision": page["revision"]}
            step -= int(live_drift)
            if literal and step == 9:
                pair = fixture.native_feedback(messages, "verify-patch")
                assert "17|updated" in json.loads(pair[-1][1])["lines"]
                return "Applied and verified the assigned revision. GOAL_COMPLETE"
            assert step == 8
            pair = fixture.native_feedback(messages, "patch")
            assert json.loads(pair[-1][1])["replaced"] == 1
            if literal:
                return "verify-patch", "read_file_lines", {"path": "owned.txt"}
            return "Applied the assigned revision. GOAL_COMPLETE"

    cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_pressure(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.pressure' and kwargs.get('outcome') == 'compacted':
        os._exit(74)

RecordedWorkerTurn.add = stop_after_pressure
main()
"""
    if native_drift:
        cutoff = cutoff.replace("kwargs.get('outcome') == 'compacted'",
                                "kwargs.get('outcome') == 'below_watermark' and self.iteration == 1")
    def tokenize(body):
        messages = body["messages"]
        assert messages[-1]["content"].startswith("Continue working toward the task.")
        assert any(task in (row["content"] or "") for row in messages)
        assert any(tool["function"]["name"] == "patch_file" for tool in body["tools"])
        projected = next((row["content"] for row in messages if (row["content"] or "").startswith(
            "Handoff from settled conversation history",
        )), None)
        if projected:
            handoff_lengths.append(len(projected.encode()))
            assert anchor in projected
            if mode == "provider-refuse" or (mode == "provider-fit" and len(handoff_lengths) == 1):
                count = 33_200
            else:
                count = 4_800
        else:
            count = 34_464
        tokenizer_counts.append(count)
        return {"count": count, "max_model_len": 32_768}

    script = Writer()
    with fixture.serve(script, tokenize=tokenize if rendered else None) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        cli = Path(sys.executable).with_name("wairu")
        auto = "literal" if literal else "model"
        settings = (f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                    f'\n[wairu.swarm_compaction]\nauto="{auto}"\nkeep_recent=1\n')
        provider = "deepseek"
        if rendered:
            provider = "vllm"
            config.write_text(config.read_text().replace("providers.deepseek", "providers.vllm")
                              .replace('default_provider="deepseek"', 'default_provider="vllm"')
                              .replace('thinking="disabled"',
                                       'transport="httpx"\nfallback_context_length=32768\nrendered_chat_tokenizer=true'))
            settings += 'opening_tokenizer="provider"\n'
            if mode == "provider-refuse":
                settings += 'opening_fit_attempts=1\n'
        elif native_drift:
            settings += "continuation_threshold_tokens=false\n"
        else:
            settings += "continuation_threshold_tokens=1500\n"
        if mode == "model":
            code, expired, output, error = fixture.invoke(
                cli, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "320"], env, origin, 45,
            )
            assert code == 0 and not expired, error
            budget = json.loads(output)["budget_id"]
            settings += f'summary_budget="{budget}"\nsummary_route="deepseek:{fixture.MODEL}"\n'
        config.write_text(config.read_text() + settings)
        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "worktree", "create", str(checkout), "--target", "main", "--owns", "owned.txt"],
            env, origin, 45,
        )
        assert code == 0 and not expired, error
        assignment = json.loads(output)["assignment"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-B", "-c", cutoff, *flags[:2], "swarm", "run", "--task", task,
                             "--model", f"{provider}:{fixture.MODEL}", "--worktree", f"1={assignment}"],
            env, origin, 45,
        )
        assert not expired and not script.failures and script.worker_calls == 7, (error, output, script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(origin), "swarm")
        turns = journal.streams(str(origin), "swarm-turn")
        if mode == "provider-refuse":
            assert code == 0, error
            [member] = json.loads(output)["members"]
            assert member["result"]["recovery_state"] == "context_opening_over_budget"
            [refused] = [row["body"] for turn in turns for row in journal.replay(str(origin), "swarm-turn", turn["id"])
                         if row["kind"] == "context.pressure" and row["body"]["outcome"] == "still_over_budget"]
            assert refused["opening_fit_probes"] == 1 and "handoff" not in refused
            assert tokenizer_counts == [34_464, 33_200, 33_200]
            assert (checkout / "owned.txt").read_text() == source
            code, expired, output, error = fixture.invoke(
                cli, [*flags[:2], "swarm", "recovery", batch["id"]], env, origin, 45,
            )
            assert code == 0 and not expired, error
            recovery = json.loads(output)
            assert not recovery["choices"] and "larger window" in recovery["workers"][0]["reason"]
            return
        assert code == 74, (error, output)
        pressure_outcome = "below_watermark" if native_drift else "compacted"
        [(turn_id, cut)] = [(turn["id"], row) for turn in turns
                            for row in journal.replay(str(origin), "swarm-turn", turn["id"])
                            if row["kind"] == "context.pressure" and row["body"]["outcome"] == pressure_outcome]
        if not native_drift:
            assert cut["body"]["exact_read_pages"] == 1
            assert cut["body"]["after_tokens"] < cut["body"]["before_tokens"]
            assert cut["body"]["handoff_bytes"] > 0 and cut["body"]["handoff_source_messages"] > 0
            assert "continuation_handoff_limit_bytes" not in cut["body"]
        if rendered:
            expected_counts = [34_464, 33_200, 4_800] if mode == "provider-fit" else [34_464, 4_800]
            assert tokenizer_counts == expected_counts
            if mode == "provider-fit":
                first, fitted = handoff_lengths
                assert fitted < first and cut["body"]["opening_fit_probes"] == 1
            assert cut["body"]["method"] == "provider"
            assert cut["body"]["tokenizer_window"] == 32_768
            assert cut["body"]["before_tokens"] == 34_464 and cut["body"]["after_tokens"] == 4_800
            assert cut["body"]["budget"]["tool_schema_tokens"] == 0
            assert cut["body"]["budget"]["prompt_tokens_available"] < 32_768
            config.write_text(config.read_text().replace('opening_tokenizer="provider"', 'opening_tokenizer="local"'))
        if live_drift:
            (checkout / "owned.txt").write_text(current_source)
            with config.open("a") as settings_file:
                settings_file.write("worktree_prior_live_max_turns=0\n")
        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown"],
            env, origin, 45,
        )
        assert code == 0 and not expired and not script.failures, (error.decode(), output.decode(), script.failures)
        recovered = json.loads(output)
        assert recovered["state"] == "completed" and script.worker_calls == (10 if literal else 9) + int(live_drift)
        assert script.summary_calls == (1 if mode == "model" else 0)
        if rendered:
            assert tokenizer_counts == expected_counts
        rows = list(journal.replay(str(origin), "swarm-turn", turn_id))
        assert next(row["body"]["pressure_sequence"] for row in rows if row["kind"] == "attempt.started") == cut["seq"]
        assert (checkout / "owned.txt").read_text() == source.replace(anchor, "updated")
        assert (origin / "owned.txt").read_text() == source
        if live_drift:
            [original_turn] = [turn for turn in turns if turn["id"] != turn_id]
            original_rows = list(journal.replay(str(origin), "swarm-turn", original_turn["id"]))
            [read] = [row for row in original_rows if row["kind"] == "tool.result"
                      and row["body"]["result"]["call_id"] == "read-0"]
            assert anchor in json.dumps(read["body"])
            if not native_drift:
                from wairu.sessions.coding_handoff import CATEGORY

                [handoff_stream] = journal.streams(str(origin), CATEGORY)
                [handoff] = journal.events(str(origin), CATEGORY, handoff_stream["id"])
                assert anchor in handoff["body"]["text"]
            expected = [{"turn_id": original_turn["id"], "read_results": [read["seq"]]}]
            assert all(row["body"]["prior_live_source_retirement"] == expected
                       for row in rows if row["kind"] == "attempt.started")
            return
        if mode.startswith("literal"):
            from wairu.sessions.swarm_compaction import DEFAULT_CONTINUATION_TOKENS

            base_profile = config.read_text().split("\n[wairu.swarm_compaction]", 1)[0] + "\n"
            if mode != "literal":
                base_profile += ('[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\n'
                                 "rolling_threshold_tokens=24000\n")
                if mode == "literal-tuned":
                    base_profile += "worktree_continuation_page_bytes=1400\nworktree_continuation_handoff_bytes=6000\n"
                else:
                    base_profile += "worktree_continuation_page_bytes=8192\n"
                if mode == "literal-relative":
                    base_profile += "continuation_threshold_tokens=false\n"
            config.write_text(base_profile)
            script.following = True
            agent = recovered["members"][0]["agent_id"]
            trace_dir = tmp_path / "follow-traces"
            code, expired, output, error = fixture.invoke(
                cli, [*flags[:2], "swarm", "follow", agent, "Check the owned page at its current revision.",
                      "--trace-dir", str(trace_dir)],
                env, origin, 45,
            )
            assert code == 0 and not expired and not script.failures, (error.decode(), output.decode(), script.failures)
            followed = json.loads(output)
            assert followed["state"] == "completed" and script.worker_calls == 11
            assert followed["members"][0]["agent_id"] == agent
            [capture] = trace_dir.glob("swarm-*.jsonl")
            code, expired, output, error = fixture.invoke(
                cli, [*flags[:2], "swarm", "timeline", followed["batch_id"], "--capture", str(capture)],
                env, origin, 45,
            )
            assert code == 0 and not expired, error
            events = json.loads(output)["worker_events"]
            [pressure] = [row for row in events if row["kind"] == "context.pressure"]
            if mode == "literal-relative":
                assert pressure["outcome"] == "below_watermark"
                assert pressure["watermark_tokens"] > DEFAULT_CONTINUATION_TOKENS
            else:
                assert pressure["outcome"] == "compacted" and pressure["exact_read_pages"] == 1
                assert pressure["watermark_tokens"] == DEFAULT_CONTINUATION_TOKENS
                target = 6000 if mode == "literal-tuned" else 16384
                assert pressure["continuation_handoff_limit_bytes"] == target
                assert 0 < pressure["handoff_bytes"] <= target
                [opening] = [row for row in events if row["kind"] == "attempt.started"]
                [observed] = opening["observed_in"]
                [route] = observed["routes"]
                handoff = route["prepared_handoff"]
                from wairu.plugins.text_edits import file_revision

                assert handoff["scope"] == "handoff" and handoff["status"] == "verified"
                assert handoff["source_ranges"] == [{
                    "path": "owned.txt", "revision": file_revision(checkout / "owned.txt"),
                    "lines": [1, len(source.splitlines())],
                }]
                assert anchor not in output.decode()


@pytest.mark.parametrize("mode", ["buffered", "guarded", "guarded-approved"])
def test_managed_worker_recovers_a_move_after_the_destination_link(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal

    guarded = mode != "buffered"
    approved = mode == "guarded-approved"
    origin, checkout = tmp_path / "origin", tmp_path / "assignment"
    origin.mkdir()
    (origin / "source.txt").write_bytes(b"old\r\n")
    (origin / "source.txt").chmod(0o751)
    (origin / "protected.txt").write_text("outside the grant\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    original = fixture.snapshot(origin), fixture.git_state(origin)
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    prompt, finish = "Move the assigned text file.", "MANAGED_PATCH_COMPLETE"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.assignment = None

        def answer(self, body):
            messages = body["messages"]
            users = [m["content"] for m in messages if m["role"] == "user"]
            names = {tool["function"]["name"] for tool in body.get("tools") or []}
            if any(fixture.TITLE in user for user in users):
                return "Worktree patch"
            if prompt in users:
                if pair := fixture.native_feedback(messages, "writers"):
                    assert json.loads(pair[-1][1])["ok"]
                    return finish
                return "writers", "agent_swarm", {"description": "Move the managed file", "items": ["writer", "reader"],
                                                "prompt_template": "Work as {{item}}.",
                                                "member_worktrees": [self.assignment, None]}
            if not any("Work as writer." in user for user in users):
                assert "patch_files" not in names
                return "Read-only observer. GOAL_COMPLETE"
            assert "patch_files" in names
            observed = fixture.native_feedback(messages, "source-read")
            if not observed:
                return "source-read", "read_file_lines", {"path": "source.txt"}
            revision = json.loads(observed[-1][1])["revision"]
            source = {"path": "source.txt", "expected_revision": revision}
            if not (denial := fixture.native_feedback(messages, "out-of-scope")):
                files = [{**source, "move_to": "moved.txt"}, {"path": str(origin / "extraneous.txt"),
                                                               "expected_revision": "absent", "content": "outside"}]
                return "out-of-scope", "patch_files", {"files": files}
            assert "outside the admitted worktree scope" in denial[-1][1]
            if not (pair := fixture.native_feedback(messages, "move")):
                assert not (checkout / "moved.txt").exists()
                return "move", "patch_files", {"files": [{**source, "move_to": "moved.txt",
                                                           "edits": [{"old": "old", "new": "new"}]}]}
            outcome = json.loads(pair[-1][1])
            if approved:
                assert outcome["status"] == "applied"
                assert [row["state"] for row in outcome["files"]] == ["after", "after"]
                return "Completed the exact approved move. GOAL_COMPLETE"
            assert outcome["recovery"] == "observed" and [row["state"] for row in outcome["files"]] == ["after", "before"]
            assert not list(checkout.glob(".wairu-patch-*"))
            if not (removal := fixture.native_feedback(messages, "finish-move")):
                return "finish-move", "patch_files", {"files": [{**source, "delete": True}]}
            assert json.loads(removal[-1][1])["status"] == "applied"
            return "Completed the move after inspecting its recovered state. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        launch = [str(host), *config, "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                  "--model", fixture.MODEL]

        def cli(*args):
            code, expired, output, error = fixture.invoke(host, [*config, *args], env, origin, 45)
            assert not expired and code == 0, (output + error).decode(errors="replace")
            return json.loads(output)

        assignment = cli("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt", "--owns", "moved.txt")
        (checkout / "source.txt").chmod(0o751)
        script.assignment = assignment["assignment"]
        grant = f"/swarm on --worktree {script.assignment}"
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
            grant += f" --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}"
        cut = {"CUT_WORKTREE_APPROVAL": "move"} if approved else {"CUT_WORKTREE_MOVE_LINK": "1"}
        with Peer([*launch, "--record-turns", "--session", "owner"], {**env, **cut},
                  origin, 60, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send(prompt.encode() + b"\r")
            peer.terminal(b"/deny 1")
            peer.send(b"/allow 1\r")
            assert peer.process.wait(timeout=50) == -signal.SIGKILL

        moved = checkout / "moved.txt"
        if approved:
            assert not moved.exists()
        else:
            assert moved.read_bytes() == b"new\r\n" and moved.stat().st_nlink == 2
        assert (checkout / "source.txt").read_bytes() == b"old\r\n"
        [turn] = cli("turn", "list")
        [batch] = cli("swarm", "list")
        if approved:
            roster = cli("swarm", "status", batch["id"])
            assert roster["members"][0]["dispatch_state"] == "saved_worktree_feedback"
        with Peer([*launch, "--resume-turn", turn["id"]], env, origin, 60, tmp_path / "resume.log") as peer:
            peer.terminal(b"swarm_pending")
            retry = "" if approved else " --retry-unknown"
            peer.send(f"/swarm recover {batch['id']} --generation 1{retry}\r".encode())
            peer.terminal(finish.encode())

        assert not script.failures and not (checkout / "source.txt").exists()
        assert moved.read_bytes() == b"new\r\n" and moved.stat().st_mode & 0o777 == 0o751 and moved.stat().st_nlink == 1
        assert (checkout / "protected.txt").read_text() == "outside the grant\n"
        assert (fixture.snapshot(origin), fixture.git_state(origin)) == original
        if guarded:
            ledger = cli("budget", "show", budget)
            assert ledger["held"] == 0 and ledger["settled"] > 0
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [worker_turn] = [
            row for row in journal.streams(str(origin), "swarm-turn")
            if any(event["body"].get("worker", {}).get("member") == 1
                   for event in journal.events(str(origin), "swarm-turn", row["id"], limit=1))
        ]
        events = journal.events(str(origin), "swarm-turn", worker_turn["id"])
        patches = [event["body"]["proof"]["patch_files"] for event in events if event["kind"] == "effect.started"
                   and (event["body"].get("proof") or {}).get("patch_files")]
        expected_patches = [["moved.txt", "source.txt"]]
        if approved:
            approvals = [event for event in events if event["kind"] == "approval.decided"
                         and event["body"]["call_id"] == "move"]
            assert len(approvals) == 1
        else:
            expected_patches.append(["source.txt"])
        assert [[Path(row["path"]).name for row in effect["files"]] for effect in patches] == expected_patches


@pytest.mark.parametrize(("restart", "checked"), [(False, False), (True, False), (False, True), (True, True)],
                         ids=["continue-unchanged-writer", "recover-focused-turn", "check-continued-writer",
                              "recover-failed-check-feedback"])
def test_foreground_swarm_enforces_owner_required_worktree_edit(tmp_path, monkeypatch, restart, checked):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.swarm_parent import coding_parent_start
    from wairu.sessions.swarm_worktrees import worktree_binding_digest

    origin, checkout = tmp_path / "origin", tmp_path / "assignment"
    origin.mkdir()
    (origin / "answer.txt").write_text("original\n")
    supporting_text = "Header\nReader contract from draft.\nSeparator\nObserver contract from draft.\n"
    if restart and checked:
        (origin / "notes.txt").write_text("earlier note\n")
        (origin / "swarm-draft.patch").write_text(supporting_text)
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    first = "Delegate the required update of answer.txt."
    follow = "Ask the same writer to finish its assigned update."
    instruction = "Continue your unchanged assignment and update the answer now."
    consultations = {
        "Have the Council assess the verified patch.": "whole",
        "Have the Council assess each granted file patch.": "files",
        "Have the Council assess only the verified repair.": "repair",
        "Have the Council assess the repair with committed contract lines.": "mixed",
    }

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.assignment = None
            self.first_batch = None
            self.writer_calls = 0
            self.observer_calls = 0
            self.reviewed = []
            self.council_results = {}
            self.saw_scoped_prior_finding = False

        def answer(self, body):
            messages = body["messages"]
            users = [row["content"] for row in messages if row["role"] == "user"]
            names = {tool["function"]["name"] for tool in body.get("tools") or ()}
            if any(fixture.TITLE in user for user in users):
                return "Foreground required edit"
            consultation = next((user for user in reversed(users) if user in consultations), None)
            if consultation:
                mode = consultations[consultation]
                call = f"draft-review-{mode}"
                if pair := fixture.native_feedback(messages, call):
                    result = json.loads(pair[-1][1])
                    assert result["source_coverage"]["basis"] == (
                        "selected_mixed_ranges" if mode == "mixed" else "verified_swarm_draft"
                    )
                    assert result["source_coverage"]["verification"]["check"] == "confirmed-answer"
                    assert "+confirmed update" not in pair[-1][1] and "+private note" not in pair[-1][1]
                    if mode == "mixed":
                        coverage = result["source_coverage"]
                        assert coverage["supporting_file_passages"] is True and "comparison_base" in coverage
                        assert coverage["dialogue_sources"] is True
                        assert {row["source_kind"] for row in coverage["ranges"] if row["origin"] != "dialogue"} == {
                            "verified_patch", "committed_file",
                        }
                        citations = {row["seat"]: row["source_citation"] for row in result["role_findings"]}
                        assert citations["observer"]["file_line"] == 4 and "file_line" not in citations["reader"]
                        assert "Observer contract from draft" not in pair[-1][1]
                    self.council_results[mode] = result
                    return f"COUNCIL_REVIEWED_DRAFT_{mode.upper()}"
                assert "agent_council" in names
                return call, "agent_council", {"question": consultation, "deliverables": ["Patch"]}
            try:
                brief = json.loads(users[-1])
            except (ValueError, IndexError, TypeError):
                brief = {}
            if isinstance(brief, dict) and "source_passages" in brief:
                mode = consultations[brief["question"]]
                finding = {"finding": "The patch has a passing verifier.", "uncertainty": "Other behavior may differ.",
                           "objection": "A narrow check has limited reach.", "verification": "Inspect the cited edit.",
                           "brief_quote": "", "source_citation": None}
                if mode == "mixed":
                    by_kind = {entry.get("source_kind", entry.get("origin")): entry for entry in brief["source_passages"]}
                    supporting = by_kind["committed_file"]
                    compatible = {"Reader contract from draft.", "Observer contract from draft."}
                    [line_text] = [row["text"] for row in supporting["lines"]]
                    wire = json.dumps(messages)
                    assert "live uncited text" not in wire and line_text in compatible
                    assert supporting["source"] == "swarm-draft.patch"
                    if patch := by_kind.get("verified_patch"):
                        assert "dialogue" not in by_kind and "dialogue_source_policy" not in brief
                        assert patch["source"] == supporting["source"] and patch["entry_id"] != supporting["entry_id"]
                        assert line_text == "Reader contract from draft." and supporting["first_line"] == 2
                        assert brief["source_commit"] == brief["swarm_draft"]["head"]
                        assert brief["swarm_draft"]["failed_check"]["state"] == "failed"
                        assert "Observer contract from draft" not in wire and "+private note" not in wire
                        [line] = [row["line"] for row in patch["lines"] if row["text"] == "+confirmed update"]
                        finding["source_citation"] = {"entry_id": patch["entry_id"], "line": line}
                        self.reviewed.append((mode, "patch and file"))
                    else:
                        assert by_kind["dialogue"]["lines"] == [{"line": 1, "text": "FOREGROUND_DELIVERED"}]
                        assert "swarm_draft" not in brief and "+confirmed update" not in wire
                        assert "Reader contract from draft" not in wire and line_text == "Observer contract from draft."
                        assert supporting["first_line"] == 4 and brief["source_commit"]
                        finding["finding"] = "The committed file contains the exact observer contract."
                        finding["source_citation"] = {"entry_id": supporting["entry_id"], "line": 1}
                        self.reviewed.append((mode, "file only"))
                    return json.dumps({"findings": {"Patch": finding}})
                if entries := brief["source_passages"]:
                    [entry] = entries
                    assert entry["source"] == "swarm-draft.patch"
                    draft = brief["swarm_draft"]
                    path = draft.get("selected_paths", ["answer.txt"])[0]
                    expected = "+private note" if path == "notes.txt" else "+confirmed update"
                    [line] = [row["line"] for row in entry["lines"] if row["text"] == expected]
                    wire = json.dumps(messages)
                    assert "later edit" not in wire and draft["verification"]["check"] == "confirmed-answer"
                    assert "batch" not in draft
                    if mode == "files":
                        assert draft["omitted_changed_files"] == 1
                        assert ("+private note" if path == "answer.txt" else "+confirmed update") not in wire
                        own = "answer-scope-finding" if path == "answer.txt" else "note-scope-finding"
                        other = "note-scope-finding" if path == "answer.txt" else "answer-scope-finding"
                        if own in wire:
                            self.saw_scoped_prior_finding = True
                        assert other not in wire
                        finding["finding"] = f"{own}: the patch has a passing verifier."
                    if mode == "repair":
                        assert draft["failed_check"]["state"] == "failed" and "-unverified update" in wire
                        assert "+private note" not in wire
                    finding["source_citation"] = {"entry_id": entry["entry_id"], "line": line}
                    self.reviewed.append((mode, path))
                else:
                    assert "swarm_draft" not in brief and "+confirmed update" not in json.dumps(messages)
                    assert "+private note" not in json.dumps(messages)
                    self.reviewed.append((mode, "no patch"))
                return json.dumps({"findings": {"Patch": finding}})
            parent = next((user for user in reversed(users) if user in (first, follow)), None)
            if parent:
                initial = parent == first
                call = "foreground-first" if initial else "foreground-follow"
                if pair := fixture.native_feedback(messages, call):
                    result = json.loads(pair[-1][1])
                    expected_success = restart if initial else True
                    assert result["ok"] is expected_success
                    if initial:
                        self.first_batch = result["batch_id"]
                    return "FOREGROUND_DELIVERED" if expected_success else "FOREGROUND_UNCHANGED"
                [tool] = [tool["function"] for tool in body["tools"] if tool["function"]["name"] == "agent_swarm"]
                assert "require a verified native edit" in tool["description"]
                args = {"description": "Update the answer in the assigned worktree"}
                if initial:
                    args.update(prompt_template="Work as {{item}}.", items=["observer", "writer"],
                                member_worktrees=[None, self.assignment])
                else:
                    args["resume_agent_ids"] = {f"{self.first_batch}/2": instruction}
                return call, "agent_swarm", args
            if not any("Work as writer." in user or instruction in user for user in users):
                self.observer_calls += 1
                assert "patch_file" not in names
                return "Observer finished. GOAL_COMPLETE"
            self.writer_calls += 1
            if pair := fixture.native_feedback(messages, "foreground-repair"):
                assert json.loads(pair[-1][1])["draft_check"]["state"] == "passed"
                return "Repaired the file and passed the check. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "foreground-edit"):
                if checked:
                    verdict = json.loads(pair[-1][1])["draft_check"]
                    assert verdict["state"] == "failed" and "Answer must be confirmed" in json.dumps(verdict)
                    return "foreground-repair", "patch_file", {
                        "path": "answer.txt", "old_string": "unverified update", "new_string": "confirmed update",
                    }
                return "Updated the exact file. GOAL_COMPLETE"
            if (restart or any(instruction in user for user in users)) and "Wairu has recorded no successful edit" in users[-1]:
                assert "patch_file" in names
                assert "run_command" not in names
                if restart and checked:
                    assert "patch_files" in names
                    return "foreground-edit", "patch_files", {"files": [
                        {"path": "notes.txt", "expected_revision": byte_revision(b"earlier note\n"),
                         "edits": [{"old": "earlier note", "new": "private note"}]},
                        {"path": "answer.txt", "expected_revision": byte_revision(b"original\n"),
                         "edits": [{"old": "original", "new": "unverified update"}]},
                    ]}
                return "foreground-edit", "patch_file", {
                    "path": "answer.txt", "old_string": "original",
                    "new_string": "unverified update" if checked else "confirmed update",
                }
            return "I say the update is complete. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                          '\n[wairu.subagents]\nmax_parallel=1\nrequired_edit_retry_turns=1\n')
            if restart and checked:
                cards = tmp_path / "cards"
                card = cards / "deepseek" / f"{fixture.MODEL}.json"
                card.parent.mkdir(parents=True)
                card.write_text(json.dumps({
                    "provider": "deepseek", "model_id": fixture.MODEL, "model_type": "chat",
                    "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                    "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
                }))
                profile.write(f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                              '[wairu.council]\nmax_output_tokens=512\nreasoning_tokens=256\n'
                              '[wairu.council.presets.release]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                              f'seats=["reader=deepseek:{fixture.MODEL}","observer=deepseek:{fixture.MODEL}"]\n'
                              '[wairu.council.presets.scoped]\nrevision=1\nmax_rounds=2\norder="fixed"\n'
                              f'seats=["reader=deepseek:{fixture.MODEL}","observer=deepseek:{fixture.MODEL}"]\n')
        launch = [str(host), *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                  "--model", fixture.MODEL]

        def cli(*args):
            code, expired, output, error = fixture.invoke(host, [*flags[:2], *args], env, origin, 75)
            assert not expired and code == 0, (output, error)
            return json.loads(output)

        verifier = ()
        if checked:
            path = tmp_path / "verifier.toml"
            invocations = tmp_path / "verifier-invocations.txt"
            argv = [sys.executable, "-c", "import sys\nfrom pathlib import Path\n"
                    "with open(sys.argv[1], 'a') as out: print('checked', file=out)\n"
                    "assert Path('answer.txt').read_bytes() == b'confirmed update' + bytes([10]), 'Answer must be confirmed'",
                    str(invocations)]
            path.write_text(f"version=1\n[[checks]]\nname=\"confirmed-answer\"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n")
            verifier = ("--require-verification", "--verifier-profile", str(path))
        owns = ("--owns", "notes.txt") if restart and checked else ()
        assignment = cli("worktree", "create", str(checkout), "--target", "main", "--owns", "answer.txt", *owns, *verifier)
        script.assignment = assignment["assignment"]
        grant = f"/swarm on --worktree {script.assignment} --require-edit {script.assignment}"
        if checked:
            grant += f" --draft-check {script.assignment}=confirmed-answer"
        cut = {("CUT_FOREGROUND_FAILED_CHECK" if checked else "CUT_REQUIRED_EDIT_RETRY"): "1"} if restart else {}
        with Peer([*launch, "--record-turns", "--session", "owner"], {**env, **cut}, origin, 120,
                  tmp_path / "foreground-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/swarm on --require-edit {script.assignment}\r".encode())
            peer.terminal(b"once per selected --worktree")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send(first.encode() + b"\r")
            peer.terminal(b"/deny 1")
            peer.send(b"/allow 1\r")
            if restart:
                assert peer.process.wait(timeout=45) == -signal.SIGKILL
                assert script.writer_calls == 1 + int(checked) and script.observer_calls == 1
            else:
                peer.terminal(b"FOREGROUND_UNCHANGED")
                initial = cli("swarm", "status", script.first_batch)
                reader, writer = initial["members"]
                assert reader["state"] == "completed" and not reader.get("required_edit")
                assert writer["required_edit"] is True and writer["state"] == "failed"
                assert writer["result"]["worktree_writes"] == 0
                assert "required an edit" in writer["result"]["error"]
                assert (checkout / "answer.txt").read_text() == "original\n"
                peer.send(follow.encode() + b"\r")
                peer.terminal(b"/deny 2")
                peer.send(b"/allow 2\r")
                peer.terminal(b"FOREGROUND_DELIVERED")

        if restart:
            [turn] = cli("turn", "list")
            [batch] = cli("swarm", "list")
            if checked:
                reader, writer = cli("swarm", "status", batch["id"])["members"]
                assert reader["state"] == "completed"
                assert writer["dispatch_state"] == "saved_draft_feedback"
                [recovery] = [row for row in cli("swarm", "recovery", batch["id"])["workers"] if row["ordinal"] == 2]
                assert recovery["retry_unknown"] is False and "draft check settled" in recovery["reason"]
                assert invocations.read_text().splitlines() == ["checked"]
            with Peer([*launch, "--resume-turn", turn["id"]], env, origin, 120 if checked else 60,
                      tmp_path / "resume.log") as peer:
                peer.terminal(b"swarm_pending")
                peer.send(f"/swarm recover {batch['id']} --generation 1 --member 2\r".encode())
                peer.terminal(b"FOREGROUND_DELIVERED")
                if checked:
                    from uuid import uuid4

                    from wairu.sessions.council_consultation import require_consultation_packet
                    from wairu.sessions.darwin_dialogue import read_dialogue
                    from wairu.sessions.swarm_receipts import read_swarm

                    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                    roster = read_swarm(journal, str(origin), batch["id"], include_result_sequences=True)
                    receipt = roster["members"][1]["result_sequence"]
                    selector = f"{batch['id']}/2@2#{receipt}"
                    peer.send(f"/swarm result {batch['id']} 2\r".encode())
                    peer.terminal(b"Verified draft selector")
                    budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "512")["budget_id"]
                    [exchange] = read_dialogue(journal, str(origin), "owner", limit=1, all_native_sessions=True)
                    assert exchange["response"] == "FOREGROUND_DELIVERED"
                    dialogue = f"--cite-dialogue observer={exchange['turn_id']}@{exchange['sequence']}:5-5"
                    enable = (f"/council tool on release --budget {budget} --consultation --automatic "
                              f"--cite-draft reader={selector}")
                    peer.send((enable + " --draft-path observer=notes.txt\r").encode())
                    peer.terminal(b"seat with an exact --cite-draft grant")
                    scopes = {
                        "whole": "",
                        "files": f" --cite-draft observer={selector} --draft-path reader=answer.txt --draft-path observer=notes.txt",
                        "repair": " --repair-only",
                        "mixed": (" --repair-only --draft-path reader=answer.txt --cite reader=swarm-draft.patch:2-2"
                                  f" --cite observer=swarm-draft.patch:4-4 {dialogue}"),
                    }
                    grant_messages = {
                        "whole": b"Verified Swarm draft pinned",
                        "files": b"File selection is scoped per seat",
                        "repair": b"Comparison starts at the verified failed draft",
                        "mixed": b"Supporting file ranges",
                    }
                    for question, mode in consultations.items():
                        command = enable.replace("tool on release", "tool on scoped", 1) if mode == "files" else enable
                        if mode == "mixed":
                            (origin / "swarm-draft.patch").write_text("live uncited text\n")
                            peer.send((command + scopes[mode] + " --source-ref HEAD\r").encode())
                            if peer.terminal(b"passing draft revision", b"Enter runs it") == b"Enter runs it":
                                peer.send(b"\r")
                                peer.terminal(b"passing draft revision")
                        peer.send((command + scopes[mode] + "\r").encode())
                        if peer.terminal(grant_messages[mode], b"Enter runs it") == b"Enter runs it":
                            peer.send(b"\r")
                            peer.terminal(grant_messages[mode])
                        (checkout / "answer.txt").write_text("later edit\n")
                        peer.send(question.encode() + b"\r")
                        peer.terminal(f"COUNCIL_REVIEWED_DRAFT_{mode.upper()}".encode())
                        child = script.council_results[mode]["council_id"]
                        opened = journal.events(str(origin), "council", child, limit=1)[0]["body"]
                        packet = opened["source_packet"]
                        assert packet["draft"]["receipt"] == receipt and packet["draft"]["batch"] == batch["id"]
                        if mode != "whole":
                            memo = cli("council", "memo", child, "--format", "json")["recorded_swarm_draft"]
                            base_grants = {
                                seat: [key for key in ids if packet["entries"][key].get("origin") != "dialogue"]
                                for seat, ids in packet["seats"].items()
                            }
                            assert memo["seat_grants"] == base_grants and memo["patch_scopes"] == packet["draft"]["patch_scopes"]
                            if mode == "mixed":
                                assert sorted(passage["first_line"] for passage in memo["supporting_passages"].values()) == [2, 4]
                                (origin / "swarm-draft.patch").write_text(supporting_text)
                        with pytest.raises(ValueError, match="private Council scope"):
                            require_consultation_packet(packet, packet["sha256"], conversation=uuid4().hex)
                    (checkout / "answer.txt").write_text("confirmed update\n")
                    assert sorted(script.reviewed) == [
                        ("files", "answer.txt"), ("files", "answer.txt"), ("files", "notes.txt"), ("files", "notes.txt"),
                        ("mixed", "file only"), ("mixed", "patch and file"),
                        ("repair", "answer.txt"), ("repair", "no patch"),
                        ("whole", "answer.txt"), ("whole", "no patch"),
                    ]
                    assert script.saw_scoped_prior_finding

        assert not script.failures and script.observer_calls == 1
        assert script.writer_calls == (3 if restart else 5) + int(checked)
        assert (checkout / "answer.txt").read_text() == "confirmed update\n"
        assert (origin / "answer.txt").read_text() == "original\n"
        latest = cli("swarm", "status", cli("swarm", "list")[0]["id"])
        [writer] = [member for member in latest["members"] if member.get("required_edit")]
        assert writer["result"]["worktree_writes"] == 1 + int(checked) and writer["state"] == "completed"
        assert writer["agent_id"] == f"{script.first_batch}/2"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        opened = journal.events(str(origin), "swarm", latest["batch_id"], limit=1)[0]["body"]
        assert opened["foreground_required_edits"] == ([2] if restart else [1])
        assert ("required_edit_baselines" in opened) is restart
        effect = opened["parent_effect"]
        parent = journal.events(str(origin), "coding", effect["turn"], limit=1)[0]["body"]
        assert parent["swarm_scope"]["required_edit_worktrees"] == [script.assignment]
        weakened = {key: value for key, value in opened.items()
                    if key != "foreground_required_edits" and not key.startswith("required_edit_")}
        weakened["worktree_binding"] = worktree_binding_digest(weakened)
        owner = JournalWriter(journal, str(origin), opened["session_id"], "swarm", latest["batch_id"])
        with journal.transaction() as db, pytest.raises(ValueError, match="differ from the recorded parent grant"):
            coding_parent_start(db, owner, effect, opened=weakened)
        if restart:
            assert latest["generation"] == 2 and opened["required_edit_retry_turns"] == 1
        else:
            assert opened["member_worktrees"][0]["checkpoint"] == initial["members"][1]["result"]["worktree_checkpoint"]
        if checked:
            assert writer["result"]["verified_draft"]["state"] == "passed"
            kind = "fresh_draft_checks" if restart else "continued_draft_checks"
            [pin] = opened[kind].values()
            assert pin == parent["swarm_scope"]["foreground_draft_checks"][script.assignment]
            unchecked = {key: value for key, value in opened.items()
                         if key not in {"foreground_draft_checks", "fresh_draft_checks", "continued_draft_checks"}}
            unchecked["worktree_binding"] = worktree_binding_digest(unchecked)
            with journal.transaction() as db, pytest.raises(ValueError, match="Draft checks differ"):
                coding_parent_start(db, owner, effect, opened=unchecked)
            with journal.transaction() as db:
                states = [json.loads(row[0])["state"] for row in db.execute(
                    "SELECT body FROM events WHERE kind='draft_check.settled' ORDER BY rowid"
                )]
            assert states == ["failed", "passed"]
            assert invocations.read_text().splitlines() == ["checked", "checked"]


@pytest.mark.parametrize("boundary", ["process-cut", "store-outage", "completed-report"])
def test_foreground_swarm_publishes_a_checked_writer_without_starting_the_provider(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer
    from wairu.sessions.journal import SessionJournal

    origin, writer = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "answer.txt").write_text("old\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    runs = tmp_path / "checks.log"
    check = tmp_path / "checks.toml"
    verify = (f"from pathlib import Path; Path({str(runs)!r}).open('a').write('checked\\n'); "
              "assert Path('answer.txt').read_bytes() == b'new\\n'")
    check.write_text(f'version=1\n[[checks]]\nname="answer"\nargv={json.dumps([sys.executable, "-B", "-c", verify])}\n'
                     "timeout_seconds=15\n")
    prompt = "Have the assigned Swarm worker fix answer.txt."
    clipped = "The check passed, and the re"
    report = "Answer updated and checked."
    cutoff = boundary != "completed-report"
    original_completion = fixture.completion

    def completion(body, answer):
        mime, response = original_completion(body, answer)
        return mime, response.replace('"finish_reason": "stop"', '"finish_reason": "length"') if answer == clipped else response

    monkeypatch.setattr(fixture, "completion", completion)
    host = tmp_path / "host"
    archive_fault = """
from llmcore import LLMCore
from llmcore.exceptions import StorageUnavailableError
from wairu.sessions.swarm_receipts import SwarmReceipts

original_import = LLMCore.import_session
original_create = LLMCore.create

if os.getenv("FIXTURE_INTERRUPT_PARENT_SEAL"):
    async def interrupt_seal(*args, **kwargs):
        os.killpg(os.getpid(), signal.SIGKILL)

    SwarmReceipts.seal_recovered_parent = interrupt_seal

async def import_session(self, *args, **kwargs):
    metadata = kwargs.get("destination_metadata") or {}
    if os.getenv("FIXTURE_STORAGE_OUTAGE") and metadata.get("schema") == "wairu.swarm.verified-lite-cutoff-transcript.v1":
        raise StorageUnavailableError("fixture")
    return await original_import(self, *args, **kwargs)

async def create(cls, *args, **kwargs):
    if os.getenv("FIXTURE_SESSIONS_ONLY"):
        assert kwargs.get("startup_providers") == ()
        assert kwargs.get("require_default_provider") is False
    return await original_create(*args, **kwargs)

LLMCore.import_session = import_session
LLMCore.create = classmethod(create)
"""
    host.write_text(f"#!{sys.executable}\n" + HOST.replace("\nmain()", archive_fault + "\nmain()"))
    host.chmod(0o700)

    class Script:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []
            self.assignment = None
            self.delivered = []

        def answer(self, body):
            messages = body["messages"]
            if any(fixture.TITLE in (row["content"] or "") for row in messages if row["role"] == "user"):
                return "Recover the checked answer"
            if pair := fixture.native_feedback(messages, "delegate"):
                result = json.loads(pair[-1][1])
                assert result["ok"] and result["generation"] == 1
                observer, member = result["members"]
                assert observer["summary"] == "Inspected the assignment."
                assert member.get("lite_verified_draft_cutoff", False) is cutoff
                assert member["verified_draft"]["check"] == "answer"
                if not cutoff:
                    assert member["summary"] == report
                self.delivered.append(result["batch_id"])
                return "SAVED_SWARM_DELIVERED"
            if any(row["role"] == "user" and row["content"] == prompt for row in messages):
                return "delegate", "agent_swarm", {
                    "description": "Fix the owned answer", "prompt_template": "{{item}}",
                    "items": ["Inspect the assignment.", "Change answer.txt to new."],
                    "member_worktrees": [None, self.assignment],
                }
            if "Inspect the assignment." in messages[-1]["content"]:
                return "Inspected the assignment. GOAL_COMPLETE"
            if pair := fixture.native_feedback(messages, "edit"):
                assert json.loads(pair[-1][1])["draft_check"]["state"] == "passed"
                return clipped if cutoff else f"{report} GOAL_COMPLETE"
            return "edit", "patch_file", {"path": "answer.txt", "old_string": "old", "new_string": "new"}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write("finish_after_verified_lite_cutoff=true\n"
                          f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                          "\n[wairu.subagents]\nmax_parallel=1\nmax_tool_rounds_per_iteration=1\n")

        def cli(*args, session_only=False):
            extra_env = {"FIXTURE_SESSIONS_ONLY": "1"} if session_only else {}
            code, expired, out, err = fixture.invoke(host, [*flags[:2], *args], {**env, **extra_env}, origin, 60)
            assert not expired and code == 0, (out + err).decode(errors="replace")
            return json.loads(out)

        script.assignment = cli("worktree", "create", str(writer), "--target", "main", "--owns", "answer.txt",
                                "--require-verification", "--verifier-profile", str(check))["assignment"]
        assignment = script.assignment
        grant = f"/swarm on --worktree {assignment} --require-edit-path {assignment}=answer.txt --draft-check {assignment}=answer"
        budget = None
        if boundary != "process-cut":
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
            grant += f" --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}"
        launch = [*flags[:2], "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL]
        fault = {
            "process-cut": "CUT_VERIFIED_LITE_CLOSE",
            "store-outage": "FIXTURE_STORAGE_OUTAGE",
            "completed-report": "CUT_CHECKED_WRITER_REPORT",
        }[boundary]
        with Peer([str(host), *launch, "--tui-backend", "avui", "--record-turns", "--session", "owner"],
                  {**env, fault: "1"}, origin, 65, tmp_path / "open.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send(prompt.encode() + b"\r")
            peer.terminal(b"/deny 1")
            peer.send(b"/allow 1\r")
            if boundary != "store-outage":
                with suppress(ValueError):
                    while peer.process.poll() is None:
                        peer.read("the writer checkpoint interruption")
                assert peer.process.wait(timeout=5) == -signal.SIGKILL
            else:
                peer.terminal(b"swarm_pending")

        [turn] = cli("turn", "list")
        [listed] = cli("swarm", "list")
        batch = listed["id"]
        original = cli("swarm", "status", batch)
        settled_observer, waiting = original["members"]
        assert settled_observer["state"] == "completed"
        assert original["state"] == "open" and waiting["saved_checked_draft"] and waiting["state"] == "started"
        assert waiting.get("saved_lite_cutoff", False) is cutoff
        selection = () if cutoff else ("--member", "2")
        recovery = cli("swarm", "recovery", batch, *selection)
        [choice] = [choice for choice in recovery["choices"] if choice["action"] in {"settle_parent", "check_saved_reply"}]
        assert choice["members"] == [2] and not choice["retry_unknown"]
        requests = len(script.requests)
        charges = cli("budget", "show", budget, "--attempts")["attempts"] if budget else []
        if budget:
            assert len(charges) == 3 and all(row["state"] == "settled" for row in charges)
        assert not script.delivered and not script.failures

        saved_profile = config.read_text()
        config.write_text(saved_profile.replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
        settle = ("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(original["through_seq"]), *selection)
        if not cutoff:
            classic = Path(sys.executable).with_name("wairu")
            inspect = f"/swarm recovery {batch} --member 2"
            publish = f"/swarm settle {batch} --generation 1 --at {original['through_seq']} --member 2"
            next_ui = classic.with_name("wairu-next")
            path = writer / "answer.txt"
            path.write_text("owner update\n")
            with Peer([str(next_ui), *launch, "--session", "owner", "--record-turns"], env, origin, 45,
                      tmp_path / "selected-next.log", screen=True, dimensions=(24, 80)) as peer:
                peer.terminal(b"Enter sends")
                peer.send(publish.encode() + b"\r")
                peer.visible("Member 2 · The checked checkout", "verified revision.")
                assert path.read_text() == "owner update\n"
                path.write_text("new\n")
                peer.send(publish.encode())
                peer.send(b"\x1bv")
                peer.terminal(b"FAROL")
                peer.send(b"\r")
                peer.terminal(b"Swarm settled")
                peer.send(b"/quit --after-turn\r")
                assert peer.process.wait(timeout=10) == 0
            closed = subprocess.run([str(classic), *launch, "--session", "owner", "--no-tui", "--record-turns"],
                                    env={**env, "COLUMNS": "80"}, cwd=origin,
                                    input=f"{inspect}\n{publish}\n/quit\n", text=True, capture_output=True, timeout=35)
            assert closed.returncode == 0 and "Swarm settled" in closed.stdout, (closed.stdout, closed.stderr)
        if boundary == "process-cut":
            crash_env = {**env, "FIXTURE_SESSIONS_ONLY": "1", "FIXTURE_INTERRUPT_PARENT_SEAL": "1"}
            code, expired, out, err = fixture.invoke(host, [*flags[:2], *settle], crash_env, origin, 60)
            assert code == -signal.SIGKILL and not expired, (out, err)
            between = cli("swarm", "status", batch)
            assert between["state"] == "open" and all(row["state"] == "completed" for row in between["members"])
            assert between["through_seq"] == original["through_seq"] + 1
        offline = cli(*settle, session_only=True)
        assert offline["state"] == "completed" and offline["generation"] == 1 and offline["coding_result_sealed"]
        assert offline["through_seq"] == original["through_seq"] + 2
        assert offline["members"][0] == settled_observer and offline["members"][1]["state"] == "completed"
        assert not cli("turn", "show", turn["id"])["closed"]
        assert cli(*settle, session_only=True) == offline
        assert len(script.requests) == requests and runs.read_text().splitlines() == ["checked"]

        config.write_text(saved_profile)
        launcher = Path(sys.executable).with_name("wairu-next" if boundary != "store-outage" else "wairu")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with Peer([str(launcher), *launch, "--resume-turn", turn["id"]], env, origin, 45,
                  tmp_path / "resumed.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"SAVED_SWARM_DELIVERED")
            deadline = time.monotonic() + 10
            while not any(row["kind"] == "turn.closed" for row in journal.events(str(origin), "coding", turn["id"])):
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
        assert len(script.requests) == requests + 1 and script.delivered == [batch] and not script.failures
        result = cli("turn", "show", turn["id"])
        assert result["closed"] and result["calls"][0]["swarm_batch"] == batch
        assert cli("swarm", "status", batch)["generation"] == 1
        if budget:
            assert cli("budget", "show", budget, "--attempts")["attempts"] == charges
        assert runs.read_text().splitlines() == ["checked"] and (writer / "answer.txt").read_text() == "new\n"


@pytest.mark.parametrize("resolution", [
    "restore", "withhold-classic", "withhold-next", "withhold-offline", "withhold-closed-next", "withhold-closed-offline",
])
def test_darwin_resume_delivers_checked_workers_independently(tmp_path, monkeypatch, resolution):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from tests.integration.test_recorded_darwin import invoke, profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_recovery_view import read_swarm_recovery

    origin = tmp_path / "origin"
    origin.mkdir()
    files = ("left.txt", "right.txt")
    for path in files:
        (origin / path).write_text("original\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    checks, ran = tmp_path / "checks.toml", tmp_path / "checks.log"
    specifications = ["version=1\n"]
    for path in files:
        command = [sys.executable, "-B", "-c", f"from pathlib import Path; "
                   f"assert Path({path!r}).read_text() == 'verified\\n'; "
                   f"Path({str(ran)!r}).open('a').write({path + chr(10)!r})"]
        specifications.append(f"[[checks]]\nname={json.dumps(Path(path).stem)}\ntimeout_seconds=15\n"
                              f"argv={json.dumps(command)}\n")
    checks.write_text("\n".join(specifications))
    prompt = "Assign both repairs to their approved worktrees."
    final = "BOTH_CHECKED_REPAIRS_DELIVERED"
    assignments = []
    requested_workers = []
    proposed = False
    withhold = resolution != "restore"
    closed_only = resolution.startswith("withhold-closed-")
    provider = Script()

    def answer(body):
        nonlocal proposed
        wire = json.dumps(body["messages"])
        if prompt in wire:
            if "strategic planning agent" in wire:
                return "1. Delegate the edits.\n2. Report the checked results."
            if not proposed:
                proposed = True
                return "delegate", "agent_swarm", {
                    "description": "Repair the two assigned files", "prompt_template": "Repair only {{item}}.",
                    "items": list(files), "member_worktrees": assignments,
                }
            assert "Executed agent_swarm" in wire and f"Checked {files[1]}" in wire
            if withhold:
                assert "The operator withheld the saved writer report" in wire
                assert f"Checked {files[0]}" not in wire and "operator edit" not in wire
            else:
                assert f"Checked {files[0]}" in wire
            if "You are a reflective AI agent" in wire:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return f"Final Answer: {final}"
        [path] = [name for name in files if f"Repair only {name}" in wire]
        requested_workers.append(path)
        if feedback := fixture.native_feedback(body["messages"], "edit"):
            assert json.loads(feedback[-1][1])["draft_check"]["state"] == "passed"
            return f"Checked {path}. GOAL_COMPLETE"
        return "edit", "patch_file", {"path": path, "old_string": "original", "new_string": "verified"}

    provider.answer = answer
    cut = [sys.executable, "-B", "-c", """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

record = SwarmReceipts.record
member_event = SwarmReceipts.member_event

async def hold_left(self, ordinal, result, **kwargs):
    if os.getenv("FIXTURE_STOP_BEFORE_RETENTION") and ordinal == 1 and result is not None:
        raise ValueError("fixture interruption after worker close and before result retention")
    return await member_event(self, ordinal, result, **kwargs)

async def hold(self, command, kind, body, **kwargs):
    if kind == "member.result":
        if body["ordinal"] == 2:
            os.killpg(os.getpid(), signal.SIGKILL)
        raise ValueError("fixture interruption before first result publication")
    return await record(self, command, kind, body, **kwargs)

SwarmReceipts.record = hold
SwarmReceipts.member_event = hold_left
main()
"""]
    classic = Path(sys.executable).with_name("wairu")
    with fixture.serve(provider) as endpoint:
        env, config = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        with config.open("a") as settings:
            settings.write("repl_record_turns=true\nrepl_max_iterations=4\n"
                           f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                           "\n[wairu.subagents]\nmax_parallel=1\nmax_tool_rounds_per_iteration=1\n")

        def cli(*args):
            output = invoke(origin, env, config, *args, timeout=60)
            assert output.returncode == 0, (output.stdout, output.stderr)
            return json.loads(output.stdout)

        grant = "/swarm on"
        budget = None
        if resolution == "withhold-closed-offline":
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
            grant += f" --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}"
        for file in files:
            name = Path(file).stem
            assignment = cli("worktree", "create", str(tmp_path / name), "--target", "main", "--owns", file,
                             "--require-verification", "--verifier-profile", str(checks))["assignment"]
            assignments.append(assignment)
            grant += f" --worktree {assignment} --require-edit-path {assignment}={file} --draft-check {assignment}={name}"
        launch = ["--config", str(config), "run", "--engine", "darwin", "--session", "owner"]
        launch_env = {**env, "FIXTURE_STOP_BEFORE_RETENTION": "1"} if closed_only else env
        with Peer([*cut, *launch, "--tui-backend", "avui"], launch_env, origin, 150, tmp_path / "owner.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send(prompt.encode() + b"\r")
            peer.terminal(b"/deny 1")
            peer.send(b"/allow 1\r")
            with suppress(ValueError):
                while peer.process.poll() is None:
                    peer.read("both retained results")
            assert peer.process.wait(timeout=5) == -signal.SIGKILL
        [row] = cli("swarm", "list")
        batch = row["id"]
        [turn] = cli("turn", "list")
        roster = cli("swarm", "status", batch)
        assert roster["generation"] == 1
        left, right = roster["members"]
        assert right["retained_completion"]
        if closed_only:
            assert left["saved_checked_draft"] and not left.get("retained_completion")
        else:
            assert left["retained_completion"]
        assert requested_workers == [files[0], files[0], files[1], files[1]]
        requests = len(provider.requests)
        charges = cli("budget", "show", budget, "--attempts")["attempts"] if budget else []
        if budget:
            assert len(charges) == 4 and all(row["state"] == "settled" for row in charges)
        changed = tmp_path / "left" / files[0]
        changed.write_text("operator edit\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def withheld_command():
            report = read_swarm_recovery(journal, str(origin), batch, [1], conversation="owner")
            [choice] = [choice for choice in report["choices"] if choice["action"] == "withhold"]
            assert choice["members"] == [1] and not choice["retry_unknown"]
            assert choice["command"].startswith("/swarm withhold ")
            return choice["command"]

        with Peer([str(classic.with_name("wairu-next")), *launch], env, origin, 50, tmp_path / "next.log",
                  dimensions=(24, 80)) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume-turn")
            peer.send(b"\x1bv")
            peer.terminal(b"FAROL")
            peer.send(b"\r")
            peer.terminal(b"1 of 2 workers settled")
            peer.terminal(b"Member 1")
            peer.terminal(b"verified revision.")
            peer.terminal(f"/swarm recovery {batch} --member 1".encode())
            partial = cli("swarm", "status", batch)
            assert partial["through_seq"] == roster["through_seq"] + 1
            assert partial["members"][0]["saved_checked_draft" if closed_only else "retained_completion"]
            assert partial["members"][1]["state"] == "completed"
            if withhold:
                command = withheld_command()
                give_up = command.removeprefix("/").split()
                wrong_at = [*give_up]
                wrong_at[wrong_at.index("--at") + 1] = str(roster["through_seq"])
                refused = invoke(origin, env, config, *wrong_at, timeout=60)
                assert refused.returncode == 2 and "reviewed roster has changed" in refused.stderr.lower()
                assert cli("swarm", "status", batch)["through_seq"] == partial["through_seq"]
            if resolution in {"withhold-next", "withhold-closed-next"}:
                peer.send(command.encode() + b"\r")
                peer.terminal(b"Member 1 report withheld")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert not partial.get("coding_result_sealed") and len(provider.requests) == requests
        assert cli("turn", "show", turn["id"])["state"] == "open" and changed.read_text() == "operator edit\n"
        if resolution in {"withhold-offline", "withhold-closed-offline"}:
            from wairu.sessions.swarm_offline_settlement import withhold_saved_writer

            with pytest.raises(ValueError, match="original conversation"):
                withhold_saved_writer(journal, str(origin), batch, 1, 1, partial["through_seq"], conversation="other")
            no_client = [sys.executable, "-B", "-c", """
from llmcore import LLMCore
from wairu.cli.main import main

async def unavailable(*args, **kwargs):
    raise AssertionError("Withholding a retained result should work with the journal alone")

LLMCore.create = unavailable
main()
"""]
            original = config.read_text()
            config.write_text(original.replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
            session_store = tmp_path / "sessions"
            hidden_store = tmp_path / "offline-sessions"
            session_store.rename(hidden_store)
            try:
                receipt = invoke(origin, env, config, *give_up, cli=no_client, timeout=60)
            finally:
                hidden_store.rename(session_store)
                config.write_text(original)
            assert receipt.returncode == 0, (receipt.stdout, receipt.stderr)
            assert json.loads(receipt.stdout)["sequence"] == partial["through_seq"] + 1
            assert len(provider.requests) == requests
        if not withhold:
            changed.write_text("verified\n")
        with Peer([str(classic), *launch, "--no-tui"], env, origin, 50, tmp_path / "classic.log",
                  dimensions=(24, 80)) as peer:
            peer.terminal(b"wairu [owner]>")
            if resolution == "withhold-classic":
                peer.send(command.encode() + b"\r")
                peer.terminal(b"Member 1 report withheld")
            peer.send(b"/resume-turn\r")
            peer.terminal(final.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        sealed = cli("swarm", "status", batch)
        assert sealed["generation"] == 1 and sealed["coding_result_sealed"]
        assert sealed["members"][1] == partial["members"][1]
        assert cli("turn", "show", turn["id"])["state"] == "completed"
        members = [event["body"]["ordinal"] for event in journal.events(str(origin), "swarm", batch)
                   if event["kind"] == "member.result"]
        assert members == [2, 1] and ran.read_text().splitlines() == list(files)
        assert requested_workers == [files[0], files[0], files[1], files[1]]
        if withhold:
            assert changed.read_text() == "operator edit\n"
            refused_report = sealed["members"][0]["result"]
            assert refused_report["state"] == "withheld" and refused_report["cancelled"]
            assert not ({"verified_draft", "worktree_checkpoint", "transcript"} & refused_report.keys())
            replay = cli(*give_up)
            timeline = cli("swarm", "timeline", batch, "--member", "1")
            [event] = [item for item in timeline["batch_events"] if item.get("withheld_completion")]
            assert event["sequence"] == replay["sequence"] and event["withheld_completion"] == replay["withheld_completion"]
            source = event["withheld_completion"]
            if closed_only:
                close = source["worker_close"]
                [saved] = journal.events(str(origin), "swarm-turn", close["turn_id"], after=close["sequence"] - 1, limit=1)
                assert saved["kind"] == "turn.closed" and f"Checked {files[0]}" in saved["body"]["response"]
            else:
                assert "worker_close" not in source
        if budget:
            assert cli("budget", "show", budget, "--attempts")["attempts"] == charges
        assert not provider.failures


@pytest.mark.parametrize("guarded", [False, True], ids=["buffered-dirty", "guarded-committed"])
def test_continue_writable_assignment_across_batches_and_owner_restart(tmp_path, monkeypatch, guarded):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_tasks import _update_task
    from wairu.sessions.tool_inventory_receipts import read_tool_receipt

    first, stale, follow = (
        "Delegate the first assigned edit.",
        "Try continuing the writer with the changed checkout.",
        "Continue the same writer and improve its prior edit.",
    )
    instructions = "Adjust the original assignment using your earlier result."
    done = {first: "FIRST_WRITE_FINISHED", stale: "STALE_CHECKOUT_REFUSED", follow: "CONTINUED_WRITE_FINISHED"}
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "answer.txt").write_text("value = 1\n")
    (origin / "outside.txt").write_text("outside assignment\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    (origin / "answer.txt").write_text("owner staged\n")
    fixture.git(origin, "add", "answer.txt")
    before = fixture.snapshot(origin), fixture.git_state(origin)
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    checkout = tmp_path / "writer assignment"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.worker = None
            self.assignment = None
            self.writer_requests = []

        def answer(self, body):
            messages = body["messages"]
            users = [m["content"] for m in messages if m["role"] == "user"]
            names = {tool["function"]["name"] for tool in body.get("tools") or []}
            if any(fixture.TITLE in user for user in users):
                return "Writable continuation"
            prompt = next((user for user in reversed(users) if user in done), None)
            if prompt:
                call = {first: "start-writer", stale: "refuse-writer", follow: "continue-writer"}[prompt]
                if pair := fixture.native_feedback(messages, call):
                    raw = json.loads(pair[-1][1])
                    if prompt == stale:
                        assert not raw["ok"] and "differs from the settled worker" in raw["error"]
                        assert raw["error_code"] == "stale_target"
                    else:
                        assert raw["ok"] and raw["members"][0]["worktree_assignment"] == self.assignment
                    return done[prompt]
                assert "agent_swarm" in names
                args = {"description": "Edit the managed assignment"}
                if prompt == first:
                    args.update(prompt_template="Work on part {{item}}.", items=["writer", "observer"],
                                member_worktrees=[self.assignment, None])
                else:
                    args["resume_agent_ids"] = {self.worker: instructions}
                    if prompt == follow:
                        args.update(prompt_template="Work on part {{item}}.", items=["new observer"])
                return call, "agent_swarm", args
            if not any("Work on part writer." in user for user in users):
                return "Observed the surrounding files. GOAL_COMPLETE"
            expected = {"glob", "grep", "read_file_lines", "patch_file", "edit_file"}
            if guarded:
                expected |= {"patch_files", "team_task_list", "team_task_update"}
            assert names == expected
            if any(instructions in user for user in users):
                self.writer_requests.append("continuation")
                prior = fixture.native_feedback(messages, "original-edit")
                assert prior and "answer.txt" in prior[-1][1]
                if fixture.native_feedback(messages, "continued-edit"):
                    return "Improved the same file. GOAL_COMPLETE"
                assert (checkout / "answer.txt").read_text() == "value = 2\n"
                return "continued-edit", "patch_file", {
                    "path": "answer.txt", "old_string": "value = 2", "new_string": "value = 3",
                }
            self.writer_requests.append("original")
            if guarded and not fixture.native_feedback(messages, "claim-build"):
                return "claim-build", "team_task_update", {"id": "build", "expected_revision": 1, "action": "claim"}
            if fixture.native_feedback(messages, "original-edit"):
                if guarded:
                    submission = fixture.native_feedback(messages, "submit-build")
                    if not submission:
                        return "submit-build", "team_task_update", {"id": "build", "expected_revision": 2, "action": "submit",
                                                                   "report": "Updated the assigned answer."}
                    captured = json.loads(submission[-1][1])["task"]["submission"]["worktree"]
                    assert captured["assignment"] == self.assignment and captured["required"] is True
                return "Made the original edit. GOAL_COMPLETE"
            return "original-edit", "patch_file", {
                "path": "answer.txt", "old_string": "value = 1", "new_string": "value = 2",
            }

    script = Script()
    timeout = 45
    with fixture.serve(script) as base_url:
        env, _ = fixture.configure("wairu", tmp_path, base_url)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        launch = [*config, "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")

        def cli(*args, ok=True):
            code, expired, output, error = fixture.invoke(host, [*config, *args], env, origin, timeout)
            message = (output + error).decode(errors="replace")
            assert not expired and (code == 0) == ok, message
            return json.loads(output) if ok else message

        profile_options = []
        if guarded:
            profile = tmp_path / "checks.toml"
            argv = [sys.executable, "-c", "from pathlib import Path; assert Path('answer.txt').read_text() == 'value = 2\\n'"]
            profile.write_text(f'version = 1\n[[checks]]\nname = "exact-answer"\nargv = {json.dumps(argv)}\ntimeout_seconds = 10\n')
            profile_options = ["--verifier-profile", str(profile)]
        assignment = cli("worktree", "create", str(checkout), "--target", "main", "--owns", "answer.txt", *profile_options)
        script.assignment = assignment["assignment"]
        grant = f"/swarm on --worktree {script.assignment}"
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
            board = cli("swarm", "board", "create", "--parent", "owner")["id"]
            cli("swarm", "board", "add", board, "build", "Build answer", "--description", first, "--parent", "owner")
            cli("swarm", "board", "add", board, "follow-up", "Review answer", "--description", "Inspect result.",
                "--depends", "build", "--parent", "owner")
            grant += f" --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL} --board {board}"

        def admit(peer, prompt, number=1):
            peer.send(prompt.encode() + b"\r")
            grant_command = f"/allow {number}"
            peer.visible(f"agent_swarm · {grant_command}")
            peer.send((grant_command + "\r").encode())

        def wait_for_turn_close(peer):
            # AVUI can render the streamed answer before the turn closes in the journal.
            [turn] = journal.streams(str(origin), "coding", limit=1)
            deadline = time.monotonic() + timeout
            after = turn["tail"] - 1
            while True:
                events = journal.events(str(origin), "coding", turn["id"], after=after)
                if events and events[-1]["kind"] == "turn.closed":
                    return
                assert peer.process.poll() is None and time.monotonic() < deadline
                if events:
                    after = events[-1]["seq"]
                time.sleep(0.025)

        bootstrap_env = env if guarded else {**env, "LEGACY_WORKTREE_CATALOG": "1"}
        with Peer([str(host), *launch, "--record-turns", "--session", "owner"], bootstrap_env, origin,
                  timeout, tmp_path / "start.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            admit(peer, first)
            peer.terminal(done[first].encode())
            wait_for_turn_close(peer)

        [source] = cli("swarm", "list")
        source_id = source["id"]
        source = cli("swarm", "status", source_id)
        writer = source["members"][0]
        script.worker = writer["agent_id"]
        seal = writer["result"]["worktree_checkpoint"]
        assert seal["head"] == assignment["base"]
        if guarded:
            board_cli = ("swarm", "board")
            scope = ("--parent", "owner")
            inspect = (*board_cli, "evidence", board, "build", "3", *scope)
            accept = (*board_cli, "update", board, "build", "3", "accept", "--reason", "Checked answer.", *scope)
            sealed, dependent = cli(*board_cli, "show", board, *scope)["tasks"]
            assert sealed["submission"]["worktree"]["checkpoint"] == seal and not dependent["ready"]
            assert cli(*inspect)["verification"]["state"] == "unavailable"
            fixture.git(checkout, "add", "answer.txt")
            fixture.git(checkout, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qm", "worker's first edit")
            head = fixture.git(checkout, "rev-parse", "HEAD").strip()
            verify = ("worktree", "verify-profile", script.assignment, "--base", assignment["base"], "--head", head)
            assert cli(*inspect)["verification"]["state"] == "pending"
            assert "requires passing worktree verification" in cli(*accept, ok=False)
            with pytest.raises(sqlite3.IntegrityError, match="requires passing worktree verification"):
                _update_task(journal, str(origin), "owner", board, "build", 3, "accept", reason="Older owner")
            first_verification = cli(*verify)
            preview = cli(*inspect)
            assert preview["verification"]["checks"] == first_verification["checks"]
            fixture.git(checkout, "update-index", "--assume-unchanged", "answer.txt")
            (checkout / "answer.txt").write_text("value = different\n")
            assert not fixture.git(checkout, "status", "--porcelain").strip()
            changed = cli(*inspect)["verification"]
            assert changed["state"] == "unavailable" and "differs from the submitted files" in changed["reason"]
            (checkout / "answer.txt").write_text("value = 2\n")
            fixture.git(checkout, "update-index", "--no-assume-unchanged", "answer.txt")
            newest = cli(*verify, "--round-id", "c" * 32)
            assert "verification changed" in cli(*accept, "--evidence", preview["sha256"], ok=False)
            with ExitStack() as attach:
                transport = []
                if hasattr(socket, "SO_PEERCRED"):
                    from tests.integration.test_companion_socket import local_host

                    directory = attach.enter_context(TemporaryDirectory(prefix="wairu-proof-"))
                    endpoint = Path(directory) / "board.sock"
                    listener = attach.enter_context(local_host(origin, Path(env["HOME"]), endpoint,
                                                               command=[str(host), *config, "host"]))
                    deadline = time.monotonic() + 15
                    while not endpoint.is_socket():
                        assert listener.poll() is None and time.monotonic() < deadline
                        time.sleep(0.025)
                    transport = ["--socket", str(endpoint)]
                peer = attach.enter_context(Peer([str(host), *config, *board_cli, "attach", board, *scope, *transport],
                                                 env, origin, timeout, tmp_path / "verify-board.log"))
                peer.terminal(b"r3 submitted")
                peer.send(b"a")
                peer.terminal(b"Worktree verification")
                peer.terminal(b"exact-answer")
                peer.send(b"/accept Verified the submitted checkout.\r")
                peer.terminal(b"Decision recorded")
            accepted, dependent = cli(*board_cli, "show", board, *scope)["tasks"]
            verification = accepted["decision"]["verification"]
            assert accepted["revision"] == 4 and dependent["ready"]
            assert verification["checks"] == newest["checks"] and verification["head"] == head
            assert verification["round"] == newest["round"] and verification["base"] == assignment["base"]
            assert not fixture.git(origin, "branch", "--list", "wairu/reviewed/*").strip()

        original_requests = ["original"] * (4 if guarded else 2)
        assignment_at = cli("worktree", "show", script.assignment)["through_seq"] if guarded else assignment["through_seq"]

        with Peer([str(host), *launch, "--record-turns", "--session", "owner"],
                  {**env, "CUT_WRITER_CONTINUATION": "1"}, origin, timeout, tmp_path / "transfer.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            (checkout / "answer.txt").write_text("value = outside\n")
            admit(peer, stale, number=2)
            peer.visible("agent_swarm · saved writer checkout changed", done[stale])
            wait_for_turn_close(peer)
            [refused] = journal.streams(str(origin), "coding", limit=1)
            [tool] = [event for event in journal.replay(str(origin), "coding", refused["id"])
                      if event["kind"] == "tool.result"]
            result = read_tool_receipt(journal, str(origin), tool["seq"], turn_id=refused["id"])
            assert result["state"] == "failed" and result["error_code"] == "stale_target"
            assert len(cli("swarm", "list")) == 1 and script.writer_requests == original_requests
            (checkout / "answer.txt").write_text("value = 2\n")
            expected_head = fixture.git(checkout, "rev-parse", "HEAD").strip()
            admit(peer, follow, number=3)
            assert peer.process.wait(timeout=timeout) == -signal.SIGKILL

        pending = cli("turn", "list")[0]
        assert not cli("turn", "show", pending["id"])["closed"]
        [destination] = [row for row in cli("swarm", "list") if row["id"] != source_id]
        destination_id = destination["id"]
        transferred = cli("swarm", "status", source_id)
        assert transferred["members"][0]["continued_as"] == f"{destination_id}/1"
        assert transferred["members"][1]["result"] == source["members"][1]["result"]
        with journal.transaction() as db:
            owner = db.execute(
                "SELECT batch, member FROM swarm_worktree_owners WHERE assignment=?", (script.assignment,),
            ).fetchone()
        assert tuple(owner) == (destination_id, 1)
        code, expired, output, error = fixture.invoke(
            host, [*config, "worktree", "retire", script.assignment, "--at", str(assignment_at),
                   "--head", expected_head], env, origin, timeout,
        )
        assert code != 0 and not expired and b"swarm batch is still open" in output + error
        recovery = f"/swarm recover {destination_id} --generation 1 --member 1 --member 2 --retry-unknown\r"
        with Peer([str(host), *launch, "--resume-turn", pending["id"]], env, origin,
                  timeout, tmp_path / "recover.log") as peer:
            peer.terminal(b"swarm_pending")
            (checkout / "answer.txt").write_text("value = after admission\n")
            peer.send(recovery.encode())
            peer.terminal(b"checkout changed after admission")
            assert "continuation" not in script.writer_requests
            (checkout / "answer.txt").write_text("value = 2\n")
            peer.send(recovery.encode())
            peer.terminal(done[follow].encode())
            wait_for_turn_close(peer)

        result = cli("swarm", "status", destination_id)
        continued = result["members"][0]
        assert result["generation"] == 2 and continued["agent_id"] == script.worker
        if guarded:
            assert result["budget_id"] == budget
        assert continued["worktree"]["checkpoint"]["head"] == expected_head
        assert continued["worktree"]["checkpoint"]["content_sha256"] == seal["content_sha256"]
        assert continued["result"]["worktree_checkpoint"]["head"] == expected_head
        assert (checkout / "answer.txt").read_text() == "value = 3\n"
        assert (checkout / "outside.txt").read_text() == "outside assignment\n"
        assert (fixture.snapshot(origin), fixture.git_state(origin)) == before
        assert script.writer_requests == original_requests + ["continuation"] * 2
        assert not script.failures
        if guarded:
            fixture.git(checkout, "add", "answer.txt")
            fixture.git(checkout, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qm", "worker's continued edit")
            retained = fixture.git(checkout, "rev-parse", "HEAD").strip()
            retired = cli("worktree", "retire", script.assignment, "--at", str(assignment_at),
                          "--head", retained)
            assert not checkout.exists() and retired["state"] == "retired"
            assert fixture.git(origin, "show", f"{retired['retirement']['ref']}:answer.txt").strip() == "value = 3"
            for batch in (source_id, destination_id):
                binding = cli("swarm", "status", batch)["members"][0]["worktree"]
                assert binding["retirement"]["state"] == "retired"
                assert binding["retirement"]["head"] == retained
            with Peer([str(host), *config, "swarm", "attach", destination_id], env, origin, timeout,
                      tmp_path / "retired-inspector.log") as peer:
                peer.terminal(b"Enter Details")
                peer.send(b"\x1bOB")
                peer.terminal(b"Retired worktree")
                peer.terminal(b"Retained commit")
            assert (fixture.snapshot(origin), fixture.git_state(origin)) == before


@pytest.mark.parametrize("mode", ["buffered", "guarded", "guarded-pending"])
def test_writable_swarm_recovers_edit_in_its_original_assignment(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    guarded = mode != "buffered"
    pending = mode == "guarded-pending"
    origin = tmp_path / "origin"
    origin.mkdir()
    items = ("left.txt", "right.txt")
    for item in items:
        (origin / item).write_text(f"committed {item}\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    (origin / "left.txt").write_text("owner staged\n")
    fixture.git(origin, "add", "left.txt")
    (origin / "keep.txt").write_text("owner untracked\n")
    before = fixture.snapshot(origin), fixture.git_state(origin)
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    timeout = 45

    class Script:
        lock = threading.Lock()
        requests = []
        failures = []
        assignments = []
        steps = {item: [] for item in items}
        council_packets = []

        def answer(self, body):
            messages = body["messages"]
            users = "\n".join(msg["content"] for msg in messages if msg["role"] == "user")
            names = {tool["function"]["name"] for tool in body.get("tools") or []}
            if users.startswith("{"):
                brief = json.loads(users)
                if (packet := brief.get("review_evidence")):
                    assert packet["schema"] == "wairu.worktree.review.v1"
                    assert brief["options"] == ["approve", "changes-requested"]
                    assert ("previous_round" in brief) == (guarded and len(self.council_packets) >= 2)
                    if "source_round" in brief:
                        return json.dumps({"order": ["second", "primary"], "reason": "Start with dissent.",
                                           "challenges": []})
                    if guarded:
                        earlier = [row["seat"] for row in brief["earlier_ballots"]]
                        second = body["model"] == "deepseek-chat"
                        expected = ([] if second else ["second"]) if "previous_round" in brief else (["primary"] if second else [])
                        assert earlier == expected
                    assert not names and "quoted code" in messages[0]["content"]
                    assert "+worker left.txt" in packet["diff"]
                    assert "worker right.txt" not in users and "owner staged" not in users
                    assert "PRIVATE_VERIFIER_MARKER" not in users and packet["paths"] == ["left.txt"]
                    assert [receipt["state"] for receipt in packet["verifications"]] == ["passed"]
                    if guarded:
                        assert packet["verifications"][0]["check"] == "left-only"
                        assert len(packet["verification_round"]) == 32 and len(packet["profile_sha256"]) == 64
                        assert len(packet["reviewer_profile_sha256"]) == 64
                    self.council_packets.append(packet)
                    choice = "changes-requested" if guarded and body["model"] == "deepseek-chat" else "approve"
                    return json.dumps({
                        "choice": choice, "rationale": "The candidate edits the assigned line.",
                        "strongest_objection": "The fixture does not test other callers.",
                        "verification": "Run the wider test suite before integration.",
                    })
            if fixture.TITLE in users:
                return "Worktree assignments"
            if PROMPT in users:
                pair = fixture.native_feedback(messages, "delegate-writers")
                if pair:
                    raw = json.loads(pair[-1][1])
                    assert all(member["ok"] for member in raw["members"])
                    return FINAL
                assert "agent_swarm" in names
                return "delegate-writers", "agent_swarm", {
                    "description": "Fix two independent files", "prompt_template": "Fix managed item {{item}}.",
                    "items": list(items), "member_worktrees": self.assignments,
                }
            item, = [item for item in items if f"Fix managed item {item}." in users]
            steps = self.steps[item]
            steps.append(len(steps))
            assert names == {"glob", "grep", "read_file_lines", "patch_file", "edit_file", "patch_files"}
            edit_tool = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "edit_file")
            edit_items = edit_tool["parameters"]["properties"]["edits"]["items"]
            assert set(edit_items["properties"]) == {"old", "new"}
            assert edit_items["required"] == ["old", "new"]
            if len(steps) == 1:
                return f"read-{item}", "read_file_lines", {"path": item}
            if len(steps) == 2:
                result = fixture.native_feedback(messages, f"read-{item}")
                assert f"committed {item}" in result[-1][1] and "owner staged" not in result[-1][1]
                edit = (f"patch-{item}", "patch_file", {
                    "path": item, "old_string": f"committed {item}", "new_string": f"worker {item}",
                })
                if item == "right.txt":
                    if pending:
                        edit[2]["expected_revision"] = json.loads(result[-1][1])["revision"]
                        return [(f"check-{item}", "read_file_lines", {"path": item}), edit]
                    return edit
                return [edit, ("reject-sibling", "patch_file", {
                    "path": "right.txt", "old_string": "", "new_string": "outside the assignment",
                }), ("reject-git", "patch_file", {
                    "path": ".git", "old_string": "", "new_string": "change metadata",
                }), ("reject-origin", "patch_file", {
                    "path": str(origin / "left.txt"), "old_string": "", "new_string": "change owner",
                })]
            assert len(steps) == 3
            received = fixture.native_feedback(messages, f"patch-{item}")[-1][1]
            assert item in received
            if item == "right.txt":
                assert ("post_image_observed" in received) != pending
                if pending:
                    assert "committed right.txt" in fixture.native_feedback(messages, f"check-{item}")[-1][1]
            else:
                for rejected in ("reject-sibling", "reject-git", "reject-origin"):
                    assert "denied" in fixture.native_feedback(messages, rejected)[-1][1].lower()
            return f"Fixed {item}. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as base_url:
        env, _ = fixture.configure("wairu", tmp_path, base_url)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config_file = tmp_path / "wairu.toml"
        config = ["--config", str(config_file)]
        launch = [*config, "run", "--engine", "lite", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL]

        def cli(*args):
            code, expired, output, error = fixture.invoke(host, [*config, *args], env, origin, timeout)
            assert not expired and code == 0, (output + error).decode(errors="replace")
            return json.loads(output)

        def refused(*args, reason):
            code, expired, output, error = fixture.invoke(host, [*config, *args], env, origin, timeout)
            detail = " ".join((output + error).decode(errors="replace").replace("│", " ").split())
            assert not expired and code != 0 and reason in detail, detail

        worktrees = [tmp_path / "left assignment", tmp_path / "right assignment"]
        verifier = [sys.executable, "-c",
                    "from pathlib import Path; assert Path('left.txt').read_text().strip() == 'worker left.txt'; "
                    "assert Path('right.txt').read_text().strip() == 'committed right.txt'; print('PRIVATE_VERIFIER_MARKER')"]
        profile = tmp_path / "verifier.toml"
        profile.write_text(
            f'version = 1\n[[checks]]\nname = "left-only"\nargv = {json.dumps(verifier)}\ntimeout_seconds = 10\n',
        )
        budget = None
        if guarded:
            pytest.importorskip("grimoire")
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
            original_config = config_file.read_text()
            config_file.write_text(original_config + (
                '\n[wairu.council.presets.release]\nrevision=1\nmax_rounds=2\n'
                'seats=["primary=deepseek/deepseek-flash","second=deepseek/deepseek-chat"]\n'
                'order="facilitator"\nknowledge="latest"\nfacilitator="deepseek/deepseek-flash"\n'
                '[wairu.council.presets.release.roles]\nprimary="wairu/council/roles/verifier"\n'
                'second="wairu/council/roles/maintainer"\n'
            ))
        created = [
            cli("worktree", "create", str(path), "--target", "main", "--owns", name,
                *(["--verifier-profile", str(profile), "--reviewer-preset", "release", "--review-budget", budget]
                  if guarded and name == "left.txt" else ["--require-verification"]))
            for path, name in zip(worktrees, items, strict=True)
        ]
        if guarded:
            assert created[0]["version"] == 5 and not script.requests
            assert created[0]["reviewer_profile"]["version"] == 2
            config_file.write_text(original_config)
        script.assignments = [entry["assignment"] for entry in created]
        grant = "/swarm on " + " ".join("--worktree " + aid for aid in script.assignments)
        if guarded:
            grant += f" --budget {budget} --guarded-stream --route deepseek/{fixture.MODEL}"
        cut = {"CUT_WRITER_READ_RESULT": "check-right.txt"} if pending else {"CUT_WRITER_RESULT": "1"}
        with Peer([str(host), *launch, "--record-turns", "--session", "owner"],
                  {**env, **cut}, origin, timeout, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send(PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            assert peer.process.wait(timeout=timeout) == -signal.SIGKILL

        [turn] = cli("turn", "list")
        [batch] = cli("swarm", "list")
        batch_id = batch["id"]
        inspection = cli("swarm", "status", batch_id)
        assert [m["state"] for m in inspection["members"]] == ["completed", "started"]
        assert [m["worktree"]["assignment"] for m in inspection["members"]] == script.assignments
        assert inspection["members"][1]["dispatch_state"] == "saved_worktree_feedback"
        assert (worktrees[1] / "right.txt").read_text() == ("committed" if pending else "worker") + " right.txt\n"
        count = len(script.requests)
        recovery = f"/swarm recover {batch_id} --generation 1 --member 2\r".encode()
        with Peer([str(host), *launch, "--resume-turn", turn["id"]],
                  env, origin, timeout, tmp_path / "reopened.log") as peer:
            peer.terminal(b"swarm_pending")
            fixture.git(worktrees[1], "switch", "--detach")
            peer.send(recovery)
            peer.terminal(b"registered checkout or base")
            assert len(script.requests) == count
            fixture.git(worktrees[1], "switch", created[1]["branch"].removeprefix("refs/heads/"))
            peer.send(recovery)
            peer.terminal(FINAL.encode())
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            receipts = CodingReceipts(journal, str(origin), turn["id"], parent="owner")
            deadline = time.monotonic() + 5
            receipts.load()
            while receipts.closed is None:
                assert time.monotonic() < deadline, "The resumed turn never closed"
                time.sleep(.025)
                receipts.load()

        assert not script.failures
        assert len(script.requests) == count + 2
        assert script.steps == {"left.txt": [0, 1, 2], "right.txt": [0, 1, 2]}
        roster = cli("swarm", "status", batch_id)
        assert roster["generation"] == 2
        assert roster["members"][0]["result"] == inspection["members"][0]["result"]
        assert [m["state"] for m in roster["members"]] == ["completed", "completed"]
        assert cli("turn", "show", turn["id"])["closed"]
        if budget:
            ledger = cli("budget", "show", budget, "--attempts")
            assert ledger["held"] == 0 and ledger["settled"] > 0
            assert len(ledger["attempts"]) == 6
            assert {attempt["state"] for attempt in ledger["attempts"]} == {"settled"}
            assert sum("/generation/2/member/2" in attempt["owner"] for attempt in ledger["attempts"]) == 1
        assert (fixture.snapshot(origin), fixture.git_state(origin)) == before
        assert (worktrees[0] / "left.txt").read_text() == "worker left.txt\n"
        assert (worktrees[0] / "right.txt").read_text() == "committed right.txt\n"
        assert (worktrees[1] / "left.txt").read_text() == "committed left.txt\n"
        assert (worktrees[1] / "right.txt").read_text() == "worker right.txt\n"
        if pending:
            return
        fixture.git(worktrees[0], "add", "left.txt")
        fixture.git(worktrees[0], "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "reviewed left")
        head = fixture.git(worktrees[0], "rev-parse", "HEAD").strip()
        verification_round = None
        if guarded:
            profile.unlink()
            verification_round = cli(
                "worktree", "verify-profile", script.assignments[0], "--base", created[0]["base"], "--head", head,
            )
            [verification] = verification_round["checks"]
            evidence = cli("swarm", "status", batch_id)["members"][0]["worktree"]
            assert evidence["verification_round"] == verification_round
            assert evidence["reviewer_profile"] == {"name": "release", "sha256": created[0]["reviewer_profile"]["sha256"]}
        else:
            verification = cli(
                "worktree", "verify", script.assignments[0], "--base", created[0]["base"], "--head", head, "--", *verifier,
            )
        assert verification["state"] == "passed"
        review_run = ("council", "run", "--worktree", script.assignments[0], "--base", created[0]["base"], "--head", head)
        if guarded:
            refused(*review_run, "--seat", f"primary=deepseek/{fixture.MODEL}",
                    reason="The pinned reviewer profile supplies the roster")
            refused(*review_run, "--order", "concurrent", reason="The pinned reviewer profile supplies the roster")
            refused(*review_run, "--require-citations", reason="The pinned reviewer profile supplies the roster")
            refused("worktree", "review", script.assignments[0], "--base", created[0]["base"], "--head", head,
                    "--reviewer", "fixture", "--decision", "approve", reason="Approval requires a closed council")
            count = len(script.requests)
            preview = cli(*review_run, "--preview-roster")
            reviewed_evidence = preview["evidence_preview"]["worktree"]
            assert "diff" not in reviewed_evidence and reviewed_evidence["head"] == head
            assert [row["seq"] for row in reviewed_evidence["verifications"]] == [verification["seq"]]
            with Peer([str(host), *launch, "--session", "review-preview"], env, origin, timeout,
                      tmp_path / "preview.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/council ask --worktree {script.assignments[0]}\r".encode())
                peer.terminal(b"Committed worktree")
                peer.terminal(b"Pinned council draft ready")
                assert len(script.requests) == count
                peer.send(b"\x11")
                assert peer.process.wait(timeout=10) == 0
            review_calls = preview["roster_preview"]["max_model_calls"]
            assert review_calls == 5
            assert preview["roster_preview"]["sha256"] == created[0]["reviewer_profile"]["roster_sha256"]
            assert preview["roster_preview"]["order"] == "facilitator" and preview["roster_preview"]["knowledge"] == "latest"
            expected_destinations = {row["name"]: row["destination_revision"] for row in preview["roster_preview"]["seats"]}
            assert all(len(revision) == 64 for revision in expected_destinations.values())
            moved_config = original_config.replace(f"{base_url}/v1", f"{base_url}/moved/v1")
            assert moved_config != original_config
            config_file.write_text(moved_config)
            try:
                refused(*review_run, reason="Preview the roster again")
            finally:
                config_file.write_text(original_config)
            assert len(script.requests) == count
            code, expired, output, error = fixture.invoke(
                host, [*config, *review_run], {**env, "CUT_COUNCIL_MEMO": "1"}, origin, timeout,
            )
            assert not expired and code == -signal.SIGKILL, (output + error).decode(errors="replace")
            [saved] = cli("council", "list")
            assert len(script.requests) == count + review_calls
            council = cli(*review_run)
            assert council["council_id"] == saved["id"]
            assert cli(*review_run) == council and len(script.requests) == count + review_calls
            assert [request["body"]["model"] for request in script.requests[count:]] == [
                "deepseek-flash", "deepseek-chat", "deepseek-flash", "deepseek-chat", "deepseek-flash",
            ]
            assert council["order"] == "facilitator" and council["knowledge"] == "latest"
            assert council["voting_order"]["seats"] == ["second", "primary"]
            assert len(council["rounds"]) == 2 and len(council["voter_roles"]) == 2
            assert council["review_evidence"]["reviewer_profile_sha256"] == created[0]["reviewer_profile"]["sha256"]
            assert {row["seat"]: row["destination_revision"] for row in council["seats"]} == {
                key: value for key, value in expected_destinations.items() if key != "facilitator"
            }
        else:
            council = cli(*review_run, "--verification", str(verification["seq"]),
                          "--seat", f"primary=deepseek/{fixture.MODEL}", "--seat", "second=deepseek/deepseek-chat")
        assert len(script.council_packets) == (4 if guarded else 2)
        assert all(packet == script.council_packets[0] for packet in script.council_packets)
        assert council["review_evidence"]["head"] == head
        assert council["recommendation"] == (None if guarded else "approve")
        if guarded:
            after_review = cli("budget", "show", budget, "--attempts")
            review_charges = [
                row for row in after_review["attempts"] if row["owner"].startswith(f"council/{council['council_id']}/")
            ]
            assert len(after_review["attempts"]) == 11 and len(review_charges) == 5
            assert {row["state"] for row in review_charges} == {"settled"} and after_review["held"] == 0
        assert cli("council", "show", council["council_id"]) == council
        assert cli("worktree", "show", script.assignments[0])["reviews"] == []
        review_args = (
            "worktree", "review", script.assignments[0], "--base", created[0]["base"], "--head", head,
            "--reviewer", "fixture observer", "--decision", "approve", "--verification", str(verification["seq"]),
            "--council", council["council_id"],
        )
        if guarded:
            refused(*review_args, reason="The council was unresolved")
            refused(*review_args, "--council-seat", "second", reason="does not match the requested decision")
        reviewed = cli(*review_args, *(["--council-seat", "primary"] if guarded else []))
        assert reviewed["council"]["evidence_sha256"] == council["review_evidence"]["sha256"]
        assert {row["seat"] for row in reviewed["council"]["voters"]} == ({"primary"} if guarded else {"primary", "second"})
        published = cli("worktree", "prepare", script.assignments[0], "--review", str(reviewed["seq"]))
        assert published["council"] == reviewed["council"]
        projected = cli("swarm", "status", batch_id)["members"][0]["worktree"]["review"]
        assert projected == {"seq": reviewed["seq"], "decision": "approve", "base": created[0]["base"],
                             "head": head, "published_branch": published["branch"], "verifications": [verification["seq"]],
                             "council": reviewed["council"],
                             **({"verification_round": verification_round["round"]} if verification_round else {})}
        with Peer([str(host), *config, "swarm", "attach", batch_id], env, origin, timeout,
                  tmp_path / "inspector.log") as peer:
            peer.terminal(b"Enter Details")
            peer.send(b"\x1bOB")
            if verification_round:
                peer.terminal(b"Verifier round")
                peer.terminal(verification_round["round"][:8].encode())
                peer.terminal(b"left-only")
            peer.terminal(f"Review #{reviewed['seq']}".encode())
            if not verification_round:
                peer.terminal(f"Verifier receipts #{verification['seq']}".encode())
            peer.terminal(b"Prepared branch")
            if guarded:
                # The profile and metering details fill the compact initial viewport.
                peer.send(b"\r" + b"\x1bOB" * 4)
            peer.terminal(b"Council advice")
            if guarded:
                peer.terminal(b"release")
        if guarded:
            newer = cli("worktree", "verify-profile", script.assignments[0], "--base", created[0]["base"],
                        "--head", head, "--round-id", "a" * 32)
            assert newer["state"] == "passed"
            refused(*review_run, "--expect-evidence", preview["evidence_preview"]["sha256"],
                    reason="Council evidence changed since preview")
            refused(
                "worktree", "review", script.assignments[0], "--base", created[0]["base"], "--head", head,
                "--reviewer", "fixture", "--decision", "approve", "--council", council["council_id"],
                "--council-seat", "primary", reason="The council did not complete the pinned reviewer profile",
            )
            assert len(script.requests) == count + review_calls
        else:
            (worktrees[0] / "left.txt").write_text("candidate after council\n")
            fixture.git(worktrees[0], "add", "left.txt")
            fixture.git(worktrees[0], "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                        "commit", "-qm", "new candidate")
            changed = fixture.git(worktrees[0], "rev-parse", "HEAD").strip()
            fresh = cli(
                "worktree", "verify", script.assignments[0], "--base", created[0]["base"], "--head", changed,
                "--", sys.executable, "-c", "assert open('left.txt').read().strip() == 'candidate after council'",
            )
            refused(
                "worktree", "review", script.assignments[0], "--base", created[0]["base"], "--head", changed,
                "--reviewer", "fixture observer", "--decision", "approve", "--verification", str(fresh["seq"]),
                "--council", council["council_id"], reason="council did not review this exact worktree evidence",
            )
            assert len(script.council_packets) == 2


@pytest.mark.parametrize(("retry", "checked", "surface", "stop"), [
    (True, False, "cli", None), (False, True, "cli", None), (False, False, "cli", None),
    (False, False, "classic", None), (False, False, "next", None), (False, True, "cli", "escalated"),
    (False, False, "cli", "cutoff"), (False, False, "cli", "tool-cutoff"),
], ids=["same-writer-iteration", "checked-follow-up", "unchecked-follow-up", "classic-follow-up", "next-follow-up",
        "checked-escalation", "darwin-guarded-cutoff", "darwin-guarded-tool-cutoff"])
def test_swarm_requires_each_declared_file_even_after_a_passing_check(tmp_path, monkeypatch, retry, checked, surface, stop):
    import asyncio

    from llmcore import LLMCore

    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import SessionJournal
    from tests.integration.test_background_operator_swarm import _wait_for_fixture_job
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_worktrees import _settled_worktree

    escalated = stop == "escalated"
    cutoff = stop in ("cutoff", "tool-cutoff")
    darwin = surface == "next" or cutoff
    if stop == "tool-cutoff" and not hasattr(LLMCore, "can_recover_guarded_tool_cutoff"):
        pytest.skip("Installed llmcore predates guarded DeepSeek tool cutoff receipts")

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    test_path = "regression test.txt"
    profile = tmp_path / "profile.toml"
    check = [sys.executable, "-B", "-c", "assert open('source.txt').read() == 'verified\\n'"]
    profile.write_text(f'version=1\n[[checks]]\nname="contract"\ntimeout_seconds=15\nargv={json.dumps(check)}\n')
    truncated = "Final Answer: Source is ready. Still missing the regression. GOAL_COMPLETE"
    truncated_tool = ("clipped-proposal", "patch_file", {
        "path": test_path, "old_string": "", "new_string": "must stay unpublished\n", "expected_revision": "absent",
    })
    if cutoff:
        original_completion = fixture.completion

        def completion(body, answer):
            mime, payload = original_completion(body, answer, fragment_tools=answer == truncated_tool)
            if answer == truncated:
                assert mime == "text/event-stream" and '"finish_reason": "stop"' in payload
                payload = payload.replace('"finish_reason": "stop"', '"finish_reason": "length"')
            elif answer == truncated_tool:
                prefix, tail, terminal = payload.split("\n\n", 2)
                assert mime == "text/event-stream" and '"arguments"' in tail and '"finish_reason": "tool_calls"' in terminal
                payload = prefix + "\n\n" + terminal.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
            return mime, payload

        monkeypatch.setattr(fixture, "completion", completion)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.phases = {False: 0, True: 0}

        def darwin_answer(self, messages):
            raw = json.dumps(messages)
            continuing = self.phases[False] == 5
            self.phases[continuing] += 1
            phase = self.phases[continuing]
            if phase == 1:
                if continuing:
                    assert "Verified edits from your partial draft" in raw and "previous assignment" in raw
                return "Plan:\n1. Read the source.\n2. Make the assigned change.\nReasoning:\nKeep the workspace isolated."
            if phase == 2:
                return "source-read", "read_file_lines", {"path": "source.txt"}
            if phase == 3:
                if continuing:
                    assert "verified" in raw
                    return "regression", "patch_file", {
                        "path": test_path, "old_string": "", "new_string": "regression proof\n", "expected_revision": "absent",
                    }
                return "source-edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "verified",
                    "expected_revision": byte_revision(b"original\n"),
                }
            if phase == 4:
                return "verify", "read_file_lines", {"path": test_path if continuing else "source.txt"}
            assert phase == 5 and ("regression proof" if continuing else "verified") in raw, (continuing, phase)
            if cutoff and not continuing:
                return truncated_tool if stop == "tool-cutoff" else truncated
            return "Final Answer: Verified the assigned file. GOAL_COMPLETE"

        def answer(self, body):
            messages = body["messages"]
            if darwin:
                return self.darwin_answer(messages)
            if fixture.native_feedback(messages, "regression"):
                return "Verified both required files. GOAL_COMPLETE"
            remaining = next((message["content"] for message in messages if isinstance(message.get("content"), str) and (
                "The host has no settled net edit for" in message["content"]
                or "Finish the requested regression" in message["content"]
            )), None)
            if remaining is not None:
                if retry:
                    assert f"no settled net edit for {json.dumps([test_path])}" in remaining
                else:
                    assert "Verified edits from your partial draft" in remaining
                    if blocked := fixture.native_feedback(messages, "rewrite"):
                        assert "preserves the file edit" in blocked[-1][1]
                    else:
                        return "rewrite", "patch_file", {
                            "path": "source.txt", "old_string": "verified", "new_string": "original",
                            "expected_revision": byte_revision(b"verified\n"),
                        }
                return "regression", "patch_file", {
                    "path": test_path, "old_string": "", "new_string": "regression proof\n", "expected_revision": "absent",
                }
            if edit := fixture.native_feedback(messages, "source-edit"):
                if checked:
                    assert json.loads(edit[-1][1])["draft_check"]["state"] == "passed"
                if escalated:
                    return "The source change passed.\n\nNEEDS_ESCALATION: Should the regression check the verified value?"
                return "The source change is ready. GOAL_COMPLETE"
            if read := fixture.native_feedback(messages, "source-read"):
                return "source-edit", "patch_file", {"path": "source.txt", "old_string": "original",
                    "new_string": "verified", "expected_revision": json.loads(read[-1][1])["revision"]}
            return "source-read", "read_file_lines", {"path": "source.txt"}

    script = Writer()
    cli = Path(sys.executable).with_name("wairu")
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (
            str(Path(wairu.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH"),
        )))
        if darwin and not cutoff:
            config_path = Path(flags[1])
            configured = config_path.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
            config_path.write_text(configured.replace('thinking="disabled"\n', ""))
        with Path(flags[1]).open("a") as config:
            config.write(f"\n[wairu.plugins.files]\nallowed_dirs={json.dumps([str(tmp_path)])}\n"
                         f"\n[wairu.subagents]\nmax_iterations_per_child={2 if retry else 1}\n"
                         "required_edit_retry_turns=1\n")
            if darwin:
                config.write('\n[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
                             f"observe_source_reads={'false' if cutoff else 'true'}\nmax_tool_attempts=6\n")

        def run(*args, expected=0):
            code, expired, out, err = fixture.invoke(cli, [*flags[:2], *args], env, origin, 90)
            assert not expired and code == expected and not script.failures, (out, err, script.failures)
            return json.loads(out)

        writer = tmp_path / "writer"
        assignment = run("worktree", "create", str(writer), "--target", "main", "--owns", "source.txt",
                         "--owns", test_path, *(("--verifier-profile", str(profile)) if checked else ()))
        launch = ("swarm", "run", "--task", "Update the source and add the regression.",
                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}")
        if darwin:
            launch += ("--member-engine", "1=darwin")
        if not retry and not checked and surface == "cli":
            _, expired, out, err = fixture.invoke(
                cli, [*flags[:2], *launch, "--require-edit-path", "1=forbidden.txt"], env, origin, 90,
            )
            assert not expired and b"Required file edits must belong" in out + err
            assert not script.requests
        launch += ("--require-edit-path", "1=source.txt", "--require-edit-path", f"1={test_path}")
        if checked:
            launch += ("--draft-check", "1=contract")
        if cutoff:
            from wairu.sessions.spending import BudgetLedger

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            ledger = BudgetLedger(journal, str(origin))
            budget = ledger.create(50_000_000_000, 1024)
            launch += ("--budget", budget)
            cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add

async def cut_after_capped_reply(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'attempt.settled' and body.get('stream_finish_reason') == 'length':
        os.killpg(os.getpid(), signal.SIGKILL)

RecordedWorkerTurn.add = cut_after_capped_reply
main()
"""
            status, expired, out, err = fixture.invoke(sys.executable, ["-c", cut, *flags[:2], *launch], env, origin, 120)
            assert not expired and status == -signal.SIGKILL, (out, err, script.failures)
            assert not (writer / test_path).exists()
            attempts = ledger.status(budget, attempts=True)["attempts"]
            assert len(attempts) == 5 and all(attempt["state"] == "settled" for attempt in attempts)
            [batch] = run("swarm", "list")
            [pending] = run("swarm", "recovery", batch["id"])["workers"]
            assert pending["action"] == "resume" and not pending["retry_unknown"]
            first = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", expected=1)
            assert len(script.requests) == 5
            assert ledger.status(budget, attempts=True)["attempts"] == attempts and not (writer / test_path).exists()
        else:
            first = run(*launch)
        [member] = first["members"]
        report = member["result"]["required_edits"]
        if retry:
            assert member["state"] == "completed" and member["result"]["iterations"] == 2
            assert report["status"] == "passed" and len({edit["turn_id"] for edit in report["edits"]}) == 2
        else:
            assert member["state"] == "failed"
            assert report["status"] == "missing" and report["missing"] == [test_path]
            assert [edit["path"] for edit in report["edits"]] == ["source.txt"]
            if checked:
                assert member["result"]["incomplete_draft"]["verification"]["state"] == "passed"
            else:
                assert member["result"]["worktree_checkpoint"]["head"] == assignment["base"]
            recovery = run("swarm", "recovery", first["batch_id"])
            assert any("--finish-partial" in choice["command"] for choice in recovery["choices"])
            if escalated:
                assert recovery["workers"][0]["owner_input_required"]
                assert recovery["workers"][0]["owner_question"] == "Should the regression check the verified value?"
                assert member["result"]["error"] == "subagent requested escalation"
                assert "Should the regression check the verified value?" in member["result"]["summary"]
            if cutoff:
                assert member["result"]["output_truncated"] and member["result"]["transcript"]
                assert "GOAL_COMPLETE" not in member["result"]["summary"]
                assert "clipped-proposal" not in json.dumps(member["result"])
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            request = uuid.uuid4().hex
            response = "Yes, assert the verified value. " if escalated else ""
            follow = ["swarm", "follow", member["agent_id"], response + "Finish the requested regression.", "--finish-partial",
                      "--request-id", request]
            if surface == "cli" and (checked or cutoff):
                followed = run(*follow)
                replay = run(*follow)
                assert replay["batch_id"] == followed["batch_id"] and replay["submission_reused"]
            elif surface == "cli":
                cut = f"""
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add

async def cut_after_file_effect(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'tool.result':
        result = body['result']
        if (result['tool_name'] == 'patch_file' and result['success']
                and result['result']['path'] == {str(writer / test_path)!r}):
            os.killpg(os.getpid(), signal.SIGKILL)

RecordedWorkerTurn.add = cut_after_file_effect
main()
"""
                status, expired, out, err = fixture.invoke(sys.executable, ["-c", cut, *flags[:2], *follow], env, origin, 90)
                assert not expired and status == -signal.SIGKILL, (out, err, script.failures)
                [successor] = [row["id"] for row in journal.streams(str(origin), "swarm") if row["id"] != first["batch_id"]]
                assert (writer / test_path).read_text() == "regression proof\n"
                followed = run("swarm", "resume", successor, "--generation", "1", "--member", "1")
            else:
                import shlex

                monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
                from replacement_interactive import Peer

                if surface == "next":
                    pytest.importorskip("avui")
                env["PROMPT_TOOLKIT_NO_CPR"] = "1"
                launcher = cli if surface == "classic" else cli.with_name("wairu-next")
                command = [str(launcher), *flags[:2], "run", "--session", "owner", "--engine", "lite",
                           "--provider", "deepseek", "--model", fixture.MODEL]
                if surface == "classic":
                    command.append("--no-tui")
                with Peer(command, env, origin, 120, tmp_path / "follow-terminal.log") as peer:
                    peer.terminal(b"Enter sends" if surface == "next" else b"wairu [")
                    peer.send(("/" + shlex.join(follow) + "\r").encode())
                    peer.terminal(b"Background swarm")
                    peer.send(b"/quit\r")
                jobs = ProcessJobs(journal, origin, "owner")
                [job] = jobs.list()
                waited = asyncio.run(_wait_for_fixture_job(jobs, job["id"], waits=12))
                if waited["timed_out"]:
                    jobs.stop(job["id"])
                assert not waited["timed_out"] and jobs.inspect(job["id"])["returncode"] == 0, (
                    jobs.read(job["id"], "stderr", 0, 4096), script.failures,
                )
                followed = read_swarm(journal, str(origin), job["swarm_batch"])
            [continued] = followed["members"]
            assert continued["state"] == "completed" and continued["agent_id"] == member["agent_id"]
            assert [edit["path"] for edit in continued["result"]["required_edits"]["edits"]] == [test_path]
            assert continued["result"]["required_edits"]["retained"] == report["edits"]
            assert continued["result"]["worktree_writes"] == 1
            [opening] = journal.events(str(origin), "swarm", followed["batch_id"], limit=1)
            [source] = opening["body"]["continuations"]
            with journal.transaction() as db, pytest.raises(ValueError, match="Retained file edits differ"):
                _settled_worktree(db, source, continued_paths=(["source.txt", test_path], []), exact_paths=True)
            with journal.transaction() as db, pytest.raises(ValueError, match="Retained file edits differ"):
                _settled_worktree(db, source, continued_paths=([test_path], report["edits"]), exact_paths=True)
            if darwin:
                assert continued["engine"] == member["engine"] == "darwin"
        assert (writer / "source.txt").read_text() == "verified\n"
        assert (writer / test_path).read_text() == "regression proof\n"
        assert len(script.requests) == (10 if darwin else 5 if retry else 6)


@pytest.mark.parametrize("case", ["progress", "restart", "exhausted"])
def test_required_paths_focus_a_writer_that_stops_making_progress(tmp_path, case):
    from benchmarks import replacement as fixture

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    test_path = "regression test.txt"
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            messages = body["messages"]
            if request == 1:
                return "source-read", "read_file_lines", {"path": "source.txt"}
            if request == 2:
                read = fixture.native_feedback(messages, "source-read")
                assert read and read[-1][0] == "reply"
                return "source-edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "verified",
                    "expected_revision": json.loads(read[-1][1])["revision"],
                }
            if request == 3:
                assert fixture.native_feedback(messages, "source-edit")
                return "The implementation is in place. I will add the requested regression."
            if request == 4:
                return "notes-edit", "patch_file", {"path": "notes.txt", "old_string": "",
                    "new_string": "Working notes\n", "expected_revision": "absent"}
            if request == 5:
                assert fixture.native_feedback(messages, "notes-edit")
                return "I wrote notes. I will add the requested regression next."
            if request == 6:
                assert f"The host has no settled net edit for {json.dumps([test_path])}" in messages[-1]["content"]
                names = {tool["function"]["name"] for tool in body.get("tools", ())}
                assert "patch_file" in names and names <= {"patch_file", "patch_files", "edit_file"}
                if case == "exhausted":
                    return "I intend to add the regression in another iteration."
                return "regression", "patch_file", {"path": test_path, "old_string": "",
                    "new_string": "regression proof\n", "expected_revision": "absent"}
            assert request == 7 and case != "exhausted" and fixture.native_feedback(messages, "regression")
            return "Both required files are ready. GOAL_COMPLETE"

    script = Writer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f"\n[wairu.plugins.files]\nallowed_dirs={json.dumps([str(tmp_path)])}\n"
                         "\n[wairu.subagents]\nmax_iterations_per_child=4\n"
                         "required_edit_retry_turns=1\nrequired_edit_read_limit_turns=1\n"
                         "required_edit_count_uncapped_turns=true\nrequired_edit_focus_read_rounds=0\n")

        def run(*args):
            code, expired, out, err = fixture.invoke(host, [*flags[:2], *args], env, origin, 90)
            assert not expired and code == 0 and not script.failures, (out, err, script.failures)
            return json.loads(out)

        assignment = run("worktree", "create", str(checkout), "--target", "main",
                         "--owns", "source.txt", "--owns", test_path, "--owns", "notes.txt")
        launch = ("swarm", "run", "--task", "Update the source and add the regression.",
                  "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={assignment['assignment']}",
                  "--require-edit-path", "1=source.txt", "--require-edit-path", f"1={test_path}")
        if case == "restart":
            code, expired, out, err = fixture.invoke(
                host, [*flags[:2], *launch], {**env, "CUT_REQUIRED_PATH_RETRY": "1"}, origin, 90,
            )
            assert not expired and code == -signal.SIGKILL, (out, err, script.failures)
            assert len(script.requests) == 5 and not (checkout / test_path).exists()
            [batch] = run("swarm", "list")
            brief = run("swarm", "assignment", batch["id"], "1", "--json")
            assert json.dumps(["source.txt", test_path]) in brief["text"]
            config.write_text(config.read_text().replace("required_edit_retry_turns=1", "required_edit_retry_turns=0")
                              .replace("required_edit_read_limit_turns=1", "required_edit_read_limit_turns=0")
                              .replace("required_edit_focus_read_rounds=0", "required_edit_focus_read_rounds=false"))
            roster = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        else:
            roster = run(*launch)
        [member] = roster["members"]
        result = member["result"]
        assert result["iterations"] == 3
        assert (checkout / "source.txt").read_text() == "verified\n"
        assert (checkout / "notes.txt").read_text() == "Working notes\n"
        expected = ["source.txt"] if case == "exhausted" else ["source.txt", test_path]
        assert [edit["path"] for edit in result["required_edits"]["edits"]] == expected
        if case == "exhausted":
            assert member["state"] == "failed" and result["required_edits"]["missing"] == [test_path]
            assert result["error"] == "The writer did not settle every required file edit"
            assert not (checkout / test_path).exists() and len(script.requests) == 6
        else:
            assert member["state"] == "completed" and result["required_edits"]["status"] == "passed"
            assert (checkout / test_path).read_text() == "regression proof\n" and len(script.requests) == 7


@pytest.mark.parametrize("case", [
    "timeout", "pipeline", "unavailable", "unavailable-restart", "unavailable-disabled", "unavailable-guarded",
])
def test_worktree_recovers_a_draft_with_a_replacement_verifier(tmp_path, case):
    from shlex import quote
    from shutil import which

    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.worktrees import Worktrees

    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "source.txt").write_text("original\n")
    pipeline = case == "pipeline"
    unavailable = case.startswith("unavailable")
    stops = unavailable and case != "unavailable-disabled"
    verify_log = tmp_path / "verifier.log"
    launcher_ready = tmp_path / "launcher.ready"
    expected = "unavailable" if unavailable else "unconfirmed" if pipeline else "timed_out"
    selection = "@all" if pipeline else "acceptance"
    if pipeline:
        if os.name != "posix" or not all(which(binary) for binary in ("sh", "tee", "tail")):
            pytest.skip("requires a POSIX test pipeline")
        ledger = tmp_path / "checks"
        (origin / "checked_test.py").write_text(
            "import unittest\nfrom pathlib import Path\n"
            "class DraftTest(unittest.TestCase):\n"
            "    def test_candidate(self):\n"
            f"        with Path({str(ledger)!r}).open('a') as log: print('checked', file=log)\n"
            "        self.assertEqual(Path('source.txt').read_text(), 'verified\\n')\n"
        )
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    profile = tmp_path / "verifier.toml"
    replacement = tmp_path / "replacement.toml"
    if pipeline:
        repaired = [sys.executable, "-B", "-m", "unittest", "checked_test"]
        argv = [which("sh"), "-c", f"{quote(sys.executable)} -B -m unittest checked_test 2>&1 | tee checked.log | tail -n 1"]
    elif unavailable:
        launcher = tmp_path / "launcher.py"
        launcher.write_text(
            "from pathlib import Path\n"
            f"with Path({str(verify_log)!r}).open('a') as log: print('checked', file=log)\n"
            f"if not Path({str(launcher_ready)!r}).is_file(): raise SystemExit(125)\n"
            "assert Path('source.txt').read_text() == 'verified\\n'\n"
        )
        argv = repaired = [sys.executable, "-B", str(launcher)]
    else:
        argv = repaired = [sys.executable, "-B", "-c", "import time; from pathlib import Path; time.sleep(2); "
                           "assert Path('source.txt').read_text() == 'verified\\n'"]
    definition = 'version=1\n[[checks]]\nname="acceptance"\ntimeout_seconds={timeout}\nargv={argv}\n'
    if unavailable:
        definition += 'unavailable_exit_codes=[125]\n'
    verifier = definition.format(timeout=10 if unavailable else 15 if pipeline else 1, argv=json.dumps(argv))
    profile.write_text(verifier)
    replacement.write_text(definition.format(timeout=15, argv=json.dumps(repaired)))

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if edit := fixture.native_feedback(messages, "edit"):
                check = json.loads(edit[-1][1])["draft_check"]
                assert check["state"] == expected
                if pipeline:
                    assert check["exit_code"] == 0 and check["test_pipeline_runner"] == "unittest"
                    assert check["checks"][0]["test_pipeline_runner"] == "unittest"
                if unavailable:
                    assert not stops and check["exit_code"] == 125
                return "Wrote the assigned bytes. GOAL_COMPLETE"
            if read := fixture.native_feedback(messages, "read"):
                return "edit", "patch_file", {
                    "path": "source.txt", "old_string": "original", "new_string": "verified",
                    "expected_revision": json.loads(read[-1][1])["revision"],
                }
            return "read", "read_file_lines", {"path": "source.txt"}

    script = Writer()
    cli = Path(sys.executable).with_name("wairu")
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write("\n[wairu.subagents]\nmax_iterations_per_child=1\n")

        def disable_verifier_stop():
            config.write_text(config.read_text().replace(
                "[wairu.protocol]\n", "[wairu.protocol]\nworker_stop_on_unavailable_verifier=false\n",
            ))

        if case == "unavailable-disabled":
            disable_verifier_stop()

        def run(*args, error=None, expected_code=0):
            status, expired, out, err = fixture.invoke(cli, [*flags[:2], *args], env, origin, 70)
            assert not expired and not script.failures, (out, err, script.failures)
            if error is not None:
                assert status == 2 and error in err.decode(), (out, err)
                return None
            assert status == expected_code, (out.decode(), err.decode())
            return json.loads(out)

        original = run("worktree", "create", str(tmp_path / "writer"), "--target", "main",
                       "--owns", "source.txt", "--verifier-profile", str(profile))
        budget = (run("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
                  if case == "unavailable-guarded" else None)
        launch = ("swarm", "run", "--task", "Write the verified text.", "--model", f"deepseek:{fixture.MODEL}",
                  "--worktree", f"1={original['assignment']}", "--require-edit", "1", "--draft-check", f"1={selection}",
                  *(("--budget", budget) if budget else ()))
        if pipeline or case == "unavailable-restart":
            cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import SessionJournal

original = SessionJournal.append

def append(self, **kwargs):
    result = original(self, **kwargs)
    if kwargs['kind'] == 'draft_check.settled':
        os.killpg(os.getpid(), signal.SIGKILL)
    return result

SessionJournal.append = append
main()
"""
            status, expired, out, err = fixture.invoke(sys.executable, ["-B", "-c", cut, *flags[:2], *launch], env, origin, 45)
            assert status == -signal.SIGKILL and not expired and not script.failures, (out, err, script.failures)
            log = ledger if pipeline else verify_log
            assert len(script.requests) == 2 and log.read_text().splitlines() == ["checked"]
            if unavailable:
                disable_verifier_stop()
            [batch] = run("swarm", "list")
            first = run("swarm", "resume", batch["id"], "--member", "1", "--generation", "1", expected_code=1)
            assert log.read_text().splitlines() == ["checked"]
        else:
            first = run(*launch)
        assert first["members"][0]["state"] == "failed"
        if stops:
            assert first["members"][0]["result"]["recovery_state"] == "draft_verifier_unavailable"
            assert first["members"][0]["result"]["worktree_writes"] == 1
        if budget:
            attempts = run("budget", "show", budget, "--attempts")["attempts"]
            assert len(attempts) == 2 and all(row["state"] == "settled" for row in attempts)
        requests = len(script.requests)
        advice = run("swarm", "recovery", first["batch_id"], "--member", "1")
        assert advice["workers"][0]["checked_draft"]["state"] == expected
        assert any(choice["action"] == "recover_draft" and not choice["retry_unknown"] for choice in advice["choices"])
        if stops:
            assert advice["workers"][0]["action"] == "recover_draft"
        recover = ("swarm", "recover-draft", first["batch_id"], "1")
        source = run(*recover, "--output")
        assert source["check"]["state"] == source["diagnostics"]["state"] == expected
        assert source["verifier"]["profile_sha256"] == original["verification_profile"]["sha256"]

        destination = tmp_path / "recovered"
        recovery = (*recover, "--run", source["check"]["run"], "--worktree", str(destination))
        if pipeline:
            run(*recovery, error="Use a replacement verifier profile")
            run(*recovery, "--verifier-profile", str(profile), error="Use a different verifier profile")
            assert not destination.exists()
        replacement_args = ("--verifier-profile", str(replacement)) if case != "unavailable-restart" else ()
        chosen = run(*recovery, *replacement_args)["worktree"]
        assert chosen["base"] == chosen["head"] == source["check"]["draft_commit"]
        assert chosen["review_base"] == chosen["target_head"] == original["base"]
        assert (chosen["verification_profile_sha256"] == source["verifier"]["profile_sha256"]) == (not replacement_args)
        assert chosen["owned_paths"] == ["source.txt"]
        assert (destination / "source.txt").read_text() == "verified\n"
        assert run(*recovery, *replacement_args)["worktree"] == chosen
        if replacement_args:
            run(*recovery, error="Use a replacement verifier profile" if pipeline else "uses a different verifier")

        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        manager = Worktrees(journal, origin)
        identity = (chosen["assignment"], chosen["target_head"], chosen["head"])
        with pytest.raises(ValueError, match="verification|verifier"):
            manager.council_packet(*identity, [], pin=False)
        if unavailable:
            assert source["check"]["exit_code"] == 125
            launcher_ready.touch()
        verified = run("worktree", "verify-profile", chosen["assignment"],
                       "--base", chosen["target_head"], "--head", chosen["head"])
        assert verified["state"] == "passed"
        assert verified["head"] == source["check"]["draft_commit"]
        [check] = verified["checks"]
        assert check["name"] == "acceptance"
        packet = manager.council_packet(*identity, [check["seq"]], pin=False)
        assert packet["recovered_draft"]["state"] == expected
        assert packet["recovered_draft"]["run"] == source["check"]["run"]
        assert packet["verifications"][0]["state"] == "passed"
        assert packet["profile_sha256"] == chosen["verification_profile_sha256"]
        assert run(*recover)["check"] == source["check"]
        assert len(script.requests) == requests == (2 if stops else 3)
        if budget:
            assert run("budget", "show", budget, "--attempts")["attempts"] == attempts
        if pipeline:
            assert ledger.read_text().splitlines() == ["checked", "checked"]
        if unavailable:
            assert verify_log.read_text().splitlines() == ["checked", "checked"]
        assert (origin / "source.txt").read_text() == "original\n"


def test_operator_resume_defers_only_the_writer_with_a_changed_checkout(tmp_path):
    from benchmarks import replacement as fixture

    origin = tmp_path / "origin"
    origin.mkdir()
    for name in ("left.txt", "right.txt"):
        (origin / name).write_text("original\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    dispatched = []

    class Writers:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            path = "right.txt" if "Replace the right file" in json.dumps(messages) else "left.txt"
            if fixture.native_feedback(messages, "edit"):
                return "Wrote the assigned file. GOAL_COMPLETE"
            if read := fixture.native_feedback(messages, "read"):
                return "edit", "patch_file", {"path": path, "old_string": "original", "new_string": "verified",
                                              "expected_revision": json.loads(read[-1][1])["revision"]}
            dispatched.append(path)
            return "read", "read_file_lines", {"path": path}

    cli = Path(sys.executable).with_name("wairu")
    provider = Writers()
    with fixture.serve(provider) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])

        def run(*args, expected=0):
            code, expired, out, err = fixture.invoke(cli, [*flags[:2], *args], env, origin, 45)
            assert not expired and not provider.failures, (err, provider.failures)
            assert code == expected, (out, err)
            return json.loads(out) if out else err.decode()

        left, right = tmp_path / "left", tmp_path / "right"
        a = run("worktree", "create", left, "--target", "main", "--owns", "left.txt")["assignment"]
        b = run("worktree", "create", right, "--target", "main", "--owns", "right.txt")["assignment"]
        cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

record = SwarmReceipts.record

async def stop(self, command, kind, body, **kwargs):
    await record(self, command, kind, body, **kwargs)
    if kind == 'batch.opened':
        os.killpg(os.getpid(), signal.SIGKILL)

SwarmReceipts.record = stop
main()
"""
        start = ("swarm", "run", "--task", "Replace the left file", "--task", "Replace the right file",
                 "--model", f"deepseek:{fixture.MODEL}", "--worktree", f"1={a}", "--worktree", f"2={b}",
                 "--require-edit", "1", "--require-edit", "2")
        code, expired, out, err = fixture.invoke(sys.executable, ["-B", "-c", cut, *flags[:2], *start], env, origin, 45)
        assert code == -signal.SIGKILL and not expired and not provider.requests, (out, err, provider.failures)
        [opened] = run("swarm", "list")
        left_file = left / "left.txt"
        left_file.write_text("changed by the owner\n")
        resume = ("swarm", "resume", opened["id"], "--generation", "1")
        assert "checkout changed after admission" in run(*resume, "--member", "1", expected=2)
        assert not provider.requests and run("swarm", "status", opened["id"])["generation"] == 1

        resumed = run(*resume, expected=1)
        [deferred] = resumed["deferred_worktrees"]
        assert deferred["ordinal"] == 1 and deferred["assignment"] == a
        assert "checkout changed after admission" in deferred["detail"]
        assert resumed["generation"] == 2
        first, second = resumed["members"]
        assert first["state"] == "queued" and second["state"] == "completed"
        assert first.get("generation", 1) == 1 and second["generation"] == 2
        assert dispatched == ["right.txt"] and (right / "right.txt").read_text() == "verified\n"
        assert left_file.read_text() == "changed by the owner\n"
        status = run("swarm", "status", opened["id"])
        assert status["deferred_worktrees"] == resumed["deferred_worktrees"]
        assert "checkouts changed after admission" in run(
            "swarm", "resume", opened["id"], "--generation", "2", expected=2,
        )
        assert run("swarm", "status", opened["id"])["generation"] == 2

        left_file.write_text("original\n")
        completed = run("swarm", "resume", opened["id"], "--generation", "2", "--member", "1")
        assert "deferred_worktrees" not in completed
        assert [row["state"] for row in completed["members"]] == ["completed", "completed"]
        assert dispatched == ["right.txt", "left.txt"] and left_file.read_text() == "verified\n"
    assert (origin / "left.txt").read_text() == (origin / "right.txt").read_text() == "original\n"


@pytest.mark.parametrize("locations", ["one-location", "multiple-locations", "msvc-locations"])
def test_draft_check_quotes_an_earlier_edit_in_the_same_writer_turn(tmp_path, locations):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.swarm_diagnostic_source import diagnostic_source_size

    origin = tmp_path / "origin"
    origin.mkdir()
    first_path = "engine sources/first.txt"
    (origin / first_path).parent.mkdir()
    for name in ("second.txt", "untouched.txt"):
        (origin / name).write_text("original\n")
    multiple = locations != "one-location"
    padding = "context " + "x" * 112
    suffix = f"{padding}\nother pending\n" if multiple else ""
    original_first = "original\n" + suffix
    verified_first = f"verified\n{padding}\nother verified\n" if multiple else "verified\n"
    (origin / first_path).write_text(original_first)
    partial_revision = byte_revision(("partial\n" + suffix).encode())
    old_lines = [(1, "partial"), (3, "other pending")] if multiple else [(1, "partial")]
    expected_source = [{"path": first_path, "revision": partial_revision, "line": line, "offset": line,
                        "lines": [f"{line}|{text}"]} for line, text in old_lines]
    allowance = diagnostic_source_size(expected_source) if multiple else 512
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    check_log = tmp_path / "checks.log"
    profile = tmp_path / "verifier.toml"

    def diagnostic(line, message):
        if locations == "msvc-locations":
            compiler_path = first_path.replace("/", "\\")
            return f"{compiler_path}({line},1) : error: {message}"
        return f"{first_path}:{line}: {message}"

    primary = diagnostic(1, "expected verified")
    failures = [primary, "untouched.txt:1: unrelated observation"]
    if multiple:
        failures.extend((diagnostic(1, "duplicate"), diagnostic(3, "expected other verified")))
    first_check = (
        "from pathlib import Path\n"
        f"with Path({str(check_log)!r}).open('a') as log: log.write('first\\n')\n"
        f"if Path({first_path!r}).read_text() != {verified_first!r}:\n"
        + "".join(f"    print({failure!r})\n" for failure in failures)
        + "    raise SystemExit(1)\n"
    )
    second_check = (
        "from pathlib import Path\n"
        f"with Path({str(check_log)!r}).open('a') as log: log.write('second\\n')\n"
        "assert Path('second.txt').read_text() == 'verified\\n'\n"
    )
    entries = ['version=1', 'writer_check="@all"']
    for name, check in (("first", first_check), ("second", second_check)):
        entries.extend(("[[checks]]", f'name="{name}"', "timeout_seconds=10", f"diagnostic_source_bytes={allowance}",
                        "diagnostic_context_lines=1",
                        f"argv={json.dumps([sys.executable, '-B', '-c', check])}"))
    profile.write_text("\n".join(entries) + "\n")

    def patch(call, path, old, new, revision):
        return call, "patch_file", {"path": path, "old_string": old, "new_string": new, "expected_revision": revision}

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            if repair := fixture.native_feedback(messages, "repair"):
                assert json.loads(repair[-1][1])["draft_check"]["state"] == "passed"
                return "Delivered both checked files. GOAL_COMPLETE"
            if second := fixture.native_feedback(messages, "second"):
                check = json.loads(second[-1][1])["draft_check"]
                assert [row["state"] for row in check["checks"]] == ["failed", "passed"]
                assert primary in check["stdout"]
                assert check.get("source_excerpts") == expected_source, "The later check lost the earlier edit's exact source"
                excerpts = check["source_excerpts"]
                replacements = ("verified", "other verified") if multiple else ("verified",)
                return "repair", "edit_file", {
                    "path": excerpts[0]["path"], "expected_revision": excerpts[0]["revision"],
                    "edits": [{"old": entry["lines"][0].split("|", 1)[1], "new": new}
                              for entry, new in zip(excerpts, replacements, strict=True)],
                }
            if first := fixture.native_feedback(messages, "first"):
                check = json.loads(first[-1][1])["draft_check"]
                assert check.get("source_excerpts") == expected_source, "The verifier lost one of its distinct source locations"
                return patch("second", "second.txt", "original", "verified", byte_revision(b"original\n"))
            return patch("first", first_path, "original", "partial", byte_revision(original_first.encode()))

    cli = Path(sys.executable).with_name("wairu")
    writer = Writer()
    checkout = tmp_path / "writer"
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["XDG_DATA_HOME"] = str(tmp_path / "data")
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])

        def run(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 70)
            assert not expired and code == 0 and not writer.failures, (error.decode(), output.decode(), writer.failures)
            return json.loads(output)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", first_path,
                         "--owns", "second.txt", "--require-verification", "--verifier-profile", str(profile))["assignment"]
        batch = run("swarm", "run", "--task", "Verify both file changes.", "--model", f"deepseek:{fixture.MODEL}",
                    "--worktree", f"1={assignment}", "--require-edit", "1")
        [member] = batch["members"]
        assert member["state"] == "completed"
        assert member["result"]["verified_draft"]["state"] == "passed"
        assert member["result"]["worktree_writes"] == 3
        assert len(writer.requests) == 4
        assert check_log.read_text().splitlines() == ["first", "second"] * 3
        assert (checkout / first_path).read_text() == verified_first
        assert (origin / first_path).read_text() == original_first
        assert (checkout / "second.txt").read_text() == "verified\n"
        assert (origin / "second.txt").read_text() == "original\n"


@pytest.mark.parametrize("restart", ["fresh-opening", "resume-opening", "resume-retirement"])
def test_swarm_follow_keeps_distant_lines_from_every_failed_profile_check(tmp_path, restart):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    source = [f"unchanged source {line}: " + "x" * 96 for line in range(1, 81)]
    offending = {5: ("wrong first value", "verified first value"), 73: ("wrong second value", "verified second value")}
    for line, (old, _) in offending.items():
        source[line - 1] = old
    original = "\n".join(source) + "\n"
    revision = byte_revision(original.encode())
    (origin / "source.txt").write_text(original)
    (origin / "progress.txt").write_text("original\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    profile = tmp_path / "checks.toml"
    entries = ['version=1', 'writer_check="@all"']
    for name, (line, (_, new)) in zip(("first", "second"), offending.items(), strict=True):
        check = ("from pathlib import Path\n"
                 f"if Path('source.txt').read_text().splitlines()[{line - 1}] != {new!r}:\n"
                 f"    print('source.txt:{line}: expected verified value')\n"
                 "    raise SystemExit(1)\n")
        entries.extend(("[[checks]]", f'name="{name}"', "timeout_seconds=10", "diagnostic_source_bytes=512",
                        f"argv={json.dumps([sys.executable, '-B', '-c', check])}"))
    profile.write_text("\n".join(entries) + "\n")

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.following = False
            self.failure = None

        def answer(self, body):
            messages = body["messages"]
            if not self.following:
                if draft := fixture.native_feedback(messages, "stage-progress"):
                    self.failure = json.loads(draft[-1][1])["draft_check"]
                    assert [row["state"] for row in self.failure["checks"]] == ["failed", "failed"]
                    assert self.failure["additional_diagnostics"][0]["name"] == "second"
                    assert "source_excerpts" not in self.failure and "source_excerpts" not in self.failure["additional_diagnostics"][0]
                    return "I recorded the two remaining validation failures."
                if fixture.native_feedback(messages, "read-source"):
                    return "stage-progress", "patch_file", {"path": "progress.txt", "old_string": "original",
                                                           "new_string": "staged", "expected_revision": byte_revision(b"original\n")}
                return "read-source", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 80, "max_chars": 20000}
            if repair := fixture.native_feedback(messages, "repair"):
                assert json.loads(repair[-1][1])["draft_check"]["state"] == "passed"
                archived = [quote for message in messages if isinstance(content := message["content"], str)
                            and "Handoff from settled conversation history" in content
                            for line in content.splitlines() if line.startswith("{")
                            and (quote := json.loads(line)).get("result_for") == "read-source"]
                assert len(archived) == 1
                [old_read] = archived
                assert old_read.get("source_revision_superseded") is True, "The repair reply still exposes stale archived source"
                assert "retained_numbered_ranges" not in old_read and "read_again" not in old_read
                return "Both repaired locations passed their checks. GOAL_COMPLETE"
            rendered = [message["content"] for message in messages if "Handoff from settled conversation history" in message["content"]]
            assert rendered, "The follow-up did not compact its inherited read"
            quotes = [json.loads(line) for line in rendered[0].splitlines() if line.startswith("{")]
            retained = [quote for quote in quotes if "retained_numbered_ranges" in quote]
            assert len(retained) == 1, "The opening lost source lines from a nonpassing profile check"
            [quote] = retained
            assert quote["read_again"]["expected_revision"] == revision
            assert quote["read_again"]["offset"] == 1
            assert quote["retained_numbered_ranges"] == [
                {"offset": line, "lines": [f"{line}|{old}"]} for line, (old, _) in offending.items()
            ]
            return "repair", "edit_file", {"path": "source.txt", "expected_revision": quote["read_again"]["expected_revision"],
                                          "edits": [{"old": window["lines"][0].split("|", 1)[1], "new": offending[window["offset"]][1]}
                                                    for window in quote["retained_numbered_ranges"]]}

    writer = Writer()
    cli = Path(sys.executable).with_name("wairu")
    with fixture.serve(writer) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["XDG_DATA_HOME"] = str(tmp_path / "data")
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        with Path(flags[1]).open("a") as config:
            config.write("\n[wairu.subagents]\nmax_iterations_per_child=1\n"
                         '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\n'
                         "continuation_threshold_tokens=256\nworktree_continuation_page_bytes=850\n")

        def run(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 75)
            assert not expired and code == 0 and not writer.failures, (error.decode(), output.decode(), writer.failures)
            return json.loads(output)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt", "--owns", "progress.txt",
                         "--require-verification", "--verifier-profile", str(profile))["assignment"]
        started = run("swarm", "run", "--task", "Read the source and stage the worktree.", "--model", f"deepseek:{fixture.MODEL}",
                      "--worktree", f"1={assignment}", "--require-edit", "1")
        [failed] = started["members"]
        assert failed["result"]["failed_draft"]["failure"]["run"] == writer.failure["run"]
        writer.following = True
        traces = tmp_path / "follow-traces"
        follow = ("swarm", "follow", failed["agent_id"], "Repair both failed checks.",
                  "--verification", writer.failure["run"], "--recheck", "--require-edit", "--trace-dir", str(traces))
        if restart != "fresh-opening":
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
mode = os.environ['WAIRU_TEST_SOURCE_RETIREMENT_CUT']
async def stop_after_opening(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if mode == 'resume-opening' and kind == 'context.pressure' and kwargs.get('outcome') == 'compacted':
        os._exit(74)
    if mode == 'resume-retirement' and kind == 'attempt.started' and kwargs.get('handoff_source_retirement'):
        os._exit(74)

RecordedWorkerTurn.add = stop_after_opening
main()
"""
            env["WAIRU_TEST_SOURCE_RETIREMENT_CUT"] = restart
            code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", cut, *flags[:2], *follow], env, origin, 75)
            assert not expired and code == 74 and len(writer.requests) == (4 if restart == "resume-retirement" else 3), (
                code, output.decode(), error.decode(), writer.failures,
            )
            with Path(flags[1]).open("a") as config:
                config.write("worktree_focus_all_diagnostics=false\nworktree_retire_stale_sources=false\n")
            [stopped] = [batch for batch in run("swarm", "list") if batch["id"] != started["batch_id"]]
            retry = ("--retry-unknown",) if restart == "resume-retirement" else ()
            followed = run("swarm", "resume", stopped["id"], "--generation", "1", "--member", "1", *retry)
        else:
            followed = run(*follow)
        [member] = followed["members"]
        assert member["state"] == "completed" and member["result"]["verified_draft"]["state"] == "passed"
        assert len(writer.requests) == 5
        changed = (checkout / "source.txt").read_text().splitlines()
        assert [changed[line - 1] for line in offending] == [new for _, new in offending.values()]
        assert (origin / "source.txt").read_text() == original
        if restart == "fresh-opening":
            [capture] = traces.glob("swarm-*.jsonl")
            timeline = run("swarm", "timeline", followed["batch_id"], "--capture", str(capture))["worker_events"]
            [retirement] = [row for row in timeline if row.get("handoff_source_retirement")]
            assert retirement["handoff_source_retirement"]["pages"] == 1
            [observed] = retirement["observed_in"]
            [route] = observed["routes"]
            assert route["prepared_handoff"]["status"] == "verified"
            assert route["prepared_handoff"]["source_ranges"] == []


@pytest.mark.parametrize("storage", ["native", "literal", "exact-retry", "deleted",
                                     "grep-native", "grep-literal", "grep-exact-retry",
                                     "blocked-current", "blocked-literal", "grep-blocked-retry",
                                     "blocked-restart", "blocked-restart-required", "blocked-restart-steered",
                                     "blocked-restart-refresh", "blocked-restart-background"])
def test_resumed_lite_writer_refreshes_delivered_worktree_reads(tmp_path, storage, monkeypatch):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    original = "sample ORIGINAL-DELIVERED-ROW\n"
    updated = "sample CURRENT-DELIVERED-ROW\n"
    latest = "LATEST-OPERATOR-ROW\n"
    sibling = "sample UNCHANGED-NEIGHBOUR\n"
    grep = storage.startswith("grep-")
    literal = storage.endswith("literal")
    guarded_replay = "blocked" in storage
    fresh_restart = storage.startswith("blocked-restart")
    refresh_restart = storage == "blocked-restart-refresh"
    background_restart = storage == "blocked-restart-background"
    require_path = storage == "blocked-restart-required" or refresh_restart
    steer_restart = storage == "blocked-restart-steered" or refresh_restart
    confirmed_instruction = "Keep the operator row in any edits."
    queued_instruction = "Keep the neighbouring file unchanged."
    current_read = storage == "blocked-current" or fresh_restart
    delivered = latest + "A verified worker edit\n"
    exact_retry = storage.endswith("exact-retry") or guarded_replay
    padding = "".join(f"Line {line:02d} has retained padding. " + "x" * 95 + "\n" for line in range(1, 31))
    tail = padding if literal else ""
    (origin / "source.txt").write_text(original + tail)
    (origin / "neighbour.txt").write_text(sibling)
    if grep:
        (origin / "tail.txt").write_text("sample match outside the first page\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    expected = byte_revision((updated + tail).encode())

    class Worker:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            messages = body["messages"]
            if step == 1:
                if grep:
                    return "source-pair", "grep", {"pattern": "sample", "include": "*.txt", "max_results": 2,
                                                    "view": "lines" if exact_retry else "grouped",
                                                    "after": 24 if literal else 0}
                return "source-pair", "read_file_ranges", {"ranges": [
                    {"path": "source.txt", "limit": 31 if tail else 1}, {"path": "neighbour.txt", "limit": 1},
                ]}
            if step == 2:
                if steer_restart:
                    assert confirmed_instruction in json.dumps(messages)
                previous = fixture.native_feedback(messages, "source-pair")[-1][1]
                assert original.strip() in previous
                if grep:
                    assert "next_search" in previous
                return "neighbour", "read_file_lines", {"path": "neighbour.txt", "limit": 1}
            if step == 3:
                if fresh_restart:
                    assert all(message["role"] != "tool" for message in messages)
                    assert original.strip() not in json.dumps(messages)
                    if steer_restart:
                        wire = json.dumps(messages)
                        assert wire.count(confirmed_instruction) == 1 and wire.count(queued_instruction) == 1
                        assert wire.index(confirmed_instruction) < wire.index(queued_instruction)
                    return "current-start", "read_file_lines", {"path": "source.txt", "limit": 1}
                if guarded_replay:
                    assert (checkout / "source.txt").read_text() != latest, (
                        "A Lite worker sent the request after a sampled read changed"
                    )
                assert sibling.strip() in fixture.native_feedback(messages, "neighbour")[-1][1]
                feedback = fixture.native_feedback(messages, "source-pair")
                if current_read:
                    assert original.strip() in feedback[-1][1]
                    return "fresh", "read_file_lines", {"path": "source.txt", "limit": 1}
                if literal:
                    assert not feedback
                    [quote] = [row for message in messages
                               if "Handoff from settled conversation history" in (message["content"] or "")
                               for line in message["content"].splitlines()
                               if line.startswith("{") and (row := json.loads(line)).get("result_for") == "source-pair"]
                else:
                    quote = {"text": feedback[-1][1]}
                if grep:
                    report = json.loads(quote["text"]) if "text" in quote else quote
                    if not report.get("rerun_search") or "next_search" in report or original.strip() in json.dumps(quote):
                        raise ValueError("Lite kept the obsolete grep page or continuation")
                    [changed] = report["superseded_files"]
                    if literal:
                        assert report["read_again"] == [{"path": str(checkout / "neighbour.txt"),
                                                          "expected_revision": byte_revision(sibling.encode())}]
                    else:
                        matches = report["matches"] if exact_retry else report["files"]
                        [unaffected] = matches
                        assert sibling.strip() in json.dumps(unaffected)
                elif "text" in quote:
                    [changed, unaffected] = json.loads(quote["text"])["results"]
                    assert sibling.strip() in json.dumps(unaffected)
                else:
                    assert "numbered_ranges" in quote, f"The retained read has no live projection: {quote}"
                    [changed] = [row for row in quote["numbered_ranges"] if row["range"] == 1]
                    [unaffected] = [row for row in quote["read_ranges_again"] if row["range"] == 2]
                    assert unaffected["read_again"]["path"] == str(checkout / "neighbour.txt")
                assert original.strip() not in json.dumps(changed)
                if storage == "deleted":
                    assert changed == {
                        "path": str(checkout / "source.txt"), "source_revision_superseded": True, "source_state": "missing",
                    }
                    return "Checked that source.txt was removed and the neighbour remains current. GOAL_COMPLETE"
                assert changed.get("read_current") == {
                    "path": str(checkout / "source.txt"), "expected_revision": expected,
                }
                return "fresh", "read_file_lines", {"path": "source.txt", "limit": 1}
            if fresh_restart:
                if step == 4:
                    page = json.loads(fixture.native_feedback(messages, "current-start")[-1][1])
                    assert page["lines"] == [f"1|{latest.strip()}"]
                    return "current-edit", "patch_file", {
                        "path": "source.txt", "old_string": latest.strip(), "new_string": delivered.strip(),
                        "expected_revision": page["revision"],
                    }
                assert step == 5 and fixture.native_feedback(messages, "current-edit")
                return "Preserved the operator row and wrote the verified edit. GOAL_COMPLETE"
            assert step == 4
            current = original if current_read else latest if exact_retry and not guarded_replay else updated
            assert current.strip() in fixture.native_feedback(messages, "fresh")[-1][1]
            return "Checked both current files. GOAL_COMPLETE"

    stop = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def add(self, kind, key, **body):
    await original(self, kind, key, **body)
    if globals().get('FIRST_OPERATOR') and (kind, body.get('step')) == ('tool.result', 0):
        worker = self.worker
        submit_message(worker.journal, worker.workspace, worker.parent, worker.batch,
                       worker.member, worker.generation, 'confirmed-before-restart', FIRST_OPERATOR)
    if (kind, body.get('step')) == CUT:
        os._exit(74)

RecordedWorkerTurn.add = add
main()
"""
    worker = Worker()
    cli = Path(sys.executable).with_name("wairu")
    with fixture.serve(worker) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = os.environ.get("PYTHONPATH", str(Path(wairu.__file__).resolve().parents[1]))
        with Path(flags[1]).open("a") as profile:
            profile.write("\n[wairu.plugins.files]\nbatch_reads=true\n")
            if literal:
                profile.write('\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\nrolling_threshold_bytes=1850\n'
                              'rolling_reopen_text_reads=true\nrolling_reopen_batch_reads=true\n')
            if storage == "native":
                profile.write("\n[wairu.swarm_compaction]\nworktree_live_max_paths=2\n")
            if exact_retry and not guarded_replay:
                profile.write("\n[wairu.swarm_compaction]\nworktree_verify_retry_source_revisions=false\n")

        def run(*args, status=0):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 75)
            assert (code, expired, worker.failures) == (status, False, []), (output, error, worker.failures)
            return json.loads(output)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "source.txt")["assignment"]
        launch = ("swarm", "run", "--task", "Inspect the assigned workspace.", "--model", f"deepseek:{fixture.MODEL}",
                  "--worktree", f"1={assignment}")
        if require_path:
            launch += ("--require-edit-path", "1=source.txt")
        opening_cut = f"FIRST_OPERATOR = {confirmed_instruction if steer_restart else None!r}\nCUT = ('tool.result', 1)\n"
        if background_restart:
            import asyncio
            from wairu.repl.swarm_launch import retry_operator_swarm
            from wairu.sessions.journal import default_journal
            from wairu.sessions.process_jobs import MAX_JOB_WAIT_SECONDS, PAGE_BYTES, ProcessJobs, wait_for_jobs
            from wairu.sessions.swarm_recovery_view import read_swarm_recovery
            from wairu.sessions.swarm_submissions import OperatorSubmission, read_submission

            for key, value in env.items():
                monkeypatch.setenv(key, value)
            monkeypatch.chdir(origin)
            journal = default_journal()
            jobs = ProcessJobs(journal, origin, "owner")
            manifest = tmp_path / "background.json"
            manifest.write_text(json.dumps({
                "description": "Inspect the assigned workspace.", "prompt_template": "{{item}}",
                "items": ["Inspect the assigned workspace."], "model": f"deepseek:{fixture.MODEL}",
                "member_worktrees": [assignment],
            }))
            nonce = uuid.uuid4().hex
            submission = OperatorSubmission.bind(str(origin), nonce, read_submission(manifest), None)
            job = jobs.start(
                [sys.executable, "-B", "-c", opening_cut + stop, *flags[:2], "swarm", "run",
                 "--manifest", str(manifest), "--request-id", nonce, "--expected-submission", submission.sha256],
                swarm_review={"batch": submission.batch, "sha256": submission.sha256},
            )["job_id"]

            def wait(job_id):
                for _ in range(8):
                    done = asyncio.run(wait_for_jobs(jobs, [job_id], MAX_JOB_WAIT_SECONDS))
                    if not done["timed_out"]:
                        break
                return (done["jobs"][0]["returncode"], done["timed_out"],
                        jobs.read(job_id, "stdout", 0, PAGE_BYTES)[1], jobs.read(job_id, "stderr", 0, PAGE_BYTES)[1])

            def background_retry(command):
                previous = {row["id"] for row in jobs.list()}
                assert command.startswith("/swarm retry ")
                notice = retry_operator_swarm(command.split(maxsplit=2)[2], owner="owner", config_path=Path(flags[1]))
                [current] = [row["id"] for row in jobs.list() if row["id"] not in previous]
                assert current in notice
                return wait(current)

            code, expired, output, error = wait(job)
        else:
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", opening_cut + stop, *flags[:2], *launch], env, origin, 75,
            )
        assert (code, expired, len(worker.requests)) == (74, False, 2), (output, error, worker.failures)
        if storage == "deleted":
            (checkout / "source.txt").unlink()
        elif not current_read:
            (checkout / "source.txt").write_text(updated + tail)
        if grep:
            with Path(flags[1]).open("a") as profile:
                if not literal and (not exact_retry or guarded_replay):
                    profile.write("\n[wairu.swarm_compaction]\n")
                profile.write("worktree_live_grep=false\n")
        [batch] = run("swarm", "list")
        args = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown")
        if exact_retry:
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", "CUT = ('attempt.started', 2)\n" + stop, *flags[:2], *args], env, origin, 75,
            )
            assert (code, expired, len(worker.requests)) == (74, False, 2), (output, error, worker.failures)
            if steer_restart:
                roster = run("swarm", "status", batch["id"])
                run("swarm", "steer", batch["id"], queued_instruction, "--member", "1", "--generation", "2",
                    "--parent", roster["session_id"], "--message-id", "queued-before-restart")
            (checkout / "source.txt").write_text(latest)
            args = ("swarm", "resume", batch["id"], "--generation", "2", "--member", "1", "--retry-unknown")
            if guarded_replay:
                blocked = run(*args, status=1)
                assert blocked["members"][0]["result"]["recovery_state"] == "worker_retry_source_changed"
                report = run("swarm", "recovery", batch["id"])
                [recovery] = report["workers"]
                assert "source.txt" in recovery["reason"] and recovery["action"] == "resume" and not recovery["retry_unknown"]
                assert len(worker.requests) == 2 and (checkout / "source.txt").read_text() == latest
                if fresh_restart:
                    [choice] = [c for c in report["choices"] if c["action"] == "restart_from_current"]
                    assert choice["checkout"]["content_sha256"] in choice["command"]
                    if background_restart:
                        old_choice, = [c for c in read_swarm_recovery(journal, str(origin), batch["id"],
                                                                    conversation="owner")["choices"]
                                       if c["action"] == "restart_from_current"]
                        owner_edit = "Another owner edit after the background restart was reviewed\n"
                        (checkout / "source.txt").write_text(latest + owner_edit)
                        code, expired, output, error = background_retry(old_choice["command"])
                        assert (code, expired, len(worker.requests)) == (2, False, 2), (output, error)
                        assert b"checkout changed since review" in error.lower()
                        refreshed = read_swarm_recovery(journal, str(origin), batch["id"], conversation="owner")
                        [choice] = [c for c in refreshed["choices"] if c["action"] == "restart_from_current"]
                        assert choice["checkout"] != old_choice["checkout"]
                        assert refreshed["through_seq"] == report["through_seq"]
                        code, expired, output, error = background_retry(choice["command"])
                        assert (code, expired, len(worker.requests), worker.failures) == (0, False, 5, []), (output, error)
                        [saved] = json.loads(output)["members"]
                        assert saved["state"] == "completed" and saved["restart_checkpoint"] == choice["checkout"]
                        assert saved["id"] == blocked["members"][0]["id"]
                        assert (checkout / "source.txt").read_text() == delivered + owner_edit
                        assert (origin / "source.txt").read_text() == original
                        return
                    if steer_restart:
                        assert choice["carried_operator_instructions"] == choice["queued_operator_instructions"] == 1
                    restart = choice["command"].split()[1:]
                    if require_path or steer_restart:
                        cut_restart = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

original = SwarmReceipts.record
async def record(self, command, kind, body, **kwargs):
    result = await original(self, command, kind, body, **kwargs)
    if kind == 'batch.resumed' and body.get('worktree_restart'):
        os._exit(74)
    return result

SwarmReceipts.record = record
main()
"""
                        code, expired, output, error = fixture.invoke(
                            sys.executable, ["-B", "-c", cut_restart, *flags[:2], *restart], env, origin, 75,
                        )
                        assert (code, expired, len(worker.requests)) == (74, False, 2), (output, error)
                        stale, expired, output, error = fixture.invoke(cli, [*flags[:2], *restart], env, origin, 75)
                        assert stale == 2 and not expired and len(worker.requests) == 2, (output, error)
                        assert b"generation" in error.lower()
                        restart = ("swarm", "resume", batch["id"], "--generation", "4", "--member", "1")
                    if require_path and not refresh_restart:
                        (checkout / "source.txt").write_text(latest + "Change after restart admission\n")
                        refused, expired, output, error = fixture.invoke(cli, [*flags[:2], *restart], env, origin, 75)
                        assert refused != 0 and not expired and len(worker.requests) == 2, (output, error)
                        assert b"checkout changed" in error.lower()
                        (checkout / "source.txt").write_text(latest)
                    if steer_restart and not refresh_restart:
                        journal = Path(env["XDG_DATA_HOME"]) / "wairu/journal/sessions.sqlite3"
                        update = "UPDATE swarm_messages SET text=? WHERE batch=? AND message_id='confirmed-before-restart'"
                        with sqlite3.connect(journal) as db:
                            db.execute(update, ("The saved correction changed.", batch["id"]))
                        try:
                            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *restart], env, origin, 75)
                            assert code == 2 and not expired and len(worker.requests) == 2, (output, error)
                            assert b"operator instructions changed" in error.lower()
                        finally:
                            with sqlite3.connect(journal) as db:
                                db.execute(update, (confirmed_instruction, batch["id"]))
                    additional_edits = ""
                    if refresh_restart:
                        before_edit = "Change after restart admission\n"
                        reviewed_edit = "Change after reviewing the replacement checkout\n"
                        during_start = "Change before the writer opened a turn\n"
                        additional_edits = before_edit + reviewed_edit + during_start
                        (checkout / "source.txt").write_text(latest + before_edit)
                        refused, expired, output, error = fixture.invoke(cli, [*flags[:2], *restart], env, origin, 75)
                        assert refused == 2 and not expired and len(worker.requests) == 2, (output, error)
                        assert b"checkout changed" in error.lower()

                        def refresh_command(previous_origin):
                            offered = run("swarm", "recovery", batch["id"])
                            [choice] = [c for c in offered["choices"] if c["action"] == "refresh_restart_checkout"]
                            assert choice["superseded_origin"] == previous_origin and not choice["retry_unknown"]
                            assert choice["checkout"]["content_sha256"] in choice["command"]
                            return choice["command"].split()[1:]

                        stale_review = refresh_command(4)
                        (checkout / "source.txt").write_text(latest + before_edit + reviewed_edit)
                        code, expired, output, error = fixture.invoke(cli, [*flags[:2], *stale_review], env, origin, 75)
                        assert (code, expired, len(worker.requests)) == (2, False, 2), (output, error)
                        assert b"checkout changed since review" in error.lower()
                        fresh_review = refresh_command(4)
                        assert fresh_review[:-1] == stale_review[:-1] and fresh_review[-1] != stale_review[-1]
                        drift = """
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorker

original = RecordedWorker.check_worktree_input
def check(self):
    if self.origin == 5:
        with (self.checkout.root / 'source.txt').open('a') as file:
            file.write(LATE_EDIT)
    original(self)

RecordedWorker.check_worktree_input = check
main()
"""
                        code, expired, output, error = fixture.invoke(
                            sys.executable, ["-B", "-c", f"LATE_EDIT = {during_start!r}\n" + drift, *flags[:2],
                                             *fresh_review], env, origin, 75,
                        )
                        assert (code, expired, len(worker.requests)) == (1, False, 2), (output, error, worker.failures)
                        [stopped] = json.loads(output)["members"]
                        assert stopped["result"]["recovery_state"] == "worker_restart_checkout_changed"
                        restart = refresh_command(5)
                        after_opening = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.open
async def open_turn(self, *args, **kwargs):
    await original(self, *args, **kwargs)
    os._exit(74)

RecordedWorkerTurn.open = open_turn
main()
"""
                        code, expired, output, error = fixture.invoke(
                            sys.executable, ["-B", "-c", after_opening, *flags[:2], *restart], env, origin, 75,
                        )
                        assert (code, expired, len(worker.requests)) == (74, False, 2), (output, error)
                        pinned = latest + additional_edits
                        (checkout / "source.txt").write_text(pinned + "Another edit after the worker turn opened\n")
                        inspected = run("swarm", "recovery", batch["id"])
                        assert all(choice["action"] != "refresh_restart_checkout" for choice in inspected["choices"])
                        restart = ("swarm", "resume", batch["id"], "--generation", "6", "--member", "1")
                        code, expired, output, error = fixture.invoke(
                            cli, [*flags[:2], *restart, "--restart", "--at", str(inspected["through_seq"])], env, origin, 75,
                        )
                        assert (code, expired, len(worker.requests)) == (2, False, 2), (output, error)
                        assert b"before the restarted writer" in error.lower()
                        (checkout / "source.txt").write_text(pinned)
                    result = run(*restart)
                    [member] = result["members"]
                    assert member["state"] == "completed" and member["result"]["worktree_writes"] == 1
                    if require_path:
                        assert member["result"]["required_edits"]["missing"] == []
                    [saved] = run("swarm", "status", batch["id"])["members"]
                    assert saved["id"] == blocked["members"][0]["id"]
                    assert saved["stream_origin"] == (6 if refresh_restart else 4)
                    assert any((entry.get("result") or {}).get("recovery_state") == "worker_retry_source_changed"
                               for entry in saved["history"])
                    timeline = run("swarm", "timeline", batch["id"])
                    projections = [event["worktree_restart"] for event in timeline["batch_events"]
                                   if "worktree_restart" in event]
                    if refresh_restart:
                        assert [entry["origin"] for entry in projections] == [4, 5, 6]
                        for previous, replacement in zip(projections, projections[1:]):
                            assert replacement["supersedes_checkpoint"] == previous["checkpoint"]
                            assert replacement["operator_inputs"] == previous["operator_inputs"]
                            assert replacement["previous_origin"] == previous["origin"]
                        assert {event["origin"] for event in timeline["worker_events"]} == {1, 6}
                    projection = projections[0]
                    if steer_restart:
                        [carried] = projection.pop("operator_inputs")
                        assert carried["generation"] == carried["sequence"] == 1
                        assert carried == saved["restart_operator_inputs"][0]
                        assert [(message["message_id"], message["state"]) for message in saved["messages"]] == [
                            ("confirmed-before-restart", "delivered"), ("queued-before-restart", "delivered"),
                        ]
                        assert confirmed_instruction not in json.dumps(timeline)
                    assert projection == {"member": 1, "previous_origin": 1, "origin": 4,
                                          "checkpoint": (projections[1]["supersedes_checkpoint"] if refresh_restart
                                                         else saved["restart_checkpoint"])}
                    assert len(worker.requests) == 5 and (checkout / "source.txt").read_text() == delivered + additional_edits
                    assert (origin / "source.txt").read_text() == original
                    return
                (checkout / "source.txt").write_text((original if current_read else updated) + tail)
                args = ("swarm", "resume", batch["id"], "--generation", "3", "--member", "1")
        result = run(*args)
        assert result["members"][0]["state"] == "completed"
        assert len(worker.requests) == (3 if storage == "deleted" else 4)
        timeline = run("swarm", "timeline", batch["id"])["worker_events"]
        if guarded_replay:
            samples = [event["worktree_retry_sources"] for event in timeline
                       if event.get("step") == 2 and "worktree_retry_sources" in event]
            assert [row["rechecked"] for row in samples] == [False, True]
            assert samples[0]["files"] == samples[1]["files"] > 0
        retired = [event for event in timeline if event.get("step") == 2 and event.get("live_source_retirement")]
        assert len(retired) == (0 if current_read else 1 + int(exact_retry))
        assert all(event["live_source_retirement"]["sources"] == 1 for event in retired)
        if literal:
            assert all(projection["live_handoff_source_retirement"]["read_results"] ==
                       projection["live_source_retirement"]["read_results"] for projection in retired)
    assert (origin / "source.txt").read_text() == original + tail


@pytest.mark.parametrize("case", ["native", "literal", "twice", "recovered", "changed-ancestor",
                                  "queued-native", "queued-literal"])
def test_followed_writer_refreshes_source_in_copied_history(tmp_path, monkeypatch, case):
    from benchmarks import replacement
    from wairu.plugins.text_edits import byte_revision

    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    original, first, second, third = ("STALE-ORIGINAL-VALUE", "FIRST-EDIT-VALUE", "SECOND-EDIT-VALUE", "THIRD-EDIT-VALUE")
    (origin / "owned.txt").write_text(original + "\n")
    (origin / "neighbor.txt").write_text("retain the neighboring constraint\n" + "A long stable reference line.\n" * 360)
    replacement.git(origin, "init", "-qb", "main")
    replacement.git(origin, "add", ".")
    replacement.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    literal = case in ("literal", "recovered", "queued-literal")
    stage = 0

    def native_result(messages, call):
        result = replacement.native_feedback(messages, call)
        return json.loads(result[-1][1]) if result else None

    def quoted_result(messages, call):
        return next(json.loads(line) for message in messages if isinstance(message["content"], str)
                    for line in message["content"].splitlines() if line.startswith('{"source":')
                    and json.loads(line).get("result_for") == call)

    class Peer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            existing = (original, first, second)[stage]
            updated = (first, second, third)[stage]
            read, edit = f"read-{stage}", f"edit-{stage}"
            cursor = {"path": str(checkout / "owned.txt"), "expected_revision": byte_revision((existing + "\n").encode())}
            if feedback := native_result(messages, edit):
                assert feedback["revision"] == byte_revision((updated + "\n").encode())
                return "Delivered the worktree edit. GOAL_COMPLETE"
            if page := native_result(messages, read):
                assert page["lines"] == [f"1|{existing}"] and page["revision"] == cursor["expected_revision"]
                return edit, "patch_file", {"path": "owned.txt", "old_string": existing, "new_string": updated,
                                           "expected_revision": page["revision"]}
            if stage:
                assert "retain the neighboring constraint" in json.dumps(messages)
                for earlier in range(stage):
                    call = f"read-{earlier}"
                    observation = quoted_result(messages, call) if literal else native_result(messages, call)
                    assert observation and observation.get("source_revision_superseded") is True
                    assert observation["read_current"] == cursor
                    assert (original, first)[earlier] not in json.dumps(observation)
                return read, "read_file_lines", cursor
            return [(read, "read_file_lines", {"path": "owned.txt", "limit": 1}),
                    ("neighbor", "read_file_lines", {"path": "neighbor.txt"})]

    peer = Peer()
    with replacement.serve(peer) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write('\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\n'
                         f'continuation_threshold_tokens={1400 if literal else "false"}\n')
        cli = Path(sys.executable).with_name("wairu")

        def run(*args):
            code, expired, output, error = replacement.invoke(cli, [*flags[:2], *args], env, origin, 45)
            assert (code, expired, peer.failures) == (0, False, []), (output, error, peer.failures)
            return json.loads(output)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "owned.txt")["assignment"]
        batch = run("swarm", "run", "--task", "Read and edit the assigned file.", "--model",
                    f"deepseek:{replacement.MODEL}", "--worktree", f"1={assignment}")
        [member] = batch["members"]
        agent = member["agent_id"]
        assert member["state"] == "completed"
        original_store = tmp_path / "sessions" / f'{member["result"]["session_id"]}.json'
        stages = 3 if case == "twice" else 2
        for stage in range(1, stages):
            follow = ["swarm", "follow", agent, f"Use current evidence and complete follow-up {stage}."]
            if case == "recovered":
                cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def stop_at_pin(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if kind == "attempt.started" and body.get("prior_live_source_retirement"):
        os._exit(74)

RecordedWorkerTurn.add = stop_at_pin
main()
"""
                code, expired, output, error = replacement.invoke(
                    sys.executable, ["-B", "-c", cut, *flags[:2], *follow], env, origin, 45,
                )
                assert (code, expired, len(peer.requests)) == (74, False, 3), (output, error, peer.failures)
                [open_batch] = [item for item in run("swarm", "list") if item["id"] != batch["batch_id"]]
                result = run("swarm", "resume", open_batch["id"], "--member", "1", "--generation", "1", "--retry-unknown")
            elif case.startswith("queued-"):
                from wairu.sessions.journal import JournalWriter, SessionJournal
                from wairu.sessions.swarm_scheduling import RouteScheduler

                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                scheduler = RouteScheduler(journal, str(origin))
                scheduler.set_route_limit("deepseek", replacement.MODEL, 1)
                holder = JournalWriter(journal, str(origin), "follow-source-fixture", "swarm")
                token = "follow-source-slot"
                file = checkout / "owned.txt"
                edited = "FOLLOW-UP OWNER EDIT\n"
                with holder.claim(), ThreadPoolExecutor(max_workers=1) as executor:
                    scheduler.start_generation(holder.id, 1)
                    ticket = scheduler.bind(holder.id, 1, 1, time.time() + 50)
                    assert scheduler.poll(token, ticket, "deepseek", replacement.MODEL) == 0
                    pending = executor.submit(replacement.invoke, cli, [*flags[:2], *follow], env, origin, 45)
                    try:
                        deadline = time.monotonic() + 25
                        with journal.transaction() as db:
                            while not db.execute("SELECT 1 FROM swarm_slots WHERE batch!=? AND state='queued'",
                                                 (holder.id,)).fetchone():
                                assert not pending.done() and time.monotonic() < deadline
                                time.sleep(.025)
                        file.write_text(edited)
                    finally:
                        scheduler.finish(token, "completed")
                    code, expired, output, error = pending.result(timeout=50)
                assert len(peer.requests) == 3, "A queued follow-up sent the stale prior source projection"
                assert (code, expired, peer.failures) == (0, False, []), (output, error, peer.failures)
                blocked = json.loads(output)
                [member] = blocked["members"]
                assert member["result"]["recovery_state"] == "worker_retry_source_changed"
                assert file.read_text() == edited
                resume = ("swarm", "resume", blocked["batch_id"], "--member", "1", "--generation")
                code, expired, output, error = replacement.invoke(cli, [*flags[:2], *resume, "1"], env, origin, 45)
                assert (code, expired, output) == (2, False, b"") and b"checkout changed" in error, error
                assert len(peer.requests) == 3 and not peer.failures
                report = run("swarm", "recovery", blocked["batch_id"])
                assert "owned.txt" in report["workers"][0]["reason"]
                assert not report["workers"][0]["retry_unknown"]
                if case == "queued-native":
                    from importlib.util import find_spec

                    monkeypatch.syspath_prepend(str(Path(replacement.__file__).parent))
                    from replacement_interactive import Peer as TerminalPeer

                    terminal_env = {**env, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1"}
                    for launcher in (cli, cli.with_name("wairu-next")):
                        next_ui = launcher.name == "wairu-next"
                        if next_ui and (find_spec("avui") is None or not launcher.exists()):
                            continue
                        command = [str(launcher), *flags[:2], "run", "--session", report["session_id"]]
                        with TerminalPeer(command, terminal_env, origin, 30, tmp_path / f"{launcher.name}.log",
                                          screen=next_ui, dimensions=(24, 80)) as terminal:
                            if next_ui:
                                terminal.visible("Enter sends")
                            else:
                                terminal.terminal(b"wairu [")
                            terminal.send(f'/swarm recovery {blocked["batch_id"]}\r'.encode())
                            if next_ui:
                                terminal.visible("Swarm recovery", "owned.txt")
                            else:
                                terminal.terminal(b"Swarm recovery")
                                terminal.terminal(b"owned.txt")
                            terminal.send(b"/quit\r")
                            assert terminal.process.wait(timeout=15) == 0
                    assert run("swarm", "recovery", blocked["batch_id"]) == report
                    assert len(peer.requests) == 3
                file.write_text(first + "\n")
                result = run(*resume, str(report["generation"]))
                followed_turn, source_turn = journal.streams(str(origin), "swarm-turn")
                rows = list(journal.replay(str(origin), "swarm-turn", followed_turn["id"]))
                samples = [row["body"]["worktree_retry_sources"] for row in rows
                           if row["kind"] == "attempt.started" and row["body"]["step"] == 0]
                assert len(samples) == 2 and samples[0] == samples[1]
                assert samples[0]["owned.txt"]["source_turn_id"] == source_turn["id"]
                assert samples[0]["owned.txt"]["source_revision"] == byte_revision((original + "\n").encode())
                assert samples[0]["owned.txt"]["revision"] == byte_revision((first + "\n").encode())
            else:
                result = run(*follow)
            [member] = result["members"]
            assert member["state"] == "completed" and member["agent_id"] == agent
            timeline = run("swarm", "timeline", result["batch_id"])["worker_events"]
            attempts = [item for item in timeline if item.get("step") == 0 and item["kind"] == "attempt.started"]
            assert len(attempts) == (2 if case == "recovered" or case.startswith("queued-") else 1)
            retired = attempts[0]["prior_live_source_retirement"]
            assert len(retired) == stage and all(len(row["read_results"]) == 1 for row in retired)
            assert all(attempt["prior_live_source_retirement"] == retired for attempt in attempts)
        if case == "changed-ancestor":
            assert len(peer.requests) == 6
            saved = original_store.read_text()
            modified = saved.replace("1|STALE-ORIGINAL-VALUE", "1|UNVERIFIED-COPIED-SOURCE")
            assert modified != saved
            original_store.write_text(modified)
            result = run("swarm", "follow", agent, "Use current evidence from the two earlier batches.")
            [member] = result["members"]
            assert member["state"] == "failed"
            assert member["result"]["recovery_state"] == "worker_input_changed"
            assert len(peer.requests) == 6 and (checkout / "owned.txt").read_text() == second + "\n"
            original_store.write_text(saved)
    assert len(peer.requests) == stages * 3
    assert (origin / "owned.txt").read_text() == original + "\n"
    assert (checkout / "owned.txt").read_text() == (third if case == "twice" else second) + "\n"


@pytest.mark.parametrize("selection", ["explicit", "profile-default", "masked", "multi-failure", "multi-source"])
def test_worktree_writer_rechecks_the_whole_pinned_profile_after_draft_recovery(tmp_path, selection):
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.handoff_summary import json_line
    from wairu.sessions.session_redaction import redact_receipt_payload

    origin = tmp_path / "origin"
    origin.mkdir()
    with_source = selection == "multi-source"
    context_line = "validation context for the second check"
    suffix = f"\n{context_line}\n" if with_source else "\n"
    final_text = "verified" + suffix
    (origin / "source.txt").write_text("original" + suffix)
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    profile = tmp_path / "verifier.toml"
    check_log = tmp_path / "checks.log"
    profile_default = selection != "explicit"
    masked = selection == "masked"
    multiple = selection in {"multi-failure", "multi-source"}
    failure_state = "inconsistent" if masked else "failed"
    checks = {
        "smoke": "Path('test-cache').write_text('a local build artifact')",
        "acceptance": (
            "assert not Path('test-cache').exists(), 'different snapshot required'\n"
            + ("if Path('source.txt').read_text() != 'verified\\n':\n"
               "    print('expected verified', file=__import__('sys').stderr)\n"
               "    print('============== 1 failed in 0.02s ==============')\n"
               if masked else f"assert Path('source.txt').read_text() == {final_text!r}, 'expected verified'")
        ),
    }
    if multiple:
        checks = {
            name: (
                f"if Path('source.txt').read_text() != {final_text!r}:\n"
                + (f"    print('source.txt:{line}: {name} failure', file=__import__('sys').stderr)\n" if with_source else "")
                + f"    print({name + ' start'!r} + 'é' * 384 + {name + ' end'!r}, file=__import__('sys').stderr)\n"
                "    raise SystemExit(3)\n"
                + body
            )
            for line, (name, body) in enumerate(checks.items(), start=1)
        }
    entries = ["version=1"]
    if profile_default:
        entries.extend(('writer_check="@all"', "writer_check_base=true"))
    for name, body in checks.items():
        script = (
            "from pathlib import Path\n"
            f"with Path({str(check_log)!r}).open('a') as log: log.write({name + chr(10)!r})\n"
            + body
        )
        entries.extend(("[[checks]]", f'name="{name}"', "timeout_seconds=10"))
        if multiple:
            entries.append("diagnostic_bytes=256")
        if with_source:
            entries.append("diagnostic_source_bytes=370")
        entries.append(f"argv={json.dumps([sys.executable, '-B', '-c', script])}")
    profile.write_text("\n".join(entries) + "\n")

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.after_recovery = False

        def answer(self, body):
            messages = body["messages"]
            expected = ["passed", "passed"]
            if not self.after_recovery:
                expected = ["failed", "failed"] if multiple else ["passed", failure_state]
            if edit := fixture.native_feedback(messages, "edit"):
                evidence = json.loads(edit[-1][1])["draft_check"]
                assert evidence["check"] == "@all"
                assert [row["state"] for row in evidence["checks"]] == expected
                if not self.after_recovery:
                    if multiple:
                        [second] = evidence["additional_diagnostics"]
                        assert second["name"] == "acceptance"
                        assert evidence["stderr_truncated"] is True and second["stderr_truncated"] is True
                        assert len(evidence["stderr"].encode()) + len(second["stderr"].encode()) <= 256
                        assert "smoke end" in evidence["stderr"] and "acceptance end" in second["stderr"]
                        if with_source:
                            [primary_source] = evidence["source_excerpts"]
                            assert "source_excerpts" in second, "The acceptance check lost its verified source excerpt"
                            [secondary_source] = second["source_excerpts"]
                            excerpts = [primary_source, secondary_source]
                            assert [row["line"] for row in excerpts] == [1, 2]
                            assert all(row["path"] == "source.txt" and
                                       row["revision"] == byte_revision(("partial" + suffix).encode()) for row in excerpts)
                            assert "1|partial" in primary_source["lines"]
                            assert f"2|{context_line}" in secondary_source["lines"]
                            assert len(json_line({"source_excerpts": excerpts}).encode()) <= 370
                        else:
                            assert "smoke start" in evidence["stderr"] and "acceptance start" in second["stderr"]
                    else:
                        assert "expected verified" in evidence["stderr"]
                    if masked:
                        assert evidence["test_summary_conflicts"] == evidence["checks"][1]["test_summary_conflicts"] == ["pytest"]
                return "Delivered the assignment. GOAL_COMPLETE"
            if read := fixture.native_feedback(messages, "read"):
                copied = json.loads(read[-1][1])
                return "edit", "patch_file", {
                    "path": "source.txt", "old_string": "partial" if self.after_recovery else "original",
                    "new_string": "verified" if self.after_recovery else "partial",
                    "expected_revision": copied["revision"],
                }
            if multiple:
                assert "smoke end" in messages[-1]["content"] and "acceptance end" in messages[-1]["content"]
                if with_source and self.after_recovery:
                    assert '"name": "acceptance", "source_excerpts":' in messages[-1]["content"]
            else:
                assert "expected verified" in messages[-1]["content"]
            return "read", "read_file_lines", {"path": "source.txt"}

    cli = Path(sys.executable).with_name("wairu")
    script = Writer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["XDG_DATA_HOME"] = str(tmp_path / "data")
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        with Path(flags[1]).open("a") as config:
            config.write("\n[wairu.subagents]\nmax_iterations_per_child=1\n")

        def run(*args):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, origin, 70)
            assert not expired and code == 0 and not script.failures, (error.decode(), output.decode(), script.failures)
            return json.loads(output)

        assignment = run("worktree", "create", str(tmp_path / "writer"), "--target", "main",
                         "--owns", "source.txt", "--require-verification",
                         "--verifier-profile", str(profile))["assignment"]
        if profile_default:
            profile.write_text(profile.read_text().replace('writer_check="@all"', 'writer_check="smoke"'))

        def launch(assignment):
            check_args = () if profile_default else ("--draft-check", "1=@all", "--check-base")
            return run("swarm", "run", "--task", "Write the verified text.", "--model", f"deepseek:{fixture.MODEL}",
                       "--worktree", f"1={assignment}", "--require-edit", "1", *check_args)

        first = launch(assignment)
        [member] = first["members"]
        assert member["state"] == "failed"
        assert "verified_draft" not in member["result"]
        recovery = run("swarm", "recover-draft", first["batch_id"], "1", "--output",
                       "--worktree", str(tmp_path / "recovered"))
        assert recovery["worktree"]["draft_check"] == "@all"
        assert recovery["check"]["state"] == failure_state
        if multiple:
            [second] = recovery["diagnostics"]["additional_diagnostics"]
            assert second["name"] == "acceptance" and "acceptance end" in second["stderr"]
            receipt = run("swarm", "receipt", first["batch_id"], recovery["turn_id"],
                          str(recovery["edit_receipt"]), "--json", "--output")
            saved = json.loads(receipt["output"]["text"])["draft_check"]
            assert saved["additional_diagnostics"] == [redact_receipt_payload(second)] and "smoke end" in saved["stderr"]
            if with_source:
                assert second["source_excerpts"][0]["line"] == 2
                timeline = run("swarm", "timeline", first["batch_id"], "--member", "1")
                [item] = [row for row in timeline["worker_events"]
                          if row.get("draft_check", {}).get("run") == recovery["check"]["run"]]
                assert item["draft_check_source_excerpts"] == 2
        script.after_recovery = True
        repaired = launch(recovery["worktree"]["assignment"])
        [member] = repaired["members"]
        assert member["state"] == "completed"
        assert member["result"]["verified_draft"]["checks"] == [
            {"name": "smoke", "state": "passed", "exit_code": 0},
            {"name": "acceptance", "state": "passed", "exit_code": 0},
        ]
        assert check_log.read_text().splitlines() == ["smoke", "acceptance"] * 3
        assert not (tmp_path / "recovered" / "test-cache").exists()
