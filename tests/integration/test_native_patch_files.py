"""Review two file edits with one real AVUI approval and native model feedback."""

import errno
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Lock

import pytest


def test_avui_rejects_a_partial_edit_then_recovers_the_corrected_approval(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    root = tmp_path / "checkout"
    root.mkdir()
    target = root / "target.txt"
    original = b"name=old\r\nx=one\r\nx=two\r\n"
    expected = b"name=new\r\nx=fixed\r\nx=two\r\n"
    target.write_bytes(original)
    target.chmod(0o640)
    arguments = {"path": target.name, "expected_revision": byte_revision(original)}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "All-or-nothing edit"
            current = self.step
            self.step += 1
            if current == 0:
                edit = next(item["function"] for item in request["tools"] if item["function"]["name"] == "edit_file")
                atomic = edit["parameters"]["properties"]["atomic"]
                assert atomic["default"] is True and atomic["enum"] == [True]
                return "invalid-batch", "edit_file", {**arguments, "edits": [
                    {"old": "name=old", "new": "name=new"}, {"old": "x=", "new": "other="},
                ]}
            if current == 1:
                _, feedback = fixture.native_feedback(messages, "invalid-batch")
                assert "No edits were applied" in feedback[1] and "not unique" in feedback[1]
                assert target.read_bytes() == original
                locations = json.loads(feedback[1].splitlines()[-1])
                assert [(item["edit"], item["line"]) for item in locations] == [(1, 2), (1, 3)]
                read = locations[0]["next_read"]
                assert read["expected_revision"] == byte_revision(original)
                return "anchor-read", "read_file_lines", read
            if current == 2:
                _, feedback = fixture.native_feedback(messages, "anchor-read")
                observed = json.loads(feedback[1])
                assert observed["lines"] == ["2|x=one", "3|x=two"]
                assert observed["revision"] == byte_revision(original)
                return "corrected-batch", "edit_file", {**arguments, "edits": [
                    {"old": "name=old", "new": "name=middle"},
                    {"old": "name=middle", "new": "name=new"},
                    {"old": "x=one", "new": "x=fixed"},
                ]}
            assert current == 3
            _, feedback = fixture.native_feedback(messages, "corrected-batch")
            result = json.loads(feedback[1])
            assert result["applied"] == 3 and result["failed"] == 0
            assert result["revision"] == byte_revision(expected)
            return "The full edit was applied."

    script = Script()
    entry = Path(sys.executable).with_name("wairu-next")
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(entry), *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--record-turns"]
        launch = [*command, "--session", "atomic-edit", "--model", f"deepseek:{fixture.MODEL}"]
        with Peer(launch, env, root, 45, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Apply the two requested changes as one batch.\r")
            peer.terminal(b"/allow 1")
            [stream] = journal.streams(str(root), "coding")
            turn = CodingReceipts(journal, str(root), stream["id"], parent="atomic-edit")
            turn.load()
            bad = turn.results[turn.call_key(0, "invalid-batch")]
            assert bad["executed"] is False and bad["result"]["error_code"] == "invalid_args"
            [approval] = turn.pending_approval_requests()
            assert list(turn.requests.values()) == [approval] and approval["call_id"] == "corrected-batch"
            assert approval["file"]["before"] == byte_revision(original)
            assert approval["file"]["after"] == byte_revision(expected)
            assert "+name=new" in approval["diff"] and "+x=fixed" in approval["diff"]
            assert target.read_bytes() == original
            peer.kill()

        with Peer([*command, "--resume-turn", turn.id], env, root, 45, tmp_path / "resumed.log") as peer:
            peer.terminal(b"/allow 1")
            turn.load()
            assert list(turn.pending_approval_requests()) == [approval]
            peer.send(b"/allow 1\r")
            peer.terminal(b"The full edit was applied.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    turn.load()
    assert len(turn.approvals) == 1 and len(turn.effects) == 2
    assert turn.call_key(0, "invalid-batch") not in turn.effects
    assert target.read_bytes() == expected and target.stat().st_mode & 0o777 == 0o640
    assert script.step == 4 and not script.failures


def test_headless_recovers_an_insertion_after_an_empty_edit_anchor(tmp_path):
    pytest.importorskip("openai")
    from benchmarks import replacement as fixture

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("original\n")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            messages = request["messages"]
            step = len(self.requests)
            if step == 1:
                return "empty-anchor", "edit_file", {
                    "path": target.name, "edits": [{"old": "", "new": "inserted\n"}],
                }
            if step == 2:
                _, reply = fixture.native_feedback(messages, "empty-anchor")
                assert "repeat it in 'new' with the insertion before or after it" in reply[1]
                assert "Re-read" not in reply[1] and target.read_text() == "original\n"
                return "insert-next", "edit_file", {
                    "path": target.name, "edits": [{"old": "original\n", "new": "original\ninserted\n"}],
                }
            assert step == 3 and fixture.native_feedback(messages, "insert-next")
            assert target.read_text() == "original\ninserted\n"
            return "The new line follows the original."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        code, expired, stdout, stderr = fixture.invoke(entry, [
            *flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", "edit_file",
            "--record-turn", "-p", "Insert a line saying inserted after the line original in target.txt.",
        ], env, workspace, 30)
        assert code == 0 and not expired, (stdout, stderr)
        frames = list(map(json.loads, stdout.splitlines()))
        rejected, accepted = [row for row in frames if row["type"] == "tool.settled"]
        assert rejected["error_code"] == "invalid_args" and not rejected["executed"]
        assert accepted["executed"] and accepted["ok"]
    assert len(script.requests) == 3 and not script.failures


@pytest.mark.parametrize("tool", ["write_file", "patch_file", "edit_file"])
def test_headless_reports_a_busy_directory_and_accepts_a_fresh_edit(tmp_path, tool):
    fcntl = pytest.importorskip("fcntl")
    pytest.importorskip("openai")
    from benchmarks import replacement as fixture
    from benchmarks.chess_observations import report_trial
    from wairu.plugins.text_edits import byte_revision
    from wairu.plugins.workspace import open_canonical_directory

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "private-target.txt"
    target.write_text("original\n")
    arguments = {"path": target.name, "expected_revision": byte_revision(b"original\n")}
    if tool == "write_file":
        arguments["content"] = "revised\n"
    elif tool == "patch_file":
        arguments.update(old_string="original", new_string="revised")
    else:
        arguments["edits"] = [{"old": "original", "new": "revised"}]

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            messages = request["messages"]
            step = len(self.requests)
            if step == 1:
                return "blocked-edit", tool, arguments
            if step == 2:
                declaration, reply = fixture.native_feedback(messages, "blocked-edit")
                assert declaration == ("call", tool)
                refusal = json.loads(reply[1])
                assert refusal["error_code"] == "directory_busy" and "re-read the target" in refusal["error"]
                assert target.read_text() == "original\n" and not list(workspace.glob(".wairu-patch-*"))
                fcntl.flock(directory, fcntl.LOCK_UN)
                return "read-again", "read_file_lines", {"path": target.name}
            if step == 3:
                _, reply = fixture.native_feedback(messages, "read-again")
                assert json.loads(reply[1])["revision"] == arguments["expected_revision"]
                return "fresh-edit", tool, arguments
            assert step == 4 and fixture.native_feedback(messages, "fresh-edit")
            assert target.read_text() == "revised\n"
            return "The requested edit is in place."

    script = Script()
    with open_canonical_directory(workspace) as directory, fixture.serve(script) as endpoint:
        if directory is None:
            pytest.skip("The platform does not expose directory descriptors")
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                pytest.skip("The filesystem does not support directory locks")
            raise
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        common = [*flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", f"{tool},read_file_lines"]

        def run(*args):
            code, expired, stdout, stderr = fixture.invoke(entry, [*common, *args], env, workspace, 30)
            assert code == 0 and not expired, (stdout, stderr)
            return list(map(json.loads, stdout.splitlines()))

        frames = run("--record-turn", "-p", "Revise the workspace document.")
        [refusal] = [row for row in frames if row["type"] == "tool.settled" and not row["ok"]]
        assert refusal["executed"] and refusal["error_code"] == "directory_busy" and refusal["name"] == tool
        assert target.name not in json.dumps(refusal)
        assert frames[-1]["result"]["tool_calls"][0]["error_code"] == "directory_busy"
        replay = run("--resume-turn", refusal["turn_id"])
        [saved] = [row for row in replay if row["type"] == "tool.settled" and not row["ok"]]
        assert saved["replayed"] and saved["at"] == refusal["at"] and saved["error_code"] == "directory_busy"

    assert len(script.requests) == 4 and not script.failures
    summary = report_trial(tmp_path, workspace, summary=True)
    assert summary["tool_failures"] == [{"name": tool, "error_code": "directory_busy", "exit_code": None, "count": 1}]


@pytest.mark.parametrize(("tool", "cut", "changes_while_locked"), [
    ("write_file", None, False), ("patch_file", None, False), ("edit_file", None, False),
    ("patch_files", None, False), ("patch_file", None, True), ("patch_files", None, True),
    ("write_file", "wait", False), ("patch_files", "wait", False), ("patch_file", "wait", True),
    ("write_file", "started", False),
])
def test_recorded_edit_waits_for_the_lock_and_rechecks_the_approved_revision(tmp_path, tool, cut, changes_while_locked):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    fcntl = pytest.importorskip("fcntl")
    pytest.importorskip("openai")
    from benchmarks import replacement as fixture
    from wairu.plugins.text_edits import byte_revision
    from wairu.plugins.workspace import open_canonical_directory
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    ready = tmp_path / "lock-wait-started"
    target = workspace / "private-target.txt"
    target.write_bytes(b"original\n")
    sibling = workspace / "second" / "original.txt"
    sibling.parent.mkdir()
    sibling.write_bytes(b"original\n")
    arguments = {"path": target.name, "expected_revision": byte_revision(b"original\n")}
    edits = [{"old": "original", "new": "revised"}]
    if tool == "write_file":
        arguments["content"] = "revised\n"
    elif tool == "patch_file":
        arguments.update(old_string="original", new_string="revised")
    elif tool == "edit_file":
        arguments["edits"] = edits
    else:
        arguments = {"files": [{**arguments, "path": str(path.relative_to(workspace)), "edits": edits}
                                for path in (target, sibling)]}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            if len(self.requests) == 1:
                return "one-approved-edit", tool, arguments
            assert len(self.requests) == 2
            _, reply = fixture.native_feedback(request["messages"], "one-approved-edit")
            if changes_while_locked and cut == "wait":
                assert "reviewed file changed" in reply[1] and "Re-read" in reply[1]
                return "The reviewed file changed while the edit was waiting."
            result = json.loads(reply[1])
            if changes_while_locked:
                assert result["error_code"] == "stale_target" and "Re-read" in result["error"]
            elif tool == "patch_files":
                assert result["status"] == "applied" and all(row["state"] == "after" for row in result["files"])
            else:
                assert result["revision"] == byte_revision(b"revised\n")
            return "The approved edit was handled."

    entry = f"""
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.plugins import patch_files
from wairu.sessions import batch_patch

wait = patch_files.wait_for_directory_retry
enter = patch_files._enter_file_stage
cut = {cut!r}

async def note_wait(deadline):
    Path({str(ready)!r}).touch()
    if cut == 'wait':
        os._exit(86)
    return await wait(deadline)

def note_start(stop):
    enter(stop)
    if cut == 'started':
        os._exit(86)

patch_files.wait_for_directory_retry = batch_patch.wait_for_directory_retry = note_wait
patch_files._enter_file_stage = note_start
main()
"""
    script = Script()
    with open_canonical_directory(workspace) as fd, fixture.serve(script) as endpoint:
        if fd is None:
            pytest.skip("The platform does not expose directory descriptors")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                pytest.skip("The filesystem does not support directory locks")
            raise
        finished = Event()

        def release_contender():
            while not ready.exists():
                if finished.wait(0.005) and not ready.exists():
                    return False
            assert target.read_bytes() == b"original\n"
            assert not list(workspace.rglob(".wairu-patch-*"))
            if tool == "patch_files":
                with open_canonical_directory(sibling.parent) as sibling_fd:
                    fcntl.flock(sibling_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if changes_while_locked:
                target.write_bytes(b"other writer\n")
            fcntl.flock(fd, fcntl.LOCK_UN)
            return True

        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        common = ["-B", "-c", entry, *flags[:2], "--engine", "lite", "--output-format", "jsonl", "--allowed-tools", tool]
        with ThreadPoolExecutor(max_workers=1) as executor:
            release = executor.submit(release_contender)
            try:
                code, expired, stdout, stderr = fixture.invoke(
                    sys.executable, [*common, "--record-turn", "-p", "Revise the workspace document."], env, workspace, 40,
                )
            finally:
                finished.set()
            assert release.result(timeout=3)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if cut:
            assert code == 86 and not expired, (stdout, stderr)
            [stream] = journal.streams(str(workspace), "coding")
            turn = CodingReceipts(journal, str(workspace), stream["id"])
            turn.load()
            assert len(turn.approvals) == 1 and not turn.results
            assert bool(turn.effects) == (cut == "started")
            assert not list(workspace.rglob(".wairu-patch-*"))
            code, expired, stdout, stderr = fixture.invoke(
                sys.executable, ["-B", "-m", "wairu.cli.main", *common[3:], "--resume-turn", turn.id], env, workspace, 40,
            )
            if cut == "started":
                assert code != 0 and not expired and b"approved post-image is absent" in stdout + stderr
                assert target.read_bytes() == b"original\n"
                assert len(script.requests) == 1 and not script.failures
                return
        assert code == 0 and not expired, (stdout, stderr)
        frames = [json.loads(line) for line in stdout.splitlines()]
        [settled] = [row for row in frames if row["type"] == "tool.settled"]
        assert settled["ok"] is not changes_while_locked
        assert settled.get("error_code") == ("stale_target" if changes_while_locked else None)
        turn = CodingReceipts(journal, str(workspace), settled["turn_id"])
        turn.load()
        assert len(turn.approvals) == len(turn.results) == 1
        assert len(turn.effects) == (0 if changes_while_locked else 1)
        assert target.read_bytes() == (b"other writer\n" if changes_while_locked else b"revised\n")
        assert sibling.read_bytes() == (b"revised\n" if tool == "patch_files" and not changes_while_locked else b"original\n")
        assert not list(workspace.rglob(".wairu-patch-*"))
        assert len(script.requests) == 2 and not script.failures


@pytest.mark.parametrize("mode", ["edit", "move-delete", "nested-create", "line-range-resume", "line-range-classic"])
def test_terminal_reviews_one_patch_for_two_observed_files(tmp_path, monkeypatch, mode):
    classic = mode == "line-range-classic"
    if not classic:
        pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    move_and_delete = mode == "move-delete"
    create_nested = mode == "nested-create"
    resume_lines = mode in {"line-range-resume", "line-range-classic"}
    root = tmp_path / "checkout"
    root.mkdir()
    first_before = b"old first\r\nold first\r\n" if resume_lines else b"old first\n"
    first_after = b"old first\r\nnew first\r\n" if resume_lines else b"new first\n"
    (root / "first.txt").write_bytes(first_before)
    (root / "first.txt").chmod(0o751)
    (root / "second.txt").write_text("old second\n")
    (root / "second.txt").chmod(0o640)
    new_path = root / ("moved.txt" if move_and_delete else "first.txt")
    expected_paths = ["moved.txt", "first.txt", "second.txt"] if move_and_delete else ["first.txt", "second.txt"]
    nested = root / "nested" / "notes" / "third.txt"
    if create_nested:
        expected_paths.append(nested.relative_to(root).as_posix())

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "Two-file review"
            step = self.step
            self.step += 1
            patch = next(item["function"] for item in request["tools"] if item["function"]["name"] == "patch_files")
            assert "line_edits" in patch["parameters"]["properties"]["files"]["items"]["properties"]
            if step in (0, 1):
                name = ("first", "second")[step]
                return name, "read_file_lines", {"path": f"{name}.txt"}
            if step == 2 or (resume_lines and step == 3):
                files = []
                for name in ("first", "second"):
                    declaration, reply = fixture.native_feedback(messages, name)
                    assert declaration == ("call", "read_file_lines") and reply[0] == "reply"
                    page = json.loads(reply[1])
                    files.append({"path": page["path"], "expected_revision": page["revision"],
                                  "edits": [{"old": f"old {name}", "new": f"new {name}"}]})
                if move_and_delete:
                    files[0]["move_to"] = "moved.txt"
                    files[1].pop("edits")
                    files[1]["delete"] = True
                if create_nested:
                    files.append({"path": expected_paths[-1], "expected_revision": "absent", "content": "new third\n"})
                if resume_lines and step == 2:
                    return "ambiguous", "patch_files", {"files": files}
                if resume_lines:
                    declaration, reply = fixture.native_feedback(messages, "ambiguous")
                    assert declaration == ("call", "patch_files") and reply[0] == "reply"
                    assert "not unique" in reply[1] and "No edits were applied" in reply[1]
                    candidates = json.loads(reply[1].splitlines()[-1])
                    assert [row["line"] for row in candidates] == [1, 2]
                    assert all(row["next_read"]["path"] == "first.txt"
                               and row["next_read"]["expected_revision"] == files[0]["expected_revision"]
                               for row in candidates)
                    assert (root / "first.txt").read_bytes() == first_before
                    assert (root / "second.txt").read_bytes() == b"old second\n"
                    row = candidates[1]["line"]
                    files[0].pop("edits")
                    files[0]["line_edits"] = [{"start_line": row, "end_line": row, "lines": ["new first"]}]
                return "review", "patch_files", {"files": files}
            assert step == (4 if resume_lines else 3)
            declaration, reply = fixture.native_feedback(messages, "review")
            assert declaration == ("call", "patch_files") and reply[0] == "reply"
            report = json.loads(reply[1])
            assert report["status"] == "applied"
            assert [row["state"] for row in report["files"]] == ["after"] * len(expected_paths)
            return "Both reviewed edits were installed."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        config = tmp_path / "wairu.toml"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(entry), "--config", str(config), "run", "--engine", "lite", "--record-turns"]
        command += ["--no-tui"] if classic else ["--tui-backend", "avui"]
        launch = [*command, "--provider", "deepseek", "--model", fixture.MODEL, "--session", "patch-review"]
        approval_prompt = b"Approve patch_files?" if classic else b"/deny 1"
        ready = b"wairu [" if classic else b"turn 1"
        with ExitStack() as peers:
            peer = peers.enter_context(Peer(launch, env, root, 55, tmp_path / "patch.log"))
            peer.terminal(ready if classic else b"Enter sends")
            peer.send(b"Read both files and propose a single patch.\r")
            peer.terminal(approval_prompt)
            transcript = (tmp_path / "patch.log").read_bytes()
            assert b"+new first" in transcript
            if move_and_delete:
                assert b"Move first.txt to moved.txt" in transcript and b"+++ /dev/null" in transcript
                assert not new_path.exists()
            else:
                assert b"+new second" in transcript
            if create_nested:
                assert b"+new third" in transcript and not (root / "nested").exists()
            assert (root / "first.txt").read_bytes() == first_before
            assert (root / "second.txt").read_text() == "old second\n"
            if resume_lines:
                [stream] = journal.streams(str(root), "coding")
                turn = CodingReceipts(journal, str(root), stream["id"], parent="patch-review")
                turn.load()
                assert turn.opened["revisioned_line_patches"] is True
                failed = turn.call_key(2, "ambiguous")
                assert turn.results[failed]["result"]["error_code"] == "edit_anchor_mismatch"
                assert turn.results[failed]["executed"] is False
                assert failed not in turn.requests and failed not in turn.effects
                [approval] = turn.pending_approval_requests()
                assert "+new first\r\n" in approval["diff"]
                requests = len(script.requests)
                peer.kill()
                with config.open("a") as profile:
                    profile.write("revisioned_line_patches = false\n")
                peer = peers.enter_context(Peer([*command, "--resume-turn", turn.id], env, root, 55, tmp_path / "resume.log"))
                peer.terminal(approval_prompt)
                turn.load()
                assert list(turn.pending_approval_requests()) == [approval]
                assert len(script.requests) == requests
            peer.send(b"y\r" if classic else b"/allow 1\r")
            peer.terminal(b"Both reviewed edits were installed.")
            peer.terminal(ready)
            assert new_path.read_bytes() == first_after and new_path.stat().st_mode & 0o777 == 0o751
            if move_and_delete:
                assert not (root / "first.txt").exists() and not (root / "second.txt").exists()
            else:
                assert (root / "second.txt").read_text() == "new second\n"
            if create_nested:
                assert nested.read_text() == "new third\n"
            if move_and_delete:
                peer.send(b"/diff\r")
                peer.terminal(b"u undo preview")
                peer.send(b"u")
                peer.terminal(b"a applies undo")
                (root / "second.txt").write_text("operator edit\n")
                peer.send(b"a")
                peer.terminal(b"observations changed since preview")
                assert new_path.read_bytes() == first_after
                assert (root / "second.txt").read_text() == "operator edit\n"
                assert not (root / "first.txt").exists()
                (root / "second.txt").unlink()
                peer.send(b"u")
                peer.terminal(b"a applies undo")
                peer.send(b"a")
                peer.terminal(b"Restored the selected patch.")
                peer.send(b"\x1b")
                peer.terminal(b"Esc chat")
                peer.send(b"\x1b")
                peer.terminal(b"turn 1")
            else:
                (root / "second.txt").write_text("operator edit\n")
                peer.send(b"/undo\r")
                peer.terminal(b"Saved reverse diff for review")
                assert new_path.read_bytes() == first_after
                assert (root / "second.txt").read_text() == "operator edit\n"
                (root / "second.txt").write_text("new second\n")
                peer.send(b"/undo\r")
                peer.terminal(f"Reverted patch across {len(expected_paths)} files.".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert script.step == (5 if resume_lines else 4) and not script.failures
    assert (root / "first.txt").read_bytes() == first_before
    assert (root / "second.txt").read_text() == "old second\n"
    assert not nested.exists()
    if move_and_delete:
        assert not new_path.exists()
        assert (root / "first.txt").stat().st_mode & 0o777 == 0o751
        assert (root / "second.txt").stat().st_mode & 0o777 == 0o640
    [turn] = journal.streams(str(root), "coding")
    [decision] = [event["body"] for event in journal.events(str(root), "coding", turn["id"])
                  if event["kind"] == "approval.decided"]
    assert decision["approved"]
    assert [Path(row["path"]).relative_to(root).as_posix() for row in decision["files"]] == expected_paths
