"""Drive the regular interactive command through approval, process death and verification."""

import asyncio
import json
import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from typer.testing import CliRunner

from tests.integration.test_coding_recovery import (
    PROMPT,
    install_coding_provider,
)
from tests.integration.test_coding_recovery import (
    workspace as coding_workspace,
)
from wairu.sessions.coding_receipts import CodingReceipts, decide_interactive_approval
from wairu.sessions.journal import SessionJournal, UninitializedJournal

workspace = coding_workspace


def _interactive_host(root, command, crash, reached, output, initial):
    from wairu.cli.main import app
    from wairu.repl import session

    install_coding_provider(root, crash, reached)

    class Prompt:
        def __init__(self, **kwargs):
            self.submitted = not initial

        async def prompt_async(self, label):
            if label.startswith("Approve patch_file"):
                (root / "prompted").touch()
                await asyncio.Event().wait()
            if label.startswith("Approve"):
                return "yes"
            if not self.submitted:
                self.submitted = True
                return PROMPT
            return "/quit"

    session.PromptSession = Prompt
    result = CliRunner().invoke(app, ["--config", "fixture.toml", *command])
    output.put((result.exit_code, result.output, repr(result.exception)))


def _start(root, command, *, crash=None, initial=False):
    context = multiprocessing.get_context("spawn")
    marker, output = context.Event(), context.Queue()
    process = context.Process(
        target=_interactive_host, args=(root, command, crash, marker, output, initial),
    )
    process.start()
    return process, marker, output


def _complete(root, command, *, initial=False):
    process, _, output = _start(root, command, initial=initial)
    try:
        code, text, exception = output.get(timeout=50)
        assert code == 0, (text, exception)
        return text
    finally:
        _stop(process, output)


def _stop(process, output):
    if process.is_alive():
        process.kill()
    process.join(10)
    output.close()


def _eventually(process, output, check):
    deadline = time.monotonic() + 35
    while process.is_alive() and time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.025)
    if not process.is_alive():
        pytest.fail(str(output.get(timeout=2)))
    pytest.fail("Interactive host never reached the expected boundary")


def _turn(root):
    journal = SessionJournal(root / ".local/share/wairu/journal")
    try:
        streams = journal.streams(str(root), "coding")
    except (FileNotFoundError, UninitializedJournal):
        return None
    if not streams:
        return None
    [stream] = streams
    turn = CodingReceipts(journal, str(root), stream["id"], parent=stream["parent"])
    turn.load()
    return turn


def _command(args, error=None):
    from wairu.cli.main import app

    result = CliRunner().invoke(app, args)
    if error:
        assert result.exit_code == 2 and error in result.output, (result.output, result.exception)
        return None
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


def _pending(root):
    turn = _turn(root)
    if turn is not None and turn.requests and (root / "prompted").exists():
        return turn
    return None


def test_interactive_edit_approved_by_second_client_recovers_without_reexecution(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    (workspace / "reuse-ids").touch()
    process, marker, output = _start(
        workspace, ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"],
        crash="patch_file", initial=True,
    )
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
        [pending] = _command(["turn", "show", turn.id])["pending_approvals"]
        assert pending["tool"] == "patch_file" and pending["step"] == 1
        events = _command(["turn", "show", turn.id, "--events"])
        request = next(row for row in events if row["seq"] == pending["sequence"])
        assert "value = 2" in request["body"]["diff"]
        decide = ["turn", "decide", turn.id, pending["request_id"]]
        cursor = str(pending["sequence"])
        _command([*decide, "allow", "--session", "other", "--at", cursor], error="different")
        _command([*decide, "allow", "--session", "owner", "--at", "1"], error="Stale")
        args = [*decide, "allow", "--session", "owner", "--at", cursor]
        approved = _command(args)
        assert approved["sequence"] == pending["sequence"] + 1
        assert _command(args) == approved
        _command([*decide, "deny", "--session", "owner", "--at", cursor], error="different decision")
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)

    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "checks").exists()
    pending_turn = _turn(workspace)
    assert pending_turn.opened["llmcore_session_id"] == "owner"
    assert pending_turn.closed is None and pending_turn.status()["pending_approvals"] == []
    resume = ["run", "--engine", "lite", "--no-tui", "--resume-turn", turn.id]
    text = _complete(workspace, resume)
    assert "Verified the edit." in text
    closed = _turn(workspace)
    assert closed.closed["response"] == "Verified the edit."
    assert closed.results["1/wire/id"]["result"]["recovery"] == "post_image_observed"
    sends = (workspace / "requests").read_text()
    assert sends.splitlines() == ["request"] * 4
    assert "Verified the edit." in _complete(workspace, resume)
    assert (workspace / "requests").read_text() == sends
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]


def test_interactive_pending_preview_survives_death_and_rejects_changed_file(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    profile = ["run", "--engine", "lite", "--no-tui", "--record-turns", "--session", "owner"]
    process, _, output = _start(workspace, profile, initial=True)
    try:
        turn = _eventually(process, output, lambda: _pending(workspace))
    finally:
        _stop(process, output)
    [request] = turn.status()["pending_approvals"]

    # Both clients observe the same immutable request. SQLite admits one decision.
    synchronized = Barrier(2)

    def decide(allow):
        synchronized.wait(timeout=5)
        try:
            return decide_interactive_approval(
                turn.journal, str(workspace), turn.id, "owner",
                request["request_id"], request["sequence"], allow,
            )
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(decide, [True, False]))
    (receipt,) = [result for result in results if result]
    assert receipt["sequence"] == request["sequence"] + 1
    assert len(_turn(workspace).approvals) == 1

    # Until the interrupted turn settles, the same parent cannot send new chat.
    plain = ["run", "--engine", "lite", "--no-tui", "--session", "owner"]
    assert f"Resume the pending turn with wairu run --resume-turn {turn.id}" in _complete(
        workspace, plain, initial=True,
    ).replace("\n", " ")
    edited = workspace / "answer.py"
    edited.write_text("value = 1\n# externally updated\n")
    resume = ["run", "--engine", "lite", "--no-tui", "--resume-turn", turn.id]
    text = _complete(workspace, resume)
    assert "approval_changed" in text
    assert "value = 1" in edited.read_text()
    current = _turn(workspace)
    assert current.closed is None and current.blocked["state"] == "approval_changed"
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]


@pytest.mark.parametrize(("cut", "expected"), [
    ("model", "provider_outcome_unknown"),
    ("run_command", "outcome_unknown"),
])
def test_interactive_recovery_never_repeats_an_unconfirmed_operation(workspace, cut, expected):
    process, marker, output = _start(
        workspace, ["run", "--engine", "lite", "--no-tui", "--record-turns"],
        crash=cut, initial=True,
    )
    try:
        if cut == "run_command":
            turn = _eventually(process, output, lambda: _pending(workspace))
            [request] = turn.status()["pending_approvals"]
            decide_interactive_approval(
                turn.journal, str(workspace), turn.id, turn.parent, request["request_id"],
                turn.tail, True,
            )
        _eventually(process, output, marker.is_set)
    finally:
        _stop(process, output)
    interrupted = _turn(workspace)
    sent = (workspace / "requests").read_text().splitlines()
    assert len(sent) == (1 if cut == "model" else 3)
    command = ["run", "--engine", "lite", "--no-tui", "--resume-turn", interrupted.id]
    assert expected in _complete(workspace, command)
    assert _turn(workspace).blocked["state"] == expected
    assert (workspace / "requests").read_text().splitlines() == sent
    if cut == "run_command":
        assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    else:
        assert not (workspace / "handlers").exists()
