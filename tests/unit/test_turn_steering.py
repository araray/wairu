"""Operator input is admitted in order and joined to native model receipts."""

import sqlite3
from uuid import uuid4

import pytest

from wairu.host.protocol import HostError
from wairu.host.service import HostService
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalConflict, SessionJournal
from wairu.sessions.turn_steering import (
    MAX_STEERS_PER_TURN,
    SteeringAdvanced,
    bind_steering,
    install_steering_inbox,
    queue_steering,
    queued_steering,
    require_steering_drained,
    with_steering_guidance,
)


async def test_steering_receipts_are_scoped_and_bound_in_one_native_write(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Start", attached_steering=True)
    host = HostService(journal, workspace)
    observer = HostService(journal, workspace, read_only=True)
    original = {"turn_id": turn.id, "command_id": uuid4().hex, "at": turn.tail, "text": "First correction."}
    with pytest.raises(HostError) as forbidden:
        observer.call("turn.steer", original)
    assert forbidden.value.error["code"] == "forbidden"
    with pytest.raises(HostError) as outside:
        HostService(journal, "/another").call("turn.steer", original)
    assert outside.value.error["code"] == "not_found"

    first = host.call("turn.steer", original)
    assert first == host.call("turn.steer", original) and "text" not in first
    with pytest.raises(HostError) as changed:
        host.call("turn.steer", {**original, "text": "Different body"})
    assert changed.value.error["code"] == "conflict"
    stale_selection = queued_steering(turn)
    second_input = {**original, "command_id": uuid4().hex, "text": "Second correction."}
    second = host.call("turn.steer", second_input)
    assert second["position"] == first["position"] + 1
    with pytest.raises(SteeringAdvanced):
        await turn.add(
            "attempt.started", "0", step=0, steering=stale_selection,
            before_insert=lambda db: bind_steering(db, turn, 0, stale_selection),
        )
    assert turn.tail == original["at"]
    with pytest.raises(SteeringAdvanced):
        await turn.add("turn.closed", "", response="Premature",
                       before_insert=lambda db: require_steering_drained(db, turn))
    with pytest.raises(sqlite3.IntegrityError, match="compatible owner"):
        journal.append(
            stream=turn.id, workspace=workspace, parent=turn.parent, category=turn.category,
            expected_tail=turn.tail, command="old-close", kind="turn.closed", body={"response": "Legacy early stop"},
        )

    selected = queued_steering(turn)
    assert [item["text"] for item in selected] == ["First correction.", "Second correction."]
    composed = with_steering_guidance({"request_guidance": "Original workspace guidance"}, selected)
    assert composed["request_guidance"].startswith("Original workspace guidance\n\n")
    await turn.add(
        "attempt.started", "0", step=0, steering=selected,
        before_insert=lambda db: bind_steering(db, turn, 0, selected),
    )
    turn.load()
    assert turn.steering_steps == {0: selected} and not queued_steering(turn)
    for entry in (first, second):
        receipt = observer.call("turn.steer.status", {key: entry[key] for key in ("turn_id", "command_id")})
        assert receipt["state"] == "admitted" and receipt["attempt_seq"] == turn.tail

    with pytest.raises(HostError) as stale:
        host.call("turn.steer", {**original, "command_id": uuid4().hex})
    assert stale.value.error["code"] == "conflict"
    await turn.add("attempt.settled", "0", step=0, calls=[], text="Result", history="proof")
    assert host.call("turn.steer", original)["state"] == "delivered"
    assert host.call("turn.steer", second_input)["state"] == "delivered"


async def test_steering_has_a_bounded_queue_and_finishes_with_the_original_turn(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Start", attached_steering=True)
    host = HostService(journal, workspace)
    last = None
    for _ in range(MAX_STEERS_PER_TURN):
        last = {"turn_id": turn.id, "command_id": uuid4().hex, "at": turn.tail, "text": "Queued"}
        assert host.call("turn.steer", last)["state"] == "queued"
    with pytest.raises(HostError) as full:
        host.call("turn.steer", {**last, "command_id": uuid4().hex})
    assert full.value.error["code"] == "busy"
    await turn.add("archive.requested", "", reviewed_at=turn.tail)
    assert host.call("turn.steer", last)["state"] == "undelivered"


@pytest.mark.parametrize("headless", [False, True], ids=["interactive-archive", "headless-cancel"])
async def test_cancelled_turn_replays_only_settled_steering(tmp_path, headless):
    from wairu.cli.commands.print_cmd import _open_headless_turn
    from wairu.sessions.turn_cancellation import cancel_headless_turn, queue_cancel, record_cancellation
    from wairu.sessions.turn_steering import steering_receipts

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="" if headless else "owner")
    if headless:
        await _open_headless_turn(turn, {"version": 2, "prompt": "Start", "binding": "profile",
                                        "headless_steering": True, "headless_cancellation": True})
    else:
        await turn.open_interactive(llmcore_session_id="owner", display_prompt="Start", attached_steering=True)
    commands = [uuid4().hex for _ in range(3)]
    texts = ("Use the offline verifier.", "Unconfirmed correction.", "Queued correction.")
    for step, (command, text) in enumerate(zip(commands, texts, strict=True)):
        queue_steering(journal, workspace, turn.id, command, turn.tail, text, headless=headless)
        if step == 2:
            break
        selected = queued_steering(turn)
        await turn.add("attempt.started", str(step), step=step, steering=selected,
                       before_insert=lambda db: bind_steering(db, turn, step, selected))
        if step == 0:
            await turn.add("attempt.settled", "0", step=0, calls=[], text="I'll verify offline.", history="proof")

    host = HostService(journal, workspace, read_only=True)
    params = {"turn_id": turn.id, "include_headless": headless}
    command = uuid4().hex
    if headless:
        assert (await cancel_headless_turn(journal, workspace, turn.id, command, turn.tail))["state"] == "stopped"
    else:
        cursor = turn.tail
        queue_cancel(journal, workspace, turn.id, command, cursor)
        await record_cancellation(turn, {"command_id": command, "at": cursor})
        assert not any(row.get("steering") for row in host.call("session.transcript", params)["records"])
        await turn.add("archive.requested", "", reviewed_at=turn.tail)
        await turn.add("turn.archived", "")

    assert [entry["state"] for entry in steering_receipts(journal, workspace, turn.id)] == [
        "delivered", "unconfirmed", "undelivered",
    ]
    settled = next(event for event in journal.events(workspace, turn.category, turn.id) if event["kind"] == "attempt.settled")
    delivered = [{"command_id": commands[0], "text": texts[0], "timestamp": settled["at"]}]
    page = host.call("session.transcript", params)
    terminal = page["records"][-1]
    assert terminal["kind"] == ("turn.cancelled" if headless else "turn.archived")
    assert [row["steering"] for row in page["records"] if "steering" in row] == [delivered]
    assert terminal["steering"] == delivered
    before_terminal = host.call("session.transcript", {**params, "through_seq": terminal["seq"] - 1})
    assert not any("steering" in row for row in before_terminal["records"])
    if not headless:
        records = host.call("conversation.transcript", {"anchor_turn_id": turn.id})["records"]
        assert records[-1]["steering"] == delivered


async def test_owner_steering_installs_its_fence_without_granting_companion_writes(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    with journal.transaction(write=True) as db:
        install_steering_inbox(db)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Start", owner_steering=True)
    assert turn.steering_enabled and not turn.attached_steering

    with pytest.raises(sqlite3.IntegrityError, match="compatible owner"):
        journal.append(
            stream=turn.id, workspace=workspace, parent=turn.parent, category=turn.category,
            expected_tail=turn.tail, command="old-start", kind="attempt.started", body={"step": 0},
        )
    await turn.add("attempt.started", "0", step=0, steering=[])
    await turn.add("attempt.settled", "0", step=0, calls=[], text="Initial reply", history="proof")
    command, text = uuid4().hex, "Local correction."
    submitted = queue_steering(journal, workspace, turn.id, command, None, text)
    assert submitted["state"] == "queued" and submitted["at"] == turn.tail
    host = HostService(journal, workspace)
    remote = {"turn_id": turn.id, "command_id": uuid4().hex, "at": turn.tail, "text": "From a companion."}
    with pytest.raises(HostError, match="not enabled attached steering"):
        host.call("turn.steer", remote)
    with pytest.raises(HostError) as missing_cursor:
        host.call("turn.steer", {**remote, "at": None})
    assert missing_cursor.value.error["code"] == "invalid_params"

    selection = queued_steering(turn)
    assert selection == [{"command_id": command, "text": text}]
    await turn.add(
        "attempt.started", "1", step=1, steering=selection,
        before_insert=lambda db: bind_steering(db, turn, 1, selection),
    )
    await turn.add("attempt.settled", "1", step=1, calls=[], text="Corrected reply", history="proof")
    await turn.add("turn.closed", "", response="Corrected reply")
    turn.load()
    assert turn.status()["steering"] == [{"step": 1, "commands": [command]}]
    assert queue_steering(journal, workspace, turn.id, command, None, text)["state"] == "delivered"
    with pytest.raises(JournalConflict, match="ended before steering was queued"):
        queue_steering(journal, workspace, turn.id, uuid4().hex, None, text)


async def test_headless_steering_requires_opt_in_and_a_current_workspace_cursor(tmp_path):
    from wairu.cli.commands.print_cmd import _open_headless_turn

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    default = CodingReceipts(journal, workspace)
    await _open_headless_turn(default, {"version": 2, "prompt": "Start", "binding": "profile"})
    with pytest.raises(JournalConflict, match="--allow-steering"):
        queue_steering(journal, workspace, default.id, uuid4().hex, 1, "No opt-in.", headless=True)
    enabled = CodingReceipts(journal, workspace)
    await _open_headless_turn(enabled, {"version": 2, "prompt": "Start", "binding": "profile", "headless_steering": True})
    with pytest.raises(JournalConflict, match="--allow-steering"):
        queue_steering(journal, "/elsewhere", enabled.id, uuid4().hex, 1, "Out of scope.", headless=True)
    with pytest.raises(JournalConflict, match="not enabled attached steering"):
        queue_steering(journal, workspace, enabled.id, uuid4().hex, 1, "Wrong control surface.")
    with pytest.raises(sqlite3.IntegrityError, match="compatible owner"):
        journal.append(stream=enabled.id, workspace=workspace, parent=enabled.parent, category=enabled.category,
                       expected_tail=1, command="old-start", kind="attempt.started", body={"step": 0})
    await enabled.add("attempt.started", "0", step=0, steering=[])
    with pytest.raises(JournalConflict, match="Refresh before steering"):
        queue_steering(journal, workspace, enabled.id, uuid4().hex, 1, "Stale view.", headless=True)
    assert queue_steering(journal, workspace, enabled.id, uuid4().hex, 2, "Current view.", headless=True)["state"] == "queued"


async def test_bad_steering_ids_are_refused_before_touching_a_fresh_journal(tmp_path):
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    command, text = "short-and-not-hex", "Valid correction text."
    with pytest.raises(ValueError, match="steering command ID"):
        queue_steering(journal, workspace, "no-such-turn", command, 1, text)
    with pytest.raises(ValueError) as raised:
        queue_steering(journal, workspace, "no-such-turn", command, 1, text)
    assert command not in str(raised.value) and command not in repr(raised.value)
    assert not journal.path.exists()


async def test_malformed_legacy_rows_stay_private_and_never_block_closing(tmp_path):
    from wairu.sessions.turn_steering import steering_receipts

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Start", attached_steering=True)

    # Simulate a legacy row written before the insert-validation trigger existed.
    with journal.transaction(write=True) as db:
        db.execute("DROP TRIGGER reject_invalid_turn_steering_command")
        db.execute("INSERT INTO coding_turn_steering (workspace, turn_id, command_id, position, at, text) VALUES (?, ?, ?, ?, ?, ?)",
                   (workspace, turn.id, "legacy" + "x" * 27, 1, turn.tail, "Old malformed row."))
    assert queued_steering(turn) == []
    rejected = [receipt for receipt in steering_receipts(journal, workspace, turn.id)
                if receipt["state"] == "rejected"]
    assert len(rejected) == 1 and rejected[0]["command_id"] is None
    assert "legacy" not in str(rejected[0]) and "text" not in rejected[0]

    await turn.add(
        "attempt.started", "0", step=0, steering=[],
        before_insert=lambda db: bind_steering(db, turn, 0, []),
    )
    await turn.add("attempt.settled", "0", step=0, calls=[], text="Reply", history="proof")
    await turn.add(
        "turn.closed", "", response="Drained",
        before_insert=lambda db: require_steering_drained(db, turn),
    )
    turn.load()
    assert turn.status()["closed"] is True


@pytest.mark.parametrize("archive", [False, True], ids=["close", "archive"])
async def test_darwin_steering_binds_a_racing_correction_and_fences_old_writers(tmp_path, monkeypatch, archive):
    from llmcore.models import Message

    from wairu.sessions.darwin_attempts import FLY_ATTEMPTS
    from wairu.sessions.darwin_recording import DARWIN_EDITOR_VERSION, INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.darwin_steering import STEERING_BINDING, DarwinSteering
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.turn_steering import steering_receipts

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    writer = JournalWriter(journal, workspace, "editor", INTERACTIVE_DARWIN_RECORDING)
    turn = DarwinRecording(writer)
    route = FlyDarwinRoute("deepseek", "deepseek-chat", "0" * 64)
    await turn.open({"prompt": "Start", "editor_buffer_guard": True, "darwin_steering": 1}, route, None,
                    version=DARWIN_EDITOR_VERSION)
    commands = uuid4().hex, uuid4().hex
    queue_steering(journal, workspace, writer.id, commands[0], 1, "First correction.", editor_parent="editor")
    for kind, body in (("darwin.checkpoint", {FLY_ATTEMPTS: {"recent": [{"phase": "think", "outcome": "started"}]}}),
                       ("darwin.completed", {"response": "Old owner completion"})):
        with pytest.raises(sqlite3.IntegrityError, match="compatible owner"):
            journal.append(stream=writer.id, workspace=workspace, parent=writer.parent, category=writer.category,
                           expected_tail=1, command=kind, kind=kind, body=body)

    steering = DarwinSteering(turn)
    select = steering._selection
    reads = []

    def competing_selection(phase):
        selected, queued = select(phase)
        reads.append(selected)
        if len(reads) == 1:
            queue_steering(journal, workspace, writer.id, commands[1], 1, "Second correction.", editor_parent="editor")
        return selected, queued

    monkeypatch.setattr(steering, "_selection", competing_selection)
    model = turn.model_attempts()
    original = {"context": [Message(role="user", content="Original task", tokens=3)]}
    attempt, guided = await steering.begin(model, route.provider, route.model, instance=route.provider,
                                            phase="think", trace=None, wire=original)
    assert attempt == model.started == 1 and writer.tail == 2 and len(reads) == 2
    assert turn.extra[STEERING_BINDING]["commands"] == list(commands)
    assert guided["context"][0].content.endswith("1. First correction.\n\n2. Second correction.")
    assert original["context"][0].content == "Original task" and guided["context"][0].tokens is None
    assert [item["attempt_seq"] for item in steering_receipts(journal, workspace, writer.id)] == [2, 2]
    await model.finish(attempt, {"phase": "think", "outcome": "completed"})
    if archive:
        queued = uuid4().hex
        queue_steering(journal, workspace, writer.id, queued, writer.tail, "Late correction.", editor_parent="editor")
        await turn.abandon(turn.cursor)
        assert steering_receipts(journal, workspace, writer.id)[-1]["state"] == "undelivered"
    else:
        await turn.complete({"response": "Result"})
    observer = HostService(journal, workspace, read_only=True)
    assert observer.call("turn.steer.status", {"turn_id": writer.id, "command_id": commands[1]})["state"] == "delivered"
    direct = observer.call("session.transcript", {"turn_id": writer.id})["records"][-1]
    conversation = observer.call("conversation.transcript", {"anchor_turn_id": writer.id, "include_darwin": True})
    assert direct["kind"] == ("turn.archived" if archive else "turn.closed")
    assert [entry["command_id"] for entry in direct["steering"]] == list(commands)
    assert conversation["records"][-1]["steering"] == direct["steering"]
    with pytest.raises(HostError) as refused:
        observer.call("turn.steer", {"turn_id": writer.id, "at": writer.tail, "command_id": uuid4().hex, "text": "Late."})
    assert refused.value.error["code"] == "forbidden"


@pytest.mark.parametrize("local,shared", [(True, False), (False, True), (True, True), (False, False)])
async def test_darwin_terminal_steering_preserves_each_opening_grant(tmp_path, local, shared):
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    writer = JournalWriter(journal, workspace, "terminal", INTERACTIVE_DARWIN_RECORDING)
    turn = DarwinRecording(writer)
    route = FlyDarwinRoute("deepseek", "deepseek-chat", "0" * 64)
    grants = {}
    if local:
        grants["darwin_owner_steering"] = True
    if shared:
        grants["darwin_attached_steering"] = True
    await turn.open({"prompt": "Start", **({"darwin_steering": 1, **grants} if grants else {})}, route, None)

    for at, enabled in ((None, local), (writer.tail, shared)):
        args = journal, workspace, writer.id, uuid4().hex, at, "Scope the verification."
        if enabled:
            assert queue_steering(*args)["state"] == "queued"
        else:
            with pytest.raises(JournalConflict, match="does not accept steering at that address"):
                queue_steering(*args)

    with pytest.raises(JournalConflict, match="another editor session"):
        queue_steering(journal, workspace, writer.id, uuid4().hex, writer.tail, "Invalid owner.", editor_parent="terminal")

    with pytest.raises(JournalConflict, match="Refresh before steering|does not accept steering"):
        queue_steering(journal, workspace, writer.id, uuid4().hex, writer.tail + 1, "Wrong cursor.")
