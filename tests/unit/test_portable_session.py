"""Check the redacted archive's trust boundary with recorded session data."""

import json
import stat
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from tests.unit.test_session_history import add_turn
from wairu.cli.commands.session import app
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.portable import (
    DIALOGUE_IMAGE_SCHEMA,
    IMAGE_SCHEMA,
    MIXED_SCHEMA,
    REDACTED_SCHEMA,
    SCHEMA,
    _checksum,
    export_archive,
    read_archive,
)


def test_redacted_archive_exports_settled_display_text_offline(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.cli.commands.session.default_journal", lambda: journal)
    monkeypatch.setenv("SYNTHETIC_FIXTURE_PASSWORD", "fixture-credential-value")
    sk = "sk-proj-SYNTHETIC_sample-ABCD1234567890"
    supplied = "private client name"
    rules = tmp_path / "redactions.txt"
    rules.write_text(supplied + "\n", encoding="utf-8")
    add_turn(
        journal, "private-session", f"Original question in {workspace}, {sk}, client {supplied}.",
        '<think>private model reasoning</think>Final reply. password="secret with spaces"\n'
        '-----BEGIN PRIVATE KEY-----\nfixture-key-material\n-----END PRIVATE KEY-----',
        workspace=workspace, steering="Correction includes fixture-credential-value",
        tool_texts=("private intermediate assistant message",),
    )
    add_turn(journal, "private-session", "pending prompt", workspace=workspace)
    add_turn(journal, "private-session", "archived prompt", archived=True, workspace=workspace)
    add_turn(journal, "private-session", "foreign prompt", "Foreign answer", workspace="/elsewhere")

    path = tmp_path / "shared copy.json"
    runner = CliRunner()
    args = ["export", "private-session", str(path), "--redacted", "--redact-file", str(rules)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["schema"] == REDACTED_SCHEMA and summary["messages"] == 3 and summary["tool_results"] == 0
    assert "source" not in summary
    inspected = runner.invoke(app, ["inspect", str(path)])
    assert json.loads(inspected.output) == summary
    payload = read_archive(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert set(payload) == {"schema", "chat", "sha256"}
    assert [row["role"] for row in payload["chat"]["messages"]] == ["user", "user", "assistant"]
    raw = path.read_text()
    for private in (sk, supplied, workspace, "private-session", "secret with spaces", "fixture-key-material",
                    "fixture-credential-value", "private model reasoning", "private intermediate", "private assembly",
                    "pending prompt", "archived prompt", "foreign prompt"):
        assert private not in raw
    assert "Original question" in raw and "Correction includes [REDACTED]" in raw and "Final reply" in raw
    assert runner.invoke(app, args).exit_code != 0
    assert path.read_text() == raw

    payload["chat"]["messages"][-1]["timestamp"] = "2000-01-02T00:00:00Z"
    payload.pop("sha256")
    payload["sha256"] = _checksum(payload)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="synthetic timestamps"):
        read_archive(path)


@pytest.mark.parametrize(("schema", "image", "error"), [
    (IMAGE_SCHEMA, {"url": "https://example.invalid/image.png"}, "self-contained saved bytes"),
    (IMAGE_SCHEMA, {"data": "%%%", "media_type": "image/png"}, "saved image encoding is invalid"),
    (IMAGE_SCHEMA, {"data": "iVBORw0KGgo=", "media_type": "image/gif"}, "matching media type"),
    (SCHEMA, {"data": "iVBORw0KGgo=", "media_type": "image/png"}, "unsupported fields"),
])
def test_archive_image_schema_rejects_external_or_mismatched_attachments(tmp_path, schema, image, error):
    when = "2026-01-01T00:00:00Z"
    payload = {
        "schema": schema,
        "source": {"session": "fixture", "workspace_sha256": "a" * 64},
        "chat": {"llmcore_export_version": "1.0", "messages": [
            {"role": "user", "content": "Inspect this image.", "timestamp": when,
             "metadata": {"inline_images": [image]}},
            {"role": "assistant", "content": "Inspected.", "timestamp": when},
        ]},
    }
    payload["sha256"] = _checksum(payload)
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=error):
        read_archive(path)


def test_mixed_archive_accepts_darwin_dialogue_without_native_messages(tmp_path):
    exchange = {"engine": "darwin", "prompt": "Which ferry can sail?", "response": "The morning ferry can sail.",
                "asked_at": "2026-01-01T00:00:00+00:00", "answered_at": "2026-01-01T00:01:00+00:00"}
    payload = {
        "schema": MIXED_SCHEMA, "source": {"session": "fixture", "workspace_sha256": "a" * 64},
        "chat": {"llmcore_export_version": "1.0", "messages": []}, "dialogue": [exchange],
    }
    path = tmp_path / "dialogue.json"

    def write():
        path.write_text(json.dumps({**payload, "sha256": _checksum(payload)}))

    write()
    assert read_archive(path)["dialogue"] == [exchange]
    exchange["authority"] = {"execute": "always"}
    write()
    with pytest.raises(ValueError, match="Invalid settled exchange"):
        read_archive(path)
    exchange.pop("authority")
    exchange["engine"] = "lite"
    write()
    with pytest.raises(ValueError, match="requires settled Darwin dialogue"):
        read_archive(path)


def test_dialogue_image_archive_refuses_external_bytes_and_older_schema(tmp_path):
    exchange = {"engine": "darwin", "prompt": "Check the image.", "response": "The image is ready.",
                "asked_at": "2026-01-01T00:00:00+00:00", "answered_at": "2026-01-01T00:01:00+00:00",
                "images": [{"media_type": "image/png", "data": "iVBORw0KGgo="}]}
    payload = {"schema": DIALOGUE_IMAGE_SCHEMA, "source": {"session": "fixture", "workspace_sha256": "a" * 64},
               "chat": {"llmcore_export_version": "1.0", "messages": []}, "dialogue": [exchange]}
    path = tmp_path / "images.json"

    def write():
        path.write_text(json.dumps({**payload, "sha256": _checksum(payload)}))

    write()
    assert read_archive(path)["dialogue"] == [exchange]
    payload["schema"] = MIXED_SCHEMA
    write()
    with pytest.raises(ValueError, match="Invalid settled exchange"):
        read_archive(path)
    payload["schema"] = DIALOGUE_IMAGE_SCHEMA
    exchange["images"] = [{"url": "https://example.invalid/image.png"}]
    write()
    with pytest.raises(ValueError, match="self-contained saved bytes"):
        read_archive(path)


async def test_private_export_refuses_a_pending_turn_before_reading_native_history(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    pending = add_turn(journal, "pending", "Inspect the error.", workspace=str(tmp_path))
    monkeypatch.setattr("wairu.sessions.portable.default_journal", lambda: journal)
    client = SimpleNamespace(supports_portable_session_imports=True, export_session=AsyncMock())
    target = tmp_path / "pending.json"
    with pytest.raises(ValueError, match=f"pending turn {pending}"):
        await export_archive(client, "pending", tmp_path, target)
    client.export_session.assert_not_awaited()
    assert not target.exists()


async def test_private_export_stops_if_the_archive_continuation_changes(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr("wairu.sessions.portable.default_journal", lambda: journal)

    async def export(*args, **kwargs):
        turn = JournalWriter(journal, str(tmp_path), "original", "coding", uuid4().hex)
        await turn.record("archive", "turn.archived", {"source_session": "original", "destination_session": "next"})
        return {"llmcore_export_version": "1.0", "messages": []}

    target = tmp_path / "stale.json"
    client = SimpleNamespace(supports_portable_session_imports=True, export_session=export)
    with pytest.raises(ValueError, match="moved to an archived continuation"):
        await export_archive(client, "original", tmp_path, target)
    assert not target.exists()
