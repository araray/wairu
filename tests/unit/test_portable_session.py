"""Check the redacted archive's trust boundary with recorded session data."""

import json
import stat

import pytest
from typer.testing import CliRunner

from tests.unit.test_session_history import add_turn
from wairu.cli.commands.session import app
from wairu.sessions.journal import SessionJournal
from wairu.sessions.portable import IMAGE_SCHEMA, REDACTED_SCHEMA, SCHEMA, _checksum, read_archive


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
