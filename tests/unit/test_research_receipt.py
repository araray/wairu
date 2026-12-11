"""Exercise portable evidence through the offline verifier and CLI."""

import json
import stat
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.sessions.journal import contract_bytes
from wairu.sessions.research_receipt import (
    ResearchEvidence,
    observation_digest,
    verify_research_receipt,
)


def _save(path, original):
    passage = "The first documented observation."
    digest = sha256(original.read_bytes()).hexdigest()
    evidence = ResearchEvidence()
    hit = {
        "source_id": "src-fixture",
        "url": str(original),
        "chunk_id": "doc:text:1",
        "content": passage,
        "provenance": {
            "status": "current", "source_sha256": digest, "source_bytes": original.stat().st_size,
            "document_id": "pdf:fixture", "format": "pdf", "observed_at": "2026-11-24T12:00:00+00:00",
            "pages": [3, 4], "excerpt_sha256": observation_digest(passage), "retrieval_method": "hybrid",
        },
    }
    evidence.observe("search", "first observation", [hit, hit])
    saved = evidence.save(path, "private-session-id")
    with pytest.raises(FileExistsError):
        evidence.save(path, "another-session-id")
    assert saved["count"] == 1
    return saved["sha256"], digest


def test_verify_research_cli_checks_exact_revision_and_keeps_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = tmp_path / "edition.pdf"
    original.write_bytes(b"pdf bytes")
    receipt = tmp_path / "receipt.json"
    expected, digest = _save(receipt, original)
    assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
    assert str(tmp_path) not in receipt.read_text() and "private-session-id" not in receipt.read_text()
    runner = CliRunner()

    def verify(*opts):
        return runner.invoke(app, ["verify-research", str(receipt), "--expect", expected, *opts])

    historical = verify()
    assert historical.exit_code == 0, historical.output
    assert json.loads(historical.output)["source_checks"] == [{"source_sha256": digest, "status": "not_supplied"}]
    checked = verify("--source", f"{digest}={original}")
    assert checked.exit_code == 0, checked.output
    assert json.loads(checked.output)["source_verified"]

    original.write_bytes(b"PDF bytes")
    changed = verify("--source", f"{digest}={original}")
    assert changed.exit_code == 1
    report = json.loads(changed.output)
    assert report["status"] == "source_mismatch" and not report["source_verified"]
    assert report["source_checks"] == [{"source_sha256": digest, "status": "stale"}]
    assert report["passages"][0]["excerpt"] == "The first documented observation."
    assert report["passages"][0]["pages"] == [3, 4]
    original.unlink()
    missing = verify("--source", f"{digest}={original}")
    assert missing.exit_code == 1
    assert json.loads(missing.output)["source_checks"][0]["status"] == "missing"


def test_receipt_validates_archive_digest_and_embedded_excerpt(tmp_path):
    original = tmp_path / "edition.pdf"
    original.write_bytes(b"pdf bytes")
    receipt = tmp_path / "receipt.json"
    expected, _ = _save(receipt, original)
    payload = json.loads(receipt.read_bytes())
    payload["passages"][0]["excerpt"] = "Changed passage"
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_research_receipt(receipt)

    payload.pop("sha256")
    payload["sha256"] = "sha256:" + sha256(contract_bytes(payload)).hexdigest()
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="excerpt digest mismatch"):
        verify_research_receipt(receipt)
    with pytest.raises(ValueError, match="expected digest"):
        verify_research_receipt(receipt, expect=expected)


def test_research_cli_forwards_explicit_evidence_path(tmp_path, monkeypatch):
    from wairu.cli.commands import research

    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(research, "fly_command", lambda **kwargs: calls.append(kwargs))
    result = CliRunner().invoke(app, [
        "research", "Research question", "--depth", "shallow",
        "--evidence-output", "observations.json", "--output", "report.md",
    ])
    assert result.exit_code == 0, result.output
    assert calls[0]["evidence_output"] == tmp_path / "observations.json"
    assert calls[0]["final_output_path"] == Path("report.md")
    same_destination = CliRunner().invoke(app, [
        "research", "Research question", "--evidence-output", "report.md", "--output", "./report.md",
    ])
    assert same_destination.exit_code == 2 and len(calls) == 1
