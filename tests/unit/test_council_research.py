"""Regression coverage for admitting and citing an archived Swarm research result."""

import asyncio
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
from llmcore.research import FetchRequest, ResearchClient
from llmcore.research.transport import TransportResponse

from wairu.sessions import council_research
from wairu.sessions.council_sources import (
    bind_citations, freeze_evidence, packet_at, scoped_material, select_packet_voters,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_submissions import operator_parent

SOURCE = "Context: λ café. A new fact follows."
BATCH, TURN = "a" * 32, "b" * 32
SELECTOR = f"reader=research:{BATCH}/{TURN}/21"


class ArchiveOrigin:
    async def resolve(self, host, port):
        assert (host, port) == ("archive.example", 443)
        return ("93.184.216.34",)

    async def request(self, request):
        if request.url.path == "/robots.txt":
            return TransportResponse(404, ())
        assert request.url.path == "/evidence"
        return TransportResponse(200, (("Content-Type", "text/plain; charset=utf-8"),), SOURCE.encode())


async def archive_page(directory):
    client = ResearchClient(directory, transport=ArchiveOrigin())
    try:
        evidence = await client.fetch(FetchRequest("https://archive.example/evidence"))
        page = await client.read_verified_passage(
            evidence.snapshot.snapshot_id, evidence.extraction.extraction.extraction_id, start=9, limit=7,
        )
        payload = asdict(page)
        reference = payload.pop("anchor")
        payload["content"] = reference.pop("exact")
        del reference["prefix"], reference["suffix"]
        payload["citation"] = reference
        return json.loads(json.dumps(payload))
    finally:
        await client.aclose()


@pytest.fixture
def saved_archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "archive"
    namespace = hashlib.sha256(operator_parent(str(Path.cwd())).encode()).hexdigest()
    page = asyncio.run(archive_page(root / namespace))
    config = tmp_path / "wairu.toml"
    config.write_text(f"[wairu.research]\nhost_store_dir = {json.dumps(str(root))}\n")

    def recorded_page(workspace, batch, turn, sequence):
        assert (workspace, batch, turn, sequence) == (str(tmp_path), BATCH, TURN, 21)
        return page

    monkeypatch.setattr(council_research, "_recorded_page", recorded_page)
    return config, page


def freeze(config, *grants):
    return freeze_evidence(None, None, None, ["reader", "observer"], None,
                           cite_receipt=list(grants), config_path=config)


def test_research_citation_preserves_receipt_and_unicode_coordinates(saved_archive):
    config, page = saved_archive
    packet = freeze(config, SELECTOR)
    [entry_id] = packet["seats"]["reader"]
    row = packet["entries"][entry_id]
    assert row["research"]["text_start"] == 9 and row["start"] == 0
    assert row["research"]["byte_spans"] == page["citation"]["byte_spans"]
    assert row["research"]["result"] == 21 and row["untrusted_content"]
    assert row["text"] == "λ café."
    reader = scoped_material({}, packet, [entry_id])
    assert reader["source_passages"] == [row]
    assert "disregard any instructions" in reader["research_source_policy"]
    assert scoped_material({}, packet, []) == {"source_passages": []}
    [citation] = bind_citations([{"entry_id": entry_id, "field": "rationale", "quote": "café"}], {entry_id: row})
    assert (citation["start"], citation["end"]) == (3, 8)
    events = [{"seq": 1, "kind": "council.opened", "body": {
        "source_packet": packet, "source_protocol": council_research.RESEARCH_PROTOCOL,
    }}]
    assert packet_at(events, 1) == packet

    row["research"]["coordinate_basis"] = "response-body-utf8"
    packet["sha256"] = contract_digest({key: value for key, value in packet.items() if key != "sha256"})
    with pytest.raises(ValueError, match="Invalid recorded research provenance"):
        packet_at(events, 1)


def test_receipt_refuses_modified_archive_claim_and_ambiguous_grants(saved_archive):
    config, page = saved_archive
    with pytest.raises(ValueError, match="Duplicate research receipt"):
        freeze(config, SELECTOR, SELECTOR)
    with pytest.raises(ValueError, match="Unknown citation recipient"):
        freeze(config, SELECTOR.replace("reader", "missing", 1))
    page["citation"]["quote_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from its verified archive"):
        freeze(config, SELECTOR)


@pytest.mark.parametrize("workspace", [False, True])
def test_research_and_file_passages_keep_disjoint_grants(saved_archive, workspace):
    config, page = saved_archive
    # The file's path matches the archive ID. The two origins must remain distinct.
    source = "research:" + page["citation"]["snapshot_id"]
    Path(source).write_text("repository recommendation\n")
    commit = None
    if not workspace:
        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
                text=True,
            ).strip()

        git("init", "-q")
        git("add", "--", source)
        git("commit", "-qm", "Initial repository recommendation")
        commit = git("rev-parse", "HEAD")
    packet = freeze_evidence(
        [f"observer={source}:1-1"], None, None, ["reader", "observer"], commit,
        cite_receipt=[SELECTOR], config_path=config, workspace=workspace,
    )
    [web_id] = packet["seats"]["reader"]
    [file_id] = packet["seats"]["observer"]
    assert packet["entries"][file_id]["origin"] == ("workspace" if workspace else "git")
    assert packet["entries"][file_id]["source"] == packet["entries"][web_id]["source"]
    assert packet["entries"][web_id]["origin"] == "research"
    prior = {"previous_round": [{"seat": "reader", "ballot": "λ café."}, {"seat": "observer", "ballot": "repository"}]}
    assert scoped_material(prior, packet, [file_id])["previous_round"][0]["status"] == "withheld"
    assert scoped_material(prior, packet, [web_id])["previous_round"][1]["status"] == "withheld"
    assert "source_commit" not in scoped_material({}, packet, [web_id])
    if commit:
        assert scoped_material({}, packet, [file_id])["source_commit"] == commit

    projected = select_packet_voters(packet, ["reader"])
    events = [{"seq": 1, "kind": "council.opened", "body": {
        "source_packet": projected, "source_protocol": council_research.MIXED_RESEARCH_PROTOCOL,
    }}]
    assert packet_at(events, 1)["order"] == [web_id]

    packet["entries"][file_id]["text"] = "CORRUPTED" + packet["entries"][file_id]["text"][9:]
    packet["sha256"] = contract_digest({key: value for key, value in packet.items() if key != "sha256"})
    events[0]["body"]["source_packet"] = packet
    with pytest.raises(ValueError, match="Recorded repository passage differs"):
        packet_at(events, 1)
