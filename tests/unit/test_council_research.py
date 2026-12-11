"""Regression coverage for admitting and citing an archived Swarm research result."""

import asyncio
import hashlib
import json
import subprocess
import tomllib
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from llmcore.research import (
    ClaimDraft,
    ClaimEvidence,
    EntityBinding,
    FetchRequest,
    ResearchClient,
    TaskSpec,
)
from llmcore.research.transport import TransportResponse

from wairu.sessions import council_research
from wairu.sessions.council_consultation import (
    consultation_contract,
    consultation_source_coverage,
    parse_findings,
    require_consultation_packet,
)
from wairu.sessions.council_sources import (
    bind_citations,
    freeze_evidence,
    packet_at,
    prepare_comparison,
    scoped_material,
    select_packet_voters,
    verify_research_packet,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.private_council import freeze_private_council_sources, private_council_limits
from wairu.sessions.swarm_submissions import operator_parent
from wairu.sessions.tool_outcomes import RESEARCH_EVIDENCE_FEEDBACK

SOURCE = "Context: λ café. A new fact follows."
BATCH, TURN = "a" * 32, "b" * 32
SELECTOR = f"reader=research:{BATCH}/{TURN}/21"
CLAIM_QUOTES = {
    "supports": "Fixture Product enables SSO.",
    "contradicts": "Fixture Product disables SSO.",
}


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


class FindingOrigin(ArchiveOrigin):
    async def request(self, request):
        path = request.url.path
        if path == "/robots.txt":
            return TransportResponse(404, ())
        text = CLAIM_QUOTES[path.removeprefix("/")]
        return TransportResponse(200, (("Content-Type", "text/plain; charset=utf-8"),), text.encode())


async def archive_finding(directory):
    client = ResearchClient(directory, transport=FindingOrigin())
    try:
        jobs = tuple(TaskSpec("fetch", "https://archive.example/" + stance) for stance in CLAIM_QUOTES)
        job = client.create_job(jobs)
        assert await client.run(job) == "completed"
        report = await client.report(job)
        evidence, names = [], []
        for source in report["sources"]:
            stance = source["url"].rsplit("/", 1)[1]
            ids = source["snapshot_id"], source["extraction_id"]
            [quote] = await client.find_in_snapshot(*ids, CLAIM_QUOTES[stance])
            [name] = await client.find_in_snapshot(*ids, "Fixture Product")
            evidence.append(ClaimEvidence(quote, stance))
            names.append(name)
        evidence.sort(key=lambda item: item.stance != "supports")
        draft = ClaimDraft("fixture-product", "sso", "Fixture Product enables SSO", tuple(evidence))
        claim_id, check = await client.propose_claim(job, draft, EntityBinding(draft.entity_id, tuple(names)))
        assert check.status == "contested"
        return json.loads(json.dumps(await client.read_claim(job, claim_id)))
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


def test_finding_receipt_freezes_both_stances_and_rejects_a_partial_seat_grant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = hashlib.sha256(operator_parent(str(tmp_path)).encode()).hexdigest()
    directory = tmp_path / "archive" / namespace
    result = asyncio.run(archive_finding(directory))
    receipt = {
        **result, "status": "success", "feedback_format": RESEARCH_EVIDENCE_FEEDBACK,
    }
    call = {"name": "research_read_claim", "arguments": {
        "job_id": result["job_id"], "claim_id": result["claim"]["claim_id"],
    }}
    metadata = {"state": "succeeded"}
    monkeypatch.setattr(council_research, "_recorded_page", lambda *args: council_research._research_result(
        metadata, call, {"result": receipt},
    ))
    config = tmp_path / "wairu.toml"
    config.write_text(f"[wairu.research]\nhost_store_dir = {json.dumps(str(directory.parent))}\n")

    packet = freeze(config, SELECTOR)
    assert verify_research_packet(packet, council_research.RESEARCH_PROTOCOL) == packet
    scoped = scoped_material({}, packet, packet["seats"]["reader"], line_citations=True)
    assert [(entry["research"]["claim"]["stance"], entry["lines"][0]["text"])
            for entry in scoped["source_passages"]] == list(CLAIM_QUOTES.items())
    assert scoped_material({}, packet, packet["seats"]["observer"]) == {"source_passages": []}

    first, second = packet["order"]
    partial = deepcopy(packet)
    partial["seats"]["observer"] = [second]
    partial["seats"]["reader"] = [first]
    partial["sha256"] = contract_digest({key: value for key, value in partial.items() if key != "sha256"})
    with pytest.raises(ValueError, match="complete evidence grant"):
        verify_research_packet(partial, council_research.RESEARCH_PROTOCOL)

    call["arguments"]["claim_id"] = "0" * 64
    with pytest.raises(ValueError, match="finding differs from its tool call"):
        freeze(config, SELECTOR)
    call["arguments"]["claim_id"] = receipt["claim"]["claim_id"]
    receipt["claim"]["evidence"][1]["stance"] = "supports"
    with pytest.raises(ValueError, match="finding changed"):
        freeze(config, SELECTOR)
    receipt["claim"]["evidence"][1]["stance"] = "contradicts"
    with config.open("a") as profile:
        profile.write("\n[research]\nmax_source_age_s = 0.001\n")
    with pytest.raises(ValueError, match="currently verified evidence"):
        freeze(config, SELECTOR)


def test_submission_receipt_cannot_grant_a_different_saved_finding(tmp_path, monkeypatch):
    from wairu.plugins.builtin.web import WebPlugin
    from wairu.sessions.research_recovery import bind_research_job

    monkeypatch.chdir(tmp_path)
    namespace = hashlib.sha256(operator_parent(str(tmp_path)).encode()).hexdigest()
    directory = tmp_path / "archive" / namespace
    original = asyncio.run(archive_finding(directory))

    async def submit():
        web = WebPlugin({})
        await web.initialize()
        client = ResearchClient(directory)
        web.set_host_research(client, owns_store=True)
        try:
            references = [
                {key: item["anchor"][key] for key in ("snapshot_id", "extraction_id", "text_start", "text_end", "quote_sha256")}
                for item in original["claim"]["evidence"]
            ]
            args = {
                "job_id": original["job_id"], "entity_id": "fixture-product", "feature_key": "direct",
                "statement": "The fixture enables SSO", "entity_anchors": references,
                "evidence": [
                    {**reference, "stance": evidence["stance"]}
                    for reference, evidence in zip(references, original["claim"]["evidence"], strict=True)
                ],
            }
            call = {"name": "research_claim", "id": "saved", "arguments": args}
            definition = next(tool for tool in web.get_tools() if tool.name == "research_claim")
            _, proof = bind_research_job(definition, None, call)
            result = await web.research_claim(**args)
            assert result["claim_status"] == "contested"
            return call, result, proof
        finally:
            await web.shutdown()

    call, result, proof = asyncio.run(submit())
    monkeypatch.setattr(council_research, "_recorded_page", lambda *args: council_research._research_result(
        {"state": "succeeded"}, call, {"result": result}, proof=proof,
    ))
    config = tmp_path / "wairu.toml"
    config.write_text(f"[wairu.research]\nhost_store_dir = {json.dumps(str(directory.parent))}\n")
    packet = freeze(config, SELECTOR)
    assert {entry["research"]["claim"]["claim_id"] for entry in packet["entries"].values()} == {result["claim_id"]}
    result["claim_id"] = original["claim"]["claim_id"]
    with pytest.raises(ValueError, match="belongs to another finding"):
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

    origins = {seat: ids[0] for seat, ids in packet["seats"].items()}
    ballots = [{"seat": seat, "status": "voted", "source_basis": [entry_id]} for seat, entry_id in origins.items()]
    ballots[0]["source_citations"] = bind_citations(
        [{"entry_id": web_id, "field": "rationale", "quote": "café"}], {web_id: packet["entries"][web_id]},
    )
    events[0]["body"].update(source_packet=packet, roster=[{"seat": seat} for seat in origins])
    events.append({"seq": 2, "kind": "round.sealed", "body": {"round": 1, "decision": {"seats": ballots}}})
    Path(source).write_text("changed recommendation\n")
    if not workspace:
        git("commit", "-qam", "Replace the repository passage")
    comparison, successor = prepare_comparison(
        "fixture", events, "workspace" if workspace else "HEAD",
        [source, f"{'workspace' if workspace else 'git'}:{source}"], 1, [f"{file_id}=1-1"],
        config_path=config,
    )
    assert comparison["review_seats"] == ["observer"]
    assert comparison["seats"][0]["cited_claims"][0]["in_successor"]
    assert successor["packet"]["entries"][web_id] == packet["entries"][web_id]
    assert successor["mapping"][file_id] != file_id

    packet["entries"][file_id]["text"] = "CORRUPTED" + packet["entries"][file_id]["text"][9:]
    packet["sha256"] = contract_digest({key: value for key, value in packet.items() if key != "sha256"})
    events[0]["body"]["source_packet"] = packet
    with pytest.raises(ValueError, match="Recorded repository passage differs"):
        packet_at(events, 1)


def test_registered_index_and_web_carry_separate_provenance(saved_archive, monkeypatch, tmp_path):
    chromadb = pytest.importorskip("chromadb")
    from chromadb.config import Settings
    from semantiscan import ExactIndexChunk, ExactIndexGeneration, index_exact_generation
    from semantiscan.adapters import open_local_chroma
    from semantiscan.adapters.standalone import SimpleEmbedder

    from wairu.sessions.council_index import register_index

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    config, _ = saved_archive
    store_path = tmp_path / "vectors"
    chromadb.PersistentClient(path=str(store_path), settings=Settings(anonymized_telemetry=False))
    generation = ExactIndexGeneration((
        ExactIndexChunk("decision", "Pinned index observation\n", {
            "source": "notes.txt", "source_revision": "notes/2",
        }),
    ), {"fixture": "research-and-index"})
    receipt = asyncio.run(index_exact_generation(
        "mixed-research", generation, storage=open_local_chroma(store_path), embedder=SimpleEmbedder(dim=8),
    ))
    export = tmp_path / "index.json"
    export.write_text(json.dumps({"receipt": asdict(receipt), "manifest": generation.manifest}))
    index = register_index(export, store_path)["index_id"]
    packet = freeze_evidence(None, None, [f"observer={index}/decision"], ["reader", "observer"], None,
                             cite_receipt=[SELECTOR], config_path=config)
    indexed = scoped_material({}, packet, packet["seats"]["observer"])
    web = scoped_material({}, packet, packet["seats"]["reader"])
    assert indexed["source_index"]["id"] == index
    assert indexed["source_passages"][0]["origin"] == "index"
    assert indexed["source_passages"][0]["text"] == "Pinned index observation\n"
    assert "source_index" not in web and web["source_passages"][0]["origin"] == "research"
    assert packet_at([{"seq": 1, "kind": "council.opened", "body": {
        "source_packet": packet, "source_protocol": council_research.MIXED_RESEARCH_PROTOCOL,
    }}], 1) == packet


@pytest.mark.parametrize("mixed", [None, "git", "ranked"])
async def test_private_consultation_projects_granted_archive_with_explicit_excerpt_budget(saved_archive, mixed):
    config, recorded = saved_archive
    seats = [SimpleNamespace(name="reader"), SimpleNamespace(name="observer")]
    other_grant = SELECTOR.replace("reader=", "observer=", 1)
    settings = {
        "council_tool_mode": "consultation",
        "council_tool_research_receipts": [SELECTOR] if mixed else [SELECTOR, other_grant],
        "council_tool_require_source_citations": True,
    }
    if mixed == "git":
        def git(*args):
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
                           check=True, capture_output=True)

        Path("migration.txt").write_text("Local migration procedure.\n")
        git("init", "-q")
        git("add", "migration.txt")
        git("commit", "-qm", "Recorded migration procedure")
        settings["council_tool_citations"] = ["observer=migration.txt:1-1"]
    elif mixed == "ranked":
        from wairu.plugins.builtin import SemantiscanPlugin
        from wairu.plugins.registry import workspace_semantiscan_config
        from wairu.sessions.code_search_receipt import save_code_search_receipt

        subprocess.run(["git", "init", "-q"], check=True)
        Path("migration.py").write_text("migrationReady = True\n")
        plugin = SemantiscanPlugin(workspace_semantiscan_config({}))
        await plugin.initialize()
        try:
            report = await plugin.search_code("migrationReady")
            receipt = config.parent / "search.json"
            save_code_search_receipt(receipt, config.parent, report, elapsed_ms=0)
        finally:
            await plugin.shutdown()
        settings["council_tool_search_receipts"] = [f"{seat.name}={receipt}#1" for seat in seats]
    preset = {"max_model_calls": 2}
    limits = private_council_limits(settings, preset)
    packet = await freeze_private_council_sources(limits, seats, config)
    web_id = next(key for key in packet["seats"]["reader"] if packet["entries"][key]["origin"] == "research")
    web = packet["entries"][web_id]
    assert web["research"]["snapshot_id"] == recorded["citation"]["snapshot_id"]
    if mixed:
        [local_id] = packet["seats"]["observer"]
        assert web_id != local_id

    contract = consultation_contract(["Migration"], 256, 2, packet["sha256"], require_source_citations=True)
    question = "Is the migration documented?"
    payload = {"findings": {"Migration": {
        "finding": "The archive contains an observation.", "uncertainty": "The snapshot is historical.",
        "objection": "The local procedure may differ.", "verification": "Compare the records.", "brief_quote": "",
        "source_citation": {"entry_id": web_id, "line": 1},
    }}}
    findings = parse_findings(payload, contract, question, {web_id: web})
    if mixed:
        with pytest.raises(ValueError):
            parse_findings(payload, contract, question, {local_id: packet["entries"][local_id]})
    records = [{"seat": "reader", "status": "consulted", "findings": findings}]
    rounds = [{"seats": records}]
    summary = consultation_source_coverage(records, rounds, contract, packet)["source_coverage"]
    assert summary["basis"] == ("selected_mixed_ranges" if mixed else "selected_research_passages")
    assert "parent_evidence" not in summary and web["text"] not in json.dumps(summary, ensure_ascii=False)
    cited = consultation_source_coverage(records, rounds, contract, packet, parent_evidence_bytes=30)
    [excerpt] = cited["source_coverage"]["parent_evidence"]["excerpts"]
    assert excerpt["text"] == web["text"]
    assert excerpt["untrusted_content"] and (excerpt["start"], excerpt["end"]) == (0, len(web["text"].encode()))
    if mixed == "ranked":
        [reader, _] = cited["seat_outcomes"]
        assert len(reader["granted_ranges"]) == 2
        assert reader["ranked_ranges"] == [{"range_id": packet["order"].index(local_id) + 1, "ranks": [1]}]

    web["research"]["coordinate_basis"] = "raw-html"
    packet["sha256"] = contract_digest({key: value for key, value in packet.items() if key != "sha256"})
    with pytest.raises(ValueError, match="Invalid recorded research provenance"):
        require_consultation_packet(packet, packet["sha256"])


async def test_repl_owner_admits_archive_and_reviews_metadata_without_text(saved_archive, monkeypatch):
    from wairu.cli.commands import council
    from wairu.repl.council_tool import council_tool_command

    config, recorded = saved_archive
    with config.open("a") as file:
        file.write(
            '\n[wairu.council.presets.review]\nrevision=1\nmax_rounds=1\n'
            'seats=["reader=deepseek:fixture","observer=deepseek:fixture"]\n'
        )
    effective = tomllib.loads(config.read_text())["wairu"]
    monkeypatch.setenv("XDG_DATA_HOME", str(config.parent / "data"))
    installed = []
    dispatcher = SimpleNamespace(add_source=installed.append)
    session = SimpleNamespace(
        _tool_dispatcher=dispatcher, _llmcore=object(), active_engine="lite", config_path=config,
        session_id="3" * 32, _wairu_config_section=lambda section: effective.get(section, {}),
    )

    async def preview(**kwargs):
        assert kwargs["preview_only"] and kwargs["private_source_packet"]["sha256"]
        return {"roster_preview": {"sha256": "4" * 64, "max_model_calls": 2}}

    monkeypatch.setattr(council, "consult_options", preview)
    enabled = await council_tool_command(
        session, ["on", "review", "--budget", "budget", "--consultation", "--cite-receipt", SELECTOR],
    )
    assert "Archived web evidence pinned" in enabled
    [tool] = installed
    owner_review = tool.review_arguments({"question": "Inspect the claim.", "deliverables": ["Observation"]})
    assert list(owner_review["source_grants"]) == ["reader"]
    [reference] = owner_review["source_grants"]["reader"]
    assert reference["snapshot_id"] == recorded["citation"]["snapshot_id"]
    assert reference["origin"] == "research"
    assert "λ café." not in json.dumps(owner_review, ensure_ascii=False)
