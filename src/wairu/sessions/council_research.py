"""Admit exact archived research read by a recorded Swarm worker."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.tool_outcomes import RESEARCH_EVIDENCE_FEEDBACK

RESEARCH_SCHEMA = "wairu.council.research-passages.v1"
RESEARCH_PROTOCOL = 17
MIXED_RESEARCH_PROTOCOL = 18
RESEARCH_SELECTOR = "SEAT=research:BATCH/TURN/RESULT"
CONVERSATION_RESEARCH_SELECTOR = "SEAT=research:session/TURN/RESULT"
CONVERSATION_SWARM_RESEARCH_SELECTOR = "SEAT=research:session/BATCH/TURN/RESULT"
RESEARCH_RECEIPT_TOOLS = frozenset({"research_read", "research_read_claim", "research_claim"})
_HASH = re.compile(r"[0-9a-f]{64}")
_JOB = re.compile(r"[0-9a-f]{32}")
_LIMIT = 65_536


def _digest(value):
    return isinstance(value, str) and bool(_HASH.fullmatch(value))


def _range(start, end):
    return type(start) is int and type(end) is int and 0 <= start < end < 2**53


def research_receipt(spec):
    return spec.partition("=")[2].startswith("research:")


def research_protocol(packet):
    if isinstance(packet, dict):
        if packet.get("research") is True:
            return MIXED_RESEARCH_PROTOCOL
        if packet.get("schema") == RESEARCH_SCHEMA:
            return RESEARCH_PROTOCOL
    return None


def research_passage_reference(entry):
    """Compact provenance without the archived passage or private Swarm address."""
    proof = entry["research"]
    return {
        "origin": "research",
        "snapshot_id": proof["snapshot_id"],
        "extraction_id": proof["extraction_id"],
        "coordinate_basis": proof["coordinate_basis"],
        "extraction_text_start": proof["text_start"],
        "extraction_text_end": proof["text_end"],
        **({"claim_id": claim["claim_id"], "claim_status": claim["status"], "stance": claim["stance"]}
           if (claim := proof.get("claim")) else {}),
        **({"receipt_scope": "conversation"} if "conversation_sha256" in proof else {}),
    }


def _coordinate(address):
    parts = address.removeprefix("research:").split("/")
    if len(parts) == 4 and parts[0] == "session":
        _, worker_batch, turn, sequence = parts
        scope = f"session/{UUID(worker_batch).hex}"
    else:
        batch, turn, sequence = parts
        scope = "session" if batch == "session" else UUID(batch).hex
    if not re.fullmatch(r"[1-9][0-9]{0,18}", sequence) or int(sequence) >= 2**63:
        raise ValueError("Invalid result sequence")
    return scope, UUID(turn).hex, int(sequence)


def conversation_research_digest(conversation):
    return contract_digest({"conversation": conversation})


def _recorded_page(workspace, batch, turn_id, sequence, *, conversation=None):
    from wairu.sessions.journal import UninitializedJournal
    from wairu.sessions.swarm_timeline import (
        require_worker_result_admission,
        resolve_worker_tool_turn_in,
    )
    from wairu.sessions.tool_inventory_receipts import verified_tool_result_in

    try:
        journal = default_journal()
        with journal.transaction() as db:
            db.execute("BEGIN")
            turn, starts = resolve_worker_tool_turn_in(
                journal, db, workspace, batch, turn_id, research_conversation=conversation,
            )
            if conversation is None and not operator_research_batch(db, workspace, batch):
                raise ValueError("Select a research result from an operator Swarm in this workspace.")
            metadata, step, call, result = verified_tool_result_in(db, turn, sequence)
            require_worker_result_admission(db, turn, starts, sequence)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded Swarm journal in this workspace.") from None
    return _research_result(metadata, call, result, proof=turn.effects.get(turn.call_key(step, call["id"]), {}).get("proof"))


def operator_research_batch(db, workspace, batch):
    from wairu.sessions.swarm_submissions import operator_parent

    owner = db.execute("SELECT parent FROM streams WHERE id=?", (batch,)).fetchone()
    return owner is not None and owner["parent"] == operator_parent(workspace)


def require_conversation_swarm_research(db, owner, manifest, conversation):
    """Anchor a private source to its exact recorded foreground Swarm call."""
    from wairu.sessions.conversation_index import conversation_parent
    from wairu.sessions.swarm_parent import coding_parent_start

    effect = manifest.get("parent_effect")
    if (not conversation or owner.parent != conversation or not isinstance(effect, dict)
            or not isinstance(effect.get("turn"), str) or {"goal", "workflow", "root_batch"} & effect.keys()
            or conversation_parent(db, owner.workspace, effect["turn"]) != conversation):
        raise ValueError("Select a recorded Swarm launched by this conversation.")
    coding_parent_start(db, owner, effect, opened=manifest)


def _recorded_conversation_page(workspace, conversation, turn_id, sequence):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.conversation_index import INTERACTIVE_TURN
    from wairu.sessions.journal import UninitializedJournal
    from wairu.sessions.tool_inventory_receipts import verified_tool_result_in

    try:
        journal = default_journal()
        with journal.transaction() as db:
            db.execute("BEGIN")
            row = db.execute(f"""
                SELECT s.id FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                WHERE s.id=? AND s.workspace=? AND s.category='coding' AND s.parent=? AND {INTERACTIVE_TURN}
            """, (turn_id, workspace, conversation)).fetchone()
            if row is None:
                raise ValueError("No matching recorded research turn in this conversation and workspace.")
            turn = CodingReceipts(journal, workspace, turn_id, parent=conversation)
            metadata, step, call, result = verified_tool_result_in(db, turn, sequence)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded journal for this conversation.") from None
    return _research_result(metadata, call, result, proof=turn.effects.get(turn.call_key(step, call["id"]), {}).get("proof"))


def _research_result(metadata, call, result, *, proof=None):
    page = result.get("result")
    if (call["name"] not in RESEARCH_RECEIPT_TOOLS or metadata["state"] != "succeeded"
            or not isinstance(page, dict)
            or page.get("status") != "success" or page.get("feedback_format") != RESEARCH_EVIDENCE_FEEDBACK):
        raise ValueError("Select a successful native research passage, finding read, or recorded finding submission.")
    if call["name"] == "research_claim":
        job_id = page.get("job_id")
        if (not isinstance(proof, dict) or not _digest(proof.get("research_job"))
                or not _digest(page.get("claim_id")) or not isinstance(job_id, str) or not _JOB.fullmatch(job_id)
                or call["arguments"].get("job_id") != job_id):
            raise ValueError("Select a bound research submission receipt or reopen the finding with research_read_claim.")
        from wairu.sessions.research_recovery import claim_request_id

        try:
            request_id = claim_request_id(**call["arguments"])
        except (TypeError, ValueError):
            raise ValueError("The recorded research submission differs from its tool call.") from None
        return {
            "job_id": job_id, "claim_id": page["claim_id"], "claim_request_id": request_id,
            "recorded_check": {
                "status": page.get("claim_status"), "issues": page.get("issues"), "entailment": page.get("entailment"),
            },
        }
    if call["name"] == "research_read_claim":
        claim, args = page.get("claim"), call["arguments"]
        if (not isinstance(claim, dict) or args.get("job_id") != page.get("job_id")
                or args.get("claim_id") != claim.get("claim_id")):
            raise ValueError("The recorded research finding differs from its tool call.")
        return page
    citation, args = page.get("citation"), call["arguments"]
    if ("claim" in page or not isinstance(citation, dict)
            or any(args.get(key) != citation.get(key) for key in ("snapshot_id", "extraction_id"))):
        raise ValueError("The recorded research result differs from its tool call.")
    if args.get("start", 0) != citation.get("text_start"):
        raise ValueError("The recorded research result differs from its tool call.")
    return page


def research_receipt_reference(metadata, call, result, proof):
    """Expose structured provenance without the source text or submission key."""
    try:
        page = _research_result(metadata, call, result, proof=proof)
    except ValueError:
        return None
    if "claim_request_id" in page or "claim" in page:
        claim = page.get("claim") or page
        status = page["recorded_check"]["status"] if "claim_request_id" in page else claim.get("status")
        if not _digest(claim.get("claim_id")) or not isinstance(page.get("job_id"), str) or not _JOB.fullmatch(page["job_id"]):
            return None
        if status not in ("supported", "contested", "unverified", "not_observed"):
            return None
        return {"kind": "finding", "job_id": page["job_id"], "claim_id": claim["claim_id"], "claim_status": status}
    citation = page["citation"]
    if (not all(_digest(citation.get(key)) for key in ("snapshot_id", "extraction_id", "quote_sha256"))
            or not _range(citation.get("text_start"), citation.get("text_end"))):
        return None
    return {"kind": "passage", **{
        key: citation[key] for key in ("snapshot_id", "extraction_id", "text_start", "text_end", "quote_sha256")
    }}


async def _confirm_passage(client, reference, text):
    start, end = reference.get("text_start"), reference.get("text_end")
    if (not _range(start, end) or not isinstance(text, str) or len(text) != end - start
            or not text.strip() or len(text.encode()) > _LIMIT
            or not all(_digest(reference.get(key)) for key in ("snapshot_id", "extraction_id", "quote_sha256"))):
        raise ValueError("The recorded research passage has invalid coordinates or size.")
    try:
        confirmed = await client.read_verified_passage(
            reference["snapshot_id"], reference["extraction_id"], start=start, limit=end - start,
        )
    except Exception as exc:
        raise ValueError("The recorded research passage could not be verified in its local archive.") from exc
    anchor = confirmed.anchor
    spans = reference.get("byte_spans")
    if (anchor.exact != text or anchor.text_end != end or anchor.quote_sha256 != reference["quote_sha256"]
            or not isinstance(spans, (list, tuple))
            or any(not isinstance(span, (list, tuple)) or len(span) != 2 or not _range(*span) for span in spans)
            or anchor.byte_spans != tuple(tuple(span) for span in spans)):
        raise ValueError("The recorded research passage differs from its verified archive.")
    return {
        "snapshot_id": anchor.snapshot_id, "extraction_id": anchor.extraction_id,
        "text_start": start, "text_end": end, "byte_spans": [list(span) for span in anchor.byte_spans],
        "body_sha256": confirmed.body_sha256, "text_sha256": confirmed.text_sha256,
        "source_truncated": confirmed.source_truncated,
    }


async def _verify_archive(directory, page, research_config):
    from llmcore.research import ResearchClient

    submitted = "claim_request_id" in page
    if not submitted and "claim" not in page:
        reference = page["citation"]
        start, end = reference.get("text_start"), reference.get("text_end")
        if not _range(start, end):
            raise ValueError("The recorded research passage has invalid coordinates or size.")
        client = ResearchClient(directory, passage_limit=end - start)
        try:
            text = page.get("content")
            anchor = await _confirm_passage(client, reference, text)
            if any(page.get(field) != anchor[field] for field in ("body_sha256", "text_sha256", "source_truncated")):
                raise ValueError("The recorded research passage differs from its verified archive.")
            return [(text, anchor)]
        finally:
            await client.aclose()

    claim, job_id = page if submitted else page["claim"], page.get("job_id")
    if (not isinstance(job_id, str) or not _JOB.fullmatch(job_id)
            or not isinstance(claim, dict) or not _digest(claim.get("claim_id"))):
        raise ValueError("The recorded research finding has an invalid job or claim id.")
    if not isinstance(research_config, dict):
        raise ValueError("Research verification settings must be a TOML table.")
    settings = {key: research_config[key] for key in ("max_quote_chars", "max_source_age_s", "passage_limit")
                if key in research_config}
    client = ResearchClient.from_config(directory, {"research": settings})
    try:
        if submitted:
            saved = await client.claim_submission(job_id, page["claim_request_id"])
            if saved is None or saved[0] != claim["claim_id"]:
                raise ValueError("The original research submission receipt is unavailable or belongs to another finding.")
            check = asdict(saved[1])
            expected = {key: check[key] for key in ("status", "issues", "entailment")}
            if contract_digest(expected) != contract_digest(page["recorded_check"]):
                raise ValueError("The recorded research result differs from the saved submission verdict.")
        try:
            current = await client.read_claim(job_id, claim["claim_id"])
        except Exception as exc:
            raise ValueError("The recorded research finding could not be verified in its local archive.") from exc
        if current["claim"]["status"] not in {"supported", "contested"}:
            raise ValueError("Select a research finding with currently verified evidence.")
        if not submitted and contract_digest(current["claim"]) != contract_digest(claim):
            raise ValueError("The recorded research finding changed. Read it again before citing it.")
        if submitted and current["claim"]["status"] != page["recorded_check"]["status"]:
            raise ValueError("The recorded research finding changed. Read it again before citing it.")
        claim = current["claim"]
        evidence = claim["evidence"]
        findings = []
        for position, item in enumerate(evidence):
            reference = item.get("anchor", item)
            text = reference["exact"]
            anchor = await _confirm_passage(client, reference, text)
            metadata = {
                **{key: claim[key] for key in ("claim_id", "status", "entity_id", "feature_key", "statement", "entailment")},
                "job_id": job_id, "stance": item.get("stance", "supports"),
                "position": position, "count": len(evidence),
            }
            findings.append((text, {**anchor, "claim": metadata}))
        return findings
    finally:
        await client.aclose()


def research_entries(specs, seats, config_path, *, stop=None, conversation=None):
    from wairu.config.resolver import resolve_config
    from wairu.sessions.council_sources import passage_type
    from wairu.sessions.swarm_submissions import operator_parent

    workspace = str(Path.cwd().resolve())
    config = resolve_config(config_path)
    _, store_dir = config.lookup(("wairu", "research", "host_store_dir"))
    research_config = config.values.get("research", {})
    if not isinstance(store_dir, str) or not store_dir:
        raise ValueError("Configure wairu.research.host_store_dir for the original research archive.")
    span_type = passage_type()
    entries, receipts = {}, {}
    grants = {seat: [] for seat in seats}
    for spec in specs:
        if stop is not None and stop.is_set():
            raise ValueError("Research evidence preparation was interrupted.")
        seat, _, address = spec.partition("=")
        if seat not in grants:
            raise ValueError(f"Unknown citation recipient {seat}")
        try:
            coordinate = _coordinate(address)
        except ValueError:
            allowed = RESEARCH_SELECTOR
            if conversation:
                allowed += f", {CONVERSATION_RESEARCH_SELECTOR}, or {CONVERSATION_SWARM_RESEARCH_SELECTOR}"
            raise ValueError(f"Use --cite-receipt {allowed}.") from None
        if coordinate not in receipts:
            scope, turn, result = coordinate
            if scope == "session" or scope.startswith("session/"):
                if not conversation:
                    raise ValueError("Conversation research requires an owner grant in the same recorded Lite session.")
                owner = conversation
                proof_scope = {"conversation_sha256": conversation_research_digest(conversation)}
                if scope == "session":
                    page = _recorded_conversation_page(workspace, conversation, turn, result)
                else:
                    batch = scope.removeprefix("session/")
                    proof_scope["batch"] = batch
                    page = _recorded_page(workspace, batch, turn, result, conversation=conversation)
            else:
                owner = operator_parent(workspace)
                proof_scope = {"batch": scope}
                page = _recorded_page(workspace, scope, turn, result)
            namespace = hashlib.sha256(owner.encode()).hexdigest()
            directory = Path(store_dir).expanduser() / namespace
            if not (directory / "snapshots.sqlite3").is_file():
                raise ValueError("The original research archive is unavailable.")
            entry_ids = []
            for text, anchor in asyncio.run(_verify_archive(directory, page, research_config)):
                span = span_type("research:" + anchor["snapshot_id"], anchor["extraction_id"], 0, len(text.encode()), text)
                proof = {**anchor, **proof_scope, "turn": turn, "result": result,
                         "coordinate_basis": "passage-utf8"}
                entry_id = contract_digest({"passage": span.entry_id, "research": proof})
                entries[entry_id] = {
                    "source": span.source, "revision": span.revision, "start": span.start, "end": span.end,
                    "text": span.text, "entry_id": entry_id, "content_sha256": span.content_sha256,
                    "origin": "research", "research": proof, "untrusted_content": True,
                }
                entry_ids.append(entry_id)
            receipts[coordinate] = entry_ids
        if set(receipts[coordinate]).intersection(grants[seat]):
            raise ValueError("Duplicate research receipt for the same seat.")
        grants[seat].extend(receipts[coordinate])
    return entries, grants


def verify_research_entry(entry, span):
    proof = entry.get("research", {})
    fields = {
        "snapshot_id", "extraction_id", "text_start", "text_end", "byte_spans", "body_sha256", "text_sha256",
        "source_truncated", "turn", "result", "coordinate_basis",
    }
    if isinstance(proof, dict) and "claim" in proof:
        fields.add("claim")
        _verify_claim_metadata(proof["claim"])
    if not isinstance(proof, dict) or proof.keys() not in (
        fields | {"batch"}, fields | {"conversation_sha256"}, fields | {"batch", "conversation_sha256"},
    ):
        raise ValueError("Invalid recorded research provenance.")
    if "batch" in proof and (not isinstance(proof["batch"], str) or not _JOB.fullmatch(proof["batch"])):
        raise ValueError("Invalid recorded research receipt.")
    if "conversation_sha256" in proof:
        if not _digest(proof["conversation_sha256"]):
            raise ValueError("Invalid recorded research conversation scope.")
        scope = f"session/{proof['batch']}" if "batch" in proof else "session"
    else:
        scope = proof["batch"]
    start, end, spans = proof["text_start"], proof["text_end"], proof["byte_spans"]
    try:
        coordinate = _coordinate(f"research:{scope}/{proof['turn']}/{proof['result']}")
    except ValueError:
        raise ValueError("Invalid recorded research receipt.") from None
    if (type(proof["result"]) is not int or coordinate != (scope, proof["turn"], proof["result"])
            or not all(_digest(proof[key]) for key in ("snapshot_id", "extraction_id", "body_sha256", "text_sha256"))
            or not _range(start, end) or end - start != len(span.text)
            or not isinstance(spans, list) or any(
                not isinstance(item, list) or len(item) != 2 or not _range(*item) for item in spans
            ) or proof["coordinate_basis"] != "passage-utf8" or type(proof["source_truncated"]) is not bool
            or span.start != 0 or span.source != "research:" + proof["snapshot_id"] or span.revision != proof["extraction_id"]
            or entry.get("untrusted_content") is not True or entry.get("content_sha256") != span.content_sha256
            or entry.get("entry_id") != contract_digest({"passage": span.entry_id, "research": proof})):
        raise ValueError("Invalid recorded research provenance.")


def _verify_claim_metadata(claim):
    fields = {
        "job_id", "claim_id", "status", "entity_id", "feature_key", "statement", "entailment",
        "stance", "position", "count",
    }
    if (not isinstance(claim, dict) or claim.keys() != fields
            or not isinstance(claim["job_id"], str) or not _JOB.fullmatch(claim["job_id"])
            or not _digest(claim["claim_id"]) or claim["status"] not in ("supported", "contested")
            or claim["entailment"] != "not_checked" or claim["stance"] not in ("supports", "contradicts", "context")
            or type(claim["position"]) is not int or type(claim["count"]) is not int
            or not 0 <= claim["position"] < claim["count"] <= _LIMIT
            or any(not isinstance(claim[key], str) or not claim[key].strip()
                   or len(claim[key].encode()) > _LIMIT for key in ("entity_id", "feature_key", "statement"))):
        raise ValueError("Invalid recorded research finding provenance.")


def verify_claim_grants(entries, grants):
    """A seat receiving one passage from a finding must receive its whole set."""
    for ids in grants.values():
        receipts = {}
        for entry_id in ids:
            proof = entries[entry_id].get("research", {})
            if claim := proof.get("claim"):
                scope = proof.get("batch"), proof.get("conversation_sha256")
                receipts.setdefault((*scope, proof["turn"], proof["result"]), []).append(claim)
        for claims in receipts.values():
            first = claims[0]
            metadata = {key: value for key, value in first.items() if key not in ("stance", "position")}
            stances = {claim["stance"] for claim in claims}
            if (len(claims) != first["count"]
                    or {claim["position"] for claim in claims} != set(range(len(claims)))
                    or any({key: value for key, value in claim.items() if key not in ("stance", "position")}
                           != metadata for claim in claims)
                    or "supports" not in stances
                    or ("contradicts" in stances) != (first["status"] == "contested")):
                raise ValueError("A Council research finding requires its complete evidence grant.")
