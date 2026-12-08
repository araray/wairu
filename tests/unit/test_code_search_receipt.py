"""Portable evidence retains only the authorized observed spans."""

import json
import shutil
import stat
import subprocess

import pytest

from wairu.plugins.builtin import SemantiscanPlugin
from wairu.plugins.registry import workspace_semantiscan_config
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.code_search_receipt import save_code_search_receipt, verify_code_search_receipt
from wairu.sessions.council_sources import freeze_evidence
from wairu.sessions.journal import contract_bytes


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "private-workspace"
    checkout.mkdir()
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return checkout


async def _search(query):
    plugin = SemantiscanPlugin(workspace_semantiscan_config({}))
    await plugin.initialize()
    return await plugin.search_code(query)


async def test_lexical_receipt_verifies_unicode_preview_in_moved_checkout(checkout, tmp_path):
    (checkout / "module.py").write_bytes(("é" * 750 + " exampleSymbol = 1\r\n").encode())
    report = await _search("exampleSymbol")
    assert report["results"][0]["content_offset"] > 0
    report["unrelated"] = "private provider data"
    receipt = tmp_path / "lookup.json"
    exported = save_code_search_receipt(receipt, checkout, report, elapsed_ms=17)
    assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
    assert str(checkout) not in receipt.read_text() and "private provider data" not in receipt.read_text()
    duplicate = tmp_path / "copied-checkout"
    shutil.copytree(checkout, duplicate)
    current = verify_code_search_receipt(receipt, expect=exported["sha256"], source_root=duplicate)
    assert current["source_verified"] and current["expected_digest_matched"]
    assert current["hits"][0]["match_columns"] == [751, 764]
    assert current["search"]["elapsed_ms"] == 17
    with (duplicate / "module.py").open("ab") as stream:
        stream.write(b"# another line\n")
    stale = verify_code_search_receipt(receipt, source_root=duplicate)
    assert stale["status"] == "source_mismatch"
    assert stale["source_checks"] == [{"rank": 1, "path": "module.py", "status": "stale"}]
    historical = verify_code_search_receipt(receipt)
    assert historical["source_verified"] is None and historical["expected_digest_matched"] is None
    assert historical["hits"][0]["excerpt"] == report["results"][0]["content"]


async def test_expected_digest_distinguishes_resealed_receipts_and_no_overwrite(checkout, tmp_path):
    (checkout / "module.py").write_text("countFiles = 1\n")
    result = await _search("countFiles")
    receipt = tmp_path / "lookup.json"
    saved = save_code_search_receipt(receipt, checkout, result, elapsed_ms=9)
    original = receipt.read_bytes()
    with pytest.raises(FileExistsError):
        save_code_search_receipt(receipt, checkout, result, elapsed_ms=9)
    assert receipt.read_bytes() == original
    assert list(tmp_path.glob(".wairu-*")) == []
    payload = json.loads(original)
    payload["hits"][0]["excerpt"] = "countFiles = 7"
    payload["hits"][0]["excerpt_revision"] = byte_revision(b"countFiles = 7")
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="receipt checksum mismatch"):
        verify_code_search_receipt(receipt)
    payload["sha256"] = byte_revision(contract_bytes({key: value for key, value in payload.items() if key != "sha256"}))
    receipt.write_text(json.dumps(payload))
    assert verify_code_search_receipt(receipt)["receipt_verified"]
    with pytest.raises(ValueError, match="expected digest"):
        verify_code_search_receipt(receipt, expect=saved["sha256"])
    assert verify_code_search_receipt(receipt, source_root=checkout)["source_checks"][0]["status"] == "span_mismatch"

    payload["hits"][0]["path"] = "../elsewhere.py"
    payload["sha256"] = byte_revision(contract_bytes({key: value for key, value in payload.items() if key != "sha256"}))
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="portable source path"):
        verify_code_search_receipt(receipt, source_root=checkout)


async def test_ranked_grant_ending_at_column_zero_keeps_the_actual_file_lines(checkout, tmp_path):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    original = "countFiles = 'é'\r\n\r\n".encode()
    (checkout / "module.py").write_bytes(original)
    report = await _search("countFiles")
    [hit] = report["results"]
    # Simulate an indexed chunk that ends at the next row's first column.
    report["generation"] = "a" * 32
    hit.pop("column", None)
    hit.update(end_line=2, content="countFiles = 'é'\n")
    hit["excerpt_revision"] = byte_revision(hit["content"].encode())
    receipt = tmp_path / "lookup.json"
    save_code_search_receipt(receipt, checkout, report, elapsed_ms=9)
    packet = freeze_evidence([], None, None, ["reader"], None, cite_receipt=[f"reader={receipt}#1"],
                             include_line_ranges=True)
    [entry] = packet["entries"].values()
    assert (entry["first_line"], entry["last_line"]) == (1, 1)
    assert original[entry["start"]:entry["end"]] == entry["text"].encode() == original[:-2]


async def test_dependency_receipt_verifies_both_endpoint_revisions(checkout, tmp_path):
    pytest.importorskip("semantiscan.analysis")
    (checkout / "store.py").write_text("class Store: pass\n")
    (checkout / "api.py").write_text("from store import (\n    Store,\n)\n")
    report = await _search("what imports store?")
    receipt = tmp_path / "dependency.json"
    save_code_search_receipt(receipt, checkout, report, elapsed_ms=9)
    first = verify_code_search_receipt(receipt, source_root=checkout)
    assert first["source_verified"]
    assert first["source_checks"][0]["imported_sources"] == [{"path": "store.py", "status": "current"}]
    (checkout / "store.py").unlink()
    (tmp_path / "other.py").write_text("class Store: pass\n")
    (checkout / "store.py").symlink_to(tmp_path / "other.py")
    lost = verify_code_search_receipt(receipt, source_root=checkout)
    assert lost["status"] == "source_mismatch"
    assert lost["source_checks"][0]["status"] == "current"
    assert lost["source_checks"][0]["imported_sources"] == [{"path": "store.py", "status": "unverifiable"}]
