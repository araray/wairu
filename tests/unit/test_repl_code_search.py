"""Exercise the operator search path through both terminal composer's entry points."""

import hashlib
import os
import sys
from types import SimpleNamespace

import pytest

from wairu.repl.commands import REPLCommandHandler


async def test_classic_search_reads_live_code_without_opening_a_provider(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    async def provider(*_args):
        pytest.fail("The default identifier search must stay local")

    monkeypatch.setattr("wairu.sessions.code_index_job._client", provider)
    (tmp_path / "native.py").write_text("def reconcile_receipt():\n    return 1\n")
    command = REPLCommandHandler(SimpleNamespace(config_path=None))
    assert await command.handle("/search reconcile_receipt --top 1")
    text = capsys.readouterr().out
    assert "1 match · lexical" in text and "native.py:1" in text and "def reconcile_receipt():" in text
    command.session._recorded_budget = "fixture-budget"
    assert await command.handle("/search reconcile_receipt --strategy dense")
    text = capsys.readouterr().out
    assert "0 matches · sparse" in text and "embedding budget unavailable" in text


def test_avui_search_revalidates_the_excerpt_and_stages_it_without_sending(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    source = tmp_path / "native.py"
    source.write_text("reconcile_receipt = 'ORIGINAL-SEARCH-EVIDENCE'\n")
    submitted = tmp_path / "submitted.txt"
    script = """import asyncio
from pathlib import Path

from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

class Session(ReviewSession):
    async def _chat(self, prompt):
        Path("submitted.txt").write_text(prompt)
        self.ui.assistant_message("Fixture accepted the staged prompt.")
        return True

asyncio.run(WairuAvui(Session()).run())
"""

    def change_and_select():
        source.write_text("reconcile_receipt = 'UPDATED-SEARCH-EVIDENCE'\n")
        return b" "

    def send_staged_draft():
        assert not submitted.exists()
        return b"\r"

    command = b"/search reconcile_receipt\r"
    run_terminal_case([sys.executable, "-B", "-c", script], {**os.environ, "HOME": str(tmp_path), "TERM": "xterm-256color"}, [
        (b"Enter sends", command),
        (b"ORIGINAL-SEARCH-EVIDENCE", change_and_select),
        (b"Source changed since the search", b"\x1b"),
        (b"Enter sends", command),
        (b"UPDATED-SEARCH-EVIDENCE", b" "),
        (b"Search excerpt added to draft", send_staged_draft),
        (b"Fixture accepted the staged prompt", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(30, 116), line_input=False)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    prompt = submitted.read_text()
    assert f'Search excerpt from "native.py" lines 1-1 (sha256:{digest})' in prompt
    assert "reconcile_receipt = 'UPDATED-SEARCH-EVIDENCE'" in prompt
    assert "ORIGINAL-SEARCH-EVIDENCE" not in prompt
