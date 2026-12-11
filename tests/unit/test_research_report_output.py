# tests/unit/test_research_report_output.py
"""Tests for the F9 `research --output` report-export wiring in fly.py.

Hermetic: a fake session stands in for the live autonomous session so the
`_write_output` router can be exercised without any LLM / network. Verifies the
research preset writes a structured cited report while a non-research run writes
the plain final response unchanged.
"""

from __future__ import annotations

from wairu.cli.commands.fly import (
    _research_topic_from_goal,
    _write_final_output,
    _write_output,
)
from wairu.sessions.research_receipt import observation_digest
from wairu.sessions.research_state import make_source


class _FakeSession:
    """Minimal stand-in exposing the research-state accessor fly.py consumes."""

    def __init__(self, state: dict) -> None:
        self.goal = state.get("goal", "")
        self._state = state

    def get_research_state(self) -> dict:
        return dict(self._state)


def _research_state() -> dict:
    sources = [make_source("http://a.com/1", title="Alpha", snippet="quantum widgets spin fast")]
    claim = "quantum widgets spin fast in the lab"
    return {
        "goal": "Do research ... Topic: Widget spin dynamics\n\nSources you discover ...",
        "synthesis_draft": "Widgets spin.",
        "findings": ["[iter 1] observed spin"],
        "sources": sources,
        "verifications": [{"claim": claim, "status": "supported", "source_ids": [sources[0]["id"]]}],
    }


class TestResearchTopicExtraction:
    def test_extracts_topic_marker(self):
        assert _research_topic_from_goal("blah Topic: My Subject\n\nrest") == "My Subject"

    def test_no_marker_returns_empty(self):
        assert _research_topic_from_goal("just a plain goal") == ""


class TestWriteOutputResearch:
    def test_renders_research_report_without_requesting_a_file_export(self):
        report = _write_output(
            None, research=True, session=_FakeSession(_research_state()), last_response="", iteration_results=[],
        )
        assert report is not None
        assert report.startswith(b"# Research Report") and b"Widget spin dynamics" in report

    def test_research_preset_writes_cited_report(self, tmp_path):
        out = tmp_path / "report.md"
        session = _FakeSession(_research_state())
        _write_output(
            out,
            research=True,
            session=session,
            last_response="Final response body.",
            iteration_results=[],
        )
        text = out.read_text()
        assert text.startswith("# Research Report")
        assert "**Goal:** Widget spin dynamics" in text  # title from Topic: marker
        assert "## Claim Verification" in text
        assert "[1] Alpha — http://a.com/1" in text

    def test_report_binds_document_evidence_to_the_receipt_and_claim(self, tmp_path):
        out = tmp_path / "report.md"
        state = _research_state()
        claim = state["verifications"][0]["claim"]
        digest = observation_digest(claim)
        sha = "sha256:" + "a" * 64
        _write_output(
            out, research=True, session=_FakeSession(state), last_response="",
            iteration_results=[],
            evidence_receipt={"count": 2, "omitted": 1, "sha256": sha, "claim_digests": [digest]},
        )
        report = out.read_text()
        assert f"Receipt SHA-256 `{sha}`." in report
        assert f"`{digest}` |" in report
        assert "Saved 2 passage observations. Omitted 1." in report

    def test_report_includes_escaped_exact_quote_and_source_span(self, tmp_path):
        out = tmp_path / "report.md"
        state = _research_state()
        quote = "Observed <rate> A | B."
        digest = observation_digest(quote)
        state["verifications"][0]["evidence"] = [{
            "source_id": state["sources"][0]["id"], "source_kind": "web_capture", "relation": "supports",
            "quote": quote, "char_span": [8, 8 + len(quote)], "revision_sha256": digest,
        }]
        _write_output(out, research=True, session=_FakeSession(state), last_response="", iteration_results=[])
        report = out.read_text()
        assert "### Quoted Evidence" in report
        assert f"captured text characters [8, {8 + len(quote)})" in report
        assert digest in report and "Observed &lt;rate&gt; A \\| B." in report

    def test_summary_falls_back_to_final_response(self, tmp_path):
        out = tmp_path / "report.md"
        state = _research_state()
        state["synthesis_draft"] = ""  # model kept no draft
        session = _FakeSession(state)
        _write_output(
            out,
            research=True,
            session=session,
            last_response="The full final answer.",
            iteration_results=[],
        )
        text = out.read_text()
        assert "The full final answer." in text


class TestWriteOutputPlain:
    def test_non_research_writes_plain_response(self, tmp_path):
        out = tmp_path / "plain.md"
        _write_output(
            out,
            research=False,
            session=_FakeSession(_research_state()),
            last_response="Just the plain text.",
            iteration_results=[],
        )
        assert out.read_text() == "Just the plain text."

    def test_research_without_session_writes_plain(self, tmp_path):
        out = tmp_path / "plain.md"
        _write_output(
            out,
            research=True,
            session=None,
            last_response="No session here.",
            iteration_results=[],
        )
        assert out.read_text() == "No session here."

    def test_plain_falls_back_to_last_iteration(self, tmp_path):
        out = tmp_path / "plain.md"
        _write_final_output(out, "", [{"response": "iteration text"}])
        assert out.read_text() == "iteration text"
