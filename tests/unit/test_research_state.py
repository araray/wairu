# tests/unit/test_research_state.py
"""Unit tests for the F9 research data model: URL normalization, source dedup,
and citation rendering. All hermetic (no network / LLM)."""

from __future__ import annotations

from wairu.sessions.research_state import (
    CLAIM_STATUS_SUPPORTED,
    CLAIM_STATUS_UNCERTAIN,
    CLAIM_STATUS_UNSUPPORTED,
    extract_claims,
    make_source,
    merge_sources,
    normalize_url,
    render_citations,
    render_research_report,
    sources_from_tool_result,
    verifications_from_tool_result,
    verify_claim,
)

# --------------------------------------------------------------------------
# normalize_url
# --------------------------------------------------------------------------


class TestNormalizeUrl:
    def test_lowercases_scheme_and_host_only(self):
        # Path case is significant and must be preserved.
        assert normalize_url("HTTP://Example.COM/Path") == "http://example.com/Path"

    def test_strips_trailing_slash(self):
        assert normalize_url("http://example.com/foo/") == "http://example.com/foo"

    def test_root_slash_normalizes_to_no_path(self):
        assert normalize_url("http://example.com/") == "http://example.com"
        assert normalize_url("http://example.com") == "http://example.com"

    def test_drops_fragment(self):
        assert normalize_url("http://example.com/a#section") == "http://example.com/a"

    def test_drops_tracking_params(self):
        assert (
            normalize_url("http://example.com/a?utm_source=x&utm_medium=y")
            == "http://example.com/a"
        )
        assert normalize_url("http://example.com/a?fbclid=abc") == "http://example.com/a"
        assert normalize_url("http://example.com/a?gclid=abc") == "http://example.com/a"

    def test_strips_default_port(self):
        assert normalize_url("http://example.com:80/a") == "http://example.com/a"
        assert normalize_url("https://example.com:443/a") == "https://example.com/a"

    def test_preserves_nondefault_port(self):
        assert normalize_url("http://example.com:8080/a") == "http://example.com:8080/a"

    def test_preserves_significant_query_params(self):
        assert normalize_url("http://example.com/a?id=1") == "http://example.com/a?id=1"

    def test_mixed_tracking_and_significant_params(self):
        # Tracking dropped, significant kept (order preserved).
        out = normalize_url("http://example.com/s?q=cats&utm_source=news&page=2")
        assert out == "http://example.com/s?q=cats&page=2"

    def test_blank_and_non_string_yield_empty(self):
        assert normalize_url("") == ""
        assert normalize_url("   ") == ""
        assert normalize_url(None) == ""  # type: ignore[arg-type]

    # --- distinctness guarantees (must NOT collapse) ---

    def test_distinct_paths_not_collapsed(self):
        assert normalize_url("http://example.com/a") != normalize_url("http://example.com/b")

    def test_distinct_query_values_not_collapsed(self):
        assert normalize_url("http://x.com/p?id=1") != normalize_url("http://x.com/p?id=2")

    def test_distinct_hosts_not_collapsed(self):
        assert normalize_url("http://a.com/p") != normalize_url("http://b.com/p")

    def test_case_distinct_paths_not_collapsed(self):
        assert normalize_url("http://x.com/A") != normalize_url("http://x.com/a")

    def test_equivalent_urls_collapse(self):
        a = normalize_url("HTTP://Example.com/a/?utm_source=z#frag")
        b = normalize_url("http://example.com/a")
        assert a == b


# --------------------------------------------------------------------------
# make_source
# --------------------------------------------------------------------------


class TestMakeSource:
    def test_builds_record_with_normalized_url_and_stable_id(self):
        s1 = make_source("http://Example.com/a/", title="T", snippet="S")
        assert s1["url"] == "http://example.com/a"
        assert s1["title"] == "T"
        assert s1["snippet"] == "S"
        assert s1["fetched"] is False
        assert s1["id"].startswith("src-")
        # Same normalized url -> same id (deterministic).
        s2 = make_source("http://example.com/a")
        assert s2["id"] == s1["id"]

    def test_blank_url_yields_empty_dict(self):
        assert make_source("") == {}
        assert make_source("   ") == {}


# --------------------------------------------------------------------------
# sources_from_tool_result
# --------------------------------------------------------------------------


class TestSourcesFromToolResult:
    def test_web_search_results(self):
        result = {
            "results": [
                {"title": "A", "url": "http://a.com/1", "snippet": "sa"},
                {"title": "B", "url": "http://b.com/2", "snippet": "sb"},
            ]
        }
        out = sources_from_tool_result("web_search", result)
        assert [s["url"] for s in out] == ["http://a.com/1", "http://b.com/2"]
        assert all(s["fetched"] is False for s in out)

    def test_web_search_skips_urlless_items(self):
        result = {"results": [{"title": "A", "url": ""}, {"title": "B", "url": "http://b.com"}]}
        out = sources_from_tool_result("web_search", result)
        assert [s["url"] for s in out] == ["http://b.com"]

    def test_web_fetch_success_marks_fetched(self):
        out = sources_from_tool_result(
            "web_fetch", {"status": "success", "url": "http://a.com/doc"}
        )
        assert len(out) == 1
        assert out[0]["fetched"] is True

    def test_web_fetch_error_yields_nothing(self):
        assert sources_from_tool_result("web_fetch", {"status": "error", "url": "http://a"}) == []

    def test_unknown_tool_and_bad_payload(self):
        assert sources_from_tool_result("shell", {"results": []}) == []
        assert sources_from_tool_result("web_search", "not a dict") == []


# --------------------------------------------------------------------------
# merge_sources (dedup)
# --------------------------------------------------------------------------


class TestMergeSources:
    def test_dedups_by_normalized_url(self):
        existing = [make_source("http://a.com/1")]
        incoming = [make_source("http://a.com/1/"), make_source("http://b.com/2")]
        merged, added = merge_sources(existing, incoming)
        assert [s["url"] for s in merged] == ["http://a.com/1", "http://b.com/2"]
        assert [s["url"] for s in added] == ["http://b.com/2"]

    def test_distinct_urls_all_kept(self):
        existing = [make_source("http://a.com/1")]
        incoming = [make_source("http://a.com/2"), make_source("http://a.com/3")]
        merged, added = merge_sources(existing, incoming)
        assert len(merged) == 3
        assert len(added) == 2

    def test_fetched_upgrade_on_reencounter(self):
        existing = [make_source("http://a.com/1", fetched=False)]
        incoming = [make_source("http://a.com/1", fetched=True)]
        merged, added = merge_sources(existing, incoming)
        assert added == []  # not re-added
        assert merged[0]["fetched"] is True  # upgraded

    def test_ignores_urlless_and_non_dict(self):
        merged, added = merge_sources([], [{}, {"url": ""}, "junk", make_source("http://a.com")])
        assert [s["url"] for s in merged] == ["http://a.com"]
        assert len(added) == 1


# --------------------------------------------------------------------------
# render_citations
# --------------------------------------------------------------------------


class TestRenderCitations:
    def test_one_based_numbering_off_by_one_safe(self):
        sources = [
            make_source("http://a.com/1", title="First"),
            make_source("http://b.com/2", title="Second"),
        ]
        entries = render_citations(sources)
        assert entries[0]["n"] == 1
        assert entries[0]["title"] == "First"
        # Entry n maps to sources[n-1].
        assert entries[1]["n"] == 2
        assert entries[1]["url"] == sources[2 - 1]["url"]
        assert entries[0]["text"].startswith("[1] First — http://a.com/1")

    def test_accessed_stamp(self):
        entries = render_citations([make_source("http://a.com", title="T")], accessed="2026-07-04")
        assert "(accessed 2026-07-04)" in entries[0]["text"]

    def test_title_fallbacks_to_url(self):
        entries = render_citations([make_source("http://a.com/x")])
        assert entries[0]["title"] == "http://a.com/x"

    def test_empty_sources(self):
        assert render_citations([]) == []


# --------------------------------------------------------------------------
# extract_claims
# --------------------------------------------------------------------------


class TestExtractClaims:
    def test_pulls_bullets_and_sentences_from_draft(self):
        draft = (
            "## Summary\n"
            "- RLHF aligns models to human preferences reliably.\n"
            "- DPO removes the separate reward model entirely.\n"
            "short\n"
            "See http://example.com for more."
        )
        claims = extract_claims(draft)
        assert "RLHF aligns models to human preferences reliably." in claims
        assert "DPO removes the separate reward model entirely." in claims
        # Headings, too-short lines, and reference/URL lines are dropped.
        assert not any(c.startswith("#") for c in claims)
        assert "short" not in claims
        assert not any("http" in c.lower() for c in claims)

    def test_falls_back_to_findings_stripping_iter_prefix(self):
        findings = ["[iter 3] The model achieved ninety percent accuracy overall."]
        claims = extract_claims("", findings=findings)
        assert claims == ["The model achieved ninety percent accuracy overall."]

    def test_dedup_and_cap(self):
        line = "This is a repeated factual claim about the world."
        draft = "\n".join(f"- {line}" for _ in range(5))
        assert extract_claims(draft) == [line]
        many = "\n".join(f"- Distinct claim number {i} about the subject matter." for i in range(30))
        assert len(extract_claims(many, max_claims=10)) == 10

    def test_empty_inputs_yield_no_claims(self):
        assert extract_claims("", findings=[]) == []
        assert extract_claims("   ") == []


# --------------------------------------------------------------------------
# verify_claim
# --------------------------------------------------------------------------


class TestVerifyClaim:
    def _sources(self):
        return [
            make_source(
                "http://a.com/rlhf",
                title="RLHF overview",
                snippet="RLHF aligns language models using human preference reward",
            ),
            make_source(
                "http://b.com/misc",
                title="Cooking recipes",
                snippet="how to bake sourdough bread at home",
            ),
        ]

    def test_supported_by_matching_source(self):
        sources = self._sources()
        out = verify_claim(
            "RLHF aligns language models using human preference reward signals", sources
        )
        assert out["status"] == CLAIM_STATUS_SUPPORTED
        assert out["source_ids"] == [sources[0]["id"]]

    def test_uncertain_without_corpus_and_no_match(self):
        out = verify_claim("Quantum teleportation trains large models", self._sources())
        assert out["status"] == CLAIM_STATUS_UNCERTAIN
        assert out["source_ids"] == []

    def test_unsupported_when_corpus_searched_but_empty(self):
        out = verify_claim(
            "Quantum teleportation trains large models",
            self._sources(),
            corpus_hits=[],
            corpus_searched=True,
        )
        assert out["status"] == CLAIM_STATUS_UNSUPPORTED
        assert out["source_ids"] == []

    def test_supported_by_high_score_corpus_hit(self):
        hits = [{"source_id": "src-corpus1", "content": "unrelated tokens", "score": 0.92}]
        out = verify_claim(
            "some entirely different assertion here",
            sources=[],
            corpus_hits=hits,
            corpus_searched=True,
        )
        assert out["status"] == CLAIM_STATUS_SUPPORTED
        assert out["source_ids"] == ["src-corpus1"]

    def test_supported_by_corpus_content_overlap(self):
        hits = [
            {
                "url": "http://c.com/doc",
                "content": "transformers scale attention across many tokens efficiently",
                "score": 0.1,
            }
        ]
        out = verify_claim(
            "transformers scale attention across tokens efficiently",
            sources=[],
            corpus_hits=hits,
            corpus_searched=True,
        )
        assert out["status"] == CLAIM_STATUS_SUPPORTED
        assert out["source_ids"] == ["http://c.com/doc"]


class TestVerificationsFromToolResult:
    def test_extracts_from_successful_verify(self):
        result = {
            "status": "success",
            "verifications": [{"claim": "c", "status": "supported", "source_ids": ["s"]}],
        }
        out = verifications_from_tool_result("research_verify", result)
        assert out == [{"claim": "c", "status": "supported", "source_ids": ["s"]}]

    def test_none_for_other_tools_or_failures(self):
        assert verifications_from_tool_result("web_search", {"status": "success"}) is None
        assert verifications_from_tool_result("research_verify", {"status": "error"}) is None
        assert verifications_from_tool_result("research_verify", "nope") is None


# --------------------------------------------------------------------------
# render_research_report
# --------------------------------------------------------------------------


class TestRenderResearchReport:
    def _state(self):
        sources = [
            make_source("http://a.com/1", title="First"),
            make_source("http://b.com/2", title="Second"),
        ]
        return {
            "title": "My Topic",
            "synthesis_draft": "A crisp executive summary.",
            "findings": ["[iter 1] finding alpha", "finding beta"],
            "sources": sources,
            "verifications": [
                {"claim": "Claim one", "status": "supported", "source_ids": [sources[1]["id"]]},
                {"claim": "Claim two", "status": "uncertain", "source_ids": []},
            ],
        }

    def test_numbered_bibliography_and_summary(self):
        report = render_research_report(self._state(), accessed="2026-07-07")
        assert report.startswith("# Research Report")
        assert "**Goal:** My Topic" in report
        assert "## Executive Summary" in report
        assert "A crisp executive summary." in report
        # Numbered bibliography, off-by-one-safe.
        assert "[1] First — http://a.com/1 (accessed 2026-07-07)" in report
        assert "[2] Second — http://b.com/2 (accessed 2026-07-07)" in report

    def test_findings_rendered_without_iter_prefix(self):
        report = render_research_report(self._state())
        assert "- finding alpha" in report
        assert "[iter 1]" not in report

    def test_verification_table_maps_source_ids_to_citation_numbers(self):
        report = render_research_report(self._state())
        assert "## Claim Verification" in report
        assert "| Claim | Status | Sources |" in report
        # Claim one supported by the 2nd source -> [2]; claim two -> em dash.
        assert "| Claim one | supported | [2] |" in report
        assert "| Claim two | uncertain | — |" in report

    def test_no_verifications_omits_table(self):
        state = self._state()
        state["verifications"] = []
        report = render_research_report(state)
        assert "## Claim Verification" not in report

    def test_falls_back_on_empty_sections(self):
        report = render_research_report({})
        assert "**Goal:** Research Report" in report
        assert "_No synthesis draft was produced._" in report
        assert "_No findings were recorded._" in report
        assert "_No sources were gathered._" in report
        assert "## Claim Verification" not in report

    def test_pipe_in_claim_is_escaped_in_table(self):
        state = self._state()
        state["verifications"] = [
            {"claim": "a | b table breaker", "status": "supported", "source_ids": []}
        ]
        report = render_research_report(state)
        assert "a \\| b table breaker" in report

    def test_title_from_goal_when_no_title(self):
        report = render_research_report({"goal": "Investigate X"})
        assert "**Goal:** Investigate X" in report
