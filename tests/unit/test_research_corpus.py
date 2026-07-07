# tests/unit/test_research_corpus.py
"""Tests for the F9 per-run research corpus helpers (naming + isolation)."""

from __future__ import annotations

import pytest

from wairu.sessions.research_corpus import (
    RESEARCH_COLLECTION_PREFIX,
    assert_run_scoped,
    is_run_scoped,
    pick_document_extension,
    research_collection_name,
    within_size_bound,
)


class TestCollectionName:
    def test_run_scoped_and_prefixed(self):
        name = research_collection_name("abc123")
        assert name == f"{RESEARCH_COLLECTION_PREFIX}abc123"
        assert name.startswith(RESEARCH_COLLECTION_PREFIX)

    def test_distinct_from_default_index(self):
        # The core isolation property: a run collection is never the default.
        assert research_collection_name("fly-9911") != "default"

    def test_blank_run_id_rejected(self):
        # A blank id would collapse per-run isolation onto one shared collection.
        for bad in ("", "   ", None):
            with pytest.raises(ValueError):
                research_collection_name(bad)  # type: ignore[arg-type]

    def test_run_id_sanitized(self):
        # Path/space-unsafe characters are folded, never dropped silently.
        name = research_collection_name("fly/9911 x")
        assert name.startswith(RESEARCH_COLLECTION_PREFIX)
        assert "/" not in name and " " not in name


class TestAssertRunScoped:
    def test_accepts_run_scoped(self):
        name = research_collection_name("s1")
        assert assert_run_scoped(name) == name

    def test_rejects_default_index(self):
        with pytest.raises(ValueError):
            assert_run_scoped("default")

    def test_rejects_configured_default(self):
        # Even a same-named run collection must differ from the user's index.
        with pytest.raises(ValueError):
            assert_run_scoped(f"{RESEARCH_COLLECTION_PREFIX}x", default_collection=f"{RESEARCH_COLLECTION_PREFIX}x")

    def test_rejects_unprefixed(self):
        with pytest.raises(ValueError):
            assert_run_scoped("my-codebase")

    def test_rejects_empty_run_id_prefix_only(self):
        with pytest.raises(ValueError):
            assert_run_scoped(RESEARCH_COLLECTION_PREFIX)

    def test_rejects_reserved_names(self):
        for reserved in ("main", "wairu", "memory", "code"):
            with pytest.raises(ValueError):
                assert_run_scoped(reserved)

    def test_is_run_scoped_boolean(self):
        assert is_run_scoped(research_collection_name("ok")) is True
        assert is_run_scoped("default") is False
        assert is_run_scoped("") is False


class TestPickExtension:
    def test_pdf_from_url_suffix(self):
        assert pick_document_extension("http://x.com/a/paper.pdf") == ".pdf"

    def test_epub_from_path(self):
        assert pick_document_extension("/tmp/book.EPUB") == ".epub"

    def test_content_type_pdf(self):
        assert pick_document_extension("http://x.com/download?id=5", "application/pdf") == ".pdf"

    def test_html_fallback(self):
        assert pick_document_extension("http://x.com/article") == ".html"

    def test_unknown_content_type_falls_back_html(self):
        assert pick_document_extension("http://x.com/x", "application/octet-stream") == ".html"


class TestSizeBound:
    def test_no_cap_when_zero_or_negative(self):
        assert within_size_bound(10_000_000, 0) is True
        assert within_size_bound(10_000_000, -1) is True

    def test_within_and_exceed(self):
        assert within_size_bound(100, 200) is True
        assert within_size_bound(200, 200) is True
        assert within_size_bound(201, 200) is False

    def test_non_numeric_is_rejected(self):
        assert within_size_bound("x", 10) is False  # type: ignore[arg-type]
