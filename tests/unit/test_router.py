# tests/unit/test_router.py
"""Unit tests for the smart model router (F5 MVP).

Covers the heuristic classification → tier mapping, config parsing,
disabled-by-default gating, and graceful degradation (missing tiers,
classifier failures).
"""

from __future__ import annotations

import pytest

from wairu.router import (
    RouteDecision,
    SmartRouter,
    TierTarget,
    build_router,
    is_auto_model,
    load_tier_targets,
)

ALL_TIERS = {
    "fast": TierTarget(provider="ollama", model="gemma3:4b"),
    "balanced": TierTarget(provider="ollama", model="qwen2.5:14b"),
    "capable": TierTarget(provider="anthropic", model="claude-sonnet-4"),
}


def full_config(enabled: bool = True) -> dict:
    return {
        "wairu": {
            "router": {"enabled": enabled},
            "model_tiers": {
                "fast": {"provider": "ollama", "model": "gemma3:4b"},
                "balanced": {"provider": "ollama", "model": "qwen2.5:14b"},
                "capable": {"provider": "anthropic", "model": "claude-sonnet-4"},
            },
        }
    }


class TestClassificationToTierMapping:
    """Heuristic classification maps message → tier → (provider, model)."""

    @pytest.fixture
    def router(self) -> SmartRouter:
        return SmartRouter(ALL_TIERS, enabled=True)

    def test_trivial_routes_to_fast(self, router):
        decision = router.route("hello")
        assert decision is not None
        assert decision.complexity == "trivial"
        assert decision.tier == "fast"
        assert (decision.provider, decision.model) == ("ollama", "gemma3:4b")

    def test_simple_routes_to_balanced(self, router):
        decision = router.route("read file config.yaml")
        assert decision is not None
        assert decision.complexity == "simple"
        assert decision.tier == "balanced"
        assert (decision.provider, decision.model) == ("ollama", "qwen2.5:14b")

    def test_complex_routes_to_capable(self, router):
        decision = router.route("build a web scraper application")
        assert decision is not None
        assert decision.complexity == "complex"
        assert decision.tier == "capable"
        assert (decision.provider, decision.model) == ("anthropic", "claude-sonnet-4")

    def test_moderate_default_routes_to_balanced(self, router):
        decision = router.route("please refactor the parser according to our style")
        assert decision is not None
        assert decision.tier == "balanced"

    def test_note_is_one_line(self, router):
        decision = router.route("hello")
        assert decision.note == "routed: trivial → fast (ollama/gemma3:4b)"
        assert "\n" not in decision.note

    def test_classification_is_heuristic_only(self, router):
        """The MVP must never construct an LLM-backed classifier."""
        classifier = router._get_classifier()
        assert classifier is not None
        assert classifier.use_llm_fallback is False
        assert classifier.llm_provider is None


class TestDisabledAndGracefulPaths:
    """Routing must default off and degrade to 'no decision' silently."""

    def test_disabled_router_never_routes(self):
        router = SmartRouter(ALL_TIERS, enabled=False)
        assert router.route("hello") is None

    def test_config_disabled_by_default(self):
        config = full_config()
        del config["wairu"]["router"]
        router = build_router(config)
        assert router.enabled is False
        assert router.available is True
        assert router.route("hello") is None

    def test_missing_tier_target_no_routing(self, caplog):
        router = SmartRouter(
            {"capable": TierTarget(provider="anthropic", model="claude-sonnet-4")},
            enabled=True,
        )
        with caplog.at_level("DEBUG", logger="wairu.router"):
            assert router.route("hello") is None  # trivial → fast: unconfigured
            assert router.route("thanks") is None  # logged only once
        missing_logs = [r for r in caplog.records if "no [wairu.model_tiers] entry" in r.message]
        assert len(missing_logs) == 1

    def test_empty_tiers_unavailable(self):
        router = SmartRouter({}, enabled=True)
        assert router.available is False
        assert router.route("hello") is None

    def test_classification_error_returns_none(self):
        router = SmartRouter(ALL_TIERS, enabled=True)

        class BrokenClassifier:
            def classify(self, goal):
                raise RuntimeError("boom")

        router._classifier = BrokenClassifier()
        assert router.route("hello") is None

    def test_classifier_unavailable_returns_none(self):
        router = SmartRouter(ALL_TIERS, enabled=True)
        router._classifier_init_failed = True  # simulate llmcore import failure
        assert router.route("hello") is None

    def test_runtime_toggle(self):
        router = SmartRouter(ALL_TIERS, enabled=False)
        assert router.route("hello") is None
        router.enabled = True
        assert isinstance(router.route("hello"), RouteDecision)


class TestConfigParsing:
    """[wairu.model_tiers] / [wairu.router] parsing is strict but non-fatal."""

    def test_load_tier_targets_full(self):
        tiers = load_tier_targets(full_config())
        assert tiers == ALL_TIERS

    def test_load_tier_targets_skips_invalid_entries(self):
        config = {
            "wairu": {
                "model_tiers": {
                    "fast": {"provider": "ollama"},  # missing model
                    "balanced": "not-a-table",
                    "capable": {"provider": "anthropic", "model": "claude-sonnet-4"},
                    "unknown_tier": {"provider": "x", "model": "y"},
                }
            }
        }
        tiers = load_tier_targets(config)
        assert set(tiers) == {"capable"}

    def test_load_tier_targets_missing_section(self):
        assert load_tier_targets({}) == {}
        assert load_tier_targets({"wairu": {}}) == {}
        assert load_tier_targets(None) == {}
        assert load_tier_targets({"wairu": {"model_tiers": "bogus"}}) == {}

    def test_build_router_reads_enabled_flag(self):
        assert build_router(full_config(enabled=True)).enabled is True
        assert build_router(full_config(enabled=False)).enabled is False

    def test_build_router_enabled_override(self):
        assert build_router(full_config(enabled=False), enabled_override=True).enabled is True
        assert build_router(full_config(enabled=True), enabled_override=False).enabled is False

    def test_build_router_never_raises_on_garbage(self):
        for garbage in (None, [], "x", {"wairu": {"router": "x", "model_tiers": 5}}):
            router = build_router(garbage)
            assert router.enabled is False
            assert router.route("hello") is None


class TestAutoModelSentinel:
    def test_is_auto_model(self):
        assert is_auto_model("auto") is True
        assert is_auto_model("AUTO") is True
        assert is_auto_model("  auto ") is True
        assert is_auto_model("automatic") is False
        assert is_auto_model("gpt-4o") is False
        assert is_auto_model(None) is False
