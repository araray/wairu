"""The last journaled chat route survives an offline reopen of a recorded conversation."""

from __future__ import annotations

from benchmarks import replacement
from wairu.repl.session import REPLSession

from tests.integration.test_repl_route_picker import Script, setup_workspace


async def test_status_falls_back_to_the_last_journaled_route_after_offline_reopen(tmp_path, monkeypatch):
    from wairu.repl.usage_stats import status_rows, usage_rows

    fake = Script()
    with replacement.serve(fake) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="deepseek", name="deepseek",
                                 adapter="openai", model=replacement.MODEL)
        live = REPLSession(config_path=config, provider="deepseek", model=replacement.MODEL,
                           session_id="saved-route-fixture", enable_tui=False, record_turns=True)
        await live.initialize()
        try:
            assert await live._run_cognitive_cycle("Reply once so the last serving route is saved.") == "Wairu route verified."
            assert dict(await status_rows(live))["Last saved chat route"] == f"deepseek:{replacement.MODEL}"
        finally:
            await live.cleanup()
    assert len(fake.requests) == 1 and not fake.failures

    # The provider key is gone, so no llmcore client can initialize on reopen.
    config.write_text(config.read_text().replace('api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n', ""))
    offline = REPLSession(config_path=config, provider="deepseek", session_id="saved-route-fixture",
                          enable_tui=False, record_turns=True)
    await offline.initialize()
    try:
        assert offline._llmcore is None
        status = dict(await status_rows(offline))
        assert status["Last journaled chat route"] == f"deepseek:{replacement.MODEL}"
        usage = dict(await usage_rows(offline, "session"))
        assert usage["Journaled conversation"] and "provider-reported" in str(usage)
    finally:
        await offline.cleanup()
