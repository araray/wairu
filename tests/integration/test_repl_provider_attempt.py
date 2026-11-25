"""Verify provider status and error guidance through the native Lite loop."""

import json

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script, setup_workspace
from wairu.repl.session import REPLSession
from wairu.repl.usage_stats import status_rows


@pytest.mark.parametrize("record", [False, True])
async def test_latest_provider_attempt_explains_a_rejected_route(tmp_path, monkeypatch, capsys, caplog, record):
    previous_model = "gpt-4.1-mini"
    refused_model = "gpt-4o-mini"
    private = "fixture-provider-echo-from-private-body"

    class RejectedRoute(Script):
        def answer(self, body):
            if body["model"] == refused_model:
                return replacement.HttpFailure(
                    401, {"message": private, "type": "invalid_request_error", "code": "invalid_api_key"},
                )
            return super().answer(body)

    script = RejectedRoute()
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    with replacement.serve(script) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="working", name="working",
                                 adapter="openai", model=previous_model)
        config.write_text(config.read_text() + (
            f'[providers.refused]\ntype="openai"\nbase_url="{base}/refused/v1"\n'
            f'default_model="{refused_model}"\napi_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n'
        ))
        session = REPLSession(
            config_path=config, provider="working", model=previous_model,
            enable_tui=False, engine="lite", record_turns=record,
            trace_dir=trace_dir if record else None,
        )
        await session.initialize()
        try:
            assert not any(label.startswith("Last provider attempt") for label, _ in await status_rows(session))
            assert await session._chat("Verify the working route.")
            successful = dict(await status_rows(session))["Last provider attempt · this session"]
            assert successful.startswith(f"working:{previous_model} · returned · ")
            await session.process_input(f"/model refused:{refused_model}")

            assert not await session._chat("Verify the rejected route.")
            await session.process_input("/status providers refused")
            output = " ".join(capsys.readouterr().out.split())
            assert "HTTP 401" in output and "/login refused" in output and private not in output
            assert not any(private in row.getMessage() for row in caplog.records if row.name.startswith("wairu."))

            rows = dict(await status_rows(session))
            attempt = rows["Last provider attempt · this session"]
            assert attempt.startswith(f"refused:{refused_model} · failed · HTTP 401 · ")
            assert rows["Last saved chat route"] == f"working/{previous_model}"
            assert not any(label.startswith("Last provider attempt")
                           for label, _ in await status_rows(session, "providers working"))
            assert len(script.requests) == 2 and not script.failures
            if record:
                assert await session._pending_recorded_turn()
                captured = [json.loads(line) for path in trace_dir.glob("*.jsonl")
                            for line in path.read_text().splitlines()]
                assert any(row.get("phase") == "finished" and row.get("status_code") == 401 for row in captured)
                assert private not in json.dumps(captured)
        finally:
            await session._llmcore.close()
