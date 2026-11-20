"""Exercise the production headless entry point and llmcore down to the provider boundary."""

import json
from unittest.mock import AsyncMock

from typer.testing import CliRunner


def test_real_llmcore_preserves_tool_evidence_and_metering(tmp_path, monkeypatch):
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    from wairu.cli.main import app

    # Isolate all real provider creation. Config composition, history, budgeting,
    # serialization, tool discovery and the filesystem effect run normally.
    provider = AsyncMock(spec=BaseProvider)
    provider.get_name.return_value = "fixture"
    provider.default_model = "review-model"
    provider.get_max_context_length.return_value = 32000
    provider.get_supported_parameters.return_value = {}
    provider.count_tokens.side_effect = lambda text, model=None: len(text.split())
    provider.count_message_tokens.side_effect = lambda messages, model=None: sum(
        len((msg.content or "").split()) for msg in messages
    )
    provider.extract_response_content.side_effect = lambda raw: raw["message"]["content"]
    provider.assistant_replay_metadata.return_value = {}
    requests = []

    async def respond(*, context, tools, **kwargs):
        names = {t.name for t in tools or []}
        requests.append(context)
        if len(requests) == 1:
            assert "read_file_lines" in names
            call_id, name, args = "first", "read_file_lines", {"path": "input.txt"}
        else:
            last = next(m for m in reversed(context) if m.role == "tool")
            request = context[context.index(last) - 1]
            assert request.tool_calls[0]["id"] == last.tool_call_id
            if len(requests) == 2:
                assert last.tool_call_id == "first" and "old contents" in last.content
                assert "patch_file" in names
                call_id, name = "second", "patch_file"
                args = {"path": "input.txt", "old_string": "old contents", "new_string": "updated"}
            else:
                assert last.tool_call_id == "second" and '"replaced": 1' in last.content
                return {"message": {"role": "assistant", "content": "Applied."}}
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        }

    provider.chat_completion.side_effect = respond

    def load_fixture(manager):
        manager._providers["fixture"] = provider
        manager._default_provider_name = "fixture"

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", load_fixture)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "input.txt").write_text("old contents\n")
    config = tmp_path / "fixture.toml"
    config.write_text(
        '[wairu]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[wairu.protocol]\ntool_loop="coding"\n'
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[storage.vector]\ntype=""\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        "[embedding]\nenabled=false\n"
    )
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(config),
            "-p",
            "Update the file",
            "--output-format",
            "json",
            "--allowed-tools",
            "patch_file",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    output = json.loads(result.stdout)
    assert len(requests) == 3 and output["response"] == "Applied."
    assert [c["name"] for c in output["tool_calls"]] == ["read_file_lines", "patch_file"]
    assert output["tokens_used"] > 0
    assert (tmp_path / "input.txt").read_text() == "updated\n"
