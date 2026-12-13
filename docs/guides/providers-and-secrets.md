# Providers, models and secrets

How to point Wairu at a model, choose model and effort per run, and supply
API keys without writing them into a profile or the shell history.

## Concepts

- A **provider instance** is a named entry under `[llmcore.providers.NAME]`
  (built-in examples: `anthropic`, `openai`, `google`, `deepseek`, `mistral`,
  `xai`, `ollama`). You can add your own OpenAI-compatible instances.
- A **route** is `INSTANCE:MODEL`, optionally with effort, e.g.
  `openrouter:vendor/model-id` or, in swarm and council seats,
  `openrouter:vendor/model-id?effort=low`. Model IDs may contain `/`.
- **Effort** is one of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
  `max`. Wairu offers only the levels the selected model reports.

## Choose a model

| Where | How |
|---|---|
| Per launch | `wairu-next run --model INSTANCE:MODEL --effort low` or `wairu-next --model INSTANCE:MODEL -p "..."` |
| Instance default model | `--provider INSTANCE` alone uses that instance's default model |
| Saved route | `/model save NAME` in the terminal, then `--route NAME` |
| Interactive | `/provider` selects an instance; `/model` picks instance, model and effort |
| Profile default | `[wairu] default_provider` and `default_model` |

Check a route before relying on it:

```sh
wairu-next status --providers                              # offline diagnostics
wairu-next status --check-provider openrouter:vendor/model-id                 # catalog only
wairu-next status --check-provider openrouter:vendor/model-id --check-tools   # bounded tool round trip
wairu-next status --account openrouter --json              # balance / key limits, where supported
```

`--check-chat` and `--check-tools` make a real, bounded request and may be
billed. `status --check-provider` exits 1 if the probe did not respond.

For a configured GPU.ai instance, `/usage account gpuai` or
`wairu status --account gpuai --json` reads the organization wallet.
Use the instance's name if it is configured under an alias. The report
shows credit in USD, the hourly rate for GPU rentals when known, and the
reported auto-pay state. The wallet read uses the selected credential
and sends one balance request.
[GPU.ai balance reference](https://gpu.ai/docs/cli/gpu_billing_balance)

## Add an OpenAI-compatible endpoint

Inside the terminal run `/provider add` (or choose **Add OpenAI-compatible
endpoint** from `/provider` or `/model` in AVUI). The guided form asks for an
instance name, base URL, default model, and credential source, then writes the
profile and selects it. The positional form:

```text
/provider add lab https://gateway.example.net/v1 team/model --key-env LAB_API_KEY --context 65536
/model lab:team/model
```

Full walkthrough: [docs/PROVIDER_SETUP.md](../PROVIDER_SETUP.md).

## Supply a key

Pick the narrowest source that fits.

| Source | Lifetime | How |
|---|---|---|
| Exported environment variable | Shell session | `export OPENROUTER_API_KEY=...` |
| System keyring | Persistent, bound to instance and endpoint | `wairu-next auth add openrouter` (hidden prompt) |
| Keyring from a dotenv entry | Persistent | `wairu-next auth add openrouter --env-file ~/secrets/example.env --env-var OPENROUTER_API_KEY` |
| One launch, one dotenv entry | That process only | `--key-from-dotenv ~/secrets/example.env OPENROUTER_API_KEY` |
| Current terminal only | That process only | `/auth session openrouter --env-file PATH --env-var NAME` |

Paths and variable names above are placeholders.

```sh
wairu-next auth list                 # every instance: source, destination, variable
wairu-next auth list openrouter --json
wairu-next auth remove openrouter    # delete the saved key for the current endpoint
```

Rules worth knowing:

- An exported or configured key **takes precedence** over keyring and
  `/auth session` keys. `--key-from-dotenv` refuses to run while another
  source is present for that provider; unset it first.
- `--key-from-dotenv` reads one literal value, skips automatic dotenv
  discovery, and leaves the environment and keyring unchanged. Put it after
  `run`, or use it with `-p`.
- Keyring entries are bound to the provider's endpoint. Changing the base URL
  needs a new key entry.
- Linux uses Secret Service. Windows uses Credential Manager for the
  current user on the current computer. If the keyring is unavailable,
  use an exported variable or `/auth session`.

## When a key is missing

Headless runs exit **3**. With `--output-format json` or `jsonl` you get a
structured hint instead of a stack trace:

```json
{"state": "provider_credentials_required",
 "credential_required": {"provider": "openrouter", "environment_variable": "OPENROUTER_API_KEY"},
 "detail": "API key required for openrouter. Export OPENROUTER_API_KEY, unlock the provider's saved key, or run `wairu auth add openrouter` with the same config profile."}
```

Restore the key and rerun, or resume the same recorded turn with
`--resume-turn TURN_ID` (supply the key again with `--key-from-dotenv` if
that is how you launched it).

## When a provider SDK is missing

If Wairu can identify a missing SDK, the provider picker marks the entry
`SDK missing`. Selecting that instance with `/provider` or `/model` shows the
package and the llmcore install extra. `/status providers INSTANCE` reports
the same diagnosis. Install that extra in the Python environment that runs
Wairu, then restart. OpenAI and DeepSeek use namandu-llmcore's `openai` extra.
Kimi uses `kimi`.

Headless runs exit **3** with `state: provider_dependency_missing` and a
`dependency_required` object in JSON or the final JSONL frame.

When a launch uses `--model INSTANCE:MODEL`, Wairu checks the instance in the
effective provider profile before dispatch. An unreadable profile or an
missing configuration reader stops the launch before any model request.
Separate `--provider INSTANCE --model MODEL` flags bypass prefix lookup for
model IDs without a colon. The build still needs exact-route support.

## Related

- [Configuration reference](../reference/configuration.md)
- [USAGE: Provider configuration](../../USAGE.md#provider-configuration)
