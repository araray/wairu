# Add an OpenAI-compatible endpoint

Run `/provider add` in AVUI or the classic REPL. In AVUI, you can also select
**Add OpenAI-compatible endpoint** from `/provider` or `/model`.

| Field | What to enter |
| --- | --- |
| Provider name | A new local instance name using letters, digits, hyphens, or underscores. |
| Base URL | The full API base path, such as `https://example.net/gateway/v1`. HTTP is available on loopback. |
| Default chat model | The provider's exact model ID, including namespaces such as `team/model`. |
| Credential source | Choose hidden key entry, name an environment variable, or select no key for a server that permits it. In the classic REPL, leave this field blank for hidden entry or type `-` for a keyless server. |
| Context window | Set the fallback token limit or accept the adapter default. |

The review shows the instance, exact model ID, API base URL, and credential
source. **Save and select** writes the endpoint to the active TOML profile.
An endpoint added from `/model` continues to model and effort selection.
From `/provider`, Wairu selects the endpoint's default chat model.

If Wairu still needs a key, it opens the separate hidden prompt. Choose
the system keyring for future launches or use the key for this launch only.
If the keyring is unavailable, the hidden prompt uses launch-only storage.
The launch-only key also applies to conversations opened in that process.

The positional command is available when you already know the settings.

```text
/provider add lab https://example.net/gateway/v1 team/model --key-env LAB_API_KEY --context 65536
/model lab:team/model
```

## Save and activation behavior

- The guided fields share validation with the positional command. Validation
  and review use local state. API keys belong in the later hidden prompt.
  URL user information, query strings, and fragments are rejected.
- Leaving before **Save and select** discards the draft. The existing atomic
  TOML writer preserves unrelated settings and refuses duplicate instance
  names or a concurrent file change. A saved profile entry is available in the
  current launch.
- After a save, cancelling key entry keeps the endpoint available for later
  setup from `/provider`. The current route remains active until the new
  client is ready. The existing disabled-startup recovery can build the new
  client even when the original backend failed to initialize.

The terminal integration fixture starts from an unavailable backend and
cancels an unsaved draft in each client. It then creates the endpoint through
the AVUI model picker or the classic `/provider add` prompt and supplies a
temporary key. The loopback server checks the authorization header and the
namespaced model ID. The profile, history, and terminal capture are scanned
for the key.
See [the terminal fixture](../tests/integration/test_provider_setup.py).
