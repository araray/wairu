# llmcore HTTP observations for Wairu traces

Wairu passes an optional attempt-scoped capture to llmcore. The OpenAI adapter
observes model requests to Chat Completions and Responses through the OpenAI
SDK and through the direct HTTP transport. OpenRouter observes Chat Completions
through those same transports and its own SDK. DeepSeek and Kimi keep their
native Chat Completions coverage. Each adapter opts into the paths it owns.

## Adapter contract

| Boundary | Evidence |
|---|---|
| Request hook | One exchange number per admitted HTTP send or retry. Record the fixed endpoint family and the available buffered byte count and fingerprint. Never pre-read an unbuffered request. |
| Response hook | Record the HTTP status, fixed content encoding category and body observation mode. Attach the observer to that response so a different task may consume it. |
| Response read | Count raw fragments as the HTTP reader pulls them. Record a bounded sample and exactly one terminal observation when available. Pass the original fragments through unchanged. |
| Buffered response | Measure the bytes already materialized by the client. The content encoding category still describes the original response header. |
| Unobserved boundary | Keep the last proven state. A lost or interrupted client may leave a request and a response prefix with an unconfirmed end. |

The SDK uses its default client with event hooks and the SDK's HTTPX2 stream
type. The direct transport uses equivalent hooks and the HTTPX stream type.
The provider scopes the capture around the send and the first pull of a lazy
direct stream. The scope closes before the result is returned. Request
parameters, provider routing, SDK retry behavior and chunk delivery follow the
existing provider path. Endpoint recognition is limited to POSTs on the
supported paths. URLs and authorization headers are excluded.

The OpenRouter SDK receives an async HTTPX client through its public client
argument. llmcore owns and closes that client. The observer wraps the response
attached to the original SDK send, so streaming bytes stay attributed to the
same attempt and exchange after the send returns. A client can stop reading at
the SSE terminator. The trace reports a close when the reader reaches that
boundary before HTTP EOF.

An HTTP status and end of body prove transport observations. A provider can
return a semantic error or an incomplete tool proposal in a fully observed
HTTP body. The native parser and existing recovery journal still determine
whether a tool step can proceed.

## Wairu projection

The private request observation may carry the fixed values chat_completions
or responses. The field is optional so saved captures and older producers
continue to work. The CLI and terminal trace browser display the endpoint
family when it is available. The shareable report keeps its existing allowlist
of lifecycle evidence.

Metadata capture retains up to eight exchanges and 24 response progress
observations per exchange and fingerprints bodies up to 4 MiB. The optional
private body stream uses the existing 1 MiB per-direction cap and Wairu's
workspace and expiry controls. Provider payloads can contain prompts, tool
data and opaque provider replay state. Raw body retention requires the existing
explicit opt-in.

## Verification

The installed CLI fixture suite covers buffered and streamed requests through
both transports for both endpoint families. It checks that HTTP
evidence survives a process restart, a rejected reasoning effort leaves HTTP
400 evidence, and an incomplete streamed response cannot authorize an edit.
The shareable export is checked for the absence of endpoint labels, private
byte measurements and fingerprints.

The OpenRouter fixtures exercise an installed AVUI run on each transport.
An error event inside HTTP 200 leaves its observed status alongside the failed
model round. The native SDK fixture records a buffered success, an HTTP 400 and
a 503 followed by 200 on an SDK retry. The retry has its own exchange and
response fingerprint under the original attempt. A separate process cut while
bytes are arriving preserves the exact response prefix count. The private
request body is available when retained and the interrupted response has no
sealed body.
[Installed OpenRouter fixtures](../tests/integration/test_openrouter_stream_recovery.py)
