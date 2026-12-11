# llmcore HTTP observations for Wairu traces

Wairu passes an optional attempt-scoped capture to llmcore. The OpenAI adapter
observes model requests to Chat Completions and Responses through the OpenAI
SDK and through the direct HTTP transport. OpenRouter observes Chat Completions
through those same transports and its own SDK. DeepSeek and Kimi keep their
native Chat Completions coverage. Anthropic observes Messages through its SDK
and direct HTTP transport. Each adapter opts into the paths it owns.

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

The private request observation may carry the fixed values
`chat_completions`, `responses`, or `messages`. The field is optional
so saved captures and older producers continue to work. The CLI and
terminal trace browser display the endpoint family when it is available.
The shareable report keeps its existing allowlist of lifecycle evidence.

Metadata capture retains up to eight exchanges and 24 response progress
observations per exchange and fingerprints bodies up to 4 MiB. The optional
private body stream uses the existing 1 MiB per-direction cap and Wairu's
workspace and expiry controls. Provider payloads can contain prompts, tool
data and opaque provider replay state. Raw body retention requires the existing
explicit opt-in.

## Verification

The installed OpenAI fixtures cover buffered and streamed requests through
both transports for Chat Completions and Responses. They check that HTTP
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

### Claude Messages

The Anthropic adapter scopes the capture to generation sends. HTTPX and the
SDK use the same narrow `POST /v1/messages` endpoint matcher. Model listings
and `/v1/messages/count_tokens` stay outside the model exchange. The SDK
continues to own retries and each retry has its own exchange within the
original attempt. [Messages API reference](https://platform.claude.com/docs/en/api/http/messages)

The installed AVUI fixtures cover both transports, including a semantic
failure when HTTP 200 drains before `message_stop`. That exchange can have
a confirmed HTTP end while the journaled tool proposal stays pending.
When Wairu dies while the stream is still open, the trace shows the last
observed byte count with an unconfirmed end. With private retention opted
in, the request is available for exact inspection and the response remains
unsealed. A live caller that closes a traced stream records the close.

Buffered fixtures verify HTTP 400 and an SDK retry after HTTP 503. The
shareable export includes lifecycle evidence while withholding endpoint
labels, byte measurements, fingerprints, and body contents.
[Installed Anthropic fixtures](../tests/integration/test_anthropic_stream_recovery.py)

### Council passages on the wire

A source-granted council recorded with `--trace-context --trace-http` can
compare its admitted passages with the outgoing Chat Completions, Claude
Messages, or OpenAI Responses request. The body callback and HTTP metadata
carry the same fixed endpoint category. The recorder checks that category,
the provider attempt, exchange number, and complete request length before
publishing a result. Older unlabeled body callbacks can still supply legacy
Chat Completions evidence.

The probe reads the one user text slot. It accepts inline text or a single
native text block in the endpoint's message list. Responses can also carry a
bare text input. Multiple user slots, mixed content blocks, an inconsistent
endpoint, or a truncated body yield an unavailable comparison. The probe
checks the scoped brief identity before comparing individual passage
identities and content. [Claude Messages content](https://platform.claude.com/docs/en/api/http/messages/create) · [OpenAI Responses input](https://developers.openai.com/api/reference/resources/responses/methods/create)

`wairu trace inputs FILE ATTEMPT` reports both the prepared adapter input
match and the observed positions for each admitted passage at the HTTP
boundary. The probe checks up to 24 admitted passages in a request no larger
than 1 MiB. It retains the outcomes and positions in the private trace.
Temporary request bytes stay at the callback boundary. Shareable exports
omit the passage evidence.

The mixed-council fixture records a Claude seat, an OpenAI Responses seat,
and a Claude facilitator. Direct calls use the output-cap parameter declared
by the selected adapter. Requests to both providers carry the 1,200-token cap.
The fixture changes and reorders the facilitator's serialized passages after
preparation, then removes one. Offline inspection
reports a matching prepared query and the distinct matched, changed, and
absent wire outcomes. Both seats keep their original grants, and the
facilitator sees only common passages.
[Mixed-council fixture](../tests/integration/test_council_native_wire.py)

## Sustained trace load

Run the benchmark with the installed preview and its populated tokenizer cache.
The working directory holds temporary fixture workspaces and private captures
for the duration of the command.

```sh
taskset -c 0-3 /av/venvs/wairu/bin/python -B benchmarks/trace_transport.py /av/venvs/wairu
```

Each trial launches a fresh client for each mode and rotates their order.
Twelve asynchronous Lite dispatchers share one OpenRouter direct HTTP client.
The loopback server supplies the configured model catalog and a 64-chunk
response. The benchmark checks every visible reply, and the server verifies
identical request bodies across modes. The client permits only loopback
connections during the measurement.

The reply timer starts before recorder creation and ends when Lite returns.
The closed-turn timer also includes closing the active recorder and its body
writer. Throughput includes both. Peak RSS is measured per client process after
each run. Storage includes trace JSONL and the private body store's sealed files
and binding. The benchmark reopens each measured capture after timing. It
reports missing metadata events and body directions whose verified byte counts
differ from the fixture. This comparison covers long text streams and local
disk retention under concurrency.

### Four-core Linux baseline

The measurement used four physical cores of an AMD Ryzen 7 3800X
(`taskset -c 0-3`), Linux 6.8, ext4 on local NVMe, Python 3.11.15 and HTTPX
0.28.1. Wairu was at `c956ae1`, with llmcore 0.53.0 and its eight preview
patches. Each of the nine runs warmed up with 12 turns and measured 120 more.
Each turn sent 188 request bytes and received 273,469 response bytes carrying
256 KiB of visible text. The loopback fixture paced eight groups of SSE frames
at 2 ms intervals, followed by the terminal choice.

| Mode | Reply median / p95 | Closed-turn median / p95 | Turns/s | Peak client RSS | JSONL bytes/turn | Private store bytes/turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disabled | 431 / 635 ms | 431 / 635 ms | 26.86 | 471 MiB | 0 | 0 |
| Semantic and HTTP metadata | 508 / 686 ms | 520 / 705 ms | 23.74 | 472 MiB | 6,930 | 0 |
| Metadata and private bodies | 562 / 737 ms | 585 / 766 ms | 19.87 | 474 MiB | 6,771 | 273,999 |

Latency and throughput are medians across the three trial statistics. RSS is
the largest observed client peak. Bytes per turn are averages over the
measured turns. All 1,080 measured replies matched the fixture. There were
zero missing file events, missing HTTP observations, or incomplete captures
across 720 traced turns. All 720 retained request and response directions
matched their expected byte counts.

| Trial | Disabled closed-turn p95 | Metadata overhead | Bodies overhead |
| --- | ---: | ---: | ---: |
| 1 | 610.4 ms | 9.7% | 30.1% |
| 2 | 648.0 ms | 8.8% | 14.8% |
| 3 | 635.0 ms | 11.0% | 20.7% |

The metadata mode exceeded the proposed 5% closed-turn p95 overhead target
in every trial. The measured delta includes context preparation, streaming
observation, file writing and recorder closure. This comparison establishes
the baseline for profiling those costs under sustained load. Live-provider
timing and slower storage remain separate qualification cases.
[Benchmark source](../benchmarks/trace_transport.py)

### Publish ready records together

Each recorder publishes the file header synchronously. Its single producer
still allocates one sequence number per event, including events dropped at
capacity. The writer takes up to 32 already queued rows at a time and publishes
them in one line-buffered write. A row that arrives alone can publish
immediately. The queue bounds waiting records, and at most one batch is in
flight per file. Closing queues the final loss count and footer behind any
waiting records.

Provider capability checks reuse parameter names for stable Python methods
and for the llmcore policy constructor. A custom signature or wrapper keeps
its normal runtime inspection. Trace contents still follow the existing
attempt and exchange validators.

A paired comparison alternated the previous recorder from `350f26c` and
the batched recorder for six independent runs of 120 measured turns. It used
the same loopback fixture with 12 concurrent turns and pinned four-core
affinity. The median trial statistics for semantic and HTTP metadata were:

| Recorder | Closed-turn median | Closed-turn p95 | Turns/s |
| --- | ---: | ---: | ---: |
| Previous | 494.5 ms | 670.6 ms | 23.69 |
| Batched | 469.8 ms | 641.7 ms | 24.94 |

All 720 paired captures contained the expected records and response byte
counts. The newer recorder improved the median trial p95 by 4.3% relative to
the earlier recorder. This comparison measures the change in the recording
path under a constant capture mode.

The full 1,080-turn run at `a7185a6` compared all three capture modes. The
metadata mode met the 5% p95 overhead target in two trials. The third still
exceeded it.

| Trial | Disabled closed-turn p95 | Metadata closed-turn p95 | Metadata overhead | Private-body closed-turn p95 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 637.3 ms | 666.3 ms | 4.5% | 726.7 ms |
| 2 | 602.9 ms | 617.3 ms | 2.4% | 774.3 ms |
| 3 | 581.0 ms | 679.3 ms | 16.9% | 746.1 ms |

All 720 traces and 720 retained body directions passed the fixture checks.
Peak client RSS was 471 MiB with either metadata or capture disabled, and
475 MiB with body retention. The repeat demonstrates lower recording cost
in the paired comparison and leaves the sustained p95 gate open.

### Await trace closure in the event loop

Each capture owns its file writer. Once the writer closes the file, it signals
a completion future. Interactive turns and council runs await that future
directly, so trace closure can finish even when the default executor is busy.
With body retention enabled, close also drains the body writer. Synchronous
callers can wait for the same completion from the calling thread.

Closing queues one footer with the original exit code and loss count. If a
caller cancels its wait, the writer can still finish that footer. A later call
can await the same completion. An interrupted or failed writer leaves the
available prefix readable, and readers require a valid footer for completion.

In the paired experiment, sharing four writer threads raised median-trial
p95 from 629 ms to 706 ms. The recorder keeps a dedicated writer per file.
Awaiting closure directly cut out the executor dependency in the saturation
test. Its paired latency results varied, with median-trial p95 rising from
701 ms to 722 ms, so this change addresses executor contention.

### Use reported stream totals

When the provider reports valid usage on a completed ordinary stream, llmcore
uses those totals for live counters and saved messages. Missing or
inconsistent totals still trigger local counting. See the
[streamed usage contract](LLMCORE_BUFFERED_NATIVE_REPLIES.md#provider-reported-usage-on-saved-replies).

A paired comparison kept metadata tracing and the Wairu recorder fixed and
varied only the llmcore usage path. Each variant ran three trials of 120
measured turns with 12 concurrent streams on the same four physical cores.
All 720 traces had the expected records and response byte counts.

| Usage path | Closed-turn median | Closed-turn p95 | Turns/s |
| --- | ---: | ---: | ---: |
| Recount reply locally | 446.3 ms | 627.1 ms | 25.75 |
| Use reported totals | 182.2 ms | 263.2 ms | 63.24 |

Using provider totals reduced median-trial p95 by 58.0% on this long-stream
fixture. The full run used Wairu at `978c7ac` and llmcore 0.53.0 with all
nine preview patches. It verified 1,080 identical replies, 720 complete
traces and 720 retained body directions, with zero record gaps.

| Trial | Disabled closed-turn p95 | Metadata closed-turn p95 | Metadata overhead | Private-body closed-turn p95 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 222.8 ms | 339.4 ms | 52.3% | 485.6 ms |
| 2 | 191.5 ms | 265.3 ms | 38.5% | 514.1 ms |
| 3 | 220.4 ms | 279.0 ms | 26.6% | 457.7 ms |

Absolute latency fell in all three modes. Metadata still exceeded the
5% overhead target in every trial against the faster disabled baseline.
Median throughput was 81.19 turns/s with capture disabled, 60.96 with
metadata and 32.95 with private body retention. Peak client RSS was
275 MiB for disabled and metadata modes and 280 MiB with body retention.

### Validate the projected observation once

The live recorder projects its allowlisted fields before checking their
values and phase. It queues that same validated mapping. Saved captures
project the same fields from the surrounding file record and use the same
checks for request, headers, progress, and terminal observations.

llmcore retains the latest valid provider-reported model for each attempt.
A repeat of the current label needs no further validation. A different label
must pass the same checks before replacing it. Usage and chunk counts still
update independently of the label.

The paired test kept metadata capture enabled and alternated the previous
and updated implementations for three trials of 120 measured turns each,
at 12 concurrent turns on four physical cores. All 720 replies and traces
passed the fixture checks, with zero missing records.

| Validation path | Closed-turn median | Closed-turn p95 | Turns/s |
| --- | ---: | ---: | ---: |
| Previous | 184.4 ms | 269.1 ms | 61.23 |
| Project once and reuse current label | 178.3 ms | 268.4 ms | 63.31 |

Throughput rose 3.4% and closed-turn median fell 3.3%. Closed-turn p95 varied
across trials and the 5% overhead target remains open.
