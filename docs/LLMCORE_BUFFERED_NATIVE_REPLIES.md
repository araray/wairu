# llmcore native reply recovery

Wairu uses the selected adapter's native assistant replay metadata in buffered
tool loops. For an OpenAI Responses request with `store: false`, that metadata
includes the opaque reasoning items returned alongside function calls. The
assistant message must retain those items so the next request can pair the
original call and its result with the reasoning that preceded it.
[OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)

## Choose buffering for new Lite requests

In the Wairu configuration, set `stream_text = false` to buffer text-only
requests on a direct route. The setting defaults to `true`. Use `stream_tools`
for requests that offer tools or send their feedback. Set both to `false` to
buffer both kinds of new requests.

```toml
[wairu.protocol]
stream_text = false
stream_tools = false
```

Authorized replay uses the transport recorded for the original request.
Provider settings such as `responses_api` control which API serves the request.

## Producer contract

- When native tool retention is enabled, use the actual serving adapter's
  `assistant_replay_metadata(response)` before persisting the assistant.
  Keep it on the original assistant occurrence together with the exact call
  IDs and original argument strings. The existing completion seal covers
  that same assistant and its metadata.
- Build provider and usage metadata from the serving request. Record proposal
  rejection only from the producer's native group validation.
- If a buffered response reports an output cap or content filtering and
  contains a function proposal, stop before exposing it through raw-response
  inspection or saving a completion. The original input remains the recovery
  boundary. A truncated text reply without a proposed effect can still be
  saved under the existing behavior.
- Keep opaque provider replay data in native conversation history. Display and
  trace views use their existing projections.

## Preview build and verification

The preview applies the llmcore patches in `deploy/patches` in filename order
to its pinned source archive. The bundle records that source revision, the
digest of the ordered patch contents and the final wheel digest. Once these
producer changes land upstream, advance the llmcore pin and remove the
corresponding patches.

The installed acceptance test selects `openai:gpt-6-luna` with an exported
fixture key and a loopback Responses endpoint. The fixture checks the exact
reasoning item, function arguments and matching result on every subsequent
request. A process cut at the edit approval must retain the original approval,
leave the file unchanged until approval and run the verifier once. The
incomplete-response case supplies a syntactically valid edit at the token
cap and requires recovery to stop at the original incomplete request.
See [the installed integration tests](../tests/integration/test_openai_responses_recovery.py).

## OpenAI stream receipts

The direct OpenAI adapter advertises terminal receipt support with
`responses_api = "auto"` or `"always"`. Its Responses normalizer compares the
terminal response identity, visible text and exact function arguments against
the stream. It binds each argument delta to its output item. Once the snapshot
verifies, llmcore includes the terminal reasoning items in the completion seal.
llmcore requests this verification for calls with saved completion keys. The
host waits for a clean drain and a matching saved completion before showing a
tool for approval.
[OpenAI streaming event reference](https://developers.openai.com/api/reference/resources/responses/streaming-events)

Disconnects, conflicting terminal arguments and incomplete responses with
proposed calls leave the original attempt pending. They produce no executable
proposal or automatic resend. The SDK and HTTP transports share the same
normalizer. Chat Completions uses llmcore's native terminal-choice validation.
The fixture verifies both Responses transports, the buffered profile and
all three failures through the installed Wairu entry point.

## Reasoning effort on recorded streams

The local stream capability check accepts a target containing an exact
configured instance and model. It checks the loaded adapter without invoking
route planning or creating a provider. An explicit effort on a recorded
stream requires that target and the same adapter at dispatch. The explicit
target bypasses default pools and classifiers. Routing hints that can change
the target keep the buffered path.

The recorded request keeps its selected effort across tool feedback rounds
and recovery. The OpenAI adapter sends an explicitly selected effort without
applying learned parameter rewrites. An upstream rejection leaves the
original attempt pending for inspection. The fixtures exercise the exact
effort after a restart, a competing default pool and a rejection that would
otherwise have retried at another level.

## OpenRouter Chat Completions

llmcore advertises saved stream receipts for the OpenRouter Chat Completions
profile. The OpenAI-compatible SDK, HTTPX and the OpenRouter SDK all use the
same tool-call verifier and replay assembly. An OpenRouter instance with a
custom name still uses the OpenRouter wire fields. A recorded request sends
the exact selected effort and leaves the attempt unresolved if it is refused.

The terminal choice binds the final reasoning details to the assistant that
proposed the tools. llmcore reads the remaining events to capture trailing
usage and detect late failures. An HTTP 200 error event, missing final choice
or reasoning arriving after that choice leaves the turn at the original
request. Closing a verified SDK stream releases the response. The following
request must carry the original reasoning details, native call identifiers and
argument strings, with each matching tool result. [OpenRouter reasoning](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens#preserving-reasoning-blocks) · [OpenRouter streaming](https://openrouter.ai/docs/api_reference/streaming)

The installed AVUI fixtures cover all three transports. They select an explicit
effort, cut the host while an edit approval is pending, and verify one edit and
one verifier run after reopening. The failure fixtures use a named OpenRouter
instance and verify that the interrupted proposal has no approval or effect.
[Installed integration tests](../tests/integration/test_openrouter_stream_recovery.py)

### Bind discovery to the OpenRouter endpoint

An OpenRouter instance with a configured gateway uses that gateway's
authenticated OpenAI-compatible model listing. This rule applies to context
preparation when chat starts as well as explicit model discovery. The default
OpenRouter endpoint keeps its public, paginated catalog and rich reasoning
metadata. A listing entry with no declared context window stays visible with
an unknown window. For context sizing, the adapter can still use a valid local
card, a cached reported window, or its existing numeric fallback.

## Anthropic Messages receipts

With recorded Lite and `[wairu.protocol] stream_tools = true`, a direct
Anthropic route can use saved stream completions. The pinned preview includes
llmcore's Anthropic SDK extra. Both `backend = "sdk"` and `backend = "httpx"`
use the same native verifier. The HTTPX transport also checks complete SSE
frames and the agreement between event names and their JSON types.

The verifier requires one assistant message start, one start and stop per
ordered content block, a consistent stop reason, and `message_stop` followed
by a clean drain. Text can arrive while the message is still in progress.
Tools are released as one group after the complete message verifies. A
closed block must retain its own indexed deltas. A cap or interruption on a
tool-bearing reply leaves the original request pending. [Claude streaming events](https://platform.claude.com/docs/en/build-with-claude/streaming)

llmcore retains exact assembled function argument strings in its tool
envelope. The saved assistant also retains ordered native blocks for replay,
including signed and redacted thinking, so the next request can pair the
original assistant with its tool results. The signature is preserved as
opaque data. The existing tool admission and approval checks still control
effects. If validation rejects the group, the saved rejection carries no
native tool blocks into the correction request. [Claude thinking and tool use](https://platform.claude.com/docs/en/build-with-claude/thinking)

Provider usage combines the input counts from the opening message with the
cumulative output counts from the message deltas. Usage can fall back to an
estimate if the full pair of provider counters is unavailable.

The installed terminal fixture selects an explicit effort, reads a source
file, and kills the process with edit approval pending. The successor opens
the original approval and performs one exact edit and one verifier run. The
loopback server checks the original signed blocks, tool IDs and arguments
on subsequent requests. A missing `message_stop` leaves an unconfirmed
request across restart. The fixture also checks that rejected signed calls
stay out of the next request on both buffered and streamed paths.
[Installed Anthropic fixtures](../tests/integration/test_anthropic_stream_recovery.py)

## Provider-reported usage on saved replies

The serving adapter can declare the default denomination of its response's
cost field. OpenRouter declares USD because its request cost is measured in
USD-denominated platform credits. Explicit wire denominations take priority.
Absent denomination, negative or nonfinite amounts, and other currencies
contribute no USD measurement. An explicitly observed zero is valid. With
BYOK the reported amount reflects the gateway charge. Upstream invoices are
separate. [OpenRouter usage field](https://learn.openrouter.ai/courses/first-request/read-the-response) · [OpenRouter credit and billing terms](https://openrouter.ai/support/)

Save reasoning tokens only when measured and within the reported output
count. The Responses normalizer preserves the difference between a measured
zero and an omitted reasoning count. Buffered and settled streamed replies use
the same usage contract. The latter includes usage sent after the terminal
choice. The existing saved conversation view totals the provider-reported
fields independently of model-card estimates. The installed tests verify the
totals from `/usage session` after a process restart.

Ordinary Lite text streams also use the complete provider totals after the
stream drains. The saved assistant and the current run's metering receive the
same input and output counts, with provider provenance recorded on the
assistant. A missing, inconsistent or interrupted usage observation keeps
the local count path. Guarded and receipt-backed streams keep their existing
settlement requirements.
