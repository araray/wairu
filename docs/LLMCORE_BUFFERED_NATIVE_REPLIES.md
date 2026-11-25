# llmcore buffered native replies

Wairu uses the selected adapter's native assistant replay metadata in buffered
tool loops. For an OpenAI Responses request with `store: false`, that metadata
includes the opaque reasoning items returned alongside function calls. The
assistant message must retain those items so the next request can pair the
original call and its result with the reasoning that preceded it.
[OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)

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

The preview applies `deploy/patches/llmcore-buffered-native-replies.patch` to
its pinned llmcore source archive. The bundle records the llmcore source
revision, patch digest and final wheel digest. Once the producer changes land
upstream, advance the llmcore pin and remove this patch.

The installed acceptance test selects `openai:gpt-6-luna` with an exported
fixture key and a loopback Responses endpoint. The fixture checks the exact
reasoning item, function arguments and matching result on every subsequent
request. A process cut at the edit approval must retain the original approval,
leave the file unchanged until approval and run the verifier once. The
incomplete-response case supplies a syntactically valid edit at the token
cap and requires recovery to stop at the original incomplete request.
See [the installed integration tests](../tests/integration/test_openai_responses_recovery.py).
