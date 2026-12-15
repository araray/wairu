# Python and integration API reference

Wairu is primarily a CLI. This page separates the interfaces you can build on
from internal modules that change without notice.

## Interface support levels

| Interface | Status | Where it is defined |
|---|---|---|
| CLI commands and flags | Supported. `--help` output is authoritative. | `src/wairu/cli/main.py`, `src/wairu/cli/commands/` |
| Headless `json` / `jsonl` output and exit codes | Supported, versioned (`version: 1` frames). | [Headless output](headless-output.md) |
| JSON printed by inspection commands (`turn show`, `swarm status`, `budget show`, `council show`, ...) | Supported for reading; add fields defensively. Several carry a `schema` field such as `wairu.tool.result.v1` or `wairu.goal.watch.v1`. | each command |
| Local companion protocol (`wairu host`) and its Python client `wairu.host.client` | Supported for local integrations. Protocol major `1`, minor `0`. | `src/wairu/host/protocol.py`, `src/wairu/host/client.py` |
| ACP v1 agent (`wairu acp`) | Conditional: needs the `acp` extra (`agent-client-protocol`). | `src/wairu/host/acp.py` |
| MCP server (`wairu mcp serve`) | Conditional: needs the `mcp` extra. Read-only tools by default. | `src/wairu/plugins/mcp_server.py` |
| Package exports `wairu.__version__`, `WairuError`, `ConfigurationError`, `PluginError`, `SessionError` | Supported. | `src/wairu/__init__.py`, `src/wairu/exceptions.py` |
| Everything else under `wairu.*` (`wairu.sessions`, `wairu.repl`, `wairu.tui`, `wairu.cli.commands`, `wairu.plugins` internals) | **Internal.** No compatibility promise. | |

The package docstring in `src/wairu/__init__.py` mentions `REPLSession` and
`run_command` "for programmatic use". Treat those as internal entry points:
their signatures follow CLI needs and change often. Prefer the CLI, headless
JSONL, or the host client.

## Companion host client (`wairu.host.client`)

The host is a local, owner-only JSON-lines RPC server bound to one workspace.
Each request is `{"v": 1, "id": "...", "method": "...", "params": {...}}` and
each reply is either `{"v", "id", "result"}` or `{"v", "id", "error"}` with
`error.code` and `error.message`. Frames are limited to 256 KiB.

### Connecting

```text
# Async context manager that launches wairu host in the workspace
connect_host(workspace, *, read_only=False, request_timeout=10.0,
             command=("wairu", "host"), env=None)

# Async context manager for a running wairu host --socket PATH (Linux, same OS user)
attach_host(socket_path, *, workspace=None, request_timeout=10.0)
```

`connect_host` runs `wairu host` from `PATH` by default; pass
an absolute command path if needed. Both helpers
negotiate `hello` before yielding. `attach_host` refuses sockets owned by
another user and, with `workspace=`, a host bound to a different directory.

### `HostClient`

| Member | Purpose |
|---|---|
| `hello: dict` | Negotiated `major`, `minor`, `max_frame`, `instance_id`, `workspace`, and `capabilities` (list of method names). Check capabilities before calling optional methods. |
| `await call(method, **params) -> dict` | Raw request. Raises `HostError` (from `wairu.host.protocol`) for protocol errors and `HostConnectionError` when the connection is unusable; reconnect and re-read state after the latter. |
| `transcript_pages(turn_id, *, after_seq=0, through_seq=None, limit=50, follow=False, include_tool_text=False)` | Async iterator over committed turn records. |
| `conversation_pages(anchor_turn_id, *, after_position=0, through_position=None, limit=50, follow=False, include_tool_text=False, include_darwin=False, include_controls=False)` | Conversation-wide positions. Mixed controls require Darwin support. |
| `browse_conversations(...)`, `read_conversation_history(session_id, ...)`, `read_conversation_usage(anchor_turn_id)` | Conversation discovery and usage. |
| `read_live_response(turn_id, *, conversation=False)` | Transient streaming text and tool progress. |
| `turn_tools(turn_id, *, attempt=None)`, `read_turn_attempts(...)`, `read_tool_receipt(...)`, `turn_diff(...)` | Recorded request and tool evidence. |
| `submit_turn(anchor_turn_id, command_id, *, at, text, response_schema=None)`, `turn_submission(...)` | Queue a prompt at a settled conversation cursor (control connections). |
| `pause_target` / `pause_turn`, `cancellation_target` / `cancel_turn`, `steer_turn`, `provider_recovery` / `authorize_provider_retry`, `inspect_archive` / `archive_turn` | Recovery controls; each takes an exact reviewed cursor `at`. |
| `pending_question`, `read_question`, `answer_question` | Recorded questions. |
| `list_jobs`, `read_job`, `stop_job`, `detach_job`, `job_completions` | Persistent jobs linked to a turn. |
| `artifacts`, `open_artifact`, `find_artifact`, `artifact_catalogs` | Verified retained artifacts (digest-checked). |

For methods that take a `command_id`, generate one UUID per intended action
and reuse it until you see a receipt. Other controls take the cursor or
digest of the exact decision you reviewed. A `--read-only` host rejects
control methods.

### Example: read the latest recorded turn

This mirrors the example in [USAGE.md](../../USAGE.md#attach-a-companion-client-to-a-recorded-turn).

```python
import asyncio
from pathlib import Path

from wairu.host.client import connect_host


async def main() -> None:
    async with connect_host(Path.cwd(), read_only=True) as host:
        latest = (await host.call("session.list", limit=1))["streams"]
        if not latest:
            print("No recorded turns in this workspace.")
            return
        turn_id = latest[0]["id"]
        async for page in host.transcript_pages(turn_id, limit=10):
            print(turn_id, page["turn_state"], page["next_after"], len(page["records"]))


asyncio.run(main())
```

[Run this client against a workspace](../examples/inspect_turn.py). The
reader starts at zero so an existing turn produces a transcript. Requesting
only events after the latest snapshot tail can give an empty page for
a fully completed turn.

![The client pages up to a fixed tail and reconnects after its last processed record](../diagrams/host-pages.svg)

### Cursor contract

| Operation | Position you store | Why it matters |
|---|---|---|
| Read a turn | `next_after` for that turn, passed back as `after_seq` | A journal sequence belongs to one stream |
| Read a conversation | `next_after` for the conversation, passed back as `after_position` | Two turns can both contain a record with `seq=5` |
| Display live progress | No durable cursor from the temporary text | Replace it with committed records on reconnect |
| Answer a pending approval | `through_seq` on the reviewed request, supplied as `at` | A later cursor could describe different arguments |

For a finite view, the iterator holds the first page’s tail while fetching
the remaining pages. With `follow=True` it then polls for later commits
until a terminal state. A paused turn can remain open to following.
For bounded requests, cancel the consumer or use a deadline around the
iteration. A request timeout applies to an individual RPC.

Write the processed rows and checkpoint together. If they live in different
stores, make the destination idempotent by workspace, turn ID and journal
sequence. Persisting the cursor first risks a gap. Persisting the records
first can produce duplicates after a crash. A JSONL event counter from a
separate CLI invocation cannot replace this cursor.

### Failures and recovery

| Signal | Meaning | Client action |
|---|---|---|
| `HostError` | A protocol error was returned | Read `exc.error["code"]` and `exc.error["message"]`. Correct bad parameters or reload the reviewed state |
| `HostConnectionError` | The reply or connection is unusable | Open a new connection and look for a receipt before repeating a control |
| `ValueError` before sending | A local value, identifier or frame size is invalid | Validate inputs, request a smaller page or use a range reader. Catch `HostError` first because it derives from `ValueError` |
| Missing capability | The negotiated host lacks the required method or extension | Hide that action and use a supported read path. Preserve the recorded work |
| Changed request digest | The proposed action differs from the one displayed | Read the replacement and ask for a fresh decision |

Pass an explicit workspace to `attach_host` if you manage more than one
repository. Treat command lines, model text and artifact bytes as private.
Request `include_tool_text=True` only where the viewer needs it. See the
[client implementation](../../src/wairu/host/client.py) and
[protocol definitions](../../src/wairu/host/protocol.py).

### Example: approve one pending tool call

This fragment belongs inside an async application. Supply `workspace`,
`turn_id` and `request_id`. Implement `review_with_operator` to return a
boolean only after the operator reviews the complete proposal. If the
operator closes the view, stop before calling `interaction.decide`.

```python
async with connect_host(workspace) as host:           # writable host
    record = await host.call("interaction.read", turn_id=turn_id, request_id=request_id)
    if record["state"] == "pending":
        # Application callback. Display the entire record, including any diff.
        approved = await review_with_operator(record)
        await host.call("interaction.decide", turn_id=turn_id, request_id=request_id,
                        arguments_sha256=record["arguments_sha256"],
                        at=record["through_seq"], approved=approved)
```

`interaction.read` returns `state` = `pending`, `decided`, or `settled`, plus
`through_seq`. `interaction.decide` requires `turn_id`, `request_id`, `at`,
`approved`, and `arguments_sha256`, and accepts an optional
`denial_reason`. If the reply is lost, reconnect and replay the same
decision or read the request again.

## ACP (conditional)

`wairu acp` serves recorded Lite sessions over ACP v1 on stdio. Install with
the `acp` extra; without it the command prints `Install Wairu with the acp
extra to use this command.` and exits 2. See
[Use Wairu from an ACP editor](../guides/editor-acp.md). Wairu-specific ACP
extensions use the `wairu.dev/` metadata namespace, for example
`_meta["wairu.dev/responseSchema"]` on `session/prompt` and the
`_wairu.dev/applyReviewedEdit` request for editors that advertise
`"wairu.dev/versionedEdit": 1`.

## MCP server (conditional)

`wairu mcp serve` exposes Wairu's built-in tools to another agent over stdio,
or `--sse HOST:PORT` / `--http HOST:PORT`. Mutating tools are hidden unless
named with `--allow TOOL` or `[wairu.mcp.serve] allow`.
