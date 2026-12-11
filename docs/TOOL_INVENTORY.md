# Session tool inventory and source readiness

The operator can inspect the current tool catalog and understand why a tool is
eligible, deferred, persona-blocked, or absent from the available local snapshot.
`/tools` and its subcommands share the same projection in the classic REPL and
AVUI. AVUI can run the inspection while a model response streams.

| View | Authority and behavior |
|---|---|
| `/tools` | Current dispatcher entries after name precedence, with blocked entries omitted |
| `/tools all` / `search TERMS` | The same local entries, including active-persona restrictions |
| `/tools explain TOOL` | One known definition with its declared risk, execution location and permissions, effective catalog approval policy, and rune identity when registered |
| `/tools sources [SOURCE]` | Source readiness at a glance. Select one source for build availability, platform, owner grants and observed authentication |
| `/tools saved [TURN [SEQUENCE]]` | Opening or selected model-attempt receipt for a recorded turn |

The dispatcher uses its existing first-wins and deferred-tool rules. The
inventory shows baseline eligibility. Generated tools, request budgets,
planning filters, route decisions, and per-call grants still apply at turn
admission. “On demand” means that the normal Lite request can discover a tool
through `find_tools` when the active policy permits it. Use `/context DRAFT`
for the request preview and the recorded trace for past provider attempts.

Inspection consumes already registered direct tools, the local swarm grant,
and ready MCP and Grimoire catalogs. Policy is applied to a copy. It can report
an override for a known definition before the first dispatch registers that
definition as a rune. The inspection does not start a source, import an
extension, change the session catalog, invoke a tool handler, or issue a model
request.

The source view uses the loaded configuration, including disabled MCP entries,
and updates only when a new configuration is accepted. It uses an executable
lookup for stdio and the last transport observation for MCP authentication.
The report carries counts and dispositions. Endpoints, arguments, environment
variables, and header values stay in the effective configuration. The local
llmcore model card supplies the selected route's tool-calling declaration.
Build availability, runtime health, and configured approvals are separate.

Qualification covers a disabled source and an enabled source with a missing
executable. The installed AVUI fixture inspects a cold server before its
process starts and reopens a cached definition after the reload changes its
approval policy. Another case inspects a blocked tool during an active stream
and verifies the remaining assistant text reaches the same transcript block.

## Recorded model attempts

Recorded Lite attempts attach a versioned inventory to their existing
`attempt.started` journal receipt. Wairu captures the ordered definitions at
the llmcore call boundary, after deferred activation and request recovery
options have been applied. Each definition digest binds its name, description,
and parameter schema. The runtime digest connects it to the turn's existing
admission contract. A digest covers the full ordered list of prepared definitions. The
displayable rows are capped at 128 per section and include the full counts.
The receipt serializes names, digests, and selected policy and source status
fields. REPL and ACP record observed source readiness. Other hosts can report
that this part of the snapshot was unavailable.

The reader verifies the committed journal row digest and snapshot digest. It
uses the next attempt as a boundary when looking for a matching outcome, so a
retry's reply cannot confirm its earlier interrupted attempt. An older receipt
can have an outcome with tool inventory marked unobserved. Provider-bound
observations remain available from the optional native trace.

`wairu turn tools TURN [--attempt SEQUENCE]` and `HostClient.turn_tools` read
the same workspace-scoped view. The read-only host advertises `turn.tools`
and `turn.tools.page`. The host uses its existing bounded snapshot paging.
Clients validate the turn, selected receipt, outcome bounds, and snapshot
shape and digest. The first 64 attempt selectors are listed, with an overflow
indicator. A caller can still request any exact sequence in the turn.

The real-terminal restart test checks both opening and deferred activation
receipts, matches local CLI output against a read-only SDK host, and reopens
the old preparation from AVUI after a source descriptor change. Additional
checks cover no-send and retry outcomes, legacy receipts, scope, and bounds.
