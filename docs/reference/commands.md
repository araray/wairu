# Command directory

[Documentation](../README.md) / [CLI](cli.md) / Command directory

**Start with `wairu`.** Append one invocation below. Capital
letters stand for values, square brackets enclose optional arguments and
`…` indicates a variable-length argument. Leave the brackets out when typing.
The tables show positional arguments and parser-required flags. A command
can also require a choice of options, a matching profile or a reviewed ID.
Use `--help` after the command name for those details.

For example, `turn receipt TURN_ID SEQUENCE` becomes
`wairu turn receipt "$turn" "$sequence" --json`. Get the tool result
sequence from the recorded turn. A JSONL frame counter belongs to a different
sequence. See the [identifier card](../REFERENCE-CARD.md).

## Browse by family

[Top level](#top-level) · [artifact](#artifact) · [auth](#auth) · [budget](#budget) · [council](#council) · [goal-waiver](#goal-waiver) · [index](#index) · [jobs](#jobs) · [model](#model) · [persona](#persona) · [session](#session) · [spec](#spec) · [swarm](#swarm) · [turn](#turn) · [workflow](#workflow) · [worktree](#worktree)

This index follows the public Typer registrations in the 0.3.1 preview.
Commands such as `trace`, `config` and `mcp` take an action as an argument.
Their [actions and examples](cli.md#commands) live under the parent command.
See [terminal commands](repl.md) for the interactive equivalents.

## Top level

| Invocation | Purpose |
|---|---|
| `acp` | Serve recorded editor sessions over ACP v1 on stdio |
| [`artifact`](#artifact) | Find, inspect, and export verified workspace artifacts |
| [`auth`](#auth) | Inspect provider credentials and manage keys in the system keyring |
| [`budget`](#budget) | Manage shared USD budgets in this workspace |
| `config [ACTION] [KEY]` | Configuration management |
| [`council`](#council) | Consult an operator-selected council of model routes |
| `daemon [ACTION]` | Manage the background daemon for 24/7 autonomous operation |
| `fly GOAL` | Start autonomous operation with a goal |
| `goal [ACTION] [GOAL_TEXT] [OPERANDS…]` | Manage goals |
| [`goal-waiver`](#goal-waiver) | Require, sign, export or verify portable goal waivers |
| `host` | Serve the local workspace companion protocol |
| [`index`](#index) | Build and search the workspace code index |
| `init` | Initialize wairu configuration and project context |
| [`jobs`](#jobs) | Run and inspect persistent local commands |
| `lsp OPERATION FILE_PATH [LINE] [CHARACTER]` | Query a configured local language server and print JSON |
| `mcp [ACTION] [NAME] [COMMAND_ARGS…]` | Manage MCP (Model Context Protocol) servers |
| [`model`](#model) | Inspect model catalogs and select upstream endpoints |
| [`persona`](#persona) | Browse built-in roles and manage versioned user personas |
| `plugin [ACTION] [PLUGIN_NAME]` | Manage plugins |
| `research TOPIC` | Run an autonomous research session on a topic |
| `run` | Start Wairu in interactive REPL mode |
| [`session`](#session) | Find recorded conversations and transfer settled history |
| [`spec`](#spec) | Inspect and run OpenSpec and Spec Kit workflows |
| `status` | Show system status |
| [`swarm`](#swarm) | Run and inspect review swarms in the current workspace |
| `todos` | Inspect a recorded conversation's or headless turn's durable task list |
| `trace ACTION [PATH] [LEFT] [RIGHT] [MORE…]` | Follow, inspect, compare, or export native trace evidence |
| [`turn`](#turn) | Inspect, approve, archive and compact recorded coding turns |
| `verify-research RECEIPT` | Check research evidence offline and optionally verify original document bytes |
| `web --socket SOCKET_PATH` | Open a local browser companion for recorded work |
| [`workflow`](#workflow) | Run typed Grimoire workflows with durable local tool receipts |
| [`worktree`](#worktree) | Manage Git worktree assignments and prepare reviewed changes |

[All families ↑](#browse-by-family)

## artifact

| Invocation | Purpose |
|---|---|
| `artifact export KIND STREAM ARTIFACT --output OUTPUT` | Recover a complete retained artifact to a new private file |
| `artifact list KIND STREAM` | List the settled artifacts in a saved decision, media or research run, turn or workflow |
| `artifact open KIND STREAM ARTIFACT` | Read or search verified bytes as base64 in a JSON response |
| `artifact recent KIND` | Find recent decision, media or research catalogs in the current workspace |

[All families ↑](#browse-by-family)

## auth

| Invocation | Purpose |
|---|---|
| `auth add PROVIDER` | Save a key from a hidden prompt or a named dotenv entry to the keyring |
| `auth list [PROVIDER]` | List credential sources and setup metadata |
| `auth remove PROVIDER` | Remove the saved key for this provider's current destination |

[All families ↑](#browse-by-family)

## budget

| Invocation | Purpose |
|---|---|
| `budget create --usd USD` | Create a durable budget that can be reused across swarms and councils |
| `budget extend BUDGET_ID` | Raise a workspace budget ceiling and keep its attempt history |
| `budget list` | List allocated ceilings and available balances in the current workspace |
| `budget quote BUDGET_ID ROUTE` | Price an INSTANCE:MODEL route or quote each member with pool:NAME |
| `budget reconcile BUDGET_ID [ATTEMPT_ID]` | Settle available OpenRouter charges without resending inference |
| `budget show BUDGET_ID` | Read the remaining budget, workload totals, and optional wire attempts |

[All families ↑](#browse-by-family)

## council

| Invocation | Purpose |
|---|---|
| `council audit COUNCIL_ID SEAT --reviewer REVIEWER` | Review one sealed vote against the passages it cited |
| `council audits COUNCIL_ID` | Find recorded audits of this Council's sealed ballots |
| `council ballots COUNCIL_ID [SEAT]` | Inspect the saved ballots and receipt links for a sealed round |
| `council compare SELECTIONS…` | Compare sealed decisions, recorded inputs, usage, and dissent across runs |
| `council diff COUNCIL_ID [BEFORE] [AFTER]` | Compare two sealed rounds without reopening evidence sources or calling a model |
| `council discuss [COUNCIL_ID]` | Prepare an editable chat prompt from a sealed council decision |
| `council draft-files SELECTOR` | List changed paths in a verified draft without preparing a patch or contacting a model |
| `council index-register GENERATION --store STORE` | Register a Semantiscan exact manifest and receipt for the current workspace |
| `council index-search INDEX_ID --allow-source ALLOW_SOURCE` | Rank verified chunks in granted paths and record the hit identities |
| `council index-search-revoke SEARCH_ID` | Prevent new council admissions using this search receipt |
| `council inspect COUNCIL_ID` | Open the sealed round's claim and source comparison in AVUI |
| `council list` | List locally recorded councils for this working directory |
| `council memo COUNCIL_ID` | Export a closed Council memo as Markdown or JSON |
| `council pause COUNCIL_ID --round NUMBER --revision REVISION --seal SEAL` | Pause the observed live round without interrupting requests that already started |
| `council plan COUNCIL_ID` | Preview a closed council memo as a plan, or publish it for operator review |
| `council poll PARENT NAME --option OPTION` | Open a named, independent follow-up vote with frozen eligibility |
| `council polls PARENT` | List named follow-up polls linked to a recorded parent council |
| `council presets [NAME]` | Inspect configured council rosters and their digests without a model call |
| `council preview-memory PRESET QUESTION` | Preview private lesson selection locally for each trained Council seat |
| `council rank COUNCIL_ID` | Review independent ballots anonymously and reveal authors after ranking |
| `council reads BATCH` | List local worker file-read receipts in sequence order |
| `council requests COUNCIL_ID` | List sealed evidence requests and the outcomes of linked polls |
| `council resume COUNCIL_ID` | Finish an interrupted owner-reviewed round or display its existing decision boundary |
| `council retry-ballots COUNCIL_ID --replace SEAT=INSTANCE:MODEL` | Replace failed seats in a closed unresolved first round and keep its other ballots |
| `council review COUNCIL_ID ACTION` | Pass, redirect or end a recorded council at its displayed seal and revision |
| `council roles [ROLE_ID]` | List eligible voting roles or inspect the exact instructions of one role |
| `council run` | Consult the selected seats and print the decision memo, including dissent |
| `council show COUNCIL_ID` | Read a completed memo or partial seat receipts without consulting a model |
| `council sources COUNCIL_ID` | Compare recorded passages with a Git commit, a registered index generation, or both |
| `council timeline COUNCIL_ID` | Inspect saved council dispatches, votes and transport outcomes |
| `council usage COUNCIL_ID` | Inspect local spend and known token usage for one recorded council |
| `council watch COUNCIL_ID` | Monitor the active round, seat requests and provider activity from this workspace |
| `council workgroup PARENT NAME` | Appoint a complete electorate for future polls of a sealed council |
| `council workgroups PARENT [NAME]` | Read appointed workgroups or inspect a saved revision |

[All families ↑](#browse-by-family)

## goal-waiver

| Invocation | Purpose |
|---|---|
| `goal-waiver export REVISION --session SESSION` | Write the original signed decision to stdout as portable JSON |
| `goal-waiver require --session SESSION --at AT --principal PRINCIPAL --allowed-signers ALLOWED_SIGNERS` | Pin a trusted signer for subsequent waiver decisions on this goal |
| `goal-waiver sign CHECK REASON --session SESSION --at AT --principal PRINCIPAL --allowed-signers ALLOWED_SIGNERS --key KEY` | Sign the observed non-passing check and record the verified operator waiver |
| `goal-waiver verify PROOF --principal PRINCIPAL --allowed-signers ALLOWED_SIGNERS` | Validate a portable decision against an independently supplied trust file |

[All families ↑](#browse-by-family)

## index

| Invocation | Purpose |
|---|---|
| `index build [TARGET]` | Build a new generation. The default is a persistent background job |
| `index list` | List active and retained code index generations in this checkout |
| `index prune` | Remove older index data for the current checkout and collection |
| `index search QUERY` | Find live text and dependencies or search verified chunks from the published index |
| `index verify RECEIPT` | Verify and reopen a saved search receipt without loading an index |

For C++ include searches, set the ordered workspace paths in
`[wairu.plugins.semantiscan]`. `cpp_include_roots` serves both forms.
`cpp_quote_include_roots` serves quoted directives after the including
file's directory and before the common roots. For example,
`wairu index search 'what does src/engine.cpp include?' --strategy dependency`
shows the verified workspace edges. `--receipt PATH` saves their original
lookup order for later verification.

Set `cpp_compilation_database = "build/compile_commands.json"` in the
same section to use a translation unit's build flags in forward
searches. Wairu reads the compiler entry as data and binds saved results
to that database revision.

[All families ↑](#browse-by-family)

## jobs

| Invocation | Purpose |
|---|---|
| `jobs attach JOB_ID` | Attach your terminal to a PTY job. Press Ctrl+] to disconnect |
| `jobs completions --session SESSION` | Read committed job completions for a conversation cursor |
| `jobs detach JOB_ID` | Release the foreground wait while the approved command keeps running |
| `jobs list` | List recent jobs in the current workspace |
| `jobs managed` | Run and inspect jobs in the configured managed Docker target |
| `jobs managed artifacts KEY --generation GENERATION` | Inspect the declared artifacts of one settled job generation |
| `jobs managed environment` | Show the bound target's execution guarantees |
| `jobs managed export KEY PATH DESTINATION --generation GENERATION` | Write one verified artifact to a new private local file |
| `jobs managed list` | Find the most recent jobs in the configured workspace and conversation |
| `jobs managed read KEY` | Read a bounded page from a managed job |
| `jobs managed remove KEY` | Remove an unstarted or stopped job and its retained container files |
| `jobs managed show KEY` | Look up the original job in the configured workspace |
| `jobs managed source GIT_REF PATH` | Read exact committed source before using it in a managed job |
| `jobs managed start KEY ARGV…` | Run exact argv in an isolated managed container |
| `jobs managed stop KEY` | Request cancellation of the original job generation |
| `jobs managed wait KEY` | Wait briefly while leaving an unfinished job running |
| `jobs read JOB_ID` | Read output from an absolute byte cursor |
| `jobs resize JOB_ID ROWS COLUMNS` | Set the size of a running job's terminal |
| `jobs reviews --session SESSION` | List saved background reviews with their exact worker result receipts |
| `jobs send JOB_ID` | Send terminal input from stdin |
| `jobs show JOB_ID` | Show job state, byte counts, and live or final resource measurements |
| `jobs start ARGV…` | Run a command in the background and return its job ID |
| `jobs stop JOB_ID` | Stop a job in the current workspace |
| `jobs wait JOB_IDS…` | Wait for the named jobs and return their states in the requested order |

[All families ↑](#browse-by-family)

## model

| Invocation | Purpose |
|---|---|
| `model endpoint-profile NAME MODEL --endpoint ENDPOINT` | Save a named OpenRouter provider restricted to the selected upstream |
| `model endpoints MODEL` | Read the public OpenRouter endpoint catalog. No key is required |

[All families ↑](#browse-by-family)

## persona

| Invocation | Purpose |
|---|---|
| `persona list` | List the effective role packs and persona records without opening a model |
| `persona preview DRAFT` | Validate a persona draft and resolve its role pins before publishing |
| `persona publish DRAFT` | Create a persona or publish a revision to the configured user catalog |
| `persona retire PERSONA_ID --expect EXPECT` | Retire a persona from fresh admission while retaining its revisions |
| `persona show SELECTOR` | Inspect one role or a current or historical persona revision |

[All families ↑](#browse-by-family)

## session

| Invocation | Purpose |
|---|---|
| `session browse [QUERY] --socket SOCKET_PATH` | Find, inspect and attach to a shared conversation from the terminal |
| `session export SESSION_ID OUTPUT` | Write a private conversation archive. Add `--include-images` to preserve inline images or `--redacted` for redacted text. |
| `session fork TURN_ID` | Create an independent conversation through a settled turn |
| `session import ARCHIVE` | Import history into a new session and print its ID |
| `session inspect ARCHIVE` | Validate an archive and show its provenance and message counts |
| `session list` | List recorded conversations in this checkout |
| `session migrate LEGACY_SESSION_ID` | Copy a legacy session into this checkout's recorded conversations |
| `session rename SESSION_ID TITLE` | Set the title of a recorded conversation in this checkout |
| `session search QUERY` | Find matches in recorded conversations in this checkout |
| `session show SESSION_ID` | Show settled turns and the resume turn ID at the transcript snapshot |
| `session tool-profile SESSION_ID` | Report recorded local tool outcomes and timing for one conversation |
| `session usage [SESSION_ID]` | Summarize journaled model, provider-tool and worker usage for a conversation or checkout |
| `session usage-history SESSION_ID` | Page through closed turns with their journaled timing and usage |

[All families ↑](#browse-by-family)

## spec

| Invocation | Purpose |
|---|---|
| `spec archive CHANGE` | Preview or apply an archive using the installed OpenSpec CLI |
| `spec board FRAMEWORK` | Import OpenSpec or Spec Kit tasks into the native Swarm board |
| `spec board-complete BOARD DIGEST --revision REVISION` | Complete an imported board task from a settled specification reconciliation |
| `spec bulk-archive [CHANGES…]` | Review or archive multiple active changes, with overlap detection |
| `spec context FRAMEWORK [ACTION] [REQUEST]` | Show the resolved authoring context without contacting a model |
| `spec detect` | Find the workflow projects that contain the current directory |
| `spec init FRAMEWORK` | Initialize the stock workflow in the current directory |
| `spec list` | List current items, or archived OpenSpec changes |
| `spec reconcile WRITER` | Mark a stock task from a verified and landed Swarm draft |
| `spec run FRAMEWORK ACTION [REQUEST]` | Run a workflow in a recorded Lite turn under the current approval policy |
| `spec show FRAMEWORK [ITEM]` | Inspect one change or feature, including its file revisions |
| `spec status` | Show workflow artifacts, active selections and task counts |
| `spec swarm FRAMEWORK --task TASK` | Assign revision-pinned OpenSpec or Spec Kit tasks to native Swarm workers |
| `spec sync CHANGE` | Preview or apply canonical OpenSpec changes and retain the active change |
| `spec validate FRAMEWORK [ITEM]` | Check a selected item's native structure and artifact readability |

[All families ↑](#browse-by-family)

## swarm

| Invocation | Purpose |
|---|---|
| `swarm address WORKER --parent PARENT` | Find the current batch position and generation of an original worker ID |
| `swarm assignment BATCH_ID MEMBER` | Read the assignment text saved when a worker was admitted |
| `swarm attach BATCH_ID` | Open the live AVUI member graph in this terminal |
| `swarm board` | Create, inspect and review tasks shared by guarded swarm workers |
| `swarm board add BOARD TASK_ID SUBJECT --description DESCRIPTION --parent PARENT` | Publish a task on the board |
| `swarm board assign BOARD TASK_ID REVISION --parent PARENT` | Offer a ready task to one enrolled worker or withdraw an offer |
| `swarm board attach BOARD --parent PARENT` | Open the AVUI dependency graph, task history and review controls |
| `swarm board create --parent PARENT` | Create a board that the owning conversation can enroll in a swarm |
| `swarm board decide-proposal BOARD PROPOSAL_ID DIGEST ACTION --parent PARENT --reason REASON` | Publish the entire reviewed graph or record its rejection |
| `swarm board evidence BOARD TASK_ID REVISION --parent PARENT` | Inspect the exact worktree verification for a submitted revision |
| `swarm board history BOARD --parent PARENT` | Read claim, submission and operator decision receipts in journal order |
| `swarm board proposal BOARD PROPOSAL_ID --parent PARENT` | Inspect the exact proposed graph, captured criteria and digest |
| `swarm board proposals BOARD --parent PARENT` | List recorded coordinator proposals and their current eligibility |
| `swarm board revoke BOARD --parent PARENT` | Freeze a board and retain its claims and submissions for inspection |
| `swarm board show BOARD --parent PARENT` | List tasks, dependency readiness and exact worker claim receipts |
| `swarm board update BOARD TASK_ID REVISION ACTION --parent PARENT` | Review an exact submission or change a pending task's dependencies |
| `swarm brief BATCH_ID` | Print a synthesis prompt with saved reports and their exact receipts |
| `swarm broadcast BATCH_ID TEXT --generation GENERATION --parent PARENT` | Send one instruction to every active member of the reviewed generation |
| `swarm broadcast-status BATCH_ID BROADCAST_ID --parent PARENT` | Read the delivery state of each original broadcast recipient |
| `swarm capacity` | Set route concurrency and shared provider quotas |
| `swarm capacity list` | Show ticket counts and account cooldown deadlines for configured groups |
| `swarm capacity list-routes` | Show configured route ceilings and current adaptive capacity |
| `swarm capacity remove NAME` | Remove a shared quota from the selected scope |
| `swarm capacity reset-route ROUTE` | Restore the workspace route's default ceiling |
| `swarm capacity set NAME INSTANCES… --limit LIMIT` | Set or replace a shared quota's limit and complete instance list |
| `swarm capacity set-route ROUTE --limit LIMIT` | Set an exact route's concurrency ceiling in this workspace |
| `swarm commit BATCH_ID MEMBER` | Preview or commit the saved changes of a successful worktree worker |
| `swarm compare BATCH_ID LEFT RIGHT` | Compare saved worker reports or inspect a continued worker against its predecessor |
| `swarm continue BATCH --generation GENERATION` | Release a swarm's dispatch hold |
| `swarm diff BATCH_ID MEMBER` | Read the saved edits and outcomes at one worktree worker result |
| `swarm find QUERY` | Find saved reports and get the exact result receipt and page for each hit |
| `swarm follow WORKER INSTRUCTION` | Give a saved operator worker a new assignment under its original grant |
| `swarm grant-peer-wake GROUP SENDER RECIPIENT --parent PARENT --activations ACTIVATIONS --ttl-seconds TTL_SECONDS` | Allow a linked reviewer to wake a parked recipient on its original budget |
| `swarm lineage WORKER` | Follow one stable worker across its admitted continuation batches |
| `swarm link-peers GROUP SENDER RECIPIENT --parent PARENT` | Permit one stable worker to send to another enrolled worker |
| `swarm list` | List recent authorized batches in this workspace, newest first |
| `swarm live BATCH_ID MEMBER` | Read the visible response of an active streaming swarm worker |
| `swarm message BATCH_ID [MESSAGE_ID] --parent PARENT` | Read a peer observation or operator instruction from its parent session |
| `swarm pause BATCH --generation GENERATION` | Hold new provider requests while admitted work finishes |
| `swarm peer-group GROUP --parent PARENT` | Inspect a peer group and its directed worker grants |
| `swarm peer-group-create --parent PARENT` | Create a scoped peer group for batches in one parent session |
| `swarm presets [NAME]` | Inspect effective worker profiles and their role digests without a model client |
| `swarm preview-memory PRESET TASK` | Preview private lesson selection locally for a trained Swarm worker |
| `swarm read BATCH_ID READ_ID` | Inspect verified historical display rows from a worker's native file read |
| `swarm reads BATCH_ID --member MEMBER` | List one worker's native file reads, newest first |
| `swarm receipt BATCH_ID TURN_ID SEQUENCE` | Open a settled tool result from one recorded swarm worker turn |
| `swarm recover-draft BATCH_ID MEMBER [--run RUN_ID] [--repair] [--worktree DIR]` | Inspect a retained draft or open it in a new assignment. `--repair` selects approved edits awaiting verification after checkout drift |
| `swarm recovery BATCH_ID` | Inspect recovery options without starting any workers |
| `swarm request-retry BATCH_ID --parent PARENT --generation GENERATION --at AT --member MEMBER` | Queue a selected retry for the original owner without running a model |
| `swarm research-findings BATCH_ID` | List archived findings recorded by this swarm and their Council selectors |
| `swarm result BATCH_ID MEMBER` | Read one page of a worker's saved result and show its journal receipt |
| `swarm resume BATCH_ID --generation GENERATION` | Recover a manifest-submitted batch from its saved route, role and reader scope |
| `swarm resume BATCH_ID --generation GENERATION --settle --at SEQUENCE` | Publish finished standalone or recorded-turn workers from saved results without starting a model client |
| `swarm retry-status REQUEST_ID --parent PARENT` | Read the disposition of a retry request in this parent session |
| `swarm revoke-peer-group GROUP --parent PARENT` | Revoke future cross-batch sends by members of a local peer group |
| `swarm revoke-peer-wake GROUP GRANT --parent PARENT` | Revoke a single grant and block its pending native wake requests |
| `swarm revoke-peers BATCH_ID --parent PARENT --generation GENERATION` | Close peer admission for this generation. Already queued observations keep their order |
| `swarm roles [ROLE_ID]` | List worker roles and personas or inspect their exact instructions |
| `swarm run` | Run literal or templated assignments, a JSON manifest, or tracked Git reviews |
| `swarm status BATCH_ID` | Show the last committed state and result for every member in item order |
| `swarm steer BATCH_ID TEXT --member MEMBER --generation GENERATION --parent PARENT` | Queue an operator instruction for one worker at its next model request |
| `swarm steer-worker WORKER TEXT --parent PARENT --target TARGET --generation GENERATION` | Queue an instruction at the observed address of a stable worker |
| `swarm stop BATCH_ID` | Request a stop for selected swarm members or the observed generation |
| `swarm stop-worker WORKER --parent PARENT --target TARGET --generation GENERATION` | Stop a stable worker at the exact address you inspected |
| `swarm timeline BATCH_ID` | Follow original assignments through restarts and selective retries |
| `swarm tree BATCH_ID` | Show the verified local review tree from any of its batches |
| `swarm usage BATCH_ID` | Inspect recorded tokens, settled charges and open holds for one swarm |
| `swarm wake-history BATCH_ID` | Follow wakes sent from, addressed to or activated in this batch |
| `swarm wake-status REQUEST --parent PARENT` | Read the original wake receipt and its provider delivery attempts |
| `swarm wake-worker WORKER TEXT --parent PARENT --target TARGET --generation GENERATION` | Queue an operator instruction for a completed reviewer |
| `swarm wakes --parent PARENT` | List recent wake requests scoped to the workspace and parent |
| `swarm watch [BATCH_ID]` | Monitor worker requests, tools and checks from the original workspace |
| `swarm withdraw BATCH_ID SEQUENCE --member MEMBER --generation GENERATION --parent PARENT` | Withdraw a queued instruction by its receipt sequence and reviewed worker position |
| `swarm worker-message WORKER MESSAGE_ID --parent PARENT` | Read a stable worker's instruction and delivery history across transfers |
| `swarm worker-messages WORKER --parent PARENT` | List a stable worker's message receipts across transfers |

[All families ↑](#browse-by-family)

## turn

| Invocation | Purpose |
|---|---|
| `turn answer TURN_ID QUESTION_ID --at AT` | Submit one answer to a recorded headless question |
| `turn approval TURN_ID [REQUEST_ID]` | Inspect one headless tool proposal's private arguments and file preview |
| `turn archive TURN_ID --session SESSION --at AT` | Archive an interrupted turn and continue from its verified conversation |
| `turn artifacts TURN_ID` | List retained shell and MCP artifacts linked to settled calls in this turn |
| `turn attach TURN_ID --socket SOCKET_PATH` | Watch a recorded turn and review its approvals in an AVUI terminal |
| `turn attempts TURN_ID` | Inspect all kinds of recorded model requests and their provider observations |
| `turn cancel TURN_ID --at AT` | Stop a recorded headless turn at its observed cursor |
| `turn clean-output` | Reclaim expired output and abandoned staging bytes in this workspace |
| `turn compare LEFT RIGHT` | Compare timing, tokens, and spending for two recorded turns in this workspace |
| `turn decide TURN_ID REQUEST_ID DECISION --at AT` | Decide one pending recorded approval without starting a model or tool |
| `turn dialogue SESSION [QUERY]` | Search or page settled interactive exchanges in the current conversation |
| `turn diff TURN_ID` | Show reviewed file changes and their recorded outcomes |
| `turn handoff TURN_ID --session SESSION` | Preview a private conversation handoff, or commit the exact reviewed text |
| `turn list` | Show recent turn IDs, newest first |
| `turn output TURN_ID ARTIFACT_ID` | Read or search verified bytes from a settled tool result in this workspace |
| `turn pause TURN_ID --at AT` | Pause a recorded headless or interactive Darwin turn at its reviewed cursor |
| `turn question TURN_ID [QUESTION_ID]` | Read a recorded headless question and its answer revision |
| `turn receipt TURN_ID SEQUENCE` | Inspect a recorded tool result by exact receipt sequence and turn ID or prefix |
| `turn recovery TURN_ID` | Inspect the next recorded boundary, incomplete work, and spending holds |
| `turn resolve-mcp TURN_ID EFFECT --at AT --result RESULT` | Record an observed MCP result for a pending effect without repeating the call |
| `turn resolve-shell TURN_ID EFFECT --at AT` | Attach an operator's observation to an interrupted local shell command |
| `turn retry-provider TURN_ID --at AT` | Authorize a resend with a pinned input if the attempt has no recoverable reply |
| `turn review TURN_ID --socket SOCKET_PATH` | Read or decide the exact saved Darwin review from another terminal |
| `turn show TURN_ID` | Show committed call states. Include private prompt and tool content with --events |
| `turn skip-hook TURN_ID --at AT` | Skip a post-tool hook after its tool result has settled |
| `turn steer TURN_ID TEXT --at AT` | Queue operator guidance on a recorded headless or Darwin turn that accepts it |
| `turn text TURN_ID COORDINATE` | Write the exact saved transcript text as UTF-8 bytes, suitable for redirection |
| `turn tools TURN_ID` | Read a recorded model attempt's tool inventory and provider outcomes |
| `turn usage TURN_ID` | Show a recorded turn's model, tool, timing, and worker usage |
| `turn watch TURN_ID` | Follow committed model, approval and tool activity in this workspace |

[All families ↑](#browse-by-family)

## workflow

| Invocation | Purpose |
|---|---|
| `workflow approval WORKFLOW STEP APPROVAL` | Read an offer or its saved decision receipt |
| `workflow artifacts WORKFLOW` | List settled deliverables and check their retained bytes |
| `workflow attach WORKFLOW` | Inspect a live workflow, review exact approvals and preview deliverables in AVUI |
| `workflow cancel WORKFLOW` | Cancel an idle or interrupted workflow and keep its receipts |
| `workflow decide WORKFLOW APPROVAL DECISION` | Approve or deny one exact offer from the workflow's saved state |
| `workflow list` | List recent workflow runs in the current workspace |
| `workflow open RITUAL` | Pin a validated plan and return its durable run ID before executing tools |
| `workflow output WORKFLOW ARTIFACT` | Open a verified byte range from a workflow deliverable in this workspace |
| `workflow plan RITUAL` | Validate and show the graph without creating a workflow or executing tools |
| `workflow run WORKFLOW` | Run ready steps and resume the same workflow after interruption or approval |
| `workflow schedule` | Schedule typed workflow definitions in this workspace |
| `workflow schedule create RITUAL` | Enroll a pinned ritual and timing rule without executing its steps |
| `workflow schedule delete SCHEDULE --revision REVISION` | Disable a schedule and retain its receipts |
| `workflow schedule edit SCHEDULE --revision REVISION` | Replace timing and optionally select a previously opened plan |
| `workflow schedule history SCHEDULE` | Read durable schedule revisions, deliveries and omitted occurrences |
| `workflow schedule list` | List typed workflow schedules in this workspace |
| `workflow schedule notifications SCHEDULE` | Inspect webhook delivery outcomes and retry times |
| `workflow schedule notify SCHEDULE --revision REVISION` | Set or revoke the webhook for future workflow occurrences |
| `workflow schedule pause SCHEDULE --revision REVISION` | Pause future delivery and cancel an unclaimed occurrence |
| `workflow schedule preview` | Preview the next three due instants without opening a journal |
| `workflow schedule resume SCHEDULE --revision REVISION` | Resume future delivery from the original timing rule |
| `workflow schedule show SCHEDULE` | Inspect timing, history position and the latest workflow run ID |
| `workflow schedule worker` | Run due workflows or advance occurrences after an operator decides |
| `workflow show WORKFLOW` | Inspect the pinned plan, approval offers and saved step outcomes |
| `workflow timeline WORKFLOW STEP` | Inspect a workflow step's approved review or council and its registered traces |
| `workflow traces WORKFLOW STEP` | Find the registered private captures for one approved model.ask step |
| `workflow watch WORKFLOW` | Monitor the current workflow, its approvals and its native child requests |

[All families ↑](#browse-by-family)

## worktree

| Invocation | Purpose |
|---|---|
| `worktree cancel-retirement ASSIGNMENT --at AT` | Release a pending retirement while the original checkout still exists |
| `worktree create PATH --target TARGET` | Reserve and check out a private branch in an unused directory |
| `worktree handoff` | Queue pinned verification and review of exact worktree commits |
| `worktree handoff cancel HANDOFF` | Cancel a handoff while no worker owns it |
| `worktree handoff enqueue ASSIGNMENT --base BASE --head HEAD` | Enqueue the candidate's pinned verifier and council. Ready immediately if no time is given |
| `worktree handoff list` | List scheduled and settled handoffs in this Git repository |
| `worktree handoff retry HANDOFF` | Requeue a blocked council using its original evidence and retry policy |
| `worktree handoff run HANDOFF` | Run a specific due handoff or reopen its settled state |
| `worktree handoff schedule` | Manage durable one-shot and recurring handoff schedules |
| `worktree handoff schedule create ASSIGNMENT --base BASE --head HEAD` | Enroll a pinned candidate and its timing rule |
| `worktree handoff schedule delete SCHEDULE --revision REVISION` | Disable the schedule and preserve its history |
| `worktree handoff schedule edit SCHEDULE --revision REVISION` | Replace the timing rule and optionally enroll a new candidate |
| `worktree handoff schedule history SCHEDULE` | Read durable definition changes, deliveries and skipped occurrences |
| `worktree handoff schedule list` | List schedules in this Git repository |
| `worktree handoff schedule pause SCHEDULE --revision REVISION` | Pause this schedule and cancel any unclaimed occurrence |
| `worktree handoff schedule preview` | Preview the next three due instants without opening a journal |
| `worktree handoff schedule resume SCHEDULE --revision REVISION` | Resume future delivery on the original timing rule |
| `worktree handoff schedule show SCHEDULE` | Inspect a schedule, the next three due times and the last handoff ID |
| `worktree handoff show HANDOFF` | Read a handoff and its verifier and council receipts |
| `worktree handoff worker` | Process due handoffs for this Git repository under the local operator |
| `worktree land ASSIGNMENT REVIEW` | Preview, apply or abort a fast-forward from an approved worktree review |
| `worktree list` | List worktree assignments in this repository |
| `worktree prepare ASSIGNMENT --review REVIEW_SEQ` | Publish a verified fast-forward branch for the operator to integrate |
| `worktree rebase ASSIGNMENT` | Preview or replay committed changes onto the assignment's current target |
| `worktree retire ASSIGNMENT --at AT --head HEAD` | Release the exact clean checkout and keep its commit and journal |
| `worktree retry ASSIGNMENT` | Finish provisioning a reserved assignment when its original path is still safe |
| `worktree review ASSIGNMENT --base BASE --head HEAD --reviewer REVIEWER --decision DECISION` | Record a verdict against the exact diff, with optional test evidence |
| `worktree show ASSIGNMENT` | Show one assignment, its immutable base and its current checkout state |
| `worktree verification ASSIGNMENT RUN` | Inspect the retained result and bounded output of a verifier run |
| `worktree verify ASSIGNMENT ARGV… --base BASE --head HEAD` | Run a verifier in a temporary checkout and record the outcome |
| `worktree verify-profile ASSIGNMENT --base BASE --head HEAD` | Run the pinned checks, or reopen their receipts for this revision pair |

[All families ↑](#browse-by-family)
