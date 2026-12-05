# Wairu documentation

Choose a guide by task or use the references to look up an interface.

## Start

- [Getting started](guides/getting-started.md): install, connect a provider, first task
- [Manual](MANUAL.md): how Wairu works, in nine short sections
- [Reference card](CHEATSHEET.md): one page of commands, flags and exit codes

## Guides

| Task | Guide |
|---|---|
| Choose models, set up keys safely | [Providers, models and secrets](guides/providers-and-secrets.md) |
| Script Wairu, run it in CI | [Automate Wairu](guides/headless-automation.md) |
| Resume, approve, steer, pause or archive work | [Recover a turn](guides/recover-a-turn.md) |
| Fan out reviewers and take a model vote | [Swarm and Council](guides/swarm-and-council.md) *(experimental)* |
| See context, usage and timing | [Inspect context and traces](guides/inspect-context-and-traces.md) |
| Use Wairu inside an editor | [ACP editors](guides/editor-acp.md) *(conditional)* |
| Add skills, personas, MCP servers | [Customize Wairu](guides/customize.md) |

## Reference

- [CLI reference](reference/cli.md)
- [Headless output and exit codes](reference/headless-output.md)
- [Configuration](reference/configuration.md)
- [Python and integration API](reference/python-api.md)
- [AI agent operating guide](AGENT_GUIDE.md)
- [USAGE.md](../USAGE.md): the long-form reference for every feature

## Diagrams

| Diagram | Shows |
|---|---|
| [entry-points-runtime.svg](diagrams/entry-points-runtime.svg) | Ways into Wairu and the shared runtime layers |
| [recorded-turn-recovery.svg](diagrams/recorded-turn-recovery.svg) | A recorded turn's loop and its recovery exits |
| [swarm-council-evidence.svg](diagrams/swarm-council-evidence.svg) | Handing swarm findings to a council as pinned evidence |

## Design notes and plans (historical)

These describe design decisions, experiments and roadmaps. They are not a
promise of shipped behavior.

- Provider setup walkthrough: [PROVIDER_SETUP.md](PROVIDER_SETUP.md)
- Council: [usage and spending](COUNCIL_USAGE.md), [decision methods](COUNCIL_DECISION_METHODS.md),
  [polls](COUNCIL_POLLS.md), [workgroups](COUNCIL_WORKGROUPS.md),
  [evidence requests](COUNCIL_EVIDENCE_REQUESTS.md)
- [Fresh goal rounds](FRESH_GOAL_ROUNDS.md), [Continuation guide](CONTINUATION_GUIDE.md),
  [Skill pack review](SKILL_PACK_REVIEW.md), [Tool inventory](TOOL_INVENTORY.md)
- llmcore integration: [buffered native replies](LLMCORE_BUFFERED_NATIVE_REPLIES.md),
  [HTTP observation](LLMCORE_HTTP_OBSERVATION.md)
- Plans: [Improvement plan 2026-07](IMPROVEMENT_PLAN_2026-07.md),
  [Darwin vs Lite evaluation plan](DARWIN_VS_LITE_EVAL_PLAN.md)
