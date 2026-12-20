# `wairu-core` — wairu's bundled grimoire pack

The packaged [grimoire](https://github.com/araray/grimoire) repository holding
**every model-facing wairu prompt** as spells: versioned prompt templates with
typed variables, editable (and overridable) without touching Python. Since
wairu 0.3.0 this pack is **always on** — it ships inside the wheel
(`src/wairu/prompts/`)
and loads at every startup (resolved via `wairu.config.get_bundled_prompts_path()`).
There is no `enabled` switch and no silent fallback: prompts render from the
control plane or the session fails loudly.

## The layered control plane

Wairu composes ONE shared layered Grimoire (`integrations/grimoire_runtime.py`,
handed to llmcore via `LLMCore.create(grimoire_instance=…)`), lowest → highest
precedence:

```
llmcore-builtin   <   wairu-core   <   user overlay
(llmcore's pack)      (this pack)      ([wairu.grimoire] user_repo_path)
```

The highest layer defining a spell id wins; deleting a user override
un-shadows the bundled spell underneath. llmcore's cognitive-cycle prompts
(`llmcore/cognitive/*` etc.) come from ITS bundled pack through the same
composed instance, so one overlay directory can override both surfaces.

## Spells in this pack

| Spell id | Replaces / drives |
|----------|-------------------|
| `wairu/headless/system` | Headless (`wairu -p`) system prompt |
| `wairu/repl/system` | REPL base system prompt |
| `wairu/tools/native_guidance` | Guidance alongside the active native Lite tool schemas |
| `wairu/fly/system` | Fly (autonomous) static system prompt |
| `wairu/fly/iteration` | Per-iteration fly prompt (goal, budget, plan, augmentation) |
| `wairu/fly/continuation_tool_results` | Continuation instruction after tool results |
| `wairu/fly/retry_tools_approved` | Retry note after a human approves tools |
| `wairu/council/independent_review` | Blind advisory ballot for an explicitly selected council seat |
| `wairu/council/facilitate` | Questions a nonvoting facilitator can address to seats after a round seals |
| `wairu/turn/continuation_direct_answer` | Direct-answer continuation (headless + REPL) |
| `wairu/subagents/worker_system` | Research worker system prompt |
| `wairu/subagents/nested_worker_system` | Tool-aware worker system prompt pinned for a nested review tree |
| `wairu/subagents/post_edit_evidence` | Guidance alongside recorded Darwin worktree receipts |
| `wairu/subagents/continuation` | Research worker continuation |
| `wairu/subagents/continue_after_tool_limit` | Resume unfinished checks from the latest worker report |
| `wairu/solvers/premature_complete` | Solver nudge: completion claimed too early |
| `wairu/solvers/plan_exhausted` | Solver nudge: plan exhausted, goal open |
| `research/goal` | `wairu research` goal template |
| `research/query_decomposition` | Break a topic into sub-questions + search plan |
| `research/source_evaluation` | Judge a source's relevance / credibility / recency |
| `research/finding_synthesis` | Merge per-source findings into cited conclusions |
| `research/report_generation` | Write the final structured, cited report |
| `research/citation_formatting` | Normalize & de-duplicate citations |

Dynamic blocks (persona overlay, project context, memory, tool lists) stay
code-composed by design — a user overlay must not be able to silently drop
the tools block. Spells carry the *behavioral* text; composers interpolate
the machine-generated parts as conjure variables.

## The control-token contract

Spells that instruct the model to emit control tokens (`GOAL_COMPLETE`,
`NEEDS_ESCALATION`) never hardcode them: the tokens are conjure variables
(`goal_complete_token=…`) sourced from `wairu.sessions.signals` — the single
module every parser also imports (`token_regex()` builds all detectors).
Such spells are stamped `attributes: {contract: goal_complete_v1}`, and a
contract test renders each one with the module constants and asserts
`parse_control_signal` fires — prompts and regexes cannot drift apart. If you
override a token-bearing spell, keep emitting the `{{ goal_complete_token }}`
/ `{{ needs_escalation_token }}` variables or completion detection breaks.

## Overriding prompts

Point `[wairu.grimoire] user_repo_path` at your own grimoire repo (scaffolded
on first use) and define a spell with the SAME id you want to replace:

```toml
[wairu.grimoire]
user_repo_path = "~/.config/wairu/grimoire"   # highest layer, wins by id
strict = true                                  # unloadable overlay = startup error
# Optional per-id redirection instead of shadowing:
# prompt_map = { "wairu/repl/system" = "my/repl/system" }

[wairu.grimoire.tool_policy]                   # per-tool rune policy overrides
# "shell.run_command" = { requires_approval = true, risk_level = "high" }
```

Rules of engagement:

- **Same variables.** Overrides must declare (and use) the variables wairu
  passes — a missing/typoed required variable is a *startup validation
  error* naming the spell id and layer, not a silent fallback.
- **Same output contract.** Keep section labels / control tokens the parsers
  expect (see the contract test note above; for llmcore cycle spells, the
  parser contracts are pinned by llmcore's own tests).
- `enabled` is deprecated/ignored — the control plane is infrastructure.
- Validate an overlay with `grimoire validate` before pointing wairu at it;
  wairu also validates every required spell at startup.

## Editing

Each spell is a `*.spell.md` file: YAML frontmatter (`id`, `name`, `version`,
`variables`, optional `attributes`) + a markdown body split into `# SYSTEM` /
`# USER` role blocks with `{{ variable }}` placeholders. Promptlet-style
single-block spells render as plain text. Validate the pack with
`grimoire validate` or the `Grimoire(...).validate()` API.
