# Customize Wairu: project context, skills, personas, MCP

All of these are opt-in. Nothing here changes Wairu until you add it.

## Project context: `WAIRU.md`

`wairu init` in a project directory (Git repo or build manifest) creates
`WAIRU.md`. Its contents are injected into sessions started in that project.
Wairu never overwrites an existing `WAIRU.md`. Tune injection under
`[wairu.project]` (`enabled`, `context_file`, `max_chars`, `git`).

## Local agent skills

A skill is a folder containing `SKILL.md` with YAML front matter:

```markdown
---
name: review
description: Review a change for correctness and missing tests.
---
Read the diff first. Report each issue as file:line, severity, and a fix.
```

Put skill folders in the checkout's `.agents/skills/` or in
`~/.agents/skills/`.

| Command | Does |
|---|---|
| `/skills` | List skills |
| `/skills use review Review this change` | Apply a skill to one request |
| `/skills use workspace/review ...` / `user/review ...` | Pick a variant when both exist |
| `/skills pick [FILTER]` (or **F9** in AVUI) | Browse and stage a skill on the draft |
| `/skills review`, `/skills draft`, `/skills publish` | Group skills into a reviewed workspace pack ([design](../SKILL_PACK_REVIEW.md)) |

Lite turns also give the model a `skill` tool for search and selection. Add
`disable-model-invocation: true` to keep a skill manual-only, or
`user-invocable: false` to hide a model-only skill from `/skills`.

Grimoire runes and rituals can appear as skills and recipes when
`[wairu.grimoire.skills] enabled = true`. See
[USAGE: Personas & Skills](../../USAGE.md#personas--skills).

## Personas

For a reusable specialist with separate chat, Swarm and Council contracts,
follow [the versioned persona workshop](personas.md).

A persona bundles a prompt overlay, optional model tier, and an optional tool
allowlist. The allowlist is enforced: hidden tools are also blocked if called.

```toml
[wairu.personas.reviewer]
description = "Careful code reviewer; read-only tools"
system_prompt = "You are a meticulous code reviewer. Do not modify files."
tool_allow = ["read_file_lines", "glob", "grep", "list_dir"]
```

Use with `wairu-next run --persona reviewer`, `wairu fly ... --persona
reviewer`, or `/persona use reviewer`.

## MCP servers (needs the `mcp` extra)

```sh
wairu-next mcp add files uvx -- mcp-server-filesystem /path/to/data
wairu-next mcp add remote --transport http --url https://mcp.example.net/mcp --allow search
wairu-next mcp test files
wairu-next mcp list
```

Server tools appear as `SERVER__TOOL` and need approval unless listed with
`--allow`. For credentials, use environment variables the server reads
directly. The `--env` and `--header` flags put supplied values in the
process arguments and save them to your profile.

Expose Wairu's own tools to another agent: `wairu-next mcp serve` (read-only
by default; `--allow TOOL` to expose a mutating tool).

## Hooks, moderation, routing

`[wairu.hooks]` runs your commands at session start and around tool calls;
`[wairu.moderation]` adds an input/output gateway on the tool dispatcher;
`[wairu.router]` and `[wairu.model_tiers]` route by task difficulty. Some
recorded features (edit handoff, headless swarms) ask for a profile without
pre/post-tool hooks. See USAGE:
[Project Intelligence & Hooks](../../USAGE.md#project-intelligence--hooks),
[Content Moderation](../../USAGE.md#content-moderation),
[Smart Model Router](../../USAGE.md#smart-model-router).
