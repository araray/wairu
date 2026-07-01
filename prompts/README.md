# Wairu research spell pack

A [grimoire](https://) spell pack of research-mode prompts used by `wairu research`.
Spells are versioned prompt templates with typed variables — editable without touching
Python.

## Spells

| Spell id | Purpose |
|----------|---------|
| `research/query_decomposition` | Break a topic into focused sub-questions + search plan |
| `research/source_evaluation`   | Judge a source's relevance / credibility / recency |
| `research/finding_synthesis`   | Merge per-source findings into cited conclusions |
| `research/report_generation`   | Write the final structured, cited report |
| `research/citation_formatting` | Normalize & de-duplicate sources into a citation list |

## Enabling

Grimoire integration is **opt-in**. Point wairu at this pack in your config
(`~/.config/wairu/config.toml`):

```toml
[wairu.grimoire]
enabled = true
repo_path = "/path/to/wairu/prompts"     # this directory
register_prompt_registry = true
# Map llmcore cognitive-cycle prompt surfaces to research spells (optional):
prompt_map = { planning_prompt = "research/query_decomposition", reflection_prompt = "research/finding_synthesis" }
```

With `register_prompt_registry = true`, wairu builds a
`GrimoirePromptRegistryAdapter` (`sessions/manager.py:_init_grimoire_prompt_registry`)
so the Darwin cognitive cycle resolves those prompt surfaces from these spells.

## Editing

Each spell is a `*.spell.md` file: YAML frontmatter (`id`, `name`, `version`,
`variables`) + a markdown body split into `# SYSTEM` / `# USER` role blocks with
`{{ variable }}` placeholders. Validate the pack with `grimoire validate` or the
`Grimoire(...).validate()` API.
