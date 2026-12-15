# From a specification to a checked change

[Documentation](../README.md) / [All spec operations](../../USAGE.md#spec-driven-workflows) / [CLI](../reference/commands.md)

A checklist says somebody considered a task complete. An exit code says
a process finished successfully. A revision check tells you **which files**
that result still describes. Keep the three separate during a release.

## 1. Identify the active work

Start at the project root. These inspection commands do not ask a model
to write anything. Replace example item names with ones from the project.

```sh
wairu spec status --json
wairu spec context openspec continue --item service-health
wairu spec context speckit plan --item 001-service-health
```

Choose the command matching the project's layout. In an empty project
`wairu spec init openspec` or `wairu spec init speckit` creates the
corresponding minimal structure. Inspect that change before adding work.
Do not initialize another layout just to follow an example.

| Question | OpenSpec | Spec Kit |
|---|---|---|
| Where is the work anchored? | A named change | A feature such as `001-service-health` |
| What should happen next? | Check the schema dependencies and next ready artifact | Inspect the selected feature's plan and prerequisites |
| Which step writes implementation files? | `apply` | `implement` |
| Where can I work interactively? | `/opsx:continue --item service-health` | `/speckit.plan` |

A local OpenSpec schema can change the set of required artifacts.
Inspect its `apply.requires` and `apply.tracks`. A checklist glob can
select several files. A schema with no checklist can still require a
verifier. Read the context to catch a wrong item or stale template before
authorizing the next step.

## 2. Give implementation an observable finish

Suppose the service-health change promises an endpoint that fails when a
dependency is unavailable. A test that exercises only healthy startup
cannot verify that requirement. Include a failing dependency in your
fixture and verify its status and response body.

```sh
wairu spec run openspec apply --item service-health \
  --require-check 'python -m unittest discover -s tests' \
  --check-timeout 60 --review-tools
```

For Spec Kit use `wairu spec run speckit implement --item 001-service-health`
with the same check and review options. Both commands can call providers
and propose edits. Use a second terminal to [inspect each request](verified-fix.md#3-read-before-you-approve).
The verifier executes project code, including files the workflow may
just have edited. Review the test change as well as the implementation.

## 3. Recheck freshness before release

![Three processes exit zero. Only the first still describes unchanged inputs](../diagrams/spec-freshness.svg)

```sh
wairu spec status --json
wairu turn recovery TURN_ID --json
wairu turn diff TURN_ID
```

Compare `required_check` with `spec_verification`. The first preserves the
process result. The second associates verification with the observed input
and checklist revisions. Exit 9 can mean missing or stale evidence even
after a zero process exit. A closed turn replays its earlier answer.
`spec status` evaluates current files.

- **A generated file changed.** Inspect it. Direct disposable outputs to
  an ignored location when using the default Git inventory.
- **A fixture was omitted.** Use repeated `--check-path FILE` arguments to
  select literal, project-relative inputs. Include source, tests and
  configuration the command depends on. A narrow list makes a narrower claim.
- **A reviewer changed the patch.** Inspect the new revision and run a
  fresh check. Keeping the old receipt preserves why the first patch passed.
- **No Git inventory exists.** Declare the input paths explicitly and
  inspect the file, byte and scan limits in `[wairu.spec_workflows]`.

[Managed worktree delivery](../../USAGE.md#worktree--isolated-git-assignments) ·
[Spec verification implementation](../../src/wairu/spec_verification.py)
