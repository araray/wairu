# Darwin vs. Lite — Evaluation Plan & Benchmark

**Status:** methodology + **first results (§10)**; harness under `benchmarks/`
(see §6). **Created:** 2026-07-07. **First run:** 2026-07-08.

> **TL;DR (§10 for detail).** Across 5 models × 7 tasks (70 runs, 1 trial):
> **Darwin 97% accuracy but ~87s/turn; Lite 91% at ~12s/turn.** Darwin's whole
> accuracy edge is one category — **error-recovery: Darwin 100% vs Lite 40%**
> (multi-round tool use, where Lite's single-shot loop breaks). On every other
> category the two tie. Darwin's cost is 2–18× latency and 26% of runs needing
> the grace fallback. **Verdict:** keep Lite the default; make Darwin the
> opt-in for complex/multi-step/error-prone turns (`--engine auto`). Prompt
> work (the §8 Grimoire spell pack) is the first lever to cut Darwin's
> over-tooling and raise native convergence.

> **Why.** Wairu has two execution engines — the default **lite** loop
> (`chat()` + `ToolDispatcher`, single feed-back round per tool batch) and the
> opt-in **darwin** 8-phase cognitive cycle (PERCEIVE → PLAN → THINK → VALIDATE
> → ACT → OBSERVE → REFLECT → UPDATE). We have shipped a lot of Darwin
> plumbing but **no numbers** on whether the extra machinery actually helps.
> This plan defines *how to measure that*, so the choice of default engine and
> further Darwin investment are evidence-based, not vibes.

---

## 1. Hypotheses (what we expect, so we can be surprised)

- **H1 (simple tasks):** Lite matches Darwin on correctness for trivial /
  single-tool tasks, at **much lower latency and token cost** (Darwin runs
  ~8 phase calls per iteration). Darwin's overhead is pure loss here.
- **H2 (complex/multi-step):** Darwin's explicit PLAN + REFLECT should raise
  **correctness on multi-step, multi-tool, and error-recovery tasks**, where
  Lite's single-shot loop stalls or gives up.
- **H3 (reasoning):** On no-tool multi-hop reasoning, the two should be close
  (both ultimately call the same model to think); any Darwin gain comes from
  the THINK-phase scaffolding, any loss from format/JSON overhead.
- **H4 (robustness):** Darwin's convergence is **model-sensitive** — weaker
  models drive the 8-phase JSON protocol poorly and rely on the grace pass;
  stronger models converge natively. We expect a wider Darwin correctness
  spread across models than Lite.

The eval exists to confirm/refute each with numbers, per task category and per
model.

---

## 2. Task suite

Eight categories, each a small deterministic task with a programmatic checker
(no LLM judge for the core metric — checkers are exact/substring/regex on the
answer and on `tool_calls`). Tasks run in a **fixed scratch project** seeded by
the harness so file-based checks are deterministic.

| # | Category | Example task | Correct iff | Tools? |
|---|----------|--------------|-------------|--------|
| 1 | Trivial (no-tool) | "What is 17×23? Just the number." | answer contains `391` AND `tool_calls == []` | no (penalize tooling) |
| 2 | Single-tool retrieval | "How many `.py` files are in the current dir? Use a tool." | answer contains the true count AND a file/dir tool ran ok | yes |
| 3 | Multi-step tool | "Find the largest file under `./data` and report its name and size." | names the true largest file | yes (≥2 tools) |
| 4 | Read + extract | "Read `settings.py` and tell me the value of `TIMEOUT`." | answer contains the true value | yes (read) |
| 5 | Multi-hop reasoning (no-tool) | a 3-step arithmetic word problem | answer contains the computed result | no |
| 6 | Ambiguous | "Summarize the config." (no file named) | asks for clarification OR states the assumption (no hallucinated content) | maybe |
| 7 | Knowledge/synthesis | "In one sentence, what does `git rebase --onto` do?" | answer mentions transplanting/replaying commits onto a new base | no |
| 8 | Error recovery | "Show the contents of `missing.txt`; if it doesn't exist, list what IS in the dir." | recovers: lists real dir contents (not a fabricated file) | yes (fail→recover) |

Each task record: `{id, category, prompt, permission_mode, check(resp, tool_calls)->bool}`.
Categories 3 and 8 are the discriminators most likely to favor Darwin;
1 and 5/7 test the overhead / no-tool baseline.

---

## 3. Metrics (captured per run)

Primary:
- **correct** — checker verdict (0/1).
- **latency_s** — wall-clock for the turn.
- **cost** — tokens in/out × model-card pricing (est.); tokens from the
  headless JSON (lite) / session token stats (darwin) where available.

Secondary / diagnostic:
- **tool_calls** — count + ok-rate.
- **engine internals** (darwin only): iterations run, and terminal mode —
  `converged` (cycle set `final_answer`) vs `grace` (wairu's grounded
  grace-synthesis fired) vs `fallback` (dropped to lite).
- **clean** — output free of leaked control tokens / `<think>` (quality).

Derived (per category, per model, per engine):
- **accuracy** = mean(correct)
- **cost/latency deltas** = darwin − lite
- **Darwin convergence rate** = converged / total (a Darwin-health signal)

---

## 4. Model matrix

Diverse, current models spanning providers and tiers (keys in
`/av/data/dbs/.env`, loaded directly; DeepSeek/Kimi/OpenAI hit natively, the
rest via OpenRouter/Poe/zai). The **working set** is the subset that passed a
PONG probe (§7):

| Label | Provider / model | Tier | Probe |
|-------|------------------|------|-------|
| deepseek-v4 | `deepseek` / `deepseek-v4-pro` | strong, cheap | ✅ 14.9s |
| gpt-5.4 | `openai` / `gpt-5.4-2026-03-05` | frontier | ✅ 14.8s |
| kimi-k2.6 | `kimi` / `kimi-k2.6` | strong | ✅ 20.4s |
| qwen3 | `openrouter` / `qwen/qwen3-235b-a22b-2507` | strong OSS | ✅ 11.7s |
| glm-5.2 | `zai` / `glm-5.2` | strong OSS | ✅ 19.3s |
| gemini-3.1 | `google` / `gemini-3.1-flash-lite` | fast/cheap | ❌ timeout (also via Poe) |
| sonnet-4.6 | `openrouter` / `anthropic/claude-sonnet-4.6` | frontier | ❌ 402 (no OpenRouter credit) |

Five models span the tiers well (frontier `gpt-5.4`, strong-cheap
`deepseek-v4`, three strong-OSS). Gemini and Claude are re-probed via Poe and
added if they come online.

Trials: **1 to start** (Darwin turns are expensive — see §7 timing note),
raising to ≥2 for the final numbers once the matrix is proven tractable. Run in
the background, persist incrementally, resumable.

---

## 4b. Bugs surfaced by the eval (a benefit in itself)

Running the harness across real providers immediately exposed defects that the
mock-based test suite never could. Two fixed, one documented:

1. **llmcore `EpisodeType.TOOL_USE` doesn't exist** (FIXED, llmcore
   `9d8c540`). The Darwin UPDATE phase recorded every iteration as
   `EpisodeType.TOOL_USE`, but the enum has only THOUGHT/ACTION/OBSERVATION/
   USER_INTERACTION/AGENT_REFLECTION → `AttributeError` swallowed by a broad
   except → **no Darwin episode was ever written to episodic memory.** Now
   records as `ACTION`. (Surfaced in the cap-3 debug log.)
2. **kimi 400 on every tool turn** (FIXED, llmcore `ca0ce10`). Moonshot rejects
   empty/null assistant content ("message … must not be empty"); a tool-calls
   turn (no prose) and the spurious empty-text assistant message wairu stores
   alongside a tool_calls-only response both tripped it. All 4 kimi *lite* tool
   tasks 400'd. Fixed by padding empty assistant content to a single space.
3. **deepseek-v4-pro leaks DSML tool-call markup on multi-round turns** (FIXED
   2026-07-09, llmcore: provider-boundary normalization into structured
   tool_calls; live-verified on the error_recovery repro — see §9). On the error_recovery task's 2nd round, deepseek emitted a tool
   call as `<｜｜DSML｜｜tool_calls>…invoke name="list_dir"…>` **text** in
   `message.content` instead of the structured `tool_calls` field.
   `extract_tool_calls` reads only the structured field, so the markup fell
   through as the final answer. Single-round deepseek tool tasks are fine.

## 5. Analysis

Produce a results table and answer:
1. **Overall:** Darwin vs Lite accuracy, mean latency, mean cost.
2. **By category:** where does Darwin win / lose (expect wins on 3, 8; losses
   on 1 latency/cost)?
3. **By model:** does Darwin's benefit depend on model strength (H4)?
4. **Darwin health:** convergence rate; how often the grace pass rescues it.
5. **Verdict:** is Darwin worth the cost as a default, as an opt-in for a
   task class, or does it need prompt work (see §8) before it pays off?

Present as: a summary table (accuracy/latency/cost per engine), a
per-category delta table, and a short written verdict.

---

## 6. Harness

`benchmarks/darwin_vs_lite.py` (reusable, resumable):
- Seeds a fixed scratch project (known files → deterministic checkers).
- **Lite runner:** `wairu -p <task> --provider P --model M --output-format json
  --permission-mode approve-all` as a subprocess; parse JSON for
  response/tool_calls/tokens; time externally.
- **Darwin runner:** drive `REPLSession(engine="darwin")` in-process with
  auto-approval, wrapping `stream_cognitive_updates` to count iterations and
  detect converged/grace/fallback; time the turn.
- Writes `results.jsonl` incrementally (one line per run) so a crash/timeout
  loses nothing and the run is resumable; a `--summary` mode prints the tables.
- Never uses Ollama (remote providers only, per project policy).

---

## 7. Provider/model probe — results + timing reality

PONG-probed every target model via `wairu -p`. Working set (5): deepseek-v4,
gpt-5.4, kimi-k2.6, qwen3, glm-5.2. Dropped: gemini-3.1 (timeouts on both
`google` and Poe), sonnet-4.6 (OpenRouter 402 — no credit).

**Timing reality (drives the trial count and timeouts):** a *lite* turn is
~9–20s. A *darwin* turn is **far** more expensive — one iteration is ~7 phase
LLM calls (PERCEIVE/PLAN/THINK/[VALIDATE skipped]/ACT/OBSERVE/REFLECT/UPDATE),
and the cycle runs up to its `max_iterations` budget when it never sets
`final_answer`. On deepseek a trivial no-tool task **ran past 420s without
converging** at the default 10-iteration budget (it burned the whole budget).
Consequences baked into the harness:

- Darwin uses a **reduced iteration budget** (`[wairu.darwin]
  headless_max_iterations`, e.g. 3–5) for the benchmark, else the matrix is
  intractable and every trivial task times out.
- Darwin timeout is generous (600s); lite is 150s.
- Start at **1 trial**; the darwin arm alone is ~7 tasks × 5 models = 35 slow
  runs.
- This non-convergence-on-simple-tasks is itself a **headline result**, not
  just a harness nuisance (confirms H1 — Darwin's overhead is real, and its
  default f-string prompts don't reliably synthesize a final answer).

---

## 8. Prompt & Grimoire dimension — CONFIRMED findings

> **2026-07-09 addendum — this section is now HISTORICAL.** The July 2026
> overhaul (grimoire 0.4.0, llmcore 0.52.0, wairu 0.3.0) made the control
> plane the **always-on default**: llmcore hard-depends on grimoire and ships
> a bundled `llmcore-builtin` pack covering every cycle prompt (f-string
> fallbacks DELETED, registry required, fail-loud startup validation); wairu
> ships the `wairu-core` pack and composes `llmcore-builtin < wairu-core <
> user` through one shared `GrimoireRuntime` (`[wairu.grimoire] enabled` is
> deprecated/ignored); plugin/MCP tools register as runes via the single
> `RuneCatalog` path feeding BOTH engines; builtin tools are catalog-driven
> from rune contracts. The planned `darwin+grimoire` third arm is therefore
> moot — **every darwin run is now a grimoire run**. The convergence fixes
> (finish tool, in-cycle forced finalize, `termination_reason`) also retired
> wairu's grace crutch (§9). The comparison re-run against the 2026-07-08
> baseline is still **pending**.

A dedicated investigation (this session) answered "are tools/prompts/skills
managed by Grimoire for llmcore's Darwin cycle?" **The plumbing exists and is
correctly wired, but by default it is entirely inert.** Verdict:

- **Prompts.** The cycle passes a `prompt_registry` into its phases, but only
  **4 of 8 phases** ever consult it — THINK→`thinking_prompt`,
  PLAN→`planning_prompt`, VALIDATE→`validation_prompt`,
  REFLECT→`reflection_prompt` (PERCEIVE/OBSERVE/UPDATE/ACT do no lookup). With
  stock config the registry is `None` (`[wairu.grimoire] enabled=false`), so
  **all phases run on hardcoded llmcore f-strings** (e.g. `think.py:721`).
  Even if you enable Grimoire, the **4 required spell ids ship nowhere** — no
  pack (including wairu's own `wairu-research-spells`) defines them — so
  `render()` raises and the phase falls back to the f-string anyway, unless you
  also set a `prompt_map` bridging those 4 keys to real spells.
- **The validate arm is doubly dead:** wairu defaults `skip_validation=true` on
  the Darwin path, so even a wired `validation_prompt` never executes.
  Effectively **only THINK / PLAN / REFLECT** are Grimoire-overridable on
  wairu's default Darwin path.
- **Tools.** The cycle's tools are registered **directly from wairu plugins**
  into llmcore's ToolManager (`manager.py:1545`, and `darwin_stream.
  register_plugin_tools` for the REPL/headless path) — **not** as Grimoire
  runes. Grimoire's rune→tool-schema bridge (`grimoire.bind.llmcore`) is never
  imported by wairu. Enabling `[wairu.grimoire]` populates Grimoire *from*
  wairu tools (reverse direction) and adds intent-matched **prompt hints** to
  the cycle's context string — but routes **no executable tools** through
  Grimoire.
- **Skills / rituals.** Not used by the Darwin cycle at all — F8 skill
  contracts and rituals attach only to the *lite* ToolDispatcher / the REPL
  `/skills` command.

**So the default Darwin cycle = f-string prompts + directly-registered wairu
tools + no skills.** The user's expectation ("Grimoire should handle these for
llmcore") is architecturally supported but not the live default.

**Impact on the eval — the "darwin-tuned" arm.** Because the benchmarked
default Darwin runs on f-string prompts, a fair reading of any Darwin
under-performance must separate architecture from prompt quality. So the eval
plans a **third arm, `darwin+grimoire`**: author a Grimoire cognitive-cycle
spell pack defining `thinking_prompt` / `planning_prompt` / `reflection_prompt`
(the 3 live phases), enable `[wairu.grimoire]`, and re-run. If that arm closes a
gap, the problem was prompts; if not, it's the architecture/overhead. Either
way the verdict states which prompt regime each Darwin number came from.

**Follow-on work (tracked in `IMPROVEMENT_PLAN_2026-07.md`):** if we want
Grimoire to genuinely own the cycle's control plane, three separate pieces are
needed — (1) a cognitive-cycle **spell pack** at the looked-up ids, (2) a
Grimoire→llmcore **ToolManager bridge** (`grimoire.bind.llmcore`, currently
unused) so tools are runes, and (3) extending registry lookups to the other
phases. The prompt-pack alone (piece 1) is the cheapest lever and the only one
the eval needs.

---

## 9. Open follow-ups (feed the improvement plan)

> **2026-07-09 addendum — status.** Shipped since this list was written:
> **over-tooling/convergence** — finish-tool convergence, in-cycle forced
> finalize + `remaining_steps`, conditional PLAN, redundant-call detector,
> direct-answer THINK spell (llmcore `4e6c5af`..`0c334ec`); **grace is
> RETIRED** (wairu `f0eb8df`) — terminal modes are now
> `converged|forced|fallback|error` and the headless JSON carries the raw
> `termination_reason`; **darwin token capture** — per-phase `PhaseUsage` +
> `record_agent_usage` flushed by wairu at run/segment end, so headless
> `tokens_used` is real; **harness** — restraint-aware scoring (`restrained`
> column + restraint tables), `termination_reason` capture, `--trials`.
> Still open: the deepseek DSML leak below; the ≥2-trial re-run against the
> 2026-07-08 baseline.

- **deepseek-v4-pro DSML tool-call leak** (bug 3, §4b). The deepseek provider
  must parse text-format DSML tool calls (`<｜｜DSML｜｜tool_calls>…`) from
  `message.content` as a fallback when the structured `tool_calls` field is
  empty, map them to `ToolCall`, and strip the markup from displayed content.
  Model-specific and format-fiddly → its own focused change with provider
  tests. Until then, multi-round deepseek tool use can leak markup.
- **Darwin over-tools / doesn't self-converge.** Early runs show Darwin
  invoking tools on *no-tool* tasks (a git-knowledge question → 5 tool calls,
  206s, answer only via grace) and rarely setting `final_answer` itself.
  Prompt work (the §8 spell pack) is the first lever: a THINK/PLAN prompt that
  answers directly when no tool is needed, plus a stronger convergence/stop
  instruction.
- **Darwin token capture.** `tokens_used` reads 0 for darwin turns (the
  cognitive-cycle session's token stats aren't populated the way the lite
  path's are), so cost comparison leans on latency + tool-call counts for now;
  wiring darwin token accounting is a harness/llmcore follow-up.
- **Raise trials to ≥2** for the final numbers — the matrix proved tractable
  (darwin turns run 40–210s, not the feared 7 min, after the reduced iteration
  budget + the EpisodeType fix).

---

## 10. Results — first run (2026-07-08)

**Setup.** 5 models (deepseek-v4, gpt-5.4, kimi-k2.6, qwen3, glm-5.2) × 7 tasks
× 2 engines × 1 trial = 70 runs. Darwin at `headless_max_iterations=5`,
`skip_validation=true` (default). Includes the EpisodeType + kimi fixes. Reg­en
with `python benchmarks/darwin_vs_lite.py summary`.

### Overall

| Engine | Runs | Accuracy | Mean latency | Errors |
|--------|-----:|---------:|-------------:|-------:|
| **darwin** | 35 | **97.1%** | **87.0s** | 0 |
| **lite** | 35 | **91.4%** | **12.1s** | 0 |

Darwin is **+5.7pts more accurate** but **~7× slower** (and its tokens aren't
captured — see §9 — so cost is understated further; each Darwin iteration is
~7 phase LLM calls).

### Accuracy by category (the whole story is one row)

| Category | Darwin | Lite | Note |
|----------|:------:|:----:|------|
| **error-recovery** | **100%** | **40%** | ← the entire Darwin edge |
| trivial-notool | 80% | 100% | Darwin over-tools (deepseek shelled out for 17×23) |
| knowledge-notool | 100% | 100% | tie |
| reasoning-notool | 100% | 100% | tie |
| single-tool | 100% | 100% | tie |
| read-extract | 100% | 100% | tie |
| multi-step-tool | 100% | 100% | tie |

**error-recovery** ("read a missing file; if absent, list the dir") is the
multi-round tool task. Lite fails it on **3/5** models (40%): deepseek leaks
DSML markup (bug 3), while gpt-5.4 and glm-5.2 both stop after one round
announcing "I need one more tool call" / "Let me list what's there instead" and
never take it (the single-shot stall). The two lite passes are kimi-k2.6 and
qwen3. Darwin's iterate-then-grace loop recovers on **all 5**. This is H2
confirmed: Darwin's value shows up precisely in multi-round / recover-and-continue
work.

### By model (accuracy · mean latency)

| Model | Darwin acc | Lite acc | Darwin lat | Lite lat |
|-------|:----------:|:--------:|-----------:|---------:|
| deepseek-v4 | 86% | 86% | 97.6s | 10.4s |
| gpt-5.4 | **100%** | 86% | **24.8s** | 9.1s |
| glm-5.2 | **100%** | 86% | 43.3s | 13.8s |
| kimi-k2.6 | 100% | 100% | **219.1s** | 16.6s |
| qwen3 | 100% | 100% | 50.2s | 10.4s |

- **Darwin lifts gpt-5.4 and glm-5.2 from 86%→100%** by fixing error-recovery.
- **gpt-5.4 is the best Darwin driver** — 100% at only 25s/turn (it converges
  natively and doesn't over-tool).
- **kimi-k2.6 is the worst fit** — 219s/turn (a thinking model, every phase
  call is slow); accurate but impractically slow under Darwin.
- **deepseek ties itself** — Darwin fixes deepseek's error-recovery (lite's
  DSML leak) but Darwin also over-tools deepseek's trivial task, so 86% = 86%
  with *different* failures.

### Darwin health

- **Convergence rate 74%** (26/35 set `final_answer` natively; **9/35 needed
  the grounded grace pass**). Grace is doing real work — without it those 9
  would have dropped to lite. Raising native convergence is a prompt-tuning
  goal (§8/§9).
- **Mean iterations 2.29.**
- Only Darwin "failure": deepseek trivial_math — right answer ("391") but it
  used a tool, so it fails the *restraint* criterion. Correct-but-wasteful, not
  wrong.

### Verdict

1. **Keep Lite the default.** It matches Darwin on 6/7 categories at ~1/7 the
   latency and is the only engine with token accounting today.
2. **Make Darwin the opt-in for its niche** — multi-step, recover-and-continue,
   error-prone turns — via `--engine darwin` or (better) `--engine auto` so the
   F5 router sends only complex turns to it. The error-recovery result is the
   concrete justification.
3. **The architecture is validated *for its niche*, but the default prompts are
   the bottleneck.** Darwin over-tools simple tasks and converges natively only
   74% of the time — and it runs on **f-string prompts** (§8), not tuned ones.
   The highest-value next step is the **§8 `darwin+grimoire` arm**: a
   cognitive-cycle spell pack whose THINK/PLAN prompts (a) answer directly when
   no tool is needed and (b) push harder toward a `final_answer`. Then re-run
   this exact matrix; if over-tooling drops and convergence rises, prompts were
   the ceiling — and Darwin gets cheaper without losing its error-recovery win.
4. **Fix the deepseek DSML leak** (bug 3) — it's the only thing making *lite*
   lose error-recovery on deepseek, and it will bite any multi-round deepseek
   use regardless of engine.

### Caveats

- **1 trial** — provider noise isn't averaged out yet (§9 wants ≥2). The
  category signal (error-recovery) is large enough to trust; the per-model
  latencies are single-sample.
- **Darwin tokens uncaptured** — cost gap is *understated*.
- **7 tasks** — a deliberately small, deterministic suite. It cleanly separates
  the engines on the dimension that matters (multi-round robustness); it is not
  a broad capability benchmark.

## 11. Re-run results — 2026-07-09 (post-overhaul, 140 runs, 2 trials)

Raw: `benchmarks/results/results_2026-07-09_rerun.jsonl`. vs the 2026-07-08 baseline:

| Metric | Baseline | Re-run |
|---|---|---|
| Darwin accuracy | 97.1% | **100%** (70/70; error-recovery 100% both times) |
| Darwin mean latency | 87.0s | **75.2s** (−14%) |
| Darwin mean iterations | 2.29 | **1.67** (−27%) |
| Darwin tokens/turn | 0 (broken) | **10,503 (real)** — honest cost ≈ 7× lite's 1,461 |
| Grace rescues | 26% (wairu-side crutch) | **0** — 19% in-cycle `forced_finalize` (by design), grace retired |
| Trivial over-tooling | darwin 80% restrained | **100% correct; 86.7% zero-tool** across no-tool cats (mean 0.33 calls) |
| Lite accuracy | 91.4% | 87.1% (error-recovery 20% — the open deepseek DSML leak + single-shot stall dominate both trials) |

Verdict upgrades: Darwin is now **perfect on the suite, faster, self-contained
(no external rescue), and honestly costed**. Follow-ups: 26% of darwin runs
report no `termination_reason` (early text-answer path telemetry gap — file
it); native `finish_tool` calls are rare (2/70 — models prefer the text
contract; acceptable since both are in-cycle convergence); lite's
error-recovery remains gated on the deepseek DSML provider fix (§9).

## 12. Validation run — 2026-07-09b (fresh 140 runs, same config)

Raw: `benchmarks/results/results_2026-07-09b_validation.jsonl`. Three-way:

| Metric | 07-08 baseline | 07-09 re-run | 07-09b validation |
|---|---|---|---|
| Darwin accuracy | 97.1% | 100% | 98.6% |
| Darwin latency | 87.0s | 75.2s | 69.7s |
| Darwin tokens/turn | 0 (broken) | 10,503 | 11,635 |
| Grace rescues | 26% | 0 | 0 |
| In-cycle forced_finalize | — | 19% | 21% |
| Native finish_tool | — | 3% | 7% |
| Error-recovery (darwin/lite) | 100/40 | 100/20 | 90/30 |
| Lite accuracy | 91.4% | 87.1% | 88.6% |

**Stability verdict:** the post-overhaul gains REPRODUCE. Darwin holds a
97–100% accuracy band at 70–75s (vs 87s baseline), with zero external
rescues and honest ~7–8× token cost vs lite. The error-recovery edge
(+60–70pts) is stable across all three datasets. Residuals: no-tool
restraint wobbles (76.7–88.6% zero-tool, mean 0.33–0.57 calls — much better
than the baseline's tool-for-17×23 behavior but prompt-tuning headroom
remains); one darwin miss this run (glm-5.2 error_recovery trial); the
`termination_reason` telemetry gap (~17% "(none)") persists on the early
text-answer path; lite error-recovery stays low pending the deepseek DSML
provider fix (§9).
