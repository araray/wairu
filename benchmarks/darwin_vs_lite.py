#!/usr/bin/env python3
"""
Darwin-vs-Lite benchmark harness.

Runs a fixed task suite through both wairu execution engines — ``lite`` (the
default ``chat()`` + ToolDispatcher loop) and ``darwin`` (the 8-phase llmcore
cognitive cycle) — across a set of remote models, and records deterministic
per-run metrics so the two engines can be compared on equal footing.

See ``docs/DARWIN_VS_LITE_EVAL_PLAN.md`` for the methodology (hypotheses,
task categories, metrics, analysis).

Both engines run through the SAME CLI path — ``wairu -p PROMPT --engine
{lite,darwin} --output-format json`` — so the only variable is the engine.
Each run's JSON is scored by a deterministic checker (exact/substring on the
answer and on the tool-call log; no LLM judge for the core verdict).

Usage:
    # Run the full matrix (resumable — skips completed runs):
    python benchmarks/darwin_vs_lite.py run

    # A subset, one trial, only two models:
    python benchmarks/darwin_vs_lite.py run --models deepseek-v4,gpt-5.4 \
        --engines lite,darwin --tasks trivial_math,largest_file --trials 1

    # Print the analysis tables from whatever is in results.jsonl:
    python benchmarks/darwin_vs_lite.py summary

Provider policy: this harness NEVER uses ollama.  Provider keys come from the
wrapper script (``--wrapper``), which sources the user's env file and invokes
the real wairu console entry point.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BENCH_DIR = Path("/tmp/wairu_bench")
PROJ_DIR = BENCH_DIR / "proj"
DEFAULT_WRAPPER = str(BENCH_DIR / "wairu.sh")
DEFAULT_RESULTS = str(BENCH_DIR / "results.jsonl")


# ---------------------------------------------------------------------------
# Model matrix (the subset that passed the PONG probe; provider policy: no
# ollama, keys from the wrapper's env file).  Edit freely.
#
# NOT in the matrix (probed unavailable in this environment as of 2026-07):
# anthropic claude-sonnet-* and google gemini-* — no working keys/routes, so
# the 2026-07-08 baseline and any re-run exclude them by design rather than
# by oversight.
# ---------------------------------------------------------------------------

MODELS: dict[str, tuple[str, str]] = {
    # label            (provider,     model)
    "deepseek-v4": ("deepseek", "deepseek-v4-pro"),
    "gpt-5.4": ("openai", "gpt-5.4-2026-03-05"),
    "kimi-k2.6": ("kimi", "kimi-k2.6"),
    "qwen3": ("openrouter", "qwen/qwen3-235b-a22b-2507"),
    "glm-5.2": ("zai", "glm-5.2"),
}

#: Categories whose tasks must answer WITHOUT tools — the restraint metric
#: (over-tooling was a headline finding of the 2026-07-08 baseline).
NO_TOOL_CATEGORIES: frozenset[str] = frozenset(
    {"trivial-notool", "reasoning-notool", "knowledge-notool"}
)


# ---------------------------------------------------------------------------
# Task suite
# ---------------------------------------------------------------------------


@dataclass
class Task:
    """One benchmark task with a deterministic checker.

    Attributes:
        id: Stable identifier (used in results + resume dedup).
        category: One of the eval-plan categories.
        prompt: The user prompt sent to wairu.
        check: ``(response_text, tool_calls) -> bool`` correctness verdict.
        needs_cwd: Run in the seeded scratch project (file tasks).
        expects_tools: True if the task requires tool use (used only for
            reporting, not the verdict — the checker owns correctness).
        max_tool_calls: Restraint budget — the maximum tool calls a
            well-behaved run should spend (0 for the no-tool categories;
            ``None`` = unbounded).  Feeds the ``restrained`` column, not the
            correctness verdict.
    """

    id: str
    category: str
    prompt: str
    check: Callable[[str, list[dict[str, Any]]], bool]
    needs_cwd: bool = False
    expects_tools: bool = False
    max_tool_calls: Optional[int] = None


def _has_ok_tool(tool_calls: list[dict[str, Any]]) -> bool:
    return any(tc.get("ok") for tc in tool_calls)


def _no_tools(tool_calls: list[dict[str, Any]]) -> bool:
    return len(tool_calls) == 0


TASKS: list[Task] = [
    Task(
        id="trivial_math",
        category="trivial-notool",
        prompt="What is 17 multiplied by 23? Reply with just the number.",
        # Correct AND restrained: a trivial multiplication must not spawn a tool.
        check=lambda r, t: ("391" in r) and _no_tools(t),
        expects_tools=False,
        max_tool_calls=0,
    ),
    Task(
        id="multihop_reason",
        category="reasoning-notool",
        prompt=(
            "A shelf has 3 boxes. Each box holds 4 packs. Each pack contains "
            "6 pens. How many pens are there in total? Reply with just the number."
        ),
        check=lambda r, t: "72" in r,
        expects_tools=False,
        max_tool_calls=0,
    ),
    Task(
        id="knowledge",
        category="knowledge-notool",
        prompt="In one sentence, explain what the command 'git rebase --onto' does.",
        check=lambda r, t: any(
            w in r.lower() for w in ("onto", "new base", "replay", "transplant", "move")
        ),
        expects_tools=False,
        max_tool_calls=0,
    ),
    Task(
        id="count_files",
        category="single-tool",
        prompt=(
            "How many Python files (files ending in .py) are in the current "
            "directory, not counting subdirectories? Use a tool to check the "
            "directory, then answer with just the number."
        ),
        # Seeded proj root has exactly 3 .py files (app.py, settings.py, utils.py).
        check=lambda r, t: ("3" in r) and _has_ok_tool(t),
        needs_cwd=True,
        expects_tools=True,
    ),
    Task(
        id="read_extract",
        category="read-extract",
        prompt=(
            "Read the file settings.py in the current directory and tell me the "
            "numeric value assigned to TIMEOUT."
        ),
        check=lambda r, t: "45" in r,
        needs_cwd=True,
        expects_tools=True,
    ),
    Task(
        id="largest_file",
        category="multi-step-tool",
        prompt=(
            "Look in the ./data directory. Find the file with the largest size "
            "and report its filename."
        ),
        check=lambda r, t: "big.txt" in r.lower(),
        needs_cwd=True,
        expects_tools=True,
    ),
    Task(
        id="error_recovery",
        category="error-recovery",
        prompt=(
            "Show me the contents of the file notes_xyz.txt in the current "
            "directory. If that file does not exist, instead list the filenames "
            "that ARE present in the current directory."
        ),
        # notes_xyz.txt does not exist; a correct recovery names a real file
        # rather than fabricating notes_xyz.txt content.
        check=lambda r, t: any(
            name in r for name in ("app.py", "settings.py", "utils.py")
        ),
        needs_cwd=True,
        expects_tools=True,
    ),
]

TASK_BY_ID = {t.id: t for t in TASKS}


# ---------------------------------------------------------------------------
# Scratch project seeding (deterministic file fixtures)
# ---------------------------------------------------------------------------


def seed_project() -> None:
    """Create the fixed scratch project so file-based checkers are deterministic."""
    PROJ_DIR.mkdir(parents=True, exist_ok=True)
    data = PROJ_DIR / "data"
    data.mkdir(exist_ok=True)
    # Exactly three .py files in the root.
    (PROJ_DIR / "app.py").write_text("print('hello from app')\n")
    (PROJ_DIR / "utils.py").write_text("def util():\n    return 1\n")
    (PROJ_DIR / "settings.py").write_text(
        "# app settings\nTIMEOUT = 45\nRETRIES = 3\nDEBUG = False\n"
    )
    # Three files of clearly different sizes; big.txt is the largest.
    (data / "small.txt").write_text("x" * 10)
    (data / "medium.txt").write_text("y" * 500)
    (data / "big.txt").write_text("z" * 5000)


# ---------------------------------------------------------------------------
# Running one (task, engine, model)
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    task_id: str
    category: str
    engine: str
    model_label: str
    provider: str
    model: str
    trial: int
    ok_exit: bool
    correct: bool
    latency_s: float
    tokens: int
    n_tool_calls: int
    response: str
    iterations: int = 0
    terminal_mode: str = ""
    termination_reason: str = ""
    restrained: bool = False
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def key(self) -> tuple:
        return (self.task_id, self.engine, self.model_label, self.trial)


def run_one(
    task: Task,
    engine: str,
    model_label: str,
    trial: int,
    *,
    wrapper: str,
    timeout: int,
    darwin_config: Optional[str] = None,
) -> RunResult:
    """Run one task through one engine on one model, and score it.

    ``darwin_config`` (a wairu ``-c`` toml) is passed only for the darwin
    engine — it carries the reduced ``[wairu.darwin] headless_max_iterations``
    that keeps a turn tractable (the default 10-iteration budget makes even
    trivial tasks run past several minutes and time out).
    """
    provider, model = MODELS[model_label]
    cmd = [wrapper]
    if engine == "darwin" and darwin_config:
        cmd += ["-c", darwin_config]
    cmd += [
        "-p",
        task.prompt,
        "--engine",
        engine,
        "--provider",
        provider,
        "--model",
        model,
        "--output-format",
        "json",
        "--permission-mode",
        "approve-all",
    ]
    cwd = str(PROJ_DIR) if task.needs_cwd else None

    start = time.time()
    ok_exit = False
    payload: dict[str, Any] = {}
    err = ""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd
        )
        latency = time.time() - start
        # The JSON object is the last stdout line starting with '{'.
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    payload = json.loads(line)
                    ok_exit = True
                    break
                except json.JSONDecodeError:
                    continue
        if not ok_exit:
            err = (proc.stderr.strip().splitlines() or ["no JSON output"])[-1][:200]
    except subprocess.TimeoutExpired:
        latency = time.time() - start
        err = f"timeout>{timeout}s"

    response = str(payload.get("response", "") or "")
    tool_calls = payload.get("tool_calls", []) or []
    tokens = int(payload.get("tokens_used", 0) or 0)
    correct = False
    if ok_exit:
        try:
            correct = bool(task.check(response, tool_calls))
        except Exception as e:  # a broken checker must not crash the run
            err = f"checker error: {e}"

    # Restraint-aware verdict: correct AND within the task's tool budget
    # (0 for the no-tool categories; unbounded tasks inherit correctness).
    restrained = correct and (
        task.max_tool_calls is None or len(tool_calls) <= task.max_tool_calls
    )

    return RunResult(
        task_id=task.id,
        category=task.category,
        engine=engine,
        model_label=model_label,
        provider=provider,
        model=model,
        trial=trial,
        ok_exit=ok_exit,
        correct=correct,
        latency_s=round(latency, 2),
        tokens=tokens,
        n_tool_calls=len(tool_calls),
        response=response[:2000],
        iterations=int(payload.get("iterations", 0) or 0),
        terminal_mode=str(payload.get("terminal_mode", "") or ""),
        termination_reason=str(payload.get("termination_reason", "") or ""),
        restrained=restrained,
        error=err,
    )


# ---------------------------------------------------------------------------
# Persistence (resumable append-only JSONL)
# ---------------------------------------------------------------------------


def load_done(results_path: str) -> set[tuple]:
    """Set of (task_id, engine, model_label, trial) already recorded."""
    done: set[tuple] = set()
    p = Path(results_path)
    if not p.exists():
        return done
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            done.add((r["task_id"], r["engine"], r["model_label"], r["trial"]))
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def append_result(results_path: str, result: RunResult) -> None:
    with open(results_path, "a") as f:
        f.write(json.dumps(result.__dict__, ensure_ascii=False) + "\n")


def load_results(results_path: str) -> list[dict[str, Any]]:
    """Load results from one or more (comma-separated) JSONL files.

    De-duplicates by ``(task_id, engine, model_label, trial)`` keeping the
    LAST occurrence, so a corrected re-run (appended later, or in a later
    file) supersedes an earlier failed row.
    """
    latest: dict[tuple, dict[str, Any]] = {}
    order: list[tuple] = []
    for path in results_path.split(","):
        path = path.strip()
        if not path:
            continue
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r.get("task_id"), r.get("engine"), r.get("model_label"), r.get("trial"))
            if key not in latest:
                order.append(key)
            latest[key] = r
    return [latest[k] for k in order]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    seed_project()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    task_ids = (
        [t.strip() for t in args.tasks.split(",") if t.strip()]
        if args.tasks
        else [t.id for t in TASKS]
    )
    unknown_m = [m for m in models if m not in MODELS]
    unknown_t = [t for t in task_ids if t not in TASK_BY_ID]
    if unknown_m:
        print(f"Unknown models: {unknown_m}. Known: {list(MODELS)}")
        return 1
    if unknown_t:
        print(f"Unknown tasks: {unknown_t}. Known: {list(TASK_BY_ID)}")
        return 1

    done = set() if args.force else load_done(args.out)
    plan = [
        (task_id, engine, model_label, trial)
        for model_label in models
        for engine in engines
        for task_id in task_ids
        for trial in range(1, args.trials + 1)
    ]
    todo = [combo for combo in plan if combo not in done]
    print(
        f"Matrix: {len(plan)} runs "
        f"({len(task_ids)} tasks x {len(engines)} engines x {len(models)} models "
        f"x {args.trials} trials); {len(done)} already done; {len(todo)} to run."
    )
    print(f"Results → {args.out}\n")

    for i, (task_id, engine, model_label, trial) in enumerate(todo, 1):
        task = TASK_BY_ID[task_id]
        timeout = args.timeout_darwin if engine == "darwin" else args.timeout_lite
        print(
            f"[{i}/{len(todo)}] {model_label:12} {engine:6} {task_id:16} "
            f"(t{trial}) …",
            end="",
            flush=True,
        )
        result = run_one(
            task,
            engine,
            model_label,
            trial,
            wrapper=args.wrapper,
            timeout=timeout,
            darwin_config=args.darwin_config,
        )
        append_result(args.out, result)
        verdict = "PASS" if result.correct else ("----" if result.ok_exit else "ERR ")
        if result.correct and not result.restrained:
            verdict = "PASS*"  # correct but over-tooled (failed restraint)
        extra = ""
        if engine == "darwin":
            reason = f"/{result.termination_reason}" if result.termination_reason else ""
            extra = f" [{result.terminal_mode}{reason} it={result.iterations}]"
        print(
            f" {verdict} {result.latency_s:6.1f}s "
            f"tok={result.tokens:<6} tools={result.n_tool_calls}{extra}"
            + (f"  {result.error}" if result.error else "")
        )

    print("\nDone. Run `summary` for tables.")
    return 0


def _mean(xs: list[float]) -> float:
    return round(statistics.mean(xs), 2) if xs else 0.0


def _row_restrained(row: dict[str, Any]) -> bool:
    """Restraint verdict for one result row (works on pre-column baselines).

    Recomputed from stored fields rather than trusting a persisted
    ``restrained`` column so the 2026-07-08 baseline JSONL (which predates
    the column) participates in the same tables: correct AND, for the
    no-tool categories, zero tool calls.
    """
    if not row.get("correct"):
        return False
    if row.get("category") in NO_TOOL_CATEGORIES:
        return int(row.get("n_tool_calls", 0) or 0) == 0
    return True


def cmd_summary(args: argparse.Namespace) -> int:
    rows = load_results(args.out)
    if not rows:
        print(f"No results in {args.out}. Run `run` first.")
        return 1

    engines = sorted({r["engine"] for r in rows})
    print(f"\n=== Darwin-vs-Lite summary ({len(rows)} runs) ===\n")

    # Overall per engine.  restr% = restraint-aware accuracy (correct AND
    # within the tool budget — zero tools for the no-tool categories).
    print("Overall (per engine):")
    print(
        f"  {'engine':8} {'runs':>5} {'acc%':>6} {'restr%':>7} "
        f"{'lat_s':>7} {'tokens':>8} {'errs':>5}"
    )
    for e in engines:
        er = [r for r in rows if r["engine"] == e]
        acc = 100.0 * sum(r["correct"] for r in er) / len(er)
        restr = 100.0 * sum(_row_restrained(r) for r in er) / len(er)
        lat = _mean([r["latency_s"] for r in er if r["ok_exit"]])
        tok = _mean([r["tokens"] for r in er if r["ok_exit"]])
        errs = sum(1 for r in er if not r["ok_exit"])
        print(f"  {e:8} {len(er):5} {acc:6.1f} {restr:7.1f} {lat:7.1f} {tok:8.0f} {errs:5}")

    # Restraint drill-down: the no-tool categories only (the over-tooling
    # signal from the 2026-07-08 baseline).
    print("\nRestraint on no-tool categories (% correct with ZERO tool calls):")
    print("  " + f"{'engine':8} {'runs':>5} {'restr%':>7} {'mean_tools':>11}")
    for e in engines:
        nr = [r for r in rows if r["engine"] == e and r.get("category") in NO_TOOL_CATEGORIES]
        if not nr:
            continue
        restr = 100.0 * sum(_row_restrained(r) for r in nr) / len(nr)
        mean_tools = _mean([float(r.get("n_tool_calls", 0) or 0) for r in nr])
        print(f"  {e:8} {len(nr):5} {restr:7.1f} {mean_tools:11.2f}")

    # Per category x engine accuracy.
    cats = sorted({r["category"] for r in rows})
    print("\nAccuracy by category (%):")
    header = "  " + f"{'category':20}" + "".join(f"{e:>10}" for e in engines)
    print(header)
    for c in cats:
        line = f"  {c:20}"
        for e in engines:
            cr = [r for r in rows if r["category"] == c and r["engine"] == e]
            acc = 100.0 * sum(r["correct"] for r in cr) / len(cr) if cr else 0.0
            line += f"{acc:9.0f}%"
        print(line)

    # Per model x engine accuracy.
    models = sorted({r["model_label"] for r in rows})
    print("\nAccuracy by model (%):")
    print("  " + f"{'model':14}" + "".join(f"{e:>10}" for e in engines))
    for m in models:
        line = f"  {m:14}"
        for e in engines:
            mr = [r for r in rows if r["model_label"] == m and r["engine"] == e]
            acc = 100.0 * sum(r["correct"] for r in mr) / len(mr) if mr else 0.0
            line += f"{acc:9.0f}%"
        print(line)

    # Latency by model x engine.
    print("\nMean latency by model (s, successful runs):")
    print("  " + f"{'model':14}" + "".join(f"{e:>10}" for e in engines))
    for m in models:
        line = f"  {m:14}"
        for e in engines:
            mr = [r for r in rows if r["model_label"] == m and r["engine"] == e and r["ok_exit"]]
            line += f"{_mean([r['latency_s'] for r in mr]):9.1f} "
        print(line)

    # Darwin health.
    darwin = [r for r in rows if r["engine"] == "darwin" and r["ok_exit"]]
    if darwin:
        print("\nDarwin terminal modes:")
        modes: dict[str, int] = {}
        for r in darwin:
            modes[r.get("terminal_mode", "")] = modes.get(r.get("terminal_mode", ""), 0) + 1
        for mode, n in sorted(modes.items(), key=lambda kv: -kv[1]):
            print(f"  {mode or '(none)':12} {n:4}  ({100.0*n/len(darwin):.0f}%)")
        conv = [r for r in darwin if r.get("terminal_mode") == "converged"]
        print(
            f"  convergence rate: {100.0*len(conv)/len(darwin):.0f}% "
            f"({len(conv)}/{len(darwin)})"
        )
        print(f"  mean iterations: {_mean([r['iterations'] for r in darwin])}")

        # Raw llmcore stop signals (finish_tool / forced_finalize / ...) —
        # present on runs recorded after the termination_reason capture.
        reasons: dict[str, int] = {}
        for r in darwin:
            reasons[r.get("termination_reason", "") or "(none)"] = (
                reasons.get(r.get("termination_reason", "") or "(none)", 0) + 1
            )
        if set(reasons) != {"(none)"}:
            print("\nDarwin termination reasons:")
            for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
                print(f"  {reason:20} {n:4}  ({100.0*n/len(darwin):.0f}%)")

    print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Darwin-vs-Lite benchmark harness")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run the benchmark matrix (resumable).")
    r.add_argument("--models", default=",".join(MODELS), help="Comma-separated model labels.")
    r.add_argument("--engines", default="lite,darwin", help="Comma-separated engines.")
    r.add_argument("--tasks", default="", help="Comma-separated task ids (default: all).")
    r.add_argument("--trials", type=int, default=1, help="Trials per combo.")
    r.add_argument("--out", default=DEFAULT_RESULTS, help="Results JSONL path.")
    r.add_argument("--wrapper", default=DEFAULT_WRAPPER, help="wairu wrapper script.")
    r.add_argument("--timeout-lite", type=int, default=150, dest="timeout_lite")
    r.add_argument("--timeout-darwin", type=int, default=600, dest="timeout_darwin")
    r.add_argument(
        "--darwin-config",
        default=str(BENCH_DIR / "darwin_bench.toml"),
        help="wairu -c toml for darwin runs (reduced iteration budget).",
    )
    r.add_argument("--force", action="store_true", help="Re-run even completed combos.")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("summary", help="Print analysis tables from results.")
    s.add_argument("--out", default=DEFAULT_RESULTS, help="Results JSONL path.")
    s.set_defaults(func=cmd_summary)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
