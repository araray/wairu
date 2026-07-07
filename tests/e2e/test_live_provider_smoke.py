# tests/e2e/test_live_provider_smoke.py
"""
Live remote-provider end-to-end smoke test (plan §5, "live-provider smoke").

Drives wairu *for real* — no mocks — against a **remote** LLM provider, along
both user-facing chat paths:

* **headless** — the ``wairu -p "…" --output-format json`` one-shot turn
  (:mod:`wairu.cli.commands.print_cmd`), run as a real subprocess;
* **REPL** — :class:`wairu.repl.session.REPLSession` wired the way
  ``wairu run`` wires it (``_load_config`` → ``_init_plugins_and_dispatcher``),
  then one real ``_run_cognitive_cycle`` turn.

Why this exists: the whole corpus is mock-based, and a mock-only suite once
shipped green while the REPL was silently swallowing a real **401** and
returning a hardcoded dev echo ("I received your message: …") for every
message (fixed in ``6af6f59``). Mocks cannot catch that class of bug — only a
real provider call can. So this test's core assertions are *regression
guards*: the answer must be a genuine model reply, NOT

* the dev stub echo (``"I received your message"``),
* the "no LLM configured" placeholder
  (:meth:`REPLSession._simple_response`), nor
* the "request to the model failed" error string
  (:meth:`REPLSession._format_llm_error`).

Guardrails:

* marked ``live_llm`` (registered in ``pyproject.toml``); the nightly job
  selects it with ``-m live_llm``.
* **opt-in only.** A ``pytest_collection_modifyitems`` gate in
  ``tests/conftest.py`` skips every ``live_llm`` test unless the run names the
  marker via ``-m live_llm``, so a normal ``pytest tests/`` never makes a real
  (paid) provider call — *even when a provider API key is present in the
  environment*. (A module-level ``skipif`` also skips politely when no key is
  set, but the conftest gate is what keeps the ordinary suite untouched when a
  key IS set.) The provider is read from ``WAIRU_SMOKE_PROVIDER`` (default
  ``deepseek``) and the model from ``WAIRU_SMOKE_MODEL`` (default
  ``deepseek-chat``).
* **REMOTE providers only.** This test NEVER uses or starts Ollama — local
  inference runs on the user's desktop and starting it is harmful. Only the
  remote providers in :data:`PROVIDER_API_KEY_ENV` are recognised; anything
  else (including ``ollama``) simply skips.

Content assertions are kept loose (non-empty, not-a-stub, not-an-error)
because model output is nondeterministic — we assert a *real* answer was
produced, not any exact wording.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

#: Remote providers this smoke test knows how to reach, mapped to the env var
#: that carries their API key. Deliberately a closed allowlist of REMOTE
#: providers — Ollama and other local backends are intentionally absent so the
#: test can never drive local inference.
PROVIDER_API_KEY_ENV: dict[str, str] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

#: Provider/model under test, overridable via env for the nightly matrix.
SMOKE_PROVIDER = os.environ.get("WAIRU_SMOKE_PROVIDER", "deepseek").strip().lower()
SMOKE_MODEL = os.environ.get("WAIRU_SMOKE_MODEL", "deepseek-chat").strip()

#: A short prompt whose answer is trivially non-empty for any working model.
SMOKE_PROMPT = "Reply with exactly the word PONG and nothing else."

#: An *agentic* prompt that forces one read-only file/dir tool call before the
#: model can answer. The count itself is never asserted (model output is
#: nondeterministic) — only that a file/dir tool ran and a real answer came
#: back. Kept explicit about the tool so the R-2 tool-role round-trip is
#: exercised rather than the model guessing.
AGENTIC_PROMPT = (
    "How many files are in the current working directory? "
    "Use the list_dir tool, then answer with just the number."
)

#: Read-only file/dir tools whose presence in ``tool_calls`` proves the model
#: really invoked a tool and got its result fed back (the R-2 round-trip).
FILE_DIR_TOOLS: frozenset[str] = frozenset({"list_dir", "glob", "grep"})


def _skip_reason() -> str | None:
    """Why to skip, or ``None`` when a real remote provider call is possible."""
    if SMOKE_PROVIDER not in PROVIDER_API_KEY_ENV:
        return (
            f"WAIRU_SMOKE_PROVIDER={SMOKE_PROVIDER!r} is not a recognised remote "
            f"provider (known: {', '.join(sorted(PROVIDER_API_KEY_ENV))}); "
            "this smoke test never uses local inference (e.g. Ollama)"
        )
    key_env = PROVIDER_API_KEY_ENV[SMOKE_PROVIDER]
    if not os.environ.get(key_env):
        return f"{key_env} is not set — no live {SMOKE_PROVIDER} provider available"
    return None


_SKIP_REASON = _skip_reason()

pytestmark = [
    pytest.mark.live_llm,
    pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or ""),
]


# --------------------------------------------------------------------------- #
# Regression guards — the whole point of this test.
# --------------------------------------------------------------------------- #

#: Substrings that mark a NON-answer (a stub echo or a surfaced error), any of
#: which means the provider call did not really succeed. Kept in sync with the
#: literals in ``print_cmd``/``session.py``.
_STUB_OR_ERROR_MARKERS: tuple[str, ...] = (
    "I received your message",  # historical dev echo (the shipped bug)
    "No language model is configured",  # _simple_response stub
    "The request to the model failed",  # _format_llm_error surface
)


def _assert_real_answer(text: object, *, context: str) -> None:
    """Assert *text* is a genuine, non-empty model reply — not a stub/error."""
    assert isinstance(text, str), f"{context}: response is not a string: {text!r}"
    stripped = text.strip()
    assert stripped, f"{context}: response is empty"
    for marker in _STUB_OR_ERROR_MARKERS:
        assert marker not in text, (
            f"{context}: response is a stub/error, not a real answer "
            f"(contains {marker!r}): {text!r}"
        )


def _wairu_executable() -> str:
    """Locate the ``wairu`` console script for the current interpreter.

    Prefers the script next to ``sys.executable`` (the test venv), falling back
    to ``PATH``. Skips if neither exists rather than failing.
    """
    candidate = Path(sys.executable).parent / "wairu"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("wairu")
    if found:
        return found
    pytest.skip("`wairu` console script not found next to the interpreter or on PATH")


def _parse_headless_json(stdout: str) -> dict:
    """Extract the single headless JSON payload from mixed stdout.

    ``print_cmd`` prints exactly one ``json.dumps`` object, but banners/logs may
    share stdout, so pick the last line that parses to a dict carrying the
    ``response`` key.
    """
    payload: dict | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and "response" in obj:
            payload = obj
    assert payload is not None, f"no headless JSON with a 'response' key on stdout:\n{stdout}"
    return payload


# --------------------------------------------------------------------------- #
# (a) Headless path: `wairu -p … --output-format json` as a real subprocess.
# --------------------------------------------------------------------------- #


def test_headless_live_provider_smoke() -> None:
    """`wairu -p` produces a real remote-provider answer in JSON mode."""
    exe = _wairu_executable()
    cmd = [
        exe,
        "-p",
        SMOKE_PROMPT,
        "--provider",
        SMOKE_PROVIDER,
        "--model",
        SMOKE_MODEL,
        "--output-format",
        "json",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
        # Inherit the loaded API keys; force a TTY-less stdin so the prompt is
        # taken literally (never read from a piped stdin).
        stdin=subprocess.DEVNULL,
        env=os.environ.copy(),
    )
    assert proc.returncode == 0, (
        f"wairu -p exited {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    payload = _parse_headless_json(proc.stdout)
    _assert_real_answer(payload.get("response"), context="headless -p")


# --------------------------------------------------------------------------- #
# (a2) Headless AGENTIC path: `wairu -p … --permission-mode approve-all` must
#      actually invoke a file/dir tool and feed its result back to the model.
#
# This is the regression guard for the R-2 provider bug: deepseek/mistral/kimi/
# zai once dropped first-class ``Message.tool_calls`` from their request
# payloads, so the provider rejected the tool-role turn (400) and no tool ever
# ran end-to-end — yet the PONG smoke above stayed green because it never
# drives a tool. This test MUST fail if that tool-role feedback breaks again.
# --------------------------------------------------------------------------- #


def _find_file_dir_tool_call(tool_calls: object) -> dict:
    """Return the first ``tool_calls`` record naming a file/dir tool.

    Fails the test (rather than returning ``None``) when the array is missing,
    not a list, empty, or contains no file/dir tool — each of which is exactly
    the R-2 regression we are guarding against.
    """
    assert isinstance(tool_calls, list), f"'tool_calls' is not a list: {tool_calls!r}"
    assert tool_calls, (
        "'tool_calls' is empty — the model never invoked a tool end-to-end "
        "(R-2 tool-role feedback regression?)"
    )
    for call in tool_calls:
        if isinstance(call, dict) and call.get("name") in FILE_DIR_TOOLS:
            return call
    raise AssertionError(
        "no file/dir tool "
        f"({', '.join(sorted(FILE_DIR_TOOLS))}) in tool_calls: {tool_calls!r}"
    )


def test_headless_agentic_tool_use_live(tmp_path: Path) -> None:
    """`wairu -p … approve-all` runs a real tool round-trip against the provider.

    Drives the headless path in a clean temp cwd so ``list_dir`` has a small,
    well-defined target, with approval auto-granted. Asserts a file/dir tool
    executed (``approved`` and ``ok`` both true) and that the final response is
    a genuine answer — the guard against the R-2 tool-role provider bug.
    """
    exe = _wairu_executable()
    # A small, deterministic directory for list_dir to enumerate. The *count*
    # is never asserted (model output is nondeterministic); this just gives the
    # tool a clean, cheap target instead of the whole repo.
    for i in range(3):
        (tmp_path / f"file_{i}.txt").write_text("x", encoding="utf-8")

    cmd = [
        exe,
        "-p",
        AGENTIC_PROMPT,
        "--provider",
        SMOKE_PROVIDER,
        "--model",
        SMOKE_MODEL,
        "--permission-mode",
        "approve-all",
        "--output-format",
        "json",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
        cwd=str(tmp_path),
        stdin=subprocess.DEVNULL,
        env=os.environ.copy(),
    )
    assert proc.returncode == 0, (
        f"wairu -p (agentic) exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    payload = _parse_headless_json(proc.stdout)

    call = _find_file_dir_tool_call(payload.get("tool_calls"))
    assert call.get("approved") is True, (
        f"file/dir tool was not approved under --permission-mode approve-all: {call!r}"
    )
    assert call.get("ok") is True, (
        f"file/dir tool ran but did not succeed (ok!=True) — its result likely "
        f"never fed back to the model (R-2 regression?): {call!r}"
    )

    _assert_real_answer(payload.get("response"), context="headless agentic -p")


# --------------------------------------------------------------------------- #
# (b) REPL path: the same seams `wairu run` wires, one real cognitive cycle.
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_repl_live_provider_smoke() -> None:
    """A real ``_run_cognitive_cycle`` turn returns a genuine remote answer."""
    from wairu.repl.session import REPLSession

    session = REPLSession(
        provider=SMOKE_PROVIDER,
        model=SMOKE_MODEL,
        enable_tui=False,
    )

    # Wire exactly the seams `wairu run` uses to enable real chat + tools:
    # _load_config builds the live LLMCore (sets self._llmcore), and
    # _init_plugins_and_dispatcher builds the ToolDispatcher on top of it.
    await session._load_config()
    assert session._llmcore is not None, (
        "LLMCore failed to initialise for a configured remote provider "
        f"({SMOKE_PROVIDER}/{SMOKE_MODEL})"
    )
    await session._init_plugins_and_dispatcher()

    try:
        reply = await session._run_cognitive_cycle("Reply with the word PONG.")
        _assert_real_answer(reply, context="REPL _run_cognitive_cycle")
    finally:
        # Minimal, best-effort teardown (we deliberately skip full
        # initialize()/cleanup(), which touch on-disk session state).
        registry = session._plugin_registry
        if registry is not None:
            try:
                await registry.notify_session_end(session.session_id)
                await registry.shutdown()
            except Exception:  # teardown must never fail the test
                pass
        llmcore = session._llmcore
        if llmcore is not None:
            try:
                await llmcore.close()
            except Exception:  # teardown must never fail the test
                pass


# --------------------------------------------------------------------------- #
# (c) REPL engine toggle: `/engine darwin` drives a real turn through the full
#     8-phase Darwin cognitive cycle (the runtime engine-toggle task).
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_repl_darwin_engine_live_smoke() -> None:
    """Switching the REPL to the darwin engine runs a real turn end-to-end.

    Drives the runtime engine toggle the way ``/engine darwin`` does:
    :meth:`REPLSession.set_engine` flips the active engine to ``darwin`` and
    then EVERY turn is forced through :meth:`_maybe_run_darwin_turn` (the F4
    streaming Darwin path). A genuine, non-stub answer proves the cognitive
    cycle ran against the live provider. Then ``/engine lite`` must skip the
    Darwin path entirely (no forced routing) — the regression guard that the
    default stays lite.
    """
    from wairu.repl.session import REPLSession

    session = REPLSession(
        provider=SMOKE_PROVIDER,
        model=SMOKE_MODEL,
        enable_tui=False,
    )

    await session._load_config()
    assert session._llmcore is not None, (
        "LLMCore failed to initialise for a configured remote provider "
        f"({SMOKE_PROVIDER}/{SMOKE_MODEL})"
    )
    await session._init_plugins_and_dispatcher()

    # Runtime toggle: default is lite, switch to the full Darwin engine.
    assert session.active_engine == "lite"
    changed, message = session.set_engine("darwin")
    assert changed, f"failed to switch to darwin engine: {message}"
    assert session.active_engine == "darwin"
    assert session.darwin_available is True

    try:
        # In darwin mode every turn is forced through the cognitive cycle, so a
        # non-None result is a real answer produced by the Darwin path.
        reply = await session._maybe_run_darwin_turn(SMOKE_PROMPT)
        _assert_real_answer(reply, context="REPL darwin engine")

        # Back to lite: the Darwin path must be skipped entirely.
        session.set_engine("lite")
        assert session.active_engine == "lite"
        assert await session._maybe_run_darwin_turn(SMOKE_PROMPT) is None
    finally:
        registry = session._plugin_registry
        if registry is not None:
            try:
                await registry.notify_session_end(session.session_id)
                await registry.shutdown()
            except Exception:  # teardown must never fail the test
                pass
        llmcore = session._llmcore
        if llmcore is not None:
            try:
                await llmcore.close()
            except Exception:  # teardown must never fail the test
                pass
