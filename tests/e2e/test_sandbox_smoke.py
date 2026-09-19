# tests/e2e/test_sandbox_smoke.py
"""
Docker sandbox end-to-end smoke test (plan Q-5, §5.4).

Drives one *real* sandboxed tool call through wairu's ``LLMCoreSandboxPlugin``:
enable the bridge, bring up an actual Docker sandbox via llmcore, run
``sandbox_shell("echo ...")``, and assert the echoed output comes back.

This is the only test that touches a live container backend, so it is
**guarded and marked**:

* marked ``sandbox_e2e`` (registered in ``pyproject.toml``) — the CI/nightly
  job selects it with ``-m sandbox_e2e``;
* **module-level skip** unless the Docker daemon is reachable *and* the sandbox
  image is already present locally. The normal ``pytest tests/`` suite is
  therefore untouched on hosts without Docker (it skips politely), and never
  pulls an image itself — the nightly workflow pulls it up front.

Override the image with ``WAIRU_SANDBOX_E2E_IMAGE`` (defaults to
``python:3.11-slim``, which matches llmcore's docker image whitelist and the
bridge's own default).
"""

from __future__ import annotations

import os

import pytest

#: Image the sandbox bridge is asked to use. Kept in sync with the bridge's
#: default (and llmcore's ``python:3.*-slim`` whitelist) so the guard below
#: checks for exactly the image the run will need.
SANDBOX_IMAGE = os.environ.get("WAIRU_SANDBOX_E2E_IMAGE", "python:3.11-slim")


def _docker_daemon_reachable() -> bool:
    """True only if the docker SDK is importable and the daemon answers."""
    try:
        import docker
    except Exception:
        return False
    try:
        docker.from_env().ping()
        return True
    except Exception:
        return False


def _image_present_locally(image: str) -> bool:
    """True only if ``image`` is already pulled — the test never pulls."""
    try:
        import docker

        docker.from_env().images.get(image)
        return True
    except Exception:
        return False


def _skip_reason() -> str | None:
    if not _docker_daemon_reachable():
        return "Docker daemon not reachable (docker SDK missing or daemon down)"
    if not _image_present_locally(SANDBOX_IMAGE):
        return f"sandbox image {SANDBOX_IMAGE!r} not present locally (nightly pulls it first)"
    return None


_SKIP_REASON = _skip_reason()

pytestmark = [
    pytest.mark.sandbox_e2e,
    pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or ""),
]


@pytest.mark.asyncio
async def test_sandbox_shell_echo_end_to_end() -> None:
    """Enable the bridge and run one echo inside a real Docker sandbox."""
    from wairu.plugins.builtin.sandbox import LLMCoreSandboxPlugin

    # Exactly what `[wairu.plugins.llmcore_sandbox] enabled = true` maps to.
    plugin = LLMCoreSandboxPlugin(
        {"enabled": True, "mode": "docker", "image": SANDBOX_IMAGE, "timeout": 60}
    )
    await plugin.initialize()
    try:
        assert plugin._active is True, "sandbox backend failed to activate against Docker"

        tool_names = {t.name for t in plugin.get_tools()}
        assert tool_names == {"sandbox_shell", "sandbox_python"}

        sentinel = "wairu-sandbox-smoke-ok"
        result = await plugin.sandbox_shell(f"echo {sentinel}")

        assert result.get("success") is True, f"sandbox_shell failed: {result!r}"
        assert sentinel in result.get("output", ""), f"echo output missing sentinel: {result!r}"
    finally:
        await plugin.shutdown()
