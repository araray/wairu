# tests/integration/conftest.py
"""
Ensure llmcore submodule paths are resolvable by ``unittest.mock.patch()``.

``patch("llmcore.autonomous.goals.GoalManager")`` requires every segment
of the dotted path to be importable (present in ``sys.modules`` and
accessible via ``getattr``).  In test environments where the full llmcore
package is not installed with all optional dependencies, we register
lightweight module stubs so that ``patch()`` can resolve targets without
triggering import side-effects.

These stubs contain ``MagicMock`` placeholders for every class that tests
patch.  The ``patch()`` calls themselves then **replace** these placeholders
with test-specific mocks, so the stubs never actually execute.

Scope: ``session`` — registered once, cleared after all tests complete.
"""

from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest


def _ensure_module(dotted_path: str) -> types.ModuleType:
    """Create and register a stub module, wiring parent→child attrs."""
    if dotted_path in sys.modules and isinstance(sys.modules[dotted_path], types.ModuleType):
        return sys.modules[dotted_path]

    try:
        return importlib.import_module(dotted_path)
    except ImportError:
        pass

    mod = types.ModuleType(dotted_path)
    mod.__package__ = dotted_path
    mod.__path__ = []  # make it a package
    sys.modules[dotted_path] = mod

    # Wire as attribute on parent so getattr chains work
    parts = dotted_path.rsplit(".", 1)
    if len(parts) == 2:
        parent = _ensure_module(parts[0])
        setattr(parent, parts[1], mod)

    return mod


# --- Module paths that test_autonomous_infrastructure.py patches ----------
_STUB_MODULES = [
    "llmcore.autonomous",
    "llmcore.autonomous.goals",
    "llmcore.autonomous.resource",
    "llmcore.autonomous.escalation",
    "llmcore.context",
    "llmcore.context.synthesis",
    "llmcore.context.sources",
    "llmcore.context.sources.recent",
    "llmcore.context.sources.goals",
]

# --- Patchable class names within those modules ---
_STUB_CLASSES: dict[str, list[str]] = {
    "llmcore.autonomous.goals": ["GoalManager", "GoalStore"],
    "llmcore.autonomous.resource": ["ResourceMonitor", "ResourceConstraints"],
    "llmcore.autonomous.escalation": ["EscalationManager", "EscalationLevel", "EscalationReason"],
    "llmcore.context.synthesis": ["ContextSynthesizer"],
    "llmcore.context.sources.recent": ["RecentContextSource"],
    "llmcore.context.sources.goals": ["GoalContextSource"],
}


@pytest.fixture(autouse=True, scope="session")
def _register_llmcore_stubs():
    """Register stub modules so patch() targets resolve."""
    originals: dict[str, types.ModuleType | None] = {}

    for path in _STUB_MODULES:
        originals[path] = sys.modules.get(path)
        _ensure_module(path)

    # Attach placeholder classes
    for mod_path, cls_names in _STUB_CLASSES.items():
        mod = sys.modules[mod_path]
        for cls_name in cls_names:
            if not hasattr(mod, cls_name):
                setattr(mod, cls_name, MagicMock(name=f"{mod_path}.{cls_name}"))

    yield

    # Restore original state
    for path in reversed(_STUB_MODULES):
        if originals[path] is None:
            sys.modules.pop(path, None)
        else:
            sys.modules[path] = originals[path]
