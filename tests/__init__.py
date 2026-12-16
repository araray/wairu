# tests/__init__.py
"""Wairu test suite."""

from pathlib import Path


def python_test_entry(source: str) -> str:
    """Make the fixture package importable in a child with its own cwd."""
    root = Path(__file__).resolve().parent.parent
    return f"import sys\nsys.path.insert(0, {str(root)!r})\n{source}"
