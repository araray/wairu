# src/wairu/sessions/undo.py
"""
Undo snapshots for mutating file tools (F3).

When an approved mutating file tool (``patch_file`` / ``edit_file`` /
``write_file``) executes, the dispatcher records the target file's
pre-image under ``.wairu/undo/<n>-<tool>/`` in the working directory —
``<n>`` is a monotonically increasing counter (no timestamps).  Each
snapshot directory holds:

* ``meta.json`` — ``{"tool", "path", "existed"}`` (``existed`` is ``False``
  when the tool created the file, so undo deletes it).
* ``pre_image`` — the file's bytes before the mutation (only when it
  existed).

The store is bounded: only the most recent :data:`DEFAULT_KEEP` snapshots
are kept.  ``/undo`` in the REPL reverts the most recent mutation by
restoring the pre-image (or deleting a created file) and consumes the
snapshot.

Everything here is best-effort by design: snapshot failures are logged and
never block tool execution, and the snapshot directory should be
gitignored (``wairu init`` notes this in the generated WAIRU.md).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: Number of undo snapshots retained (oldest pruned first).
DEFAULT_KEEP = 20

#: Snapshot directory name pattern: ``<counter>-<tool>``.
_SNAPSHOT_DIR_RE = re.compile(r"^(\d+)-")

#: Pre-images larger than this are not snapshotted (undo unavailable for
#: that mutation rather than filling the project with huge copies).
_MAX_SNAPSHOT_BYTES = 20_000_000


@dataclass(frozen=True)
class UndoResult:
    """Outcome of one :meth:`UndoManager.undo_last` call.

    Attributes:
        ok: Whether a mutation was reverted.
        message: Human-readable description of what happened.
        tool: Tool that made the reverted mutation (``""`` when ``ok`` is
            ``False``).
        path: Target file that was restored/deleted (``""`` when ``ok`` is
            ``False``).
        action: ``"restored"`` (pre-image written back) or ``"deleted"``
            (created file removed); ``""`` when nothing was reverted.
    """

    ok: bool
    message: str
    tool: str = ""
    path: str = ""
    action: str = ""


class UndoManager:
    """Bounded pre-image snapshot store under ``<workdir>/.wairu/undo``.

    Args:
        workdir: Directory whose ``.wairu/undo`` subtree holds snapshots
            (defaults to the current working directory).
        keep: Number of snapshots retained; older ones are pruned.
    """

    def __init__(self, workdir: Optional[Path] = None, *, keep: int = DEFAULT_KEEP) -> None:
        base = Path(workdir) if workdir is not None else Path.cwd()
        self._root = base / ".wairu" / "undo"
        self._keep = max(1, keep)

    @property
    def root(self) -> Path:
        """The snapshot store directory (``<workdir>/.wairu/undo``)."""
        return self._root

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, tool_name: str, target_path: str) -> Optional[Path]:
        """Snapshot ``target_path``'s pre-image before a mutation.

        Args:
            tool_name: Name of the mutating tool (used in the directory name).
            target_path: Absolute path of the file about to be mutated.

        Returns:
            The created snapshot directory, or ``None`` when snapshotting
            was skipped/failed (never raises).
        """
        try:
            return self._record(tool_name, Path(target_path))
        except Exception as e:
            logger.warning("Undo snapshot failed for %s(%s): %s", tool_name, target_path, e)
            return None

    def _record(self, tool_name: str, target: Path) -> Optional[Path]:
        existed = target.is_file()
        if not existed and target.exists():
            logger.debug("Undo snapshot skipped: %s is not a regular file", target)
            return None
        if existed and target.stat().st_size > _MAX_SNAPSHOT_BYTES:
            logger.debug("Undo snapshot skipped: %s larger than 20 MB", target)
            return None

        self._root.mkdir(parents=True, exist_ok=True)
        counter = self._next_counter()
        safe_tool = re.sub(r"[^A-Za-z0-9_.-]", "_", tool_name) or "tool"
        snapshot = self._root / f"{counter}-{safe_tool}"
        snapshot.mkdir()

        if existed:
            shutil.copy2(target, snapshot / "pre_image")
        (snapshot / "meta.json").write_text(
            json.dumps({"tool": tool_name, "path": str(target), "existed": existed}),
            encoding="utf-8",
        )
        self._prune()
        return snapshot

    def discard(self, snapshot: Optional[Path]) -> None:
        """Drop a snapshot (e.g. because the mutation failed); never raises."""
        if snapshot is None:
            return
        try:
            shutil.rmtree(snapshot, ignore_errors=True)
        except Exception as e:
            logger.debug("Undo snapshot discard failed for %s: %s", snapshot, e)

    # ------------------------------------------------------------------
    # Reverting
    # ------------------------------------------------------------------

    def undo_last(self) -> UndoResult:
        """Revert the most recent recorded mutation and consume its snapshot.

        Returns:
            An :class:`UndoResult` describing what was reverted (or why
            nothing was).  Never raises.
        """
        snapshot = self._latest_snapshot()
        if snapshot is None:
            return UndoResult(ok=False, message="Nothing to undo — no recorded file mutations.")

        try:
            meta = json.loads((snapshot / "meta.json").read_text(encoding="utf-8"))
            tool = str(meta.get("tool", "unknown"))
            target = Path(str(meta.get("path", "")))
            existed = bool(meta.get("existed", False))
            if not str(target):
                raise ValueError("snapshot meta has no target path")

            if existed:
                pre_image = snapshot / "pre_image"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pre_image, target)
                size = target.stat().st_size
                result = UndoResult(
                    ok=True,
                    message=(
                        f"Reverted {tool} on {target} — restored pre-image ({size} bytes)."
                    ),
                    tool=tool,
                    path=str(target),
                    action="restored",
                )
            else:
                if target.exists():
                    target.unlink()
                    message = f"Reverted {tool} on {target} — deleted created file."
                else:
                    message = f"Reverted {tool} on {target} — created file already gone."
                result = UndoResult(
                    ok=True,
                    message=message,
                    tool=tool,
                    path=str(target),
                    action="deleted",
                )
        except Exception as e:
            logger.warning("Undo failed for snapshot %s: %s", snapshot, e)
            return UndoResult(ok=False, message=f"Undo failed: {e}")

        self.discard(snapshot)
        return result

    def list_snapshots(self) -> list[Path]:
        """Snapshot directories, oldest first (empty when none/no store)."""
        if not self._root.is_dir():
            return []
        entries: list[tuple[int, Path]] = []
        for entry in self._root.iterdir():
            match = _SNAPSHOT_DIR_RE.match(entry.name)
            if match and entry.is_dir():
                entries.append((int(match.group(1)), entry))
        return [path for _n, path in sorted(entries)]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _next_counter(self) -> int:
        snapshots = self.list_snapshots()
        if not snapshots:
            return 1
        last = snapshots[-1]
        match = _SNAPSHOT_DIR_RE.match(last.name)
        return (int(match.group(1)) if match else 0) + 1

    def _latest_snapshot(self) -> Optional[Path]:
        snapshots = self.list_snapshots()
        return snapshots[-1] if snapshots else None

    def _prune(self) -> None:
        snapshots = self.list_snapshots()
        for stale in snapshots[: -self._keep]:
            shutil.rmtree(stale, ignore_errors=True)


__all__ = ["DEFAULT_KEEP", "UndoManager", "UndoResult"]
