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

Legacy single-file snapshots are best-effort and their directory should be
gitignored. Recorded patches and supported native single-file writes retain
their original and proposed images in the private journal before publication.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from wairu.plugins.text_edits import file_revision
from wairu.sessions.journal import CoordinatorBusy, SessionJournal
from wairu.sessions.mutation_preview import workspace_patch_diff
from wairu.sessions.patch_undo import PatchUndo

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
        diff: Saved reverse diff for a stopped group undo, when available.
    """

    ok: bool
    message: str
    tool: str = ""
    path: str = ""
    action: str = ""
    diff: str = ""


class UndoManager:
    """Bounded pre-image snapshot store under ``<workdir>/.wairu/undo``.

    Args:
        workdir: Directory whose ``.wairu/undo`` subtree holds snapshots
            (defaults to the current working directory).
        keep: Number of snapshots retained; older ones are pruned.
    """

    def __init__(
        self, workdir: Optional[Path] = None, *, keep: int = DEFAULT_KEEP, journal: SessionJournal | None = None,
    ) -> None:
        base = Path(workdir) if workdir is not None else Path.cwd()
        self._root = base / ".wairu" / "undo"
        self._keep = max(1, keep)
        self.workspace = base.resolve()
        self._patches = PatchUndo(journal, self.workspace) if journal else None

    @property
    def root(self) -> Path:
        """The snapshot store directory (``<workdir>/.wairu/undo``)."""
        return self._root

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, tool_name: str, target_path: str, *, expected_post: str | None = None,
               publication_token: str | None = None) -> Optional[Path]:
        """Snapshot ``target_path``'s pre-image before a mutation.

        Args:
            tool_name: Name of the mutating tool (used in the directory name).
            target_path: Absolute path of the file about to be mutated.

        Returns:
            The created snapshot directory, or ``None`` when snapshotting
            was skipped/failed (never raises).
        """
        try:
            return self._record(tool_name, Path(target_path), expected_post, publication_token)
        except Exception as e:
            logger.warning("Undo snapshot failed for %s(%s): %s", tool_name, target_path, e)
            return None

    def _record(self, tool_name: str, target: Path, expected_post: str | None, publication_token: str | None) -> Optional[Path]:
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
            json.dumps({"tool": tool_name, "path": str(target), "existed": existed,
                        **({"publication": publication_token} if publication_token is not None else {}),
                        **({"expected_post": expected_post} if expected_post is not None else {})}),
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

    def discard_if_unchanged(self, snapshot: Optional[Path]) -> bool:
        """Drop ``snapshot`` only when its target is verifiably unchanged.

        For a tool that REPORTED failure: usually nothing was written and
        keeping the snapshot would make ``/undo`` a no-op that eats a real
        snapshot — but a handler can fail AFTER partially mutating the
        target (e.g. ``write_text`` truncates the file, then raises on a
        full disk), in which case this snapshot holds the only pre-image.
        The snapshot is discarded only when the target's bytes match the
        recorded pre-image (or, for a creation, the file still does not
        exist); on any difference — or any comparison failure — it is
        conservatively kept so ``/undo`` can restore the pre-image.

        Returns:
            ``True`` when the snapshot was discarded (target unchanged).
            Never raises.
        """
        if snapshot is None:
            return False
        try:
            meta = json.loads((snapshot / "meta.json").read_text(encoding="utf-8"))
            target = Path(str(meta.get("path", "")))
            if not str(meta.get("path", "")):
                raise ValueError("snapshot meta has no target path")
            if bool(meta.get("existed", False)):
                # Pre-images are capped at _MAX_SNAPSHOT_BYTES, so a full
                # byte comparison is bounded.
                unchanged = (snapshot / "pre_image").read_bytes() == target.read_bytes()
            else:
                unchanged = not target.exists()
        except Exception as e:
            logger.debug(
                "Undo snapshot comparison failed for %s — keeping it: %s", snapshot, e
            )
            return False
        if not unchanged:
            logger.info(
                "Tool reported failure but its target differs from the pre-image — "
                "keeping undo snapshot %s",
                snapshot.name,
            )
            return False
        self.discard(snapshot)
        return True

    # ------------------------------------------------------------------
    # Reverting
    # ------------------------------------------------------------------

    def undo_last(self, *, resolve_patch=None, resolve_single=None) -> UndoResult:
        """Revert the most recent recorded mutation and consume its snapshot.

        Returns:
            An :class:`UndoResult` describing what was reverted (or why
            nothing was).  Never raises.
        """
        try:
            snapshot = self._latest_snapshot()
            if self._patches and (group := self._patches.latest()):
                if snapshot is None or group[1] >= snapshot.stat().st_mtime_ns:
                    tool = self._patches.writer_tool(group[0])
                    resolve = resolve_patch if tool is None else resolve_single(tool) if resolve_single else None
                    return self._undo_patch(group, resolve, tool=tool)
        except (OSError, ValueError, sqlite3.Error) as exc:
            return UndoResult(ok=False, message=f"Undo history is unavailable: {exc}")
        if snapshot is None:
            return UndoResult(ok=False, message="Nothing to undo — no recorded file mutations.")

        try:
            meta = json.loads((snapshot / "meta.json").read_text(encoding="utf-8"))
            tool = str(meta.get("tool", "unknown"))
            target = Path(str(meta.get("path", "")))
            existed = bool(meta.get("existed", False))
            if not str(target):
                raise ValueError("snapshot meta has no target path")

            if token := meta.get("publication"):
                from wairu.sessions.turn_undo import verify_snapshot_publication

                journal = self._patches.journal if self._patches else None
                before = file_revision(snapshot / "pre_image") if existed else "absent"
                verify_snapshot_publication(journal, self.workspace, token, target, before, meta.get("expected_post"))
            if "expected_post" in meta and (
                target.resolve() != target or file_revision(target) != meta["expected_post"]
            ):
                return UndoResult(ok=False, tool=tool, path=str(target),
                                  message="Undo conflict: the target changed after the proposed edit. "
                                          "The file and recovery snapshot were preserved.")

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

    def undo_patch_at(self, turn_id, *, resolve_tool, operation=None, expected=None, all_edits=False):
        from wairu.sessions.turn_undo import undo_recorded_patch

        if self._patches is None:
            raise ValueError("The current session does not allow local patch undo")
        if all_edits:
            from wairu.sessions.settled_turn_undo import undo_settled_turn

            return undo_settled_turn(self._patches.journal, self.workspace, turn_id,
                                     resolve_tool=resolve_tool, expected=expected)
        return undo_recorded_patch(
            self._patches.journal, self.workspace, turn_id, resolve_tool=resolve_tool,
            operation=operation, expected=expected,
        )

    def _undo_patch(self, group, resolve, *, tool=None) -> UndoResult:
        from wairu.sessions.turn_undo import recorded_patch_inverse

        if resolve is None:
            return UndoResult(ok=False, message="The current session does not allow local patch undo.")
        try:
            with self._patches.claim():
                if self._patches.latest() != group:
                    return UndoResult(ok=False, message="Undo history changed. Use /undo again to inspect the latest patch.")
                inverse = recorded_patch_inverse(self._patches, self.workspace, group[0], resolve, grouped=tool is None)
                plan, payload = self._patches.reverse(group[0], resolve, plan=inverse)
        except CoordinatorBusy:
            return UndoResult(ok=False, message="A patch operation is still running in this workspace.")
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            return UndoResult(ok=False, message=f"Patch undo failed: {exc}")
        if payload["status"] == "applied":
            if tool:
                action = "deleted" if plan[0].after is None else "restored"
                return UndoResult(ok=True, tool=tool, path=str(plan[0].path), action=action,
                                  message=f"Reverted {tool} on {plan[0].path}.")
            paths = sum(edit.before != edit.after or edit.mode != edit.post_mode for edit in plan)
            files = "file" if paths == 1 else "files"
            return UndoResult(ok=True, tool="patch_files", action="restored", message=f"Reverted patch across {paths} {files}.")

        labels = {"before": "still patched", "after": "restored or untouched", "diverged": "changed since patch"}
        observed = [f"  {labels[row['state']]}: {row['path']}" for row in payload["files"]]
        return UndoResult(
            ok=False, tool=tool or "patch_files",
            message=f"Patch undo stopped. {payload['error']}\n" + "\n".join(observed) +
                    "\nSaved reverse diff for review:",
            diff=workspace_patch_diff(plan, self.workspace),
        )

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
