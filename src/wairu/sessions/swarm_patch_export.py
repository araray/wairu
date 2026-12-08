"""Export only the confirmed file images from a recorded writer result."""

import os
import stat
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from wairu.plugins.patch_files import MAX_BYTES
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.swarm_diff import _edit_snapshot
from wairu.sessions.swarm_worktrees import member_worktrees
from wairu.sessions.worktrees import Worktrees, _check_owned_paths, _git, _tree_entries


def _confirmed_images(edits, checkout):
    chains = defaultdict(list)
    for entry, _ in edits:
        if entry["effect_sequence"] is None:
            continue
        files = entry["files"]
        if not files or any(row["state"] not in {"post-image confirmed", "pre-image observed", "unchanged"} for row in files):
            raise ValueError("The worker has an edit without a confirmed file outcome")
        for row in files:
            if row["state"] != "post-image confirmed":
                continue
            path = Path(row["path"])
            if path == checkout or not path.is_relative_to(checkout) or ".." in path.parts:
                raise ValueError("The recorded edit is outside its managed checkout")
            relative = path.relative_to(checkout)
            if any(part.casefold() == ".git" for part in relative.parts):
                raise ValueError("A file edit must stay outside Git metadata")
            chains[relative.as_posix()].append(row)
    return chains


def _read_base(repo, entry, remaining):
    if entry is None:
        return None, None
    mode, oid = entry
    if mode not in {"100644", "100755"}:
        raise ValueError("Only regular file edits can be exported")
    size = int(_git(repo, "cat-file", "-s", oid).stdout)
    if size > remaining:
        raise ValueError("The recorded patch exceeds the export byte limit")
    data = _git(repo, "cat-file", "blob", oid).stdout
    if len(data) != size:
        raise ValueError("The Git base returned an inconsistent file length")
    return data, (0o755 if mode == "100755" else 0o644)


def _read_after(path, expected, mode, remaining):
    try:
        with open_canonical_file(path) as source:
            info = os.fstat(source.fileno())
            if (not stat.S_ISREG(info.st_mode)
                    or (0o755 if info.st_mode & stat.S_IXUSR else 0o644) != mode):
                raise ValueError(f"The live file mode differs from its recorded edit: {path.name!r}")
            data = source.read(remaining + 1)
        if len(data) > remaining:
            raise ValueError("The recorded patch exceeds the export byte limit")
        if byte_revision(data) == expected:
            return data
    except FileNotFoundError:
        if expected == "absent" and not path.is_symlink():
            return None
    raise ValueError(f"The live file differs from its recorded post-image: {path.name!r}")


def _stage(root, name, data, mode):
    if data is None:
        return
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    target.chmod(mode)


def read_swarm_patch(journal, workspace, batch, member, *, generation=None, receipt=None, max_bytes=MAX_BYTES):
    """Build a portable Git patch after checking each file's base and installed byte receipts."""
    scope, edits, opening = _edit_snapshot(journal, workspace, batch, member, generation, receipt)
    binding = member_worktrees(opening)[member - 1]
    checkout = Path(scope["checkout"])
    repo = Path(workspace)
    Worktrees(journal, repo).check_worker_checkout(binding)
    chains = _confirmed_images(edits, checkout)
    if not chains:
        raise ValueError("This worker result contains no confirmed file changes")
    _check_owned_paths(binding["owned_paths"], chains)
    parent = binding.get("checkpoint", {}).get("head", binding["base"])
    entries = _tree_entries(repo, parent, paths=tuple(chains))
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("Choose a positive patch byte limit")
    remaining = max_bytes
    with TemporaryDirectory(prefix="wairu-swarm-patch-") as temp:
        scratch = Path(temp)
        before_root, after_root = scratch / "before", scratch / "after"
        before_root.mkdir()
        after_root.mkdir()
        for name, chain in sorted(chains.items()):
            before, mode = _read_base(repo, entries.get(name), remaining)
            remaining -= len(before or b"")
            revision = "absent" if before is None else byte_revision(before)
            after_mode = mode
            for image in chain:
                if image["before"] != revision:
                    raise ValueError(f"The recorded edits do not form a chain from the Git base: {name!r}")
                revision = image["after"]
                recorded_mode = image.get("post_mode", image.get("mode"))
                if revision == "absent":
                    after_mode = None
                elif type(recorded_mode) is int:
                    after_mode = 0o755 if recorded_mode & stat.S_IXUSR else 0o644
                else:
                    after_mode = after_mode or 0o644
            after = _read_after(checkout / name, revision, after_mode, remaining)
            remaining -= len(after or b"")
            _stage(before_root, name, before, mode)
            _stage(after_root, name, after, after_mode)
        result = _git(
            scratch, "--no-pager", "diff", "--no-index", "--binary", "--no-renames",
            "--no-ext-diff", "--no-textconv", "--no-color", "--no-prefix", "--", "before", "after",
            allowed=(0, 1), isolated_config=True,
        )
        if not result.stdout:
            raise ValueError("The confirmed changes match the admitted Git base")
        return result.stdout
