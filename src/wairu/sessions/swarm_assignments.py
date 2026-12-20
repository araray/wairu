"""Read the immutable assignment recorded at swarm admission."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from wairu.sessions.coordination_roles import recorded_role_selector
from wairu.sessions.journal import default_journal

_PAGE_CHARS = 3200


@dataclass(frozen=True)
class RecordedSwarmDraft:
    batch: str
    prompts: tuple[str, ...]
    routes: tuple[str | None, ...]
    roles: tuple[str | None, ...]
    destinations: tuple[dict[str, str], ...]


def read_recorded_swarm_draft(journal, workspace, batch) -> RecordedSwarmDraft:
    """Read fresh assignment presets from a settled independent swarm in this workspace."""
    from wairu.plugins.swarm import expand_swarm_prompts
    from wairu.sessions.swarm_roles import manifest_roles
    from wairu.sessions.swarm_routes import manifest_routes

    try:
        batch = UUID(batch).hex
    except ValueError:
        raise ValueError("Use a complete swarm batch ID.") from None
    with journal.transaction() as db:
        row = db.execute("""
            SELECT opening.body FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='batch.opened'
            WHERE s.id=? AND s.workspace=? AND s.category='swarm' AND 'batch.closed'=(
                SELECT kind FROM events WHERE stream=s.id AND kind IN ('batch.closed','batch.resumed','batch.opened')
                ORDER BY seq DESC LIMIT 1
            )
        """, (batch, workspace)).fetchone()
    if row is None:
        raise ValueError("Choose a settled swarm in this workspace.")
    data = json.loads(row["body"])
    if any(data.get(key) for key in ("continuations", "fork", "model_comparison", "wake_request", "member_worktrees")):
        raise ValueError("Choose an independent read-only swarm with distinct fresh assignments.")
    prompts = tuple(expand_swarm_prompts(data.get("description"), data.get("prompt_template"), data.get("items"), minimum=1))
    if any(not (char.isprintable() or char in "\n\t") for prompt in prompts for char in prompt):
        raise ValueError("This swarm contains assignment text that the terminal draft cannot represent.")
    routes = manifest_routes(data) or [None] * len(prompts)
    packets = manifest_roles(data) or [None] * len(prompts)
    return RecordedSwarmDraft(
        batch, prompts, tuple(route.grant if route else None for route in routes),
        tuple(recorded_role_selector(packet) if packet else None for packet in packets),
        tuple(route.destination_bindings() if route else {} for route in routes),
    )


def _split_pages(text):
    pages = []
    start = 0
    while start < len(text):
        end = start + _PAGE_CHARS
        if end < len(text):
            newline = text.rfind("\n", start + _PAGE_CHARS // 2, end)
            if newline >= 0:
                end = newline + 1
        pages.append(text[start:end])
        start = end
    return tuple(pages) or ("",)


def display_assignment_text(text):
    return "".join(char if char.isprintable() or char in "\n\t" else ascii(char)[1:-1] for char in text)


def recorded_worker_prompt(opened, item, ordinal):
    """Use the same admitted prompt when inspecting or resuming a worker."""
    from wairu.sessions.swarm_required_paths import assigned_required_paths

    if opened.get("continuations"):
        prompts = opened.get("member_prompts")
        if not isinstance(prompts, list) or len(prompts) < ordinal or not isinstance(prompts[ordinal - 1], str):
            raise ValueError("The swarm admission has no saved prompt for this worker.")
        return prompts[ordinal - 1]
    template = opened.get("prompt_template")
    prompt = item
    if template is not None:
        from wairu.plugins.swarm import ITEM

        if not isinstance(template, str) or ITEM not in template:
            raise ValueError("The swarm admission has an invalid worker template.")
        goal = (opened.get("parent_effect") or {}).get("goal")
        prompt = template.replace(ITEM, item, 1 if goal else -1)
    if paths := assigned_required_paths(opened, ordinal):
        from wairu.sessions.required_edits import edit_requirement

        prompt += "\n\n" + edit_requirement(paths)
    elif str(ordinal) in opened.get("required_edit_baselines", {}):
        from wairu.sessions.swarm_worktrees import LEGACY_FRESH_EDIT_GUIDANCE

        prompt += opened.get("required_edit_guidance", LEGACY_FRESH_EDIT_GUIDANCE)
    if excerpts := opened.get("opening_sources", {}).get(str(ordinal)):
        from wairu.sessions.swarm_opening_sources import opening_source_prompt

        prompt += opening_source_prompt(excerpts)
    return prompt


@dataclass(frozen=True)
class WorkerAssignment:
    batch: str
    ordinal: int
    digest: str
    pages: tuple[str, ...]
    opening_sources: tuple[dict, ...] = ()

    def record(self, page):
        if not 1 <= page <= len(self.pages):
            raise ValueError(f"Use an assignment page from 1 through {len(self.pages)}.")
        return {
            "schema": "wairu.swarm.assignment.page.v1", "batch_id": self.batch, "member": self.ordinal,
            "admission": 1, "sha256": self.digest, "page": page, "page_count": len(self.pages),
            "text": self.pages[page - 1],
            **({"opening_sources": list(self.opening_sources)} if self.opening_sources else {}),
        }

    def display(self, page):
        return display_assignment_text(self.record(page)["text"])

    def coordinates(self, page):
        return (f"batch {self.batch} · member {self.ordinal} · admission #1\n"
                f"SHA-256 {self.digest} · page {page}/{len(self.pages)}")

    def quote(self, page):
        return "\n".join([f"Saved swarm assignment · {self.coordinates(page)}",
                          *(f"> {line}" for line in self.display(page).split("\n"))])

    def report(self, page, *, prefix="/swarm"):
        text = f"Recorded swarm assignment · {self.coordinates(page)}\n\n{self.display(page)}"
        if page < len(self.pages):
            text += (f"\nNext page · {prefix} assignment {self.batch} {self.ordinal} "
                     f"--sha256 {self.digest} --page {page + 1}")
        return text


def read_worker_assignment(journal, workspace, batch, ordinal, *, digest=None):
    try:
        batch = UUID(batch).hex
    except ValueError:
        raise ValueError("Use a complete swarm batch ID.") from None
    events = journal.events(workspace, "swarm", batch, limit=1)
    if not events or events[0]["seq"] != 1 or events[0]["kind"] != "batch.opened":
        raise ValueError("This swarm has no saved admission.")
    opened = events[0]["body"]
    items = opened.get("items")
    if not isinstance(items, list) or not 1 <= ordinal <= len(items) or not isinstance(items[ordinal - 1], str):
        raise ValueError("Unknown swarm member.")
    item = items[ordinal - 1]
    text = recorded_worker_prompt(opened, item, ordinal)
    observed = sha256(text.encode("utf-8")).hexdigest()
    if digest is not None and observed != digest:
        # Older readers pinned the item on its own. Keep those explicit links
        # usable while new inspections open the expanded assignment.
        if sha256(item.encode("utf-8")).hexdigest() != digest:
            raise ValueError("The recorded assignment does not match that SHA-256.")
        return WorkerAssignment(batch, ordinal, digest, _split_pages(item))
    opening_sources = tuple(
        {key: entry[key] for key in ("path", "commit", "blob", "first", "last", "expected_revision", "symbol") if key in entry}
        for entry in opened.get("opening_sources", {}).get(str(ordinal), ())
    )
    return WorkerAssignment(batch, ordinal, observed, _split_pages(text), opening_sources)


def workspace_worker_assignment(arguments):
    fields = arguments.split()
    options = dict(zip(fields[2::2], fields[3::2], strict=False))
    if len(fields) < 2 or len(options) * 2 != len(fields) - 2 or options.keys() - {"--page", "--sha256"}:
        raise ValueError("Use /swarm assignment BATCH MEMBER [--page N] [--sha256 DIGEST].")
    try:
        ordinal, page = int(fields[1]), int(options.get("--page", 1))
    except ValueError:
        raise ValueError("Use positive member and page numbers.") from None
    assignment = read_worker_assignment(default_journal(), str(Path.cwd().resolve()), fields[0], ordinal,
                                        digest=options.get("--sha256"))
    return assignment, page
