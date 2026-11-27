"""Read the immutable assignment recorded at swarm admission."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import default_journal

_PAGE_CHARS = 3200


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


@dataclass(frozen=True)
class WorkerAssignment:
    batch: str
    ordinal: int
    digest: str
    pages: tuple[str, ...]

    def record(self, page):
        if not 1 <= page <= len(self.pages):
            raise ValueError(f"Use an assignment page from 1 through {len(self.pages)}.")
        return {
            "schema": "wairu.swarm.assignment.page.v1", "batch_id": self.batch, "member": self.ordinal,
            "admission": 1, "sha256": self.digest, "page": page, "page_count": len(self.pages),
            "text": self.pages[page - 1],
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
    items = events[0]["body"].get("items")
    if not isinstance(items, list) or not 1 <= ordinal <= len(items) or not isinstance(items[ordinal - 1], str):
        raise ValueError("Unknown swarm member.")
    text = items[ordinal - 1]
    observed = sha256(text.encode("utf-8")).hexdigest()
    if digest is not None and observed != digest:
        raise ValueError("The recorded assignment does not match that SHA-256.")
    return WorkerAssignment(batch, ordinal, observed, _split_pages(text))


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
