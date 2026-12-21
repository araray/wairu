"""The shared vocabulary for NEXT workspace views. No AVUI or session dependency."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from . import artwork


@dataclass(frozen=True)
class View:
    label: str
    dock: Literal["top", "left", "right"]
    period_ms: int
    tick_ms: int
    text: str
    background: str
    accent: str
    secondary: str
    error: str
    inset: str
    alternate: str
    illustration: Callable[[float], artwork.Pixel] | None = None
    banner_rows: int = 0
    sky: str | None = None
    caption: str = ""

    def __post_init__(self):
        if self.period_ms <= 0 or self.tick_ms <= 0 or self.period_ms % self.tick_ms:
            raise ValueError("Choose a positive cycle with a whole number of ticks")
        if self.dock == "top" and (self.illustration is None or not 1 <= self.banner_rows <= 12):
            raise ValueError("A banner needs an illustration and 1 to 12 native rows")


VIEWS = {
    "minuano": View(
        "Minuano  ·  Wind over the hills",
        "top",
        14000,
        200,
        "FFEEDC",
        "1C101F",
        "FFAC68",
        "CFABBF",
        "FF938D",
        "351B31",
        "99E4F9",
        illustration=artwork.minuano,
        banner_rows=9,
        sky="300822",
    ),
    "farol": View(
        "Farol  ·  The reading light",
        "left",
        7200,
        100,
        "191D34",
        "FFF5DC",
        "203AC0",
        "65574D",
        "AC2612",
        "F4E5C6",
        "9B291B",
        illustration=artwork.farol,
        caption="FAROL    /    PORTO ALEGRE",
    ),
    "revoada": View(
        "Revoada  ·  A field guide",
        "right",
        9000,
        300,
        "ECF2FF",
        "090E20",
        "EAFF70",
        "AFBFDA",
        "FF8B91",
        "141D39",
        "67FADB",
    ),
    "cais": View(
        "Cais  ·  Sunset on the Guaíba",
        "top",
        22000,
        400,
        "F9F1FF",
        "0D0927",
        "76F9FE",
        "BEB6DB",
        "FF84B9",
        "20183F",
        "FFD76A",
        illustration=artwork.cais,
        banner_rows=11,
        sky="0D092B",
    ),
}


@dataclass(frozen=True)
class Pattern:
    name: str
    cue: str
    bird: int


# A cue helps the reader inspect a fact. It must never promise an available action.
START = Pattern("Start panel", "Choose where to begin", 0)
SEARCH = Pattern("Searchable list", "Check the selected item", 1)
FIELD = Pattern("Field review", "Check the value and scope", 2)
CHAT = Pattern("Conversation", "Follow the current turn", 3)
ATTACH = Pattern("Attachment preview", "Check source and kind", 4)
ORDER = Pattern("Ordered work", "Check position and state", 5)
DECIDE = Pattern("Decision", "Verify scope before acting", 2)
TREE = Pattern("Nested evidence", "Follow the parent reference", 7)
CHANGE = Pattern("Change review", "Compare before and after", 6)
OUTPUT = Pattern("Output stream", "Check the last known result", 5)
EVENT = Pattern("Event summary", "Look for the last receipt", 7)
ROLES = Pattern("Attributed roles", "Check who contributed", 0)
SOURCE = Pattern("Source excerpt", "Verify revision and range", 1)
COMPARE = Pattern("Side by side", "Check the comparison basis", 2)
BOARD = Pattern("Dependencies", "Check blockers and owners", 4)
METER = Pattern("Measured quantities", "Check unit and coverage", 6)


@dataclass(frozen=True)
class Screen:
    title: str
    pattern: Pattern


# Stable AVUI identifiers. The same body, focus and command handlers serve every theme.
SCREENS = {
    "activity-dashboard": Screen("Activity dashboard", METER),
    "activity-history": Screen("Turn history", EVENT),
    "activity-queue": Screen("Workspace queue", EVENT),
    "activity-turn": Screen("Turn usage", METER),
    "activity-compare": Screen("Compare turns", COMPARE),
    "command-browser": Screen("Command browser", SEARCH),
    "home": Screen("Welcome", START),
    "chat": Screen("Conversation", CHAT),
    "side-conversation": Screen("Side conversation", CHAT),
    "slash-menu": Screen("Commands", SEARCH),
    "theme-picker": Screen("Appearance", FIELD),
    "session-history": Screen("Sessions", SEARCH),
    "transcript-history": Screen("History", CHAT),
    "route-picker": Screen("Model and provider", FIELD),
    "settings-view": Screen("Settings", FIELD),
    "skill-picker": Screen("Skills", SEARCH),
    "file-picker": Screen("Files", SEARCH),
    "code-search": Screen("Code search", SOURCE),
    "lsp-results": Screen("Language server", SOURCE),
    "approval-review": Screen("Approval", DECIDE),
    "background-inbox": Screen("Questions", DECIDE),
    "followup-queue": Screen("Follow-ups", ORDER),
    "followup-editor": Screen("Follow-up", FIELD),
    "goal-queue": Screen("Goals", ORDER),
    "task-browser": Screen("Tasks", BOARD),
    "recovery-view": Screen("Recovery", EVENT),
    "rewind-history": Screen("Rewind", CHANGE),
    "turn-attempt-history": Screen("Attempts", EVENT),
    "shell-check-browser": Screen("Shell checks", OUTPUT),
    "docker-job-browser": Screen("Managed jobs", OUTPUT),
    "job-output-view": Screen("Job output", OUTPUT),
    "live-shell-output": Screen("Shell output", OUTPUT),
    "turn-diff": Screen("Changes", CHANGE),
    "artifact-browser": Screen("Artifact", ATTACH),
    "artifact-library": Screen("Artifacts", SEARCH),
    "tower-batch-history": Screen("Batches", ORDER),
    "trace-browser": Screen("Trace", TREE),
    "trace-timeline": Screen("Timeline", EVENT),
    "council-picker": Screen("Council seats", ROLES),
    "council-history": Screen("Council history", ROLES),
    "council-memo": Screen("Council memo", SOURCE),
    "council-ballots": Screen("Sealed ballots", ROLES),
    "council-comparison": Screen("Compare decisions", COMPARE),
    "council-plan": Screen("Decision plan", DECIDE),
    "council-polls": Screen("Council polls", ROLES),
    "council-workgroups": Screen("Workgroups", ROLES),
    "council-requests": Screen("Evidence requests", SOURCE),
    "council-records": Screen("Council records", EVENT),
    "council-edit": Screen("Compose poll", FIELD),
    "council-preview": Screen("Poll preview", DECIDE),
    "council-tally": Screen("Vote tally", METER),
    "council-record": Screen("Council record", SOURCE),
    "council-retry-view": Screen("Council retry", DECIDE),
    "council-evidence": Screen("Council evidence", SOURCE),
    "swarm-picker": Screen("Swarm workers", ROLES),
    "swarm-assignment": Screen("Assignment", FIELD),
    "swarm-launch": Screen("Swarm launch", DECIDE),
    "swarm-inspector": Screen("Swarm roster", ROLES),
    "swarm-result": Screen("Worker report", TREE),
    "swarm-comparison": Screen("Compare workers", COMPARE),
    "swarm-history": Screen("Swarm history", EVENT),
    "swarm-usage": Screen("Swarm usage", METER),
    "swarm-task-board": Screen("Swarm board", BOARD),
}
DETAIL = Screen("Inspector", TREE)
