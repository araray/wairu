"""Short, read-only facts for the stage. Never send prompts or tool payloads to artwork."""

from dataclasses import dataclass

from avui.widgets import ListView

from wairu.host.job_access import plain_output
from wairu.sessions.session_redaction import redact_known_secrets

from .design import DETAIL, SCREENS, Screen


@dataclass(frozen=True)
class Member:
    number: int
    state: str
    focused: bool


@dataclass(frozen=True)
class Snapshot:
    screen: Screen
    route: str
    state: str
    detail: str
    notices: int
    members: tuple[Member, ...] = ()


def _safe(value):
    return " ".join(plain_output(redact_known_secrets(value)).split())[:160]


def _active_screen(host):
    if len(host.surface.children) > 3:
        top = host.surface.children[-1]
        if top.identifier == "council-desk":
            return SCREENS["council-" + (top.tab if top.mode == "browse" else top.mode)]
        if top.identifier == "council-history":
            if top.comparing:
                return SCREENS["council-comparison"]
            if top.ballot_round is not None:
                return SCREENS["council-ballots"]
            if top.plan is not None or top.choosing_option:
                return SCREENS["council-plan"]
            if top.memo is not None:
                return SCREENS["council-memo"]
        screen = SCREENS.get(top.identifier, DETAIL)
        if top.identifier == "swarm-inspector" and len(top.children) > 1:
            return SCREENS.get(top.children[-1].identifier, screen)
        return screen
    if host.side_chat is not None:
        return SCREENS["side-conversation"]
    if host.slash_menu.rows:
        return SCREENS["slash-menu"]
    if (
        not host.model.empty
        or host._inline_lines
        or host.pending is not None
        or host.turn is not None
    ):
        return SCREENS["chat"]
    return SCREENS["home"]


def _state(host):
    if host.pending is not None and not host.pending.done():
        return "Approval pending"
    if host.pending_question is not None:
        return "Question pending"
    if host.streaming_block is not None:
        return "Streaming"
    if host.turn is not None and not host.turn.done():
        return "Working"
    if host.theme_picker is not None:
        return "Preview"
    return ""


def _roster(roster):
    if roster.read_error or not roster.last_roster:
        return "Roster unavailable", ()
    view = roster.last_roster
    node = roster.graph.selected_node
    # History nodes are children of a worker. Only direct children of the batch
    # represent current members. The roster's visible ordinal anchors each bird.
    members = []
    focus = 0
    for row in view["nodes"]:
        if row["parent"] != view["batch_id"]:
            continue
        number, _, _ = row["label"].partition(" · ")
        if not number.isascii() or not number.isdigit() or len(number) > 6:
            continue
        selected = node is not None and node.task_id == row["id"]
        if selected:
            focus = len(members)
        members.append(Member(int(number), _safe(row["state"]), selected))
    start = focus // 4 * 4
    return f"Generation {view['generation']} · {len(members)} members", tuple(
        members[start : start + 4]
    )


def _context(host, screen):
    if screen == SCREENS["swarm-inspector"] and host.swarm_roster is not None:
        return _roster(host.swarm_roster)
    if screen == SCREENS["council-picker"] and host.picker is not None:
        picker = host.picker
        return f"{len(picker.seats)} seats · {len(picker.required_seats)} required", ()
    if screen == SCREENS["approval-review"] and host.pending is not None:
        return f"Request {host.decision_id} · awaiting answer", ()
    focus = host.surface.tree.focused_widget if host.surface.tree else None
    if isinstance(focus, ListView):
        if focus.cursor_key is not None:
            return f"Row {focus.cursor_row + 1} of {focus.visible_item_count}", ()
        return f"{focus.visible_item_count} items", ()
    if screen == SCREENS["chat"]:
        return f"{host.model.size} transcript blocks", ()
    return "", ()


def snapshot(host):
    screen = _active_screen(host)
    detail, members = _context(host, screen)
    fields = (getattr(host.session, "provider", None), getattr(host.session, "model", None))
    route = ":".join(value for value in fields if isinstance(value, str) and value)
    return Snapshot(screen, _safe(route), _state(host), detail, host.notices.active_count, members)
