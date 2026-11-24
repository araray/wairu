"""Choose the two live endpoints of a directed swarm link."""

from avui.widget import WidgetConfig
from avui.widgets import Dialog, ListSelectionMode, ListView


class _PeerList(ListView):
    def __init__(self, select):
        super().__init__(WidgetConfig("swarm-peer-candidates", tab_index=1))
        self.set_selection_mode(ListSelectionMode.NONE)
        self.select_peer = select

    def activate_cursor(self):
        return self.cursor_key is not None and self.select_peer(self.cursor_key)


def _label(row):
    batch, member = row["target"].split("/")
    item = "".join(char if char.isprintable() else " " for char in row["item"])
    return f"{batch[:8]}/{member} · g{row['generation']} · {item}"


class PeerPicker(Dialog):
    def __init__(self):
        super().__init__(WidgetConfig("swarm-peer-picker"))
        self.set_auto_open(False)
        self.set_dismiss_policy("dismiss")
        self.set_close_callback(self._closed)
        self.set_actions([{"label": "Cancel", "role": "default"}])
        self.list = _PeerList(self._choose)
        self.set_body_widget(self.list)
        self.callback = self.choice = None
        self.candidates = {}

    def show(self, page, sender, callback):
        self.candidates = {row["target"]: row for row in page["candidates"]}
        items = [{"id": target, "label": _label(row)} for target, row in self.candidates.items()]
        self.next_after = page["next_after"]
        if self.next_after:
            items.append({"id": "more", "label": "More reviewers"})
        self.set_title("Choose peer recipient" if sender else "Choose peer sender")
        self.list.model.replace_all(items)
        self.list.move_cursor_edge(False)
        if not self.open():
            return False
        self.callback = callback
        if self.list.tree is not None:
            self.list.tree.focus_manager.request_focus(self.list, "swarm-peer-picker")
        return True

    def _choose(self, key):
        self.choice = (None, self.next_after) if key == "more" else (self.candidates[key], None)
        if not self.dismiss():
            self.choice = None
            return False
        return True

    def _closed(self, _result):
        callback, self.callback = self.callback, None
        choice, self.choice = self.choice, None
        if callback is not None:
            callback(*(choice or (None, None)))
