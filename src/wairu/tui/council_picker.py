"""Keyboard-driven council composition using the active Wairu session and local route cards."""

from __future__ import annotations

import asyncio
import shlex
from functools import partial

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    Label,
    ListView,
    Stack,
    TextView,
    TextWrap,
)

from wairu.cli.commands.council import preview_roster
from wairu.sessions.council import TEXT_COUNCIL_TYPES, Seat, parse_seats
from wairu.sessions.council_presets import preset_names, resolve_preset
from wairu.sessions.council_roles import BASE_SPELL, bind_voter, role_catalog
from wairu.sessions.spending import format_usd


class _Menu(ListView):
    """Use the same item action for keyboard and accessibility activation."""

    def __init__(self):
        super().__init__(WidgetConfig("council-menu", tab_index=1))
        self.actions = []

    def activate_cursor(self):
        index = self.cursor_key
        if type(index) is not int or not 0 <= index < len(self.actions):
            return False
        super().activate_cursor()
        self.actions[index]()
        return True


class CouncilPicker:
    def __init__(self, session, section, close):
        self.session = session
        self.llm = session._llmcore
        self.section = section
        self.close = close
        self.selected = None
        self.seats = []
        self.roles = {}
        self.moderator = None
        self.rounds = 1
        self.question = ""
        self.options = []
        self.pause_rounds = False
        self.budget = None
        self.guarded_stream = False
        self.pending = None
        self.title = Label("")
        self.list = _Menu()
        self.details = TextView(WidgetConfig("council-brief", focusable=True, tab_index=2))
        self.details.set_wrap(TextWrap.WORD)
        self.hint = Label("")
        self.editor = AgentComposer(
            WidgetConfig("council-value", focusable=True, tab_index=3),
            AgentComposerConfig(persist_history=False),
        )
        self.root = Stack(
            self.title, self.list, self.details, self.hint, self.editor, id="council-picker"
        )
        self.home()

    def restore(self, prior, reason):
        self.question, self.options = prior.question, list(prior.options)
        self.roles = dict(prior.roles)
        self.budget, self.pause_rounds = prior.budget, prior.pause_rounds
        self.guarded_stream = prior.guarded_stream
        self.seats, self.rounds, self.moderator = list(prior.seats), prior.rounds, prior.moderator
        if prior.selected is None:
            self.custom()
        else:
            self.home()
        self.hint.set_text(str(reason))

    @staticmethod
    def _focus(widget):
        if widget.tree:
            widget.tree.focus_manager.request_focus(widget, "council-picker")

    def _action(self, action):
        try:
            action()
        except Exception as exc:
            self.hint.set_text(str(exc))

    def menu(self, title, choices, *, details="", editing=False):
        self.title.set_text(title)
        entries = [*choices, ("Return to chat", partial(self.close, None))]
        self.list.actions = [partial(self._action, action) for _, action in entries]
        self.list.model.replace_all(
            [{"id": i, "label": name} for i, (name, _) in enumerate(entries)]
        )
        self.list.move_cursor_edge(False)
        self.details.set_text(details)
        self.details.set_visibility(Visibility.VISIBLE if details else Visibility.HIDDEN)
        self.editor.set_visibility(Visibility.VISIBLE if editing else Visibility.HIDDEN)
        self.root.set_tracks(
            [
                Length.cells(1),
                Length.cells(len(entries)) if details or editing else Length.fill(),
                Length.fill() if details else Length.cells(0),
                Length.cells(1),
                Length.cells(3) if editing else Length.cells(0),
            ]
        )
        self.hint.set_text(
            "Enter saves · Tab for navigation"
            if editing
            else "↑↓ Choose · Type to find · Enter selects"
            + (" · Tab to scroll the brief" if details else "")
        )
        self._focus(self.editor if editing else self.list)

    def field(self, label, value, save, back):
        self.menu(label, [("Back", back)], editing=True)
        self.editor.set_text(value)

        def submit(text, done):
            try:
                save(text.strip())
            except ValueError as exc:
                self.hint.set_text(str(exc))
                done(False, str(exc))
                return
            done(True, "")

        self.editor.set_submission_handler(submit)

    def home(self):
        choices = [
            (f"Preset · {name}", partial(self.use_preset, name))
            for name in preset_names(self.section)
        ]
        self.menu("Choose a council", [*choices, ("Build a custom roster", self.custom)])

    def use_preset(self, name):
        self.selected = resolve_preset(self.section, name)
        if any(s.pool_name for s in self.selected.seats) or (
            self.selected.facilitator and self.selected.facilitator.pool_name
        ):
            self.guarded_stream = True
        self.brief()

    def custom(self):
        self.selected = None
        choices = [
            (f"{s.name} · {s.route_spec}", partial(self.edit_seat, i))
            for i, s in enumerate(self.seats)
        ]
        choices.append(("Add voting seat", partial(self.instances, False)))
        if len(self.seats) >= 2:
            choices.append(("Use this roster", self.brief))
        choices.append((f"Rounds · {self.rounds}", self.choose_rounds))
        if self.rounds > 1:
            label = self.moderator.target if self.moderator else "none"
            choices.append((f"Facilitator · {label}", partial(self.instances, True)))
        self.menu("Council seats", [*choices, ("Choose a preset", self.home)])

    def choose_rounds(self):
        self.menu(
            "Number of rounds",
            [(str(n), partial(self.set_rounds, n)) for n in (1, 2, 3)] + [("Back", self.custom)],
        )

    def set_rounds(self, n):
        self.rounds = n
        if n == 1:
            self.moderator = None
        self.custom()

    def edit_seat(self, index):
        seat = self.seats[index]

        def remove():
            self.roles.pop(seat.name, None)
            self.seats.pop(index)
            self.custom()

        self.menu(
            f"Edit {seat.name}",
            [
                ("Change model", partial(self.instances, False, index)),
                (
                    "Voting role · " + self.roles.get(seat.name, "independent review"),
                    partial(self.choose_role, index),
                ),
                ("Remove seat", remove),
                ("Back", self.custom),
            ],
        )

    def choose_role(self, index):
        name = self.seats[index].name
        runtime = self.session._require_grimoire_runtime()

        def apply(role_id=None):
            if role_id is None:
                self.roles.pop(name, None)
            else:
                self.roles[name] = role_id
            self.custom()

        def inspect(role_id):
            role = bind_voter(runtime, role_id, runtime.render_system(BASE_SPELL))
            self.menu(
                f"{role['name']} · {role['version']} · {role['layer']}",
                [
                    (f"Assign to {name}", partial(apply, role_id)),
                    ("Back", partial(self.choose_role, index)),
                ],
                details=role["instructions"],
            )

        choices = [
            (f"{role['name']} · {role['id']}", partial(inspect, role["id"]))
            for role in role_catalog(runtime)
        ]
        self.menu(
            f"Voting role for {name}",
            [("Independent review", apply), *choices, ("Back", partial(self.edit_seat, index))],
        )

    def instances(self, moderator, index=None):
        choices = [
            (name, partial(self.models, name, moderator, index))
            for name in sorted(self.llm.get_available_providers())
        ]
        if getattr(self.llm, "supports_guarded_chat_pools", False) is True:
            choices.extend(
                (f"Pool · {name}", partial(
                    self.assign_route, f"pool:{name}", moderator, index, partial(self.instances, moderator, index),
                ))
                for name in sorted(self.llm.routing.pools())
            )
        if moderator and self.moderator:

            def remove():
                self.moderator = None
                self.custom()

            choices.append(("Remove facilitator", remove))
        self.menu(
            "Choose a configured instance" if choices else "No configured instances available",
            [*choices, ("Back", self.custom)],
        )

    def models(self, instance, moderator, index):
        provider = self.llm.get_provider(instance)
        if hasattr(self.llm, "list_chat_model_cards"):
            cards = self.llm.list_chat_model_cards(provider)
        else:
            cards = self.llm.list_model_cards(provider_name=provider.get_name())
        eligible = {c.model_id for c in cards if c.model_type in TEXT_COUNCIL_TYPES}
        excluded = {c.model_id for c in cards} - eligible
        default = provider.default_model
        models = ([default] if default and default not in excluded else []) + sorted(
            eligible - {default}
        )
        select = partial(self.assign, instance, moderator, index)
        back = partial(self.instances, moderator, index)
        choices = [(model, partial(select, model)) for model in models]
        choices.append(
            (
                "Enter a model ID",
                partial(
                    self.field,
                    "Model ID",
                    "",
                    select,
                    partial(self.models, instance, moderator, index),
                ),
            )
        )
        self.menu(f"Choose a model on {instance}", [*choices, ("Back", back)])

    def assign(self, instance, moderator, index, model):
        self.assign_route(f"{instance}/{model}", moderator, index, partial(self.models, instance, moderator, index))

    def assign_route(self, spec, moderator, index, back):
        def save(name):
            seat = Seat.from_spec(f"{name}={spec}")
            if any(s.name == name and i != index for i, s in enumerate(self.seats)):
                raise ValueError("Choose a unique voting seat name")
            if index is None:
                self.seats.append(seat)
            else:
                previous = self.seats[index].name
                if previous != name and previous in self.roles:
                    self.roles[name] = self.roles.pop(previous)
                self.seats[index] = seat
            if seat.pool_name:
                self.guarded_stream = True
            self.custom()

        candidate = Seat.from_spec(f"facilitator={spec}")
        if moderator:
            self.moderator = candidate
            if candidate.pool_name:
                self.guarded_stream = True
            self.custom()
        else:
            name = self.seats[index].name if index is not None else ""
            self.field(
                f"Name the seat for {spec}",
                name,
                save,
                back,
            )

    def brief(self):
        choices = [("Question · " + (self.question or "enter question"), self.edit_question)]
        choices.extend(
            (f"Option {i + 1} · {v}", partial(self.edit_option, i))
            for i, v in enumerate(self.options)
        )
        choices.append(("Add decision option", partial(self.edit_option, None)))
        choices.append(("Budget · " + (self.budget or "none"), self.edit_budget))
        if self.budget:
            transport = "guarded text stream" if self.guarded_stream else "buffered"
            choices.append((f"Transport · {transport}", self.toggle_transport))
        if (self.selected.rounds if self.selected else self.rounds) > 1:
            choices.append(
                (
                    "Between rounds · "
                    + ("pause for owner" if self.pause_rounds else "continue automatically"),
                    self.toggle_pause,
                )
            )
        choices.append(("Preview council", self.start_preview))
        choices.append(("Change roster", self.home if self.selected else self.custom))
        self.menu("Council brief", choices)

    def toggle_pause(self):
        self.pause_rounds = not self.pause_rounds
        self.brief()

    def toggle_transport(self):
        self.guarded_stream = not self.guarded_stream
        self.brief()

    def edit_question(self):
        def save(value):
            if not value:
                raise ValueError("Enter a question")
            self.question = value
            self.brief()

        self.field("Decision question", self.question, save, self.brief)

    def edit_option(self, index):
        def save(value):
            if not value or any(v == value and i != index for i, v in enumerate(self.options)):
                raise ValueError("Enter a distinct nonempty option")
            if index is None:
                self.options.append(value)
            else:
                self.options[index] = value
            self.brief()

        if index is None:
            self.field("Decision option", "", save, self.brief)
        else:

            def remove():
                self.options.pop(index)
                self.brief()

            self.menu(
                f"Option {index + 1}",
                [
                    (
                        "Edit option",
                        partial(
                            self.field, "Decision option", self.options[index], save, self.brief
                        ),
                    ),
                    ("Remove option", remove),
                    ("Back", self.brief),
                ],
            )

    def edit_budget(self):
        def save(value):
            self.budget = value or None
            if self.budget is None:
                self.guarded_stream = False
            self.brief()

        self.field("Workspace budget ID", self.budget or "", save, self.brief)
        if self.budget:
            self.menu(
                "Workspace budget ID",
                [("Remove budget", partial(save, "")), ("Back", self.brief)],
                editing=True,
            )

    def start_preview(self):
        if not self.question or len(self.options) < 2:
            raise ValueError("Enter a question and at least two distinct options")
        self.menu("Preparing council preview", [])
        self.pending = asyncio.create_task(self.preview())

    async def preview(self):
        try:
            args = ["/council", "run", "--record", "--question", self.question]
            for option in self.options:
                args.extend(("--option", option))
            if self.selected:
                preset = self.selected
                seats, moderator, rounds = preset.seats, preset.facilitator, preset.rounds
                args.extend(("--preset", f"{preset.name}@{preset.snapshot()['sha256']}"))
            else:
                seats, moderator, rounds = self.seats, self.moderator, self.rounds
                specs = [f"{s.name}={s.route_spec}" for s in seats]
                parse_seats(specs)
                for spec in specs:
                    args.extend(("--seat", spec))
                args.extend(("--max-rounds", str(rounds)))
                if moderator:
                    args.extend(("--facilitator", moderator.route_spec))
            selectors = self.selected.roles if self.selected else self.roles
            if not self.selected:
                for name, role_id in selectors.items():
                    args.extend(("--seat-role", f"{name}={role_id}"))
            if rounds > 1 and self.pause_rounds:
                args.append("--review-between-rounds")
            if self.budget:
                args.extend(("--budget", self.budget))
            if self.guarded_stream:
                args.append("--guarded-stream")
            report = await preview_roster(
                self.llm,
                seats,
                moderator,
                rounds,
                self.budget,
                selectors=selectors,
                runtime=self.session._require_grimoire_runtime() if selectors else None,
                guarded_stream=self.guarded_stream,
            )
            args.extend(("--expect-roster", report["sha256"]))
            lines = [self.question, *[f"  {i}. {v}" for i, v in enumerate(self.options, 1)], ""]
            if self.selected:
                lines.append(f"Preset {self.selected.name} · revision {self.selected.revision}")
            possible = "possible " if "all_candidates_total_nusd" in report else ""
            lines.append(
                f"{report['voting_seats']} voting seats · {report['distinct_voting_routes']} configured routes"
                f" · {report['distinct_adapter_models']} {possible}adapter/model identities"
            )
            for row in report["seats"]:
                if row.get("pool_name"):
                    lines.append(f"{row['name']} ({row['role']}) · pool:{row['pool_name']}")
                    for candidate in row["candidates"]:
                        price = format_usd(candidate["attempt_ceiling_nusd"])
                        lines.append(f"  {candidate['instance']}/{candidate['model']} · {price}/attempt")
                    continue
                tariff = row["attempt_ceiling_nusd"]
                price = "unknown" if tariff is None else format_usd(tariff)
                lines.append(
                    f"{row['name']} ({row['role']}) · {row['instance']}/{row['model']} · adapter {row['adapter']} · {price}/attempt"
                )
            ceiling = report["one_attempt_total_nusd"]
            lines.extend(
                [
                    "",
                    f"{rounds} round(s) · up to {report['max_model_calls']} model calls",
                    "Full-context price, one attempt per call · "
                    + ("unknown" if ceiling is None else format_usd(ceiling)),
                ]
            )
            if (total := report.get("all_candidates_total_nusd")) is not None:
                lines.append(f"Full-context price with all fallbacks · {format_usd(total)}")
            for overlap in report.get("overlapping_voters", []):
                lines.append(f"Shared candidate {overlap['adapter']}/{overlap['model']} · {', '.join(overlap['seats'])}")
            lines.append(
                f"Shared budget {self.budget} · {format_usd(report['available_nusd'])} available"
                if self.budget
                else "No shared spending limit"
            )
            if self.guarded_stream:
                lines.append("Transport · guarded text stream · shared route queue")
            if rounds > 1 and self.pause_rounds:
                lines.append("Return to owner after each nonfinal round")
            for name, role in report.get("voter_roles", {}).items():
                lines.extend(
                    [
                        "",
                        f"{name} · {role['id']} {role['version']} · {role['layer']}",
                        role["instructions"],
                    ]
                )
            if selectors:
                lines.extend(["", "Common voting instructions", report["ballot_instructions"]])
            command = shlex.join(args)
            self.menu(
                "Review council",
                [
                    ("Edit brief", self.brief),
                    ("Start recorded vote", partial(self.close, command)),
                    ("Edit run command in chat", partial(self.close, command, draft=True)),
                ],
                details="\n".join(lines),
            )
        except Exception as exc:
            self.brief()
            self.hint.set_text(str(exc))

    def cancel(self):
        if self.pending and not self.pending.done():
            self.pending.cancel()
