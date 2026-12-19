"""Keyboard-driven council composition using the active Wairu session and local route cards."""

from __future__ import annotations

import asyncio
import json
import shlex
import sqlite3
from dataclasses import replace
from functools import partial
from pathlib import Path

from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    Label,
    ListView,
    Stack,
    TextBuffer,
    TextBufferConfig,
    TextView,
    TextWrap,
)

from wairu.cli.commands.council import (
    SWARM_EVIDENCE_BYTES,
    CouncilEvidenceChanged,
    interactive_council_client,
    load_swarm_evidence,
    preview_evidence,
    preview_roster,
    read_swarm_draft_evidence,
    read_swarm_edit_evidence,
    seal_swarm_evidence,
    swarm_evidence_rows,
    swarm_finding_quotes,
    swarm_source_grants,
)
from wairu.host.job_access import plain_output
from wairu.repl.commands import _escape_terminal_controls
from wairu.repl.model_catalog import discovered_efforts, discovered_models, provider_config_scope, refresh_catalogs
from wairu.repl.route_picker import (
    close_provider_draft, prepare_provider_selection, provider_choices, route_candidates,
)
from wairu.repl.startup_route import prepare_saved_worker_route, read_named_routes
from wairu.sessions.council import (
    LEGACY_COUNCIL_PARALLEL, TEXT_COUNCIL_TYPES, Seat, council_generation_policy, council_parallelism, parse_seats,
)
from wairu.sessions.council_blind import bind_swarm_budget, completed_finding, freeze_blind_swarm
from wairu.sessions.council_decision import (
    DIVERSITY_MINIMA, METHODS, configured_quorum_diversity, council_quorum, council_round_ceiling, format_quorum,
    method_rounds, quorum_diversity, validate_council_rounds, validate_method_inputs,
)
from wairu.sessions.council_presets import preset_names, resolve_preset, save_council_preset
from wairu.sessions.council_roles import bind_voter, persona_voter_catalog, role_catalog, voter_system
from wairu.sessions.council_sources import freeze_evidence, require_citation_sources, scan_evidence_in_thread
from wairu.sessions.council_swarm_draft import format_draft_review, inspect_swarm_draft_files, swarm_draft_question
from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.spending import BudgetLedger, format_budget_choice, format_usd
from wairu.sessions.swarm_reads import inspect_read_evidence, read_confirmation_label, read_receipts
from wairu.sessions.swarm_routes import configured_guarded_pool_names, guarded_pool_names, worker_grant
from wairu.sessions.swarm_submissions import operator_parent
from wairu.sessions.swarm_timeline import read_swarm_research_findings
from wairu.sessions.swarm_view import (
    SWARM_BATCH_PAGE_SIZE,
    parse_worker_result_selector,
    read_swarm_batch_page,
    swarm_batch_label,
)
from wairu.sessions.worktree_advice import worktree_council_arguments, worktree_council_summary
from wairu.tui.worker_read_view import format_worker_read

_READS_PER_PAGE = 20
_METHOD_HELP = {
    "single": "One model assesses the options",
    "self-critique": "One model assesses and then critiques its ballot",
    "paired": "Two models draft independently, then the first synthesizes",
    "facilitated": "Blind ballots, facilitator questions, then final ballots",
}


def council_generation_lines(generation: dict | None) -> list[str]:
    if not generation:
        return []
    lines = []
    structured = generation.get("structured_ballots")
    if structured is True:
        lines.append("Structured ballots · the provider receives the schema for each vote")
    elif isinstance(structured, list):
        lines.append(f"Structured ballots · {', '.join(structured)}")
    elif structured == "auto":
        lines.append("Ballot format follows each provider route")
    else:
        lines.append("Prompted ballots")
    if generation.get("line_citations"):
        lines.append("Line citations · votes can refer to numbered rows in the granted passages")
    limit = "Shared output allowance" if generation["count_reasoning_tokens"] else "Answer allowance"
    lines.append(f"{limit} · {generation['max_output_tokens']:,} tokens per request")
    if not generation["count_reasoning_tokens"]:
        lines.append(f"Separate reasoning where supported · {generation['reasoning_tokens']:,} tokens")
        if fit := generation.get("output_budget_fit"):
            description = "protect the answer first" if fit == "answer_first" else "fit both allowances proportionally"
            lines.append(f"When constrained · {description}")
    lines.append("Context preflight enabled" if generation["context_preflight"] else "Context preflight disabled")
    if field_bytes := generation.get("prior_ballot_field_bytes"):
        lines.append(f"Prior ballot excerpts · up to {field_bytes:,} bytes per explanation")
    if field_bytes := generation.get("peer_ballot_field_bytes"):
        lines.append(f"Same-round ballot excerpts · up to {field_bytes:,} bytes per explanation")
    if field_bytes := generation.get("facilitator_ballot_field_bytes"):
        lines.append(f"Facilitator ballot excerpts · up to {field_bytes:,} bytes per explanation")
    if budget := generation.get("shared_ballot_budget_bytes"):
        lines.append(f"Shared ballot excerpts · up to {budget:,} narrative bytes per brief")
    if field_chars := generation.get("ballot_field_chars"):
        lines.append(f"Ballot text · up to {field_chars:,} characters per explanation")
    if max_citations := generation.get("ballot_max_citations"):
        lines.append(f"Source citations · up to {max_citations} per ballot")
    return lines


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
        self._reset_typeahead()
        self.actions[index]()
        return True


class CouncilPicker:
    def __init__(self, session, section, close, *, read_batch=None, source_ref=None, source_workspace=False,
                 findings=None, finding_budget=None, saved_findings=None, worker_edit=None, worktree_evidence=None,
                 swarm_draft=None, repair_only=False, draft_paths=(), return_to="chat", recent_roster=None):
        self.session = session
        self.draft_client = None
        self.section = section
        self.close = close
        self.return_to = return_to
        self.recent_roster = recent_roster
        self.selected = None
        self.recorded_roster = None
        self.seats = []
        self.saved_seat_routes = {}
        self.roles = {}
        self.moderator = None
        self.method = None
        self.rounds = 1
        self.order = "concurrent"
        self.knowledge = "previous-round"
        self.minimum_votes = None
        self.required_seats: set[str] = set()
        self.diversity: dict[str, int] = {}
        self.question = "Should we keep this recorded edit?" if worker_edit else ""
        self.options = ["approve", "changes-requested"] if worker_edit else []
        self.worker_edit = worker_edit
        self.worktree_evidence = worktree_evidence
        self.swarm_draft = swarm_draft
        self.repair_only = repair_only
        self.draft_paths = tuple(draft_paths)
        self.pause_rounds = False
        self.budget = None
        self.guarded_stream = False
        self.read_batch, self.source_ref = read_batch, source_ref
        self.source_workspace = source_workspace
        self.cite: tuple[str, ...] = ()
        self.required_cite: tuple[str, ...] = ()
        self.cite_reads = []
        self.cite_findings: set[tuple[int | str, str, str]] = set()
        self.research_grants: dict[str, tuple[str, ...]] = {}
        self.require_citations = False
        self.swarm_passages_only = False
        self.finding_batch = read_batch
        self.finding_budget = finding_budget
        self.saved_findings = saved_findings is not None
        self.finding_rows = dict(saved_findings or {})
        self.findings = ({key: contract_digest(row) for key, row in self.finding_rows.items()}
                         if self.saved_findings else dict(findings or {}))
        self.pending = None
        self.title = Label("")
        self.list = _Menu()
        self.details = TextView(
            WidgetConfig("council-brief", focusable=True, tab_index=2),
            TextBuffer(TextBufferConfig(max_lines=SWARM_EVIDENCE_BYTES, max_line_bytes=SWARM_EVIDENCE_BYTES)),
        )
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
        self.recorded_roster = prior.recorded_roster
        self.budget, self.pause_rounds = prior.budget, prior.pause_rounds
        self.guarded_stream = prior.guarded_stream
        self.method = prior.method
        self.order = prior.order
        self.knowledge = prior.knowledge
        self.minimum_votes, self.required_seats = prior.minimum_votes, set(prior.required_seats)
        self.diversity = dict(prior.diversity)
        self.seats, self.rounds, self.moderator = list(prior.seats), prior.rounds, prior.moderator
        self.saved_seat_routes = dict(prior.saved_seat_routes)
        self.cite = prior.cite
        self.required_cite = prior.required_cite
        self.cite_reads = list(prior.cite_reads)
        self.cite_findings = set(prior.cite_findings)
        self.research_grants = dict(prior.research_grants)
        self.read_batch, self.source_ref = prior.read_batch, prior.source_ref
        self.source_workspace = prior.source_workspace
        self.require_citations = prior.require_citations
        self.swarm_passages_only = prior.swarm_passages_only
        self.finding_batch, self.findings = prior.finding_batch, dict(prior.findings)
        self.finding_budget = prior.finding_budget
        self.worker_edit = prior.worker_edit
        self.worktree_evidence = prior.worktree_evidence
        self.swarm_draft, self.repair_only = prior.swarm_draft, prior.repair_only
        self.draft_paths = prior.draft_paths
        self.saved_findings = prior.saved_findings
        self.finding_rows = dict(prior.finding_rows)
        if isinstance(reason, CouncilEvidenceChanged):
            self.selected = prior.selected
            self.brief()
        elif prior.selected is None:
            self.custom()
        else:
            self.home()
        self.hint.set_text(str(reason))

    @staticmethod
    def _focus(widget):
        if widget.tree:
            widget.tree.focus_manager.request_focus(widget, "council-picker")

    def _action(self, action):
        if self.pending is not None and not self.pending.done():
            return
        try:
            action()
        except Exception as exc:
            self.hint.set_text(str(exc))

    def menu(self, title, choices, *, details="", editing=False):
        self.title.set_text(title)
        entries = [*choices, (f"Return to {self.return_to}", partial(self.close, None))]
        self.list.actions = [partial(self._action, action) for _, action in entries]
        self.list.model.replace_all(
            [{"id": i, "label": name} for i, (name, _) in enumerate(entries)]
        )
        self.list.move_cursor_edge(False)
        self.details.set_text(details)
        self.details.scroll_to_line(0)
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
            "Enter saves · Tab for navigation · Esc returns"
            if editing
            else "↑↓ Choose · Type to find · Enter selects"
            + (" · Tab to scroll the brief" if details else "")
            + " · Esc returns"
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
        if self.recent_roster is not None:
            choices.insert(0, (
                f"Reuse last roster · {self.recent_roster.council_id[:8]}",
                partial(self.use_recorded_roster, self.recent_roster),
            ))
        self.menu("Choose a council", [*choices, ("Build a custom roster", self.custom)])

    def use_preset(self, name):
        self.selected = resolve_preset(self.section, name)
        self.recorded_roster = None
        if any(s.pool_name for s in self.selected.seats) or (
            self.selected.facilitator and self.selected.facilitator.pool_name
        ):
            self.guarded_stream = True
        self.brief()

    def use_recorded_roster(self, roster):
        if self.worktree_evidence and roster.method:
            raise ValueError("Choose a voting roster without a decision method for a worktree council.")
        self.selected = None
        self.recorded_roster = roster
        self.seats = list(roster.seats)
        self.saved_seat_routes.clear()
        self.moderator = roster.facilitator
        self.roles = dict(roster.roles)
        self.rounds, self.method = roster.rounds, roster.method
        self.order, self.knowledge = roster.order, roster.knowledge
        self.pause_rounds = self.pause_rounds or roster.pause_rounds
        self.guarded_stream = roster.guarded_stream
        self.require_citations = self.require_citations or roster.require_citations
        quorum = roster.quorum or {}
        self.minimum_votes = quorum.get("minimum_votes")
        self.required_seats = set(quorum.get("required_seats", ()))
        configured = configured_quorum_diversity(self.section)
        self.diversity = {key: value for key, value in zip(DIVERSITY_MINIMA, quorum_diversity(quorum), strict=True)
                          if key in quorum or key in configured}
        self.brief()

    def custom(self):
        self.selected = None
        choices = [
            (f"{s.name} · {s.target}" + (" · Darwin" if s.engine == "darwin" else ""), partial(self.edit_seat, i))
            for i, s in enumerate(self.seats)
        ]
        choices.append(("Add voting seat", partial(self.instances, False)))
        minimum = 1 if self.method in {"single", "self-critique"} else 2
        if len(self.seats) >= minimum:
            choices.append(("Use this roster", self.brief))
        if self.method is None:
            choices.append((f"Rounds · {self.rounds}", self.choose_rounds))
        if self.method == "facilitated" or (self.method is None and self.rounds > 1):
            label = self.moderator.target if self.moderator else "none"
            choices.append((f"Facilitator · {label}", partial(self.instances, True)))
        if self.method is None:
            choices.append((f"Voting order · {self.order}", self.toggle_order))
            if self.order != "concurrent":
                label = "earlier voters in this round" if self.knowledge == "latest" else "sealed previous round"
                choices.append((f"Ballot visibility · {label}", self.toggle_knowledge))
        choices.append(("Choose a preset", self.home))
        if self.method is None and len(self.seats) >= 2:
            choices.append(("Save roster as preset", self.name_preset))
            minimum = f"{self.minimum_votes} votes" if self.minimum_votes else f"majority ({len(self.seats) // 2 + 1})"
            required = f" · {len(self.required_seats)} required" if self.required_seats else ""
            choices.append((f"Quorum · {minimum}{required}", self.choose_quorum))
        if not self.worktree_evidence:
            choices.append((f"Decision method · {self.method or 'standard vote'}", self.choose_method))
        self.menu("Council seats", choices)

    def choose_method(self):
        choices = [("Standard vote · Configure rounds and quorum", partial(self.set_method, None))]
        choices.extend((f"{name} · {_METHOD_HELP[name]}", partial(self.set_method, name)) for name in METHODS)
        self.menu("Choose a decision method", [*choices, ("Back", self.custom)])

    def set_method(self, method):
        self.method = method
        self.custom()

    def name_preset(self):
        self.field("Name this council preset", "", self.save_preset, self.custom)

    def save_preset(self, name):
        if self.pending is not None and not self.pending.done():
            raise ValueError("Council preset save in progress.")
        quorum = self.custom_quorum()
        settings = {
            "revision": 1, "seats": [f"{seat.name}={seat.route_spec}" for seat in self.seats],
            "max_rounds": self.rounds, "roles": dict(self.roles), "order": self.order, "knowledge": self.knowledge,
            **({"facilitator": self.moderator.route_spec} if self.moderator and self.rounds > 1 else {}),
            **({"quorum": quorum} if quorum else {}),
        }
        self.pending = asyncio.create_task(self._save_preset(name, settings))

    async def _save_preset(self, name, settings):
        save = asyncio.create_task(asyncio.to_thread(save_council_preset, self.session.config_path, name, settings))
        try:
            preset = await asyncio.shield(save)
        except asyncio.CancelledError:
            await asyncio.gather(save, return_exceptions=True)
            raise
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(str(exc))
            self.editor.set_text(name)
        else:
            self.section = {**self.section, "presets": {**self.section.get("presets", {}), name: preset.settings()}}
            self.custom()
            self.hint.set_text(f"Saved council preset · {name}")

    def custom_quorum(self):
        diversity = {**configured_quorum_diversity(self.section), **self.diversity}
        if self.minimum_votes is None and not self.required_seats and not diversity:
            return None
        policy = {"required_seats": list(self.required_seats), **diversity}
        if self.minimum_votes is not None:
            policy["minimum_votes"] = self.minimum_votes
        return council_quorum(policy, [seat.name for seat in self.seats])

    def choose_quorum(self):
        majority = len(self.seats) // 2 + 1
        minimum = self.minimum_votes or f"majority ({majority})"
        choices = [(f"Minimum votes · {minimum}", self.choose_minimum_votes)]
        choices.extend(
            (f"{'Required' if seat.name in self.required_seats else 'Require'} · {seat.name}",
             partial(self.toggle_required_seat, seat.name))
            for seat in self.seats
        )
        effective = {**configured_quorum_diversity(self.section), **self.diversity}
        for key, count in zip(DIVERSITY_MINIMA, quorum_diversity(effective), strict=True):
            label = key.replace("_", " ").capitalize()
            choices.append((f"{label} · {count}", partial(self.choose_diversity, key, label)))
        self.menu("Council quorum", [*choices, ("Back to roster", self.custom)],
                  details="A recommended option must meet the vote, required seat and diversity thresholds.")

    def choose_minimum_votes(self):
        majority = len(self.seats) // 2 + 1
        choices = [(f"Majority · {majority}", partial(self.set_minimum_votes, None))]
        choices.extend((f"{count} votes", partial(self.set_minimum_votes, count))
                       for count in range(majority + 1, len(self.seats) + 1))
        self.menu("Minimum votes", [*choices, ("Back to quorum", self.choose_quorum)])

    def set_minimum_votes(self, count):
        self.minimum_votes = count
        self.choose_quorum()

    def choose_diversity(self, key, label):
        def select(count):
            if count is None:
                self.diversity.pop(key, None)
            else:
                self.diversity[key] = count
            self.choose_quorum()

        choices = [("Use profile minimum", partial(select, None))]
        choices.extend((str(count), partial(select, count)) for count in range(1, len(self.seats) + 1))
        self.menu(label, [*choices, ("Back to quorum", self.choose_quorum)])

    def toggle_required_seat(self, name):
        self.required_seats.symmetric_difference_update((name,))
        self.choose_quorum()

    def toggle_order(self):
        choices = ("concurrent", "fixed", "facilitator") if self.moderator else ("concurrent", "fixed")
        self.order = choices[(choices.index(self.order) + 1) % len(choices)]
        if self.order == "concurrent":
            self.knowledge = "previous-round"
        self.custom()

    def toggle_knowledge(self):
        self.knowledge = "latest" if self.knowledge == "previous-round" else "previous-round"
        self.custom()

    def choose_rounds(self):
        try:
            ceiling = council_round_ceiling(self.section)
        except ValueError as exc:
            self.menu("Number of rounds", [("Back", self.custom)], details=str(exc))
            return
        self.menu(
            "Number of rounds",
            [(str(n), partial(self.set_rounds, n)) for n in range(1, ceiling + 1)]
            + [("Back", self.custom)],
        )

    def set_rounds(self, n):
        self.rounds = n
        if n == 1:
            self.pause_rounds = False
            self.moderator = None
            self.saved_seat_routes.pop(None, None)
            if self.order == "facilitator":
                self.order = "fixed"
        self.custom()

    def edit_seat(self, index):
        seat = self.seats[index]

        def select_engine(engine):
            if engine == "lite":
                self.seats[index] = replace(seat, engine="lite", engine_limits=None, engine_descriptor=None)
            elif engine != seat.engine:
                route = seat.route_spec + ("&" if seat.effort else "?") + "engine=darwin"
                self.seats[index] = Seat.from_spec(f"{seat.name}={route}", settings=self.section)
            self.edit_seat(index)

        def engines():
            self.menu(f"Engine for {seat.name}", [
                ("Lite · direct ballot", partial(select_engine, "lite")),
                ("Darwin · deliberate, then vote", partial(select_engine, "darwin")),
                ("Back", partial(self.edit_seat, index)),
            ])

        def remove():
            self.roles.pop(seat.name, None)
            self.required_seats.discard(seat.name)
            self.saved_seat_routes.pop(seat.name, None)
            self.cite_findings = {grant for grant in self.cite_findings if grant[1] != seat.name}
            self.seats.pop(index)
            self.custom()

        def move(to):
            self.seats[index], self.seats[to] = self.seats[to], self.seats[index]
            self.custom()

        moves = []
        if self.method == "paired" or (self.method is None and self.order != "concurrent"):
            if index > 0:
                moves.append(("Move seat earlier", partial(move, index - 1)))
            if index < len(self.seats) - 1:
                moves.append(("Move seat later", partial(move, index + 1)))
        self.menu(
            f"Edit {seat.name}",
            [
                ("Change model", partial(self.instances, False, index)),
                (
                    "Voting role · " + self.roles.get(seat.name, "independent review"),
                    partial(self.choose_role, index),
                ),
                *moves,
                ("Remove seat", remove),
                *([(f"Engine · {seat.engine.capitalize()}", engines)] if not seat.pool_name else []),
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
            try:
                role = bind_voter(runtime, role_id, voter_system(runtime, self.knowledge))
            except ValueError as exc:
                self.hint.set_text(plain_output(str(exc)))
                return
            persona = role.get("persona")
            title = (f"Persona · {plain_output(persona['name'])} · revision {persona['revision']}" if persona else
                     f"{role['name']} · {role['version']} · {role['layer']}")
            self.menu(
                title,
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
        catalog_error = None
        try:
            personas = persona_voter_catalog(runtime, optional=True)
        except ValueError as exc:
            catalog_error = plain_output(str(exc))
        else:
            choices.extend((f"Persona · {plain_output(row['name'])} · revision {row['revision']}",
                            partial(inspect, row["selector"])) for row in personas)
        self.menu(
            f"Voting role for {name}",
            [("Independent review", apply), *choices, ("Back", partial(self.edit_seat, index))],
        )
        if catalog_error is not None:
            self.hint.set_text(catalog_error)

    def instances(self, moderator, index=None):
        self.menu("Loading configured providers…", [("Back", self.custom)])
        self.pending = asyncio.create_task(self._show_instances(moderator, index))

    async def _show_instances(self, moderator, index):
        try:
            await self.close_draft()
            choices = await provider_choices(self.session)
            saved = await asyncio.to_thread(read_named_routes, self.session.config_path)
            pools = ()
            if self.method is None:
                pools = (guarded_pool_names(self.llm) if self.llm is not None else
                         await asyncio.to_thread(configured_guarded_pool_names, self.session.config_path))
            self._provider_menu(choices, moderator, index, saved, pools)
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def _provider_menu(self, rows, moderator, index, saved, pools):
        choices = [
            (str(row), partial(self.select_provider, row.name, moderator, index))
            for row in rows
        ]
        pool_choices = [
            (f"Pool · {name}", partial(
                self.assign_route, f"pool:{name}", moderator, index, partial(self.instances, moderator, index),
            ))
            for name in pools
        ]
        choices = pool_choices + choices if self.llm is None else choices + pool_choices
        if saved:
            choices.append(("Saved routes", partial(self.saved_routes, saved, moderator, index)))
        if moderator and self.moderator:

            def remove():
                self.moderator = None
                self.saved_seat_routes.pop(None, None)
                if self.order == "facilitator":
                    self.order = "fixed"
                self.custom()

            choices.append(("Remove facilitator", remove))
        self.menu(
            "Choose a configured instance" if choices else "No configured instances available",
            [*choices, ("Back", self.custom)],
        )

    @property
    def llm(self):
        return self.draft_client if self.draft_client is not None else self.session._llmcore

    def saved_routes(self, routes, moderator, index):
        back = partial(self.instances, moderator, index)
        retry = partial(self.saved_routes, routes, moderator, index)
        entries = [(f"{name} · {route.choice}", partial(self.select_saved_route, route, moderator, index, retry))
                   for name, route in routes.items()]
        title = "Saved routes for facilitator" if moderator else "Saved routes for voting seat"
        self.menu(title, [*entries, ("Back", back)])

    def select_saved_route(self, saved, moderator, index, back):
        self.hint.set_text("Checking saved route…")
        self.pending = asyncio.create_task(self._select_saved_route(saved, moderator, index, back))

    async def _select_saved_route(self, saved, moderator, index, back):
        choice = saved.choice
        try:
            await self.close_draft()
            self.draft_client = await prepare_saved_worker_route(self.session, saved, allow_listed_effort=True)
            self.assign_route(worker_grant(choice.provider, choice.model, choice.effort), moderator, index,
                              back, saved=saved)
        except (OSError, ValueError) as exc:
            self.hint.set_text(str(exc))

    def select_provider(self, instance, moderator, index):
        self.hint.set_text(f"Preparing {instance}…")
        self.pending = asyncio.create_task(self._open_models(instance, moderator, index))

    async def _open_models(self, instance, moderator, index):
        try:
            self.draft_client = await prepare_provider_selection(self.session, instance)
            self.models(instance, moderator, index)
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def models(self, instance, moderator, index):
        models = route_candidates(
            self.session, instance, draft_client=self.draft_client, model_types=TEXT_COUNCIL_TYPES, include_retired=True,
        )
        listed = discovered_models(self.session, instance, self.llm)
        select = partial(self.assign, instance, moderator, index)
        back = partial(self.instances, moderator, index)
        choices = [(f"{model} · provider catalog" if model in listed else model, partial(select, model))
                   for model in models]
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
        choices.append(("Refresh from provider", partial(self.refresh_provider, instance, moderator, index)))
        self.menu(f"Choose a model on {instance}", [*choices, ("Back", back)])

    def refresh_provider(self, instance, moderator, index):
        self.hint.set_text(f"Fetching models from {instance}…")
        self.pending = asyncio.create_task(self._refresh_provider(instance, moderator, index))

    async def _refresh_provider(self, instance, moderator, index):
        try:
            result, = await refresh_catalogs(self.session, instance, client=self.draft_client)
            self.models(instance, moderator, index)
            self.hint.set_text(str(result))
        except ValueError as exc:
            self.hint.set_text(str(exc))

    def assign(self, instance, moderator, index, model):
        from wairu.repl.route_picker import model_effort_choices

        models = partial(self.models, instance, moderator, index)
        Seat.from_spec(f"candidate={instance}/{model}")
        levels = model_effort_choices(
            self.llm, instance, model, advertised=discovered_efforts(self.session, instance, model, self.llm),
        )
        if levels == ("default",):
            self.assign_route(f"{instance}/{model}", moderator, index, models)
            return

        def choose():
            self.menu(
                f"{instance}:{model} · Choose effort",
                [(level, partial(self.assign_route, worker_grant(instance, model, None if level == "default" else level),
                                 moderator, index, choose)) for level in levels] + [("Back", models)],
            )

        choose()

    def assign_route(self, spec, moderator, index, back, *, saved=None):
        def track_saved(key):
            if saved is None:
                self.saved_seat_routes.pop(key, None)
            else:
                self.saved_seat_routes[key] = saved

        def save(name):
            seat = Seat.from_spec(f"{name}={spec}")
            if any(s.name == name and i != index for i, s in enumerate(self.seats)):
                raise ValueError("Choose a unique voting seat name")
            if index is None:
                self.seats.append(seat)
            else:
                current = self.seats[index]
                previous = current.name
                if current.engine == "darwin":
                    seat = replace(seat, engine=current.engine, engine_limits=current.engine_limits)
                self.saved_seat_routes.pop(previous, None)
                if previous != name and previous in self.roles:
                    self.roles[name] = self.roles.pop(previous)
                if previous in self.required_seats:
                    self.required_seats.remove(previous)
                    self.required_seats.add(name)
                self.seats[index] = seat
            track_saved(name)
            if seat.pool_name:
                self.guarded_stream = True
            self.custom()

        candidate = Seat.from_spec(f"facilitator={spec}")
        if moderator:
            self.moderator = candidate
            track_saved(None)
            if candidate.pool_name:
                self.guarded_stream = True
            self.custom()
        else:
            name = self.seats[index].name if index is not None else ""
            self.field(
                f"Name the seat for {candidate.target}",
                name,
                save,
                back,
            )

    @property
    def source_budget(self):
        if self.worker_edit:
            return self.worker_edit[2]
        return self.finding_budget if self.findings else None

    def brief(self):
        headline = self.question.partition("\n")[0]
        if len(headline) > 100 or headline != self.question:
            headline = headline[:100] + "…"
        choices = [("Question · " + (headline or "enter question"), self.edit_question)]
        if not (self.worktree_evidence or self.swarm_draft):
            choices.extend((f"Option {i + 1} · {v}", partial(self.edit_option, i)) for i, v in enumerate(self.options))
            choices.append(("Add decision option", partial(self.edit_option, None)))
        if self.swarm_draft:
            scope = "changes since failed check" if self.repair_only else "full assignment patch"
            choices.append((f"Draft scope · {scope}", self.toggle_draft_scope))
        source_budget = self.source_budget
        budget_label = f"Budget · swarm {source_budget}" if source_budget else "Budget · " + (
            self.budget or ("from the checked draft if set" if self.swarm_draft else "none")
        )
        choices.append((budget_label, self.edit_budget))
        if source_budget or self.budget or self.swarm_draft:
            transport = "guarded text stream" if self.guarded_stream else "buffered"
            choices.append((f"Transport · {transport}", self.toggle_transport))
        method = None if self.selected else self.method
        if self.pause_rounds or (method is None and (self.selected.rounds if self.selected else self.rounds) > 1):
            choices.append(
                (
                    "Between rounds · "
                    + ("pause for owner" if self.pause_rounds else "continue automatically"),
                    self.toggle_pause,
                )
            )
        choices.append(("Preview council", self.start_preview))
        choices.append(("Change roster", self.home if self.selected else self.custom))
        if self.swarm_draft:
            selection = f"{len(self.draft_paths)} selected" if self.draft_paths else "all changes"
            choices.append((f"Draft files · {selection}", self.open_draft_files))
        if self.worktree_evidence:
            choices.append(("Committed worktree diff and checks", self.show_worktree_evidence))
        else:
            choices.append((f"Worker reads · {len(self.cite_reads)} selected",
                            self.choose_reads if self.read_batch else partial(self.choose_swarm_batch, self.select_read_batch)))
            if self.worker_edit:
                edit = self.worker_edit[1]["edit"]
                choices.append((f"Recorded worker edit · operation {edit['operation']}", self.show_worker_edit))
            elif not self.swarm_draft:
                label = f"Blind swarm findings · {len(self.findings)} selected"
                if self.cite_findings:
                    label += f" · quotation grants {len(self.cite_findings)}"
                choices.append((label, self.choose_findings))
        if method:
            choices.append((f"Decision method · {method}", self.choose_method))
        citation_label = "required" if self.require_citations or self.required_cite else "optional"
        choices.append((f"Rationale citations · {citation_label}", self.toggle_citations))
        passage_label = f"File passages · {len(self.cite) + len(self.required_cite)} selected"
        if self.required_cite:
            passage_label += f" · {len(self.required_cite)} required"
        choices.append((passage_label, self.edit_file_passages))
        if not self.worktree_evidence:
            choices.append((f"Research findings · {len(self.research_grants)} selected", self.research_menu))
        if self.findings or self.swarm_passages_only:
            delivery = "checked excerpts only" if self.swarm_passages_only else "full summaries"
            choices.append((f"Swarm report delivery · {delivery}", self.toggle_swarm_report_delivery))
        title = "Council brief"
        if self.recorded_roster is not None:
            title += f" · roster from {self.recorded_roster.council_id[:8]}"
        self.menu(title, choices)

    def toggle_swarm_report_delivery(self):
        self.swarm_passages_only = not self.swarm_passages_only
        self.brief()

    def show_worker_edit(self):
        edit = self.worker_edit[1]["edit"]
        scope = f"Worker {edit['member']} · generation {edit['generation']} · result #{edit['receipt']} · {edit['state']}"
        self.menu("Recorded worker edit", [("Back to brief", self.brief)], details=f"{scope}\n\n{edit['diff']}")

    def toggle_draft_scope(self):
        previous = swarm_draft_question(self.repair_only, scoped=bool(self.draft_paths))
        self.repair_only = not self.repair_only
        if self.question == previous:
            self.question = swarm_draft_question(self.repair_only, scoped=bool(self.draft_paths))
        self.brief()

    def open_draft_files(self):
        self.menu("Reading checked draft paths", [])
        self.pending = asyncio.create_task(self.load_draft_files())

    async def load_draft_files(self):
        try:
            inventory = await asyncio.to_thread(
                inspect_swarm_draft_files, self.swarm_draft, repair_only=self.repair_only,
            )
            self.draft_file_menu(tuple(inventory["paths"]))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.brief()
            self.hint.set_text(plain_output(str(exc)))

    def draft_file_menu(self, paths, cursor=0):
        active = set(self.draft_paths)
        choices = [("Back to brief", self.brief), ("Use all changed files", self.clear_draft_files)]
        for index, path in enumerate(paths, len(choices)):
            mark = "[x]" if path in active else "[ ]"
            choices.append((f"{mark} {json.dumps(path, ensure_ascii=True)}", partial(self.toggle_draft_file, paths, path, index)))
        self.menu("Choose exact draft files", choices)
        self.list.move_cursor(cursor)

    def toggle_draft_file(self, paths, path, index):
        chosen = set(self.draft_paths) ^ {path}
        self.set_draft_files(tuple(item for item in paths if item in chosen))
        self.draft_file_menu(paths, index)

    def clear_draft_files(self):
        self.set_draft_files(())
        self.brief()

    def set_draft_files(self, paths):
        previous = swarm_draft_question(self.repair_only, scoped=bool(self.draft_paths))
        self.draft_paths = paths
        if self.question == previous:
            self.question = swarm_draft_question(self.repair_only, scoped=bool(paths))

    def show_worktree_evidence(self):
        packet = self.worktree_evidence
        details = "\n".join([*worktree_council_summary(packet), "", _escape_terminal_controls(packet["diff"])])
        self.menu("Committed worktree evidence", [("Back to brief", self.brief)], details=details)

    def choose_swarm_batch(self, select, before=None, *, parent=None, back=None):
        self.menu("Loading recent swarms", [])
        self.pending = asyncio.create_task(self.load_swarm_batches(select, before, parent=parent, back=back or self.brief))

    async def load_swarm_batches(self, select, before, *, parent, back):
        try:
            page = await asyncio.to_thread(
                read_swarm_batch_page, default_journal(), str(Path.cwd().resolve()), before, parent=parent,
            )
        except (ValueError, OSError, sqlite3.Error) as exc:
            back()
            self.hint.set_text(str(exc))
            return
        batches = page[:SWARM_BATCH_PAGE_SIZE]
        choices = [
            (swarm_batch_label(row, full_id=True), partial(select, row["id"])) for row in batches
        ]
        if len(page) > len(batches):
            next_page = batches[-1]["created"], batches[-1]["id"]
            choices.append(("Older swarms", partial(self.choose_swarm_batch, select, next_page, parent=parent, back=back)))
        if before is not None:
            choices.append(("Newest swarms", partial(self.choose_swarm_batch, select, parent=parent, back=back)))
        back_label = "Back to research grants" if parent else "Back to brief"
        self.menu("Saved swarms" if batches else "No recorded swarms", [*choices, (back_label, back)])

    def research_menu(self):
        choices = [("Browse operator swarms", self.browse_research_swarms)]
        for grant in self.research_grants:
            voter, address = grant.split("=", 1)
            batch, _, receipt = address.removeprefix("research:").split("/")
            choices.append((f"Remove grant to {voter} · batch {batch[:8]} · receipt #{receipt}",
                            partial(self.remove_research_grant, grant)))
        self.menu("Research grants", [*choices, ("Back to brief", self.brief)])

    def remove_research_grant(self, grant):
        self.research_grants.pop(grant)
        self.research_menu()

    def browse_research_swarms(self):
        self.choose_swarm_batch(
            self.select_research_batch, parent=operator_parent(str(Path.cwd().resolve())), back=self.research_menu,
        )

    def select_research_batch(self, batch):
        self.menu("Loading recorded research findings", [])
        self.pending = asyncio.create_task(self.load_research_batch(batch))

    async def load_research_batch(self, batch):
        try:
            report = await asyncio.to_thread(
                read_swarm_research_findings, default_journal(), str(Path.cwd().resolve()), batch,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.research_menu()
            self.hint.set_text(str(exc))
            return
        choices = []
        for finding in report["findings"]:
            observations = finding["observations"]
            status = observations[0]["claim_status"].replace("_", " ")
            choices.append((f"{status.capitalize()} · finding {finding['claim_id'][:12]}"
                            f" · job {finding['job_id'][:8]} · {len(observations)} receipts",
                            partial(self.research_observations, batch, finding)))
        title = "Recorded research findings" if choices else "No recorded research findings"
        self.menu(title, [*choices, ("Change batch", self.browse_research_swarms),
                          ("Back to research grants", self.research_menu)])

    def research_observations(self, batch, finding):
        choices = []
        for observation in finding["observations"]:
            selector = observation.get("council_selector")
            if selector:
                status = observation["claim_status"].replace("_", " ")
                choices.append((f"Review receipt #{observation['receipt']} · member {observation['member']} · {status}",
                                partial(self.open_research_receipt, selector, batch, finding)))
        title = "Research finding receipts" if choices else "No checked receipts for this finding"
        self.menu(title, [*choices, ("Back to findings", partial(self.select_research_batch, batch))])

    def open_research_receipt(self, selector, batch, finding):
        self.menu("Verifying the original research archive", [])
        self.pending = asyncio.create_task(self.load_research_receipt(selector, batch, finding))

    async def load_research_receipt(self, selector, batch, finding):
        back = partial(self.research_observations, batch, finding)
        address = selector.split("=", 1)[1]
        try:
            packet = await scan_evidence_in_thread(
                freeze_evidence, (), (), None, ["review"], None, config_path=self.session.config_path,
                cite_receipt=[f"review={address}"],
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            back()
            self.hint.set_text(_escape_terminal_controls(str(exc)))
            return
        entry_ids = tuple(packet["seats"]["review"])
        rows = [packet["entries"][key] for key in entry_ids]
        claim = rows[0]["research"]["claim"]
        details = [f"{claim['status'].capitalize()} · finding {claim['claim_id']} · job {claim['job_id']}",
                   "", claim["statement"]]
        for row in rows:
            proof = row["research"]
            details.extend(("", f"{proof['claim']['stance'].capitalize()} · snapshot {proof['snapshot_id']}", row["text"]))
        review = partial(self.show_research_review, address, entry_ids, _escape_terminal_controls("\n".join(details)), back)
        review()

    def show_research_review(self, address, entry_ids, details, back):
        review = partial(self.show_research_review, address, entry_ids, details, back)
        self.menu("Review archived research finding", [
            ("Choose voting seats", partial(self.research_recipients, address, entry_ids, review)),
            ("Back to receipts", back),
        ], details=details)

    def research_recipients(self, address, entry_ids, review):
        def toggle(grant):
            if grant in self.research_grants:
                del self.research_grants[grant]
            else:
                self.research_grants[grant] = entry_ids
            self.research_recipients(address, entry_ids, review)

        choices = []
        for seat in self.selected.seats if self.selected else self.seats:
            grant = f"{seat.name}={address}"
            label = f"Remove grant from {seat.name}" if grant in self.research_grants else f"Grant to {seat.name}"
            choices.append((label, partial(toggle, grant)))
        self.menu("Research evidence recipients", [*choices, ("Back to research grants", self.research_menu),
                                                  ("Back to finding review", review)])

    def select_read_batch(self, batch):
        self.read_batch = batch
        self.choose_reads()

    def _finding_read_scope(self, finding):
        if finding is None:
            return self.read_batch, None, None
        row = self.finding_rows[finding]
        batch, _, position = row["id"].rpartition("/")
        member, _ = parse_worker_result_selector(position)
        return batch, member, row["generation"]

    def _finding_label(self, selector):
        reference = str(selector)
        batch, sep, member = reference.partition(":")
        return f"{member} · batch {batch[:8]}" if sep else reference

    def choose_reads(self, after=0, *, finding=None):
        self.menu("Loading worker reads", [])
        self.pending = asyncio.create_task(self.load_reads(after, finding))

    async def load_reads(self, after, finding):
        back = self.brief if finding is None else partial(self.open_finding, finding)
        try:
            batch, member, generation = self._finding_read_scope(finding)
            required = self.finding_rows[finding].get("required_read_receipts", ()) if finding is not None else ()
            rows = await asyncio.to_thread(
                read_receipts, default_journal(), str(Path.cwd().resolve()), batch,
                member=member, confirmed_for=generation, after=after, limit=_READS_PER_PAGE + 1,
                required_ids=required,
            )
            choices = [
                (f"#{row['sequence']} · worker {row['member']} · {json.dumps(row['source'], ensure_ascii=True)}"
                 f" · {read_confirmation_label(row)}" + (" · required" if row["id"] in required else ""),
                 partial(self.open_read, row["id"], after, finding=finding))
                for row in rows[:_READS_PER_PAGE]
            ]
            if len(rows) > _READS_PER_PAGE:
                cursor = rows[_READS_PER_PAGE - 1]["sequence"]
                choices.append(("More reads", partial(self.choose_reads, cursor, finding=finding)))
            if after:
                choices.append(("First reads", partial(self.choose_reads, finding=finding)))
            source = "current workspace" if self.source_workspace else self.source_ref or "Recorded commit or Git HEAD"
            choices.append((f"Source · {source}", partial(self.toggle_source, after, finding=finding)))
            if finding is None:
                choices.extend((("Change batch", partial(self.choose_swarm_batch, self.select_read_batch)),
                                ("Back to brief", back)))
                title = "Worker reads" if rows else "No worker reads"
            else:
                choices.append(("Back to finding", back))
                title = f"{'Confirmed reads' if rows else 'No confirmed reads'} · Worker {member} · generation {generation}"
            self.menu(title, choices)
        except Exception as exc:
            back()
            self.hint.set_text(str(exc))

    def toggle_source(self, after, *, finding=None):
        self.source_workspace = not self.source_workspace
        self.choose_reads(after, finding=finding)

    def open_read(self, receipt, after, *, finding=None):
        self.menu("Verifying worker read", [])
        self.pending = asyncio.create_task(self.load_read(receipt, after, finding))

    async def load_read(self, receipt, after, finding):
        try:
            batch, member, generation = self._finding_read_scope(finding)
            report = await asyncio.to_thread(
                inspect_read_evidence, default_journal(), str(Path.cwd().resolve()), batch, receipt, member=member,
            )
            read = report["receipt"]
            required = self.finding_rows[finding].get("required_read_receipts", ()) if finding is not None else ()
            if generation is not None and (
                not (confirmed := read["confirmation"])
                or (confirmed.get("confirmed_generation", read["generation"]) != generation and read["id"] not in required)
            ):
                raise ValueError("The read is outside this finding's confirmed evidence.")
            self.read_review(report, after, finding=finding)
        except Exception as exc:
            self.menu("Worker read unavailable", [("Back to reads", partial(self.choose_reads, after, finding=finding))])
            self.hint.set_text(str(exc))

    def read_review(self, report, after, *, finding=None):
        choices = []
        address = f"{report['batch_id']}/{report['receipt']['id']}"
        if report["status"] == "verified":
            seats = self.selected.seats if self.selected else self.seats
            for seat in seats:
                grant = f"{seat.name}={address}"
                if grant not in self.cite_reads:
                    choices.append((f"Grant to {seat.name}", partial(self.toggle_read, grant, report, after, finding)))
        for grant in self.cite_reads:
            voter, _, selected = grant.partition("=")
            if selected == address:
                choices.insert(0, (f"Remove grant from {voter}", partial(self.toggle_read, grant, report, after, finding)))
        choices.extend((("Back to reads", partial(self.choose_reads, after, finding=finding)), ("Back to brief", self.brief)))
        self.menu("Worker read evidence", choices, details=format_worker_read(report))

    def toggle_read(self, grant, report, after, finding):
        if grant in self.cite_reads:
            self.cite_reads.remove(grant)
        else:
            self.cite_reads.append(grant)
        self.read_review(report, after, finding=finding)

    def choose_findings(self):
        if self.saved_findings:
            self.findings_menu()
            return
        if self.finding_batch is None:
            self.choose_swarm_batch(self.select_finding_batch)
            return
        self.menu("Loading swarm findings", [])
        self.pending = asyncio.create_task(self.load_findings())

    def select_finding_batch(self, batch):
        if batch != self.finding_batch or self.saved_findings:
            self.findings.clear()
            self.cite_findings.clear()
            self.finding_budget = None
            self.saved_findings = False
        self.finding_batch = batch
        self.choose_findings()

    async def load_findings(self):
        try:
            self.finding_rows, self.finding_budget = await asyncio.to_thread(swarm_evidence_rows, self.finding_batch)
            self.findings_menu()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.menu("Swarm findings unavailable", [
                ("Change batch", partial(self.choose_swarm_batch, self.select_finding_batch)),
                ("Back to brief", self.brief),
            ])
            self.hint.set_text(str(exc))

    def findings_menu(self, focus=None):
        choices = []
        position = 0
        for ordinal, row in self.finding_rows.items():
            if ordinal == focus:
                position = len(choices)
            state = row["state"]
            if selected := self.findings.get(ordinal):
                state = "selected" if selected == contract_digest(row) else "changed · review again"
            item = " ".join(plain_output(row["item"]).split())[:52]
            choices.append((f"Worker {self._finding_label(ordinal)} · {state} · {item}", partial(self.open_finding, ordinal)))
        if self.findings:
            choices.append(("Clear selected findings", self.clear_findings))
        batch_label = "Change batch and clear selection" if self.findings else "Change batch"
        choices.append((batch_label, partial(self.choose_swarm_batch, self.select_finding_batch)))
        if not self.saved_findings:
            choices.append(("Refresh findings", self.choose_findings))
        choices.append(("Back to brief", self.brief))
        self.menu("Blind swarm findings", choices)
        if position:
            self.list.move_cursor(position)

    def clear_findings(self):
        self.findings.clear()
        self.cite_findings.clear()
        self.findings_menu()

    def open_finding(self, ordinal):
        row = self.finding_rows[ordinal]
        digest = contract_digest(row)
        selected = self.findings.get(ordinal)
        choices = []
        if completed_finding(row) and selected != digest:
            label = "Select updated finding" if selected else "Add finding"
            choices.append((label, partial(self.set_finding, ordinal, digest)))
        if selected:
            choices.append(("Remove finding", partial(self.set_finding, ordinal, None)))
        choices.extend((("Back to findings", partial(self.findings_menu, ordinal)), ("Back to brief", self.brief)))
        if completed_finding(row):
            choices.append(("Browse confirmed reads", partial(self.choose_reads, finding=ordinal)))
        if selected == digest and row.get("required_read_receipts"):
            choices.append(("Browse checked quotations", partial(self.choose_quotes, ordinal)))
        batch, member, generation = self._finding_read_scope(ordinal)
        header = f"Worker {member} · generation {generation} · {row['state']} · {batch}"
        if sequence := row.get("result_sequence"):
            header += f" · result #{sequence}"
        summary = plain_output(row["summary"]) if completed_finding(row) else "No completed finding is available."
        self.menu("Review swarm finding", choices, details=f"{header}\n\n{summary}")

    def set_finding(self, ordinal, digest):
        self.cite_findings = {grant for grant in self.cite_findings if grant[0] != ordinal}
        if digest is None:
            self.findings.pop(ordinal, None)
        else:
            self.findings[ordinal] = digest
        self.open_finding(ordinal)

    def choose_quotes(self, ordinal):
        self.menu("Loading checked quotations", [])
        self.pending = asyncio.create_task(self.load_quotes(ordinal))

    async def load_quotes(self, ordinal):
        try:
            quotes = await asyncio.to_thread(swarm_finding_quotes, self.finding_rows[ordinal])
            self.quotes_menu(ordinal, quotes)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.open_finding(ordinal)
            self.hint.set_text(str(exc))

    def quotes_menu(self, ordinal, quotes):
        choices = []
        for identifier, quote in quotes.items():
            grants = sum(key == ordinal and check == identifier for key, _, check in self.cite_findings)
            choices.append((f"{identifier} · line {quote['line']} · {grants} grants",
                            partial(self.review_quote, ordinal, quotes, identifier)))
        choices.append(("Back to finding", partial(self.open_finding, ordinal)))
        self.menu("Checked quotations" if quotes else "No checked quotations", choices)

    def review_quote(self, ordinal, quotes, identifier):
        quote = quotes[identifier]

        def toggle(grant):
            self.cite_findings.symmetric_difference_update({grant})
            self.review_quote(ordinal, quotes, identifier)

        def toggle_revision():
            self.source_workspace = not self.source_workspace
            self.review_quote(ordinal, quotes, identifier)

        choices = []
        for seat in self.selected.seats if self.selected else self.seats:
            grant = ordinal, seat.name, identifier
            label = "Remove grant from" if grant in self.cite_findings else "Grant to"
            choices.append((f"{label} {seat.name}", partial(toggle, grant)))
        source = "current workspace" if self.source_workspace else self.source_ref or "Recorded commit or Git HEAD"
        choices.extend(((f"Source · {source}", toggle_revision),
                        ("Back to quotations", partial(self.quotes_menu, ordinal, quotes)),
                        ("Back to brief", self.brief)))
        details = [f"{json.dumps(quote['source'], ensure_ascii=True)} · line {quote['line']}", "",
                   _escape_terminal_controls(quote["quote"])]
        if quote["value"] is not None:
            details.extend(("", f"Checked literal · {json.dumps(quote['value'], ensure_ascii=True)}"))
        elif "checked_value" in quote:
            details.extend(("", f"Matched expected value · {json.dumps(quote['checked_value'], ensure_ascii=True)}"))
        self.menu(f"Checked quotation · {identifier}", choices, details="\n".join(details))

    def toggle_pause(self):
        self.pause_rounds = not self.pause_rounds
        self.brief()

    def toggle_transport(self):
        self.guarded_stream = not self.guarded_stream
        self.brief()

    def toggle_citations(self):
        self.require_citations = not self.require_citations
        self.brief()

    def edit_file_passages(self):
        def save(value):
            passages = [line.strip() for line in value.splitlines() if line.strip()]
            self.cite = tuple(line for line in passages if not line.startswith("!"))
            self.required_cite = tuple(line[1:].strip() for line in passages if line.startswith("!"))
            self.brief()

        current = [*self.cite, *("!" + grant for grant in self.required_cite)]
        self.field("File passages · one SEAT=PATH:FIRST-LAST per line · prefix ! to require a citation",
                   "\n".join(current), save, self.brief)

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
        if self.source_budget:
            self.hint.set_text("Voting uses the source swarm's spending limit.")
            return
        self.hint.set_text("Loading workspace budgets…")
        self.pending = asyncio.create_task(self._show_budgets())

    async def _show_budgets(self):
        ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
        try:
            budgets = await asyncio.to_thread(ledger.list_balances)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.hint.set_text(plain_output(str(exc)))
            return
        choices = []
        selected = 0
        for index, row in enumerate(budgets):
            budget = row["budget_id"]
            label = format_budget_choice(row)
            if budget == self.budget:
                label += " · selected"
                selected = index
            choices.append((label, partial(self._set_budget, budget)))
        if self.budget:
            choices.append(("Remove budget", partial(self._set_budget, None)))
        choices.append(("Enter budget ID", partial(self.field, "Workspace budget ID", self.budget or "",
                                                   self._set_budget, self.edit_budget)))
        self.menu("Choose a workspace budget", [*choices, ("Back", self.brief)])
        if selected:
            self.list.move_cursor(selected)

    def _set_budget(self, value):
        self.budget = value or None
        if self.budget is None:
            self.guarded_stream = False
        self.brief()

    def start_preview(self):
        if not self.question or len(self.options) < 2:
            raise ValueError("Enter a question and at least two distinct options")
        self.menu("Preparing council preview", [])
        self.pending = asyncio.create_task(self.preview())

    def _changed_recorded_destinations(self, report):
        if self.recorded_roster is None:
            return []
        from wairu.sessions.council_history import council_preview_destinations

        current = council_preview_destinations(report)
        changed = []
        for row in report["seats"]:
            key = row["name"] if row["role"] == "voter" else None
            previous = self.recorded_roster.destinations.get(key)
            if previous and current.get(key) != previous:
                changed.append(row["name"] if key is not None else "facilitator")
        return changed

    async def preview(self):
        try:
            method = None if self.selected else self.method
            args = ["/council", "run", "--record", "--question", self.question]
            for option in self.options:
                args.extend(("--option", option))
            if self.selected:
                preset = self.selected
                seats, moderator, rounds = preset.seats, preset.facilitator, preset.rounds
                order = preset.order
                knowledge = preset.knowledge
                quorum = preset.quorum
                args.extend(("--preset", f"{preset.name}@{preset.snapshot()['sha256']}"))
            else:
                specs = [f"{s.name}={s.route_spec}" for s in self.seats]
                seats = parse_seats(specs, minimum=1 if method else 2)
                for spec in specs:
                    args.extend(("--seat", spec))
                moderator = self.moderator if method == "facilitated" or (method is None and self.rounds > 1) else None
                if method:
                    rounds = method_rounds(method, len(seats), moderator is not None)
                    order, knowledge, quorum = "fixed", "previous-round", None
                    args.extend(("--method", method))
                else:
                    rounds, order, knowledge = self.rounds, self.order, self.knowledge
                    quorum = self.custom_quorum()
                    args.extend(("--max-rounds", str(rounds)))
                    if order != "concurrent":
                        args.extend(("--order", order))
                    if knowledge == "latest":
                        args.extend(("--knowledge", knowledge))
                if moderator:
                    args.extend(("--facilitator", moderator.route_spec))
                if quorum:
                    args.extend(("--min-votes", str(quorum["minimum_votes"])))
                    for name in quorum["required_seats"]:
                        args.extend(("--require-seat", name))
                    for key, flag in zip(DIVERSITY_MINIMA, ("--min-serving-routes", "--min-model-identities"), strict=True):
                        if key in quorum:
                            args.extend((flag, str(quorum[key])))
            selectors = self.selected.roles if self.selected else self.roles
            if not self.selected:
                for name, role_id in selectors.items():
                    args.extend(("--seat-role", f"{name}={role_id}"))
            validate_council_rounds(rounds, self.section)
            pause_rounds = self.pause_rounds
            if pause_rounds:
                if method:
                    raise ValueError("Use a standard vote to pause after each round.")
                if rounds < 2:
                    raise ValueError("Review between rounds requires at least two rounds")
                args.append("--review-between-rounds")
            packet = swarm = blind = None
            checked = []
            source_budget = None
            budget = self.source_budget or self.budget
            names = [seat.name for seat in seats]
            if self.swarm_passages_only and not (self.findings and self.cite_findings):
                raise ValueError("Grant a checked Swarm quotation to a voter before previewing excerpts only.")
            if self.research_grants and self.findings:
                raise ValueError("Use a separate Council for archived research and blind Swarm findings.")
            if self.swarm_draft:
                swarm, source_budget = await asyncio.to_thread(
                    read_swarm_draft_evidence, self.swarm_draft, repair_only=self.repair_only, paths=self.draft_paths,
                )
                args.extend(("--swarm-draft", self.swarm_draft))
                if self.repair_only:
                    args.append("--repair-only")
                for path in self.draft_paths:
                    args.extend(("--draft-path", path))
            elif self.findings:
                selected_workers = sorted(self.findings)
                selected, source_budget = await asyncio.to_thread(
                    load_swarm_evidence, self.finding_batch, [] if self.saved_findings else selected_workers,
                    blind=True, **({"saved": selected_workers} if self.saved_findings else {}),
                )
                qualified = self.saved_findings and any(":" in key for key in selected_workers)
                observed = {}
                for row in selected["members"]:
                    batch, _, position = row["id"].rpartition("/")
                    key = f"{batch}:{position}" if qualified else position if self.saved_findings else int(position)
                    observed[key] = contract_digest(row)
                if observed != self.findings:
                    raise CouncilEvidenceChanged("A selected swarm finding changed. Review it again under Blind swarm findings.")
                if self.cite_findings:
                    grants = []
                    for key, seat, identifier in self.cite_findings:
                        batch, member, generation = self._finding_read_scope(key)
                        sequence = self.finding_rows[key]["result_sequence"]
                        grants.append(f"{seat}={batch}:{member}@{generation}#{sequence}/{identifier}")
                    grants.sort()
                    _, checked = await asyncio.to_thread(swarm_source_grants, selected["members"], (), grants, set(names))
                    for grant in grants:
                        args.extend(("--cite-finding", grant))
                swarm, blind = freeze_blind_swarm(seal_swarm_evidence(selected, passages_only=self.swarm_passages_only))
                if self.finding_batch is not None:
                    args.extend(("--swarm-evidence", self.finding_batch))
                args.append("--blind-swarm")
                if self.swarm_passages_only:
                    args.append("--swarm-passages-only")
                for selector in selected_workers:
                    args.extend(("--finding" if self.saved_findings else "--member", str(selector)))
            elif self.worker_edit:
                selector, reviewed, expected_budget = self.worker_edit
                swarm, source_budget = await asyncio.to_thread(read_swarm_edit_evidence, selector,
                                                                receipt=reviewed["edit"]["receipt"])
                if swarm != reviewed or expected_budget != source_budget:
                    raise CouncilEvidenceChanged("The recorded worker edit differs from the selection. Open the diff again.")
                args.extend(("--swarm-edit", selector))
            file_evidence = bool(self.cite or self.required_cite or self.cite_reads or checked)
            source_ref = swarm["draft"]["head"] if self.swarm_draft else self.source_ref
            if file_evidence or self.research_grants:
                packet = await scan_evidence_in_thread(
                    freeze_evidence, self.cite, self.cite_reads, None, names, source_ref if file_evidence else None,
                    config_path=self.session.config_path, workspace=file_evidence and self.source_workspace,
                    checked_findings=checked, cite_receipt=list(self.research_grants), required_cite=self.required_cite,
                )
                if self.research_grants:
                    self.check_research_grants(packet)
                for grant in self.research_grants:
                    args.extend(("--cite-receipt", grant))
                for grant in self.cite:
                    args.extend(("--cite", grant))
                for grant in self.required_cite:
                    args.extend(("--require-cite", grant))
                for grant in self.cite_reads:
                    args.extend(("--cite-read", grant))
                if file_evidence and self.source_workspace:
                    args.append("--source-workspace")
                elif file_evidence and source_ref:
                    args.extend(("--source-ref", source_ref))
            require_citations = self.require_citations or bool(self.required_cite)
            generation = council_generation_policy(settings=self.section, require_citations=require_citations)
            if require_citations:
                require_citation_sources(packet, names, max_citations=generation.get("ballot_max_citations"))
                args.append("--require-citations")
            budget = bind_swarm_budget(budget, source_budget)
            guarded_stream = self.guarded_stream and budget is not None
            if budget:
                args.extend(("--budget", budget))
            if guarded_stream:
                args.append("--guarded-stream")
            if self.worktree_evidence:
                args.extend(worktree_council_arguments(self.worktree_evidence))
            parallel = LEGACY_COUNCIL_PARALLEL if self.worktree_evidence else council_parallelism(settings=self.section)
            if parallel != LEGACY_COUNCIL_PARALLEL:
                args.extend(("--max-parallel", str(parallel)))
            if swarm or packet or self.worktree_evidence:
                evidence = preview_evidence(swarm, packet, blind_swarm=blind, worktree=self.worktree_evidence)
                args.extend(("--expect-evidence", evidence["sha256"]))
            if method:
                validate_method_inputs(method, packet, seats, moderator)
            client = self.llm
            if client is None:
                client = self.draft_client = await interactive_council_client(self.session, seats)
            if self.selected is None:
                for key, route in self.saved_seat_routes.items():
                    if key is None and moderator is None:
                        continue
                    if provider_config_scope(client, route.choice.provider) != route.scope:
                        raise ValueError("A saved council route changed. Select that route again before previewing.")
            report = await preview_roster(
                client, seats, moderator, rounds, budget,
                selectors=selectors, runtime=self.session._require_grimoire_runtime() if selectors or method else None,
                guarded_stream=guarded_stream, order=order, knowledge=knowledge,
                quorum=quorum, decision_method=method, bind_destinations=True if method else None,
                require_citations=require_citations,
                generation_policy=generation,
                required_rationale=(packet or {}).get("required_rationale"),
                max_parallel=parallel,
            )
            args.extend(("--expect-roster", report["sha256"]))
            lines = [self.question, *[f"  {i}. {v}" for i, v in enumerate(self.options, 1)], ""]
            changed = self._changed_recorded_destinations(report)
            if self.recorded_roster is not None:
                lines.append(f"Roster from council {self.recorded_roster.council_id[:8]}")
            if changed:
                lines.append(f"Destination changed since the saved council · {', '.join(changed)}")
            budget_label = "Swarm budget" if source_budget else "Shared budget"
            lines.append(f"{budget_label} {budget} · {format_usd(report['available_nusd'])} available"
                         if budget else "No shared spending limit")
            ceiling = report["one_attempt_total_nusd"]
            lines.append(f"{rounds} round(s) · up to {report['max_model_calls']} model calls")
            lines.append("Full-context price, one attempt per call · "
                         + ("unknown" if ceiling is None else format_usd(ceiling)))
            if (total := report.get("all_candidates_total_nusd")) is not None:
                lines.append(f"Full-context price with all fallbacks · {format_usd(total)}")
            if self.selected:
                lines.append(f"Preset {self.selected.name} · revision {self.selected.revision}")
            if method:
                stages = " → ".join(stage.replace("_", " ") for stage in METHODS[method])
                lines.append(f"Decision method · {method} · {stages}")
                if method == "paired":
                    lines.append(f"Synthesis seat · {seats[0].name}")
            if quorum := report.get("quorum"):
                lines.append(format_quorum(quorum))
            if require_citations:
                kind = "reference" if report.get("generation_policy", {}).get("line_citations") else "quote"
                lines.append(f"Rationale citations required · each vote needs a verified source {kind}")
            if report.get("required_rationale"):
                lines.append("Every marked passage requires its own rationale citation.")
            if order == "fixed":
                lines.append("Voting order · one at a time in roster order")
            elif order == "facilitator":
                lines.append("Voting order · facilitator chooses follow-ups")
            else:
                lines.append(f"Concurrent voting requests · up to {min(parallel, len(seats))}")
            if knowledge == "latest":
                lines.append("Ballot visibility · earlier voters in this round")
            possible = "possible " if "all_candidates_total_nusd" in report else ""
            lines.append(
                f"{report['voting_seats']} voting seats · {report['distinct_voting_routes']} configured routes"
                f" · {report['distinct_adapter_models']} {possible}configured model IDs"
            )
            if all(row.get("destination_revision") or (
                row.get("candidates") and all(offer.get("destination_revision") for offer in row["candidates"])
            ) for row in report["seats"]):
                lines.append("Provider destinations pinned for this roster")
            for row in report["seats"]:
                if row.get("pool_name"):
                    lines.append(f"{row['name']} ({row['role']}) · pool:{row['pool_name']}")
                    for candidate in row["candidates"]:
                        price = format_usd(candidate["attempt_ceiling_nusd"])
                        lines.append(f"  {candidate['instance']}/{candidate['model']} · {price}/attempt")
                    continue
                tariff = row["attempt_ceiling_nusd"]
                price = "unknown" if tariff is None else format_usd(tariff)
                effort = f" · effort {row['effort']}" if row.get("effort") else ""
                quote = row.get("openrouter_quote")
                endpoint = f" · endpoint {quote['endpoint']}" if quote else ""
                canonical = quote.get("canonical_model") if quote else None
                lines.append(
                    f"{row['name']} ({row['role']}) · {row['instance']}:{row['model']}{effort}"
                    f" · adapter {row['adapter']}{endpoint} · {price}/attempt"
                )
                if canonical and canonical != row["model"]:
                    lines.append(f"  Billed model · {canonical}")
                if row.get("engine") == "darwin":
                    lines.append(f"  Engine · Darwin · {row['ballots']} ballot(s) · up to {row['calls']} model calls")
            for overlap in report.get("overlapping_voters", []):
                lines.append(f"Shared candidate {overlap['adapter']}/{overlap['model']} · {', '.join(overlap['seats'])}")
            if guarded_stream:
                lines.append("Transport · guarded text stream · shared route queue")
            elif any(row.get("openrouter_quote") for row in report["seats"]):
                lines.append("Transport · buffered text · verified OpenRouter charges")
            if pause_rounds:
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
            if blind:
                lines.append("")
                if self.swarm_passages_only:
                    lines.append("Swarm report delivery · checked excerpts only")
                for source in blind.get("sources") or [blind]:
                    lines.append(f"Blind swarm findings · {source['batch_id']} through #{source['through_seq']}")
                for row in blind["members"]:
                    batch = row["id"].partition("/")[0]
                    worker = row["id"].rsplit("/", 1)[-1].partition("@")[0]
                    if "sources" in blind:
                        worker += f" · batch {batch[:8]}"
                    lines.append(f"{row['finding_id']} · worker {worker} · generation {row['generation']}"
                                 f" · result #{row['result_sequence']}")
            if self.worker_edit:
                edit = swarm["edit"]
                lines.extend(("", f"Recorded worker edit · member {edit['member']} · generation {edit['generation']} · "
                                  f"result #{edit['receipt']} · operation {edit['operation']} · {edit['state']}",
                              "\n".join(f"{file['path']} · {file['state']}" for file in edit["files"]),
                              edit["diff"]))
            if self.swarm_draft:
                lines.extend(("", *format_draft_review(swarm["draft"])))
            if self.worktree_evidence:
                lines.extend(("", *worktree_council_summary(self.worktree_evidence), "",
                              _escape_terminal_controls(self.worktree_evidence["diff"])))
            if packet:
                if file_evidence:
                    label = "workspace snapshot" if self.source_workspace else (
                        f"Git {packet['commit']}" if packet["commit"] else "recorded Git revisions"
                    )
                    label_kind = "Source passages" if self.cite or self.required_cite else "Worker evidence"
                    lines.extend(("", f"{label_kind} · {label}"))
                if self.research_grants:
                    lines.extend(("", "Research evidence · archived passages by seat"))
                for seat, entries in packet["seats"].items():
                    for entry_id in entries:
                        row = packet["entries"][entry_id]
                        if row.get("origin") == "research":
                            proof = row["research"]
                            claim = proof["claim"]
                            lines.append(f"{seat} · {claim['stance']} · finding {claim['claim_id']}"
                                         f" · receipt #{proof['result']}")
                            continue
                        path = json.dumps(row["source"], ensure_ascii=True)
                        commit = f" · {row['commit']}" if "commit" in row else ""
                        lines.append(f"{seat} · {path}{commit} · bytes [{row['start']}, {row['end']})")
                        for origin in packet.get("worker_reads", {}).get(seat, {}).get(entry_id, ()):
                            if check := origin.get("checked_finding"):
                                lines.append(f"  Checked quotation · {check['id']} · line {check['line']}"
                                             f" · result #{check['result_sequence']}")
            if self.swarm_draft:
                lines.extend(("", _escape_terminal_controls(swarm["draft"]["diff"])))
            lines.extend(("", *council_generation_lines(report["generation_policy"])))
            command = shlex.join(args)
            choices = [
                ("Edit brief", self.brief),
                ("Start recorded vote with changed destinations" if changed else "Start recorded vote",
                 partial(self.close, command)),
                ("Edit run command in chat", partial(self.close, command, draft=True)),
            ]
            if blind:
                choices.insert(2, ("Inspect selected findings", self.choose_findings))
            self.menu("Review council", choices, details="\n".join(lines))
        except Exception as exc:
            self.brief()
            self.hint.set_text(str(exc))

    def check_research_grants(self, packet):
        reviewed = {}
        for grant, entry_ids in self.research_grants.items():
            reviewed.setdefault(grant.partition("=")[0], set()).update(entry_ids)
        for seat, entries in packet["seats"].items():
            research = {key for key in entries if packet["entries"][key].get("origin") == "research"}
            if research != reviewed.get(seat, set()):
                raise CouncilEvidenceChanged("A selected research finding changed. Review it again under Research findings.")

    def cancel(self):
        if self.pending and not self.pending.done():
            self.pending.cancel()

    async def close_draft(self):
        client, self.draft_client = self.draft_client, None
        await close_provider_draft(self.session, client)

    async def shutdown(self):
        self.cancel()
        if self.pending is not None:
            await asyncio.gather(self.pending, return_exceptions=True)
        await self.close_draft()
