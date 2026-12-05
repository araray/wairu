"""Choose an exact foreground swarm grant from the session's worker catalog."""

from dataclasses import dataclass

from wairu.sessions.coordination_roles import recorded_role_selector
from wairu.sessions.swarm_presets import browse_swarm_presets
from wairu.sessions.swarm_roles import WORKTREE_ROLE


@dataclass(frozen=True)
class SwarmChoice:
    label: str
    detail: str
    flags: tuple[str, ...] = ()
    problem: str = ""

    def enable_arguments(self, options: tuple[str, ...]) -> str:
        if self.problem:
            raise ValueError(self.problem)
        return " ".join(("on", *options, *self.flags))


def inspect_swarm_choices(session, args: str) -> tuple[tuple[SwarmChoice, ...], tuple[str, ...]]:
    options = tuple(args.split())
    if {"--preset", "--role"} & set(options):
        raise ValueError("Choose a preset or role in the picker, or pass it directly to /swarm on.")
    swarm = getattr(session, "_swarm", None)
    if swarm is None or session.active_engine != "lite":
        raise ValueError("Local review workers require an initialized Lite session.")
    index_reader = None
    if "--code-index" in options:
        position = options.index("--code-index") + 1
        if options.count("--code-index") != 1 or position == len(options) or options[position].startswith("-"):
            raise ValueError("Use --code-index COLLECTION or COLLECTION@GENERATION once.")
        index_reader = swarm.preview_code_index(options[position])
        grant = index_reader.grant
        options = (*options[:position], f"{grant['collection']}@{grant['generation']}", *options[position + 1:])
    choices = [SwarmChoice("Standard worker", "Use this conversation's default worker route and reader permissions.")]
    section = session._wairu_config_section("swarm")
    incompatible = {"--route", "--fork", "--worktree"} & set(options)
    for name, preset, problem in browse_swarm_presets(section, swarm.runtime):
        if problem:
            choices.append(SwarmChoice(f"Preset · {name}", problem, problem=problem))
            continue
        problem = ("This preset supplies independent read-only workers. Remove " + ", ".join(sorted(incompatible)) + "."
                   if incompatible else "")
        lines = [
            f"{worker['name']}{' (default)' if worker['name'] == preset['default'] else ''}"
            f" · {worker['route']} · {worker['role'].partition('@')[0] if worker['role'] else 'standard instructions'}"
            for worker in preset["workers"]
        ]
        lines.append(f"Preset revision {preset['sha256']}")
        if problem:
            lines.append(problem)
        label = f"Preset · {name} · {len(preset['workers'])} profiles"
        choices.append(SwarmChoice(label, "\n".join(lines), ("--preset", f"{name}@{preset['sha256']}"), problem))
    for descriptor in swarm.inspect_roles(index_reader=index_reader):
        role_id = descriptor["id"]
        try:
            role = swarm.inspect_roles(role_id, index_reader=index_reader)
        except ValueError as exc:
            choices.append(SwarmChoice(f"Role · {role_id}", str(exc), problem=str(exc)))
            continue
        missing = role["missing_runes"]
        problem = ""
        writer = role["output"] == WORKTREE_ROLE
        if not role["available"]:
            problem = ("Required reader runes · " + ", ".join(missing) if missing else
                       "This session grants none of this role's workspace readers.")
        elif writer and "--worktree" not in options:
            problem = "Use /swarm pick --worktree ASSIGNMENT_ID to grant a checkout for this coding role."
        persona = role.get("persona")
        label = f"Persona · {persona['name']} · revision {persona['revision']}" if persona else f"Role · {role['name']} · {role_id}"
        detail = [f"{role_id} · version {role['version']} · {role['layer']}",
                  f"Role revision {role['sha256']}",
                  ("Allow the parent to choose this role for fresh worktree assignments." if writer else
                   "Allow the parent to choose this role for fresh read-only assignments.")]
        if "reader_tools" in role:
            detail.insert(1, "Readers · " + (", ".join(role["reader_tools"]) or "none"))
        if grant := role.get("code_index_grant"):
            detail.insert(2, f"Code index · {grant['collection']}@{grant['generation']} · {grant['source_root']}")
        if problem:
            detail.append(problem)
        choices.append(SwarmChoice(label, "\n".join(detail), ("--role", recorded_role_selector(role)), problem))
    return tuple(choices), options
