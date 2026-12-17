"""Turn-local search and activation for deferred tool definitions."""

import re
from collections.abc import Callable, Iterable

from wairu.plugins.base import ToolDefinition

FIND_TOOLS = "find_tools"
EAGER_TOOL_SCHEMA_TURN_VERSION = 57
EXACT_TOOL_SEARCH_TURN_VERSION = 58
SWARM_TOOL_SCHEMA_TURN_VERSION = 59
TOOL_SCHEMA_TURN_VERSIONS = (
    EAGER_TOOL_SCHEMA_TURN_VERSION, EXACT_TOOL_SEARCH_TURN_VERSION, SWARM_TOOL_SCHEMA_TURN_VERSION,
)
TOOL_SCHEMA_FIELDS = frozenset({"tool_schema_budget", "tool_schema_eager", "tool_search_exact_names"})
REQUEST_TOOL_COMPACTION = "request.tool_schemas_compacted"
FEEDBACK_TOOL_COMPACTION = "feedback.tool_schemas_compacted"
TOOL_COMPACTION_EVENTS = frozenset({REQUEST_TOOL_COMPACTION, FEEDBACK_TOOL_COMPACTION})
EAGER_CODING_TOOLS = frozenset({
    "list_dir", "glob", "grep", "read_file_lines", "read_file_ranges", "patch_file", "edit_file", "patch_files", "write_file",
    "run_command", "read_tool_output", "read_saved_text", "read_saved_command", "skill", "todo_read", "todo_write", "agent_swarm",
    "ask_user_question", "ask_user_questions", "ask_user_in_background",
})
_QUERY_LIMIT = 240
_RESULT_LIMIT = 5
_ACTIVE_LIMIT = 12
_WORDS = re.compile(r"[^\W_]+")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


def tool_schema_budget_from_config(section: object, *, override: int | None = None, path="wairu.protocol") -> int:
    budget = override if override is not None else (section.get("tool_schema_budget", 0) if isinstance(section, dict) else 0)
    if type(budget) is not int or budget < 0:
        raise ValueError(f"{path}.tool_schema_budget must be a non-negative integer")
    return budget


def valid_tool_names(names: object) -> bool:
    return (isinstance(names, list) and all(isinstance(name, str) and _TOOL_NAME.fullmatch(name) for name in names)
            and len(set(names)) == len(names))


def eager_tools_from_config(section: dict, *, path="wairu.protocol") -> frozenset[str] | None:
    if "tool_schema_eager" not in section:
        return None
    names = section["tool_schema_eager"]
    if not valid_tool_names(names):
        raise ValueError(f"{path}.tool_schema_eager must be a list of distinct tool names")
    return frozenset(names)


def exact_tool_search_from_config(section: object, *, path="wairu.protocol") -> bool:
    enabled = section.get("tool_search_exact_names", False) if isinstance(section, dict) else False
    if type(enabled) is not bool:
        raise ValueError(f"{path}.tool_search_exact_names must be a boolean")
    return enabled


def worker_tool_schema_from_config(section: dict) -> dict:
    path = "wairu.subagents"
    budget = tool_schema_budget_from_config(section, path=path)
    if not budget:
        return {}
    eager = eager_tools_from_config(section, path=path)
    exact = exact_tool_search_from_config(section, path=path)
    return {
        "tool_schema_budget": budget,
        **({"tool_schema_eager": sorted(eager)} if eager is not None else {}),
        **({"tool_search_exact_names": True} if exact else {}),
    }


def validate_worker_tool_schema(policy: object) -> None:
    if (not isinstance(policy, dict) or not policy or policy.keys() - TOOL_SCHEMA_FIELDS
            or worker_tool_schema_from_config(policy) != policy):
        raise ValueError("Invalid recorded Swarm tool schema budget")


def without_worker_tool_schema_settings(settings: dict) -> dict:
    """Project settings whose worker schema policy is already bound by a turn."""
    subagents = settings.get("subagents")
    if not isinstance(subagents, dict) or not TOOL_SCHEMA_FIELDS.intersection(subagents):
        return settings
    other = {key: value for key, value in subagents.items() if key not in TOOL_SCHEMA_FIELDS}
    return {**settings, "subagents": other} if other else {key: value for key, value in settings.items() if key != "subagents"}


def normalize_member_eager_tools(entries, count: int) -> list[list[str] | None]:
    if (not isinstance(entries, list) or not count or len(entries) != count
            or any(entry is not None and not valid_tool_names(entry) for entry in entries)):
        raise ValueError("Supply a tool name list or null per assignment in member_tool_schema_eager")
    return [sorted(entry) if entry is not None else None for entry in entries]


def validate_swarm_tool_schema(policy: object, member_count: int) -> None:
    if not isinstance(policy, dict):
        raise ValueError("Invalid recorded Swarm tool schema budget")
    base = dict(policy)
    if "member_tool_schema_eager" in base:
        entries = base.pop("member_tool_schema_eager")
        if normalize_member_eager_tools(entries, member_count) != entries:
            raise ValueError("Invalid recorded Swarm member tool order")
    validate_worker_tool_schema(base)


def member_tool_schema(policy: dict | None, ordinal: int) -> dict | None:
    if not policy or "member_tool_schema_eager" not in policy:
        return policy
    eager = policy["member_tool_schema_eager"][ordinal - 1]
    base = {key: value for key, value in policy.items() if key != "member_tool_schema_eager"}
    if eager is not None:
        base["tool_schema_eager"] = eager
    return base


def compact_tool_annotations_from_config(section: object) -> bool:
    enabled = section.get("compact_tool_annotations", True) if isinstance(section, dict) else True
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.compact_tool_annotations must be a boolean")
    return enabled


def compact_tool_descriptions(tools):
    """Keep each tool's opening sentence and all argument validation rules."""
    compact = []
    for tool in tools:
        description, separator, _ = tool.description.partition(". ")
        description += separator.rstrip()
        fields = tool.parameters.get("properties")
        parameters = tool.parameters
        if isinstance(fields, dict) and fields:
            properties = {
                name: {key: value for key, value in schema.items() if key != "description"}
                if isinstance(schema, dict) else schema
                for name, schema in fields.items()
            }
            if properties != fields:
                parameters = {**parameters, "properties": properties}
        compact.append(tool.model_copy(update={"description": description, "parameters": parameters})
                       if description != tool.description or parameters is not tool.parameters else tool)
    return compact


class DeferredTools:
    def __init__(
        self, definitions: list[ToolDefinition], allowed: Callable[[str], bool], *,
        fits: Callable[[list[str]], bool] | None = None, exact_names: bool = False,
    ):
        self.definitions = {definition.name: definition for definition in definitions}
        self._active: list[str] = []
        self._allowed = allowed
        self._fits = fits
        self._exact_names = exact_names
        self._index = {}
        for definition in definitions:
            description = " ".join(definition.description[:1024].split())
            self._index[definition.name] = (
                frozenset(_WORDS.findall(definition.name.casefold())),
                frozenset(_WORDS.findall(description.casefold())),
                description[:160],
            )

    def definition(self) -> ToolDefinition:
        description = (
            "Search additional tools by capability or exact name. Matching schemas become callable on the next "
            "step. The result lists active names and names that exceed the schema budget."
            if self._fits else
            "Search deferred MCP tools by capability (e.g. 'search documents') or exact tool name. "
            "Matching schemas become callable on the next step. Search again to reload older matches."
        )
        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string", "minLength": 1, "maxLength": _QUERY_LIMIT}},
            "required": ["query"],
            "additionalProperties": False,
        }
        if self._exact_names:
            description = (
                "Use names to load exact tool names together, or query to search by capability. "
                "Supply only one argument. Selected schemas become callable on the next step. "
                "The result lists active, over-budget and unavailable names."
            )
            parameters.pop("required")
            parameters["properties"]["names"] = {
                "type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 128},
                "minItems": 1, "maxItems": _RESULT_LIMIT, "uniqueItems": True,
            }
        return ToolDefinition(
            name=FIND_TOOLS,
            description=description,
            parameters=parameters,
            handler=self.search,
            idempotent=True,
            exclusive=True,
        )

    async def search(self, query: str | None = None, names: list[str] | None = None) -> dict:
        if names is not None:
            if not self._exact_names or query is not None:
                raise ValueError("Use either query or the enabled exact names selector")
            if not valid_tool_names(names) or not 1 <= len(names) <= _RESULT_LIMIT:
                raise ValueError(f"Use one to {_RESULT_LIMIT} distinct exact tool names")
            matches, unavailable = [], []
            for name in names:
                if name in self._index and self._allowed(name):
                    matches.append((name, self._index[name][2]))
                else:
                    unavailable.append(name)
            return {**self._select(matches), "unavailable": unavailable}
        if query is None:
            raise ValueError("Provide a tool discovery query or enabled exact names")
        query = query.strip().casefold()
        terms = frozenset(_WORDS.findall(query))
        matches = []
        for name, (name_terms, description_terms, description) in self._index.items():
            if not self._allowed(name):
                continue
            if query == name.casefold():
                return self._select([(name, description)])
            score = 3 * len(terms & name_terms) + len(terms & description_terms)
            if score:
                matches.append((-score, name, description))
        return self._select([(name, description) for _, name, description in sorted(matches)[:_RESULT_LIMIT]])

    def _select(self, matches: list[tuple[str, str]]) -> dict:
        if not self._fits:
            return {"matches": [{"name": name, "description": description} for name, description in matches]}
        selected, active, over_budget = [], [], []
        for name, description in matches:
            if self._fits([*active, name]):
                active.append(name)
                selected.append({"name": name, "description": description})
            else:
                over_budget.append(name)
        # Give new matches priority and retain the most recently loaded schemas that fit.
        older = []
        for name in reversed(self._active):
            if self._allowed(name) and name not in active and len(older) + len(active) < _ACTIVE_LIMIT:
                if self._fits([name, *reversed(older), *active]):
                    older.append(name)
        return {"matches": selected, "active": [*reversed(older), *active], "over_budget": over_budget}

    def observe(self, results: Iterable[dict]) -> bool:
        """Project successful native search results, including saved tool results."""
        for result in results:
            if result.get("tool_name") != FIND_TOOLS or result.get("success") is not True:
                continue
            if self._fits:
                active = result["result"]["active"]
                if (not isinstance(active, list) or len(active) > _ACTIVE_LIMIT
                        or any(not isinstance(name, str) or name not in self.definitions for name in active)
                        or len(set(active)) != len(active) or not self._fits(active)):
                    raise ValueError("Deferred schemas differ from the saved tool catalog budget")
                self._active = [name for name in active if self._allowed(name)]
                return True
            names = [
                match["name"] for match in result["result"]["matches"]
                if match["name"] in self.definitions and self._allowed(match["name"])
            ]
            previous = [name for name in self._active if name not in names and self._allowed(name)]
            self._active = (previous + names)[-_ACTIVE_LIMIT:]
            return True
        return False

    def active_definitions(self) -> list[ToolDefinition]:
        return [self.definitions[name] for name in self._active if self._allowed(name)]


def is_deferred_tool_search(definition: ToolDefinition | None, source: object) -> bool:
    return (source is None and definition is not None and definition.name == FIND_TOOLS
            and type(getattr(definition.handler, "__self__", None)) is DeferredTools)
