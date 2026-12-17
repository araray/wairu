"""Turn-local search and activation for deferred tool definitions."""

import re
from collections.abc import Callable, Iterable

from wairu.plugins.base import ToolDefinition

FIND_TOOLS = "find_tools"
EAGER_TOOL_SCHEMA_TURN_VERSION = 57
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


def tool_schema_budget_from_config(section: object, *, override: int | None = None) -> int:
    budget = override if override is not None else (section.get("tool_schema_budget", 0) if isinstance(section, dict) else 0)
    if type(budget) is not int or budget < 0:
        raise ValueError("wairu.protocol.tool_schema_budget must be a non-negative integer")
    return budget


def valid_eager_tools(names: object) -> bool:
    return (isinstance(names, list) and all(isinstance(name, str) and _TOOL_NAME.fullmatch(name) for name in names)
            and len(set(names)) == len(names))


def eager_tools_from_config(section: dict) -> frozenset[str] | None:
    if "tool_schema_eager" not in section:
        return None
    names = section["tool_schema_eager"]
    if not valid_eager_tools(names):
        raise ValueError("wairu.protocol.tool_schema_eager must be a list of distinct tool names")
    return frozenset(names)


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
        fits: Callable[[list[str]], bool] | None = None,
    ):
        self.definitions = {definition.name: definition for definition in definitions}
        self._active: list[str] = []
        self._allowed = allowed
        self._fits = fits
        self._index = {}
        for definition in definitions:
            description = " ".join(definition.description[:1024].split())
            self._index[definition.name] = (
                frozenset(_WORDS.findall(definition.name.casefold())),
                frozenset(_WORDS.findall(description.casefold())),
                description[:160],
            )

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=FIND_TOOLS,
            description=(
                "Search additional tools by capability or exact name. Matching schemas become callable on the next "
                "step. The result lists active names and names that exceed the schema budget."
                if self._fits else
                "Search deferred MCP tools by capability (e.g. 'search documents') or exact tool name. "
                "Matching schemas become callable on the next step. Search again to reload older matches."
            ),
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1, "maxLength": _QUERY_LIMIT}},
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=self.search,
            idempotent=True,
            exclusive=True,
        )

    async def search(self, query: str) -> dict:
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
