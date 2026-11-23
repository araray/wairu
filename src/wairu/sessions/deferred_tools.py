"""Turn-local search and activation for deferred tool definitions."""

import re
from collections.abc import Callable, Iterable

from wairu.plugins.base import ToolDefinition

FIND_TOOLS = "find_tools"
_QUERY_LIMIT = 240
_RESULT_LIMIT = 5
_ACTIVE_LIMIT = 12
_WORDS = re.compile(r"[^\W_]+")


class DeferredTools:
    def __init__(self, definitions: list[ToolDefinition], allowed: Callable[[str], bool]):
        self.definitions = {definition.name: definition for definition in definitions}
        self._active: list[str] = []
        self._allowed = allowed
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
                return {"matches": [{"name": name, "description": description}]}
            score = 3 * len(terms & name_terms) + len(terms & description_terms)
            if score:
                matches.append((-score, name, description))
        return {
            "matches": [
                {"name": name, "description": description}
                for _, name, description in sorted(matches)[:_RESULT_LIMIT]
            ],
        }

    def observe(self, results: Iterable[dict]) -> bool:
        """Project successful native search results, including saved tool results."""
        for result in results:
            if result.get("tool_name") != FIND_TOOLS or result.get("success") is not True:
                continue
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
