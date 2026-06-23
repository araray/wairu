# src/wairu/sessions/tool_dispatch.py
"""
Tool Dispatch — Bridges wairu plugin tools to LLMCore tool-calling.

Provides the ReAct-style tool execution loop that was missing from the
original autonomous session implementation.  Converts wairu
``ToolDefinition`` objects to ``llmcore.models.Tool`` objects, detects
tool-call responses from the LLM, executes tool handlers (with
HITL approval for ``requires_approval=True`` tools), and feeds results
back to the LLM for continued reasoning.

Architecture::

    ┌──────────────┐   tools=  ┌──────────┐
    │ Autonomous   │──────────→│ LLMCore  │
    │  Session     │           │ .chat()  │
    │              │←──────────│          │
    │              │  str +    └──────────┘
    │              │  raw_resp
    │              │
    │ToolDispatcher│──execute──→ PluginTool.handler()
    │              │←──result──
    │              │
    │              │──follow-up→ LLMCore.chat()
    └──────────────┘

This module intentionally keeps the AutonomousSession clean by
encapsulating all tool-related logic here.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def convert_tools_to_llmcore(
    tool_definitions: list[Any],
) -> list[Any]:
    """Convert wairu ``ToolDefinition`` objects to ``llmcore.models.Tool``.

    Performs a lazy import of ``llmcore.models.Tool`` to avoid hard
    coupling at module level.

    Args:
        tool_definitions: List of
            :class:`~wairu.plugins.base.ToolDefinition` objects.

    Returns:
        List of ``llmcore.models.Tool`` objects suitable for passing
        to ``LLMCore.chat(tools=...)``.
    """
    from llmcore.models import Tool

    llmcore_tools: list[Tool] = []

    for td in tool_definitions:
        llmcore_tools.append(
            Tool(
                name=td.name,
                description=td.description,
                parameters=_parameters_to_json_schema(td.parameters),
            )
        )

    return llmcore_tools


def _parameters_to_json_schema(parameters: Any) -> dict[str, Any]:
    """Normalize Wairu tool parameters into an object JSON Schema."""
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}}

    if _is_object_schema(parameters):
        schema = dict(parameters)
        properties, required = _normalize_schema_properties(
            schema.get("properties", {}),
            schema.get("required", []),
        )
        schema["type"] = schema.get("type") or "object"
        schema["properties"] = properties
        if required:
            schema["required"] = required
        else:
            schema.pop("required", None)
        return schema

    properties, required = _normalize_schema_properties(parameters, [])
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return schema


def _is_object_schema(parameters: dict[str, Any]) -> bool:
    return parameters.get("type") == "object" and isinstance(parameters.get("properties"), dict)


def _normalize_schema_properties(
    raw_properties: Any,
    raw_required: Any,
) -> tuple[dict[str, Any], list[str]]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    if isinstance(raw_required, list):
        required = [str(item) for item in raw_required]

    if not isinstance(raw_properties, dict):
        return properties, list(dict.fromkeys(required))

    for param_name, param_info in raw_properties.items():
        name = str(param_name)
        if isinstance(param_info, dict):
            prop = dict(param_info)
        else:
            prop = {"type": "string", "description": str(param_info)}

        if "type" not in prop:
            prop["type"] = "string"
        if bool(prop.pop("required", False)):
            required.append(name)
        properties[name] = prop

    return properties, list(dict.fromkeys(required))


def extract_tool_calls(raw_response: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract tool-call requests from a raw LLM provider response.

    Supports the Ollama response format::

        {
          "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
              {
                "function": {
                  "name": "run_command",
                  "arguments": {"command": "ls -la", "timeout": 10}
                }
              }
            ]
          }
        }

    Also handles the OpenAI format where ``tool_calls`` live inside
    ``choices[0].message`` and ``arguments`` may be a JSON string::

        {
          "choices": [
            {
              "message": {
                "tool_calls": [
                  {
                    "id": "call_abc",
                    "function": {
                      "name": "run_command",
                      "arguments": "{\"command\": \"ls\"}"
                    }
                  }
                ]
              }
            }
          ]
        }

    Args:
        raw_response: The raw response dict from the provider,
            obtained via ``LLMCore.get_last_raw_response()``.

    Returns:
        List of normalised tool-call dicts, each with keys:
        ``name``, ``arguments`` (dict), ``id`` (str or generated).
    """
    if raw_response is None:
        return []

    # Ollama / flat format: tool_calls in top-level "message"
    message = raw_response.get("message", {})

    # OpenAI / choices format: tool_calls in choices[0].message
    if not isinstance(message, dict) or not message:
        choices = raw_response.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}

    if isinstance(message, dict):
        tool_calls_raw = message.get("tool_calls", [])
    else:
        return []

    if not tool_calls_raw:
        return []

    calls: list[dict[str, Any]] = []
    for i, tc in enumerate(tool_calls_raw):
        # Normalise from different formats
        func = tc.get("function", tc)

        name = func.get("name", "")
        arguments = func.get("arguments", {})

        # OpenAI sometimes returns arguments as a JSON string
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {"raw": arguments}

        call_id = tc.get("id", f"call_{i}")

        if name:
            calls.append(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )

    return calls


def find_tool_handler(
    tool_name: str,
    tool_definitions: list[Any],
) -> Optional[Any]:
    """Find the ``ToolDefinition`` for a given tool name.

    Args:
        tool_name: The name of the tool to find.
        tool_definitions: List of
            :class:`~wairu.plugins.base.ToolDefinition` objects.

    Returns:
        The matching ``ToolDefinition``, or ``None`` if not found.
    """
    for td in tool_definitions:
        if td.name == tool_name:
            return td
    return None


async def execute_tool(
    tool_def: Any,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Execute a tool handler and return the result.

    Calls the tool's async handler with the provided arguments.
    Catches exceptions and returns them as error results rather
    than letting them propagate.

    Args:
        tool_def: The :class:`~wairu.plugins.base.ToolDefinition`.
        arguments: Keyword arguments parsed from the LLM's tool call.

    Returns:
        Dict with ``success`` (bool), ``result`` (Any), and optionally
        ``error`` (str) keys.
    """
    try:
        result = await tool_def.handler(**arguments)
        return {
            "success": True,
            "result": result,
        }
    except TypeError as e:
        # Argument mismatch — common with LLM-generated calls
        logger.warning(
            "Tool %s argument error: %s (args: %s)",
            tool_def.name,
            e,
            arguments,
        )
        return {
            "success": False,
            "result": None,
            "error": f"Invalid arguments for {tool_def.name}: {e}",
        }
    except Exception as e:
        logger.error("Tool %s execution failed: %s", tool_def.name, e)
        return {
            "success": False,
            "result": None,
            "error": f"Tool {tool_def.name} failed: {e}",
        }


def format_tool_results_as_message(
    tool_results: list[dict[str, Any]],
) -> str:
    """Format tool execution results into a user-message string.

    This is used to feed tool results back to the LLM as a follow-up
    message.  The format is optimised for clarity with small models:
    structured plain text rather than nested JSON, with stdout/stderr
    extracted and presented verbatim for command results.

    Args:
        tool_results: List of dicts, each with ``tool_name``,
            ``call_id``, ``success``, ``result``, and optionally
            ``error``.

    Returns:
        Formatted string describing all tool results.
    """
    parts: list[str] = []

    for tr in tool_results:
        tool_name = tr.get("tool_name", "unknown")
        success = tr.get("success", False)
        result = tr.get("result")
        error = tr.get("error")

        if success:
            parts.append(f"=== {tool_name} executed successfully ===")
            result_str = _format_result_value(tool_name, result)
            parts.append(result_str)
            parts.append(f"=== end of {tool_name} output ===")
        else:
            parts.append(f"=== {tool_name} FAILED ===")
            parts.append(f"Error: {error or 'unknown error'}")
            parts.append(f"=== end of {tool_name} output ===")

        parts.append("")  # blank line separator

    parts.append(
        "Analyze the tool output above and continue working toward the goal. "
        "If you need to use more tools, call the appropriate tool. "
        "If the goal is complete, say GOAL_COMPLETE. "
        "If you need human input, say NEEDS_ESCALATION: <reason>."
    )

    return "\n".join(parts)


def _format_result_value(tool_name: str, result: Any) -> str:
    """Format a single tool result for LLM consumption.

    For command-like results (dicts with ``stdout``/``stderr``),
    extracts and presents the output as plain text.  For other
    results, serialises to compact JSON.

    Args:
        tool_name: Name of the tool that produced the result.
        result: The raw result value from the tool handler.

    Returns:
        Human-readable string representation.
    """
    if isinstance(result, dict):
        # Command-like results: extract stdout/stderr directly
        if "stdout" in result or "stderr" in result:
            lines: list[str] = []
            returncode = result.get("returncode", None)
            if returncode is not None:
                lines.append(f"Exit code: {returncode}")

            stdout = result.get("stdout", "")
            if stdout and stdout.strip():
                lines.append("--- stdout ---")
                lines.append(stdout.rstrip())
            else:
                lines.append("(no stdout output)")

            stderr = result.get("stderr", "")
            if stderr and stderr.strip():
                lines.append("--- stderr ---")
                lines.append(stderr.rstrip())

            if result.get("timed_out"):
                lines.append("WARNING: Command timed out")

            return "\n".join(lines)

        # File-like results: extract content directly
        if "content" in result and isinstance(result["content"], str):
            lines = []
            if "size" in result:
                lines.append(f"File size: {result['size']} bytes")
            lines.append("--- content ---")
            lines.append(result["content"].rstrip())
            return "\n".join(lines)

        # Generic dict result: compact JSON
        return json.dumps(result, indent=2, default=str)

    if isinstance(result, (list, tuple)):
        return json.dumps(result, indent=2, default=str)

    return str(result) if result is not None else "(no output)"


__all__ = [
    "convert_tools_to_llmcore",
    "execute_tool",
    "extract_tool_calls",
    "find_tool_handler",
    "format_tool_results_as_message",
]
