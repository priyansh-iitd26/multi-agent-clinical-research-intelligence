# shared tool execution helper

# execution flow:

# Agent requests a tool
#         |
#         v
# _execute_tool()
#         |
#         v
# execute_agent_tool()
#         |
#         v
# tool_func.ainvoke()
#         |
#         v
# Inspect returned result
#         |
#         +----------------------+
#         |                      |
#    Successful result       Tool failure
#         |                      |
#         v                      v
# Return result             Raise ToolExecutionError
#         |                      |
#         v                      v
# LLM receives result       Agent node catches exception
#                                |
#                                v
#                          error_log updated

import json
from collections.abc import Mapping
from typing import Any

class ToolExecutionError(RuntimeError):
    """
    raised when an agent tool fails during execution
    """

def _extract_tool_error(result: Any) -> str | None:
    """
    detects errors returned by tools as JSON strings/dicts
    
    a tool may return an error payload instead of raising exceptions
    we inspect the result before passing it to LLM
    """

    payload = result

    if isinstance(result, str):
        stripped = result.strip()

        if stripped.lower().startswith(
            ("error:", "error executing")
        ):
            return stripped

        try:
            payload = json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            return None

    if isinstance(payload, Mapping):
        error = payload.get("error")

        if error:
            return str(error)

        if payload.get("success") is False:
            return str(
                payload.get("message") or
                "Tool returned success=False."
            )

    return None

async def execute_agent_tool(tool_call: dict, available_tools: list) -> str:
    """
    execute a tool asynchronously and propagate genuine failures

    steps:
        - find the requested tool
        - execute it using ainvoke()
        - detect exceptions and error JSON responses
        - return a successful result as a string
    """

    tool_name = tool_call.get("name", "")
    tool_args = tool_call.get("args", {})

    tool_func = next(
        (t for t in available_tools if t.name == tool_name),
        None
    )

    if tool_func is None:
        raise ToolExecutionError(
            f"Tool not found: {tool_name}"
        )

    try:
        result = await tool_func.ainvoke(tool_args)

    except Exception as e:
        raise ToolExecutionError(
            f"Tool '{tool_name}' raised an exception: {e}"
        ) from e

    # the tool might have returned an error JSON instead of raising
    error_message = _extract_tool_error(result)

    if error_message:
        raise ToolExecutionError(
            f"Tool '{tool_name}' failed: {error_message}"
        )

    if isinstance(result, str):
        return result

    return json.dumps(result, default=str)