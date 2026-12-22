from typing import Any

from backend.schemas.tool import Tool


class ToolRegistry:
    """Central registry mapping tool names to Tool implementations."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool '{name}'")
        return self._tools[name]

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def openai_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        selected = (
            [self.get(name) for name in names]
            if names is not None
            else self.list_tools()
        )
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_model.model_json_schema(),
                },
            }
            for tool in selected
        ]
