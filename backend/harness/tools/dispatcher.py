from pydantic import ValidationError

from backend.harness.tools.registry import ToolRegistry
from backend.schemas.model import ToolCall
from backend.schemas.tool import ToolResult


class Dispatcher:
    """Validates tool arguments and dispatches calls to registered tools."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def run(self, call: ToolCall, workspace: str) -> ToolResult:
        try:
            tool = self._registry.get(call.name)
        except KeyError:
            available = ", ".join(t.name for t in self._registry.list_tools())
            return ToolResult(
                ok=False,
                output=f"Unknown tool '{call.name}'. Available tools: {available}",
            )

        try:
            parsed_args = tool.input_model.model_validate(call.args)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                output=f"Invalid arguments for '{call.name}': {exc}",
            )

        return tool.run(parsed_args, workspace)
