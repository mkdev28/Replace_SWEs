from pydantic import ValidationError

from backend.harness.policy.scrub import scrub_secrets
from backend.harness.tools.path_guard import resolve_workspace_path
from backend.harness.tools.registry import ToolRegistry
from backend.harness.tools.write import WriteTool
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

        result = tool.run(parsed_args, workspace)
        if result.ok and call.name == "read":
            raw_path = getattr(parsed_args, "path", None)
            if isinstance(raw_path, str):
                try:
                    target = resolve_workspace_path(workspace, raw_path)
                except ValueError:
                    target = None
                if target is not None and target.is_file():
                    try:
                        write_tool = self._registry.get("write")
                    except KeyError:
                        write_tool = None
                    if isinstance(write_tool, WriteTool):
                        write_tool.record_read(target)
        return ToolResult(ok=result.ok, output=scrub_secrets(result.output))
