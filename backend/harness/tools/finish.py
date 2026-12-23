from pydantic import BaseModel, ValidationError

from backend.schemas.run import RunResult
from backend.schemas.tool import ToolResult


class FinishTool:
    """Signal task completion with a validated output model (H5.3, known-gap #2)."""

    name = "finish"
    description = (
        "REQUIRED to complete the task: call this tool with the structured output "
        "matching its schema. Triggers verification checks; plain text replies "
        "do not finish the task."
    )

    def __init__(self, output_model: type[BaseModel] = RunResult) -> None:
        self.input_model = output_model

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        try:
            validated = self.input_model.model_validate(args.model_dump())
        except ValidationError as exc:
            return ToolResult(ok=False, output=f"Invalid finish output: {exc}")
        return ToolResult(ok=True, output=validated.model_dump_json())
