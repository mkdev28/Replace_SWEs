from pathlib import Path

from pydantic import BaseModel

from backend.harness.policy import REDACTED, scrub_secrets
from backend.harness.tools.dispatcher import Dispatcher
from backend.harness.tools.registry import ToolRegistry
from backend.schemas.model import ToolCall
from backend.schemas.tool import ToolResult


def test_scrub_secrets_redacts_common_patterns() -> None:
    sample = (
        "GROQ_API_KEY=gsk_abc1234567890xyz\n"
        "OPENAI_API_KEY=\"sk-proj-1234567890abcdef\"\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n"
        "NVIDIA: nvapi-abcdef1234567890\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----\n"
        "normal_line=hello_world"
    )
    cleaned = scrub_secrets(sample)
    assert "gsk_abc1234567890xyz" not in cleaned
    assert "sk-proj-1234567890abcdef" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert "nvapi-abcdef1234567890" not in cleaned
    assert "MIIEowIBAAKCAQEA" not in cleaned
    assert "GROQ_API_KEY=" in cleaned
    assert "normal_line=hello_world" in cleaned
    assert REDACTED in cleaned


class _SecretArgs(BaseModel):
    msg: str = ""


class _LeakyTool:
    name = "leaky"
    description = "Returns a secret in output."
    input_model = _SecretArgs

    def run(self, args: BaseModel, workspace: str) -> ToolResult:
        return ToolResult(ok=True, output="token=ghp_1234567890abcdefghij")


def test_dispatcher_scrubs_tool_output(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(_LeakyTool())
    dispatcher = Dispatcher(registry)

    res = dispatcher.run(ToolCall(id="1", name="leaky", args={}), str(tmp_path))
    assert res.ok is True
    assert "ghp_1234567890abcdefghij" not in res.output
    assert REDACTED in res.output
