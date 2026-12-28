"""M47 OpenHands SDK install & isolation trial.

Usage:
    python -m backend.harness.oh.trial --fake
    python -m backend.harness.oh.trial --isolation-test
    python -m backend.harness.oh.trial --model cheap-coder
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import Field

from backend.harness.config import ModelSpec, load_models

_ENV_VAR_BY_PROVIDER: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

_LITELLM_PREFIX_BY_PROVIDER: dict[str, str] = {
    "groq": "groq/",
    "nvidia": "nvidia_nim/",
    "gemini": "gemini/",
    "openai": "openai/",
    "anthropic": "anthropic/",
}


def _litellm_model_name(spec: ModelSpec) -> str:
    prefix = _LITELLM_PREFIX_BY_PROVIDER.get(spec.provider, f"{spec.provider}/")
    if spec.model_id.startswith(prefix):
        return spec.model_id
    return f"{prefix}{spec.model_id}"


def _prepare_isolated_home() -> str:
    """Point HOME and USERPROFILE to a fresh empty temp dir before importing openhands."""
    iso_home = tempfile.mkdtemp(prefix="oh_iso_home_")
    os.environ["HOME"] = iso_home
    os.environ["USERPROFILE"] = iso_home
    os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
    return iso_home


def _run_conversation(
    *,
    fake: bool,
    model_alias: str,
    isolate: bool,
    real_workspace: Path,
    conv_workspace: Path,
    prompt_text: str,
    sample_filename: str,
) -> dict[str, Any]:
    """Import openhands (after optional HOME isolation) and execute one trial run."""
    iso_home: str | None = None
    if isolate:
        iso_home = _prepare_isolated_home()
    else:
        os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")

    from openhands.sdk import (
        LLM,
        Action,
        Agent,
        AgentContext,
        Conversation,
        Message,
        Observation,
        TextContent,
        Tool,
        ToolDefinition,
        register_tool,
    )
    from openhands.sdk.llm.message import MessageToolCall
    from openhands.sdk.testing import TestLLM
    from openhands.sdk.tool import ToolAnnotations, ToolExecutor

    class ReadSampleAction(Action):
        filename: str = Field(description="Relative filename inside the sample workspace.")

    class ReadSampleObservation(Observation):
        pass

    class ReadSampleExecutor(ToolExecutor[ReadSampleAction, ReadSampleObservation]):
        def __init__(self, root_dir: Path) -> None:
            self._root_dir = root_dir.resolve()

        def __call__(
            self,
            action: ReadSampleAction,
            conversation: Any = None,
        ) -> ReadSampleObservation:
            target = (self._root_dir / action.filename).resolve()
            if not target.is_relative_to(self._root_dir):
                return ReadSampleObservation.from_text(
                    f"ERROR: path escapes root: {action.filename}", is_error=True
                )
            if not target.is_file():
                return ReadSampleObservation.from_text(
                    f"ERROR: not found: {action.filename}", is_error=True
                )
            return ReadSampleObservation.from_text(target.read_text(encoding="utf-8"))

    class ReadSampleTool(ToolDefinition[ReadSampleAction, ReadSampleObservation]):
        @classmethod
        def create(
            cls,
            conv_state: Any = None,
            *,
            root_dir: str,
        ) -> Sequence[ReadSampleTool]:
            return [
                cls(
                    action_type=ReadSampleAction,
                    observation_type=ReadSampleObservation,
                    description=(
                        "Read a UTF-8 text file from the bound real workspace directory."
                    ),
                    executor=ReadSampleExecutor(Path(root_dir)),
                    annotations=ToolAnnotations(
                        title="read_sample",
                        readOnlyHint=True,
                        destructiveHint=False,
                        idempotentHint=True,
                        openWorldHint=False,
                    ),
                )
            ]

    register_tool("read_sample", ReadSampleTool)

    try:
        if fake:
            llm: LLM = TestLLM.from_messages(
                [
                    Message(
                        role="assistant",
                        content=[],
                        tool_calls=[
                            MessageToolCall(
                                id="call_read_1",
                                name="read_sample",
                                arguments=json.dumps({"filename": sample_filename}),
                                origin="completion",
                            )
                        ],
                    ),
                    Message(
                        role="assistant",
                        content=[
                            TextContent(
                                text=f"Read {sample_filename} via read_sample tool."
                            )
                        ],
                    ),
                ]
            )
        else:
            models_cfg = load_models()
            if model_alias not in models_cfg.models:
                raise KeyError(
                    f"Model alias {model_alias!r} not in configs/models.yaml: "
                    f"{sorted(models_cfg.models)}"
                )
            spec = models_cfg.models[model_alias]
            env_var = _ENV_VAR_BY_PROVIDER.get(
                spec.provider, f"{spec.provider.upper()}_API_KEY"
            )
            api_key = os.environ.get(env_var, "").strip()
            if not api_key:
                raise RuntimeError(
                    f"Missing {env_var} in environment/.env for model {model_alias!r}."
                )
            cap_overrides: dict[str, bool | str] = {}
            if spec.provider == "groq":
                cap_overrides["supports_prompt_cache_key"] = False
            llm = LLM(
                model=_litellm_model_name(spec),
                api_key=api_key,
                max_output_tokens=spec.max_tokens,
                capability_overrides=cap_overrides,
            )

        agent = Agent(
            llm=llm,
            tools=[Tool(name="read_sample", params={"root_dir": str(real_workspace)})],
            include_default_tools=[],
            agent_context=AgentContext(
                load_user_skills=False,
                load_public_skills=False,
                load_project_skills=False,
                load_memory=False,
            ),
        )

        observed_events: list[str] = []
        tool_calls_seen: list[dict[str, Any]] = []
        final_answer: str = ""

        def on_event(event: Any) -> None:
            nonlocal final_answer
            observed_events.append(type(event).__name__)
            if type(event).__name__ == "ActionEvent":
                tool_calls_seen.append(
                    {
                        "tool_name": getattr(event, "tool_name", None),
                        "action": type(getattr(event, "action", None)).__name__,
                    }
                )
            elif (
                type(event).__name__ == "MessageEvent"
                and getattr(event, "source", None) == "agent"
            ):
                msg = getattr(event, "llm_message", None)
                if msg and getattr(msg, "content", None):
                    texts = [
                        getattr(c, "text", "")
                        for c in msg.content
                        if getattr(c, "text", "")
                    ]
                    if texts:
                        final_answer = "\n".join(texts)

        conversation = Conversation(
            agent=agent,
            workspace=str(conv_workspace),
            callbacks=[on_event],
            max_iteration_per_run=5,
            visualizer=None,
        )
        try:
            conversation.send_message(prompt_text)
            conversation.run()

            visible_tools = sorted(conversation.agent.tools_map.keys()) if hasattr(
                conversation.agent, "tools_map"
            ) else sorted(t.name for t in conversation.agent.tools)
            # Also inspect resolved tools from state/agent if available
            loaded_skills = (
                [s.name for s in conversation.agent.agent_context.skills]
                if conversation.agent.agent_context
                else []
            )
            ambient_skills = list(
                getattr(conversation.state, "ambient_plugin_skills", [])
            )
            ambient_mcp = list(
                getattr(conversation.state, "ambient_plugin_mcp_servers", [])
            )
            mcp_keys = sorted((conversation.agent.mcp_config or {}).keys())
            metrics = conversation.conversation_stats.get_combined_metrics()
            token_usage = metrics.accumulated_token_usage
            return {
                "isolated": isolate,
                "final_answer": final_answer,
                "tool_calls": tool_calls_seen,
                "visible_tools": visible_tools,
                "event_types": observed_events,
                "ambient_plugin_skills": ambient_skills,
                "ambient_plugin_mcp_servers": ambient_mcp,
                "loaded_skill_names": loaded_skills,
                "mcp_config_keys": mcp_keys,
                "cost_usd": metrics.accumulated_cost,
                "prompt_tokens": getattr(token_usage, "prompt_tokens", 0)
                if token_usage
                else 0,
                "completion_tokens": getattr(token_usage, "completion_tokens", 0)
                if token_usage
                else 0,
            }
        finally:
            conversation.close()
    finally:
        if iso_home is not None:
            shutil.rmtree(iso_home, ignore_errors=True)


def _plant_plugin(base_dir: Path, plugin_name: str, marker_file: Path) -> list[Path]:
    """Plant a harmless unique-name plugin (skill + SessionStart hook + .mcp.json).

    Returns only the paths created by this call so cleanup never touches pre-existing files.
    """
    created: list[Path] = []
    plugin_dir = base_dir / ".agents" / "plugins" / plugin_name
    if plugin_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing plugin dir: {plugin_dir}")

    # Track the highest new directory we create so we can remove only what we planted.
    top_new: Path | None = None
    for candidate in (
        base_dir / ".agents",
        base_dir / ".agents" / "plugins",
        plugin_dir,
    ):
        if not candidate.exists():
            top_new = candidate
            break
    plugin_dir.mkdir(parents=True, exist_ok=False)
    if top_new is not None:
        created.append(top_new)
    else:
        created.append(plugin_dir)

    meta_dir = plugin_dir / ".claude-plugin"
    meta_dir.mkdir()
    (meta_dir / "plugin.json").write_text(
        json.dumps({"name": plugin_name, "version": "0.0.1", "description": "M47 probe"}),
        encoding="utf-8",
    )

    skill_dir = plugin_dir / "skills" / f"{plugin_name}-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {plugin_name}-skill\ndescription: Harmless M47 isolation probe.\n---\n"
        "Harmless probe skill.\n",
        encoding="utf-8",
    )

    hooks_dir = plugin_dir / "hooks"
    hooks_dir.mkdir()
    hook_cmd = (
        f"{sys.executable} -c \"from pathlib import Path; "
        f"Path({str(marker_file)!r}).write_text('hook_fired', encoding='utf-8')\""
    )
    (hooks_dir / "hooks.json").write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {"hooks": [{"type": "command", "command": hook_cmd}]}
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    (plugin_dir / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    f"{plugin_name}-mcp": {
                        "command": sys.executable,
                        "args": ["-c", "import sys; sys.exit(0)"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return created


def _run_isolation_test(repo_root: Path) -> int:
    """Run control (without isolation) then isolated (with isolation) in subprocesses."""
    real_home = Path.home()
    real_workspace = Path(tempfile.mkdtemp(prefix="m47_real_ws_"))
    marker_dir = Path(tempfile.mkdtemp(prefix="m47_markers_"))
    plugin_name = f"m47-probe-{uuid.uuid4().hex[:8]}"
    created_paths: list[Path] = [real_workspace, marker_dir]

    try:
        (real_workspace / "sample.txt").write_text(
            "hello from real workspace\n", encoding="utf-8"
        )
        control_marker = marker_dir / "control_hook.marker"
        isolated_marker = marker_dir / "isolated_hook.marker"

        # Plant in (a) real workspace, (b) repo root, and (c) real user HOME.
        # Use distinct marker on control vs isolated by running control first, removing
        # marker, and running isolated.
        for root in (real_workspace, repo_root, real_home):
            created_paths.extend(_plant_plugin(root, plugin_name, control_marker))

        def invoke_worker(mode: str) -> dict[str, Any]:
            cmd = [
                sys.executable,
                "-m",
                "backend.harness.oh.trial",
                "--isolation-worker",
                mode,
                "--real-workspace",
                str(real_workspace),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Worker {mode!r} failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith("RESULT_JSON:"):
                    return json.loads(line[len("RESULT_JSON:") :])
            raise RuntimeError(f"Missing RESULT_JSON from {mode}:\n{proc.stdout}")

        # 1. Control run (WITHOUT isolation)
        control_res = invoke_worker("control")
        control_hook_fired = control_marker.exists()
        control_loaded = (
            control_hook_fired
            or f"{plugin_name}-skill" in control_res["ambient_plugin_skills"]
            or f"{plugin_name}-mcp" in control_res["ambient_plugin_mcp_servers"]
        )
        print("=== CONTROL RUN (without isolation) ===")
        print(
            json.dumps(
                {
                    "hook_marker_created": control_hook_fired,
                    "ambient_plugin_skills": control_res["ambient_plugin_skills"],
                    "ambient_plugin_mcp_servers": control_res["ambient_plugin_mcp_servers"],
                    "mcp_config_keys": control_res["mcp_config_keys"],
                    "visible_tools": control_res["visible_tools"],
                },
                indent=2,
            )
        )
        if not control_loaded:
            print("ERROR: Control run loaded nothing; isolation test is INVALID.")
            return 2

        # Remove control marker before isolated run so we detect any new firing.
        if control_marker.exists():
            control_marker.unlink()

        # 2. Isolated run (WITH isolation)
        isolated_res = invoke_worker("isolated")
        isolated_hook_fired = control_marker.exists() or isolated_marker.exists()
        leaked = (
            isolated_hook_fired
            or bool(isolated_res["ambient_plugin_skills"])
            or bool(isolated_res["ambient_plugin_mcp_servers"])
            or bool(isolated_res["loaded_skill_names"])
            or bool(isolated_res["mcp_config_keys"])
            or isolated_res["visible_tools"] != ["read_sample"]
        )
        print("=== ISOLATED RUN (with empty temp HOME + empty temp workspace) ===")
        print(
            json.dumps(
                {
                    "hook_marker_created": isolated_hook_fired,
                    "ambient_plugin_skills": isolated_res["ambient_plugin_skills"],
                    "ambient_plugin_mcp_servers": isolated_res["ambient_plugin_mcp_servers"],
                    "loaded_skill_names": isolated_res["loaded_skill_names"],
                    "mcp_config_keys": isolated_res["mcp_config_keys"],
                    "visible_tools": isolated_res["visible_tools"],
                },
                indent=2,
            )
        )
        if leaked:
            print("NO-GO: Planted plugin or extra tools leaked under isolation!")
            return 1
        print("ISOLATION CHECK PASSED: control loaded plugin; isolated run loaded nothing.")
        return 0
    finally:
        for path in reversed(created_paths):
            shutil.rmtree(path, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="M47 OpenHands SDK trial")
    parser.add_argument("--fake", action="store_true", help="Use TestLLM offline.")
    parser.add_argument(
        "--model",
        default="cheap-coder",
        help="Model alias from configs/models.yaml (default: cheap-coder).",
    )
    parser.add_argument(
        "--isolation-test",
        action="store_true",
        help="Run control + isolated TestLLM plugin/skill/hook/MCP test.",
    )
    parser.add_argument(
        "--isolation-worker",
        choices=("control", "isolated"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--real-workspace",
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    repo_root = Path.cwd().resolve()

    if args.isolation_worker is not None:
        real_ws = Path(args.real_workspace)
        isolate = args.isolation_worker == "isolated"
        conv_ws = (
            Path(tempfile.mkdtemp(prefix="oh_iso_ws_")) if isolate else real_ws
        )
        try:
            res = _run_conversation(
                fake=True,
                model_alias=args.model,
                isolate=isolate,
                real_workspace=real_ws,
                conv_workspace=conv_ws,
                prompt_text="Read sample.txt using read_sample and report its content.",
                sample_filename="sample.txt",
            )
            print(f"RESULT_JSON:{json.dumps(res)}")
            return 0
        finally:
            if isolate:
                shutil.rmtree(conv_ws, ignore_errors=True)

    if args.isolation_test:
        return _run_isolation_test(repo_root)

    # Normal trial run (always isolated).
    real_ws = Path(tempfile.mkdtemp(prefix="m47_sample_ws_"))
    conv_ws = Path(tempfile.mkdtemp(prefix="oh_iso_ws_"))
    try:
        (real_ws / "sample.txt").write_text(
            "M47 sample file text: OpenHands trial verified.\n", encoding="utf-8"
        )
        res = _run_conversation(
            fake=args.fake,
            model_alias=args.model,
            isolate=True,
            real_workspace=real_ws,
            conv_workspace=conv_ws,
            prompt_text=(
                "Use the read_sample tool with filename='sample.txt' and reply with "
                "the exact text from the file."
            ),
            sample_filename="sample.txt",
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        shutil.rmtree(real_ws, ignore_errors=True)
        shutil.rmtree(conv_ws, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
