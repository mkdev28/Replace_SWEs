# ADR-B08: OpenHands SDK Install, Isolation, and Behavioral Trial (M47)

- **Status:** Proposed (Go for M48; pending human approval)
- **Date:** 2026-12-28
- **Owner:** Developer B
- **Module:** `M47`
- **Pinned versions:** `openhands-sdk==1.73.1`, `litellm==1.108.35` (universal `--generate-hashes` lock in `requirements.txt`, excluding `litellm` `1.82.7`, `1.82.8`, `1.107.0`)

## Decision
Proceed with **Go** for `M48` (`openhands-sdk==1.73.1`), under the strict workspace and `HOME` isolation pattern proven in `backend/harness/oh/trial.py` and using `capability_overrides={"supports_prompt_cache_key": False}` for Groq models.

## Answers to M47 Questions

### 1. Does it install and run on Windows? On Linux?
- **Linux (`devbox` Ubuntu 24.04 x86_64, Python 3.12.16):** Yes — installed from `requirements.txt` with `--require-hashes` into `.venv`, imported `openhands.sdk`, and passed `--fake`, `--isolation-test`, and live `cheap-coder` (`groq/openai/gpt-oss-20b`) runs.
- **Linux (`python:3.12-slim` Docker container):** Yes — `pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt` succeeded and printed `docker openhands-sdk: 1.73.1 litellm: 1.108.35`.
- **Windows:** **Not tested** on this device.

### 2. How does a run end: built-in `FinishTool` vs. our own `finish` tool, and do names clash?
- **Name clash:** Yes. `FinishTool` registers the tool name `"finish"`. If we register our own `finish` tool while `include_default_tools` contains `"FinishTool"`, `Agent` raises `ValueError: Duplicate tool names found: {'finish'}`.
- **Without `FinishTool` (`include_default_tools=[]`):**
  - If the model replies with plain text and no tool calls, the run ends (`FINISHED`) — verified in both `--fake` and live `cheap-coder` runs.
  - If we define our own `ToolDefinition` named `FinishTool` (tool name `"finish"`) with `include_default_tools=[]`, calling `"finish"` ends the run immediately (`ConversationExecutionStatus.FINISHED`, `remaining_responses=1` in `TestLLM` probe).

### 3. Exactly which tools does the model see?
- With `include_default_tools=[]` and `tools=[Tool(name="read_sample", ...)]`, `conversation.agent.tools_map.keys()` is strictly `["read_sample"]`.
- No built-in terminal, file editor, browser, or `FinishTool` is exposed.
- **Important finding from control run:** If ambient plugins/skills are loaded, OpenHands automatically adds `"invoke_skill"` to `visible_tools` (`["invoke_skill", "read_sample"]`). Under our isolation setup, `"invoke_skill"` is NOT added.

### 4. Does it load any instructions or skill files from the workspace on its own? How is isolation enforced?
- **Yes — by default, `LocalConversation._ensure_plugins_loaded()` lazily calls `load_available_plugins(work_dir=workspace, include_user=True, include_project=True)` on the first `send_message()`/`run()`**, even when `AgentContext(load_user_skills=False, load_public_skills=False, load_project_skills=False, load_memory=False)` is set!
- **Enforced isolation (public API + environment, no monkeypatching):**
  1. Set `os.environ["HOME"]` and `os.environ["USERPROFILE"]` to a fresh empty temp directory **before** importing `openhands` (verified `docker version` still works: `29.10.0`).
  2. Pass a **fresh empty temp directory outside any git repo** as `workspace` to `Conversation(...)` (never the real workspace or repo root).
  3. Bind our custom tools' executors to the real workspace path via `Tool(name=..., params={"root_dir": ...})`.
  4. Set `AgentContext(load_user_skills=False, load_public_skills=False, load_project_skills=False, load_memory=False)`.
- **Control vs. Isolated proof (`python -m backend.harness.oh.trial --isolation-test` with `TestLLM`):**
  - Planted a harmless unique-name plugin (`skill` + `SessionStart` `hooks.json` marker + `.mcp.json`) in the real workspace, repo root, and real `$HOME`.
  - **Control (without isolation):** `hook_marker_created: true`, `ambient_plugin_skills: ["m47-probe-a7c5dab1-skill"]`, `ambient_plugin_mcp_servers: ["m47-probe-a7c5dab1-mcp"]`, `visible_tools: ["invoke_skill", "read_sample"]`.
  - **Isolated (with empty temp `HOME` + empty temp `Conversation` workspace):** `hook_marker_created: false`, `ambient_plugin_skills: []`, `ambient_plugin_mcp_servers: []`, `loaded_skill_names: []`, `mcp_config_keys: []`, `visible_tools: ["read_sample"]`.

### 5. What is the documented way to stop a run from our code?
- `conversation.pause()` (and `conversation.interrupt()` / `max_iteration_per_run` / `max_budget_per_run` on `LocalConversation`).
- Verified with `TestLLM`: calling `conversation.pause()` from an `ObservationEvent` callback stopped execution after step 1 (`ConversationExecutionStatus.FINISHED`, `remaining_responses=2`).

### 6. How are events delivered to callbacks, and what types are there?
- Events are delivered synchronously to each callable in `Conversation(..., callbacks=[...])` as `Event` instances.
- Observed during trial: `SystemPromptEvent`, `MessageEvent`, `ActionEvent`, `ObservationEvent`.
- All `Event` subclasses in `openhands.sdk.event`:
  `ACPToolCallEvent`, `ActionEvent`, `AgentErrorEvent`, `Condensation`, `CondensationRequest`, `CondensationSummaryEvent`, `ConversationStateUpdateEvent`, `Event`, `HookExecutionEvent`, `InterruptEvent`, `LLMCompletionLogEvent`, `LLMConvertibleEvent`, `MessageEditEvent`, `MessageEvent`, `ObservationBaseEvent`, `ObservationEvent`, `PauseEvent`, `ReactionEvent`, `SecurityAnalysisEvent`, `StreamingDeltaEvent`, `SystemPromptEvent`, `TokenEvent`, `UserRejectObservation`.

## Provider Notes (Groq & NVIDIA)
- **Groq (`cheap-coder`, `groq/openai/gpt-oss-20b`):** `openhands-sdk==1.73.1` sends `prompt_cache_key` by default, which Groq rejects (`GroqException - property 'prompt_cache_key' is unsupported`). Passing `capability_overrides={"supports_prompt_cache_key": False}` on `LLM(...)` resolved this cleanly. Live `cheap-coder` run succeeded (`cost_usd=0.00169214`, `prompt_tokens=10806`, `completion_tokens=394`).
- **NVIDIA (`nvidia-test`, `nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b`):** Ran cleanly out of the box with `NVIDIA_API_KEY` (`final_answer="M47 sample file text: OpenHands trial verified."`, `visible_tools=["read_sample"]`, `prompt_tokens=7820`, `completion_tokens=130`, `cost_usd=0.0` reported by LiteLLM).

