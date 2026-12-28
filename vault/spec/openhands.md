# OpenHands as the agent loop

Applies to M47, M48 and M49, and to any later module that touches the loop.

## Rules

1. Do not change anything in `backend/schemas/`, the `run_agent()` signature or `RunResult`.
2. Do not delete or edit the old loop. New code goes in `backend/harness/oh/`.
3. Only `backend/harness/oh/` imports `openhands`.
4. Read the current OpenHands SDK docs and the installed package before writing code. Never guess a class or parameter name. Docs: https://docs.openhands.dev/sdk/guides/custom-tools
5. Never give the agent OpenHands' own terminal, file editor, MCP servers or a Docker workspace. It gets our tools only.
6. Model names and prices come from `configs/`. API keys come from environment variables and never reach the sandbox.
7. Automated tests never call a real model. Use the SDK's `openhands.sdk.testing.TestLLM` for scripted replies.
8. Workspace and HOME isolation: never pass the real workspace to OpenHands' `Conversation`—pass a fresh empty temp folder outside any git repo. Set `HOME` and `USERPROFILE` to another empty temp folder before importing `openhands` (our tools stay bound to the real workspace).
