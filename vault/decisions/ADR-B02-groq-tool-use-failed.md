# ADR-B02: Handle Groq HTTP 400 failed_generation errors in OpenAICompatibleAdapter
- Date: 2026-12-23
- Module: M13 (override outside M13 plan)
- Status: proposed
## Context
During `first_runs` on `fix-discount-002` with `strong-planner` (`openai/gpt-oss-120b` on Groq), the model fixed `src/pricing.py` and passed `pytest -q`, then returned plain-text JSON instead of calling `finish`. After the loop's nudge, Groq returned HTTP 400 with `code: "tool_use_failed"` (`attempted to call tool 'json' which was not in request.tools`), and on a rerun after handling `tool_use_failed`, returned HTTP 400 with `code: "output_parse_failed"` (`failed_generation: "We need to finish with finish tool. Provide summary."`). `OpenAICompatibleAdapter._send_with_retries` treated all `status >= 400` responses as fatal `AdapterError`, aborting the run before completion checks or hidden tests ran.
## Options
1. Rewrite tool name `"json"` to `"finish"` inside the adapter.
2. Treat Groq HTTP 400 `tool_use_failed` as a fatal error and retry only in `first_runs.py`'s `_ToolValidationRepairAdapter` (which still raises on a second failure).
3. Treat Groq HTTP 400 `tool_use_failed`, `output_parse_failed`, and any HTTP 400 containing `failed_generation` as malformed tool calls (`_ToolUseFailedError`, subclass of `MalformedToolCallError`) in `OpenAICompatibleAdapter`: log `code` and `failed_generation` (never API keys) on every rejected call, retry once with `"There is no tool named json. Call finish."` for unknown tool `json` (or a message instructing the model to call a tool, `finish` if the work is done), and if the retry also fails as a malformed tool call, return an empty `ModelReply` (`tool_calls=[]`, `text="[rejected:<code>] failed_generation=..."`, `stop_reason=<code>`) so the loop nudges instead of crashing. Also send `tool_choice="required"` when the system prompt identifies the Developer agent (`# Developer Agent`) so it cannot answer in plain text. Other HTTP 400 responses still raise `AdapterError`.
## Decision and why
Option 3. Rewriting `"json"` to `"finish"` would mask model protocol errors and invent tool calls the model did not make. Handling `tool_use_failed` inside `OpenAICompatibleAdapter` keeps the repair consistent across all callers, retries once with explicit feedback, and degrades cleanly to a nudge on repeated failure while preserving existing `MalformedToolCallError` raise semantics for HTTP 200 malformed JSON.
## How to undo it
Revert the `_ToolUseFailedError` / `_parse_tool_use_failed` changes in `backend/harness/adapters/openai_compat.py` and the corresponding tests in `tests/unit/adapters/test_openai_compat_adapter.py`.
## Commit
Pending commit.
