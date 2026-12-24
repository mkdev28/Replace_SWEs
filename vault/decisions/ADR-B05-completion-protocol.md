# ADR-B05: Completion protocol and independent evaluation reporting
- Date: 2026-12-24
- Module: M13 (reliability corrections)
- Status: proposed
## Context
Real-model evaluation on `openai/gpt-oss-120b` showed that after editing files and passing checks, the provider could reject the final generation (HTTP 400 `tool_use_failed`, e.g. plain JSON under `tool_choice="required"` or calling nonexistent tool `"json"`). Previously, `OpenAICompatibleAdapter` returned `ModelReply(text="[rejected:<code>] failed_generation=...", tool_calls=[], stop_reason=<code>)` on repeat failure, and `runner.py` treated any non-empty `reply.text` after a file change as a valid plain-text finish summary. This produced false-success runs (`run_status="done"`) with adapter error text as the completion summary.
## Options
1. Keep the loose plain-text finish check from ADR-B03 (any non-empty text after file change + checks).
2. Require `finish` exclusively and reject all plain-text completions.
3. Keep `finish` as the normal and preferred completion mechanism; allow plain-text fallback **only** when all three conditions hold: `stop_reason == "stop"`, at least one file has changed, and all configured checks pass. Never allow provider-rejected responses or adapter error text to trigger fallback, enter conversation history as assistant messages, or emit a `done` event. Report `code_correct`, `completed_by`, and `run_status` independently.
## Decision and why
Option 3. It supersedes the loose trigger in ADR-B03 without breaking valid model-generated final summaries. It guarantees that passing checks alone never establish successful agent completion, rejected replies never masquerade as completion summaries, and evaluation reports distinguish code correctness (`true`/`false`/`unknown`), completion mechanism (`finish`/`text_fallback`/`none`), and run status (`done`/`blocked`/`failed`).

In addition, `OpenAICompatibleAdapter` now sends `tool_choice="auto"` (instead of `"required"`) for the Developer agent as well. With `"required"`, providers rejected plain-text completion replies with HTTP 400 (`Tool choice is required, but model did not call a tool`) before they could reach the loop, preventing the strictly gated `text_fallback` path from ever working and triggering follow-on malformed `json` tool calls. All other completion rules remain unchanged.
## How to undo it
Revert the `_is_rejected_reply` and `stop_reason == "stop"` checks in `backend/harness/loop/runner.py`, the `completed_by`/`code_correct`/`run_status` additions in `backend/harness/loop/first_runs.py`, the `tool_choice="auto"` change in `backend/harness/adapters/openai_compat.py`, and the corresponding prompt update in `prompts/developer.md`.
## Commit
Pending commit (with Step 6).
