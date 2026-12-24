# ADR-B06: Per-model rate-limit pacing, optional step delay, and tool-history trimming
- Date: 2026-12-24
- Module: M13 (early subset of M26/M27; overrides for `backend/harness/config.py`, `backend/harness/context/trim.py`, `tests/unit/loop/test_pacing_and_trim.py`)
- Status: proposed
## Context
Live M13 runs on Groq's on-demand tier (8,000 TPM for `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, and `qwen/qwen3.8-27b`, plus 7,000 ITPM for `qwen/qwen3.8-27b`) sent ~9,350–10,864 input tokens per task back-to-back with no pause between steps, repeatedly triggering HTTP 429 rate limits even when `--task-delay-s 60` was set between tasks.
## Options
1. Rely solely on HTTP 429 retries and manual pauses between tasks.
2. Hardcode global TPM/trim constants inside `runner.py`.
3. Put all optional per-model pacing and trimming settings in `configs/models.yaml` (validated by `ModelSpec` in `backend/harness/config.py`), pace with a shared rolling 60-second `ModelPacer` (estimate before call, replace with real usage after), support optional `--step-delay-s` taking `max(pacing_wait, step_wait)`, exclude wait time from `wall_seconds`, add a +2s buffer to `Retry-After` on 429 backup, and trim old tool result contents in a copied message list while preserving the full results in `state.messages` and JSONL logs.
## Decision and why
Option 3. No model limits or tuning numbers are hardcoded:
- `tokens_per_minute`, `input_tokens_per_minute` (missing = no pacing)
- `output_reserve_tokens` (default `256`)
- `trim_threshold_tokens` (missing = no trimming)
- `keep_recent_tool_calls` (default `3`)

Output token guess before a call is `min(max_tokens, max(output_reserve_tokens, last_output_tokens_in_run))`. If a single call still exceeds a per-minute limit even with an empty 60s window after force-trimming old tool results, the pacer raises `OversizedCallError` immediately rather than waiting forever.
## How to undo it
Remove the optional fields from `configs/models.yaml` and `backend/harness/config.py`, remove `estimate_tokens`/`trim_tool_history` from `backend/harness/context/trim.py`, remove `backend/harness/loop/pacing.py` and its wiring in `first_runs.py`/`runner.py`/`state.py`/`limits.py`, and remove `tests/unit/loop/test_pacing_and_trim.py`.
## Commit
Pending commit.
