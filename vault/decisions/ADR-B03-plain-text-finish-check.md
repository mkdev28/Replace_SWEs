# ADR-B03: Run finish done-check on plain-text summary after file edits
- Date: 2026-12-23
- Module: M13 (override)
- Status: proposed
## Context
Open-weights models (such as `openai/gpt-oss-120b`) sometimes edit files, pass tests, and then output their final summary as plain text (or JSON text) without calling `finish`, causing the loop to nudge repeatedly or hit provider `tool_use_failed`/`output_parse_failed` errors.
## Options
1. Keep nudging on all empty-tool-call replies.
2. In `runner.py`, when a reply has non-empty `text`, no `tool_calls`, `state.changed_files` is non-empty, and `config.checks` is configured (with a `check_runner`), evaluate the `finish` policy (`ctx.policy.check`) and run `_evaluate_finish` (using `text` as `summary`). If no files changed, no checks are configured, or `text` is empty, nudge as before. Keep the `finish` tool.
## Decision and why
Option 2. It preserves the `finish` tool and its policy gate (`deny`/`ask`) as well as completion check verification, while avoiding unnecessary nudge/parse-failure loops when the model has already edited files and summarized its work.
## How to undo it
Remove `_try_plain_text_finish` and its call in `run_agent` in `backend/harness/loop/runner.py`, and remove the corresponding tests in `tests/unit/loop/test_done_check.py`.
## Commit
Pending commit.
