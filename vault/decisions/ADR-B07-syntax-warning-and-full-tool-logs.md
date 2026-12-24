# ADR-B07: Python syntax warnings on edit/write and full tool results in run logs
- Date: 2026-12-24
- Module: M13 (overrides for `backend/harness/tools/edit.py`, `tests/unit/tools/test_edit_tool.py`, `tests/unit/tools/test_write_tool.py`, `tests/unit/loop/test_loop_e2e.py`, `.gitignore`)
- Status: proposed
## Context
1. In `qwen-test` (`qwen/qwen3.8-27b`) runs (`run_fix-pagination-001_532c2bf2`, `run_fix-discount-002_9686068f`, `run_fix-cache-003_3cc67916`), `edit` accepted `new_text` with stripped leading spaces, broke the Python file, and returned `ok=True` with no syntax warning.
2. `backend/harness/loop/runner.py` previously truncated every `tool_result` event's `output` to `head_chars=400, tail_chars=400`, making post-run debugging harder. Also, `.harness_logs/` was not in `.gitignore` (and 18 older `.jsonl` files are already tracked in git).
## Options
- **Fix 1:** (a) Roll back invalid Python edits, (b) auto-fix indentation, (c) keep the saved change and append a clear `ast.parse` warning (never import or execute the file).
- **Fix 2:** (a) Keep 400/400 log truncation, (b) log full `result.output` up to 100,000 characters and record `output_length` + `output_truncated: True` when capped.
## Decision and why
- **Fix 1: Option (c).** Both `EditTool` and `WriteTool` run `check_python_syntax_warning` (using `ast.parse` only) on `.py` files after saving. The change is kept (`ok=True`), never rolled back or auto-fixed. If parsing fails, a warning with error type, message, line number, and `repr(line)` is appended. If the file already failed `ast.parse` before the edit, the warning says so.
- **Fix 2: Option (b).** `runner.py` logs the full `result.output` returned by the tool (unaffected by history trimming, which operates on a copy before sending to the model). Above 100,000 chars, it truncates to 50,000 head + 50,000 tail chars and sets `output_length` and `output_truncated: True`.
- **Secret redaction note:** There is currently **no** secret redaction on `tool_result.output` (only `_sanitize_tool_args` masks matching argument key names with `"***"`).
- **`.gitignore`:** Added `.harness_logs/`. Previously tracked files in `.harness_logs/` were left untouched in git for the human to manage.
## How to undo it
Remove `check_python_syntax_warning` and its calls from `backend/harness/tools/edit.py` and `backend/harness/tools/write.py`, restore `trim_output(result.output, head_chars=400, tail_chars=400)` in `backend/harness/loop/runner.py`, remove `.harness_logs/` from `.gitignore`, and revert the added tests.
## Commit
Pending commit.
