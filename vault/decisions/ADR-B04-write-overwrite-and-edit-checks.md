# ADR-B04: Allow write overwrite only after read in the same run; harden edit
- Date: 2026-12-23
- Module: M09 (override)
- Status: proposed
## Context
In `run_fix-discount-002_15931951.jsonl` (`qwen/qwen3.8-27b`), step 5 dropped 4 leading spaces in `edit.new_text`, causing a `SyntaxError`. `EditTool` returned only `"Updated 'src/pricing.py'."` without showing the edited lines, then returned `ok=True` `"Updated"` on no-op edits (`old_text == new_text`) at steps 7, 9, and 10. When the model tried to recover by rewriting the whole file with `write` (steps 11 and 14), `WriteTool` refused because the file already existed.
## Options
1. Keep `WriteTool` strictly create-only and `EditTool` returning `"Updated '<path>'."`.
2. Track files read in the current run inside `Dispatcher` / `WriteTool`: allow `write` to overwrite an existing regular file only if it was read in this run, while keeping workspace confinement and directory protection intact. In `EditTool`, reject `old_text == new_text` and include surrounding lines (with line numbers) in success output.
## Decision and why
Option 2. It gives the model a safe recovery path after reading a file without relaxing path confinement or allowing blind overwrites, catches no-op edits immediately as errors, and makes indentation mistakes visible right after each edit.
## How to undo it
Revert the changes in `backend/harness/tools/write.py`, `backend/harness/tools/edit.py`, `backend/harness/tools/dispatcher.py`, and their unit tests in `tests/unit/tools/`.
## Commit
Pending commit.
