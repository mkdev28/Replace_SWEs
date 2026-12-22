# ADR-A01: RunResult and run_agent contract pending part1.md
- Date: 2026-12-22
- Module: M02
- Status: proposed
## Context
`vault/spec/part1.md` (sections 9 and 11.2, defining `RunResult` and `run_agent`) is not yet in the repository, and C's `M04` (`AgentConfig`) is in progress.
## Options
1. Block `M02` until `part1.md` and `M04` are merged.
2. Define `RunResult` (`run_id`, `status`, `output`, `usage`, `steps`, `reason`) and `RunAgentFn` (`config: Any, inputs: dict[str, Any], ctx: Any -> RunResult`) from H5.1/H5.7/H5.11 now, and tighten `config`/`ctx` types if needed when `part1.md` and `M04` merge.
## Decision and why
Option 2, so Round 0 contracts don't block Round 1 (`M05`–`M07`). Keeping `model.py` and `run.py` separate from B's and C's files also prevents merge conflicts in `backend/schemas/`.
## How to undo it
Update `backend/schemas/run.py` and `tests/unit/schemas/run_result.json` with team approval once `part1.md` lands.
## Commit
`225f89c`
