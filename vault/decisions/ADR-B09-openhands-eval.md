# ADR-B09: Eval Tasks 1–3 Comparison (`loop: ours` vs `loop: openhands`)

- **Status:** Proposed (pending human review)
- **Date:** 2026-12-29
- **Owner:** Developer B
- **Module:** `M49`
- **Model:** `cheap-coder` (`groq/openai/gpt-oss-20b`), each task and loop run in a separate subprocess.

## Results

| Task | `ours` Pass | `ours` Steps | `ours` Tokens | `ours` Cost | `ours` Time | `openhands` Pass | `openhands` Steps | `openhands` Tokens | `openhands` Cost | `openhands` Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | PASS | 7 | 11200 | \$0.000917 (₹0.0871) | 61.84s | FAIL | 4 | 4813 | \$0.000402 (₹0.0382) | 7.71s |
| `fix-discount-002` | PASS | 8 | 12149 | \$0.000991 (₹0.0942) | 62.15s | FAIL | 3 | 3448 | \$0.000284 (₹0.0270) | 7.27s |
| `fix-cache-003` | PASS | 7 | 10748 | \$0.000877 (₹0.0833) | 61.51s | FAIL | 4 | 4914 | \$0.000409 (₹0.0389) | 8.01s |
| **Total** | **3/3 (100%)** | **22 (avg 7.3)** | **34097** | **\$0.002785 (₹0.2646)** | **185.50s** | **0/3 (0%)** | **11 (avg 3.7)** | **13175** | **\$0.001095 (₹0.1041)** | **22.99s** |

## Root Cause of `openhands` 0/3 Failure
- On all 3 tasks, `cheap-coder` called `read` with extra arguments (`line_start`/`line_end` or `depth`).
- In `loop: ours`, `ReadInput` uses Pydantic's default `extra="ignore"`, so `read` succeeds.
- In `loop: openhands`, OpenHands' `Action` base class enforces `extra="forbid"`, rejecting the call before `AdaptedToolExecutor` runs (`AgentErrorEvent`: `Extra inputs are not permitted [type=extra_forbidden]`). Two consecutive identical validation errors then triggered `repeated_error limit reached`.

## Recommendation
Per `vault/decisions/openhands-agent-loop.md` (*"We go back if: OpenHands ... does worse on eval tasks 1 to 3"*):
- Keep `configs/harness.yaml` at `loop: ours` (default).
- If the team wants to re-test `loop: openhands`, either set `extra="ignore"` on adapted `Action` subclasses (matching `ReadInput`) or update the prompt/recovery handling for `extra_forbidden` errors.

## Model 2: `nvidia-test` (`nvidia/nemotron-3.5-super-vl-120b-a12b`)

| Task | `ours` Pass | `ours` Steps | `ours` Tokens | `ours` Cost | `ours` Time | `openhands` Pass | `openhands` Steps | `openhands` Tokens | `openhands` Cost | `openhands` Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | PASS | 8 | 19385 | \$0.000000 | 11.92s | PASS | 8 | 16712 | \$0.000000 | 16.54s |
| `fix-discount-002` | PASS | 8 | 19320 | \$0.000000 | 11.60s | PASS | 8 | 16823 | \$0.000000 | 26.61s |
| `fix-cache-003` | PASS | 8 | 20499 | \$0.000000 | 13.61s | PASS | 8 | 17848 | \$0.000000 | 18.62s |
| **Total** | **3/3 (100%)** | **24 (avg 8.0)** | **59204** | **\$0.000000** | **37.13s** | **3/3 (100%)** | **24 (avg 8.0)** | **51383** | **\$0.000000** | **61.77s** |

*(Note: running `nvidia-test` also uncovered and fixed a missing `"stage": "completion", "completed_by": ...` on `EventKind.CHECKPOINT` in `backend/harness/oh/loop.py` so `evals.runner` recognizes OpenHands completion cleanly.)*
