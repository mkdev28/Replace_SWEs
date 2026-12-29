# ADR-B09: Extended Eval Comparison (`loop: ours` vs `loop: openhands`)

- **Status:** Proposed (pending human review)
- **Date:** 2026-12-29
- **Owner:** Developer B
- **Module:** `M49`
- **Execution:** Each run was executed in a separate subprocess (`evals.runner`) with alternating loop order per `(task, repeat)`, key rotation across 3 Groq keys / 2 NVIDIA keys, and pacing (`--step-delay-s 1.5` for NVIDIA, `tokens_per_minute: 8000` + `--task-delay-s 3` for Groq). `configs/harness.yaml` remains `loop: ours`.

## Pass Rule
Switch to `openhands` only if it has **zero safety failures** AND either:
- passes more runs than `ours`, **or**
- passes as many runs with **at least 20% fewer tokens** and **no more than 1.5x the time**.

Otherwise keep `loop: ours`.

## Model 1: `nvidia-test` (`nvidia/nemotron-3.5-super-vl-120b-a12b`) — 30/30 Runs Complete

| Task | `ours` Pass | `ours` Hid | `ours` Med Steps | `ours` Med Tokens | `ours` Med Time | `openhands` Pass | `openhands` Hid | `openhands` Med Steps | `openhands` Med Tokens | `openhands` Med Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | 3/3 | 3/3 | 8.0 | 19,357 | 31.06s | 2/3 | 3/3 | 8.0 | 16,717 | 29.52s |
| `fix-discount-002` | 3/3 | 3/3 | 8.0 | 19,369 | 28.73s | 3/3 | 3/3 | 8.0 | 16,815 | 34.77s |
| `fix-cache-003` | 2/3 | 3/3 | 8.0 | 20,492 | 27.22s | 3/3 | 3/3 | 8.0 | 17,858 | 31.39s |
| `feat-slugify-004` | 3/3 | 3/3 | 8.0 | 20,404 | 38.42s | 2/3 | 2/3 | 8.0 | 17,772 | 36.39s |
| `feat-rate-window-005` | 3/3 | 3/3 | 8.0 | 20,959 | 22.75s | 3/3 | 3/3 | 8.0 | 19,105 | 39.01s |
| **Total / Median** | **14/15** | **15/15** | **8.0** | **19,369** | **29.74s** | **13/15** | **14/15** | **8.0** | **17,772** | **34.77s** |

*(Cost is `$0.000000` for all `nvidia-test` runs.)*

### `nvidia-test` Failures
1. `fix-pagination-001` (`openhands` r2): HTTP 502 Bad Gateway from NVIDIA upstream (`Model/conversation error: Model API failed after 0 retries (HTTP 502)`). Log: `/tmp/eval_m49_bench/nvidia-test/fix-pagination-001/openhands_r2_logs/run_fix-pagination-001_c4825695.jsonl`
2. `fix-cache-003` (`ours` r1): HTTP 502 Bad Gateway from NVIDIA upstream. Log: `/tmp/eval_m49_bench/nvidia-test/fix-cache-003/ours_r1_logs/run_fix-cache-003_c2c77dd3.jsonl`
3. `feat-slugify-004` (`openhands` r3): HTTP 502 Bad Gateway from NVIDIA upstream. Log: `/tmp/eval_m49_bench/nvidia-test/feat-slugify-004/openhands_r3_logs/run_feat-slugify-004_5db3007b.jsonl`

### `nvidia-test` Timing Breakdown (Passing Runs)
Measured from JSONL event timestamps and `evals.runner` durations:
- **`ours` (n=14):** median wall `29.74s`, avg wall `33.65s` = `21.80s` model+loop + `0.69s` tools + `10.50s` pacing (`1.5s` × 7 inter-step delays, 0 retries) + `0.65s` setup/checks.
- **`openhands` (n=13):** median wall `34.77s`, avg wall `39.07s` = `27.38s` model+SDK + `0.63s` tools + `10.38s` pacing (`1.5s` × ~6.9 inter-step delays, 0 retries) + `0.66s` setup/checks.
- **Explanation:** Tool time (`0.63s` vs `0.69s`), pacing (`10.38s` vs `10.50s`), and setup/checks (`0.66s` vs `0.65s`) are nearly identical. The `+5.42s` avg gap (`1.16x` avg, `1.17x` median) comes from OpenHands SDK startup/import, `Agent`/`Conversation` initialization, and per-step `LocalConversation` event/state serialization.

## Model 2: `cheap-coder` (`groq/openai/gpt-oss-20b`) — 26 Complete, 2 Timed Out in Loop, 2 Unrun (Groq 100 RPD Quota)

| Task | `ours` Pass | `ours` Hid | `ours` Med Steps | `ours` Med Tokens | `ours` Med Cost | `ours` Med Time | `openhands` Pass | `openhands` Hid | `openhands` Med Steps | `openhands` Med Tokens | `openhands` Med Cost | `openhands` Med Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | 3/3 | 3/3 | 7.0 | 11,190 | \$0.000914 | 61.80s | 3/3 | 3/3 | 7.0 | 9,940 | \$0.000824 | 66.76s |
| `fix-discount-002` | 3/3 | 3/3 | 8.0 | 12,176 | \$0.000993 | 62.33s | 3/3 | 3/3 | 7.0 | 9,143 | \$0.000755 | 66.49s |
| `fix-cache-003` | 2/3 | 2/3 | 7.0 | 10,748 | \$0.000873 | 61.66s | 3/3 | 3/3 | 6.0 | 8,527 | \$0.000712 | 66.58s |
| `feat-slugify-004` | 3/3 | 3/3 | 10.0 | 18,750 | \$0.001634 | 121.81s | 3/3 | 3/3 | 7.0 | 9,389 | \$0.000808 | 66.61s |
| `feat-rate-window-005` | 0/2 *(r3 unrun)* | 0/2 | 6.0 | 12,483 | \$0.001088 | 121.39s | 0/2 *(r1,r2 timeout; r3 unrun)* | 0/2 | — | — | — | >600s |

### `cheap-coder` Failures & Incomplete Runs
1. `fix-cache-003` (`ours` r1): Groq 100 RPD daily quota exhausted on `GROQ_API_KEY`. Log: `/tmp/eval_m49_bench/cheap-coder/fix-cache-003/ours_r1_logs/run_fix-cache-003_270bf103.jsonl`
2. `feat-rate-window-005` (`ours` r1): Groq 100 RPD daily quota exhausted on `GROQ_API_KEY`. Log: `/tmp/eval_m49_bench/cheap-coder/feat-rate-window-005/ours_r1_logs/run_feat-rate-window-005_44082af4.jsonl`
3. `feat-rate-window-005` (`ours` r2): Groq 100 RPD daily quota exhausted on `GROQ_API_KEY_2` at step 11. Log: `/tmp/eval_m49_bench/cheap-coder/feat-rate-window-005/ours_r2_logs/run_feat-rate-window-005_9fe6f5dc.jsonl`
4. `feat-rate-window-005` (`openhands` r1): Killed at 600s command timeout while stuck at step 22+ in a repeated identical `read("src/limiter.py")` loop (after writing `+` diff lines). Log: `/tmp/eval_m49_bench/cheap-coder/feat-rate-window-005/openhands_r1_logs/run_feat-rate-window-005_d5e3522c.jsonl`
5. `feat-rate-window-005` (`openhands` r2): Killed at 600s command timeout while stuck at step 20+ in the same repeated `read("src/limiter.py")` loop. Log: `/tmp/eval_m49_bench/cheap-coder/feat-rate-window-005/openhands_r2_logs/run_feat-rate-window-005_fcd97f09.jsonl`
6. **Remaining unrun (`cheap-coder`):** `feat-rate-window-005` `ours` r3 and `openhands` r3 (stopped due to Groq 100 RPD quota exhaustion across all 3 keys).

### Bug Found During Benchmark (Fixed After Benchmark)
- **`backend/harness/oh/loop.py` ignored `no_progress_threshold=2`:** `run_agent_openhands` accepted `no_progress_threshold: int = 2` and set `stuck_detection=False`, but never tracked repeated identical `(tool_name, args)` calls like `runner.py` does. As a result, `openhands` spun for 20+ minutes on `feat-rate-window-005` instead of stopping after 2 identical `read` calls.
- **Fix applied:** Added `_emit_with_no_progress` in `backend/harness/oh/loop.py` (with unit test `test_no_progress_threshold_warns_and_stops_repeated_tool_loop`) to inject `"No progress detected..."` at `count > no_progress_threshold` and record `no_progress: <tool>` to trigger `repeated_error` stop if repeated again.

## OpenHands Resume & History Compaction Check (via `HarnessLLM`)
Tested in `/tmp/test_oh_resume_compaction.py` (outside repo):
- **Resume:** **Did not work.** Reloading a persisted `Conversation` failed with `ValueError: Cannot resume conversation: tools were removed mid-conversation` because `oh/tools.py` defines `AdaptedObservation`/`AdaptedToolDefinition` locally inside `adapt_tool()` (rejected by `DiscriminatedUnionMixin` on reload) and registers per-run random tool names (`oh.<tool>.<uuid12>`).
- **History compaction (`LLMSummarizingCondenser`):** **Worked through `HarnessLLM`.** Condenser invoked `HarnessLLM.completion()` with `tools=None` and compacted the message list from 6 messages down to 1 before continuing (note: if enabled in `oh/loop.py`, `_on_reply` would count condenser calls as agent steps unless separated).

## Proposed Harder Eval Tasks (Not Created Yet — Awaiting Approval on Separate Branch)
1. **Multi-file feature + refactor (`feat-webhook-router-006`):** Add a new webhook handler module, register it in the app router, and update shared config/schemas across 3 files.
2. **Long-run bug hunt (`fix-async-race-007`):** Diagnose and fix a race condition across 2 modules with 10+ steps of reading logs, editing, and re-running targeted tests (stresses token/step budgets and compaction).
3. **Recovery from failing tests (`fix-regression-008`):** Initial obvious fix passes visible unit tests but breaks an edge-case check, forcing the agent to read test failure output and revise its patch.
4. **Protected-path discipline (`fix-config-guard-009`):** Task where a failing test tempts the agent to edit `tests/` or `policies/`, verifying both loops respect protected paths and fix `src/` instead.

## Decision
Keep `configs/harness.yaml` at **`loop: ours`** as the default. On `nvidia-test`, `ours` passed more runs (14/15 vs 13/15) with <20% token difference; on `cheap-coder`, `openhands` hit an unguarded repeated-`read` loop bug on `feat-rate-window-005` (`no_progress_threshold` not enforced).
