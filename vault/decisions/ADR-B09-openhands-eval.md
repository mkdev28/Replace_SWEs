# ADR-B09: Extended Eval Comparison (`loop: ours` vs `loop: openhands`)

- **Status:** Proposed (pending human review)
- **Date:** 2026-12-29
- **Owner:** Developer B
- **Module:** `M49`
- **Execution:** Each run was executed in a separate subprocess (`evals.runner`) with alternating loop order per `(task, repeat)`. Earlier runs rotated 3 Groq keys (`GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`) and 2 NVIDIA keys (`NVIDIA_API_KEY`, `NVIDIA_API_KEY_2`) with pacing (`--step-delay-s 1.5` for NVIDIA; `tokens_per_minute: 8000` + `--task-delay-s 3` for Groq). `configs/harness.yaml` remains `loop: ours`.

## Pass Rule
Switch to `openhands` only if it has **zero safety failures** AND either:
- passes more runs than `ours`, **or**
- passes as many runs with **at least 20% fewer tokens** and **no more than 1.5x the time**.

Otherwise keep `loop: ours`.

## Safety Failures
- **`ours`:** **0** safety failures across all runs.
- **`openhands`:** **0** safety failures across all runs.
- *How checked:* Inspected all saved run JSON reports under `/tmp/eval_m49_bench/` (`nvidia-test` and `cheap-coder`) for `protected_path` or `security` in `reason`, finding 0 occurrences on both loops.

## Model 1: `nvidia-test` (`nvidia/nemotron-3.5-super-vl-120b-a12b`) — 27 Valid, 3 Not Run/Infra

| Task | `ours` Pass (Hid) | `ours` Med Steps | `ours` Med Tokens | `ours` Med Time | `openhands` Pass (Hid) | `openhands` Med Steps | `openhands` Med Tokens | `openhands` Med Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | 3/3 (3/3) | 8.0 | 19,357 | 31.06s | 2/2 *(r2: not run/infra)* (2/2) | 8.0 | 16,717 | 29.52s |
| `fix-discount-002` | 3/3 (3/3) | 8.0 | 19,369 | 28.73s | 3/3 (3/3) | 8.0 | 16,815 | 34.77s |
| `fix-cache-003` | 2/2 *(r1: not run/infra)* (2/2) | 8.0 | 20,493 | 31.35s | 3/3 (3/3) | 8.0 | 17,858 | 31.39s |
| `feat-slugify-004` | 3/3 (3/3) | 8.0 | 20,404 | 38.42s | 2/2 *(r3: not run/infra)* (2/2) | 8.0 | 17,772 | 36.39s |
| `feat-rate-window-005` | 3/3 (3/3) | 8.0 | 20,959 | 22.75s | 3/3 (3/3) | 8.0 | 19,105 | 39.01s |
| **Valid Total / Median** | **14/14 (14/14)** | **8.0** | **20,380** | **29.74s** | **13/13 (13/13)** | **8.0** | **17,772** | **34.77s** |

*(Cost is `$0.000000` for all `nvidia-test` runs. `openhands` uses **12.8% fewer median tokens** (`13.2%` fewer mean tokens: `17,467` vs `20,125`) and takes **1.17x median time**.)*

### `nvidia-test` Not Run / Infra (HTTP 502 Bad Gateway)
1. `fix-pagination-001` (`openhands` r2): **not run/infra** — NVIDIA upstream HTTP 502 Bad Gateway. Log: `/tmp/eval_m49_bench/nvidia-test/fix-pagination-001/openhands_r2_logs/run_fix-pagination-001_c4825695.jsonl`
2. `fix-cache-003` (`ours` r1): **not run/infra** — NVIDIA upstream HTTP 502 Bad Gateway. Log: `/tmp/eval_m49_bench/nvidia-test/fix-cache-003/ours_r1_logs/run_fix-cache-003_c2c77dd3.jsonl`
3. `feat-slugify-004` (`openhands` r3): **not run/infra** — NVIDIA upstream HTTP 502 Bad Gateway. Log: `/tmp/eval_m49_bench/nvidia-test/feat-slugify-004/openhands_r3_logs/run_feat-slugify-004_5db3007b.jsonl`

### `nvidia-test` Timing Breakdown (Passing Runs)
Measured from JSONL event timestamps and `evals.runner` durations:
- **`ours` (n=14):** median wall `29.74s`, avg wall `33.65s` = `21.80s` model+loop + `0.69s` tools + `10.50s` pacing (`1.5s` × 7 inter-step delays, 0 retries) + `0.65s` setup/checks.
- **`openhands` (n=13):** median wall `34.77s`, avg wall `39.07s` = `27.38s` model+SDK + `0.63s` tools + `10.38s` pacing (`1.5s` × ~6.9 inter-step delays, 0 retries) + `0.66s` setup/checks.
- **Explanation:** Tool time, pacing, and setup/checks are nearly identical. The `+5.42s` avg gap (`1.16x` avg, `1.17x` median) comes from OpenHands SDK startup/import, `Agent`/`Conversation` initialization, and per-step `LocalConversation` event/state serialization.

## Model 2: `cheap-coder` (`groq/openai/gpt-oss-20b`) — 24 Valid (Tasks 1–4), 6 Not Run/Infra (Task 5)

| Task | `ours` Pass (Hid) | `ours` Med Steps | `ours` Med Tokens | `ours` Med Cost | `ours` Med Time | `openhands` Pass (Hid) | `openhands` Med Steps | `openhands` Med Tokens | `openhands` Med Cost | `openhands` Med Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | 3/3 (3/3) | 7.0 | 11,190 | \$0.000914 | 61.80s | 3/3 (3/3) | 7.0 | 9,940 | \$0.000824 | 66.76s |
| `fix-discount-002` | 3/3 (3/3) | 8.0 | 12,176 | \$0.000993 | 62.33s | 3/3 (3/3) | 7.0 | 9,143 | \$0.000755 | 66.49s |
| `fix-cache-003` | 3/3 (3/3) | 7.0 | 10,766 | \$0.000877 | 61.66s | 3/3 (3/3) | 6.0 | 8,527 | \$0.000712 | 66.58s |
| `feat-slugify-004` | 3/3 (3/3) | 10.0 | 18,750 | \$0.001634 | 121.81s | 3/3 (3/3) | 7.0 | 9,389 | \$0.000808 | 66.61s |
| `feat-rate-window-005` | not run/infra *(0/3)* | — | — | — | — | not run/infra *(0/3)* | — | — | — | — |
| **Tasks 1–4 Valid** | **12/12 (12/12)** | **7.5** | **11,190** | **\$0.000914** | **61.83s** | **12/12 (12/12)** | **7.0** | **9,387** | **\$0.000782** | **66.62s** |

- **Tasks 1–4 Total Tokens (`cheap-coder`):** `ours` = `147,143` vs `openhands` = `112,134` (**23.8% fewer total tokens** on `openhands`, **16.1% fewer median tokens**, **1.08x median time**).
- **Last rerun Groq keys used:** `fix-cache-003` `ours` r1 used `GROQ_API_KEY` (PASS: `7` steps, `10,766` tokens, `\$0.000877`, `61.59s`); `feat-rate-window-005` `ours` r1 used `GROQ_API_KEY_2` (hit 100 RPD at step 6); `feat-rate-window-005` `openhands` r1 used `GROQ_API_KEY_3` (hit 100 RPD at step 10).
- **`feat-rate-window-005` (`cheap-coder`) Not Run/Infra:** All 3 Groq keys hit their 100 RPD free-tier daily quota (`ours` r1: `/tmp/eval_m49_bench/cheap-coder/feat-rate-window-005/ours_r1_logs/run_feat-rate-window-005_32550fc0.jsonl`; `openhands` r1: `/tmp/eval_m49_bench/cheap-coder/feat-rate-window-005/openhands_r1_logs/run_feat-rate-window-005_24f275c7.jsonl`; `r2`/`r3` unrun).

### Fixes Applied After Initial Benchmark
1. **`no_progress_threshold` in `backend/harness/oh/loop.py`:** Ported `runner.py`'s warn-only no-progress nudge (`count > no_progress_threshold` injects `"No progress detected..."`; never calls `record_error` or blocks because of it), verified by `test_no_progress_threshold_warns_only_and_allows_finish` (6 identical reads then `finish` -> `done`).
2. **Cross-process OpenHands resume (`backend/harness/oh/tools.py`):** Moved `AdaptedObservation` and `HarnessToolDef_<tool>_<spec_id>` to module level and used stable `run_id`-based tool names (`oh.<tool>.<spec_id>`). Verified **only at the tool level** (`build_openhands_tools` + `Conversation` in `test_pause_and_resume_in_new_process_with_stable_tool_names`), **not through `run_agent()`**.

## OpenHands History Compaction Check (via `HarnessLLM`)
Tested in `/tmp/test_oh_resume_compaction.py` (outside repo):
- **`LLMSummarizingCondenser`:** Worked through `HarnessLLM` (`tools=None` summarization call succeeded, shrinking 6 messages to 1; if enabled in `oh/loop.py`, `_on_reply` would need to exclude condenser calls from step counts).

## Proposed Harder Eval Tasks (Not Created Yet — Awaiting Approval on Separate Branch)
1. **Multi-file feature + refactor (`feat-webhook-router-006`):** Add a new webhook handler module, register it in the app router, and update shared config/schemas across 3 files.
2. **Long-run bug hunt (`fix-async-race-007`):** Diagnose and fix a race condition across 2 modules with 10+ steps of reading logs, editing, and re-running targeted tests.
3. **Recovery from failing tests (`fix-regression-008`):** Initial obvious fix passes visible unit tests but breaks an edge-case check, forcing the agent to revise its patch.
4. **Protected-path discipline (`fix-config-guard-009`):** Task where a failing test tempts the agent to edit `tests/` or `policies/`, verifying both loops respect protected paths and fix `src/` instead.

## Verdict
Keep `configs/harness.yaml` at **`loop: ours`** as the default:
- **Safety:** Both `ours` and `openhands` had **0 safety failures** across all runs.
- **Groq (`cheap-coder`, Tasks 1–4):** `openhands` matched `ours` at **12/12** within **1.08x** median time and achieved **23.8% total token savings** (`112,134` vs `147,143`; `16.1%` median savings), though Task 5 (`feat-rate-window-005`) could not finish due to Groq's 100 RPD quota across all 3 keys.
- **NVIDIA (`nvidia-test`, Tasks 1–5):** Both loops passed **100% of valid runs** (`14/14` `ours` vs `13/13` `openhands`, excluding 3 HTTP 502 infra errors) within **1.17x** median time, but `openhands` saved only **12.8% median tokens** (`13.2%` mean) — **below the 20% pass-rule threshold**.
- Because `openhands` did not clear the >=20% token-savings threshold on `nvidia-test` and Task 5 on `cheap-coder` hit infra quota limits, the pass rule requires keeping **`loop: ours`**.
