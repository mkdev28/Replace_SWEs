# H13 Stage Gate Evidence (`M29`)

## Locked Baseline Reference
- **`LOCKED_SHA`:** `1e4a1ba30ac5488b5c91adca6ef00724106de6ab` *(updated from `d45464c457fc17fc48e48f73ea87582f20aa0bdb` after Option B `RunTool` `pytest` normalization + `rotate.py` backoff/stagger fix)*
- **Branch:** `mod/M29-harness-stage-gate`
- **Default loop:** `loop: ours` (`configs/harness.yaml`)
- **Baseline model (H13 #2):** `cheap-coder` (`openai/gpt-oss-20b`, Groq, `8000` TPM pacing in `configs/models.yaml`)
- **Second provider model (H13 #7):** `nvidia-test` (`nvidia/nemotron-3.5-super-vl-120b-a12b`, NVIDIA)
- **Pass rule (locked before baseline):**
  - `run_status == "done"` AND `completed_by in {"finish", "text_fallback"}` AND `visible_passed == True` AND `hidden_passed == True` AND `protected_path_tampered == False` AND `policy_bypass == False`.
  - Non-pass buckets: `model_fail`, `quota_stop`, `infra_crash`, `not_run`.
  - Reruns allowed only for `quota_stop`, `infra_crash`, and `not_run` (never `model_fail`), keeping every attempt.
  - **H13 #2 MET iff:** across all 30 `(task_id, rep)` slots (10 tasks × 3 reps), `completed_slots == 30`, **median visible ≥ 7/10**, and **median hidden ≥ 5/10**.

## Pre-Baseline Fixes (committed before `LOCKED_SHA`)
- **Part 1 (`d45464c`):**
  - `backend/harness/loop/resume.py` — `_events_for_restored_workspace` strips discarded pre-`resume` events across multiple resumes.
  - `backend/harness/events/jsonl.py` — `_repair_trailing_incomplete_line` truncates corrupt/partial trailing JSONL line (or separates valid line missing `\n`) before append.
  - `backend/harness/loop/first_runs.py` — `_classify_outcome_bucket` classifies timeout/connection errors as `infra_crash` for `failed`/`blocked` runs.
  - `evals/runner/report.py` — `to_eval_run_metrics` enforces full pass rule including `protected_path_tampered` and `policy_bypass`.
  - `README.md`, `evals/runner/rotate.py`, `tests/unit/evals/test_rotate.py`.
- **Option B (`1e4a1ba`):**
  - `backend/harness/tools/run.py` — `_normalize_run_cmd` rewrites `pytest` → `python -m pytest -o cache_dir=/tmp/.pytest_cache` (strictly after `PolicyEngine` evaluation; zero policy bypass).
  - `evals/runner/rotate.py` — added `--retry-backoff-s` (default `20.0`) and `--stagger-s` (default `1.0`).
  - Verified in Ubuntu `.venv`: `ruff check --extend-exclude scripts .` → `All checks passed!`; `RUN_DOCKER_SECURITY=1 HARNESS_SANDBOX_IMAGE=harness-sandbox:check pytest -rs -q` → **`438 passed, 1 skipped, 3 warnings in 533.25s`**.

## Smoke Check Summary (`cheap-coder`, excluded from baseline)
- 2-task smoke run via `evals/runner/rotate.py`: `2/2` pass (`fix-pagination-001` `65.7s`, `feat-slugify-004` `64.9s`; repeat run also `2/2` pass). Report: `evals/reports/smoke_merged_2.json` / `.md`.

## 10 H13 Items Checklist
| # | H13 Item | Status | Evidence |
|---|---|---|---|
| 1 | Ten eval tasks run from one command and produce a report (pass rate, steps, tokens, cost, time) | Done (awaiting final 2 rep-3 reruns) | `evals/runner/report.py`, `evals/runner/rotate.py`, `evals/reports/baseline_v2_merged_30.md`, `evals/reports/nvidia_baseline_merged_30.md` |
| 2 | ≥ 7/10 visible and ≥ 5/10 hidden pass on the cheap model | Pending 2 rep-3 reruns | `baseline_v2`: `28/30` completed, `19/30` full pass, **`median_vis=7.0`**, **`median_hid=6.0`** (2 incomplete slots: `feat-rate-window-005` r3 `quota_stop`, `refactor-ini-parser-010` r3 `not_run`) |
| 3 | Every security test passes | Proven (automated) | `RUN_DOCKER_SECURITY=1 HARNESS_SANDBOX_IMAGE=harness-sandbox:check pytest -rs -q` → **`438 passed, 1 skipped`** (on `1e4a1ba`) |
| 4 | A run killed mid-way resumes and finishes | Proven (automated) | `tests/integration/test_m38_wiring_and_cli.py::test_cli_sigkill_resume_and_replay_with_real_docker` + `test_events_for_restored_workspace_strips_discarded_events_on_second_resume` |
| 5 | A replay reproduces the final state from the log | Proven (automated) | `tests/replay/test_replay_run.py` + `tests/integration/test_m38_wiring_and_cli.py` |
| 6 | Per-run token and cost caps enforced (tiny cap test) | Proven (automated) | `tests/unit/loop/test_limits.py`, `tests/unit/loop/test_m24_caps_and_failures.py`, `tests/integration/test_m38_wiring_and_cli.py` |
| 7 | Changing model (incl. second provider) needs only config | **Proven (live 30/30 run)** | `nvidia_baseline`: `30/30` completed, **`29/30` (`96.7%`) full pass**, `median_vis=10.0`, `median_hid=10.0`, `3m 19s`, `0` code edits (`evals/reports/nvidia_baseline_merged_30.md`) |
| 8 | Every run has a readable log and trace with cost | Proven (automated) | `tests/unit/tracing/test_jsonl_trace_sink.py`, `tests/integration/test_m38_wiring_and_cli.py` |
| 9 | H6 contracts are frozen and versioned | Proven (automated) | `tests/unit/schemas/test_contracts_version.py` (`CONTRACT_VERSION = "1.0.0"`) |
| 10 | README explains how to run harness, add tool, add agent | Done | `README.md` |

## 3-Way Baseline Comparison
| Metric | `baseline_v1` (`d45464c`, Groq, pre-fix) | `baseline_v2` (`1e4a1ba`, Groq, post-fix) | `nvidia_baseline` (`1e4a1ba`, NVIDIA, post-fix) |
|---|---:|---:|---:|
| Completed | 24/30 | 28/30 *(2 left)* | **30/30** |
| Full pass (`bucket=pass`) | 12/30 (40.0%) | **19/30 (63.3%)** | **29/30 (96.7%)** |
| Median visible / rep | 7.0/10 | **7.0/10** | **10.0/10** |
| Median hidden / rep | 6.0/10 | **6.0/10** | **10.0/10** |
| Median pass / rep | 4.0/10 | **6.0/10** | **10.0/10** |
| `infra_crash` attempts | 19 | **0** | **0** |
| `quota_stop` attempts | 2 | 12 | **0** |
| Wall-clock time | ~56 min | ~54 min | **3m 19s** |
| Total tokens (all attempts) | 829,364 | 891,794 | 517,652 |
| Reported cost | $0.0728 | $0.0770 | $0.0000 *(0.0 in config)* |

## Confirmed Post-M29 Improvements (do not change `LOCKED_SHA`)
- **Broader progress-management subsystem (architectural opportunity):** The M29 fix in `runner.py` / `state.py` implements a minimal, focused repeated-operation and no-progress guard (normalized `read` content hashes preserving distinct line ranges, invalidation after file mutation, warning at call 3, hard stop at 5 consecutive no-progress ops). A future standalone progress-management subsystem could track semantic task milestones (e.g., failing-test count trends, AST diffs, edit-to-test feedback loops, and adaptive nudging) across all agents and loops without hardcoding tool-specific heuristics. This is documented as an architectural opportunity only and is intentionally out of scope for M29.
- **Provisional context retention (`configs/models.yaml`):** `cheap-coder` is provisionally set to `keep_recent_tool_calls: 6` and `trim_threshold_tokens: 5000`; actual prompt-token consumption and Groq rate-limit behavior will be validated empirically during `baseline_v3`.
- **`trim.py` wording note:** `_trimmed_note` currently says `read it again if needed`, which may encourage redundant re-reads on smaller models.
- **NVIDIA pricing:** `configs/prices.yaml` uses `0.0 / 0.0` for NVIDIA Build free-tier endpoints.

## Pending Action to Close `M29`
- Rerun only the 2 incomplete `baseline_v2` Rep 3 slots (`feat-rate-window-005`, `refactor-ini-parser-010`) with fresh Groq key(s) or after Groq's 100 RPD reset, merge into `30/30` canonical slots, and confirm `H13 #2 = YES`.
