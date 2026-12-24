# M13 Handover & Parallel Debugging Guide

- **Date:** 2026-12-24
- **Branch:** `mod/M13-first-real-runs` (currently ahead 6 commits of `origin/mod/M13-first-real-runs`)
- **Owner:** B
- **Status:** `strong-planner` (`openai/gpt-oss-120b`) passed **3/3** eval tasks (visible + hidden checks), with open model/protocol quirks documented below for parallel debugging.

> **Security reminder:** Never commit or paste `GROQ_API_KEY` into code, logs, or PRs. If a key was pasted into chat during debugging, revoke and rotate it in the Groq console before sharing runs.

---

## 1. Progress Achieved

### Live results on `strong-planner` (`openai/gpt-oss-120b`, Groq)
| Task | Status | Visible | Hidden | Tokens | Cost (USD) | Cost (INR) | Time | Log |
|---|---|---|---|---:|---:|---:|---:|---|
| `fix-pagination-001` | `done` | `True` | `True` | 8,128 | \$0.001345 | ₹0.1278 | 18.58s | `.harness_logs/run_fix-pagination-001_acbcb0ec.jsonl` |
| `fix-discount-002` | `done` | `True` | `True` | 7,036 | \$0.001167 | ₹0.1109 | 7.78s | `.harness_logs/run_fix-discount-002_6e8feed0.jsonl` |
| `fix-cache-003` | `done` | `True` | `True` | 5,759 | \$0.000964 | ₹0.0916 | 13.51s | `.harness_logs/run_fix-cache-003_1a6d9e10.jsonl` |
| **Total** | **3/3** | **3/3** | **3/3** | **20,923** | **\$0.003476** | **₹0.3302** | **39.87s** | — |

### Offline test suites verified
- `pytest -q tests/unit/adapters` → `21 passed`
- `pytest -q tests/unit/loop` → `27 passed` (after `runner.py` plain-text finish tests; 48 combined with adapters)
- `pytest -q tests/unit/tools` → `27 passed`
- `ruff check` on all modified Python files → `All checks passed!`
- Config load check for `qwen-test` (`qwen/qwen3.8-27b`) → valid

---

## 2. Errors Encountered & Current State

| Error / Symptom | Root Cause | Evidence Log | Current Status |
|---|---|---|---|
| Groq HTTP 400 `tool_use_failed` (`attempted to call tool 'json'`) | Model (`openai/gpt-oss-120b`) wrote summary as plain-text JSON or called non-existent tool `"json"` instead of `"finish"`. Adapter previously raised fatal `AdapterError` on all HTTP >= 400. | `run_fix-discount-002_c2d52d7f.jsonl` | **Handled** in `openai_compat.py` (retry once, then return `tool_calls=[]` + `stop_reason`). Never rewrites `"json"` → `"finish"`. |
| Groq HTTP 400 `output_parse_failed` (`"We need to finish with finish tool..."`) | Model reasoning leaked into Groq's output parser after nudge. | `run_fix-discount-002_0b4a0b57.jsonl`, `run_fix-discount-002_e6390992.jsonl` | **Handled** in `openai_compat.py` (any HTTP 400 with `failed_generation` retries once, then returns `tool_calls=[]`). |
| Consecutive identical nudges / dropped `reply.text` | `runner.py` dropped `reply.text` when `not reply.tool_calls` and appended identical `NUDGE_MESSAGE` entries (hit `repeated_error` at 2+ nudges). | `run_fix-pagination-001_63f457fd.jsonl` | **Mitigated** in `runner.py` (`_try_plain_text_finish` runs finish policy + checks when files changed, checks configured, and `text` is non-empty). |
| Groq `tool_use_failed` with `name=functions.finish]` or `timeout_s: 100000` | Model occasionally emits malformed tool names or milliseconds instead of seconds. | `run_fix-pagination-001_acbcb0ec.jsonl`, `run_fix-cache-003_1a6d9e10.jsonl` | **Open quirk** — recovered by retry / plain-text finish check, still worth improving schema/prompt guidance. |
| Rejected call text becomes final `summary` & logs `0` tokens | On repeat HTTP 400 failure, adapter sets `reply.text = "[rejected:<code>] failed_generation=..."` and `Usage(0, 0)`. `runner.py` accepts that as non-empty text for plain-text finish. | `run_fix-pagination-001_acbcb0ec.jsonl`, `run_fix-discount-002_6e8feed0.jsonl`, `run_fix-cache-003_1a6d9e10.jsonl` | **Open quirk** — tests genuinely passed, but final summary/token accounting on the last rejected step is noisy. |
| `qwen/qwen3.8-27b` dropped 4 leading spaces in `edit.new_text` | Model output error (verified `_parse_reply` and `EditInput` preserve leading spaces; `old_text` kept 4 spaces in the same call). Caused `SyntaxError`, then no-op edits (`old_text == new_text`) returned `ok=True` `"Updated"`, then `write` refused overwrite, ending in HTTP 413 (7,000 ITPM limit). | `run_fix-discount-002_15931951.jsonl` | **Partially fixed** in `edit.py` (reject identical `old_text == new_text`, return changed lines + 2 context lines) and `write.py`/`dispatcher.py` (allow overwrite only if file was read in the same run). Not yet rerun live with `qwen-test`. |
| `no_progress` warning did not stop steps 7–10 | `count > no_progress_threshold` (2) only triggered on the 3rd repeat, only appends a `user` message (never stops), and `EditTool` returned `ok=True` so `state.clear_error()` prevented `repeated_error`. | `run_fix-discount-002_15931951.jsonl` | **Open** — `edit.py` now returns `ok=False` on identical `old_text == new_text`. |
| Groq HTTP 429 rate limit | Free/on-demand TPM/RPM exhaustion across back-to-back runs. | `run_fix-discount-002_80eb5d28.jsonl`, `run_fix-cache-003_66ea69b8.jsonl` | **Environmental** — wait for rate limit reset or run tasks one at a time. |
| Failed runs skip visible & hidden tests | `first_runs.py` only sets `visible_passed=True` and calls `_verify_hidden_tests` when `run_result.status == "done"`. | `backend/harness/loop/first_runs.py` | **By design / noted** — unchanged. |

---

## 3. File Changes Inventory

### Already committed on `mod/M13-first-real-runs` (not yet pushed)
- `741b251` — `[M13] handle Groq failed_generation errors and require tools for Developer agent`
  - `backend/harness/adapters/openai_compat.py` — handle HTTP 400 `tool_use_failed`, `output_parse_failed`, and any HTTP 400 containing `failed_generation`; retry once (`"There is no tool named json. Call finish."` for `json`), then return `tool_calls=[]` + `[rejected:<code>] failed_generation=...`; log `code` + `failed_generation` (no API keys); send `tool_choice="required"` for `# Developer Agent`.
  - `tests/unit/adapters/test_openai_compat_adapter.py` — tests for `tool_use_failed`, `output_parse_failed`, generic `failed_generation`, other HTTP 400s still raising, no secret leakage in logs, no rewriting `"json"` → `"finish"`, and `tool_choice="required"`.
  - `vault/decisions/ADR-B02-groq-tool-use-failed.md`
- Earlier unpushed commits on this branch: `66ec38c`, `7b67533`, `187d91f`, `86d400c`, `6ad12f5`, `5d0a384` (already on `mod/M13-first-real-runs`).

### Uncommitted code, config, tests, and ADRs (ready to commit & push)
- **Loop plain-text finish check:**
  - `backend/harness/loop/runner.py`
  - `tests/unit/loop/test_done_check.py`
  - `vault/decisions/ADR-B03-plain-text-finish-check.md`
- **Model & pricing config (`qwen-test`):**
  - `configs/models.yaml` (added `qwen-test` → `qwen/qwen3.8-27b`, `max_tokens: 8192`)
  - `configs/prices.yaml` (added `qwen/qwen3.8-27b`: \$0.80 in / \$4.00 out per 1M)
- **Write/Edit tool hardening (M09 override):**
  - `backend/harness/tools/edit.py`
  - `backend/harness/tools/write.py`
  - `backend/harness/tools/dispatcher.py`
  - `tests/unit/tools/test_edit_tool.py`
  - `tests/unit/tools/test_write_tool.py`
  - `vault/decisions/ADR-B04-write-overwrite-and-edit-checks.md`
- **This document:**
  - `docs/M13-handover.md`

### Modified locally — do NOT commit with the feature push unless all developers intend to
- `AGENTS.md` (local override note)
- `scripts/gate_hook.py`, `scripts/vault.py` (governance scripts — rule 6 forbids modifying these in normal module work)
- `vault/modules/M13.md` (module note — leave untouched unless human approves)
- `vault/logs/2026-12-23-B.md` (commit separately if desired, or keep with handover)
- `.harness_logs/*.jsonl` (ephemeral local run logs — keep untracked/local or share only the 3 passing summary logs if needed, after checking for secrets)

---

## 4. Open Items for Parallel Debugging
1. **Clean up rejected-call fallback text vs plain-text finish:** Prevent `[rejected:<code>] failed_generation=...` from being accepted as a valid finish `summary` (or keep it in a separate field/event rather than `ModelReply.text`).
2. **Duplicate repair wrapper:** `_ToolValidationRepairAdapter` in `backend/harness/loop/first_runs.py` now duplicates `OpenAICompatibleAdapter` for Groq HTTP 400 `tool_use_failed` / `output_parse_failed` / `failed_generation`. Only remaining unique pieces are the `timeout_s` hint and `Available tools:` list.
3. **Token accounting on rejected calls:** Rejected HTTP 400 calls currently record `0` tokens because Groq returns no `usage` object on HTTP 400.
4. **Live test `qwen-test` (`qwen/qwen3.8-27b`):** Rerun `fix-discount-002` with the new `edit.py` and `write.py` changes to see if it avoids the indentation loop and stays under Groq's 7,000 ITPM limit.
5. **Tighten `ReadInput` / `NUDGE_MESSAGE` (optional):** Models occasionally send extra fields (`depth`, `line_start`, `line_end`) to `read`, which Pydantic silently ignores.
6. **Confirm format/prompt improvements for `openai/gpt-oss-120b`:** Why it still sends `{"name": "json", ...}` and `{"name": "name=functions.finish]", ...}` even with `tool_choice="required"`.

---

## 5. Feasible Commit, Push & Teammate Handover Workflow

### Why not push straight to `main`?
Because `mod/M13-first-real-runs` contains **overrides across M05 (`adapters/`), M06 (`loop/runner.py`), M09 (`tools/`), and `configs/`**, pushing to a shared debug branch avoids breaking `main` or triggering cross-module merge conflicts while everyone experiments.

### Step A — You commit & push cleanly (only code, tests, configs, ADRs, and this doc)
```powershell
git add backend/harness/loop/runner.py tests/unit/loop/test_done_check.py vault/decisions/ADR-B03-plain-text-finish-check.md
git commit -m "[M13] run finish checks on plain-text summary after file edits"

git add configs/models.yaml configs/prices.yaml
git commit -m "[M13] add qwen-test (qwen/qwen3.8-27b) model and price config"

git add backend/harness/tools/edit.py backend/harness/tools/write.py backend/harness/tools/dispatcher.py tests/unit/tools/test_edit_tool.py tests/unit/tools/test_write_tool.py vault/decisions/ADR-B04-write-overwrite-and-edit-checks.md
git commit -m "[M13] reject no-op edits, show edit context, allow write overwrite after read"

git add docs/M13-handover.md
git commit -m "[M13] add handover and parallel debugging guide"

git push origin mod/M13-first-real-runs
```
*(If you prefer not to alter `mod/M13-first-real-runs` directly on GitHub, push to a separate debug branch instead: `git push origin mod/M13-first-real-runs:debug/M13-tool-calling-handover`.)*

Leave `AGENTS.md`, `scripts/gate_hook.py`, `scripts/vault.py`, `vault/modules/M13.md`, and `.harness_logs/` out of the push so teammates keep their clean repo rules and don't get noisy log conflicts.

### Step B — How teammates debug in parallel without hitting restrictions
1. **Sync & branch off your pushed branch** (one branch per teammate/experiment):
   ```powershell
   git fetch origin
   git checkout -b debug/M13-<name> origin/mod/M13-first-real-runs
   ```
   *(Use `origin/debug/M13-tool-calling-handover` if you pushed there instead.)*
2. **Use their own API key** in their terminal (never committed):
   ```powershell
   $env:GROQ_API_KEY = "<their-key>"
   ```
3. **Run offline tests first (fast, zero cost):**
   ```powershell
   python -m pytest -q tests/unit/adapters tests/unit/loop tests/unit/tools
   ruff check backend/harness/adapters backend/harness/loop backend/harness/tools
   ```
4. **Run single tasks one at a time** to avoid Groq HTTP 429 rate limits:
   ```powershell
   python -m backend.harness.loop.first_runs --model strong-planner --task fix-pagination-001
   python -m backend.harness.loop.first_runs --model qwen-test --task fix-discount-002
   ```
5. **Respect hard boundaries while debugging:**
   - Do **not** edit `vault/modules/`, `vault/spec/`, `scripts/`, or `AGENTS.md` unless all devs explicitly override.
   - Keep experiments isolated to their own `debug/M13-<name>` branch and record any real design choice in `vault/decisions/`.
   - When a teammate finds a cleaner fix, open a PR targeting `mod/M13-first-real-runs` (not `main`) so the team reviews and merges the winning fix before `/h-verify M13` and `/h-close M13`.
