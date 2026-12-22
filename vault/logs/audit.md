# Read-Only Audit: M01, M02, M03, M04, M05, M07, M08

- **Date:** 2026-12-22
- **Scope:** Read-only audit of code, configs, tests, and module notes for `M01`, `M02`, `M03`, `M04`, `M05`, `M07`, `M08`.
- **Source-of-truth order applied:** `vault/spec/addendum.md` > `vault/spec/harness-plan.md` > `vault/spec/part1.md`.
- **HEAD audited:** `c6e743a` (note: working tree already had uncommitted edits to `AGENTS.md`, `START-HERE.md`, `vault/modules/M06.md`, `vault/spec/known-gaps.md`, `vault/spec/part1.md`, `vault/state/B.md`, plus untracked `vault/plans/M06.md`, `vault/spec/addendum.md`, and empty `vault/logs/audit.md`; none were touched by this audit).

---

## Command Output

### `python -m pytest -q` (system Python `3.12.6`)
```text
........................................................................ [ 74%]
.........................                                                [100%]
97 passed in 1.18s
```
Exit code: `0`.

### `python -m ruff check . --extend-exclude scripts` (system Python `3.12.6`)
```text
C:\Users\mohit\AppData\Local\Programs\Python\Python312\python.exe: No module named ruff
```
Exit code: `1` (`ruff` is installed in `.venv`, not in system Python on `PATH`).

### `.venv\Scripts\python.exe --version`, `pytest`, and `ruff`
```text
Python 3.12.6
........................................................................ [ 74%]
.........................                                                [100%]
97 passed in 1.89s
All checks passed!
```
Exit code: `0`.

### `.venv\Scripts\python.exe -m ruff check scripts` (confirming bare Ruff behavior)
Exit code: `1` — `Found 7 errors.` (`ISC004`, `FURB167`, `BLE001` in `scripts/gate_hook.py`; `FURB167`, 3× `PLW1510` in `scripts/vault.py`).

### Git / Secrets / Model-name checks
- `git ls-files` filtered for `(^|/)\.env|secret|\.pem$|\.key$`: no matches.
- `git log --all --full-history --stat -- '*.env*' '*secret*' '*.pem' '*.key' '*.p12'`: no matches.
- `git grep -iE '(gsk_[A-Za-z0-9]|sk-[A-Za-z0-9]{10,}|Bearer [A-Za-z0-9._-]{10,}|AKIA[0-9A-Z]{16}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)'`: no matches (`git log -S 'sk-'` matched only `task-id` in commit `386b7a8`).
- `git grep -nE 'llama|gpt-|claude|deepseek|minimax|kimi|groq|0\.05|0\.08|0\.59|0\.79|95\.0' -- backend/`: only `backend/harness/usage.py:19: usd_to_inr: float = Field(gt=0.0, default=95.0)`.

---

## Findings Table

| # | module | file and line | spec says | code does | severity | what else would break |
|---|---|---|---|---|---|---|
| 1 | M08 | `backend/harness/tools/search.py:21-29, 49, 64-78` | H5.3: "Never touches anything outside the workspace." H5.4: symlinks resolved; anything outside workspace denied. | `resolve_workspace_path` is called only on `args.path` (search root), not on each file yielded by `os.walk`. `os.walk` defaults to `followlinks=False` (skips symlinked dirs) but still yields symlinked *files*; `_is_binary` and `file_path.read_text()` follow them outside the workspace and report hits under a workspace-relative path. | must fix now | Security vulnerability: symlinked file inside workspace leaks arbitrary host files (e.g. `.env`, keys outside workspace) to the model. |
| 2 | M02 | `backend/schemas/run.py:10-18` | `part1.md` §9 (`addendum.md` does not redefine `RunResult`): `task_id: str`, `status: Literal["done", "blocked", "failed"]`, `branch: str`, `commit: str \| None = None`, `changed_files: list[str] = []`, `summary: str`, `tokens_used: int`. | `run_id: str`, `status: Literal["completed", "suspended", "failed", "cancelled"]`, `output: dict[str, Any] \| None = None`, `usage: Usage`, `steps: int = 0`, `reason: str = ""` (proposed in `ADR-A01`). | must fix now | Every downstream consumer expecting `part1.md` §9 `RunResult` (pipeline nodes, QA/Review, `M06`, `M10`, `M11`, `tests/unit/schemas/run_result.json`) breaks on field names and status values. |
| 3 | M02 | `backend/schemas/run.py:21-30` | `addendum.md` §1: `def run_agent(config: AgentConfig, inputs: BaseModel) -> BaseModel: ...`. `harness-plan.md` H5.1 & `known-gaps.md` #1: `run_agent(config, inputs, ctx)`. | Defines `RunAgentFn` Protocol with `__call__(self, config: Any, inputs: dict[str, Any], ctx: Any) -> RunResult`. Allows passing fake model/sandbox via `ctx`, but `config`/`inputs`/return types are loose/mismatched and `ctx` has no schema. No concrete `run_agent` exists yet (`M06`). | must fix now | `M06` (agent loop) and `M30` (LangGraph pipeline nodes) can diverge on `config`, `inputs`, `ctx`, and return type; type checkers won't catch mismatches. |
| 4 | M04 | `backend/schemas/events.py:24-32` | `addendum.md` §1 (overrides H5.7 & `part1.md` §11.2): `ts: str  # ISO time`; `data: dict` (no default). | Field is named `timestamp: datetime` (not `ts: str`), and `data: dict[str, Any] = Field(default_factory=dict)`. `EventKind` is `StrEnum` (same 11 values as `Literal`). | must fix now | Event writers/readers (`M20` JSONL log, `M22` replay, `M34` Postgres/API/SSE) written to `addendum.md` §1 fail validation on `ts` vs `timestamp` and ISO string vs `datetime`. |
| 5 | M04 | `backend/schemas/config.py:4-30` | `addendum.md` §1 (overrides H5.11 & `part1.md` §9): `class Limits` with defaults (`30`, `200_000`, `900`, `3`); `AgentConfig` with flat `model: str`, `escalate_to: str \| None = None`, `limits: Limits = Limits()`. | `class AgentLimits` with **no defaults**; `AgentConfig.model: ModelSelection` (`{primary, escalate_to}`, matching H5.11 YAML); `limits: AgentLimits` has **no default**. | must fix now | Any code/YAML following `addendum.md` §1 fails validation; `M06`, `M07` (`config.py`, `developer.yaml`), and `M11` must agree on one shape (flat vs nested `model`, defaults). |
| 6 | M03 / M08 | `backend/schemas/tool.py:13-21`; `backend/harness/tools/dispatcher.py:14-32` | `addendum.md` §1: `Tool.run(self, args: BaseModel, workspace: str) -> ToolResult`. `addendum.md` §3: `dispatcher.run(call, sandbox)`. `known-gaps.md` #2: `run` has no sandbox and `finish` has no output model. | Both `Tool.run` and `Dispatcher.run` take `(..., workspace: str)` only; neither accepts `sandbox` or `output_model`. (`run` and `finish` tools do not exist yet — `M10`.) | must fix now | `M06` (loop calling `dispatcher.run(call, sandbox)`) and `M10` (`run` and `finish` tools) cannot wire sandbox/output_model without either constructor injection (`known-gaps.md` #2) or updating `Dispatcher`/`Tool`. |
| 7 | M02, M03, M04 | `vault/logs/approvals-M03.md`, `approvals-M04.md`, missing `approvals-M02.md` | Module notes for `M02`, `M03`, `M04` and `AGENTS.md`: "All three approve." | `M02` has no `approvals-M02.md` (frontmatter shows A only); `approvals-M03.md` shows B only; `approvals-M04.md` shows C only. `ADR-A01`, `ADR-C1` are still `status: proposed`. | must fix now | Unapproved contract drift across all three developers (already caused #2, #3, #4, #5). |
| 8 | M05 | `vault/modules/M05.md:20`; `vault/logs/2026-12-22-A.md:45` | `M05` exit criterion: "One manual real call returns usage." | Explicitly logged as **not checked** ("requires user's API key outside CI"). Checkbox unchecked in `M05.md`, yet `status: done`. | must fix now | Real provider response schema (e.g. Groq `tool_calls`, `usage`, `finish_reason`, error payloads) is unverified against `OpenAICompatibleAdapter`. |
| 9 | M08 | `tests/unit/tools/test_read_tool.py:61-67`; `tests/unit/tools/test_search_tool.py` | H5.3: "Has unit tests and at least one security test." H8: test symlink escape. | `test_read_tool.py` catches `OSError` on `symlink_to` and silently `return`s (passes without asserting — confirmed Windows raises `[WinError 1314]`). `test_search_tool.py` has **no symlink test at all**. | must fix now | Symlink escape regressions (like #1) pass CI unnoticed on Windows dev machines. |
| 10 | M05 | `backend/harness/adapters/openai_compat.py:184-211` | H5.2: "Usage accounting: input and output tokens and cost for every call." | On malformed tool-call repair retry, the `usage` (tokens/cost) from the failed first attempt is discarded and only the second attempt's `usage` is returned. | fix later | Undercounts tokens and USD/INR cost in `M06`/`M07`/`M24` whenever repair triggers. |
| 11 | M05 | `backend/harness/adapters/openai_compat.py:155-158` | H5.2: retries on rate limits and server errors; timeout counts as failed step. | Catches `TimeoutError`, not `urllib.error.URLError` (which wraps DNS/connection errors and some `urllib` timeout paths). Also sends repair prompt as a `user` message without the assistant's malformed reply (`openai_compat.py:189-197`). | fix later | Unhandled `URLError` leaks out instead of `AdapterError`; strict chat APIs may reject or poorly respond to repair prompt. |
| 12 | M05 | `backend/harness/adapters/openai_compat.py:39-47, 72` | H5.2 & H5.9: single source of truth for pricing; malformed tool calls trigger repair. | Duplicates `_compute_cost_usd` instead of reusing `backend/harness/usage.py:calculate_call_cost`; silently returns `0.0` for missing models instead of raising `ConfigError`. Line 72 treats `arguments: null` or `""` as `{}` via `raw_args or "{}"`. | fix later | Silent `$0.00` cost reporting on typos; null/empty tool args silently pass as empty objects. |
| 13 | M04 | `tests/unit/schemas/` | `M04` exit criterion: "Example JSON validates for each." H7 P0: "each with an example JSON file." | No `.json` files in `tests/unit/schemas/` for `Event`, `StateTransition`, or `AgentConfig` (JSON payloads are inline strings in `test_events.py`, `test_state.py`, `test_config.py`). | fix later | Breaks the shared fixture pattern ("these examples are everyone's fake inputs" in `part1.md` §11.1) and future fake pipeline nodes (H5.8). |
| 14 | M04 | `backend/schemas/state.py:6-41` | H5.7 writes `waiting for tool`, `waiting for approval` and omits `retrying -> suspended`. `known-gaps.md` #9 proposes adding `retrying -> suspended`. | Uses snake_case (`waiting_for_tool`, `waiting_for_approval`, per `ADR-C1`). Matches H5.7 transition table exactly; does not yet include `retrying -> suspended` (assigned to `M20`). | fix later | `M20` must update `ALLOWED_TRANSITIONS` and accept/supersede `ADR-C1` before rate-limit retry suspension works. |
| 15 | M01 | Repo root (missing `.env.example`, `policies/`, `evals/`, `domains/`, `pyproject.toml`) | `M01` goal: H9 layout. H7 P0 & H9: keep `.env.example` current. H14 H2 / `known-gaps.md` #11: Python 3.12, pip with venv. | All `backend/*` and `tests/*` H9 dirs exist with `__init__.py`; `configs/` and `prompts/` added by `M07`. Missing `.env.example`, `policies/`, `evals/{tasks,repos,runner}/`, `domains/`, `pyproject.toml`, and `requirements*.txt`. `ci.yml:14,16` pins Python `"3.12"` and installs `ruff pytest pydantic` via `pip` (no `pyyaml`, no lockfile). | fix later | Developers may get drifted package versions (and `uv` vs `pip` mismatch); no `.env.example` to document required API key env vars; `M01` scope did not include `policies/`, `evals/`, `domains/`. |
| 16 | M01 | `.github/workflows/ci.yml:18`; no `ruff.toml`/`pyproject.toml` | `M01` goal: "Ruff (extend-exclude scripts) and pytest." | `ci.yml:18` runs `ruff check --extend-exclude scripts .` and `scripts/vault.py:273` passes `--extend-exclude scripts`. No config file sets `extend-exclude`, so bare `ruff check .` checks `scripts/` and fails with 7 errors. | fix later | Local bare `ruff check .` fails even when CI passes. |
| 17 | M07 | `configs/models.yaml`, `configs/prices.yaml`, `configs/agents/developer.yaml`; `backend/harness/config.py:42-56` | H9 / H5.11: YAML config files. `ADR-C2`: JSON-compatible YAML until `pyyaml` added. | All three `.yaml` files contain JSON syntax. `config.py` tries `import yaml` and falls back to `json.loads`. If someone edits a file using YAML block syntax without `pyyaml` installed, they get a confusing JSONDecodeError. | fix later | Contributor editing `configs/*.yaml` in normal YAML hits a misleading syntax error until `pyyaml` is added to `.venv` and `ci.yml`. |
| 18 | M07 | `backend/harness/usage.py:19`; `configs/agents/developer.yaml:2-5` | `AGENTS.md`: model names and prices live in `configs/`, never in code. `addendum.md` §1: flat `model`/`escalate_to`. | No model names or per-token prices in Python code. Only exchange-rate default `usd_to_inr: float = Field(gt=0.0, default=95.0)` is defaulted in Python (also set in `configs/prices.yaml`). `developer.yaml` uses nested `model: {primary, escalate_to}` (matches #5). | fix later | If `configs/prices.yaml` omits `usd_to_inr`, it silently uses `95.0` instead of failing clearly. |
| 19 | M07 | `backend/harness/usage.py:5` | General maintainability. | Imports private helper `_parse_config_file` from `backend.harness.config`. | fix later | Renaming/refactoring internal helper in `config.py` breaks `usage.py`. |
| 20 | M08 | `backend/harness/tools/read.py:60-66, 78-79`; `search.py:47-48` | H5.3: clear truncation notice; typed input validation. | In `read.py`, `MAX_CHARS` overwrites `MAX_LINES` `truncated_reason` when both trigger. Both `read.py` and `search.py` use `assert isinstance(args, ...)` (stripped under `python -O`). | fix later | Slightly less specific truncation message; `assert` bypassable with `-O` if tool called directly without `Dispatcher`. |
| 21 | M01–M08 | `vault/modules/M01.md`..`M08.md`; `vault/logs/approvals-M07.md` | Module exit criteria checked off when `status: done`. | All `- [ ]` exit-criterion checkboxes are still unchecked in all 7 module notes. `approvals-M07.md` records plan approval only (missing accept line, though commit `5e04cd1` accepted `M07`). | fix later | Vault state looks incomplete even for merged modules. |
| 22 | M02 | `backend/schemas/model.py:6-43` | H6 (`addendum.md` §1 keeps H6): `ToolCall`, `Usage`, `ModelReply`, `ModelAdapter`. | Exact match on class names, field names, types, defaults, and `call` signature (added `@runtime_checkable`). | fine | — |
| 23 | M03 | `backend/schemas/tool.py:6-10`; `policy.py:8-19`; `sandbox.py:6-32` | H6 / `addendum.md` §1: `ToolResult`, `Decision`, `Policy`, `ExecResult`, `Sandbox`, `CheckResult`. | Exact match on class names, field names, types, defaults, and method signatures (added `@runtime_checkable`). | fine | — |
| 24 | M05 | `backend/harness/adapters/fake.py:25-59` | H5.2: scripted fake adapter satisfying `ModelAdapter`. | Implements `FakeModelAdapter` with scripted replies, exceptions, callables, and call recording. Retry and repair tested with fake responses in `test_openai_compat_adapter.py`. | fine | — |
| 25 | M07 | `backend/harness/config.py`, `usage.py`, `prompts/developer.md` | `M07` exit criteria: "Bad config fails clearly" and "Cost shown in dollars and rupees." | Validated by passing unit tests (`test_config_loader.py`, `test_usage_cost.py`); `format_cost` outputs `$X.XXXXXX (₹Y.YYYY)`. | fine | — |
| 26 | M08 | `backend/harness/tools/path_guard.py:4-13`; `read.py:80`; `registry.py:6-41` | H5.3: `read` refuses outside-workspace paths & symlinks; new tool registered via registry. | `resolve_workspace_path` resolves target and checks `is_relative_to(root)`. `ToolRegistry` + `Dispatcher` handle new tools without modifying `Dispatcher`. | fine | End-to-end "no loop change" still needs `M06` (see "Could not check"). |
| 27 | M01 | `.gitignore:1-7`; `docker-compose.yml:7`; git history | `AGENTS.md` rule 10 & H9: no secrets in repo. | No `.env`, `.pem`, `.key`, or secret tokens committed in HEAD or history. `.gitignore` excludes `.env` and `.owner`. `docker-compose.yml` uses `${POSTGRES_PASSWORD:-harness}` (local dev default). | fine | — |

---

## Exit Criteria Check (M01, M02, M03, M04, M05, M07, M08)

| Module | Exit criterion in module note | Audit result |
|---|---|---|
| M01 | CI is green | **Not fully verified:** local `.venv` ruff (`--extend-exclude scripts`) and pytest (97 passed) pass; remote GitHub Actions CI run status was not checked; checkbox unchecked. |
| M02 | Example JSON validates for each | **Partial / mismatch:** `tool_call.json`, `usage.json`, `model_reply.json` validate and match H6. `run_result.json` validates against code's `RunResult`, **not** `part1.md` §9's `RunResult`. `run_agent` contract differs from `addendum.md` §1. Missing 3-developer approval log. |
| M03 | Example JSON validates for each | **Passes for schemas:** `tool_result.json`, `decision.json`, `exec_result.json`, `check_result.json` all validate and match H6/`addendum.md` §1. (Note `known-gaps.md` #2 on `Tool.run`; missing 3-developer approval log.) |
| M04 | Example JSON validates for each | **Fails literal check / contract mismatch:** no standalone `.json` example files exist in `tests/unit/schemas/`; `Event` (`timestamp` vs `ts`), `AgentLimits` (vs `Limits` + defaults), and `AgentConfig` (`model: ModelSelection` vs `model: str` + `escalate_to`) diverge from `addendum.md` §1. Missing 3-developer approval log. |
| M05 | Retry and repair tested with fake responses | **Passes:** `test_openai_compat_adapter.py` tests 429/5xx retry backoff, max retries, timeout, 1 repair attempt, and failed repair. |
| M05 | One manual real call returns usage | **Not done / fails:** `vault/logs/2026-12-22-A.md` explicitly records this as not checked. |
| M07 | Bad config fails clearly | **Passes:** missing file, syntax error, invalid limits, unknown model alias, missing prompt, negative price, and unknown model price all tested and raise `ConfigError`. |
| M07 | Cost shown in dollars and rupees | **Passes:** `format_cost` returns `$<usd> (₹<inr>)` and `test_usage_cost.py` asserts both symbols and values. |
| M08 | Outside-workspace paths refused | **Partial / fails for symlinked files in `search`:** `read` and `search` refuse `..` traversal and outside absolute paths via `resolve_workspace_path`, but `search` does **not** resolve/check each file yielded by `os.walk` (symlinked file escape). |
| M08 | A new tool needs no loop change | **Partial:** `ToolRegistry` + `Dispatcher` require no change to register/dispatch a new tool (tested), but no agent loop (`M06`) exists yet to confirm end-to-end. |

---

## What Could Not Be Checked (and Why)

1. **Runtime symlink escape test on Windows** (`read` and `search`): creating a symlink via `Path.symlink_to()` failed with `[WinError 1314] A required privilege is not held by the client` (Windows Developer Mode / elevated privilege required). Finding #1 was verified by code inspection of `backend/harness/tools/search.py`, not by executing a real symlink attack.
2. **Remote GitHub Actions CI (`ci.yml`, `vault-gate.yml`)**: no network access / `gh` CLI in sandbox to inspect actual PR/main workflow run results.
3. **One manual real provider API call (`M05`)**: requires a live API key and network access outside CI (per `H8` and sandbox limits).
4. **Real `_default_transport` HTTP path (`M05`)**: `test_openai_compat_adapter.py` mocks `transport`; no test exercises `urllib.request.urlopen` / `HTTPError` / socket timeout against a local test server.
5. **`docker compose config` (`M01`)**: not verified (previously reported blocked by sandbox access to Docker config in `2026-12-22-A.md`).
6. **End-to-end `run_agent` loop (`M06`), `run` and `finish` tools (`M10`), and policy engine (`M14`)**: not implemented yet, so `ctx` wiring, `sandbox`/`output_model` injection, and `.env`/`*.pem` deny rules could only be checked at the contract/dispatcher level.

---

## Suggested Fix Order (Do Not Apply Here)

1. **Reconcile and approve Round 0 contracts with all 3 developers (chore/contract PR, recorded in `vault/decisions/` and `approvals-*.md`):**
   - Resolve `RunResult` (`part1.md` §9 vs `ADR-A01`), `run_agent` (`addendum.md` §1 vs H5.1 `ctx` vs `RunAgentFn`), `Event.ts` vs `Event.timestamp`, `Limits` vs `AgentLimits` (and defaults), and `AgentConfig.model` (flat `str` + `escalate_to` vs nested `ModelSelection`).
   - Decide `known-gaps.md` #1 (`ctx` in `run_agent`) and #2 (`sandbox` for `run`, `output_model` for `finish`, aligning `addendum.md` §3 `dispatcher.run(call, sandbox)` vs `Dispatcher.run(call, workspace)`).
   - Add standalone JSON example files in `tests/unit/schemas/` for `Event`, `StateTransition`, and `AgentConfig`, and update `run_result.json` if `RunResult` changes.
2. **Fix `SearchTool` symlink escape (`M08` security bug):**
   - Validate every file yielded by `_iter_files` through `resolve_workspace_path` (or `file_path.resolve().is_relative_to(ws_root)`) before `_is_binary`/`read_text`.
   - Fix `test_read_tool.py` (don't silently return on `OSError` — mark `pytest.skip` explicitly or mock `is_symlink`/`resolve` so CI enforces it on Linux and reports skipped on unprivileged Windows) and add a symlink escape test to `test_search_tool.py`.
3. **Complete `M05` manual real call & adapter hardening:**
   - Run one manual real provider call (outside CI) and record the sanitized usage output in `vault/logs/`.
   - Accumulate `usage` across malformed tool-call repair retries, catch `urllib.error.URLError`, treat `arguments: null`/`""` properly, include assistant's malformed turn in repair prompt, and reuse `backend/harness/usage.py:calculate_call_cost` (fail clearly on unknown model price).
4. **Tighten repo tooling & hygiene (`M01`, `M07`):**
   - Add `.env.example`, `pyproject.toml` (pinning Python 3.12, dependencies, `ruff` `extend-exclude = ["scripts"]`), and decide `pyyaml` (so `configs/*.yaml` can use real YAML and `config.py` stops falling back silently).
   - Make `_parse_config_file` public in `config.py` (or share a dedicated helper) so `usage.py` does not import a private symbol.
   - Update `M01`–`M08` checkboxes, `approvals-M02.md`/`M07.md`, and `ADR-A01`/`A02`/`C1`/`C2` statuses once resolved.
5. **Defer to assigned future modules:**
   - `retrying -> suspended` transition (`M20`, `known-gaps.md` #9).
   - `.env` / `*.pem` deny rules for `read` and `search` (`M14`, `known-gaps.md` #5).
   - `read.py` truncation message merge and replacing `assert isinstance` with explicit `TypeError` (cleanup alongside `M08`/`M10`).
