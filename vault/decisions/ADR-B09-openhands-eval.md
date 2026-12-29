# ADR-B09: Eval Tasks 1–3 Comparison (`loop: ours` vs `loop: openhands`)

- **Status:** Proposed (pending human review)
- **Date:** 2026-12-29
- **Owner:** Developer B
- **Module:** `M49`
- **Execution:** Each task and loop was run in a separate subprocess (`evals.runner`).

## Pass Rule
Switch to `openhands` only if it has **zero safety failures** AND either:
- passes more runs than `ours`, **or**
- passes as many runs with **at least 20% fewer tokens** and **no more than 1.5x the time**.

Otherwise keep `loop: ours`.

## Model 1: `cheap-coder` (`groq/openai/gpt-oss-20b`)

| Task | `ours` Pass | `ours` Steps | `ours` Tokens | `ours` Cost | `ours` Time | `openhands` Pass | `openhands` Steps | `openhands` Tokens | `openhands` Cost | `openhands` Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | PASS | 7 | 11191 | \$0.000914 (₹0.0868) | 62.14s | PASS | 7 | 9941 | \$0.000824 (₹0.0783) | 66.64s |
| `fix-discount-002` | PASS | 8 | 12154 | \$0.000993 (₹0.0943) | 62.07s | PASS | 7 | 8644 | \$0.000727 (₹0.0690) | 66.35s |
| `fix-cache-003` | PASS | 7 | 10762 | \$0.000880 (₹0.0836) | 61.49s | PASS | 6 | 8502 | \$0.000706 (₹0.0671) | 66.11s |
| **Total** | **3/3 (100%)** | **22 (avg 7.3)** | **34107** | **\$0.002787 (₹0.2647)** | **185.70s** | **3/3 (100%)** | **20 (avg 6.7)** | **27087** | **\$0.002257 (₹0.2144)** | **199.10s** |

*(Prior 0/3 failure on `openhands` was resolved by subclassing `Action` with `extra="ignore"` to match `ReadInput`, so extra arguments like `line_start`/`line_end` no longer trigger `extra_forbidden` rejections.)*

## Model 2: `nvidia-test` (`nvidia/nemotron-3.5-super-vl-120b-a12b`)

| Task | `ours` Pass | `ours` Steps | `ours` Tokens | `ours` Cost | `ours` Time | `openhands` Pass | `openhands` Steps | `openhands` Tokens | `openhands` Cost | `openhands` Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fix-pagination-001` | PASS | 8 | 19386 | \$0.000000 | 14.76s | PASS | 8 | 16706 | \$0.000000 | 17.58s |
| `fix-discount-002` | PASS | 8 | 19326 | \$0.000000 | 17.40s | PASS | 8 | 16797 | \$0.000000 | 81.12s |
| `fix-cache-003` | PASS | 7 | 17018 | \$0.000000 | 10.32s | PASS | 8 | 17869 | \$0.000000 | 18.12s |
| **Total** | **3/3 (100%)** | **23 (avg 7.7)** | **55730** | **\$0.000000** | **42.48s** | **3/3 (100%)** | **24 (avg 8.0)** | **51372** | **\$0.000000** | **116.82s** |

## Decision
- Both loops now achieve **3/3 (100%)** on both `cheap-coder` and `nvidia-test`, with `openhands` using fewer tokens on both models (27,087 vs 34,107 on `cheap-coder`; 51,372 vs 55,730 on `nvidia-test`) while `ours` is faster in wall time.
- Keep `configs/harness.yaml` at `loop: ours` as the default for now.
