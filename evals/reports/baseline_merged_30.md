# Merged Eval Report: baseline (cheap-coder / `openai/gpt-oss-20b`)

- **Slots completed:** 24/30
- **Passed slots:** 12/30
- **Median visible / rep:** 7.0
- **Median hidden / rep:** 6.0
- **Median pass / rep:** 4.0
- **H13 #2 met:** NO
- **Total attempts recorded:** 45
- **Exhausted key slots:** groq_key_3

| Task | Rep | Attempt | Key Slot | Bucket | Vis | Hid | Steps | Tokens | Cost | Time |
|---|---:|---:|---|---|---|---|---:|---:|---|---:|
| `feat-csv-escape-009` | 1 | 1 | `groq_key_1` | `model_fail` | N | N | 24 | 59350 | $0.0051 / INR 0.4814 | 561.5s |
| `feat-rate-window-005` | 1 | 2 | `groq_key_4` | `model_fail` | N | N | 25 | 67652 | $0.0057 / INR 0.5402 | 665.1s |
| `feat-retry-backoff-006` | 1 | 1 | `groq_key_3` | `model_fail` | Y | Y | 12 | 27969 | $0.0024 / INR 0.2311 | 321.1s |
| `feat-slugify-004` | 1 | 1 | `groq_key_5` | `pass` | Y | Y | 5 | 8485 | $0.0007 / INR 0.0690 | 63.4s |
| `fix-cache-003` | 1 | 1 | `groq_key_6` | `pass` | Y | Y | 6 | 10314 | $0.0009 / INR 0.0810 | 64.7s |
| `fix-discount-002` | 1 | 1 | `groq_key_7` | `pass` | Y | Y | 5 | 7780 | $0.0006 / INR 0.0613 | 64.2s |
| `fix-pagination-001` | 1 | 1 | `groq_key_8` | `pass` | Y | Y | 6 | 9849 | $0.0008 / INR 0.0807 | 64.6s |
| `fix-url-join-008` | 1 | 1 | `groq_key_1` | `model_fail` | Y | N | 25 | 58197 | $0.0053 / INR 0.5037 | 545.9s |
| `refactor-ini-parser-010` | 1 | 1 | `groq_key_2` | `model_fail` | N | N | 23 | 55362 | $0.0048 / INR 0.4601 | 574.1s |
| `refactor-pricing-007` | 1 | 1 | `groq_key_3` | `model_fail` | Y | Y | 23 | 61191 | $0.0055 / INR 0.5272 | 623.7s |
| `feat-csv-escape-009` | 2 | 1 | `groq_key_4` | `model_fail` | Y | Y | 8 | 17900 | $0.0016 / INR 0.1539 | 231.7s |
| `feat-rate-window-005` | 2 | 3 | `groq_key_1` | `infra_crash` | N | N | 0 | 0 | $0.0000 / INR 0.0000 | 12.9s |
| `feat-retry-backoff-006` | 2 | 1 | `groq_key_6` | `model_fail` | Y | Y | 11 | 25645 | $0.0022 / INR 0.2130 | 304.5s |
| `feat-slugify-004` | 2 | 1 | `groq_key_7` | `pass` | Y | Y | 5 | 8562 | $0.0007 / INR 0.0712 | 66.7s |
| `fix-cache-003` | 2 | 1 | `groq_key_8` | `pass` | Y | Y | 6 | 10318 | $0.0009 / INR 0.0811 | 65.0s |
| `fix-discount-002` | 2 | 1 | `groq_key_1` | `pass` | Y | Y | 5 | 7740 | $0.0006 / INR 0.0603 | 63.7s |
| `fix-pagination-001` | 2 | 3 | `groq_key_5` | `infra_crash` | N | N | 0 | 0 | $0.0000 / INR 0.0000 | 13.5s |
| `fix-url-join-008` | 2 | 3 | `groq_key_6` | `infra_crash` | N | N | 0 | 0 | $0.0000 / INR 0.0000 | 13.4s |
| `refactor-ini-parser-010` | 2 | 3 | `groq_key_2` | `infra_crash` | N | N | 0 | 0 | $0.0000 / INR 0.0000 | 13.3s |
| `refactor-pricing-007` | 2 | 3 | `groq_key_2` | `infra_crash` | Y | N | 0 | 0 | $0.0000 / INR 0.0000 | 11.9s |
| `feat-csv-escape-009` | 3 | 3 | `groq_key_3` | `quota_stop` | N | N | 17 | 42429 | $0.0037 / INR 0.3517 | 474.9s |
| `feat-rate-window-005` | 3 | 2 | `groq_key_4` | `pass` | Y | Y | 6 | 11440 | $0.0011 / INR 0.1014 | 65.6s |
| `feat-retry-backoff-006` | 3 | 1 | `groq_key_5` | `model_fail` | Y | Y | 11 | 25957 | $0.0023 / INR 0.2224 | 269.3s |
| `feat-slugify-004` | 3 | 1 | `groq_key_6` | `pass` | Y | Y | 5 | 8485 | $0.0007 / INR 0.0690 | 63.6s |
| `fix-cache-003` | 3 | 1 | `groq_key_7` | `pass` | Y | Y | 6 | 10298 | $0.0008 / INR 0.0800 | 64.9s |
| `fix-discount-002` | 3 | 1 | `groq_key_8` | `pass` | Y | Y | 5 | 7770 | $0.0006 / INR 0.0610 | 66.2s |
| `fix-pagination-001` | 3 | 1 | `groq_key_1` | `pass` | Y | Y | 7 | 12632 | $0.0010 / INR 0.0973 | 65.3s |
| `fix-url-join-008` | 3 | 1 | `groq_key_2` | `model_fail` | Y | Y | 24 | 53991 | $0.0049 / INR 0.4638 | 488.3s |
| `refactor-ini-parser-010` | 3 | 2 | `groq_key_5` | `model_fail` | N | N | 24 | 57612 | $0.0050 / INR 0.4717 | 603.9s |
| `refactor-pricing-007` | 3 | 1 | `groq_key_4` | `model_fail` | Y | Y | 25 | 64018 | $0.0059 / INR 0.5619 | 664.1s |