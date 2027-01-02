# Merged Eval Report: baseline_v2 (cheap-coder / `openai/gpt-oss-20b`)

- **Slots completed:** 28/30
- **Passed slots:** 19/30
- **Median visible / rep:** 7.0
- **Median hidden / rep:** 6.0
- **Median pass / rep:** 6.0
- **H13 #2 met:** NO
- **Total attempts recorded:** 41
- **Exhausted key slots:** groq_key_1, groq_key_2, groq_key_3, groq_key_4, groq_key_5, groq_key_6, groq_key_7, groq_key_8

| Task | Rep | Attempt | Key Slot | Bucket | Vis | Hid | Steps | Tokens | Cost | Time |
|---|---:|---:|---|---|---|---|---:|---:|---|---:|
| `feat-csv-escape-009` | 1 | 3 | `groq_key_4` | `model_fail` | N | N | 25 | 65953 | $0.0055 / INR 0.5245 | 662.3s |
| `feat-rate-window-005` | 1 | 2 | `groq_key_6` | `model_fail` | N | N | 25 | 65257 | $0.0054 / INR 0.5150 | 662.5s |
| `feat-retry-backoff-006` | 1 | 1 | `groq_key_3` | `pass` | Y | Y | 7 | 14006 | $0.0012 / INR 0.1118 | 122.4s |
| `feat-slugify-004` | 1 | 1 | `groq_key_4` | `pass` | Y | Y | 5 | 8445 | $0.0007 / INR 0.0707 | 61.6s |
| `fix-cache-003` | 1 | 1 | `groq_key_5` | `pass` | Y | Y | 6 | 10168 | $0.0008 / INR 0.0792 | 62.2s |
| `fix-discount-002` | 1 | 1 | `groq_key_6` | `pass` | Y | Y | 5 | 7641 | $0.0006 / INR 0.0602 | 61.5s |
| `fix-pagination-001` | 1 | 1 | `groq_key_7` | `pass` | Y | Y | 6 | 9730 | $0.0008 / INR 0.0801 | 62.4s |
| `fix-url-join-008` | 1 | 1 | `groq_key_8` | `model_fail` | Y | N | 5 | 8708 | $0.0008 / INR 0.0782 | 61.8s |
| `refactor-ini-parser-010` | 1 | 3 | `groq_key_5` | `model_fail` | N | N | 25 | 62185 | $0.0053 / INR 0.5038 | 602.3s |
| `refactor-pricing-007` | 1 | 1 | `groq_key_7` | `pass` | Y | Y | 6 | 13354 | $0.0012 / INR 0.1187 | 121.6s |
| `feat-csv-escape-009` | 2 | 1 | `groq_key_8` | `pass` | Y | Y | 7 | 14781 | $0.0014 / INR 0.1305 | 122.0s |
| `feat-rate-window-005` | 2 | 2 | `groq_key_7` | `model_fail` | N | N | 25 | 64956 | $0.0055 / INR 0.5216 | 603.5s |
| `feat-retry-backoff-006` | 2 | 1 | `groq_key_5` | `pass` | Y | Y | 7 | 14030 | $0.0012 / INR 0.1125 | 121.7s |
| `feat-slugify-004` | 2 | 1 | `groq_key_6` | `pass` | Y | Y | 5 | 8368 | $0.0007 / INR 0.0684 | 61.8s |
| `fix-cache-003` | 2 | 1 | `groq_key_8` | `pass` | Y | Y | 6 | 10209 | $0.0009 / INR 0.0808 | 62.5s |
| `fix-discount-002` | 2 | 2 | `groq_key_6` | `pass` | Y | Y | 5 | 7641 | $0.0006 / INR 0.0602 | 61.8s |
| `fix-pagination-001` | 2 | 1 | `groq_key_7` | `pass` | Y | Y | 6 | 9689 | $0.0008 / INR 0.0790 | 62.1s |
| `fix-url-join-008` | 2 | 1 | `groq_key_8` | `model_fail` | Y | N | 6 | 10842 | $0.0011 / INR 0.1072 | 63.1s |
| `refactor-ini-parser-010` | 2 | 1 | `groq_key_6` | `model_fail` | N | N | 25 | 60793 | $0.0053 / INR 0.5078 | 607.4s |
| `refactor-pricing-007` | 2 | 1 | `groq_key_7` | `pass` | Y | Y | 6 | 13346 | $0.0012 / INR 0.1185 | 121.5s |
| `feat-csv-escape-009` | 3 | 1 | `groq_key_8` | `model_fail` | N | N | 25 | 64312 | $0.0055 / INR 0.5180 | 603.3s |
| `feat-rate-window-005` | 3 | 3 | `groq_key_7` | `quota_stop` | N | N | 6 | 11599 | $0.0011 / INR 0.1043 | 121.7s |
| `feat-retry-backoff-006` | 3 | 1 | `groq_key_7` | `pass` | Y | Y | 7 | 14007 | $0.0012 / INR 0.1119 | 121.7s |
| `feat-slugify-004` | 3 | 1 | `groq_key_7` | `pass` | Y | Y | 5 | 8450 | $0.0007 / INR 0.0708 | 61.4s |
| `fix-cache-003` | 3 | 1 | `groq_key_8` | `pass` | Y | Y | 6 | 10184 | $0.0008 / INR 0.0801 | 62.3s |
| `fix-discount-002` | 3 | 1 | `groq_key_7` | `pass` | Y | Y | 5 | 7623 | $0.0006 / INR 0.0598 | 61.4s |
| `fix-pagination-001` | 3 | 1 | `groq_key_8` | `pass` | Y | Y | 7 | 11899 | $0.0010 / INR 0.0940 | 62.7s |
| `fix-url-join-008` | 3 | 1 | `groq_key_7` | `model_fail` | Y | N | 6 | 10308 | $0.0010 / INR 0.0920 | 62.3s |
| `refactor-ini-parser-010` | 3 | 3 | `none` | `not_run` | N | N | 0 | 0 | $0.0000 / INR 0.0000 | 0.0s |
| `refactor-pricing-007` | 3 | 1 | `groq_key_7` | `pass` | Y | Y | 6 | 13341 | $0.0012 / INR 0.1183 | 121.5s |