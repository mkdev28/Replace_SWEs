---
name: h-build
description: Build the approved plan of one harness module step by step, then halt for review. Usage /h-build <ID>.
---
1. Run `python scripts/vault.py status`. If <ID> is not `approved`, stop.
2. Re-read `vault/plans/<ID>.md`. Follow it in order. Do not add features.
3. For each step: write the test, write the code, run the test, commit `[<ID>] step <n>: <what>`, add lines to the log.
4. If the plan turns out wrong (new file outside scope, different design, contract change), STOP, explain, and wait. A changed plan needs approval again.
5. If the same error happens twice, stop and use /h-debug.
6. When all steps are done, run /h-verify.
