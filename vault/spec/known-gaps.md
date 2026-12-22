# Known gaps in the plan (found in review, to be confirmed by the team)
Record the outcome of each as a decision file.

| # | Gap | Proposed fix | Module |
|---|---|---|---|
| 1 | H5.4 example policy has no rules for write, search or finish. Default deny would block all three. | Add explicit rules for all six tools. | [[M14]] |
| 2 | H5.1 pseudocode: a denied finish call still reaches the done check and can complete the run. | Run the done check only when finish was allowed and executed. | [[M06]] |
| 3 | `python` is allowed in run, so it can rewrite protected tests or make requests despite the deny list. The workspace is mounted read-write. | Mount protected paths read-only; restore them before checks. | [[M15]] [[M10]] |
| 4 | Hidden tests (`tests_hidden`) sit where an agent with `workspace/**` read access could read them. | Keep them outside the workspace; copy in after the run. | [[M12]] |
| 5 | Developer may edit only `src/` and `docs/`, so the "add tests" eval task cannot pass. | Allow `tests/**` except `tests/protected/**`. | [[M14]] |
| 6 | State table has no `retrying -> suspended`, but H5.12 suspends after persistent rate limits. | Add the transition. | [[M20]] |
| 7 | Replay needs the full model reply in each model_call event; H5.7 does not say so. | Store it. | [[M20]] [[M22]] |
| 8 | `pip install` is allowed while the network is off. | Decide in the allowlist design. | [[M15]] |
| 9 | Tool, ToolResult, Event, AgentConfig, run_agent are defined in sections 9 and 11.2, which are not in this repo. | Add them as `vault/spec/part1.md`. | [[M02]] [[M03]] [[M04]] |
| 10 | H14 (open design questions) is empty, yet P0 requires decisions on it. | Paste the full H14 into the spec. | [[M02]] |
