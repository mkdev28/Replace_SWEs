# Decision: OpenHands runs the agent loop

Date: 2026-12-25. Status: PROPOSED (change to ACCEPTED when all three agree).

**Choice:** the OpenHands SDK runs the agent loop inside `run_agent()`. Details: `vault/spec/openhands.md`.

**This overrides** `addendum.md`, `harness-plan.md` and `part1.md` wherever they say the agent loop is our own code.

**Unchanged:** contracts, `run_agent()` signature, tools, policy, sandbox, checks, LangGraph pipeline.

**Alternative:** keep only our own loop. It stays in the code and is selected in `configs/harness.yaml`.

**We go back if:** OpenHands cannot run on our machines, or does worse on eval tasks 1 to 3.
