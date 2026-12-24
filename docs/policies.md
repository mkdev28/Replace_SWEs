# Policies

Each agent references a policy file in `configs/agents/<name>.yaml` via the `permissions` field (for example, `policies/developer.yaml`).

## Evaluation order
For every tool call, `PolicyEngine.check(agent, call)` evaluates rules in strict order:
1. `deny`
2. `ask`
3. `allow` (or `allow_commands` for `run`)
4. Default **deny** if no rule matches or the tool/agent is unlisted.

Path-scoped tools (`read`, `search`, `write`, `edit`) resolve symlinks and confine paths inside the workspace before matching glob patterns.

## Adding a new policy
1. Create `policies/<agent>.yaml` in JSON-compatible YAML (see `policies/developer.yaml`) with `"agent": "<agent>"` and `"tools"` rules for the tools that agent uses.
2. Validate it with `load_policy("policies/<agent>.yaml")`.
3. Add unit tests in `tests/unit/policy/` verifying allow, ask, deny, and protected paths.
