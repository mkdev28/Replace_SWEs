# Addendum: team answers

This file overrides `harness-plan.md` and `part1.md`. Changes still marked PROPOSED in `known-gaps.md` need a decision file first.

## 1. Contracts
Contracts. This one block replaces the scattered definitions in sections 9, 11.2 and H6. It also fixes a mismatch: AgentConfig in section 9 lacks the permissions, checks and escalation model that H5.11 uses.

```python
from typing import Literal, Protocol
from pydantic import BaseModel

class ToolResult(BaseModel):
    ok: bool
    output: str

class Tool(Protocol):
    name: str
    description: str
    input_model: type[BaseModel]
    def run(self, args: BaseModel, workspace: str) -> ToolResult: ...

EventKind = Literal['session_started', 'model_call', 'tool_call', 'tool_result',
                    'permission_asked', 'permission_decided', 'checkpoint',
                    'limit', 'budget_warning', 'done', 'error']

class Event(BaseModel):
    run_id: str
    project_id: str
    step: int
    ts: str          # ISO time
    kind: EventKind
    data: dict

class Limits(BaseModel):
    max_steps: int = 30
    token_cap: int = 200_000
    wall_seconds: int = 900
    failed_finishes: int = 3

class AgentConfig(BaseModel):
    name: str
    model: str                    # alias from models.yaml
    escalate_to: str | None = None
    prompt: str                   # path to prompt file
    tools: list[str]
    permissions: str              # path to policy file
    limits: Limits = Limits()
    checks: list[str] = []
    output_model: str             # name of a Pydantic class

def run_agent(config: AgentConfig, inputs: BaseModel) -> BaseModel: ...
```

ToolCall, Usage, ModelReply, ModelAdapter, ExecResult, Sandbox, Decision, Policy and CheckResult stay as in H6.

## H14 answers
| ID | Question | answer | By |
|---|---|---|---|
| H1 | Can every machine run Docker? | yes | P0 |
| H2 | Python version and package manager | One of each for everyone | P0 |
| H3 | Any LangChain? | as required | P0 |
| H4 | Postgres or JSON Lines first? | JSON Lines until P3, Postgres from P5 | P0 |
| H5 | First provider and model? | Test two, compare cost per solved task | P1 |
| H6 | Parallel tool calls? | Read-only only | P1 |
| H7 | Edit format | Exact replace | P1 |
| H8 | Planning step? | Plan file always, no separate phase | P1 |
| H9 | Sandbox network | None, prebuilt images | P2 |
| H10 | Who overrides protected paths? | Humans only, logged | P2 |
| H11 | Langfuse or LangSmith? | Langfuse | P3 |
| H12 | Compaction threshold | About 75 percent, then tune | P4 |
| H13 | LangGraph vs event log boundary | Pipeline state in LangGraph, run detail in the log | P5 |

## 2. Permissions

The old policy denied everything it didn't list, which blocked write, search and finish. The Developer also had nowhere to put its own tests.

```yaml
agent: developer
tools:
  read:   {allow: ['workspace/**'], deny: ['**/.env', '**/*.pem']}
  search: {allow: ['workspace/**'], deny: ['**/.env']}
  write:  {allow: ['workspace/src/**', 'workspace/tests/dev/**', 'workspace/docs/**']}
  edit:   {allow: ['workspace/src/**', 'workspace/tests/dev/**', 'workspace/docs/**'],
           deny:  ['workspace/tests/protected/**', 'workspace/.github/**', 'policies/**']}
  run:
    allow_commands: ['pytest', 'python -m pytest', 'ruff', 'pip install']
    ask: ['git push']
    deny: ['python -c', 'sudo', 'curl', 'wget']
  finish: {allow: true}
```

The Developer's tests live in tests/dev. QA's and acceptance tests live in tests/protected, where the Developer can read but not write.

## 3. Done check

Make finish a normal tool that validates its own output, and act on it only if it actually ran:

```python
for call in reply.tool_calls:
    decision = policy.check(config.name, call)
    if decision.action == 'deny':
        result = ToolResult(ok=False, output=decision.reason)
    elif decision.action == 'ask':
        result = approvals.request(call)      # ok=False if rejected
    else:
        result = dispatcher.run(call, sandbox)  # finish validates its output here
    state.add(call, truncate(result))
    events.emit(call, result)
    if call.name == 'finish' and result.ok:
        checks = run_checks(config.checks, sandbox)   # see section 4
        if checks.all_passed:
            return complete(state, call.args)
        state.add(failure_summary(checks))
```

A denied or invalid finish returns ok=False and never reaches the checks.

## 4. Safety
Read-only mounts: the sandbox mounts protected paths read-only, so a script run through python still can't change them. The policy is the first layer and the mount is the real one.
Hidden tests: store them outside the workspace, for example evals/hidden/<task-id>/. Only the harness copies them into a fresh sandbox for the final check, and nothing the agent can read ever contains them.
Check procedure: before running checks, restore all protected paths from the base commit, then run the checks in a fresh sandbox. The check commands come from configuration, not from the model.
Tamper detection: if the diff touches a protected path, fail the run and log it.
Commands: allow specific commands, not general python. Where scripts are needed, use a named wrapper.
