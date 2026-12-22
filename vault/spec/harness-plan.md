Part 2: Harness Build Plan
Draft for team review. This part specifies the harness in enough detail to build it. It covers stage 1 of the plan in section 10 and is the base for the thin pipeline and the layers. It builds on the team’s HarnessEngine Architecture v1.0: that document’s layers, principles and technology choices are kept except where H2 says otherwise. Work is not assigned here.
H1. Purpose and scope
The harness is the runtime that lets an agent do real work safely. It calls the model, runs tools, enforces permissions, keeps state, and decides when a task is finished. All six agents in section 5 run on it, with the Developer agent first.
Scheduled in this plan	Planned later (kept in the design, not removed)
Agent loop with a defined meaning of “done”	Semantic memory (ChromaDB)
Model adapter, usage and cost accounting	Planning engine inside the harness
Tools: read, write, edit, search, run, finish	Subagents, delegation, hooks, skills
Permissions, guardrails, protected paths	MCP and external integrations
Docker sandbox, Git workspace, checkpoints	Model router with fallback policies
Event log, resume, replay	Roles and multi-tenant access control
Context building and compaction	Stronger sandbox isolation (microVMs)
Evals from week 1	Distributed workers, concurrent sessions at scale
LangGraph pipeline with approvals	OpenTelemetry export
API, SSE, Postgres persistence	
H2. Relationship to HarnessEngine Architecture v1.0
Kept: the seven layers, the ten principles, the execution state machine, the event catalogue, the security stance (the model is never the security authority), the directory layout, and the choices of FastAPI, Pydantic, PostgreSQL, SQLAlchemy, REST with SSE, Docker, Git and Next.js. Groq stays as the first provider, behind the adapter.
Topic	v1.0	This plan	Reason
Roadmap	Ten layer-by-layer phases; coding tools arrive in phase 4	A thin working coding loop first, then deepen each part	Something runs at every point; integration problems show up early
Meaning of done	Not defined	Valid output and passing checks	A model’s claim of success is not evidence
Evals	Phase 10	From the first week	Nothing can be improved without measuring it
Orchestration	Custom state machine	LangGraph for the outer pipeline; our own code for the inner agent loop	Reuse pause, resume and approvals where they fit; keep the core understandable
LangChain	Not specified	Small utilities only; no prebuilt agents	Hidden loops are hard to debug
Observability	OpenTelemetry	Own event log plus Langfuse or LangSmith traces; OpenTelemetry later	One source of truth plus one viewing tool
Memory	ChromaDB in phase 5	Later; session history and file search first	Not needed for the first coding loop
Frontend	Phase 8	Terminal first; web UI with the layers	The harness can be built and tested without it
Coding specifics	General tools	Exact-text edit tool, protected test paths, Git checkpoints	Known failure modes of coding agents
Cloud	Future scalability	Designed in from day one (H11)	The product is a hosted web platform
H3. Design principles
1.  The model proposes, the harness decides. Models suggest actions; plain code checks, runs, limits and records them.
2.  Done is proven by checks. The harness runs build, lint and tests itself.
3.  Every action is an event. State can be rebuilt from the event log.
4.  Safety is enforced outside the model, twice: the policy first, then the sandbox.
5.  One source of truth per concern. No two systems own the same state.
6.  Everything swappable behind an interface: model, sandbox, tools, store.
7.  Testable without a real model, using fake and recorded responses.
8.  Cost is visible and capped per run.
9.  Tool output is small and specific, and errors tell the model what to do next.
10.  Cloud-ready: nothing important lives only on one machine.
H4. Architecture
Interfaces      Terminal (now) · Web UI and API (later)
                      |
Pipeline        LangGraph: stages, approvals, retries, resume
                      |
Agent runtime   Session manager · Agent loop · Context engine · Event bus
                      |
Intelligence    Model adapter · Prompt loader · Response parser · Usage meter
                      |
Tools           Registry · Dispatcher · read write edit search run finish
                      |
Governance      Permission engine · Guardrails · Approvals · Limits · Audit log
                      |
Execution       Sandbox (Docker) · Git workspace
                      |
Persistence     Event log (JSONL, then Postgres) · Postgres · Git · Files

Cross-cutting:  Evals · Observability · Configuration
These map to the seven layers of v1.0: interfaces and API (layers 1 and 2), runtime (3), intelligence (4), tools (5), governance and execution (6), persistence (7).
Who owns what
Concern	Owner	Not owned by
Stage order, approval pauses, retries between stages	LangGraph	The agent loop
Model calls, tool calls, permissions, limits, context, sandbox	Our code	LangGraph or LangChain
Pipeline state	LangGraph checkpointer (Postgres)	The event log
Run detail: every model and tool call, for audit, replay and resume of a run	Our event log	Langfuse
Traces and cost dashboards	Langfuse (or LangSmith)	Never the source of truth
Message and model wrapper types	LangChain utilities, if useful, behind our adapter	Prebuilt agents or executors
H5. Component specifications
H5.1 Agent loop
def run_agent(config, inputs, ctx):
    state = ctx.restore_or_new(config, inputs)
    while True:
        stop = limits.check(state)            # steps, tokens, time, repeats
        if stop:
            return suspend(state, reason=stop)
        messages = context.build(state)
        reply = model.call(messages, tools_for(config), model=config.model)
        state.record_usage(reply.usage)
        if not reply.tool_calls:
            state.add_nudge('Call a tool, or call finish.')
            continue
        for call in reply.tool_calls:
            decision = policy.check(config.name, call)
            if decision.action == 'deny':
                result = ToolResult(ok=False, output=decision.reason)
            elif decision.action == 'ask':
                result = approvals.request(call)   # pauses the run
            else:
                result = dispatcher.run(call, sandbox)
            state.add(call, truncate(result))
            events.emit(call, result)
            if call.name == 'finish':
                output = validate(config.output_model, call.args)
                checks = run_checks(config.checks, sandbox)
                if output.valid and checks.all_passed:
                    return complete(state, output)
                state.add(failure_summary(output, checks))   # back to the model
        checkpoint(state)
Rules
• Done means: finish was called, the output matches its schema, and the harness-run checks pass. The model’s own claim is never enough.
• Starting limits (configurable): 30 steps, 200K tokens, 15 minutes, 3 failed finish attempts, and stop when the same error appears twice in a row.
• When a limit is hit the run is suspended with its state saved, and a human decides whether to continue, change the task or cancel.
• A reply with no tool call gets a nudge. After two nudges the step counts as failed.
• Parallel tool calls are allowed only for read-only tools (open question H14).
H5.2 Model adapter
• One internal format for messages, tool calls and usage, over OpenAI-compatible chat APIs first.
• Retries with exponential backoff on rate limits and server errors. A timeout counts as a failed step.
• Malformed tool calls: one repair attempt with a short corrective message, then the step counts as failed.
• Usage accounting: input and output tokens and cost for every call, from a price table in configuration.
• Temperature 0 by default for agents. Model names live in configuration, never in code. Each agent has its own model setting, with an optional stronger model for escalation.
• Test adapters: a fake adapter returning scripted replies, and a recorded adapter that replays saved real responses. Most tests run on these, so they are free and repeatable.
• Streaming is optional in the first version.
• Caution on free tiers: published daily token caps are small compared with agent runs. Check them before relying on any one provider, and keep switching providers a configuration change.
H5.3 Tools
Tool	Purpose	Behaviour
read	View a file or list a directory	Numbered lines, optional range, truncated with a notice
write	Create a new file	Fails if the file exists; use edit
edit	Change part of a file	Exact text replace; fails if the text is missing or not unique, and says so
search	Find text in the workspace	Pattern search, capped number of hits, with file and line
run	Run a command in the sandbox	Timeout; output shown as head plus tail with a truncation notice
finish	End the task	Takes the output object; triggers validation and checks
Later tools: git commit and diff, docs search, test runner wrapper, web fetch.
Design rules for every tool
• Typed input schema, validated before running.
• Small output. Errors written for the model, for example “old_text matched 3 places; add surrounding lines”.
• Never touches anything outside the workspace.
• Has unit tests and at least one security test.
• Registered in one registry. A new tool needs no change to the loop.
H5.4 Permissions and guardrails
Every tool call passes the permission engine before it runs. Decisions are allow, ask (pause for a human) or deny. Order: deny rules first, then ask, then allow; anything unmatched is denied.
agent: developer
tools:
  read:
    allow: ['workspace/**']
    deny: ['**/.env', '**/*.pem']
  edit:
    allow: ['workspace/src/**', 'workspace/docs/**']
    deny: ['workspace/tests/protected/**', 'workspace/.github/**', 'policies/**']
  run:
    allow_commands: ['pytest', 'ruff', 'python', 'pip install']
    ask: ['git push']
    deny: ['sudo', 'curl', 'wget']
• Paths are normalised and symlinks resolved before matching. Anything resolving outside the workspace is denied.
• Protected paths that agents cannot change: protected and hidden tests, CI configuration, policy files, environment files.
• Input guardrails: arguments are validated against the tool schema. Output guardrails: the final output is validated against its schema.
• Secrets are scrubbed from logs, traces and tool output.
• Approvals: an ask decision pauses the run, the request is shown to a human, the decision is recorded with who and when, and the run resumes or is cancelled.
• Every decision goes to the audit log.
H5.5 Sandbox
Agent-run code never executes on the host. The sandbox sits behind an interface so the implementation can be replaced.
Setting	Development (Docker)	Later
Isolation	Container, non-root user, read-only root filesystem	MicroVM or managed sandbox service
Limits	CPU, memory, process count, command timeout	Same, per customer
Network	None, or an allowlist for package registries only	Egress proxy with allowlist
Secrets	None inside	None inside
Filesystem	Workspace folder mounted read-write; everything else read-only	Workspace from object storage and Git
Lifecycle	One sandbox per run, destroyed afterwards	Pooled, warm sandboxes
The image is prebuilt with Python, pytest, ruff and git, so runs do not depend on the network. The network allowlist needs its own design task, because Docker does not provide it out of the box. Plain containers are acceptable for our own test tasks. They are not enough for untrusted users (section 6.6).
H5.6 Context engine
Context is assembled in the same order every time, so the stable part can be cached by providers:
1.  Agent role and rules (stable)
2.  Project instructions file, such as conventions and commands
3.  Task, acceptance criteria and domain rules
4.  Plan file (the agent’s own checklist, rewritten as it works)
5.  Relevant files and a repo map (files with function names)
6.  Recent steps, kept in full
• Output trimming: long tool output is cut to head and tail with a notice.
• Compaction: when the context passes about 70 to 80 percent of the model’s window (a starting value), older steps are replaced by a short progress note saved to a file, and the recent steps stay verbatim.
• Finding code: repo map and text search first. A vector index is a later option.
• Domain pack content is added as numbered rules, so tests and reviews can refer to them.
H5.7 Sessions, state and events
Run states (from v1.0): pending, running, waiting for tool, waiting for approval, retrying, suspended, completed, failed, cancelled. Every transition is checked against this table.
From	Allowed to
pending	running, cancelled
running	waiting for tool, waiting for approval, retrying, suspended, completed, failed, cancelled
waiting for tool	running, failed
waiting for approval	running, cancelled
retrying	running, failed
suspended	running, cancelled
Event log. Append-only, one record per line, the source of truth for a run. It extends the Event type in section 11.2 with these kinds: session_started, model_call, tool_call, tool_result, permission_asked, permission_decided, checkpoint, limit, budget_warning, done, error. Each event carries run_id, step number, timestamp, project_id and data. It starts as a JSON Lines file and moves to a Postgres table with the same shape.
Checkpoint is a Git commit of the workspace plus the log position, written after each step that changed files.
Resume: rebuild state from the log, restore the workspace from the last checkpoint, continue.
Replay: feed a log back through the loop with a recorded model to reproduce a failure.
H5.8 Pipeline orchestration (LangGraph)
The outer pipeline is a LangGraph graph. Each agent run from H5.1 is one node.
intake -> requirements -> [approve spec] -> design -> select_task
      -> build (harness) -> verify -> review -> next task or
      -> [approve preview] -> deploy -> [approve go-live]

failure edges: verify or review fails -> build
               design flaw -> design
               unclear requirement -> requirements
               limit hit -> human
• Bracketed steps use LangGraph’s pause mechanism and resume after a recorded human decision.
• Graph state is stored by the LangGraph checkpointer in Postgres. Run detail stays in our event log.
• Nodes call run_agent, and the graph never reaches inside the loop.
• Until the other agents exist, nodes run fake agents that return the example JSON files.
• Check the current LangGraph documentation when wiring this up, because its interfaces change between versions.
H5.9 Observability and cost
• One trace per agent run, with a span for each model call and tool call. Tag every trace with project_id, task_id, agent and model.
• Cost per call, per run and per project, in dollars and rupees, from the price table.
• Budgets are enforced by the harness, not the tracing tool: a per-run token and cost cap, with a warning event at 80 percent.
• Use Langfuse (open source, self-hostable, no per-seat fee) as the default; LangSmith is the alternative. Pick one.
• Scrub secrets before sending anything to a hosted tool. Use made-up data during development.
• The free Langfuse plan counts traces, spans and scores as units, and agent runs use them quickly, so sample runs at first.
H5.10 Evaluation
A task set exists from the first week and is run after every significant change.
id: fix-pagination-001
repo: evals/repos/pagination-bug
instruction: The list endpoint skips the last item. Fix it.
checks: ['pytest -q']
hidden_checks: ['pytest -q tests_hidden']
limits: {max_steps: 25, token_cap: 150000}
First ten tasks: three bug fixes, three small features, one refactor under existing tests, one task to add tests, one broken build or dependency, and one ambiguous instruction where the right result is to stop and report that it is blocked.
Measured per run: pass or fail on visible and hidden checks, steps, tokens, cost, time, retries, and blocked actions. Hidden checks are never shown to any agent.
Baselines: record the first results as the starting point, and rerun on every model, prompt or loop change. Later, run the same tasks with a single agent against the full team (section 6.5).
H5.11 Configuration
One file per agent. Model names are aliases defined in a separate models file.
name: developer
model: {primary: cheap-coder, escalate_to: strong-planner}
prompt: prompts/developer.md
tools: [read, write, edit, search, run, finish]
permissions: policies/developer.yaml
limits: {max_steps: 30, token_cap: 200000, wall_seconds: 900, failed_finishes: 3}
checks: [build, lint, tests]
output_model: RunResult
H5.12 Failure handling
Failure	Response
Rate limit or server error from the model	Backoff and retry; if it persists, suspend the run
Malformed tool call	One repair attempt, then a failed step
Context too long	Compact, then retry the step
Invalid tool arguments	Return the error to the model
Permission denied	Return the reason to the model
Command timeout	Return the timeout with a hint to narrow the command
Sandbox crash	Recreate and retry once, then fail the run
Same error repeated	Suspend the run and ask a human
Process crash	Resume from the last checkpoint
Budget exceeded	Suspend with state saved
H6. Interface contracts
These extend the schemas in sections 9 and 11.2. All three of us agree on them before splitting up, and they live in backend/schemas/.
from typing import Literal, Protocol
from pydantic import BaseModel

class ToolCall(BaseModel):
    id: str
    name: str
    args: dict

class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_usd: float = 0.0

class ModelReply(BaseModel):
    text: str | None = None
    tool_calls: list[ToolCall] = []
    usage: Usage
    stop_reason: str = ''

class ModelAdapter(Protocol):
    def call(self, messages: list[dict], tools: list[dict], *,
             model: str, max_tokens: int, temperature: float = 0.0) -> ModelReply: ...

class ExecResult(BaseModel):
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_s: float = 0.0

class Sandbox(Protocol):
    def start(self, workspace: str, image: str) -> None: ...
    def exec(self, cmd: list[str], timeout_s: int) -> ExecResult: ...
    def stop(self) -> None: ...

class Decision(BaseModel):
    action: Literal['allow', 'ask', 'deny']
    reason: str = ''

class Policy(Protocol):
    def check(self, agent: str, call: ToolCall) -> Decision: ...

class CheckResult(BaseModel):
    name: str
    passed: bool
    output: str
The Tool, ToolResult, Event, AgentConfig and run_agent definitions are in sections 9 and 11.2. With these contracts, each part can be built and tested against a fake version of the others.
H7. Build phases
Timings are estimates for three people working full-time and should be revised after phase P1. They fit the stages in section 12: P0 is “Interfaces and setup”, P1 to P4 are “Harness”, P5 is “Thin pipeline”, and P6 onward belongs to the layers. Many tasks inside a phase are independent once the contracts in H6 exist, so they can run in parallel.
Phase	Weeks	Goal
P0 Foundation and contracts	1	Everyone builds against the same interfaces
P1 Core loop	2 to 3	A real model fixes real tasks in a loop
P2 Safety and execution	3 to 4	The loop runs safely, in a sandbox, with permissions
P3 State, evals and observability	4 to 5	Runs are recorded, resumable, measured
P4 Context	5	Long tasks work without context overflow
P5 Pipeline orchestration	6 to 7	Requirement to tested app, with approvals
P6 Service layer	8 to 9	Runs start and stream from a browser
P7 Hardening and advanced	After	Backlog of the “planned later” items
P0. Foundation and contracts (week 1)
• Repository, layout from H9, Python environment, Ruff, pytest, CI that runs on every pull request.
• Configuration loading, logging, .env.example, Docker Compose file for Postgres.
• The contracts in H6 and section 9, merged, each with an example JSON file.
• A fake model adapter, a fake sandbox and in-memory tools, so the loop can run with no network.
• The first eval task and its small test repository.
• Model API key, provider spending limit, and a price table.
• Decisions on the open questions marked P0 in H14.
Exit: CI is green, and the loop runs end to end against the fake model and the example task.
P1. Core loop (weeks 2 to 3)
• Real adapter for the first provider, with retries, repair of bad tool calls and usage accounting.
• Tools: read, write, edit, search, run, finish. In this phase run works only inside a temporary copy of an eval repository, with a timeout, until the sandbox arrives in P2.
• The loop from H5.1: limits, done checks, output validation, nudges.
• Terminal runner that shows progress.
• Project instructions file and a first prompt for the Developer agent.
• Basic output trimming.
• First three eval tasks.
Exit: the loop passes the first three eval tasks with a real model, and each run leaves a readable log.
P2. Safety and execution (weeks 3 to 4)
• Policy engine and policy files for the Developer agent, with protected paths.
• Docker sandbox behind the interface, with limits, non-root user and no network by default.
• Design and decision for the package-registry allowlist.
• Git workspace per run: branch, commits, diff.
• Approvals in the terminal for ask decisions, with the decision recorded.
• The full security test suite from H8.
Exit: all security tests pass, runs use the sandbox by default, and an attempt to edit a protected test is refused.
P3. State, evals and observability (weeks 4 to 5)
• Event log writer and the run state machine with checked transitions.
• Checkpoints, resume and replay.
• Recorded model adapter for repeatable tests.
• Cost meter, per-run caps and the warning event.
• Langfuse tracing with secret scrubbing and sampling.
• Eval runner and report for all ten tasks.
Exit: a run killed halfway resumes and finishes, a replay reproduces the same final state, and the ten-task report exists as the baseline.
P4. Context (week 5)
• Context builder in the layout of H5.6, with budgets.
• Compaction with the progress note file, and the plan file.
• Repo map and docs search tool.
• Tune the thresholds against the eval set.
Exit: a task needing more than 30 steps completes without context overflow, and the eval score is no worse than the P3 baseline.
Harness stage gate: H13 must be met before the team moves to the thin pipeline.
P5. Pipeline orchestration (weeks 6 to 7)
• LangGraph graph from H5.8 running first with fake agents.
• Approval pauses and resume, failure routing and the retry limits.
• PM, Architect and Developer agents on the harness, passing artifacts through files.
• Terminal run from requirement to tested app.
Exit: a requirement becomes a tested app from the terminal, with approvals, and one forced failure routes back correctly.
P6. Service layer (weeks 8 to 9)
• FastAPI endpoints, SSE streaming of events, and the Postgres event and artifact tables.
• Job queue in Postgres, with workers separate from the API.
• Minimal authentication, with project_id and tenant_id on every record.
• Hooks for the web UI built in the layers stage.
Exit: a run is started and watched from a browser, and it survives a worker restart.
P7. Hardening and advanced (after the core)
Ordered backlog, each item kept from the v1.0 design: model router with fallback, QA and Reviewer as separate runs or subagents, hooks, semantic memory, MCP integrations, stronger sandbox isolation, roles and multi-tenancy, concurrent sessions, OpenTelemetry export.
H8. Testing strategy
Level	What it covers	Uses
Unit	Tools, policy, state machine, adapter parsing, context trimming	Fakes
Contract	Every adapter and sandbox satisfies its interface	Fake and real implementations
Integration	Loop with a scripted model and the real sandbox	Fake model
Replay	Saved real model responses reproduce a past run	Recorded adapter
Security	Safety rules hold	Real sandbox
Eval	The harness solves real tasks	Real model, run on demand
Rules: CI never calls a real model. Real-model runs are started by hand or on a schedule, and their cost is logged.
Security tests: path traversal, symlink escape, denied commands, secrets invisible inside the sandbox, network blocked, CPU and memory limits enforced, protected file edits refused, runaway processes contained, oversized output truncated.
H9. Repository and conventions
This extends the layout in section 9.
backend/
  harness/
    loop/  adapters/  tools/  policy/  sandbox/
    context/  events/  checks/
  pipeline/        LangGraph graph and agent nodes
  api/  db/  schemas/
configs/
  agents/  models.yaml  prices.yaml
policies/
prompts/
evals/
  tasks/  repos/  runner/
domains/
tests/
  unit/  integration/  replay/  security/
• Python with type hints, Pydantic for every boundary, Ruff and pytest in CI.
• One branch per change and one reviewer per pull request. A change to a contract needs all three approvals.
• No secrets in the repository. Keep .env.example current.
• Decisions are recorded in this document when made.
• Every tool, agent and policy gets a short README entry explaining how to add another.
H10. Environments and cost
• Local development: Docker for Postgres and the sandbox, a terminal runner, files for the event log.
• Models: free tiers and local small models for plumbing tests; a small prepaid balance on a low-cost model for evals. Use a provider spending limit or prepaid credit, never open billing.
• Price table: stored in configuration in dollars, with a rupee rate (about ₹95 per dollar in December 2026), so cost reports show both.
• Estimated spend during the harness stage: about ₹3,000 to ₹10,000 on models if the rules below are followed (an estimate). Infrastructure is free.
• Rules: small eval repositories, cheap model by default, hard token cap on every run, stop on repeated errors, log token use from day one, made-up data only.
H11. Cloud readiness
The product is a hosted web platform. These are designed in from the start, even though most of the hosting work comes later.
Design now	Build later
Workers hold no state that is not in Git, the log or the database	Autoscaling worker fleet
Workspaces rebuilt from Git; large files in object storage	Managed object storage
project_id and tenant_id on every record	Company accounts, roles, isolation
Secrets only from environment or a secret manager	Managed secret store
Sandbox behind an interface	MicroVM or managed sandbox service
Jobs in a Postgres table, safe to run twice	Dedicated queue if load needs it
Per-run and per-project budgets	Billing and quotas
Health check endpoints and structured logs	Alerts and dashboards
Retention and deletion hooks for customer data	Compliance process
Hosting choice is deferred until the project proves itself, and the company’s cloud provider may decide it.
H12. Risks
Risk	Response
Parts meet too late	Thin loop in P1, fakes behind shared contracts
Free-tier limits stop long runs	Recorded adapter, small tasks, a small paid balance
Cheap models solve too few tasks	Baselines, escalation model, smaller tasks, better tool errors
LangGraph interfaces change or take time to learn	Keep it behind the pipeline module; try it with fake agents early
Network allowlist for the sandbox is hard	Start with no network and a prebuilt image
Context overflow on long tasks	Trimming, compaction, plan file
Agent weakens tests to pass	Protected paths and hidden checks
Costs surprise us	Caps and warnings, cost on every run report
Scope grows	The “planned later” list stays out of the schedule
H13. Definition of done for the harness stage
The numeric targets are proposed starting values. Set final values after the first baseline in P3.
1.  The ten eval tasks run from one command and produce a report with pass rate, steps, tokens, cost and time.
2.  At least 7 of 10 pass the visible checks and 5 of 10 the hidden checks on the cheap model.
3.  Every security test passes.
4.  A run killed mid-way resumes and finishes.
5.  A replay reproduces the final state from the log.
6.  Per-run token and cost caps are enforced, shown by a test with a tiny cap.
7.  Changing the model, including to a second provider, needs only a configuration change.
8.  Every run has a readable log and a trace with cost.
9.  The contracts in H6 are frozen and versioned.
10.  A README explains how to run the harness, add a tool and add an agent.
H14. Open design questions

| ID | Question | Answer | By |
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