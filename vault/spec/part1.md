# Part 1: project blueprint (sections 1 to 15)

> Converted from the team blueprint v1.1. Code indentation was lost in conversion.
> Where Part 1 and Part 2 disagree, see `addendum.md`.

## 1. Summary

**What we are building.** A platform where a business describes what it
needs, talks it through with AI agents, and receives working, tested
software. The agents follow a software development lifecycle (SDLC):
requirements, design, development, testing, review, release and
maintenance.

**Why.** Generating code is only one part of building software.
Understanding the business, checking the result and changing it safely
are the rest. We are building the whole cycle, not just a code
generator.

**Core idea.** The SDLC core stays the same for every business. Business
knowledge is added through a plug-in called a domain pack, and travels
through every stage.

**How it relates to Odoo.** We are not building an Odoo-style product.
The user states a requirement, and a team of agents builds it by
following our SDLC framework. The long-term ambition is to cover what
Odoo does and more. Version 1 does not claim that. We also do not aim to
replace software companies; this is a proof of concept to expand if it
works.

**Proof of concept.** One kind of business, working end to end. Our
proposal is a small lender with a loan application pre-screening tool,
using made-up data only. The choice still needs the manager’s
confirmation.

**It succeeds when**

- A user gets a working app by answering questions and approving,
  without editing code.

- Every business rule has at least one passing test.

- A change request ships and the earlier tests still pass.

- The full run succeeds in at least 4 of 5 attempts (proposed target).

## 2. The framework

Six blocks, surrounded by one loop.

| Block                                   | Question it answers                     | Main output          |
|-----------------------------------------|-----------------------------------------|----------------------|
| 1\. Requirements engineering            | What does the business need?            | Approved spec        |
| 2\. Spec-driven design                  | How will it be built?                   | Design and task list |
| 3\. Context engineering                 | What must the agent know for this task? | Context pack         |
| 4\. Harness engineering and development | How does the agent do the work safely?  | Code on a branch     |
| 5\. Testing and evals                   | Does it do what was asked?              | Test report          |
| 6\. Safety and security                 | Is it safe to release?                  | Review verdict       |

**Loop engineering** wraps all six: it decides what runs next, sends
failures back, and stops at limits.

Blocks 1, 2 and 5 are mainly steps in sequence. Blocks 3, 4 and 6 also
support every stage: each agent needs context, runs on the harness and
obeys the safety rules.

## 3. End-to-end flow

Domain pack + user request  
\|  
1. Requirements -\> Spec \[user approves\]  
\|  
2. Spec design -\> Design + Tasks  
\|  
for each task:  
3. Context -\> relevant files and rules  
4. Harness -\> code  
5. Testing -\> test report (fail: back to 3)  
6. Review -\> verdict (changes: back to 3)  
\|  
Preview link \[user approves\]  
\|  
Go live \[user approves\]  
\|  
Change request or bug -\> back to 1

**Worked example**

1.  The user says: “I need to pre-screen loan applications.”

2.  The PM agent asks what makes someone eligible, which documents are
    needed and who handles borderline cases.

3.  It writes a spec with numbered rules, for example BR-001: income
    below the set limit goes to manual review. The user approves.

4.  The Architect agent designs the data model and endpoints and splits
    the work into tasks.

5.  For each task the Developer agent writes code in a sandbox.

6.  The QA agent tests the rules. It finds that income exactly at the
    limit is handled wrongly. The task goes back to the Developer.

7.  Tests pass and the Reviewer agent accepts the change.

8.  The user tries the preview and approves going live.

9.  Later the user says the limit has changed. The spec gets a new
    version, only affected tasks rerun, and all old tests run again.

**Existing applications** use the same flow. The repository is scanned
first, so questions, design and tasks are based on the current code. The
proof of concept shows this through the change request on the app it
built.

**Approvals.** The user approves behaviour in plain language: the spec,
the preview and go-live. The user is not asked to judge schemas or code.
During development, team members also check designs and merges by hand,
behind a setting that can be turned off.

## 4. Architecture

React UI  
\| REST requests + live events (SSE)  
FastAPI  
\|  
PostgreSQL: state, artifacts, job queue  
\|  
Worker process  
Orchestrator -\> Agent harness -\> Model API  
\|  
Docker sandbox + Git

| Layer        | Does                                                                                              | Does not                            |
|--------------|---------------------------------------------------------------------------------------------------|-------------------------------------|
| Interface    | Chat, approvals, task board, logs, preview link                                                   | Run agents or change state directly |
| API          | Takes requests, saves them, queues jobs, streams progress                                         | Do slow work                        |
| Orchestrator | Holds state, picks the next agent, waits at gates, routes failures. Plain code, no model          | Write anything creative             |
| Harness      | Builds context, calls the model, runs tools, validates output, enforces limits, saves checkpoints | Decide the project stage            |
| Execution    | Runs code in a throwaway container                                                                | Hold real credentials               |
| Data         | Stores records; Git stores code                                                                   | Store secrets in plain text         |

**Key rule.** Agents never talk to each other directly. Each saves a
structured artifact, and the orchestrator decides who reads it next.
This makes runs traceable and resumable.

## 5. Agents

An agent is the shared harness plus a prompt, a set of tools, an output
format and limits. We build one harness, not six programs.

| Agent     | Reads                         | Tools                                | Produces              | Gate                                                 |
|-----------|-------------------------------|--------------------------------------|-----------------------|------------------------------------------------------|
| PM        | Request, answers, domain pack | Ask user                             | Spec                  | User approves                                        |
| Architect | Spec, repo map                | Read, search, docs search            | Design, tasks         | Every criterion has a task; no circular dependencies |
| Developer | Task, design, context pack    | Read, edit, search, run, docs search | Commits, run result   | Build and lint pass                                  |
| QA        | Criteria, design, branch      | Read, write tests only, run          | Test report           | All required tests pass                              |
| Reviewer  | Diff, task, design, report    | Read, run tests                      | Review                | Verdict is approve                                   |
| DevOps    | Merged code                   | Deploy script                        | Preview and live URLs | Smoke test passes; user approves go-live             |

Two independence rules:

- The Developer cannot edit or delete QA’s tests.

- The Reviewer does not see the Developer’s conversation, so it judges
  the work fresh.

Build order: the harness first, with the Developer agent running on it.
Then a thin pipeline that adds the requirements and design agents (PM
and Architect). QA, Reviewer and DevOps follow as layers. Until the QA
agent exists, the harness runs the tests itself.

## 6. The blocks in detail

### 6.1 Requirements engineering

- The PM agent asks a few questions at a time, starting from the domain
  pack and adapting to the answers.

- It records features, business rules with IDs, acceptance criteria,
  exclusions and assumptions.

- Contradictions are raised with the user, never silently resolved.

- An approved spec is versioned and never edited in place.

### 6.2 Spec-driven design

- The design covers the data model, endpoints, screens and tasks.

- Each task lists the criteria it satisfies and the tasks it depends on.

- Traceability chain: rule, criterion, task, commit, test.

### 6.3 Context engineering

- Give each agent only what the task needs: the task, its criteria and
  rules, design extracts, relevant files and earlier failures.

- Find files with a repo map (file list with functions) and text search.
  No vector database in version 1.

- Domain documents are searched by the docs search tool.

### 6.4 Harness engineering and development

load context -\> model picks a tool -\> check permission -\> run tool  
-\> feed result back -\> repeat until output is valid or a limit is hit

- Invalid output is returned to the model with the validation error.

- Limits: 3 retries per task, a step limit, a token cap and a command
  timeout. Stop early if the same error appears twice. These numbers are
  starting values.

- Progress is saved after every step so a crashed run can resume.

- Target quality: the architecture patterns used by coding tools such as
  Claude Code and Codex (tool loop, context management, permissions,
  sandbox, resume). We measure ourselves on a fixed task set and do not
  assume we match them.

### 6.5 Testing and evals

- **Tests** check the generated app: rules, normal cases, edge cases and
  failures.

- **Evals** check our platform: a fixed set of about 10 requests, scored
  by pass rate, cost and time.

- Keep some acceptance tests hidden from all agents, to detect work that
  only satisfies visible tests.

- Compare one agent against the agent team on the same set. This shows
  whether the roles help.

### 6.6 Safety and security

- Code runs only in a container with limited CPU, memory and time, as a
  non-root user.

- Network access is limited to package registries.

- Each agent has only its own tools. The harness checks every call.

- User uploads and web pages are treated as data, never as instructions.

- No real credentials or real customer data in prompts or sandboxes.

- Every tool call and approval is logged.

- Plain containers are acceptable for our own test requests. They are
  not enough for untrusted public users.

### 6.7 Loop engineering

| Loop         | Repeats                | Ends when                         |
|--------------|------------------------|-----------------------------------|
| Agent loop   | Model and tool steps   | Output is valid or a limit is hit |
| Task loop    | Build, test, review    | Task is done or blocked           |
| Project loop | Next ready task        | All tasks are done                |
| Change loop  | User feedback and bugs | The user has no further changes   |

| Problem                               | Goes to                                        |
|---------------------------------------|------------------------------------------------|
| Test fails or review asks for changes | Developer                                      |
| Design cannot work                    | Architect                                      |
| Requirement unclear or changed        | PM, then user approval                         |
| Retry or budget limit reached         | A human, with an honest account of what failed |

## 7. Domain packs

domains/lending/  
pack.yaml name, description  
questions.md what the PM must find out  
rules.yaml default design and business rules, with IDs  
tests.md cases that must be tested  
review.md reviewer checklist  
docs/ reference documents

| Stage        | What the pack adds | Lending example                        |
|--------------|--------------------|----------------------------------------|
| Requirements | Questions          | Who reviews borderline applications?   |
| Design       | Rules              | Never store money as a float           |
| Testing      | Required cases     | Value exactly at the eligibility limit |
| Review       | Checklist          | Decisions leave an audit record        |

The examples are illustrative, not real lending regulation. We must not
claim the output is compliant.

No domain logic goes into agent or orchestrator code. Proof: add a
second pack later (for example clinic appointment booking) without
changing the core.

## 8. Technology

| Area           | Choice                                           | Alternatives considered        |
|----------------|--------------------------------------------------|--------------------------------|
| Frontend       | React + Vite                                     | Next.js, Streamlit             |
| API            | FastAPI + Pydantic                               | Django, Flask                  |
| Live updates   | Server-sent events                               | WebSockets, polling            |
| Orchestrator   | Own state machine                                | LangGraph, CrewAI, Temporal    |
| Database       | PostgreSQL + SQLAlchemy                          | SQLite, MongoDB                |
| Job queue      | A Postgres table                                 | Celery, Redis                  |
| Models         | Lower-cost Chinese models behind our own adapter | Self-hosted open-weight models |
| Sandbox        | Docker                                           | MicroVMs, later                |
| Code           | Git + GitHub                                     | GitLab                         |
| Platform tests | pytest, Ruff                                     |                                |
| Generated apps | FastAPI, simple web pages, SQLite                | React + Postgres, Streamlit    |
| Hosting        | Docker on one server                             | Render, Railway, AWS           |

Model choice is a configuration setting. Test two or three models on the
same tasks and compare cost per finished task.

## 9. Shared contracts

All three of us agree these before writing anything else. They live in
backend/schemas/. Change them only by a pull request that all three
approve.

from typing import Literal  
from pydantic import BaseModel  
  
class BusinessRule(BaseModel):  
id: str  
text: str  
source: Literal\["domain_pack", "user"\]  
  
class Criterion(BaseModel):  
id: str  
text: str  
rule_ids: list\[str\] = \[\]  
  
class Spec(BaseModel):  
project_id: str  
version: int  
summary: str  
features: list\[str\]  
rules: list\[BusinessRule\]  
criteria: list\[Criterion\]  
out_of_scope: list\[str\] = \[\]  
assumptions: list\[str\] = \[\]  
  
class Task(BaseModel):  
id: str  
title: str  
description: str  
criterion_ids: list\[str\]  
depends_on: list\[str\] = \[\]  
  
class Design(BaseModel):  
spec_version: int  
overview: str  
data_model: str  
endpoints: list\[str\]  
tasks: list\[Task\]  
  
class RunResult(BaseModel):  
task_id: str  
status: Literal\["done", "blocked", "failed"\]  
branch: str  
commit: str \| None = None  
changed_files: list\[str\] = \[\]  
summary: str  
tokens_used: int  
  
class Failure(BaseModel):  
criterion_id: str  
steps: str  
expected: str  
actual: str  
  
class TestReport(BaseModel):  
task_id: str  
commit: str  
passed: int  
total: int  
failures: list\[Failure\] = \[\]  
  
class Review(BaseModel):  
task_id: str  
commit: str  
verdict: Literal\["approve", "changes"\]  
findings: list\[str\] = \[\]  
  
class ChangeRequest(BaseModel):  
project_id: str  
kind: Literal\["bug", "change", "feature"\]  
description: str

**Harness interface.** Every agent is called the same way, so B and C
can work against a fake version of this from day one.

class AgentConfig(BaseModel):  
name: str  
prompt: str  
tools: list\[str\]  
output_model: type\[BaseModel\]  
max_steps: int = 30  
token_cap: int = 200_000  
  
def run_agent(config: AgentConfig, inputs: BaseModel) -\> BaseModel:  
...

**States**

- Project: intake, spec_approval, design, build, preview_approval,
  live_approval, live, blocked. A change request returns it to intake.

- Task: pending, ready, building, testing, reviewing, done, blocked.

**Database tables:** projects, messages, artifacts (project, type,
version, JSON body), tasks, runs, approvals, events, jobs.

**API**

| Method and path               | Purpose                              |
|-------------------------------|--------------------------------------|
| POST /projects                | Create a project and choose a domain |
| GET /projects/{id}            | State, tasks and artifacts           |
| POST /projects/{id}/messages  | Talk to the PM agent                 |
| POST /approvals/{id}/decision | Approve or reject, with a comment    |
| GET /projects/{id}/events     | Live progress (SSE)                  |
| POST /projects/{id}/changes   | Report a bug or request a change     |

**Repository layout**

backend/  
api/ db/ schemas/  
orchestrator/  
harness/ agents/ context/  
verify/ deploy/  
frontend/  
domains/lending/  
evals/  
docker/

## 10. Team split

All three of us work toward one goal at a time: first the harness, then
a thin pipeline around it, then the layers. Each person owns a clear
piece of each stage.

| Stage             | Person A                                                                           | Person B                                                                 | Person C                                                                                    | Done when                                                   |
|-------------------|------------------------------------------------------------------------------------|--------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| 1\. Harness       | **Agent core:** loop, model adapter, output validation, limits, context management | **Tools and safety:** read, edit, search, run, sandbox, permissions, Git | **Sessions and visibility:** checkpoints, resume, event log, terminal interface, eval tasks | The harness completes the eval tasks from a written request |
| 2\. Thin pipeline | Requirements conversation and spec                                                 | Design document and task list from the spec                              | Orchestrator, approvals, passing tasks to the harness, running tests                        | A requirement becomes a tested app                          |
| 3\. Layers        | Assigned after stage 2                                                             | Assigned after stage 2                                                   | Assigned after stage 2                                                                      | See section 12                                              |

Names are still to be assigned (question Q5). Give the agent core to the
strongest Python developer.

## 11. How to start

### 11.1 Everyone, first week

1.  Read this document and settle the first open questions in section
    15.

2.  Set up the repository, the payout useabove, Docker Postgres and
    Ruff.

3.  Write the schemas together and save one example JSON file for each.
    These examples are everyone’s fake inputs.

4.  Agree the database tables and the harness interface.

5.  Get a model API key and set a spending limit. Keep keys out of Git.

### 11.2 Agree the harness interfaces together

Do this before splitting up. With these fixed, each person can build
against a fake version of the others.

from typing import Literal, Protocol  
from pydantic import BaseModel  
  
class ToolResult(BaseModel):  
ok: bool  
output: str  
  
class Tool(Protocol):  
name: str  
description: str  
input_model: type\[BaseModel\]  
def run(self, args: BaseModel, workspace: str) -\> ToolResult: ...  
  
class Event(BaseModel):  
run_id: str  
step: int  
kind: Literal\["model_call", "tool_call", "tool_result", "limit",
"done", "error"\]  
data: dict

### 11.3 Person A: agent core

**Learn first:** tool calling in model APIs, Pydantic, token counting.

1.  Write the model adapter: messages and tools in, reply and token
    count out.

2.  Write the loop with a step limit, using one fake tool.

3.  Add output validation with retry.

4.  Add token caps and stop on repeated errors.

5.  Add context management: trim long output and summarise old steps.

**First milestone:** with B’s tools, the loop fixes a failing test
without help.

### 11.4 Person B: tools and safety

**Learn first:** Python subprocess, Docker, Git branches.

1.  Write read, edit, search and run against the Tool interface, with
    tests.

2.  Block paths outside the workspace.

3.  Run commands inside Docker with time, memory and network limits.

4.  Add permission rules per agent.

5.  Add Git branch and commit tools.

**First milestone:** all tools pass their tests, and blocked actions are
refused.

### 11.5 Person C: sessions and visibility

**Learn first:** JSON logging, state persistence, pytest.

1.  Save every event to a file for each run.

2.  Add checkpoints so a stopped run can resume.

3.  Write a terminal interface that shows progress and asks for
    permission.

4.  Write about 10 eval tasks, each with a check that decides pass or
    fail.

5.  Write the eval runner: pass rate, tokens, time.

**First milestone:** a run can be stopped, resumed and replayed from its
log.

### 11.6 Stage 2: thin pipeline

requirement -\> questions and answers -\> spec \[approve\]  
-\> design and tasks \[approve\] -\> harness builds each task -\> tests

Run it from the terminal and save artifacts as files in the project
folder. The web interface, API and database come in stage 3, using the
same schemas.

## 12. Plan

A rough estimate for three people full-time. Part-time, expect about
double. Model reliability is the biggest unknown.

| Milestone                                          | Weeks  | Done when                                |
|----------------------------------------------------|--------|------------------------------------------|
| Interfaces and setup                               | 1      | Interfaces and schemas merged            |
| Harness                                            | 4      | Eval tasks run with a recorded pass rate |
| Thin pipeline                                      | 2      | A requirement becomes a tested app       |
| Layers: QA, Reviewer, domain pack                  | 2      | Business rules are tested and reviewed   |
| Layers: web app, database, deploy, change requests | 2 to 3 | A change ships and old tests pass        |
| Testing and demo                                   | 1      | Success criteria measured                |

Total: 12 to 13 weeks. If time is shorter, keep the harness and thin
pipeline and reduce the layers.

**Working rules:** one branch per feature, every pull request reviewed
by one teammate, a working main branch, a short sync twice a week, and a
decision recorded here when made.

## 13. Risks

| Risk                             | Response                                                      |
|----------------------------------|---------------------------------------------------------------|
| Parts do not fit together        | Shared schemas, thin path early                               |
| Cheaper models produce weak code | Small tasks, docs search, try a stronger model for hard steps |
| Loops burn budget                | Retry, step and token limits                                  |
| Tests pass but the app is wrong  | Criteria-based tests, hidden acceptance tests, user preview   |
| Scope grows                      | One business, one app stack, one user                         |
| Unsafe generated code            | Sandbox, restricted network, no real data                     |

## 14. Later, not in version 1

Logins and user permissions, multiple client companies, a second domain
pack, connecting a client’s existing repository, parallel Developer
agents, a research agent, stronger isolation, cloud deployment and
compliance work.

## 15. Open questions

| ID  | Question                                               | Ask              | Suggested answer                     | Needed by |
|-----|--------------------------------------------------------|------------------|--------------------------------------|-----------|
| Q1  | Which kind of business for the proof of concept?       | Manager          | Small lender                         | Week 1    |
| Q2  | How long is the project, and full-time or part-time?   | Manager          | Plan for 10 to 11 weeks full-time    | Week 1    |
| Q3  | May project data go to a China-hosted model API?       | Manager          | Use made-up data and confirm         | Week 1    |
| Q4  | What is the model budget, and who pays?                | Manager          | Fixed monthly cap                    | Week 1    |
| Q5  | Who takes Parts A, B and C?                            | Team             | By strength and interest             | Week 1    |
| Q6  | Which models do we test?                               | Team             | DeepSeek, MiniMax, Kimi              | Week 2    |
| Q7  | Where do apps and the platform run?                    | Manager          | One server with Docker               | Week 6    |
| Q8  | Who judges the final demo, and on what?                | Manager          | The success criteria in section 1    | Week 6    |
| Q9  | Must it connect to an existing codebase in version 1?  | Manager          | No, show it through a change request | Week 4    |
| Q10 | Should a technical person approve designs in real use? | Team and manager | Optional setting                     | Week 7    |

## Glossary

| Term         | Meaning                                                      |
|--------------|--------------------------------------------------------------|
| Agent        | A model given a job, tools and limits                        |
| Harness      | The code around the model that runs tools and enforces rules |
| Orchestrator | The code that decides what happens next                      |
| Artifact     | A saved, structured output such as a spec or report          |
| Domain pack  | The business knowledge plugged into the core                 |
| Sandbox      | An isolated place to run code                                |
| Eval         | A repeatable test of how well the platform performs          |

