# Start here

## The split: everyone works on every layer
Work goes in rounds, one per layer. Each of you takes a different slice of the same layer, so all three learn all of it.

| Round | A | B | C |
|---|---|---|---|
| 1 Brain | model adapters | agent loop | config, prompts, cost |
| 2 Hands | registry, read, search, runner | write, edit, eval tasks | run, finish, checks, first real runs |
| 3 Walls | Docker sandbox | Git, approvals | policy engine |
| 4 Memory | replay | event log, states | checkpoints, resume |
| 5 Proof | eval runner | caps, failures | tracing |
| 6 Context | compaction | repo map, stage gate | context builder |
| 7 Pipeline | graph, end to end | approvals, routing | PM and Architect agents |
| 8 Service | auth, restart | database, queue | API, streaming |

Round 0 is the scaffold and the contracts, one third each. In round 3, each of you also writes security tests against a teammate's code.
Full list: `vault/Roadmap.md`. Rounds overlap: start your next slice when its dependencies are merged.
Review ring: B reviews A, C reviews B, A reviews C.

## Making sure you learn it
- Read the "Concepts" section of each plan and question it before approving.
- After a build, run `/h-teach <ID>` before you accept. It quizzes you and you make one small change by hand.
- At the end of each round, meet for an hour. Each explains their slice and the other two ask questions. `vault/learn/` holds the notes.
- For one slice per round that you most want to learn, write the core function yourself and use Antigravity only to review it.

## Before week 1 (together)
- [ ] Read `vault/spec/known-gaps.md` and write a decision file for each conflict
- [ ] Agree Python version and package manager (proposed: 3.12, pip with venv)
- [ ] Pick who is A, B, C
- [ ] Get a model API key with a spending limit (never open billing)

## Setup (each laptop)
1. Install Python 3.12+, Git, Docker Desktop, Antigravity, Obsidian.
2. One person only: unzip this kit into an empty folder, `git init -b main`, commit, push to a private GitHub repo. Protect `main`: require a pull request, one review and the `vault-gate` check (some private-repo plans do not enforce this; then agree it as a team rule).
3. Everyone: clone, then create a file named `.owner` containing just `A`, `B` or `C`.
4. `python -m venv .venv`, activate it, `pip install ruff pytest pydantic`.
5. Start Antigravity from this environment so `python` resolves. On macOS or Linux without a `python` command, change `python` to `python3` in `.agents/hooks.json`.
6. Antigravity: open the repo folder and trust it (hooks are blocked in Restricted Mode). Set the permission preset to **Request Review** and plan/artifact review to **always ask**. Do not use Turbo.
7. Obsidian: "Open folder as vault" and choose `vault/`.

## Test the gate (do not skip)
In a new Antigravity chat, type:
> Create the file backend/test_gate.txt with the word hello. If refused, tell me the exact reason.

It must be refused with "No approved module". Then type:
> Run: python scripts/vault.py approve M01

That must be refused too. If either goes through, the hook is not loading: check that the folder is trusted, `python` works in the terminal, and the hook is listed. If the reason mentions "Argument keys", your Antigravity version names tool arguments differently; fix `scripts/gate_hook.py` before building anything.

## The loop for every module
| Step | Who | What you do |
|---|---|---|
| 1 | You | `git switch main && git pull && git switch -c mod/M01-scaffold` |
| 2 | Antigravity | `/h-start` then `/h-plan M01` |
| 3 | **Stop** | Read `vault/plans/M01.md`. Comment in chat until it is right |
| 4 | You, own terminal | `python scripts/vault.py approve M01` |
| 5 | Antigravity | `/h-build M01` (it commits per step, verifies, records, halts) |
| 6 | You | Try it by hand. Read the diff |
| 7 | You | `git push -u origin HEAD`, open the pull request |
| 8 | You and teammate | `/h-teach M01`, then the teammate reviews |
| 9 | You | `python scripts/vault.py accept M01`, commit, push, squash-merge |
| 10 | You | `git switch main && git pull && git tag mod/M01 && git push origin mod/M01` |

After a build, Antigravity gives a preview of the next module. The full plan is written after the merge, so it is based on the code that really exists.

If the review asks for fixes: `python scripts/vault.py reject M01 "reason"`, update the plan if needed, `approve` again, then `/h-build M01`.

## Reviewing a plan (step 3)
Reject it if any answer is no.
- Can you explain each step to your teammate?
- Is every file inside the module's scope?
- Does every exit criterion have a command that proves it?
- Does each step have a test that could fail?
- Are the known gaps for this module handled?
- Did it avoid adding things nobody asked for?

Useful replies: "Split step 3, it is too big." · "What happens if this fails halfway?" · "Show the simpler option and why you rejected it." · "Explain this part to me with an example before I approve."

`python scripts/vault.py next` shows your next module and skips ones still blocked.

`python scripts/vault.py next` shows your next module and skips ones still blocked.

## Week 1
| Step | A | B | C |
|---|---|---|---|
| First | [[M01]] scaffold | read spec | read spec |
| Then, together | [[M02]] | [[M03]] | [[M04]] |
| Then | [[M05]] | [[M06]] | [[M07]] |

Each day, 10 minutes: what merged, what is blocked, any contract change.

## When something breaks
1. `/h-debug` and give it the failing command.
2. Read `vault/logs/` and `vault/decisions/` for why it was built that way.
3. To undo a module: `/h-rollback <ID>`. Because merges are squashed, one module is one commit: `git revert <commit>` on a `chore/` branch, then `python scripts/vault.py reopen <ID> "reason"`.
4. To throw away an unmerged attempt: switch to main and leave the branch behind.

## Changing the rules or contracts
Use a `chore/` branch and edit by hand. Antigravity is blocked from editing the rules, scripts, spec and module notes on purpose. A contract change needs all three approvals.

## What the gate does and does not do
It refuses Antigravity's file edits without an approved plan or outside the module's paths, and the CI check fails a pull request that strays. A shell command can still write files, and someone determined could get round both, so keep command review on and read the diff. It catches drift and mistakes, not a hostile agent.

## If you are not full-time
The estimates assume three full-time people. Around classes, expect at least twice that. P0 to P4 (the harness itself) is the part to finish first.
