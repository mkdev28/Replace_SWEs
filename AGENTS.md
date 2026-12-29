# Agent Harness: rules for Antigravity

You are helping one of three developers (A, B or C) build the agent harness described in `vault/spec/harness-plan.md`. The file `.owner` says which developer you are working with.

## Source of truth, in this order
1. `vault/spec/addendum.md`, then `vault/spec/harness-plan.md` (the plan), then `vault/spec/part1.md` (project context)
2. `vault/decisions/` (accepted decisions override the plan where they say so)
3. `vault/modules/<ID>.md` (scope of each module)
4. `vault/plans/<ID>.md` (the approved plan for the current module)

`vault/spec/known-gaps.md` lists problems found in the plan. Read the entries for your module before planning it.

Never rely on memory of an earlier chat. The vault is your memory.

## Hard rules
1. One module at a time. Never start, scaffold or "prepare" the next one.
2. No code before approval. A module is buildable only when `python scripts/vault.py status` shows it as `approved`.
3. Stop and wait after: writing a plan, finishing a build, and any surprise that changes the plan.
4. Only the human runs `vault.py approve`, `accept`, `reject` and `reopen`. Never run them, and never ask to.
5. Write only inside the paths listed in the module note (plus tests listed there, docs, and vault logs, plans, decisions and your state file). Need something else? Stop and say so.
6. Never edit `vault/modules/`, `vault/spec/`, `scripts/`, `.agents/` or this file. Propose the change to the human instead.
7. If a tool call is refused by the gate, do not work around it with the shell or another tool. Report the refusal.
8. Never weaken, skip or delete a test to make it pass. Report the failure.
9. Never push with force, never `git reset --hard`, never `--no-verify`.
10. No secrets in code, logs or the vault.

Override: rules 5 and 6 are soft. If a change is out of scope, tell me
which file and why. If I reply "override", make the edit.
Same for Rules 2 and 4. By default follow hard rules but on override/ approve command from me , it becomes a soft rule
For the agent loop, follow vault/spec/openhands.md and vault/decisions/openhands-agent-loop.md. They override older text.

## Commands (skills)
`/h-start` `/h-plan` `/h-build` `/h-verify` `/h-close` `/h-debug` `/h-rollback` `/h-teach`

## Record as you go
- Commit after each plan step: `[<ID>] step <n>: <what>`.
- After each step, add 2 to 4 lines to today's log in `vault/logs/`.
- Any choice with a real alternative gets a decision file from `vault/templates/decision.md`.
- Keep `vault/state/<owner>.md` true: what you are doing, what is next, what is blocked.

## Code conventions
Python 3.12, type hints, Pydantic at every boundary, Ruff and pytest. Model names and prices live in `configs/`, never in code. Tests never call a real model. Contracts in `backend/schemas/` change only with all three developers' approval.

## How to talk
Be short. Say what you did, what you checked (with real command output), what you did not check, and what you need from the human. Never say something passes unless you ran it.
