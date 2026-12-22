---
name: h-plan
description: Write the implementation plan for one harness module, then halt for human approval. Usage /h-plan <ID>.
---
1. Confirm the branch is `mod/<ID>-...`. If not, tell the human the command to create it and stop.
2. Read `vault/modules/<ID>.md`, the spec sections it names, its entries in `vault/spec/known-gaps.md`, accepted decisions, and the module notes of its dependencies.
3. Read the existing code you will touch.
4. Write `vault/plans/<ID>.md` from `vault/templates/plan.md`. Steps must be small (each one commit), each with its test. List every file you will create or change; all must be inside the module's paths.
5. Put anything the spec does not settle under "Questions for you". Give your recommended answer for each.
6. Run `python scripts/vault.py planned <ID>`.
7. STOP. Print: a 5-line summary, the questions, and: "To approve, run in your own terminal: python scripts/vault.py approve <ID>".
Start the plan with a short "Concepts" section: what this layer does, in plain words with one example, and how it connects to the teammates' slices of the same round.
Do not write any code. "Looks good" in chat is not approval; only the status `approved` is.
If the human asks for changes, edit the plan and run `planned` again.
