---
name: h-close
description: Record a finished harness module, hand it to the human for review and halt. Usage /h-close <ID>.
---
1. Finish the log: what was built, how to try it, what is left, known weaknesses.
2. Make sure each real choice has a decision file.
3. Update `vault/state/<owner>.md`.
4. Run `python scripts/vault.py review <ID>` and commit the vault changes.
5. Print for the human: a manual way to try the module, the files to read first, then these commands:
   git push -u origin HEAD        (open the pull request)
   python scripts/vault.py accept <ID>   (after your teammate has reviewed it)
6. Run `python scripts/vault.py next` and give a short PREVIEW of the next module (goal, dependencies, open questions). Do not create its plan file, branch or code.
7. STOP.
The full plan for the next module is written by /h-plan after this one is accepted and merged.
