---
name: h-start
description: Start a work session on the harness; reload progress from the vault and say what is next.
---
1. Read `.owner`, then `vault/state/<owner>.md` and the newest log in `vault/logs/` for that owner.
2. Run `python scripts/vault.py status` and `python scripts/vault.py next`.
3. Run `git status` and `git log --oneline -8`.
4. Report in under 10 lines: current module and status, last thing done, what is blocked, the one next action.
5. If the vault and git disagree, say so and stop. Do not repair it without being asked.
Do not write code in this skill.
