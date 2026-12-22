---
name: h-rollback
description: Plan how to undo a module or step safely. Proposes commands; the human runs the dangerous ones.
---
1. Find the commit: `git log --oneline --decorate` (tags are `mod/<ID>`).
2. Run `python scripts/vault.py dependents <ID>` and warn about every module built on top.
3. Propose `git revert` commands only. Never `reset --hard`, never force push.
4. Say what will be lost and which decision files are now wrong.
5. STOP and wait. After the human reverts, write a log entry with the reason, and tell them to run `python scripts/vault.py reopen <ID> "<reason>"`.
