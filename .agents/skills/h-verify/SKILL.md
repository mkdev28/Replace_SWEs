---
name: h-verify
description: Check a built harness module against its exit criteria and report honestly. Usage /h-verify <ID>.
---
1. Run `python scripts/vault.py verify <ID>` (scope check, ruff, pytest).
2. For each exit criterion in `vault/modules/<ID>.md`, give the command or test that proves it and its real output. "Not checked" is an allowed answer; a guess is not.
3. Check the known-gaps entries for this module are handled.
4. If anything fails, fix within the plan, or stop and report.
5. If everything passes, run /h-close.
