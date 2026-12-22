---
name: h-debug
description: Investigate a failure in the harness by finding the cause before changing code.
---
1. Reproduce it with one command. Paste the real output.
2. Read the logs in `vault/logs/`, the decisions, and `git log -p` for the files involved. Name the commit or decision that introduced the behaviour.
3. State one hypothesis and the check that would disprove it. Run the check.
4. Add a failing test that shows the bug, then propose the fix.
5. If the fix is outside the current module's paths, stop and tell the human which module owns it.
6. Record cause and fix in today's log.
