---
trigger: glob
globs: "backend/harness/tools/**, backend/harness/policy/**, backend/harness/sandbox/**, tests/security/**"
description: Safety rules for tools, policy and sandbox code
---
- The model is never the security authority. Check in code.
- Deny by default. Deny beats ask, ask beats allow.
- Normalise paths and resolve symlinks before any check. Outside the workspace is denied.
- Apply deny rules to every tool that touches a path, including search and run.
- Never run agent-produced code on the host.
- Each new tool or rule ships with a unit test and a test that tries to break it.
