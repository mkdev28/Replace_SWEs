# ADR-A03: Sandbox network off by default and prebuilt image (H14 H9, known-gap #8)
- Date: 2026-12-23
- Module: M15
- Status: proposed
## Context
Known-gap #8 flagged that `pip install` was listed in allowed commands while H5.5 / H14 (`H9`) disable network access inside the sandbox. Known-gap #3 flagged that `python` could rewrite protected tests if the workspace is mounted read-write.
## Options
1. Enable full internet access or allow `pip install` directly in the sandbox container.
2. Run every sandbox container with `--network=none`, preinstall `pytest`, `ruff`, `pydantic`, and `git` in `docker/sandbox.Dockerfile`, and overlay protected paths (`tests/protected`, `.github`, `policies`, `.env`) as `:ro` bind mounts. Add an internal-network + egress-proxy allowlist later only if dynamic package installs are needed.
## Decision and why
Option 2 keeps untrusted agent code completely offline and prevents `python` from mutating protected tests at the kernel mount level (`docs/sandbox-network.md`).
## How to undo it
Set `network_mode` on `DockerSandboxConfig` to an internal Docker network with an egress proxy and pass proxy env vars.
## Commit
`634d4ec`, `a1c244d`
