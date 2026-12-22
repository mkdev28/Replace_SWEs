# ADR-A02: Stdlib urllib transport for OpenAICompatibleAdapter
- Date: 2026-12-22
- Module: M05
- Status: proposed
## Context
`.github/workflows/ci.yml` installs only `ruff`, `pytest`, and `pydantic`, and `M05` paths are scoped to `backend/harness/adapters/*` and `tests/unit/adapters/*`.
## Options
1. Add `httpx` or `openai` to `ci.yml` on a separate `chore/` branch.
2. Use Python stdlib `urllib.request` behind an injectable `Transport` callable.
## Decision and why
Option 2 keeps `M05` zero-dependency and CI green while keeping HTTP transport swappable in one line if streaming or connection pooling is needed later.
## How to undo it
Replace `_default_transport` in `backend/harness/adapters/openai_compat.py` with an `httpx` or `openai` client transport.
## Commit
`02bec6a`
