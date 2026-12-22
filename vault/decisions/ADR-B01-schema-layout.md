# ADR-B01: M03 schema layout, ToolCall import, and validation defaults
- Date: 2026-12-22
- Module: M03
- Status: accepted
## Context
`M02` (A), `M03` (B), and `M04` (C) all define contracts inside `backend/schemas/`. Three design choices affected cross-module imports and validation behavior: how `Policy.check` imports `ToolCall` from `backend.schemas.model`, whether `backend/schemas/__init__.py` re-exports classes, and whether Pydantic models forbid extra fields.
## Options
1. Separate domain files (`tool.py`, `policy.py`, `sandbox.py`), leave `__init__.py` empty, use normal runtime `from backend.schemas.model import ToolCall`, and keep default Pydantic `BaseModel` behavior.
2. Re-export all contracts in `backend/schemas/__init__.py` and/or enforce `ConfigDict(extra="forbid")` in `M03` alone.
## Decision and why
Chose Option 1:
- `from backend.schemas.model import ToolCall` works cleanly at runtime now that `M02` is merged.
- Leaving `backend/schemas/__init__.py` untouched prevents merge conflicts across `M02`/`M03`/`M04`.
- Keeping default Pydantic `BaseModel` settings avoids breaking `M02`/`M04` callers unless A, B, and C explicitly agree on `extra="forbid"` together.
## How to undo it
Add re-exports in `backend/schemas/__init__.py` or add `model_config = ConfigDict(extra="forbid")` on `BaseModel` subclasses with A, B, and C's agreement.
## Commit
Recorded in `[M03] close: record review, ADR-B01, and state`.
