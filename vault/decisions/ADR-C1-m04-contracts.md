# ADR-C1: M04 schema conventions without part1.md
- Date: 2026-12-22
- Module: M04
- Status: proposed
## Context
`vault/spec/part1.md` (sections 9 and 11.2, `known-gaps.md` #9) is not yet in the repository, and `H5.7` writes multi-word run states with spaces (`waiting for tool`, `waiting for approval`). Also `known-gaps.md` #6 notes `retrying -> suspended` is missing from `H5.7` and assigned to `M20`.
## Options
1. Use snake_case `RunState` values (`waiting_for_tool`, `waiting_for_approval`), `Event.kind` without `event_id`, and exact `H5.7` transition table until `M20`.
2. Use space-separated `RunState` strings and/or add `retrying -> suspended` early in `M04`.
## Decision and why
Chose Option 1: snake_case `RunState` aligns with `EventKind` and avoids whitespace in JSON/URLs/SQL; `Event.kind` matches `H5.7` ("with these kinds"); keeping the `H5.7` transition table avoids premature divergence from `known-gaps.md` #6 before `M20`.
## How to undo it
Update `RunState` string values in `backend/schemas/state.py`, `Event` fields in `backend/schemas/events.py`, or `ALLOWED_TRANSITIONS` once `part1.md` is added or in `M20` (with all three developers' approval per `AGENTS.md`).
## Commit
Recorded in M04 vault close commit.
