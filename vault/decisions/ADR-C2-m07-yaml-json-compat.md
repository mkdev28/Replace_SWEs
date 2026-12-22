# ADR-C2: JSON-compatible YAML for configs without PyYAML in CI
- Date: 2026-12-22
- Module: M07
- Status: proposed
## Context
`.github/workflows/ci.yml` installs only `ruff`, `pytest`, and `pydantic` (outside `M07` scope), and `H9` specifies `configs/models.yaml`, `configs/prices.yaml`, and `configs/agents/developer.yaml`.
## Options
1. Store `configs/*.yaml` as JSON-compatible YAML (valid YAML 1.2 and valid JSON), using `yaml.safe_load` when `pyyaml` is installed and `json.loads` otherwise.
2. Require `pyyaml` immediately and modify `ci.yml` outside `M07` scope.
## Decision and why
Chose Option 1 so `M07` stays strictly inside its module paths and passes CI immediately, while remaining 100% compatible with `pyyaml` when added later.
## How to undo it
Add `pyyaml` to `ci.yml` / `.venv` and rewrite `configs/*.yaml` in block YAML syntax if preferred; `config.py` already supports `yaml.safe_load`.
## Commit
Recorded in M07 vault close commit.
