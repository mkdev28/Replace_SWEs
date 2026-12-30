# Open points (all PROPOSED until a decision file accepts them)

Resolved by `addendum.md`: missing contracts, H14, blocked write/search/finish, denied finish, protected-path mounts, hidden tests, developer test folder.

## Conflicts between Part 1 and Part 2
| Topic | Part 1 says | Part 2 says | Proposed | Module |
|---|---|---|---|---|
| Orchestrator | own state machine (8) | LangGraph (H2) | LangGraph | [[M30]] |
| Frontend | React + Vite (8) | Next.js (H2) | decide before any web UI | none yet |
| First models | DeepSeek, MiniMax, Kimi (Q6) | Groq (H2) | test two, one through Groq | [[M05]] |
| Sandbox network | package registries (6.6) | none (H14 H9) | none | [[M15]] |
| Team split | by area (10) | not assigned | layer rounds in `Roadmap.md` | all |

## Fixes to the addendum
| # | Gap | Proposed fix | Module |
|---|---|---|---|
| 1 | `run_agent(config, inputs)` has no way to pass a fake model or sandbox; H5.1 uses `ctx`. | `run_agent(config, inputs, ctx)`. | [[M02]] [[M06]] |
| 2 | `Tool.run(args, workspace)` gives `run` no sandbox and `finish` no output model. | Pass the sandbox when building `run`; set finish `input_model` to the output model. | [[M03]] [[M10]] |
| 3 | `complete(state, call.args)` returns a raw dict; failed finishes are not counted. | Return the validated model; count each failed check. | [[M06]] |
| 4 | `pip install` is allowed but the network is off. | Remove it; put packages in the image. | [[M14]] [[M15]] |
| 5 | `search` does not deny `*.pem`. | Same deny list as `read`. | [[M14]] |
| 6 | Restoring protected paths before comparing would hide tampering. | Check the diff first, then restore. | [[M10]] [[M15]] |
| 7 | A `conftest.py` in `tests/dev` can change which other tests run. | Run protected and hidden tests in a separate pytest call that does not load `tests/dev`. | [[M10]] |
| 8 | Hidden test output must not reach the model. | Run hidden checks only after the run ends. | [[M12]] [[M23]] |
| 9 | State table has no `retrying -> suspended`. | Add it. | [[M20]] |
| 10 | Replay needs the full model reply in each event. | Store it. | [[M20]] [[M22]] |
| 11 | H14 H2 gives no actual Python version or package manager. | Python 3.12, pip with venv. | [[M01]] |
| 12 | M47 asks whether OpenHands installs and runs on Windows, but current devbox and CI are Linux-only. | Defer Windows testing for now (Linux-only for M47–M49; revisit if Windows support is required later). | [[M47]] |

## Not covered by M01 to M36
QA, Reviewer and DevOps agents, the domain pack, the web UI, deploy and change requests (Part 1, section 12). Plan these after the pipeline works.


M21 resume (7f0c190): a second resume can bring back discarded history and lose edits; resuming after a partial log line corrupts the log; reopen without base_commit uses the main repo's HEAD; repeated-call counts reset. Fix before anything depends on resume.