# ADR-B002: Contract fixes after audit
- Status: accepted once all three approve the pull request
- RunResult: task_id, status (done, blocked, failed), branch="", commit, changed_files, summary, tokens_used, run_id, reason. A limit hit is "blocked".
- run_agent(config: AgentConfig, inputs: BaseModel, ctx: RunContext) -> RunResult. RunContext holds model, tools, sandbox, policy, event log.
- Event: ts is an ISO string.
- AgentConfig: model is a string, escalate_to is separate, Limits has defaults.
- How to undo: git revert the M37 merge.
