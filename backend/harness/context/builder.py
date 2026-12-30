from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.harness.context.trim import estimate_tokens, trim_output


class ContextBudgets(BaseModel):
    """Token and per-section character budgets for ContextBuilder (H5.6)."""

    max_tokens: int = Field(default=16_000, gt=0)
    plan_file_chars: int = Field(default=4_000, ge=0)
    repo_map_chars: int = Field(default=8_000, ge=0)
    relevant_files_chars: int = Field(default=12_000, ge=0)
    min_recent_messages: int = Field(default=2, ge=0)


class ContextSections(BaseModel):
    """Six H5.6 context sections in fixed cache-friendly order."""

    # Stable prefix (steps 1-3)
    agent_rules: str = ""
    project_instructions: str = ""
    task: str = ""
    acceptance_criteria: list[str] = Field(default_factory=list)
    domain_rules: list[str] = Field(default_factory=list)

    # Dynamic suffix (steps 4-5)
    plan_file: str = ""
    repo_map: str = ""
    relevant_files: dict[str, str] = Field(default_factory=dict)


class BuiltContext(BaseModel):
    """Assembled messages, stable prefix, and token-budget accounting."""

    prefix_messages: list[dict[str, Any]]
    dynamic_messages: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    estimated_tokens: int
    trimmed_sections: list[str] = Field(default_factory=list)


def _format_stable_system(sections: ContextSections) -> str:
    parts: list[str] = []
    if sections.agent_rules.strip():
        parts.append(f"## Agent Role & Rules\n{sections.agent_rules.strip()}")
    if sections.project_instructions.strip():
        parts.append(f"## Project Instructions\n{sections.project_instructions.strip()}")
    return "\n\n".join(parts)


def _format_stable_task(sections: ContextSections) -> str:
    parts: list[str] = []
    if sections.task.strip():
        parts.append(f"## Task\n{sections.task.strip()}")
    if sections.acceptance_criteria:
        criteria = "\n".join(f"- {item}" for item in sections.acceptance_criteria)
        parts.append(f"## Acceptance Criteria\n{criteria}")
    if sections.domain_rules:
        numbered = "\n".join(
            f"{idx}. {rule}" for idx, rule in enumerate(sections.domain_rules, start=1)
        )
        parts.append(f"## Domain Rules\n{numbered}")
    return "\n\n".join(parts)


def _format_relevant_files(files: dict[str, str]) -> str:
    if not files:
        return ""
    blocks = [f"### {path}\n{files[path]}" for path in sorted(files)]
    return "\n\n".join(blocks)


def _trim_text(text: str, max_chars: int) -> tuple[str, bool]:
    if max_chars <= 0:
        return ("", bool(text))
    if len(text) <= max_chars:
        return (text, False)
    head = max_chars // 2
    tail = max_chars - head
    return (trim_output(text, head_chars=head, tail_chars=tail), True)


def _group_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group recent messages into atomic turns so tool_calls and tool results stay paired."""
    turns: list[list[dict[str, Any]]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            idx += 1
            while idx < n and messages[idx].get("role") == "tool":
                group.append(messages[idx])
                idx += 1
            turns.append(group)
        else:
            turns.append([msg])
            idx += 1
    return turns


class ContextBuilder:
    """Assembles H5.6 context in fixed order with per-section and total token budgets."""

    def __init__(self, budgets: ContextBudgets | None = None) -> None:
        self._budgets = budgets or ContextBudgets()

    def build_prefix(self, sections: ContextSections) -> list[dict[str, Any]]:
        """Build the deterministic, cacheable stable prefix (sections 1-3)."""
        prefix: list[dict[str, Any]] = []
        sys_text = _format_stable_system(sections)
        if sys_text:
            prefix.append({"role": "system", "content": sys_text})
        task_text = _format_stable_task(sections)
        if task_text:
            prefix.append({"role": "user", "content": task_text})
        return prefix

    def build(
        self,
        sections: ContextSections,
        recent_steps: list[dict[str, Any]] | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> BuiltContext:
        """Assemble all 6 H5.6 sections in fixed order within `ContextBudgets`."""
        prefix = self.build_prefix(sections)
        trimmed: list[str] = []

        plan_text, plan_cut = _trim_text(sections.plan_file.strip(), self._budgets.plan_file_chars)
        if plan_cut:
            trimmed.append("plan_file")

        repo_map_text, map_cut = _trim_text(sections.repo_map.strip(), self._budgets.repo_map_chars)
        if map_cut:
            trimmed.append("repo_map")

        rel_text, rel_cut = _trim_text(
            _format_relevant_files(sections.relevant_files),
            self._budgets.relevant_files_chars,
        )
        if rel_cut:
            trimmed.append("relevant_files")

        turns = _group_turns(list(recent_steps or []))

        def _assemble_dynamic() -> list[dict[str, Any]]:
            dyn: list[dict[str, Any]] = []
            if plan_text:
                dyn.append({"role": "user", "content": f"## Plan File\n{plan_text}"})
            if repo_map_text or rel_text:
                sec5_parts: list[str] = []
                if repo_map_text:
                    sec5_parts.append(f"## Repo Map\n{repo_map_text}")
                if rel_text:
                    sec5_parts.append(f"## Relevant Files\n{rel_text}")
                dyn.append({"role": "user", "content": "\n\n".join(sec5_parts)})
            for group in turns:
                dyn.extend(group)
            return dyn

        dynamic = _assemble_dynamic()
        total = estimate_tokens(prefix + dynamic, tools=tools)

        # Enforce total max_tokens by trimming dynamic sections, then oldest recent turns.
        if total > self._budgets.max_tokens and rel_text:
            rel_text = ""
            if "relevant_files" not in trimmed:
                trimmed.append("relevant_files")
            dynamic = _assemble_dynamic()
            total = estimate_tokens(prefix + dynamic, tools=tools)

        if total > self._budgets.max_tokens and repo_map_text:
            repo_map_text = ""
            if "repo_map" not in trimmed:
                trimmed.append("repo_map")
            dynamic = _assemble_dynamic()
            total = estimate_tokens(prefix + dynamic, tools=tools)

        if total > self._budgets.max_tokens and plan_text:
            plan_text = ""
            if "plan_file" not in trimmed:
                trimmed.append("plan_file")
            dynamic = _assemble_dynamic()
            total = estimate_tokens(prefix + dynamic, tools=tools)

        while total > self._budgets.max_tokens and len(turns) > 1:
            remaining_msgs = sum(len(g) for g in turns[1:])
            if remaining_msgs < self._budgets.min_recent_messages:
                break
            turns.pop(0)
            if "recent_steps" not in trimmed:
                trimmed.append("recent_steps")
            dynamic = _assemble_dynamic()
            total = estimate_tokens(prefix + dynamic, tools=tools)

        return BuiltContext(
            prefix_messages=prefix,
            dynamic_messages=dynamic,
            messages=[*prefix, *dynamic],
            estimated_tokens=total,
            trimmed_sections=trimmed,
        )
