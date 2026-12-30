from backend.harness.context import ContextBudgets, ContextBuilder, ContextSections


def test_fixed_section_order_and_stable_prefix_identical_between_steps() -> None:
    builder = ContextBuilder(
        ContextBudgets(max_tokens=500, plan_file_chars=200, repo_map_chars=200, relevant_files_chars=200)
    )

    base_kwargs = {
        "agent_rules": "You are the Developer agent. Never edit protected tests.",
        "project_instructions": "Use pytest -q and ruff check.",
        "task": "Fix pagination off-by-one bug.",
        "acceptance_criteria": ["All tests pass"],
        "domain_rules": ["Check edge cases", "Keep diffs minimal"],
    }

    step1 = builder.build(
        ContextSections(
            **base_kwargs,
            plan_file="- [ ] Inspect pagination.py",
            repo_map="src/pagination.py: paginate()",
            relevant_files={"src/pagination.py": "def paginate(): pass"},
        ),
        recent_steps=[{"role": "assistant", "content": "Reading pagination.py"}],
    )

    step5 = builder.build(
        ContextSections(
            **base_kwargs,
            plan_file="- [x] Inspect pagination.py\n- [ ] Fix slice end",
            repo_map="src/pagination.py: paginate()\nsrc/app.py: main()",
            relevant_files={"src/pagination.py": "def paginate(): return items[s:e]"},
        ),
        recent_steps=[
            {"role": "assistant", "content": "Reading pagination.py"},
            {"role": "user", "content": "Apply fix"},
            {"role": "assistant", "content": "Edited pagination.py"},
        ],
    )

    # Exit criterion: stable prefix is byte-identical between steps
    assert step1.prefix_messages == step5.prefix_messages
    assert step1.messages[:2] == step5.messages[:2]

    # Verify fixed H5.6 section order
    contents = [m["content"] for m in step5.messages]
    assert "## Agent Role & Rules" in contents[0]
    assert "## Project Instructions" in contents[0]
    assert "## Task" in contents[1]
    assert "## Acceptance Criteria" in contents[1]
    assert "## Domain Rules" in contents[1]
    assert "## Plan File" in contents[2]
    assert "## Repo Map" in contents[3]
    assert "## Relevant Files" in contents[3]
    assert contents[4] == "Reading pagination.py"


def test_budgets_trim_dynamic_sections_and_drop_oldest_turns_preserving_pairs() -> None:
    builder = ContextBuilder(
        ContextBudgets(
            max_tokens=160,
            plan_file_chars=80,
            repo_map_chars=80,
            relevant_files_chars=80,
            min_recent_messages=1,
        )
    )
    sections = ContextSections(
        agent_rules="Rules.",
        task="Fix bug.",
        plan_file="P" * 300,
        repo_map="M" * 300,
        relevant_files={"a.py": "F" * 300},
    )
    recent = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "X" * 400},
        {"role": "assistant", "content": "Final step"},
    ]

    built = builder.build(sections, recent_steps=recent)
    assert built.estimated_tokens <= 160
    assert "recent_steps" in built.trimmed_sections
    # Oldest assistant+tool turn was dropped atomically; no orphan tool message remains
    roles = [m["role"] for m in built.dynamic_messages]
    assert "tool" not in roles
    assert built.messages[-1]["content"] == "Final step"
