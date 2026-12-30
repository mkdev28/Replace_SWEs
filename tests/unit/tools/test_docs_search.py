from pathlib import Path

import pytest

from backend.harness.tools.docs_search import (
    MAX_LINE_CHARS,
    MAX_OUTPUT_CHARS,
    DocsSearchInput,
    DocsSearchTool,
)


def _try_symlink(link_path: Path, target_path: Path) -> None:
    try:
        link_path.symlink_to(target_path)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow creating symlinks: {exc}")


def test_docs_search_filters_to_doc_extensions_and_skips_secrets(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "docs").mkdir(parents=True)
    (ws / "src").mkdir(parents=True)
    (ws / "docs" / "guide.md").write_text("Use cost_cap_usd to limit spend.\n", encoding="utf-8")
    (ws / "README.rst").write_text("See cost_cap_usd in config.\n", encoding="utf-8")
    (ws / "notes.txt").write_text("Note: cost_cap_usd defaults to None.\n", encoding="utf-8")
    (ws / "src" / "config.py").write_text("cost_cap_usd = None\n", encoding="utf-8")
    (ws / ".env.txt").write_text("cost_cap_usd=secret_env_txt\n", encoding="utf-8")
    (ws / "key.pem").write_text("cost_cap_usd=secret_pem\n", encoding="utf-8")

    res = DocsSearchTool().run(DocsSearchInput(pattern="cost_cap_usd"), str(ws))
    assert res.ok is True
    assert "docs/guide.md:1:" in res.output
    assert "README.rst:1:" in res.output
    assert "notes.txt:1:" in res.output
    assert "src/config.py" not in res.output
    assert ".env.txt" not in res.output
    assert "key.pem" not in res.output


def test_docs_search_skips_symlinks_to_secrets_and_outside_files(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("TOKEN_MATCH outside\n", encoding="utf-8")
    secret_env = ws / ".env"
    secret_env.write_text("TOKEN_MATCH inside_env\n", encoding="utf-8")
    (ws / "doc.md").write_text("TOKEN_MATCH visible_doc\n", encoding="utf-8")

    _try_symlink(ws / "leak_env.md", secret_env)
    _try_symlink(ws / "leak_outside.md", outside)

    res = DocsSearchTool().run(DocsSearchInput(pattern="TOKEN_MATCH"), str(ws))
    assert res.ok is True
    assert "doc.md:1:" in res.output
    assert "leak_env.md" not in res.output
    assert "leak_outside.md" not in res.output
    assert "inside_env" not in res.output
    assert "outside" not in res.output


def test_docs_search_caps_long_line_and_total_output_budget(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "docs").mkdir(parents=True)
    very_long_line = "NEEDLE " + ("x" * 1000)
    (ws / "docs" / "long.md").write_text(
        "\n".join(f"{very_long_line} #{i}" for i in range(40)),
        encoding="utf-8",
    )

    res = DocsSearchTool().run(DocsSearchInput(pattern="NEEDLE", max_hits=100), str(ws))
    assert res.ok is True
    assert len(res.output) <= MAX_OUTPUT_CHARS
    assert "truncated" in res.output
    hit_lines = [ln for ln in res.output.splitlines() if ln.startswith("docs/long.md:")]
    assert hit_lines
    for ln in hit_lines:
        _, content = ln.split(": ", 1)
        assert len(content) <= MAX_LINE_CHARS


def test_docs_search_policy_allows_missing_path_and_denies_secrets(tmp_path: Path) -> None:
    from backend.harness.policy.engine import PolicyEngine, load_policy
    from backend.schemas.model import ToolCall

    ws = tmp_path / "ws"
    ws.mkdir()
    policy = load_policy(Path("policies/developer.yaml"))
    engine = PolicyEngine(policy, workspace=ws)

    # Missing path defaults to "." and is allowed.
    no_path = engine.check(
        "developer",
        ToolCall(id="p1", name="docs_search", args={"pattern": "cost_cap"}),
    )
    assert no_path.action == "allow"

    doc_path = engine.check(
        "developer",
        ToolCall(id="p2", name="docs_search", args={"pattern": "cost_cap", "path": "docs/guide.md"}),
    )
    assert doc_path.action == "allow"

    for secret in (".env", ".env.txt", "certs/key.pem"):
        denied = engine.check(
            "developer",
            ToolCall(id="p3", name="docs_search", args={"pattern": "x", "path": secret}),
        )
        assert denied.action == "deny"
