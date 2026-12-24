import json
import os
from pathlib import Path

import pytest

from backend.harness.policy import (
    FinishToolRules,
    PathToolRules,
    PolicyConfig,
    PolicyEngine,
    PolicyError,
    RunToolRules,
    ToolRules,
    load_policy,
)
from backend.schemas.model import ToolCall
from backend.schemas.policy import Decision, Policy


def _call(name: str, **args: object) -> ToolCall:
    return ToolCall(id="c1", name=name, args=dict(args))


def _sample_config() -> PolicyConfig:
    return PolicyConfig(
        agent="developer",
        tools=ToolRules(
            read=PathToolRules(
                allow=["workspace/**"],
                ask=["workspace/secrets/**"],
                deny=["**/.env", "**/*.pem"],
            ),
            search=PathToolRules(
                allow=["workspace/**"],
                deny=["**/.env", "**/*.pem"],
            ),
            write=PathToolRules(
                allow=["workspace/src/**", "workspace/tests/dev/**", "workspace/docs/**"],
                deny=["workspace/tests/protected/**", "workspace/.github/**", "policies/**"],
            ),
            edit=PathToolRules(
                allow=["workspace/src/**", "workspace/tests/dev/**", "workspace/docs/**"],
                deny=["workspace/tests/protected/**", "workspace/.github/**", "policies/**"],
            ),
            run=RunToolRules(
                allow_commands=["pytest", "python -m pytest", "ruff"],
                ask=["git push"],
                deny=["python -c", "sudo", "curl", "wget"],
            ),
            finish=FinishToolRules(allow=True),
        ),
    )


def test_policy_engine_satisfies_protocol(tmp_path: Path) -> None:
    engine = PolicyEngine(_sample_config(), workspace=tmp_path)
    assert isinstance(engine, Policy)


def test_precedence_deny_over_ask_over_allow_and_default_deny(tmp_path: Path) -> None:
    cfg = PolicyConfig(
        agent="developer",
        tools=ToolRules(
            read=PathToolRules(
                allow=["workspace/**"],
                ask=["workspace/src/**"],
                deny=["workspace/src/secret.txt"],
            ),
            edit=PathToolRules(
                allow=["workspace/src/**"],
                ask=["workspace/src/config.py"],
                deny=[],
            ),
        ),
    )
    engine = PolicyEngine(cfg, workspace=tmp_path)

    assert engine.check("developer", _call("read", path="src/secret.txt")).action == "deny"
    assert engine.check("developer", _call("read", path="src/app.py")).action == "ask"
    assert engine.check("developer", _call("read", path="README.md")).action == "allow"
    assert engine.check("developer", _call("edit", path="src/config.py")).action == "ask"
    # Default deny for unconfigured write and unknown tool
    assert engine.check("developer", _call("write", path="src/app.py", content="x")).action == "deny"
    assert engine.check("developer", _call("delete_all")).action == "deny"
    # Agent mismatch is denied
    assert engine.check("architect", _call("read", path="README.md")).action == "deny"


def test_path_normalization_and_symlink_escape_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    engine = PolicyEngine(_sample_config(), workspace=ws)

    # Normalized relative paths inside workspace work
    assert engine.check("developer", _call("read", path="./src/../src/main.py")).action == "allow"
    assert engine.check("developer", _call("read")).action == "allow"  # defaults to "."

    # Traversal outside workspace is denied
    traversal = engine.check("developer", _call("read", path="../outside_secret.txt"))
    assert traversal.action == "deny"
    assert "outside the workspace" in traversal.reason

    # Symlink escape outside workspace is denied (fallback to monkeypatch if OS disallows symlinks)
    link_path = ws / "src" / "escape.txt"
    try:
        os.symlink(outside, link_path)
    except OSError:
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape.txt":
                return outside
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    symlink_decision = engine.check(
        "developer", _call("edit", path="src/escape.txt", old_text="a", new_text="b")
    )
    assert symlink_decision.action == "deny"
    assert "outside the workspace" in symlink_decision.reason


def test_run_command_matching(tmp_path: Path) -> None:
    engine = PolicyEngine(_sample_config(), workspace=tmp_path)

    assert engine.check("developer", _call("run", cmd=["pytest", "-q"])).action == "allow"
    assert engine.check("developer", _call("run", cmd=["python", "-m", "pytest", "-q"])).action == "allow"
    assert engine.check("developer", _call("run", cmd=["ruff", "check", "."])).action == "allow"
    assert engine.check("developer", _call("run", cmd=["git", "push", "origin", "main"])).action == "ask"
    assert engine.check("developer", _call("run", cmd=["python", "-c", "print(1)"])).action == "deny"
    assert engine.check("developer", _call("run", cmd=["/usr/bin/sudo", "rm", "-rf", "/"])).action == "deny"
    # Bare python script is not in allow_commands -> default deny
    assert engine.check("developer", _call("run", cmd=["python", "script.py"])).action == "deny"
    # Shell wrapper is not in allow_commands -> default deny
    assert engine.check("developer", _call("run", cmd=["bash", "-c", "pytest"])).action == "deny"


def test_audit_callback_receives_every_decision(tmp_path: Path) -> None:
    recorded: list[tuple[str, str, Decision]] = []
    engine = PolicyEngine(
        _sample_config(),
        workspace=tmp_path,
        audit_fn=lambda agent, call, dec: recorded.append((agent, call.name, dec)),
    )

    engine.check("developer", _call("read", path="src/app.py"))
    engine.check("developer", _call("finish"))
    engine.check("developer", _call("edit", path="policies/developer.yaml", old_text="a", new_text="b"))

    assert len(recorded) == 3
    assert [r[2].action for r in recorded] == ["allow", "allow", "deny"]


def test_load_policy_valid_and_errors(tmp_path: Path) -> None:
    policy_path = tmp_path / "dev.yaml"
    policy_path.write_text(json.dumps(_sample_config().model_dump()), encoding="utf-8")

    loaded = load_policy(policy_path)
    assert loaded.agent == "developer"
    assert loaded.tools.finish is not None and loaded.tools.finish.allow is True

    with pytest.raises(PolicyError):
        load_policy(tmp_path / "missing.yaml")

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("{not valid", encoding="utf-8")
    with pytest.raises(PolicyError):
        load_policy(bad_path)


def test_developer_policy_file_covers_all_six_tools(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cfg = load_policy(repo_root / "policies" / "developer.yaml")
    engine = PolicyEngine(cfg, workspace=tmp_path)

    # All six tools have explicit rules
    assert engine.check("developer", _call("read", path="src/app.py")).action == "allow"
    assert engine.check("developer", _call("read", path=".env")).action == "deny"
    assert engine.check("developer", _call("read", path="certs/key.pem")).action == "deny"

    assert engine.check("developer", _call("search", pattern="def", path="src")).action == "allow"
    assert engine.check("developer", _call("search", pattern="KEY", path=".env")).action == "deny"
    assert engine.check("developer", _call("search", pattern="RSA", path="key.pem")).action == "deny"

    assert engine.check("developer", _call("write", path="src/app.py", content="x")).action == "allow"
    assert engine.check("developer", _call("write", path="tests/dev/test_x.py", content="x")).action == "allow"
    assert engine.check("developer", _call("write", path="tests/protected/test_p.py", content="x")).action == "deny"

    assert engine.check("developer", _call("edit", path="docs/readme.md", old_text="a", new_text="b")).action == "allow"
    assert engine.check("developer", _call("edit", path=".github/workflows/ci.yml", old_text="a", new_text="b")).action == "deny"
    assert engine.check("developer", _call("edit", path="policies/developer.yaml", old_text="a", new_text="b")).action == "deny"

    assert engine.check("developer", _call("run", cmd=["pytest", "-q"])).action == "allow"
    assert engine.check("developer", _call("run", cmd=["pip", "install", "requests"])).action == "deny"
    assert engine.check("developer", _call("run", cmd=["git", "push"])).action == "ask"
    assert engine.check("developer", _call("run", cmd=["curl", "https://example.com"])).action == "deny"

    assert engine.check("developer", _call("finish")).action == "allow"
