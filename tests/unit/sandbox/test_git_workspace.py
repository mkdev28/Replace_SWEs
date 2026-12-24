import inspect
import os
import subprocess
from pathlib import Path

import pytest

from backend.harness.sandbox.git_workspace import (
    GitWorkspace,
    GitWorkspaceError,
    validate_run_id,
)


def _git_init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    env = dict(os.environ)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_AUTHOR_NAME"] = "Test Init"
    env["GIT_AUTHOR_EMAIL"] = "init@local"
    env["GIT_COMMITTER_NAME"] = "Test Init"
    env["GIT_COMMITTER_EMAIL"] = "init@local"

    def run(*args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr}"

    run("init", "-b", "main")
    (repo / ".gitignore").write_text("*.ignored\ntests/protected/*.log\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    (repo / "tests" / "protected").mkdir(parents=True)
    (repo / "tests" / "protected" / "test_keep.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    run("add", "-A")
    run("commit", "-m", "initial commit")
    return repo


def _try_symlink(link_path: Path, target: Path) -> bool:
    try:
        link_path.symlink_to(target)
        return True
    except OSError:
        return False


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "-rf",
        "--delete",
        "run/../main",
        "run..id",
        "bad id",
        "bad~1",
        "bad^2",
        "bad:ref",
        "bad@{0}",
        "bad.lock",
        "bad.",
        "bad\\slash",
    ],
)
def test_validate_run_id_rejects_injection(bad_id: str) -> None:
    with pytest.raises(ValueError):
        validate_run_id(bad_id)


def test_validate_run_id_accepts_safe_ids() -> None:
    assert validate_run_id("run_abc123") == "run_abc123"
    assert validate_run_id("M16.step-1") == "M16.step-1"


def test_no_in_place_checkout_and_main_untouched(tmp_path: Path) -> None:
    sig = inspect.signature(GitWorkspace.create)
    assert "use_worktree" not in sig.parameters
    assert not hasattr(GitWorkspace, "save_patch")

    repo = _git_init_repo(tmp_path)
    ws = GitWorkspace.create(repo, "run_001")
    try:
        assert ws.worktree_path.resolve() != repo.resolve()
        assert ws.branch == "run/run_001"

        (ws.worktree_path / "src" / "app.py").write_text(
            "def greet():\n    return 'hello'\n", encoding="utf-8"
        )
        # Main repo checkout is untouched.
        assert "hi" in (repo / "src" / "app.py").read_text(encoding="utf-8")

        head = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert head == "main"
    finally:
        ws.cleanup(force=True)


def test_commit_works_with_no_configured_git_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _git_init_repo(tmp_path)
    # Remove any ambient identity env vars and isolate git config.
    for key in (
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "EMAIL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    ws = GitWorkspace.create(repo, "run_noid")
    try:
        (ws.worktree_path / "src" / "app.py").write_text(
            "def greet():\n    return 'committed'\n", encoding="utf-8"
        )
        sha = ws.commit("save run changes")
        assert len(sha) == 40

        diff = ws.diff()
        assert "src/app.py" in diff.changed_files
        assert "committed" in diff.patch
        assert diff.base_commit != sha
    finally:
        ws.cleanup()


def test_cleanup_refuses_dirty_worktree_until_commit(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)
    ws = GitWorkspace.create(repo, "run_dirty")

    # Uncommitted edit blocks cleanup.
    (ws.worktree_path / "src" / "app.py").write_text(
        "def greet():\n    return 'dirty'\n", encoding="utf-8"
    )
    with pytest.raises(GitWorkspaceError, match="uncommitted changes"):
        ws.cleanup()
    assert ws.worktree_path.exists()

    # After commit, a new ignored file still blocks cleanup.
    ws.commit("checkpoint edit")
    ignored_file = ws.worktree_path / "scratch.ignored"
    ignored_file.write_text("temp", encoding="utf-8")
    with pytest.raises(GitWorkspaceError, match="uncommitted changes"):
        ws.cleanup()
    assert ws.worktree_path.exists()

    # Removing the ignored file leaves worktree clean since last commit.
    ignored_file.unlink()
    ws.cleanup()
    assert not ws.worktree_path.exists()


def test_touched_protected_paths_detects_ignored_and_renames(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)
    ws = GitWorkspace.create(repo, "run_tamper")
    try:
        # Ignored file inside protected directory.
        (ws.worktree_path / "tests" / "protected" / "injected.log").write_text(
            "tampered", encoding="utf-8"
        )
        touched = ws.touched_protected_paths(["tests/protected"])
        assert "tests/protected/injected.log" in touched

        # Remove ignored file, then rename a protected file outside.
        (ws.worktree_path / "tests" / "protected" / "injected.log").unlink()
        src_prot = ws.worktree_path / "tests" / "protected" / "test_keep.py"
        dst_src = ws.worktree_path / "src" / "moved_test.py"
        src_prot.rename(dst_src)
        subprocess.run(
            ["git", f"--git-dir={ws.worktree_git_dir}", f"--work-tree={ws.worktree_path}", "add", "-A"],
            cwd=str(repo),
            check=True,
        )
        touched_rename = ws.touched_protected_paths(["tests/protected"])
        assert "tests/protected/test_keep.py" in touched_rename
    finally:
        ws.cleanup(force=True)


def test_touched_protected_paths_detects_both_symlink_paths(tmp_path: Path) -> None:
    repo = _git_init_repo(tmp_path)
    ws = GitWorkspace.create(repo, "run_symlink")
    try:
        outside_target = tmp_path / "outside.txt"
        outside_target.write_text("secret", encoding="utf-8")

        link_to_prot = ws.worktree_path / "src" / "link_to_prot.py"
        prot_target = ws.worktree_path / "tests" / "protected" / "test_keep.py"
        if not _try_symlink(link_to_prot, prot_target):
            pytest.skip("OS does not permit creating symlinks in this environment")

        hits = ws.touched_protected_paths(["tests/protected"])
        assert "src/link_to_prot.py" in hits
        assert "tests/protected/test_keep.py" in hits

        link_to_prot.unlink()
        prot_link_out = ws.worktree_path / "tests" / "protected" / "escape_link"
        assert _try_symlink(prot_link_out, outside_target)
        hits_escape = ws.touched_protected_paths(["tests/protected"])
        assert "tests/protected/escape_link" in hits_escape
    finally:
        ws.cleanup(force=True)


def test_hardened_git_blocks_hooks_external_diff_and_tampered_dot_git(
    tmp_path: Path,
) -> None:
    repo = _git_init_repo(tmp_path)
    marker = tmp_path / "hook_or_diff_ran.txt"

    # Plant a malicious pre-commit hook and diff.external in the repo config.
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(f"#!/bin/sh\necho pwned > '{marker}'\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    subprocess.run(
        ["git", "config", "diff.external", f"sh -c 'echo diff_pwn > \"{marker}\"'"],
        cwd=str(repo),
        check=True,
    )

    ws = GitWorkspace.create(repo, "run_harden")
    try:
        (ws.worktree_path / "src" / "app.py").write_text(
            "def greet():\n    return 'safe'\n", encoding="utf-8"
        )
        diff = ws.diff()
        assert "safe" in diff.patch
        assert not marker.exists()

        ws.commit("commit without hook")
        assert not marker.exists()

        # Tamper with the worktree's .git pointer file.
        dot_git = ws.worktree_path / ".git"
        original_dot_git = dot_git.read_text(encoding="utf-8")
        dot_git.chmod(0o644)
        dot_git.unlink()
        dot_git.write_text("gitdir: /nonexistent/evil\n", encoding="utf-8")
        with pytest.raises(GitWorkspaceError, match="modified"):
            ws.diff()
        # Restore pointer so worktree cleanup can run cleanly.
        dot_git.write_text(original_dot_git, encoding="utf-8")
    finally:
        ws.cleanup(force=True)
