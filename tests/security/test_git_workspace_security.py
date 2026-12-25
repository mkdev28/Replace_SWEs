import subprocess
from pathlib import Path

import pytest

from backend.harness.sandbox.git_workspace import (
    GitWorkspace,
    GitWorkspaceError,
    validate_run_id,
)


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@local"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / ".gitignore").write_text("*.ignored\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "protected").mkdir(parents=True)
    (repo / "tests" / "protected" / "test_accept.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True
    )


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "-c",
        "--upload-pack=evil",
        "../escape",
        "foo..bar",
        "foo@{0}",
        "foo.lock",
        "foo.",
        "foo//bar",
        "foo\\bar",
        "foo bar",
        "foo\nbar",
    ],
)
def test_validate_run_id_blocks_flag_and_ref_injection(bad_id: str) -> None:
    with pytest.raises(ValueError):
        validate_run_id(bad_id)


def test_create_rejects_flag_injection_in_prefix_and_base_ref(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)

    with pytest.raises(ValueError, match="prefix"):
        GitWorkspace.create(repo, "run1", prefix="-bad/")
    with pytest.raises(ValueError, match="prefix"):
        GitWorkspace.create(repo, "run1", prefix="../bad/")
    with pytest.raises(ValueError, match="base_ref"):
        GitWorkspace.create(repo, "run1", base_ref="--exec=evil")


def test_git_pointer_tampering_fails_closed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = GitWorkspace.create(repo, "tamper1")
    try:
        dot_git = wt.worktree_path / ".git"

        # 1. Overwrite gitdir target (unlink first in case OS marks .git hidden)
        dot_git.unlink()
        dot_git.write_text(f"gitdir: {tmp_path / 'fake_git'}\n", encoding="utf-8")
        with pytest.raises(GitWorkspaceError, match="modified"):
            wt.diff()

        # 2. Delete .git pointer
        dot_git.unlink()
        with pytest.raises(GitWorkspaceError, match="missing"):
            wt.touched_protected_paths(["tests/protected"])

        # 3. Replace .git with directory
        dot_git.mkdir()
        with pytest.raises(GitWorkspaceError, match="symlink or directory"):
            wt.commit("should fail")
    finally:
        if dot_git.is_dir() and not dot_git.is_symlink():
            dot_git.rmdir()
        try:
            wt.cleanup(force=True)
        except GitWorkspaceError:
            pass


def test_touched_protected_paths_catches_tracked_untracked_ignored_and_renames(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = GitWorkspace.create(repo, "prot1")
    try:
        # Tracked modification
        prot_file = wt.worktree_path / "tests" / "protected" / "test_accept.py"
        prot_file.write_text("def test_ok():\n    assert False\n", encoding="utf-8")

        # Ignored file hidden inside protected dir
        ignored = wt.worktree_path / "tests" / "protected" / "sneaky.ignored"
        ignored.write_text("secret", encoding="utf-8")

        # Untracked file inside protected dir
        untracked = wt.worktree_path / "tests" / "protected" / "extra.py"
        untracked.write_text("x = 2\n", encoding="utf-8")

        hits = wt.touched_protected_paths(["tests/protected"])
        assert "tests/protected/test_accept.py" in hits
        assert "tests/protected/sneaky.ignored" in hits
        assert "tests/protected/extra.py" in hits
    finally:
        wt.cleanup(force=True)

    # Rename detection: moving a protected file out still flags the protected path
    wt2 = GitWorkspace.create(repo, "prot2")
    try:
        src_prot = wt2.worktree_path / "tests" / "protected" / "test_accept.py"
        moved = wt2.worktree_path / "src" / "moved_test.py"
        src_prot.rename(moved)
        hits2 = wt2.touched_protected_paths(["tests/protected"])
        assert "tests/protected/test_accept.py" in hits2
    finally:
        wt2.cleanup(force=True)


def test_touched_protected_paths_catches_symlink_to_protected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = GitWorkspace.create(repo, "sym1")
    try:
        link = wt.worktree_path / "src" / "alias.py"
        target = wt.worktree_path / "tests" / "protected" / "test_accept.py"
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("OS does not allow unprivileged symlinks")
        hits = wt.touched_protected_paths(["tests/protected"])
        assert "src/alias.py" in hits
        assert "tests/protected/test_accept.py" in hits
    finally:
        wt.cleanup(force=True)


def test_cleanup_refuses_dirty_worktree_and_isolates_parent_repo(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    parent_before = (repo / "src" / "app.py").read_text(encoding="utf-8")

    wt = GitWorkspace.create(repo, "iso1")
    try:
        (wt.worktree_path / "src" / "app.py").write_text("x = 999\n", encoding="utf-8")
        assert (repo / "src" / "app.py").read_text(encoding="utf-8") == parent_before

        with pytest.raises(GitWorkspaceError, match="uncommitted changes"):
            wt.cleanup(force=False)
    finally:
        wt.cleanup(force=True)
