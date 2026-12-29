import subprocess
from pathlib import Path

from backend.harness.events.jsonl import JsonlEventLogger, read_events
from backend.harness.sandbox.git_workspace import GitWorkspace


def _init_git_repo(repo_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(repo_path),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=str(repo_path),
        check=True,
        capture_output=True,
    )
    (repo_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_path), check=True, capture_output=True)


def test_git_workspace_restore_wipes_post_checkpoint_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    ws = GitWorkspace.create(repo, "run_restore_1")
    try:
        (ws.worktree_path / "app.py").write_text("x = 2\n", encoding="utf-8")
        checkpoint_sha = ws.commit("checkpoint step 1")

        # Simulate post-checkpoint dirty edit and untracked file before crash
        (ws.worktree_path / "app.py").write_text("x = 999\n", encoding="utf-8")
        (ws.worktree_path / "partial.py").write_text("broken\n", encoding="utf-8")

        ws.restore(checkpoint_sha)
        assert (ws.worktree_path / "app.py").read_text(encoding="utf-8") == "x = 2\n"
        assert not (ws.worktree_path / "partial.py").exists()
    finally:
        ws.cleanup(force=True)


def test_jsonl_logger_position_tracks_appends_across_reopen(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    logger1 = JsonlEventLogger(log_path, run_id="run_pos", project_id="proj")
    assert logger1.position == 0
    logger1.emit("session_started", {"step": 0})
    logger1.emit("model_call", {"step": 1})
    assert logger1.position == 2

    logger2 = JsonlEventLogger(log_path, run_id="run_pos", project_id="proj")
    assert logger2.position == 2
    logger2.emit("done", {"step": 1})
    assert logger2.position == 3
    assert len(read_events(log_path)) == 3
