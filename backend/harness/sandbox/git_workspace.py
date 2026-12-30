"""Hardened Git worktree workspace for isolated agent runs (H5.5, known-gap #6)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_REF_FORBIDDEN_SUBSTRINGS = ("..", "@{", "//", "\\")
_REF_FORBIDDEN_CHARS = set("~^:?*[ \t\r\n\x00")
_CACHE_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
_CACHE_FILE_SUFFIXES = (".pyc", ".pyo")


def _is_runtime_cache_path(rel_posix: str) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    if any(part in _CACHE_DIR_NAMES for part in parts):
        return True
    return rel_posix.endswith(_CACHE_FILE_SUFFIXES)


class GitWorkspaceError(RuntimeError):
    """Raised when a Git workspace operation fails or detects tampering."""


class WorkspaceDiff(BaseModel):
    """Diff summary for a single run's Git worktree."""

    branch: str
    base_commit: str
    changed_files: list[str] = Field(default_factory=list)
    patch: str = ""


def validate_run_id(run_id: str) -> str:
    """Validate run_id so it cannot inject Git flags, traversal, or ref syntax."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    if run_id.startswith("-") or run_id.endswith((".", ".lock")):
        raise ValueError(f"Invalid run_id '{run_id}': forbidden prefix/suffix")
    if any(sub in run_id for sub in _REF_FORBIDDEN_SUBSTRINGS):
        raise ValueError(f"Invalid run_id '{run_id}': contains forbidden sequence")
    if any(ch in _REF_FORBIDDEN_CHARS for ch in run_id):
        raise ValueError(f"Invalid run_id '{run_id}': contains forbidden character")
    if not _RUN_ID_RE.match(run_id):
        raise ValueError(f"Invalid run_id '{run_id}': must match {_RUN_ID_RE.pattern}")
    return run_id


def _normalize_rel_posix(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/")


def _hardened_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    # Prevent reading system/global git configs that might configure hooks,
    # external diff tools, pagers, or fsmonitor commands.
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_PAGER"] = "cat"
    env["PAGER"] = "cat"
    if extra:
        env.update(extra)
    return env


def _hardened_git_prefix() -> list[str]:
    return [
        "git",
        "-c",
        f"core.hooksPath={os.devnull}",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "diff.external=",
        "-c",
        "core.pager=cat",
        "-c",
        "core.autocrlf=false",
        "-c",
        "protocol.file.allow=never",
    ]


def _run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [*_hardened_git_prefix(), *args]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=_hardened_env(env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        shell=False,
    )
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise GitWorkspaceError(f"git {' '.join(args)} failed: {detail}")
    return proc


def _resolve_repo_git_dir(repo_path: Path) -> Path:
    proc = _run_git(["rev-parse", "--absolute-git-dir"], cwd=repo_path)
    git_dir = Path(proc.stdout.strip()).resolve()
    if not git_dir.is_dir():
        raise GitWorkspaceError(f"Not a valid Git directory: {git_dir}")
    return git_dir


def _parse_worktree_gitdir(dot_git: Path) -> Path | None:
    if not dot_git.is_file() or dot_git.is_symlink():
        return None
    try:
        text = dot_git.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text.startswith("gitdir:"):
        return None
    raw = text[len("gitdir:") :].strip()
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (dot_git.parent / candidate).resolve()
    else:
        candidate = candidate.resolve()
    return candidate


def _matches_protected(rel_posix: str, protected_norm: tuple[str, ...]) -> bool:
    if not rel_posix:
        return False
    for entry in protected_norm:
        if not entry:
            continue
        if rel_posix == entry or rel_posix.startswith(entry + "/"):
            return True
    return False


def _parse_name_status_z(output: str) -> list[str]:
    """Parse `git diff --name-status -M -z`, returning old and new paths for renames/copies."""
    tokens = output.split("\x00")
    paths: list[str] = []
    idx = 0
    while idx < len(tokens):
        status = tokens[idx]
        idx += 1
        if not status:
            continue
        code = status[0]
        if code in {"R", "C"}:
            if idx + 1 < len(tokens):
                paths.append(tokens[idx])
                paths.append(tokens[idx + 1])
            idx += 2
        else:
            if idx < len(tokens):
                paths.append(tokens[idx])
            idx += 1
    return paths


def _parse_nul_paths(output: str) -> list[str]:
    return [tok for tok in output.split("\x00") if tok]


@dataclass
class GitWorkspace:
    """Isolated Git worktree for a single run (no in-place checkout)."""

    repo_path: Path
    repo_git_dir: Path
    worktree_path: Path
    worktree_git_dir: Path
    branch: str
    base_commit: str
    _owns_parent_temp_dir: Path | None = None

    @classmethod
    def create(
        cls,
        repo_path: str | Path,
        run_id: str,
        *,
        base_ref: str = "HEAD",
        prefix: str = "run/",
        worktree_dir: str | Path | None = None,
    ) -> GitWorkspace:
        """Create a dedicated Git worktree and branch for `run_id`."""
        safe_run_id = validate_run_id(run_id)
        if not prefix or prefix.startswith("-") or ".." in prefix or "\\" in prefix:
            raise ValueError(f"Invalid branch prefix: {prefix!r}")
        if not base_ref or base_ref.startswith("-"):
            raise ValueError(f"Invalid base_ref: {base_ref!r}")

        repo_root = Path(repo_path).resolve()
        if not repo_root.is_dir():
            raise GitWorkspaceError(f"Repository path does not exist: {repo_root}")

        repo_git_dir = _resolve_repo_git_dir(repo_root)
        base_commit = _run_git(
            [f"--git-dir={repo_git_dir}", "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        ).stdout.strip()
        if not base_commit:
            raise GitWorkspaceError(f"Could not resolve base_ref '{base_ref}'")

        branch = f"{prefix}{safe_run_id}"
        owns_temp: Path | None = None
        if worktree_dir is None:
            owns_temp = Path(tempfile.mkdtemp(prefix=f"harness_wt_{safe_run_id}_"))
            wt_path = (owns_temp / "worktree").resolve()
        else:
            wt_path = Path(worktree_dir).resolve()
            if wt_path.exists() and any(wt_path.iterdir()):
                raise GitWorkspaceError(f"worktree_dir must be empty or non-existent: {wt_path}")

        try:
            _run_git(
                [
                    f"--git-dir={repo_git_dir}",
                    "worktree",
                    "add",
                    "-b",
                    branch,
                    str(wt_path),
                    base_commit,
                ],
                cwd=repo_root,
            )
        except Exception:
            if owns_temp is not None and owns_temp.exists():
                shutil.rmtree(owns_temp, ignore_errors=True)
            raise

        dot_git = wt_path / ".git"
        wt_git_dir = _parse_worktree_gitdir(dot_git)
        if wt_git_dir is None or not wt_git_dir.is_dir():
            if owns_temp is not None and owns_temp.exists():
                shutil.rmtree(owns_temp, ignore_errors=True)
            raise GitWorkspaceError(f"Created worktree has invalid .git pointer: {dot_git}")

        return cls(
            repo_path=repo_root,
            repo_git_dir=repo_git_dir,
            worktree_path=wt_path,
            worktree_git_dir=wt_git_dir,
            branch=branch,
            base_commit=base_commit,
            _owns_parent_temp_dir=owns_temp,
        )

    @classmethod
    def reopen(
        cls,
        repo_path: str | Path,
        run_id: str,
        *,
        worktree_dir: str | Path,
        base_commit: str | None = None,
        prefix: str = "run/",
    ) -> GitWorkspace:
        """Reopen an existing run worktree with its original `base_commit`."""
        safe_run_id = validate_run_id(run_id)
        if not prefix or prefix.startswith("-") or ".." in prefix or "\\" in prefix:
            raise ValueError(f"Invalid branch prefix: {prefix!r}")

        repo_root = Path(repo_path).resolve()
        if not repo_root.is_dir():
            raise GitWorkspaceError(f"Repository path does not exist: {repo_root}")

        wt_path = Path(worktree_dir).resolve()
        if not wt_path.is_dir():
            raise GitWorkspaceError(f"Worktree path does not exist: {wt_path}")

        repo_git_dir = _resolve_repo_git_dir(repo_root)
        dot_git = wt_path / ".git"
        if dot_git.is_symlink() or not dot_git.is_file():
            raise GitWorkspaceError(f"Invalid worktree .git pointer: {dot_git}")
        wt_git_dir = _parse_worktree_gitdir(dot_git)
        if wt_git_dir is None or not wt_git_dir.is_dir():
            raise GitWorkspaceError(f"Invalid worktree gitdir in {dot_git}")

        expected_branch = f"{prefix}{safe_run_id}"
        actual_branch = _run_git(
            ["rev-parse", "--abbrev-ref", "HEAD"],
            cwd=wt_path,
        ).stdout.strip()
        if actual_branch != expected_branch:
            raise GitWorkspaceError(
                f"Worktree branch mismatch: expected '{expected_branch}', got '{actual_branch}'"
            )

        if base_commit is not None:
            ref = base_commit.strip()
            if not ref or ref.startswith("-") or any(ch in _REF_FORBIDDEN_CHARS for ch in ref):
                raise ValueError(f"Invalid base_commit '{base_commit}'")
            resolved_base = _run_git(
                [f"--git-dir={repo_git_dir}", "rev-parse", "--verify", f"{ref}^{{commit}}"],
            ).stdout.strip()
        else:
            resolved_base = _run_git(
                [f"--git-dir={repo_git_dir}", "rev-parse", "--verify", "HEAD^{commit}"],
                cwd=wt_path,
            ).stdout.strip()

        return cls(
            repo_path=repo_root,
            repo_git_dir=repo_git_dir,
            worktree_path=wt_path,
            worktree_git_dir=wt_git_dir,
            branch=expected_branch,
            base_commit=resolved_base,
            _owns_parent_temp_dir=None,
        )

    def _verify_worktree_git_pointer(self) -> None:
        dot_git = self.worktree_path / ".git"
        if not dot_git.exists():
            raise GitWorkspaceError(
                f"Worktree .git pointer is missing or removed: {dot_git}"
            )
        if dot_git.is_symlink() or not dot_git.is_file():
            raise GitWorkspaceError(
                f"Worktree .git pointer was replaced with a symlink or directory: {dot_git}"
            )
        actual = _parse_worktree_gitdir(dot_git)
        if actual != self.worktree_git_dir:
            raise GitWorkspaceError(
                f"Worktree .git pointer was modified: expected {self.worktree_git_dir}, got {actual}"
            )

    def _git_wt(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        self._verify_worktree_git_pointer()
        return _run_git(
            [
                f"--git-dir={self.worktree_git_dir}",
                f"--work-tree={self.worktree_path}",
                *args,
            ],
            cwd=self.repo_path,
            env=env,
            check=check,
        )

    def _untracked_and_ignored(self) -> list[str]:
        # Omit --exclude-standard so ignored files are included,
        # while still excluding Python/pytest runtime cache artifacts.
        out = self._git_wt(["ls-files", "--others", "-z"]).stdout
        return [
            norm
            for p in _parse_nul_paths(out)
            if (norm := _normalize_rel_posix(p)) and not _is_runtime_cache_path(norm)
        ]

    def _changed_vs_ref(self, ref: str) -> list[str]:
        out = self._git_wt(["diff", "--no-ext-diff", "--no-textconv", "--name-status", "-M", "-z", ref, "--"]).stdout
        return [_normalize_rel_posix(p) for p in _parse_name_status_z(out)]

    def _staged_vs_ref(self, ref: str) -> list[str]:
        out = self._git_wt(
            ["diff", "--cached", "--no-ext-diff", "--no-textconv", "--name-status", "-M", "-z", ref, "--"]
        ).stdout
        return [_normalize_rel_posix(p) for p in _parse_name_status_z(out)]

    def _all_dirty_since_head(self) -> list[str]:
        paths: set[str] = set()
        for p in self._changed_vs_ref("HEAD"):
            if p and not _is_runtime_cache_path(p):
                paths.add(p)
        for p in self._staged_vs_ref("HEAD"):
            if p and not _is_runtime_cache_path(p):
                paths.add(p)
        for p in self._untracked_and_ignored():
            if p and not _is_runtime_cache_path(p):
                paths.add(p)
        return sorted(paths)

    def diff(self, *, include_untracked: bool = True) -> WorkspaceDiff:
        """Return changed files and unified patch relative to `base_commit`."""
        changed: set[str] = set()
        for p in self._changed_vs_ref(self.base_commit):
            if p and not _is_runtime_cache_path(p):
                changed.add(p)
        for p in self._staged_vs_ref(self.base_commit):
            if p and not _is_runtime_cache_path(p):
                changed.add(p)
        if include_untracked:
            for p in self._untracked_and_ignored():
                if p and not _is_runtime_cache_path(p):
                    changed.add(p)

        patch = self._git_wt(
            ["diff", "--no-ext-diff", "--no-textconv", self.base_commit, "--"]
        ).stdout
        return WorkspaceDiff(
            branch=self.branch,
            base_commit=self.base_commit,
            changed_files=sorted(changed),
            patch=patch,
        )

    def _check_symlink_paths(
        self,
        rel_posix: str,
        protected_norm: tuple[str, ...],
        wt_resolved: Path,
        hits: set[str],
    ) -> None:
        if not rel_posix or rel_posix == ".git":
            return
        lexical = self.worktree_path / rel_posix
        if _matches_protected(rel_posix, protected_norm):
            hits.add(rel_posix)

        # Check whether this path is a symlink or traverses a symlink parent.
        try:
            is_link = lexical.is_symlink()
        except OSError:
            is_link = False

        if is_link or lexical.exists():
            try:
                resolved = lexical.resolve(strict=False)
            except OSError:
                resolved = None
            if resolved is not None:
                if not resolved.is_relative_to(wt_resolved):
                    if is_link or _matches_protected(rel_posix, protected_norm):
                        hits.add(rel_posix)
                else:
                    target_rel = _normalize_rel_posix(resolved.relative_to(wt_resolved).as_posix())
                    if target_rel != rel_posix and _matches_protected(target_rel, protected_norm):
                        hits.add(rel_posix)
                        hits.add(target_rel)

        # Also check symlink parents of `rel_posix`.
        parts = Path(rel_posix).parts
        for i in range(1, len(parts)):
            parent_rel = _normalize_rel_posix("/".join(parts[:i]))
            parent_path = self.worktree_path / parent_rel
            try:
                if parent_path.is_symlink():
                    parent_resolved = parent_path.resolve(strict=False)
                    if not parent_resolved.is_relative_to(wt_resolved):
                        hits.add(rel_posix)
                        hits.add(parent_rel)
                    else:
                        parent_target_rel = _normalize_rel_posix(
                            parent_resolved.relative_to(wt_resolved).as_posix()
                        )
                        if _matches_protected(parent_rel, protected_norm) or _matches_protected(
                            parent_target_rel, protected_norm
                        ):
                            hits.add(rel_posix)
                            hits.add(parent_rel)
            except OSError:
                continue

    def touched_protected_paths(self, protected_paths: Iterable[str]) -> list[str]:
        """Return protected paths touched since `base_commit`.

        Checks tracked changes (including both old and new paths on renames/copies),
        untracked and ignored files, and both lexical and resolved symlink paths.
        """
        protected_norm = tuple(
            norm for p in protected_paths if (norm := _normalize_rel_posix(p))
        )
        if not protected_norm:
            return []

        wt_resolved = self.worktree_path.resolve()
        candidates: set[str] = set()
        for p in self._changed_vs_ref(self.base_commit):
            if p:
                candidates.add(p)
        for p in self._staged_vs_ref(self.base_commit):
            if p:
                candidates.add(p)
        for p in self._untracked_and_ignored():
            if p:
                candidates.add(p)

        hits: set[str] = set()
        for rel in candidates:
            self._check_symlink_paths(rel, protected_norm, wt_resolved, hits)

        # Also inspect existing protected locations themselves in case a protected
        # directory/file was replaced with a symlink pointing elsewhere.
        for prot in protected_norm:
            p = self.worktree_path / prot
            try:
                if p.is_symlink():
                    hits.add(prot)
                    resolved = p.resolve(strict=False)
                    if resolved.is_relative_to(wt_resolved):
                        t_rel = _normalize_rel_posix(resolved.relative_to(wt_resolved).as_posix())
                        if t_rel:
                            hits.add(t_rel)
            except OSError:
                continue

        return sorted(hits)

    def commit(
        self,
        message: str,
        *,
        author_name: str = "Harness Bot",
        author_email: str = "harness@local",
        committer_name: str | None = None,
        committer_email: str | None = None,
    ) -> str:
        """Stage and commit worktree changes on the run branch using env-var identity."""
        if not message or not message.strip():
            raise ValueError("Commit message must not be empty")
        c_name = committer_name if committer_name is not None else author_name
        c_email = committer_email if committer_email is not None else author_email
        if not author_name.strip() or not author_email.strip():
            raise ValueError("Git author name and email must not be empty")
        if not c_name.strip() or not c_email.strip():
            raise ValueError("Git committer name and email must not be empty")

        identity_env = {
            "GIT_AUTHOR_NAME": author_name,
            "GIT_AUTHOR_EMAIL": author_email,
            "GIT_COMMITTER_NAME": c_name,
            "GIT_COMMITTER_EMAIL": c_email,
        }
        self._git_wt(["add", "-u", "--", "."], env=identity_env)
        untracked = self._untracked_and_ignored()
        if untracked:
            self._git_wt(["add", "--", *untracked], env=identity_env)
        self._git_wt(["commit", "--allow-empty", "-m", message.strip()], env=identity_env)
        return self._git_wt(["rev-parse", "HEAD"], env=identity_env).stdout.strip()

    def restore(self, commit_sha: str) -> None:
        """Restore the isolated worktree to `commit_sha`, wiping uncommitted changes."""
        if not isinstance(commit_sha, str) or not commit_sha.strip():
            raise ValueError("commit_sha must be a non-empty string")
        ref = commit_sha.strip()
        if ref.startswith("-") or any(ch in _REF_FORBIDDEN_CHARS for ch in ref):
            raise ValueError(f"Invalid commit_sha '{commit_sha}'")
        self._git_wt(["rev-parse", "--verify", f"{ref}^{{commit}}"])
        self._git_wt(["reset", "--hard", ref])
        self._git_wt(["clean", "-fd"])

    def cleanup(self, *, force: bool = False) -> None:
        """Remove the worktree only if nothing changed since the last commit (unless force=True)."""
        if not self.worktree_path.exists():
            if self._owns_parent_temp_dir is not None and self._owns_parent_temp_dir.exists():
                shutil.rmtree(self._owns_parent_temp_dir, ignore_errors=True)
            return

        if not force:
            dirty = self._all_dirty_since_head()
            if dirty:
                preview = ", ".join(dirty[:10])
                raise GitWorkspaceError(
                    f"Refusing to remove worktree with uncommitted changes since HEAD: {preview}"
                )

        remove_args = [f"--git-dir={self.repo_git_dir}", "worktree", "remove"]
        if force:
            remove_args.append("--force")
        remove_args.append(str(self.worktree_path))
        _run_git(remove_args, cwd=self.repo_path)

        if self._owns_parent_temp_dir is not None and self._owns_parent_temp_dir.exists():
            shutil.rmtree(self._owns_parent_temp_dir, ignore_errors=True)


def reopen_workspace_from_events(
    repo_path: str | Path,
    run_id: str,
    events: Sequence[Any],
    *,
    worktree_dir: str | Path,
    prefix: str = "run/",
) -> GitWorkspace:
    """Reopen an existing run worktree using `base_commit` recorded in `session_started`."""
    base_commit: str | None = None
    for ev in events:
        kind = getattr(ev, "kind", None)
        kind_val = kind.value if hasattr(kind, "value") else str(kind)
        if kind_val == "session_started":
            data = getattr(ev, "data", None) or {}
            raw_base = data.get("base_commit")
            if isinstance(raw_base, str) and raw_base.strip():
                base_commit = raw_base.strip()
            break
    return GitWorkspace.reopen(
        repo_path,
        run_id,
        worktree_dir=worktree_dir,
        base_commit=base_commit,
        prefix=prefix,
    )


def is_git_repo(path: str | Path) -> bool:
    """Return True if `path` is inside a Git working tree."""
    target = Path(path).resolve()
    if not target.is_dir():
        return False
    proc = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=target, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "true"


def ensure_clean_git_repo(repo_path: str | Path) -> Path:
    """Return the resolved git repo root or raise GitWorkspaceError if dirty."""
    target = Path(repo_path).resolve()
    root_proc = _run_git(["rev-parse", "--show-toplevel"], cwd=target)
    repo_root = Path(root_proc.stdout.strip()).resolve()
    status_proc = _run_git(["status", "--porcelain"], cwd=repo_root)
    dirty_lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
    if dirty_lines:
        preview = "; ".join(dirty_lines[:5])
        raise GitWorkspaceError(
            f"Git workspace '{repo_root}' has uncommitted changes ({preview}). "
            "Commit or stash changes before running so the worktree does not miss them."
        )
    return repo_root


def copy_non_git_workspace_and_init(
    src_dir: str | Path,
    dest_repo: str | Path,
    *,
    exclude_dirs: Iterable[Path] = (),
) -> Path:
    """Copy a non-git folder into `dest_repo` (skipping secrets/logs/escapes) and git-init it."""
    from backend.harness.tools.path_guard import (
        DEFAULT_SECRET_DENY_PATTERNS,
        _matches_any_pattern,
    )

    src_root = Path(src_dir).resolve()
    if not src_root.is_dir():
        raise GitWorkspaceError(f"Workspace directory does not exist: {src_root}")

    dest_root = Path(dest_repo).resolve()
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)

    excluded = [dest_root, *(Path(p).resolve() for p in exclude_dirs)]
    skip_names = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".harness_logs"}

    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath).resolve()
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in skip_names:
                continue
            cand_dir = (cur / d).resolve()
            if any(cand_dir == ex or cand_dir.is_relative_to(ex) for ex in excluded):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        rel_dir = cur.relative_to(src_root)
        target_dir = dest_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for name in sorted(filenames):
            src_file = cur / name
            if src_file.is_symlink():
                try:
                    resolved = src_file.resolve(strict=True)
                except OSError:
                    continue
                if not resolved.is_relative_to(src_root) or not resolved.is_file():
                    continue
            else:
                resolved = src_file

            rel_own = (rel_dir / name).as_posix()
            rel_target = resolved.relative_to(src_root).as_posix()
            if _matches_any_pattern(rel_own, DEFAULT_SECRET_DENY_PATTERNS):
                continue
            if _matches_any_pattern(rel_target, DEFAULT_SECRET_DENY_PATTERNS):
                continue
            shutil.copy2(resolved, target_dir / name)

    _run_git(["init"], cwd=dest_root)
    identity_env = {
        "GIT_AUTHOR_NAME": "harness",
        "GIT_AUTHOR_EMAIL": "harness@local",
        "GIT_COMMITTER_NAME": "harness",
        "GIT_COMMITTER_EMAIL": "harness@local",
    }
    _run_git(["add", "-A", "--", "."], cwd=dest_root, env=identity_env)
    _run_git(
        ["commit", "--allow-empty", "-m", "initial workspace"],
        cwd=dest_root,
        env=identity_env,
    )
    return dest_root


def prepare_run_workspace(
    workspace: str | Path,
    run_id: str,
    *,
    worktrees_root: str | Path,
    log_dir: str | Path | None = None,
    always_copy: bool = False,
) -> tuple[GitWorkspace, Path]:
    """Create an isolated GitWorkspace worktree for CLI or eval runs."""
    ws_path = Path(workspace).resolve()
    wt_root = Path(worktrees_root).resolve()
    wt_root.mkdir(parents=True, exist_ok=True)
    wt_dir = wt_root / run_id

    if not always_copy and is_git_repo(ws_path):
        repo_root = ensure_clean_git_repo(ws_path)
    else:
        excludes = [wt_root]
        if log_dir is not None:
            excludes.append(Path(log_dir).resolve())
        repo_root = copy_non_git_workspace_and_init(
            ws_path,
            wt_root / f"{run_id}_repo",
            exclude_dirs=excludes,
        )

    git_ws = GitWorkspace.create(repo_root, run_id, worktree_dir=wt_dir)
    return git_ws, repo_root
