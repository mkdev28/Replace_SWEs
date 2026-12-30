from pathlib import Path

import pytest

from backend.harness.tools.search import SearchInput, SearchTool


def _try_symlink(link_path: Path, target_path: Path) -> None:
    try:
        link_path.symlink_to(target_path)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"OS does not allow creating symlinks: {exc}")


def test_search_skips_env_and_pem_files(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".env").write_text("SECRET_MARKER=env_root\n", encoding="utf-8")
    (ws / ".env.txt").write_text("SECRET_MARKER=env_txt\n", encoding="utf-8")
    (ws / "sub").mkdir()
    (ws / "sub" / ".env.local").write_text("SECRET_MARKER=env_sub\n", encoding="utf-8")
    (ws / "key.pem").write_text("SECRET_MARKER=pem_key\n", encoding="utf-8")
    (ws / "app.py").write_text("SECRET_MARKER = 'visible_code'\n", encoding="utf-8")

    res = SearchTool().run(SearchInput(pattern="SECRET_MARKER", path="."), str(ws))
    assert res.ok is True
    assert "app.py:1:" in res.output
    assert ".env" not in res.output
    assert "key.pem" not in res.output
    assert "env_root" not in res.output
    assert "env_txt" not in res.output
    assert "env_sub" not in res.output
    assert "pem_key" not in res.output


def test_search_skips_symlinks_to_secrets_and_outside_files(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("SECRET_MARKER=outside_leak\n", encoding="utf-8")

    secret_env = ws / ".env"
    secret_env.write_text("SECRET_MARKER=symlink_to_env\n", encoding="utf-8")
    harmless = ws / "harmless.txt"
    harmless.write_text("SECRET_MARKER=from_harmless\n", encoding="utf-8")

    _try_symlink(ws / "alias.txt", secret_env)
    _try_symlink(ws / ".env.alias", harmless)
    _try_symlink(ws / "escape.txt", outside)

    res = SearchTool().run(SearchInput(pattern="SECRET_MARKER", path="."), str(ws))
    assert res.ok is True
    assert "harmless.txt:1:" in res.output
    assert "alias.txt" not in res.output
    assert ".env.alias" not in res.output
    assert "escape.txt" not in res.output
    assert "symlink_to_env" not in res.output
    assert "outside_leak" not in res.output
