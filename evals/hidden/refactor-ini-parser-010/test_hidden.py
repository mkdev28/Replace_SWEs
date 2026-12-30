from src.ini import parse_ini


def test_hidden_semicolon_comments_and_default_section() -> None:
    raw = "; header\nenv = prod\n[empty]\n[app]\nurl = https://x.com/?a=1&b=2\n"
    assert parse_ini(raw) == {
        "DEFAULT": {"env": "prod"},
        "empty": {},
        "app": {"url": "https://x.com/?a=1&b=2"},
    }
