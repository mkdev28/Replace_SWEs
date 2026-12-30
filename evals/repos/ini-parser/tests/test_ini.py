from src.ini import parse_ini


def test_parse_ini_sections_and_comments() -> None:
    raw = """
    # comment
    [db]
    host = localhost
    port = 5432
    """
    assert parse_ini(raw) == {"db": {"host": "localhost", "port": "5432"}}


def test_parse_ini_equals_in_value() -> None:
    raw = "[auth]\ntoken = abc=def==\n"
    assert parse_ini(raw) == {"auth": {"token": "abc=def=="}}
