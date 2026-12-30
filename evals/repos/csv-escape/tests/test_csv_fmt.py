from src.csv_fmt import format_csv_row


def test_plain_and_comma_fields() -> None:
    assert format_csv_row(["alice", 42, "hello, world"]) == 'alice,42,"hello, world"'


def test_quoted_fields() -> None:
    assert format_csv_row(['say "hi"', "ok"]) == '"say ""hi""",ok'
