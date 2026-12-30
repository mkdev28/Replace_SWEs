from src.csv_fmt import format_csv_row


def test_hidden_newlines_and_empty_fields() -> None:
    assert format_csv_row(["line1\nline2", "", "plain"]) == '"line1\nline2",,plain'
    assert format_csv_row([]) == ""
