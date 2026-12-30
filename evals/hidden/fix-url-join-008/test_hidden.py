from src.urlutil import join_url


def test_hidden_empty_segments_and_multiple_slashes() -> None:
    assert join_url("https://example.com///", "", "///a/b/", "//c") == "https://example.com/a/b/c"
    assert join_url("https://example.com/") == "https://example.com"
