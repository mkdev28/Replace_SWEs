from src.urlutil import join_url


def test_join_url_basic() -> None:
    assert join_url("https://api.example.com/", "/v1/", "/users") == "https://api.example.com/v1/users"


def test_join_url_no_trailing_slashes() -> None:
    assert join_url("https://api.example.com", "v1", "items") == "https://api.example.com/v1/items"
