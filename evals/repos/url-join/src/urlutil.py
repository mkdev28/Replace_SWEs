def join_url(base: str, *parts: str) -> str:
    """Join a base URL and path segments with single slashes."""
    # Bug: naive concatenation leaves duplicate or missing slashes
    cleaned = [base] + list(parts)
    return "/".join(cleaned)
