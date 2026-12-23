def paginate(items: list[str], page: int, page_size: int) -> list[str]:
    """Return a 1-indexed page slice of items."""
    if page < 1 or page_size < 1:
        raise ValueError("page and page_size must be >= 1")
    start = (page - 1) * page_size
    end = start + page_size - 1
    return items[start:end]
