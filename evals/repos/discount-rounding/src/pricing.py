def apply_discount(price: float, percent: float) -> float:
    """Apply a percentage discount (0-100) and round to 2 decimals."""
    if price < 0:
        raise ValueError("price must be >= 0")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return round(price - (percent / 100), 2)
