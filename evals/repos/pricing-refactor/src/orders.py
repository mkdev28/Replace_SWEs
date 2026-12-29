def calculate_order_total(
    unit_price: float, quantity: int, tier: str = "standard"
) -> float:
    if quantity < 0 or unit_price < 0:
        raise ValueError("price and quantity must be non-negative")
    subtotal = unit_price * quantity
    rates = {"standard": 0.0, "silver": 0.05, "gold": 0.15}
    if tier not in rates:
        raise ValueError(f"unknown tier: {tier}")
    return round(subtotal * (1.0 - rates[tier]), 2)
