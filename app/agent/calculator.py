"""Pure Python deterministic quotation calculator (zero LLM arithmetic)."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

TRADE_TERM_FACTORS: dict[str, Decimal] = {
    "EXW": Decimal("1.0000"),
    "FOB": Decimal("1.0300"),
    "CIF": Decimal("1.0800"),
    "DDP": Decimal("1.1500"),
}


def select_discount_rate(
    quantity: int,
    discount_rules: list[dict[str, Any]],
) -> tuple[Decimal, str]:
    """Select the applicable tier discount rate for the requested quantity."""
    if not discount_rules:
        return Decimal("0.0000"), "No tier discount rules provided"

    ordered = sorted(discount_rules, key=lambda r: int(r["min_qty"]))
    for rule in ordered:
        min_q = int(rule["min_qty"])
        max_q = rule.get("max_qty")
        if quantity >= min_q and (max_q is None or quantity <= int(max_q)):
            rate = Decimal(str(rule["discount_rate"])).quantize(Decimal("0.0001"))
            return rate, str(rule.get("description", ""))

    return Decimal("0.0000"), "Below minimum tier threshold"


def calculate_quotation_deterministic(
    *,
    unit_price: float | Decimal,
    quantity: int,
    discount_rules: list[dict[str, Any]],
    trade_term: str,
    moq: int = 1,
    stock_qty: int | None = None,
) -> dict[str, Any]:
    """Deterministically compute tiered discount, freight multiplier, and total price."""
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    term = trade_term.strip().upper()
    if term not in TRADE_TERM_FACTORS:
        raise ValueError(
            f"Unsupported trade_term '{trade_term}'. Allowed: {list(TRADE_TERM_FACTORS)}"
        )

    base_price = Decimal(str(unit_price)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    qty_dec = Decimal(quantity)
    freight_factor = TRADE_TERM_FACTORS[term]

    warnings: list[str] = []
    moq_met = quantity >= moq
    if not moq_met:
        discount_rate = Decimal("0.0000")
        tier_desc = f"Quantity {quantity} is below MOQ {moq}; standard list unit price applies."
        warnings.append(
            f"MOQ未达标：当前数量 {quantity} 小于起订量 MOQ {moq}，"
            "需人工确认小批量附加费或调整数量。"
        )
    else:
        discount_rate, tier_desc = select_discount_rate(quantity, discount_rules)

    if stock_qty is not None and quantity > stock_qty:
        warnings.append(
            f"库存提示：需求数量 {quantity} 超过当前现货库存 {stock_qty}，超出部分需排产。"
        )

    discounted_unit = (base_price * (Decimal("1.0000") - discount_rate)).quantize(
        Decimal("0.0001"), rounding=ROUND_HALF_UP
    )
    total_price = (
        base_price * (Decimal("1.0000") - discount_rate) * qty_dec * freight_factor
    ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    return {
        "unit_price": float(base_price),
        "quantity": quantity,
        "moq": moq,
        "moq_met": moq_met,
        "discount_rate": float(discount_rate),
        "tier_description": tier_desc,
        "discounted_unit_price": float(discounted_unit),
        "trade_term": term,
        "freight_factor": float(freight_factor),
        "total_price": float(total_price),
        "warnings": warnings,
    }
