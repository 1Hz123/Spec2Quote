"""Tests for pure Python Decimal calculator, Pydantic guardrails, and DB repository."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.agent.calculator import calculate_quotation_deterministic
from app.agent.schemas import Citation, QuotationPayload
from app.db.repository import QuoteRepository
from app.db.session import get_db_session


def test_deterministic_calculator_tiers_and_trade_terms() -> None:
    rules = [
        {"min_qty": 10, "max_qty": 49, "discount_rate": 0.0},
        {"min_qty": 50, "max_qty": 199, "discount_rate": 0.05},
        {"min_qty": 200, "max_qty": None, "discount_rate": 0.10},
    ]
    res = calculate_quotation_deterministic(
        unit_price=245.0,
        quantity=60,
        discount_rules=rules,
        trade_term="FOB",
        moq=10,
        stock_qty=180,
    )
    assert res["discount_rate"] == 0.05
    assert res["freight_factor"] == 1.03
    assert res["total_price"] == 14383.95
    assert res["moq_met"] is True
    assert res["warnings"] == []


def test_calculator_below_moq_and_over_stock_warnings() -> None:
    res = calculate_quotation_deterministic(
        unit_price=100.0,
        quantity=4,
        discount_rules=[{"min_qty": 10, "max_qty": None, "discount_rate": 0.05}],
        trade_term="EXW",
        moq=10,
        stock_qty=3,
    )
    assert res["moq_met"] is False
    assert res["discount_rate"] == 0.0
    assert res["total_price"] == 400.0
    assert any("MOQ" in w for w in res["warnings"])
    assert any("库存" in w for w in res["warnings"])


def test_pydantic_rejects_llm_arithmetic_hallucination_and_missing_moq_warning() -> None:
    with pytest.raises(ValidationError, match="total_price arithmetic mismatch"):
        QuotationPayload(
            sku="SQ-VLV-316L-DN50",
            product_name="Ball Valve",
            material="SUS316L",
            quantity=10,
            moq=10,
            moq_met=True,
            trade_term="EXW",
            unit_price=200.0,
            discount_rate=0.0,
            discounted_unit_price=200.0,
            freight_factor=1.0,
            total_price=9999.0,  # Wrong!
            lead_time_days=10,
            citations=[Citation(source="01.md", page=1)],
        )

    with pytest.raises(ValidationError, match="MOQ warning"):
        QuotationPayload(
            sku="SQ-VLV-316L-DN50",
            product_name="Ball Valve",
            material="SUS316L",
            quantity=2,
            moq=10,
            moq_met=False,
            trade_term="EXW",
            unit_price=200.0,
            discount_rate=0.0,
            discounted_unit_price=200.0,
            freight_factor=1.0,
            total_price=400.0,
            lead_time_days=10,
            warnings=[],  # Missing required MOQ warning!
        )


def test_repository_catalog_and_quote_persistence(test_db_url: str) -> None:
    with get_db_session(test_db_url) as session:
        repo = QuoteRepository(session)
        products = repo.list_products()
        assert len(products) == 20
        valve = repo.get_product_by_sku_or_name("SQ-VLV-316L-DN50")
        assert valve is not None
        assert len(valve.tiers) == 3
        # Seeded historical quote must exist independently of how many newer
        # quotes other tests appended to the shared session-scoped database.
        seeded = repo.get_quote_by_no("Q-2026-0001")
        assert seeded is not None
        assert seeded.sku == "SQ-VLV-316L-DN50"
        assert seeded.total_price == Decimal("14383.95")
