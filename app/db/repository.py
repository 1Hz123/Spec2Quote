"""Repository helpers for SKU lookup, tier discounts, and quotation persistence."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Product, QuoteRecord


class QuoteRepository:
    """Data access layer for products, discount tiers, and quote records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_product_by_sku_or_name(self, sku_or_name: str) -> Product | None:
        """Look up a product by exact SKU (case-insensitive) or fuzzy name/material match."""
        query_text = sku_or_name.strip()
        if not query_text:
            return None

        stmt_exact = (
            select(Product)
            .options(selectinload(Product.tiers))
            .where(Product.sku.ilike(query_text))
        )
        exact = self.session.scalar(stmt_exact)
        if exact is not None:
            return exact

        pattern = f"%{query_text}%"
        stmt_fuzzy = (
            select(Product)
            .options(selectinload(Product.tiers))
            .where(
                or_(
                    Product.sku.ilike(pattern),
                    Product.product_name.ilike(pattern),
                    Product.spec_summary.ilike(pattern),
                )
            )
            .limit(1)
        )
        return self.session.scalar(stmt_fuzzy)

    def list_products(self, material: str | None = None) -> list[Product]:
        """List catalog products, optionally filtered by material."""
        stmt = select(Product).options(selectinload(Product.tiers)).order_by(Product.sku)
        if material:
            stmt = stmt.where(Product.material.ilike(f"%{material.strip()}%"))
        return list(self.session.scalars(stmt).all())

    def serialize_product(self, product: Product) -> dict[str, Any]:
        """Serialize Product and its TierDiscount rows into JSON-safe dict."""
        return {
            "sku": product.sku,
            "product_name": product.product_name,
            "category": product.category,
            "material": product.material,
            "spec_summary": product.spec_summary,
            "base_unit_price": float(product.base_unit_price),
            "currency": product.currency,
            "moq": product.moq,
            "stock_qty": product.stock_qty,
            "lead_time_days": product.lead_time_days,
            "source_doc": product.source_doc,
            "discount_rules": [
                {
                    "min_qty": tier.min_qty,
                    "max_qty": tier.max_qty,
                    "discount_rate": float(tier.discount_rate),
                    "description": tier.description,
                }
                for tier in product.tiers
            ],
        }

    def save_quote(
        self,
        *,
        customer_inquiry: str,
        status: str,
        sku: str | None = None,
        quantity: int | None = None,
        trade_term: str | None = None,
        target_port: str | None = None,
        unit_price: Decimal | None = None,
        discount_rate: Decimal | None = None,
        freight_factor: Decimal | None = None,
        total_price: Decimal | None = None,
        currency: str = "USD",
        warnings: list[str] | None = None,
        citations: list[dict[str, Any]] | None = None,
        trace: list[str] | None = None,
    ) -> QuoteRecord:
        """Persist a quotation or clarification/refusal record with a unique quote number."""
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        quote_no = f"Q-{stamp}-{uuid.uuid4().hex[:6].upper()}"
        record = QuoteRecord(
            quote_no=quote_no,
            customer_inquiry=customer_inquiry,
            sku=sku,
            quantity=quantity,
            trade_term=trade_term,
            target_port=target_port,
            unit_price=unit_price,
            discount_rate=discount_rate,
            freight_factor=freight_factor,
            total_price=total_price,
            currency=currency,
            status=status,
            warnings_json=json.dumps(warnings or [], ensure_ascii=False),
            citations_json=json.dumps(citations or [], ensure_ascii=False),
            trace_json=json.dumps(trace or [], ensure_ascii=False),
        )
        self.session.add(record)
        self.session.commit()
        return record

    def list_quotes(self, limit: int = 20) -> list[QuoteRecord]:
        """Return recent quotation records ordered newest first."""
        stmt = select(QuoteRecord).order_by(QuoteRecord.id.desc()).limit(limit)
        return list(self.session.scalars(stmt).all())

    def get_quote_by_no(self, quote_no: str) -> QuoteRecord | None:
        """Fetch a single quotation record by its business quote number."""
        return self.session.scalar(
            select(QuoteRecord).where(QuoteRecord.quote_no == quote_no)
        )

    def count_quotes(self) -> int:
        """Return the total number of persisted quotation records."""
        return int(self.session.scalar(select(func.count()).select_from(QuoteRecord)) or 0)
