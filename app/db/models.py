"""SQLAlchemy ORM models for MySQL / SQLite business tables."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import DateTime, ForeignKey, Integer, Numeric, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


class Product(Base):
    """Master SKU table storing material, pricing, MOQ, and inventory."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    product_name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    material: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    spec_summary: Mapped[str] = mapped_column(Text, nullable=False)
    base_unit_price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    currency: Mapped[str] = mapped_column(String(8), default="USD", nullable=False)
    moq: Mapped[int] = mapped_column(Integer, nullable=False)
    stock_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    lead_time_days: Mapped[int] = mapped_column(Integer, default=14, nullable=False)
    source_doc: Mapped[str] = mapped_column(String(255), nullable=False)

    tiers: Mapped[list["TierDiscount"]] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        order_by="TierDiscount.min_qty",
    )


class TierDiscount(Base):
    """Quantity-based tiered discount rules per SKU."""

    __tablename__ = "tier_discounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("products.sku", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    min_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    max_qty: Mapped[int | None] = mapped_column(Integer, nullable=True)
    discount_rate: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    description: Mapped[str] = mapped_column(String(200), default="", nullable=False)

    product: Mapped[Product] = relationship(back_populates="tiers")


class QuoteRecord(Base):
    """Historical and newly generated quotation records with audit trace."""

    __tablename__ = "quote_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    quote_no: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    customer_inquiry: Mapped[str] = mapped_column(Text, nullable=False)
    sku: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    quantity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    trade_term: Mapped[str | None] = mapped_column(String(16), nullable=True)
    target_port: Mapped[str | None] = mapped_column(String(100), nullable=True)
    unit_price: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    discount_rate: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    freight_factor: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    total_price: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    currency: Mapped[str] = mapped_column(String(8), default="USD", nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    warnings_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    citations_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    trace_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
