"""Pydantic schemas and strict numerical/guardrail validators for Quotation Agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

TradeTerm = Literal["EXW", "FOB", "CIF", "DDP"]


class Citation(BaseModel):
    """Source citation pointing back to a spec chunk and page."""

    source: str
    page: int = 1
    title: str = ""
    snippet: str = ""


class QuotationPayload(BaseModel):
    """Structured quotation validated by deterministic accounting invariants."""

    sku: str
    product_name: str
    material: str
    quantity: int = Field(gt=0, le=1_000_000)
    moq: int = Field(ge=1, le=1_000_000)
    moq_met: bool
    trade_term: TradeTerm
    target_port: str | None = None
    unit_price: float = Field(gt=0)
    discount_rate: float = Field(ge=0.0, lt=1.0)
    discounted_unit_price: float = Field(gt=0)
    freight_factor: float = Field(ge=1.0, le=2.0)
    total_price: float = Field(gt=0)
    currency: str = "USD"
    lead_time_days: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_accounting_and_moq_guardrails(self) -> QuotationPayload:
        """Enforce deterministic price arithmetic and MOQ warning invariants."""
        expected_disc_unit = round(self.unit_price * (1.0 - self.discount_rate), 4)
        if abs(self.discounted_unit_price - expected_disc_unit) > 0.02:
            raise ValueError(
                f"discounted_unit_price mismatch: got {self.discounted_unit_price}, "
                f"expected {expected_disc_unit}"
            )

        expected_total = round(
            self.unit_price * (1.0 - self.discount_rate) * self.quantity * self.freight_factor,
            2,
        )
        if abs(self.total_price - expected_total) > 0.05:
            raise ValueError(
                "total_price arithmetic mismatch: "
                f"got {self.total_price}, expected {expected_total}"
            )

        if self.quantity < self.moq:
            if self.moq_met:
                raise ValueError("moq_met must be False when quantity < moq.")
            has_moq_warning = any("MOQ" in w.upper() or "起订" in w for w in self.warnings)
            if not has_moq_warning:
                raise ValueError("warnings must contain an MOQ warning when quantity < moq.")
        elif not self.moq_met:
            raise ValueError("moq_met must be True when quantity >= moq.")

        has_port = bool(self.target_port and self.target_port.strip())
        if self.trade_term in {"FOB", "CIF"} and not has_port:
            raise ValueError(f"target_port is required for trade term {self.trade_term}.")

        return self


class AgentStep(BaseModel):
    """Single observable reasoning/tool step emitted to logs and SSE stream."""

    step_index: int
    stage: str
    tool_name: str | None = None
    detail: str


class AgentResponse(BaseModel):
    """Final response returned by QuoteAgent."""

    quote_no: str
    status: Literal["quoted", "clarification_needed", "manual_review", "refused"]
    answer: str
    quotation: QuotationPayload | None = None
    missing_fields: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    tool_trace: list[str] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    manual_review_required: bool = False
