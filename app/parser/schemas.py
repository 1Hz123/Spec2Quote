"""Pydantic schemas for document parsing and chunking."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TableBlock(BaseModel):
    """Structured representation of a parsed table."""

    page: int = 1
    title: str = ""
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str = ""


class ParsedChunk(BaseModel):
    """A retrievable document chunk carrying table/title context and structured metadata."""

    chunk_id: str
    source: str
    page: int = 1
    chunk_type: Literal["text", "table"] = "text"
    title: str = ""
    product_code: str | None = None
    material: str | None = None
    moq: int | None = None
    headers: list[str] = Field(default_factory=list)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
