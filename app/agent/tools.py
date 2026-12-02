"""Function Calling tool schemas and deterministic executors."""

from __future__ import annotations

import json
from typing import Any

from app.agent.calculator import calculate_quotation_deterministic
from app.db.repository import QuoteRepository
from app.retrieval.hybrid_retriever import HybridRetriever

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_spec_docs",
            "description": (
                "Search parsed technical specification documents (including Markdown tables and "
                "OCR-extracted scanned specs) to find SKU codes, materials, pressure/temperature "
                "ratings, and MOQ."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query with product name, SKU, or technical specs.",
                    },
                    "material_filter": {
                        "type": "string",
                        "description": "Optional material code filter such as SUS316L, F51-2205.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sku_info",
            "description": (
                "Query the MySQL product master database for current base unit price, currency, "
                "MOQ, stock quantity, lead time, and tiered quantity discount rules."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_or_name": {
                        "type": "string",
                        "description": "Exact SKU (e.g. SQ-VLV-316L-DN50) or product name.",
                    }
                },
                "required": ["sku_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_quotation",
            "description": (
                "Pure Python deterministic quotation calculator. Must be used for all price, "
                "tiered discount, freight factor (EXW/FOB/CIF/DDP), and total calculation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "unit_price": {"type": "number"},
                    "quantity": {"type": "integer"},
                    "discount_rules": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "trade_term": {
                        "type": "string",
                        "enum": ["EXW", "FOB", "CIF", "DDP"],
                    },
                    "moq": {"type": "integer"},
                    "stock_qty": {"type": "integer"},
                },
                "required": ["unit_price", "quantity", "discount_rules", "trade_term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_clarification",
            "description": (
                "Call this tool instead of guessing when the customer inquiry is missing critical "
                "quotation parameters such as quantity, trade term (EXW/FOB/CIF/DDP), target port "
                "(for FOB/CIF), or specific SKU/material."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "missing_fields": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "reason": {"type": "string"},
                },
                "required": ["missing_fields", "reason"],
            },
        },
    },
]


class ToolExecutor:
    """Executes Agent tool calls against HybridRetriever, QuoteRepository, and Python calculator."""

    def __init__(self, retriever: HybridRetriever, repo: QuoteRepository) -> None:
        self.retriever = retriever
        self.repo = repo

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call and return a JSON-serializable dict."""
        if name == "search_spec_docs":
            query = str(arguments.get("query", ""))
            mat_filter = arguments.get("material_filter")
            hits = self.retriever.search(query, top_k=5, material_filter=mat_filter)
            return {
                "count": len(hits),
                "results": [
                    {
                        "source": h.source,
                        "page": h.page,
                        "title": h.title,
                        "product_code": h.product_code,
                        "material": h.material,
                        "moq": h.moq,
                        "score": h.score,
                        "text": h.text,
                    }
                    for h in hits
                ],
            }

        if name == "query_sku_info":
            sku_or_name = str(arguments.get("sku_or_name", ""))
            product = self.repo.get_product_by_sku_or_name(sku_or_name)
            if product is None:
                return {"found": False, "error": f"SKU or product not found: {sku_or_name}"}
            return {"found": True, "product": self.repo.serialize_product(product)}

        if name == "calculate_quotation":
            return calculate_quotation_deterministic(
                unit_price=float(arguments["unit_price"]),
                quantity=int(arguments["quantity"]),
                discount_rules=list(arguments.get("discount_rules", [])),
                trade_term=str(arguments["trade_term"]),
                moq=int(arguments.get("moq", 1)),
                stock_qty=(
                    int(arguments["stock_qty"]) if arguments.get("stock_qty") is not None else None
                ),
            )

        if name == "ask_clarification":
            missing = [str(f) for f in arguments.get("missing_fields", [])]
            reason = str(arguments.get("reason", ""))
            field_labels = {
                "quantity": "采购数量",
                "trade_term": "贸易术语（EXW / FOB / CIF / DDP）",
                "target_port": "目的港 / 装运港名称",
                "sku_or_product": "具体产品型号或规格参数",
                "material": "材质要求",
            }
            readable = [field_labels.get(m, m) for m in missing]
            question = f"为生成准确报价，请补充以下信息：{'、'.join(readable)}。（原因：{reason}）"
            return {
                "clarification_required": True,
                "missing_fields": missing,
                "question": question,
            }

        return {"error": f"Unknown tool: {name}"}

    @staticmethod
    def dumps(data: Any) -> str:
        return json.dumps(data, ensure_ascii=False)
