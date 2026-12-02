"""LLM client with exponential-backoff retry (429/5xx), circuit breaker, and deterministic mock."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import get_settings
from app.db.session import DEFAULT_PRODUCTS


class UpstreamLLMError(RuntimeError):
    """Raised when upstream LLM fails after retries."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CircuitBreakerOpenError(UpstreamLLMError):
    """Raised when circuit breaker is open due to consecutive upstream errors."""


@dataclass
class CircuitBreaker:
    """Thread-safe/async-friendly consecutive-failure circuit breaker."""

    failure_threshold: int = 5
    reset_timeout_seconds: float = 30.0
    consecutive_failures: int = 0
    opened_at: float | None = None

    def allow_request(self) -> bool:
        if self.opened_at is None:
            return True
        return (time.monotonic() - self.opened_at) >= self.reset_timeout_seconds

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.opened_at = time.monotonic()

    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if (time.monotonic() - self.opened_at) >= self.reset_timeout_seconds:
            return "half_open"
        return "open"


@dataclass
class LLMCallResult:
    """Normalized response from chat completion turn."""

    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retries_used: int = 0


class OpenAICompatibleClient:
    """Async OpenAI-compatible client with 429 backoff retry and circuit breaker."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.25,
        circuit_breaker: CircuitBreaker | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.transport = transport

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMCallResult:
        if not self.circuit_breaker.allow_request():
            raise CircuitBreakerOpenError(
                "LLM circuit breaker is open; degrading to manual review.", status_code=503
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout_seconds,
                    transport=self.transport,
                ) as client:
                    resp = await client.post(url, headers=headers, json=payload)

                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise UpstreamLLMError(
                        f"Upstream HTTP {resp.status_code}: {resp.text[:200]}",
                        status_code=resp.status_code,
                    )
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]["message"]
                self.circuit_breaker.record_success()
                return LLMCallResult(
                    content=choice.get("content") or "",
                    tool_calls=choice.get("tool_calls") or [],
                    retries_used=attempt,
                )
            except (UpstreamLLMError, httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    delay = self.backoff_base_seconds * (2**attempt) + random.uniform(0.0, 0.05)
                    await asyncio.sleep(delay)
                else:
                    self.circuit_breaker.record_failure()

        status = getattr(last_err, "status_code", None)
        raise UpstreamLLMError(f"LLM failed after retries: {last_err}", status_code=status)


# --- Deterministic Rule-Guided Mock LLM for Offline / CI / Fast Benchmark Mode ---

_SKU_PATTERNS = re.compile(r"\b(SQ-[A-Z0-9]+(?:-[A-Z0-9]+)+)\b", re.IGNORECASE)
_QTY_PATTERNS = [
    re.compile(
        r"(?:采购|购买|需要|订购|报价|询价|order|quote|buy|qty|quantity)\s*[:：]?\s*(\d+)\s*(?:台|件|套|只|根|支|个|条|片|pcs|sets?|units?|lengths?)?",
        re.IGNORECASE,
    ),
    re.compile(r"(\d+)\s*(?:台|件|套|只|根|支|个|条|片|pcs|sets?|units?|lengths?)", re.IGNORECASE),
]
_TERM_PATTERN = re.compile(r"\b(EXW|FOB|CIF|DDP)\b", re.IGNORECASE)
_PORT_PATTERN = re.compile(
    r"(?:FOB|CIF)\s+([A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\s-]{1,24})",
    re.IGNORECASE,
)


def extract_inquiry_slots(inquiry: str) -> dict[str, Any]:
    """Deterministically parse SKU/product hints, quantity, trade term, and target port."""
    sku_match = _SKU_PATTERNS.search(inquiry)
    sku_hint = sku_match.group(1).upper() if sku_match else None

    quantity: int | None = None
    for pat in _QTY_PATTERNS:
        m = pat.search(inquiry)
        if m:
            quantity = int(m.group(1))
            break

    term_match = _TERM_PATTERN.search(inquiry)
    trade_term = term_match.group(1).upper() if term_match else None

    target_port: str | None = None
    if trade_term in {"FOB", "CIF"}:
        pm = _PORT_PATTERN.search(inquiry)
        if pm:
            candidate = pm.group(1).strip().strip("，。,.；;")
            for stop in [
                "，", ",", "。", "的", "请", "报价", "价格", "交期", "含税", "and", "with",
            ]:
                if stop in candidate:
                    candidate = candidate.split(stop, 1)[0].strip()
            non_port_words = {
                "价格", "报价", "价", "单价", "费用", "条款", "price", "quote", "terms",
            }
            if candidate and candidate.lower() not in non_port_words:
                target_port = candidate
        # Also detect standalone Chinese port names
        if not target_port:
            for port in [
                "上海港", "宁波港", "深圳港", "青岛港", "天津港",
                "Rotterdam", "Hamburg", "Singapore", "Los Angeles",
            ]:
                if port.lower() in inquiry.lower():
                    target_port = port
                    break

    material_hint: str | None = None
    for mat in [
        "SUS316L", "SUS304", "F51-2205", "Hastelloy-C276", "Gr2-Titanium",
        "Inconel-625", "Inconel-718", "PTFE-Elgiloy", "PTFE-316L", "FKM-Viton",
        "AL6063-T5", "A105-WCB", "42CrMo", "A4-80",
    ]:
        if mat.lower() in inquiry.lower():
            material_hint = mat
            break

    return {
        "sku_hint": sku_hint,
        "material_hint": material_hint,
        "quantity": quantity,
        "trade_term": trade_term,
        "target_port": target_port,
    }


_TECH_SPEC_RE = re.compile(
    r"\b(?:DN\s?\d+|PN\s?\d+|CL(?:ASS)?\s?\d+|SUS\s?\d{3}L?|F51[-\s]?2205"
    r"|INCONEL[-\s]?\d+|HASTELLOY[-\s]?C276|PTFE|FKM|A4[-\s]?80|42CrMo"
    r"|Gr2|MPa|bar)\b",
    re.IGNORECASE,
)


def _tech_tokens(text: str) -> set[str]:
    """Extract normalized engineering tokens (DN50, PN40, SUS316L, ...) from free text."""
    return {
        m.group(0).upper().replace(" ", "").replace("-", "")
        for m in _TECH_SPEC_RE.finditer(text)
    }


def _corroborates(inquiry: str, chunk_text: str) -> bool:
    """Return True only when the inquiry and a retrieved chunk share a concrete spec token.

    This prevents the agent from quoting an arbitrary top-ranked chunk for an
    out-of-catalog inquiry that merely happens to retrieve something.
    """
    query_tokens = _tech_tokens(inquiry)
    if not query_tokens:
        return False
    chunk_norm = chunk_text.upper().replace(" ", "").replace("-", "")
    return any(token in chunk_norm for token in query_tokens)


def _match_known_sku_from_text(inquiry: str) -> str | None:
    lower = inquiry.lower()
    for p in DEFAULT_PRODUCTS:
        if p["sku"].lower() in lower:
            return str(p["sku"])
    # Check distinctive Chinese/English product keywords
    keyword_map = [
        ("气动球阀", "SQ-VLV-316L-DN50"),
        ("ball valve", "SQ-VLV-316L-DN50"),
        ("蝶阀", "SQ-VLV-304-DN80"),
        ("butterfly valve", "SQ-VLV-304-DN80"),
        ("pt100", "SQ-SNS-PT100-M12"),
        ("铂电阻", "SQ-SNS-PT100-M12"),
        ("六角螺栓", "SQ-FST-A480-M16"),
        ("hex bolt", "SQ-FST-A480-M16"),
        ("油封", "SQ-SL-FKM-120"),
        ("oil seal", "SQ-SL-FKM-120"),
        ("烧结", "SQ-FLT-316L-5UM"),
        ("滤芯", "SQ-FLT-316L-5UM"),
        ("filter cartridge", "SQ-FLT-316L-5UM"),
        ("闸阀", "SQ-VLV-DUP-DN100"),
        ("gate valve", "SQ-VLV-DUP-DN100"),
        ("离心泵", "SQ-PMP-316L-15KW"),
        ("centrifugal pump", "SQ-PMP-316L-15KW"),
        ("压力变送器", "SQ-SNS-PRS-40M"),
        ("pressure transmitter", "SQ-SNS-PRS-40M"),
        ("换热器", "SQ-HEX-TI-25M2"),
        ("heat exchanger", "SQ-HEX-TI-25M2"),
        ("气动执行器", "SQ-ACT-PNEU-SR80"),
        ("pneumatic actuator", "SQ-ACT-PNEU-SR80"),
        ("仪表管", "SQ-PIP-316L-SCH40"),
        ("tubing", "SQ-PIP-316L-SCH40"),
        ("对焊法兰", "SQ-FLG-WCB-DN150"),
        ("weld neck flange", "SQ-FLG-WCB-DN150"),
        ("针型阀", "SQ-VLV-INC-DN25"),
        ("needle valve", "SQ-VLV-INC-DN25"),
        ("流量计", "SQ-SNS-FLW-DN50"),
        ("flowmeter", "SQ-SNS-FLW-DN50"),
        ("泛塞封", "SQ-SL-PTFE-80"),
        ("energized seal", "SQ-SL-PTFE-80"),
        ("双头螺柱", "SQ-FST-INC718-M20"),
        ("stud bolt", "SQ-FST-INC718-M20"),
        ("液压油缸", "SQ-HYD-CLD-63"),
        ("hydraulic cylinder", "SQ-HYD-CLD-63"),
        ("管夹", "SQ-CMP-2205-CLAMP"),
        ("pipe clamp", "SQ-CMP-2205-CLAMP"),
        ("安全阀", "SQ-VLV-SAF-DN40"),
        ("safety relief valve", "SQ-VLV-SAF-DN40"),
    ]
    for kw, sku in keyword_map:
        if kw in lower:
            return sku
    return None


class MockQuotationLLM:
    """Deterministic multi-turn Function Calling simulator for offline testing and CI."""

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMCallResult:
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        slots = extract_inquiry_slots(user_msg)

        tool_messages = [m for m in messages if m["role"] == "tool"]
        called_names = [m.get("name") for m in tool_messages]

        # Turn 1: always search spec docs first
        if "search_spec_docs" not in called_names:
            args: dict[str, Any] = {"query": user_msg}
            if slots["material_hint"]:
                args["material_filter"] = slots["material_hint"]
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "call_search_1",
                        "type": "function",
                        "function": {
                            "name": "search_spec_docs",
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ]
            )

        search_res = json.loads(tool_messages[0]["content"])
        results = search_res.get("results", [])

        # Determine matched SKU from inquiry or, only when corroborated by a concrete
        # spec token, the top RAG result. Never quote an unverified retrieval hit.
        matched_sku = slots["sku_hint"] or _match_known_sku_from_text(user_msg)
        if not matched_sku and results:
            top = results[0]
            if top.get("product_code") and _corroborates(user_msg, top.get("text", "")):
                matched_sku = top["product_code"]

        # Turn 2: query MySQL SKU info if product identified and not yet queried
        if matched_sku and "query_sku_info" not in called_names:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "call_sku_2",
                        "type": "function",
                        "function": {
                            "name": "query_sku_info",
                            "arguments": json.dumps(
                                {"sku_or_name": matched_sku}, ensure_ascii=False
                            ),
                        },
                    }
                ]
            )

        sku_payload: dict[str, Any] = {}
        for m in tool_messages:
            if m.get("name") == "query_sku_info":
                sku_payload = json.loads(m["content"])

        # Check for missing required quotation slots or out-of-catalog refusal
        if not matched_sku or not sku_payload.get("found", False):
            # Refuse or clarify unknown product
            if "ask_clarification" not in called_names:
                return LLMCallResult(
                    tool_calls=[
                        {
                            "id": "call_clarify_unknown",
                            "type": "function",
                            "function": {
                                "name": "ask_clarification",
                                "arguments": json.dumps(
                                    {
                                        "missing_fields": ["sku_or_product"],
                                        "reason": "未在规格书或产品主数据中匹配到明确的 SKU 型号",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ]
                )
            clarify_res = json.loads(tool_messages[-1]["content"])
            return LLMCallResult(content=clarify_res["question"])

        missing: list[str] = []
        if slots["quantity"] is None:
            missing.append("quantity")
        if slots["trade_term"] is None:
            missing.append("trade_term")
        elif slots["trade_term"] in {"FOB", "CIF"} and not slots["target_port"]:
            missing.append("target_port")

        if missing and "ask_clarification" not in called_names:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "call_clarify_3",
                        "type": "function",
                        "function": {
                            "name": "ask_clarification",
                            "arguments": json.dumps(
                                {
                                    "missing_fields": missing,
                                    "reason": "缺少生成确定性报价所需的交易数量或贸易条款",
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            )

        if "ask_clarification" in called_names:
            clarify_res = json.loads(tool_messages[-1]["content"])
            return LLMCallResult(content=clarify_res["question"])

        product = sku_payload["product"]

        # Turn 3: call deterministic Python calculator
        if "calculate_quotation" not in called_names:
            calc_args = {
                "unit_price": product["base_unit_price"],
                "quantity": slots["quantity"],
                "discount_rules": product["discount_rules"],
                "trade_term": slots["trade_term"],
                "moq": product["moq"],
                "stock_qty": product["stock_qty"],
            }
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "call_calc_3",
                        "type": "function",
                        "function": {
                            "name": "calculate_quotation",
                            "arguments": json.dumps(calc_args, ensure_ascii=False),
                        },
                    }
                ]
            )

        calc_res = json.loads(tool_messages[-1]["content"])
        top_cit = (
            results[0]
            if results
            else {
                "source": product["source_doc"],
                "page": 1,
                "title": product["product_name"],
                "text": product["spec_summary"],
            }
        )

        payload = {
            "sku": product["sku"],
            "product_name": product["product_name"],
            "material": product["material"],
            "quantity": calc_res["quantity"],
            "moq": calc_res["moq"],
            "moq_met": calc_res["moq_met"],
            "trade_term": calc_res["trade_term"],
            "target_port": slots["target_port"],
            "unit_price": calc_res["unit_price"],
            "discount_rate": calc_res["discount_rate"],
            "discounted_unit_price": calc_res["discounted_unit_price"],
            "freight_factor": calc_res["freight_factor"],
            "total_price": calc_res["total_price"],
            "currency": product["currency"],
            "lead_time_days": product["lead_time_days"],
            "warnings": calc_res["warnings"],
            "citations": [
                {
                    "source": top_cit["source"],
                    "page": top_cit["page"],
                    "title": top_cit.get("title", ""),
                    "snippet": top_cit.get("text", "")[:180],
                }
            ],
        }
        summary = (
            f"已完成 {product['sku']}（{product['product_name']}）的规格核验与报价计算："
            f"数量 {calc_res['quantity']}，贸易条款 {calc_res['trade_term']}"
            f"{' ' + slots['target_port'] if slots['target_port'] else ''}，"
            f"基准单价 {calc_res['unit_price']} {product['currency']}，"
            f"阶梯折扣 {calc_res['discount_rate'] * 100:.1f}%，"
            f"运费系数 {calc_res['freight_factor']}，"
            f"总价 {calc_res['total_price']} {product['currency']}。"
        )
        if calc_res["warnings"]:
            summary += " 注意：" + "；".join(calc_res["warnings"])

        return LLMCallResult(
            content=(
                f"{summary}\n\n```json\n"
                f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
            )
        )


def build_llm_client() -> OpenAICompatibleClient | MockQuotationLLM:
    """Instantiate configured LLM client (Mock or OpenAI-compatible)."""
    settings = get_settings()
    if settings.llm_mode == "mock" or not settings.llm_api_key:
        return MockQuotationLLM()
    return OpenAICompatibleClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        circuit_breaker=CircuitBreaker(
            failure_threshold=settings.circuit_breaker_threshold,
            reset_timeout_seconds=settings.circuit_breaker_reset_seconds,
        ),
    )
