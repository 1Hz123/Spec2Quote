"""Smart Quotation Agent orchestrating Function Calling, Pydantic validation, and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from app.agent.calculator import calculate_quotation_deterministic
from app.agent.llm_client import (
    CircuitBreakerOpenError,
    MockQuotationLLM,
    OpenAICompatibleClient,
    UpstreamLLMError,
    build_llm_client,
)
from app.agent.schemas import AgentResponse, AgentStep, Citation, QuotationPayload
from app.agent.tools import TOOL_DEFINITIONS, ToolExecutor
from app.config import get_settings
from app.db.repository import QuoteRepository
from app.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是 Spec2Quote 工业规格书智能报价 Agent。请严格遵守以下工程准则：
1. 必须先调用 search_spec_docs 检索规格书，核对产品型号、材质与参数出处。
2. 必须调用 query_sku_info 查询 MySQL 主数据中的基准单价、MOQ、库存和阶梯折扣规则。
3. 绝不允许自行心算乘法或折扣，必须调用 calculate_quotation 完成确定性计算。
4. 若询盘缺少数量、贸易术语（EXW/FOB/CIF/DDP）、FOB/CIF 目的港或型号不明，必须调用
   ask_clarification 反问，禁止编造报价。
5. 最终回复中请附上严格符合 QuotationPayload 的 ```json ... ``` 报价单结构。"""

JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_payload(text: str) -> dict[str, Any] | None:
    """Extract structured quotation JSON from LLM output."""
    match = JSON_BLOCK_RE.search(text)
    raw = match.group(1) if match else text.strip()
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end <= start:
            return None
        raw = raw[start : end + 1]
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def verify_quote_provenance(
    quotation: QuotationPayload,
    calc_result: dict[str, Any] | None,
    product: dict[str, Any] | None,
    retrieved_sources: set[str],
) -> str | None:
    """Cross-check a validated quotation against the actual tool outputs.

    ``QuotationPayload`` only proves the numbers are internally consistent: a
    hallucinating — or prompt-injected — LLM can emit a cheap, self-consistent
    price (e.g. 1 USD/unit) that passes Pydantic. Every exported figure must
    instead be traceable to the deterministic calculator and the SKU master data.
    """
    if calc_result is None:
        return "missing calculate_quotation output; no deterministic price to trust"
    if product is None:
        return "missing query_sku_info output; SKU master data unverified"

    # Authoritative recomputation straight from the SKU master record. This is
    # independent of whatever arguments the LLM fed to the calculator, so a model
    # that strips discount tiers or lowers the MOQ cannot slip past validation.
    try:
        expected = calculate_quotation_deterministic(
            unit_price=product["base_unit_price"],
            quantity=int(quotation.quantity),
            discount_rules=product["discount_rules"],
            trade_term=str(quotation.trade_term),
            moq=int(product["moq"]),
            stock_qty=int(product["stock_qty"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return f"SKU master data unusable: {type(exc).__name__}: {exc}"

    for field, got, expected_value in (
        ("sku", quotation.sku, product["sku"]),
        ("quantity", quotation.quantity, expected["quantity"]),
        ("moq", quotation.moq, expected["moq"]),
        ("moq_met", quotation.moq_met, expected["moq_met"]),
        ("trade_term", quotation.trade_term, expected["trade_term"]),
    ):
        if got != expected_value:
            return f"{field} mismatch with SKU master data: {got!r} != {expected_value!r}"

    for field, got, expected_value, tol in (
        ("unit_price", quotation.unit_price, expected["unit_price"], 0.01),
        (
            "discounted_unit_price",
            quotation.discounted_unit_price,
            expected["discounted_unit_price"],
            0.01,
        ),
        ("discount_rate", quotation.discount_rate, expected["discount_rate"], 1e-6),
        ("freight_factor", quotation.freight_factor, expected["freight_factor"], 1e-6),
        ("total_price", quotation.total_price, expected["total_price"], 0.01),
    ):
        if abs(float(got) - float(expected_value)) > tol:
            return (
                f"{field} mismatch with deterministic recalculation: "
                f"{got} != {expected_value}"
            )

    # The calculator itself must have been fed the same master data; otherwise the
    # tool output is a parallel, tampered price universe.
    if abs(float(calc_result["total_price"]) - float(expected["total_price"])) > 0.01:
        return "calculate_quotation was invoked with inputs that diverge from SKU master data"

    if retrieved_sources:
        unknown = sorted(
            {c.source for c in quotation.citations if c.source not in retrieved_sources}
        )
        if unknown:
            return f"citations reference documents that were never retrieved: {unknown}"

    return None


class QuoteAgent:
    """Tool-calling quotation agent with Pydantic guardrails and SSE step streaming."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        repo: QuoteRepository,
        llm_client: OpenAICompatibleClient | MockQuotationLLM | None = None,
        temperature: float | None = None,
    ) -> None:
        settings = get_settings()
        self.retriever = retriever
        self.repo = repo
        self.llm = llm_client or build_llm_client()
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.executor = ToolExecutor(retriever=retriever, repo=repo)

    async def _run_core(
        self,
        inquiry: str,
        event_queue: asyncio.Queue[dict[str, Any]] | None = None,
    ) -> AgentResponse:
        async def _emit(event: str, data: dict[str, Any]) -> None:
            if event_queue is not None:
                await event_queue.put({"event": event, "data": data})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": inquiry},
        ]
        tool_trace: list[str] = []
        steps: list[AgentStep] = []
        citations: list[Citation] = []
        retrieved_sources: set[str] = set()
        clarification_info: dict[str, Any] | None = None
        last_calc_result: dict[str, Any] | None = None
        last_product_result: dict[str, Any] | None = None

        step_idx = 0
        final_text = ""

        async def _record_step(stage: str, detail: str, tool_name: str | None = None) -> None:
            nonlocal step_idx
            step_idx += 1
            step = AgentStep(step_index=step_idx, stage=stage, tool_name=tool_name, detail=detail)
            steps.append(step)
            await _emit("step", step.model_dump())

        await _record_step("parse_inquiry", f"开始解析客户询盘：{inquiry[:80]}")

        try:
            for _turn in range(6):
                llm_res = await self.llm.chat_completion(
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    temperature=self.temperature,
                )

                if not llm_res.tool_calls:
                    final_text = llm_res.content
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_res.content or "",
                        "tool_calls": llm_res.tool_calls,
                    }
                )

                for tc in llm_res.tool_calls:
                    fn_spec = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn_spec, dict):
                        fn_spec = {}
                    fn_name = str(fn_spec.get("name") or "")
                    raw_args = fn_spec.get("arguments", "{}")
                    tool_trace.append(fn_name)

                    args: dict[str, Any] = {}
                    parse_error: str | None = None
                    try:
                        parsed = (
                            json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        )
                        if not isinstance(parsed, dict):
                            raise ValueError("tool arguments must be a JSON object")
                        args = parsed
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        parse_error = f"{type(exc).__name__}: {exc}"

                    stage_desc = {
                        "search_spec_docs": "正在检索规格书与多页参数表...",
                        "query_sku_info": (
                            "正在查询 MySQL 主数据与阶梯折扣"
                            f"（{args.get('sku_or_name', '')}）..."
                        ),
                        "calculate_quotation": "正在执行 Python 确定性阶梯报价计算...",
                        "ask_clarification": "检测到关键询盘字段缺失，触发澄清反问...",
                    }.get(fn_name, f"正在调用工具 {fn_name}...")
                    await _record_step(fn_name, stage_desc, tool_name=fn_name)

                    if parse_error is not None:
                        # Invalid JSON / non-object arguments from the LLM must not crash
                        # the request; feed the error back so the model can self-correct.
                        tool_out = {"error": f"Invalid tool arguments: {parse_error}"}
                    else:
                        try:
                            tool_out = self.executor.execute(fn_name, args)
                        except (KeyError, TypeError, ValueError) as exc:
                            tool_out = {"error": f"{type(exc).__name__}: {exc}"}

                    if fn_name == "search_spec_docs":
                        found = tool_out.get("results", [])
                        retrieved_sources.update(str(r["source"]) for r in found)
                        for item in found[:3]:
                            citations.append(
                                Citation(
                                    source=item["source"],
                                    page=item["page"],
                                    title=item.get("title", ""),
                                    snippet=item.get("text", "")[:180],
                                )
                            )
                    elif fn_name == "query_sku_info" and tool_out.get("found"):
                        last_product_result = tool_out["product"]
                    elif fn_name == "calculate_quotation" and "total_price" in tool_out:
                        last_calc_result = tool_out
                    elif fn_name == "ask_clarification":
                        clarification_info = tool_out

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn_name,
                            "content": self.executor.dumps(tool_out),
                        }
                    )
        except (CircuitBreakerOpenError, UpstreamLLMError) as exc:
            await _record_step("degraded", f"上游模型限流或熔断触发降级：{exc}")
            record = self.repo.save_quote(
                customer_inquiry=inquiry,
                status="manual_review",
                warnings=[f"LLM upstream degraded: {exc}"],
                citations=[c.model_dump() for c in citations],
                trace=tool_trace,
            )
            resp = AgentResponse(
                quote_no=record.quote_no,
                status="manual_review",
                answer="当前大模型服务繁忙或触发熔断保护，报价请求已降级转入人工复核队列。",
                tool_trace=tool_trace,
                steps=steps,
                citations=citations,
                manual_review_required=True,
            )
            await _emit("quotation", resp.model_dump())
            return resp

        # Clarification branch
        if clarification_info is not None:
            question = clarification_info["question"]
            record = self.repo.save_quote(
                customer_inquiry=inquiry,
                status="clarification_needed",
                warnings=clarification_info.get("missing_fields", []),
                citations=[c.model_dump() for c in citations],
                trace=tool_trace,
            )
            resp = AgentResponse(
                quote_no=record.quote_no,
                status="clarification_needed",
                answer=final_text or question,
                missing_fields=clarification_info.get("missing_fields", []),
                clarification_question=question,
                tool_trace=tool_trace,
                steps=steps,
                citations=citations,
            )
            await _stream_tokens(question, _emit)
            await _emit("quotation", resp.model_dump())
            return resp

        # Quotation validation branch (with 1 automatic repair retry on ValidationError)
        quotation: QuotationPayload | None = None
        validation_error: str | None = None

        for attempt in range(2):
            parsed_json = _extract_json_payload(final_text)
            if parsed_json is not None:
                if not parsed_json.get("citations") and citations:
                    parsed_json["citations"] = [c.model_dump() for c in citations[:2]]
                try:
                    quotation = QuotationPayload.model_validate(parsed_json)
                    break
                except ValidationError as err:
                    validation_error = str(err)
            else:
                validation_error = "Missing structured JSON quotation block in LLM response."

            if attempt == 0 and last_calc_result is not None and last_product_result is not None:
                await _record_step(
                    "pydantic_retry",
                    f"Pydantic 校验未通过，触发修正重试：{validation_error}",
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"你的报价 JSON 未通过校验：{validation_error}。"
                            f"请严格使用工具 calculate_quotation 返回的精确数值"
                            "重新输出 ```json ... ``` 报价。"
                        ),
                    }
                )
                retry_res = await self.llm.chat_completion(
                    messages=messages, tools=None, temperature=0.0
                )
                final_text = retry_res.content

        if quotation is None:
            record = self.repo.save_quote(
                customer_inquiry=inquiry,
                status="manual_review",
                sku=last_product_result["sku"] if last_product_result else None,
                warnings=[f"Pydantic validation failed: {validation_error}"],
                citations=[c.model_dump() for c in citations],
                trace=tool_trace,
            )
            resp = AgentResponse(
                quote_no=record.quote_no,
                status="manual_review",
                answer="结构化报价校验未通过，已自动标记为人工复核。",
                tool_trace=tool_trace,
                steps=steps,
                citations=citations,
                manual_review_required=True,
            )
            await _stream_tokens(resp.answer, _emit)
            await _emit("quotation", resp.model_dump())
            return resp

        provenance_error = verify_quote_provenance(
            quotation,
            last_calc_result,
            last_product_result,
            retrieved_sources,
        )
        if provenance_error is not None:
            await _record_step(
                "provenance_rejected",
                f"报价数值与工具输出/主数据不一致，转人工复核：{provenance_error}",
            )
            record = self.repo.save_quote(
                customer_inquiry=inquiry,
                status="manual_review",
                sku=quotation.sku,
                quantity=quotation.quantity,
                trade_term=quotation.trade_term,
                warnings=[f"报价来源校验失败：{provenance_error}"],
                citations=[c.model_dump() for c in quotation.citations],
                trace=tool_trace,
            )
            resp = AgentResponse(
                quote_no=record.quote_no,
                status="manual_review",
                answer=(
                    "报价数值与确定性计算结果或 SKU 主数据不一致，"
                    "已转人工复核，未对外出具报价。"
                ),
                tool_trace=tool_trace,
                steps=steps,
                citations=citations,
                manual_review_required=True,
            )
            await _stream_tokens(resp.answer, _emit)
            await _emit("quotation", resp.model_dump())
            return resp

        record = self.repo.save_quote(
            customer_inquiry=inquiry,
            status="quoted",
            sku=quotation.sku,
            quantity=quotation.quantity,
            trade_term=quotation.trade_term,
            target_port=quotation.target_port,
            unit_price=Decimal(str(quotation.unit_price)),
            discount_rate=Decimal(str(quotation.discount_rate)),
            freight_factor=Decimal(str(quotation.freight_factor)),
            total_price=Decimal(str(quotation.total_price)),
            currency=quotation.currency,
            warnings=quotation.warnings,
            citations=[c.model_dump() for c in quotation.citations],
            trace=tool_trace,
        )

        clean_answer = JSON_BLOCK_RE.sub("", final_text).strip() or (
            f"报价单 {record.quote_no} 已生成：{quotation.sku} x {quotation.quantity}，"
            f"总价 {quotation.total_price} {quotation.currency}。"
        )
        resp = AgentResponse(
            quote_no=record.quote_no,
            status="quoted",
            answer=clean_answer,
            quotation=quotation,
            tool_trace=tool_trace,
            steps=steps,
            citations=quotation.citations or citations,
        )
        await _stream_tokens(clean_answer, _emit)
        await _emit("quotation", resp.model_dump())
        return resp

    async def run(self, inquiry: str) -> AgentResponse:
        """Run the quotation pipeline non-streaming and return validated AgentResponse."""
        return await self._run_core(inquiry, event_queue=None)

    async def stream_events(self, inquiry: str) -> AsyncIterator[dict[str, Any]]:
        """Execute quotation pipeline while yielding real-time SSE events."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def _worker() -> None:
            try:
                await self._run_core(inquiry, event_queue=queue)
            except Exception as exc:
                # Log the detail server-side; never ship internal exception text
                # (SQL fragments, file paths, URLs) to the SSE client.
                logger.exception("Quotation stream failed")
                await queue.put(
                    {
                        "event": "error",
                        "data": {
                            "message": "internal error while generating the quotation",
                            "type": type(exc).__name__,
                        },
                    }
                )
            finally:
                await queue.put({"event": "done", "data": {"ok": True}})

        task = asyncio.create_task(_worker())
        try:
            while True:
                item = await queue.get()
                yield item
                if item["event"] == "done":
                    break
        finally:
            await task


async def _stream_tokens(
    text: str,
    emit: Any,
    chunk_size: int = 8,
) -> None:
    """Stream text progressively as SSE token events."""
    for i in range(0, len(text), chunk_size):
        await emit("token", {"text": text[i : i + chunk_size]})
        await asyncio.sleep(0)
