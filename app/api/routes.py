"""FastAPI routes including SSE streaming quotation, parse preview, and catalog queries."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.agent.quote_agent import QuoteAgent
from app.agent.schemas import AgentResponse
from app.api.schemas import HealthResponse, QuoteRequest, RetrieveRequest
from app.config import get_settings
from app.db.repository import QuoteRepository
from app.db.session import get_db_session
from app.parser.errors import DocumentRejectedError
from app.parser.pipeline import SUPPORTED_EXTENSIONS, parse_directory, parse_document
from app.retrieval.hybrid_retriever import HybridRetriever

router = APIRouter()

# Hard limits for untrusted uploads (memory / CPU exhaustion protection).
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024

# Windows device names are reserved regardless of extension.
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_upload_filename(filename: str | None) -> str:
    """Strip any directory component so an upload can never escape the temp dir.

    Multipart filenames are fully attacker-controlled: ``..\\..\\x.png`` or an
    absolute Windows path such as ``C:\\Windows\\Temp\\x.png`` would otherwise be
    joined onto the temp directory and written *outside* of it (CWE-22).
    """
    raw = (filename or "").replace("\\", "/")
    name = PurePosixPath(raw).name.strip()
    # isprintable() drops NUL and control characters in one pass.
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    name = name.replace("/", "_").replace("\\", "_").rstrip(" .")
    if name in {"", ".", ".."}:
        return "upload"

    # Windows device names are reserved even with an extension (CON.png, LPT1.jpg).
    if name.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        name = f"_{name}"

    # Keep the extension intact while bounding the overall length.
    if len(name) > 120:
        suffix = PurePosixPath(name).suffix
        name = name[: 120 - len(suffix)] + suffix
    return name


async def read_upload_limited(upload: UploadFile, max_bytes: int | None = None) -> bytes:
    """Read an UploadFile with a hard byte cap instead of loading it blindly."""
    limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    declared = getattr(upload, "size", None)
    if declared and declared > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Upload too large: {declared} bytes (limit {limit}).",
        )
    buffer = bytearray()
    while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
        buffer.extend(chunk)
        if len(buffer) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Upload too large: exceeds {limit} bytes.",
            )
    return bytes(buffer)


def require_api_token(request: Request) -> None:
    """Optional bearer-token guard.

    Disabled unless ``API_TOKEN`` is configured, so local dev/CI keep working;
    once set, the expensive mutating endpoints require ``Authorization: Bearer``.
    """
    expected = get_settings().api_token
    if not expected:
        return
    header = request.headers.get("authorization", "")
    provided = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not provided:
        provided = request.headers.get("x-api-token", "").strip()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _get_retriever(request: Request) -> HybridRetriever:
    retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever is not initialized.")
    return retriever


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    retriever = getattr(request.app.state, "retriever", None)
    chunk_count = len(retriever.vector_store.chunks) if retriever else 0
    with get_db_session(settings.database_url) as session:
        repo = QuoteRepository(session)
        product_count = len(repo.list_products())
    return HealthResponse(
        status="ok",
        database=settings.database_url.split("://", 1)[0],
        index_chunks=chunk_count,
        retrieval_mode=settings.retrieval_mode,
        llm_mode=settings.llm_mode,
        extra={"catalog_products": product_count},
    )


@router.post(
    "/api/v1/quote",
    response_model=AgentResponse,
    tags=["quotation"],
    dependencies=[Depends(require_api_token)],
)
async def create_quote(payload: QuoteRequest, request: Request) -> AgentResponse:
    """Run the intelligent quotation Agent and return validated structured JSON."""
    settings = get_settings()
    retriever = _get_retriever(request)
    if payload.retrieval_mode:
        retriever = HybridRetriever(
            vector_store=retriever.vector_store,
            bm25_index=retriever.bm25_index,
            embedder=retriever.embedder,
            reranker=retriever.reranker,
            default_mode=payload.retrieval_mode,
        )
    llm_override = getattr(request.app.state, "llm_client", None)
    with get_db_session(settings.database_url) as session:
        repo = QuoteRepository(session)
        agent = QuoteAgent(retriever=retriever, repo=repo, llm_client=llm_override)
        return await agent.run(payload.inquiry)


@router.post(
    "/api/v1/quote/stream",
    tags=["quotation"],
    dependencies=[Depends(require_api_token)],
)
async def stream_quote(payload: QuoteRequest, request: Request) -> StreamingResponse:
    """Stream Agent reasoning steps, progressive tokens, and final validated quotation via SSE."""
    settings = get_settings()
    retriever = _get_retriever(request)
    if payload.retrieval_mode:
        retriever = HybridRetriever(
            vector_store=retriever.vector_store,
            bm25_index=retriever.bm25_index,
            embedder=retriever.embedder,
            reranker=retriever.reranker,
            default_mode=payload.retrieval_mode,
        )
    llm_override = getattr(request.app.state, "llm_client", None)

    async def _event_generator() -> AsyncIterator[str]:
        with get_db_session(settings.database_url) as session:
            repo = QuoteRepository(session)
            agent = QuoteAgent(retriever=retriever, repo=repo, llm_client=llm_override)
            async for evt in agent.stream_events(payload.inquiry):
                yield _format_sse(evt["event"], evt["data"])

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/api/v1/retrieve",
    tags=["retrieval"],
    dependencies=[Depends(require_api_token)],
)
async def retrieve_specs(payload: RetrieveRequest, request: Request) -> dict[str, Any]:
    """Run hybrid RAG retrieval under any of the 4 ablation modes."""
    retriever = _get_retriever(request)
    hits = retriever.search(
        payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        material_filter=payload.material_filter,
    )
    return {
        "mode": payload.mode,
        "count": len(hits),
        "results": [h.model_dump() for h in hits],
    }


@router.post(
    "/api/v1/docs/parse-preview",
    tags=["parser"],
    dependencies=[Depends(require_api_token)],
)
async def parse_preview(file: UploadFile = File(...)) -> Any:
    """Inspect a normal document: Markdown/TXT, text PDF, or upright image.

    Image inputs are delegated to the external ``opencv-preprocessor`` package;
    corrupt or skewed images return HTTP 422 with ``code="image_error"``.
    """
    filename = sanitize_upload_filename(file.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {suffix}")

    raw_bytes = await read_upload_limited(file)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / filename
        tmp_path.write_bytes(raw_bytes)

        try:
            # Parsing/OCR is CPU-bound and can take seconds; run it off the event
            # loop so one upload cannot stall health checks or other requests.
            chunks, image_doc = await asyncio.to_thread(parse_document, tmp_path)
        except DocumentRejectedError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": str(exc), "code": exc.code},
            )
        except Exception as exc:
            # Never surface a 500 (or an internal traceback) for client-supplied bytes.
            raise HTTPException(
                status_code=422,
                detail="无法解析该文件，请确认格式与内容有效。",
            ) from exc

        before_b64: str | None = None
        after_b64: str | None = None
        skew_deg: float | None = None
        if image_doc is not None:
            skew_deg = image_doc.detected_skew_deg
            before_b64 = base64.b64encode(image_doc.before_png).decode("ascii")
            after_b64 = base64.b64encode(image_doc.after_png).decode("ascii")

    return {
        "filename": filename,
        "detected_skew_deg": skew_deg,
        "before_image_base64": before_b64,
        "after_image_base64": after_b64,
        "chunk_count": len(chunks),
        "chunks": [c.model_dump() for c in chunks],
    }


@router.post(
    "/api/v1/ingest",
    tags=["retrieval"],
    dependencies=[Depends(require_api_token)],
)
async def rebuild_index(request: Request) -> Any:
    """Re-parse all spec sheets in SPEC_DIR and rebuild FAISS + BM25 indices."""
    settings = get_settings()
    old_ret = getattr(request.app.state, "retriever", None)
    # Full re-OCR + re-embedding takes minutes: keep the event loop responsive.
    try:
        chunks = await asyncio.to_thread(parse_directory, settings.spec_dir)
    except DocumentRejectedError as exc:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "code": exc.code},
        )
    new_ret = await asyncio.to_thread(
        HybridRetriever.from_chunks,
        chunks,
        embedder=old_ret.embedder if old_ret else None,
        reranker=old_ret.reranker if old_ret else None,
        default_mode=settings.retrieval_mode,
    )
    if chunks:
        await asyncio.to_thread(new_ret.save, settings.index_dir)
    request.app.state.retriever = new_ret
    return {"status": "rebuilt", "chunk_count": len(chunks)}


@router.get(
    "/api/v1/products",
    tags=["catalog"],
    dependencies=[Depends(require_api_token)],
)
async def list_products(material: str | None = None) -> dict[str, Any]:
    """List SKU master records and tier discount rules."""
    settings = get_settings()
    with get_db_session(settings.database_url) as session:
        repo = QuoteRepository(session)
        items = [repo.serialize_product(p) for p in repo.list_products(material=material)]
    return {"count": len(items), "products": items}


@router.get(
    "/api/v1/quotes",
    tags=["quotation"],
    dependencies=[Depends(require_api_token)],
)
async def list_quotes(limit: int = Query(20, ge=1, le=200)) -> dict[str, Any]:
    """List historical quotation records."""
    settings = get_settings()
    with get_db_session(settings.database_url) as session:
        repo = QuoteRepository(session)
        rows = repo.list_quotes(limit=limit)
    return {
        "count": len(rows),
        "quotes": [
            {
                "quote_no": r.quote_no,
                "sku": r.sku,
                "quantity": r.quantity,
                "trade_term": r.trade_term,
                "target_port": r.target_port,
                "total_price": float(r.total_price) if r.total_price is not None else None,
                "currency": r.currency,
                "status": r.status,
                "warnings": json.loads(r.warnings_json),
                "trace": json.loads(r.trace_json),
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }
