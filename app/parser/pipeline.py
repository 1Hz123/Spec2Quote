"""Unified document ingestion for Markdown/TXT, text PDFs, and *normal* images.

Rules
-----
- ``.md`` / ``.txt`` : UTF-8 text, chunked directly.
- ``.pdf``           : must have a text layer on every page; image-only (scanned)
                       pages are rejected with ``scanned_pdf``.
- ``.png/.jpg/.jpeg``: delegated to the external ``opencv-preprocessor`` package,
                       which rejects corrupt / skewed / empty images with
                       ``image_error`` instead of trying to repair them.
"""

from __future__ import annotations

from pathlib import Path

from app.parser.chunker import chunk_markdown_document, table_grid_to_markdown
from app.parser.errors import DocumentRejectedError
from app.parser.image_gateway import ImageDocument, extract_image_document
from app.parser.pdf_parser import parse_pdf_pages
from app.parser.schemas import ParsedChunk

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def parse_document(
    file_path: str | Path,
) -> tuple[list[ParsedChunk], ImageDocument | None]:
    """Parse one document into context-preserving chunks.

    Returns ``(chunks, image_document)``; ``image_document`` is only set for image
    inputs and carries the preview images / detected skew for the API layer.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentRejectedError(
            "unsupported", f"不支持的文件类型 '{ext}'（仅支持 md/txt/pdf/png/jpg）"
        )

    if ext in {".md", ".txt"}:
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentRejectedError(
                "unsupported", f"文本文件必须为 UTF-8 编码：{path.name}"
            ) from exc
        chunks = chunk_markdown_document(source=path.name, pages_markdown=[(1, content)])
        return chunks, None

    if ext in IMAGE_EXTENSIONS:
        document = extract_image_document(path)
        chunks = chunk_markdown_document(
            source=path.name, pages_markdown=[(1, document.markdown)]
        )
        return chunks, document

    pages = parse_pdf_pages(path)
    pages_markdown: list[tuple[int, str]] = []
    for page in pages:
        sections: list[str] = []
        if page.text_blocks:
            sections.extend(page.text_blocks)
        for grid in page.tables:
            _, _, md_tbl = table_grid_to_markdown(grid)
            if md_tbl:
                sections.append(md_tbl)
        pages_markdown.append((page.page_num, "\n\n".join(sections)))

    chunks = chunk_markdown_document(source=path.name, pages_markdown=pages_markdown)
    return chunks, None


def parse_directory(spec_dir: str | Path) -> list[ParsedChunk]:
    """Parse every supported document in a directory in deterministic filename order.

    Raises:
        DocumentRejectedError: the first unacceptable file aborts ingestion, so a
            bad scan can never silently enter the knowledge base.
    """
    directory = Path(spec_dir)
    if not directory.exists():
        return []
    all_chunks: list[ParsedChunk] = []
    for file_path in sorted(directory.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            chunks, _ = parse_document(file_path)
            all_chunks.extend(chunks)
    return all_chunks
