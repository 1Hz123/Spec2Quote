"""PDF parsing via pdfplumber; text-layer required, scanned pages are rejected."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber

from app.parser.errors import DocumentRejectedError

# A hostile upload can declare thousands of pages; bound it explicitly.
MAX_PDF_PAGES = 100


@dataclass
class ExtractedPage:
    """Extracted content from a single PDF page."""

    page_num: int
    text_blocks: list[str]
    tables: list[list[list[str]]]


def _normalize_pdfplumber_table(raw_table: list[list[str | None]]) -> list[list[str]]:
    """Clean cell text and handle merged-cell None placeholders cleanly."""
    if not raw_table:
        return []

    cleaned: list[list[str]] = []
    for r_idx, row in enumerate(raw_table):
        norm_row: list[str] = []
        for c_idx, cell in enumerate(row):
            val = (cell or "").replace("\n", " ").strip()
            # In merged vertical cells (rowspan > 1), pdfplumber returns None in subsequent rows;
            # forward-fill first-column category/group labels when a data row leaves it blank.
            if not val and cell is None and r_idx > 0 and c_idx == 0 and cleaned:
                val = cleaned[-1][0]
            # In merged horizontal header cells (colspan > 1), copy left header if None
            if not val and cell is None and r_idx == 0 and c_idx > 0:
                val = norm_row[c_idx - 1]
            norm_row.append(val)
        if any(cell for cell in norm_row):
            cleaned.append(norm_row)
    return cleaned


def parse_pdf_pages(pdf_path: str | Path) -> list[ExtractedPage]:
    """Extract structured tables and prose per page; reject image-only pages."""
    path = Path(pdf_path)
    pages_out: list[ExtractedPage] = []

    try:
        pdf = pdfplumber.open(str(path))
    except Exception as exc:  # pdfminer raises its own exception types
        raise DocumentRejectedError(
            "unsupported", f"PDF 无法打开或已损坏：{path.name}"
        ) from exc

    with pdf:
        if len(pdf.pages) > MAX_PDF_PAGES:
            raise DocumentRejectedError(
                "unsupported",
                f"PDF 页数 {len(pdf.pages)} 超过上限 {MAX_PDF_PAGES}：{path.name}",
            )

        for idx, page in enumerate(pdf.pages):
            page_num = idx + 1
            found_tables = page.find_tables(
                table_settings={
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    "snap_tolerance": 4,
                    "join_tolerance": 4,
                }
            )
            table_bboxes = [t.bbox for t in found_tables]
            tables_clean: list[list[list[str]]] = []
            for tbl in found_tables:
                norm = _normalize_pdfplumber_table(tbl.extract())
                if norm and len(norm) >= 2:
                    tables_clean.append(norm)

            # Filter out words inside table bboxes so table text is not duplicated in prose
            def _not_in_tables(
                obj: dict[str, Any],
                bboxes: list[tuple[float, float, float, float]] = table_bboxes,
            ) -> bool:
                if "x0" not in obj or "top" not in obj:
                    return True
                cx = (float(obj["x0"]) + float(obj["x1"])) / 2.0
                cy = (float(obj["top"]) + float(obj["bottom"])) / 2.0
                for x0, top, x1, bottom in bboxes:
                    if x0 - 2 <= cx <= x1 + 2 and top - 2 <= cy <= bottom + 2:
                        return False
                return True

            filtered_page = page.filter(_not_in_tables) if table_bboxes else page
            raw_text = (filtered_page.extract_text() or "").strip()

            if len(raw_text) < 25 and not tables_clean:
                if page.images:
                    raise DocumentRejectedError(
                        "scanned_pdf",
                        (
                            f"PDF 第 {page_num} 页没有文本层（疑似扫描件）：{path.name}。"
                            "本系统仅接受带文本层的正常 PDF。"
                        ),
                    )
                # A genuinely blank page carries no information; skip it.
                continue

            text_blocks = [blk.strip() for blk in raw_text.split("\n\n") if blk.strip()]
            pages_out.append(
                ExtractedPage(
                    page_num=page_num,
                    text_blocks=text_blocks,
                    tables=tables_clean,
                )
            )

    return pages_out
