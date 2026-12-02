"""Markdown table normalization, cross-page header preservation, and structured chunking."""

from __future__ import annotations

import re
from typing import Any

from app.parser.schemas import ParsedChunk

SKU_RE = re.compile(r"\b(SQ-[A-Z0-9]+(?:-[A-Z0-9]+)+)\b", re.IGNORECASE)
MOQ_RE = re.compile(
    r"(?:MOQ|起订量|最小起订量)\s*[:：]?\s*[|｜]?\s*(\d+)",
    re.IGNORECASE,
)
KNOWN_MATERIALS = [
    "SUS316L",
    "SUS304",
    "F51-2205",
    "Hastelloy-C276",
    "Gr2-Titanium",
    "Inconel-625",
    "Inconel-718",
    "PTFE-Elgiloy",
    "PTFE-316L",
    "FKM-Viton",
    "AL6063-T5",
    "A105-WCB",
    "42CrMo",
    "A4-80",
]


def extract_structured_metadata(text: str, title: str = "") -> dict[str, Any]:
    """Extract product_code, material, and MOQ metadata from chunk text/title."""
    combined = f"{title}\n{text}"
    sku_match = SKU_RE.search(combined)
    moq_match = MOQ_RE.search(combined)

    material: str | None = None
    upper_text = combined.upper()
    for mat in KNOWN_MATERIALS:
        if mat.upper() in upper_text:
            material = mat
            break

    return {
        "product_code": sku_match.group(1).upper() if sku_match else None,
        "material": material,
        "moq": int(moq_match.group(1)) if moq_match else None,
    }


def table_grid_to_markdown(grid: list[list[str]]) -> tuple[list[str], list[list[str]], str]:
    """Convert a 2D list of strings into (headers, data_rows, markdown_str)."""
    if not grid:
        return [], [], ""
    headers = [c.strip() for c in grid[0]]
    rows = [[c.strip() for c in r] for r in grid[1:]]
    md_lines = [
        "| " + " | ".join(h.replace("|", "/") for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        padded = r + [""] * (len(headers) - len(r))
        cells = [c.replace("|", "/") for c in padded[: len(headers)]]
        md_lines.append("| " + " | ".join(cells) + " |")
    return headers, rows, "\n".join(md_lines)


def _looks_like_continuation_row(first_row: list[str], prev_headers: list[str]) -> bool:
    """Heuristic: page N+1 table continues page N table if col count matches and row 0 is data."""
    if not prev_headers or len(first_row) != len(prev_headers):
        return False
    norm_first = [c.strip().lower() for c in first_row]
    norm_prev = [c.strip().lower() for c in prev_headers]
    if norm_first == norm_prev:
        return False

    header_exact_terms = {
        "分组", "类别", "参数", "参数名称", "参数项目", "项目", "技术规格", "规格", "规格数值",
        "标准", "执行标准", "标准与备注", "备注", "备注说明", "单位", "型号",
        "group", "category", "parameter", "item", "specification", "spec",
        "standard", "note", "unit",
    }
    header_like_cells = sum(1 for cell in norm_first if cell in header_exact_terms)
    if header_like_cells >= 2:
        return False

    # Data rows typically contain numbers/units or standard codes across cells
    joined = " ".join(norm_first)
    has_digits_or_code = bool(
        re.search(
            r"\d|astm|asme|iso|din|en\s*\d|norsok|api|sil|rt\s*\+|mp[a]|bar|kg|mm",
            joined,
        )
    )
    return has_digits_or_code


def chunk_markdown_document(
    *,
    source: str,
    pages_markdown: list[tuple[int, str]],
    max_text_chars: int = 750,
    rows_per_table_chunk: int = 10,
) -> list[ParsedChunk]:
    """Split page-level markdown into context-preserving text and table chunks.

    - Preserves owning product title across all pages/chunks.
    - Detects Markdown tables, propagates headers across page breaks, and keeps headers
      in every split table chunk.
    """
    chunks: list[ParsedChunk] = []
    current_title = source
    last_table_headers: list[str] = []
    doc_level_meta: dict[str, Any] = {"product_code": None, "material": None, "moq": None}

    full_preview = "\n".join(md for _, md in pages_markdown)
    doc_level_meta = extract_structured_metadata(full_preview, source)

    chunk_counter = 0

    def _emit_chunk(
        *,
        page: int,
        chunk_type: str,
        title: str,
        body: str,
        headers: list[str] | None = None,
    ) -> None:
        nonlocal chunk_counter
        chunk_counter += 1
        meta = extract_structured_metadata(body, title)
        product_code = meta["product_code"] or doc_level_meta["product_code"]
        material = meta["material"] or doc_level_meta["material"]
        moq = meta["moq"] if meta["moq"] is not None else doc_level_meta["moq"]
        prefixed_text = body if title in body else f"[{title}]\n{body}"
        chunks.append(
            ParsedChunk(
                chunk_id=f"{source}::p{page}::c{chunk_counter}",
                source=source,
                page=page,
                chunk_type="table" if chunk_type == "table" else "text",
                title=title,
                product_code=product_code,
                material=material,
                moq=moq,
                headers=headers or [],
                text=prefixed_text,
                metadata={
                    "source": source,
                    "page": page,
                    "title": title,
                    "chunk_type": chunk_type,
                    "product_code": product_code,
                    "material": material,
                    "moq": moq,
                },
            )
        )

    for page_num, md in pages_markdown:
        lines = md.splitlines()
        idx = 0
        text_buf: list[str] = []

        def _flush_text(title: str, p_num: int = page_num) -> None:
            nonlocal text_buf
            joined = "\n".join(text_buf).strip()
            text_buf = []
            if not joined:
                return
            # Split long prose cleanly by paragraph boundaries
            paragraphs = [p.strip() for p in re.split(r"\n{2,}", joined) if p.strip()]
            buf = ""
            for para in paragraphs:
                if buf and len(buf) + len(para) + 2 > max_text_chars:
                    _emit_chunk(page=p_num, chunk_type="text", title=title, body=buf)
                    buf = para
                else:
                    buf = f"{buf}\n\n{para}".strip() if buf else para
            if buf:
                _emit_chunk(page=p_num, chunk_type="text", title=title, body=buf)

        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()

            # Track top-level / section titles
            if stripped.startswith("#"):
                _flush_text(current_title)
                heading = stripped.lstrip("#").strip()
                if stripped.startswith("# ") or current_title == source:
                    current_title = heading
                text_buf.append(stripped)
                idx += 1
                continue

            # Detect Markdown table block: | ... | followed by | --- | ...
            if stripped.startswith("|") and stripped.endswith("|"):
                _flush_text(current_title)
                tbl_lines: list[str] = []
                while idx < len(lines) and lines[idx].strip().startswith("|"):
                    tbl_lines.append(lines[idx].strip())
                    idx += 1

                parsed_rows = [
                    [c.strip() for c in ln.strip("|").split("|")]
                    for ln in tbl_lines
                    if not re.fullmatch(r"[\s|:-]+", ln)
                ]
                if not parsed_rows:
                    continue

                # Cross-page header propagation if this table continued from previous page
                if last_table_headers and _looks_like_continuation_row(
                    parsed_rows[0], last_table_headers
                ):
                    headers = last_table_headers
                    data_rows = parsed_rows
                else:
                    headers = parsed_rows[0]
                    data_rows = parsed_rows[1:]
                    last_table_headers = headers

                if not data_rows:
                    _, _, md_tbl = table_grid_to_markdown([headers])
                    _emit_chunk(
                        page=page_num,
                        chunk_type="table",
                        title=current_title,
                        body=md_tbl,
                        headers=headers,
                    )
                else:
                    for start in range(0, len(data_rows), rows_per_table_chunk):
                        slice_rows = data_rows[start : start + rows_per_table_chunk]
                        _, _, md_tbl = table_grid_to_markdown([headers, *slice_rows])
                        _emit_chunk(
                            page=page_num,
                            chunk_type="table",
                            title=current_title,
                            body=md_tbl,
                            headers=headers,
                        )
                continue

            text_buf.append(line)
            idx += 1

        _flush_text(current_title)

    return chunks
