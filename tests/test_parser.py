"""Tests for chunking, text-PDF parsing, and the strict image acceptance gateway."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.parser.chunker import chunk_markdown_document, extract_structured_metadata
from app.parser.errors import DocumentRejectedError
from app.parser.pipeline import parse_document

ROOT = Path(__file__).resolve().parent.parent
SPECS_DIR = ROOT / "data" / "specs"
REJECTED_DIR = ROOT / "data" / "eval" / "rejected"


def test_cross_page_table_header_and_title_propagation() -> None:
    """Verify Page 2 continuation table inherits Page 1 headers and owning product title."""
    p1 = (
        "# SQ-VLV-DUP-DN100 双相钢闸阀\n\n"
        "| 分组 | 参数名称 | 技术规格 | 标准 |\n"
        "| --- | --- | --- | --- |\n"
        "| 核心参数 | 阀体材质 | F51-2205 | ASTM A890 |"
    )
    p2 = (
        "| 检验参数 | 无损检测 | 100% RT + PT | ASME B16.34 |\n"
        "| 检验参数 | 起订量 MOQ | 5 台 | 出口木箱 |"
    )
    chunks = chunk_markdown_document(
        source="dummy.pdf",
        pages_markdown=[(1, p1), (2, p2)],
    )
    p2_table_chunks = [c for c in chunks if c.page == 2 and c.chunk_type == "table"]
    assert p2_table_chunks
    chk = p2_table_chunks[0]
    assert chk.headers == ["分组", "参数名称", "技术规格", "标准"]
    assert "参数名称" in chk.text
    assert "SQ-VLV-DUP-DN100" in chk.title
    assert chk.moq == 5


def test_extract_structured_metadata() -> None:
    meta = extract_structured_metadata("型号 SQ-SNS-PRS-40M 材质 Hastelloy-C276 起订量 MOQ: 10 台")
    assert meta["product_code"] == "SQ-SNS-PRS-40M"
    assert meta["material"] == "Hastelloy-C276"
    assert meta["moq"] == 10


def test_text_and_markdown_are_chunked(tmp_path: Path) -> None:
    txt = tmp_path / "spec.txt"
    txt.write_text(
        "SQ-VLV-316L-DN50 法兰气动球阀\n材质 SUS316L\n起订量 MOQ: 10 台",
        encoding="utf-8",
    )
    chunks, image_doc = parse_document(txt)
    assert image_doc is None
    assert chunks and chunks[0].product_code == "SQ-VLV-316L-DN50"


def test_complex_pdf_keeps_page2_tables() -> None:
    """The native multi-page PDF must still expose its Page 2 continuation table."""
    pdf_path = SPECS_DIR / "07_duplex_gate_valve_dn100.pdf"
    if not pdf_path.exists():
        pytest.skip("dataset not generated")
    chunks, image_doc = parse_document(pdf_path)
    assert image_doc is None
    p2_tables = [c for c in chunks if c.page == 2 and c.chunk_type == "table"]
    assert p2_tables, "Page 2 continuation table should be parsed"
    assert "参数名称" in p2_tables[0].text


def test_normal_scan_image_is_accepted_and_ocrd() -> None:
    """A clean, upright scan is OCR'd through the external component."""
    pytest.importorskip("opencv_preprocessor")
    img_path = SPECS_DIR / "14_inconel_needle_valve_scan.png"
    if not img_path.exists():
        pytest.skip("dataset not generated")

    chunks, image_doc = parse_document(img_path)
    assert image_doc is not None
    assert abs(image_doc.detected_skew_deg) <= 1.0
    assert image_doc.before_png.startswith(b"\x89PNG")

    combined = "\n".join(c.text for c in chunks).upper().replace(" ", "")
    assert "SQ-VLV-INC-DN25" in combined


def test_skewed_image_is_rejected() -> None:
    """A skewed scan must return an image error instead of being deskewed."""
    pytest.importorskip("opencv_preprocessor")
    img_path = REJECTED_DIR / "14_inconel_needle_valve_scan.png"
    if not img_path.exists():
        pytest.skip("rejected samples not generated")

    with pytest.raises(DocumentRejectedError) as err:
        parse_document(img_path)
    assert err.value.code == "image_error"
    assert "倾斜" in str(err.value)


def test_scanned_pdf_is_rejected() -> None:
    """Image-only PDFs have no text layer and are not accepted."""
    pdf_path = REJECTED_DIR / "18_hydraulic_cylinder_scan.pdf"
    if not pdf_path.exists():
        pytest.skip("rejected samples not generated")

    with pytest.raises(DocumentRejectedError) as err:
        parse_document(pdf_path)
    assert err.value.code == "scanned_pdf"


def test_corrupt_image_is_rejected(tmp_path: Path) -> None:
    pytest.importorskip("opencv_preprocessor")
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not a real png" * 10)

    with pytest.raises(DocumentRejectedError) as err:
        parse_document(bad)
    assert err.value.code == "image_error"
