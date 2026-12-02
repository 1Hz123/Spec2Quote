"""Tests for BM25, FAISS, RRF fusion, metadata filtering, and ablation modes."""

from __future__ import annotations

from app.parser.schemas import ParsedChunk
from app.retrieval.embedder import HashEmbedder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import LexicalReranker


def _sample_chunks() -> list[ParsedChunk]:
    return [
        ParsedChunk(
            chunk_id="c1",
            source="01_valve_sus316l_dn50.md",
            page=1,
            chunk_type="table",
            title="SQ-VLV-316L-DN50 法兰气动球阀",
            product_code="SQ-VLV-316L-DN50",
            material="SUS316L",
            moq=10,
            headers=["参数", "规格"],
            text=(
                "[SQ-VLV-316L-DN50]\n| 参数 | 规格 |\n| --- | --- |\n"
                "| 压力 | PN40 |\n| 材质 | SUS316L |"
            ),
        ),
        ParsedChunk(
            chunk_id="c2",
            source="07_duplex_gate_valve_dn100.pdf",
            page=2,
            chunk_type="table",
            title="SQ-VLV-DUP-DN100 双相钢高压闸阀",
            product_code="SQ-VLV-DUP-DN100",
            material="F51-2205",
            moq=5,
            headers=["参数", "规格"],
            text=(
                "[SQ-VLV-DUP-DN100]\n| 参数 | 规格 |\n| --- | --- |\n"
                "| 材质 | F51-2205 |\n| 认证 | EN10204 3.1 |"
            ),
        ),
        ParsedChunk(
            chunk_id="c3",
            source="09_pressure_transmitter_40mpa.pdf",
            page=1,
            chunk_type="table",
            title="SQ-SNS-PRS-40M 智能压力变送器",
            product_code="SQ-SNS-PRS-40M",
            material="Hastelloy-C276",
            moq=10,
            headers=["参数", "规格"],
            text=(
                "[SQ-SNS-PRS-40M]\n| 参数 | 规格 |\n| --- | --- |\n"
                "| 量程 | 0~40MPa |\n| 膜片 | Hastelloy-C276 |"
            ),
        ),
    ]


def test_all_four_ablation_modes_and_material_filter(tmp_path) -> None:
    chunks = _sample_chunks()
    ret = HybridRetriever.from_chunks(
        chunks,
        embedder=HashEmbedder(),
        reranker=LexicalReranker(),
    )
    ret.save(tmp_path)
    loaded = HybridRetriever.load(
        tmp_path,
        embedder=HashEmbedder(),
        reranker=LexicalReranker(),
    )

    for mode in ("bm25", "faiss", "hybrid", "hybrid_rerank"):
        hits = loaded.search("EN10204 3.1 双相钢闸阀 SQ-VLV-DUP-DN100", top_k=2, mode=mode)  # type: ignore[arg-type]
        assert hits, f"Expected hits for mode {mode}"
        assert hits[0].source == "07_duplex_gate_valve_dn100.pdf"

    filtered = loaded.search("阀门 压力", top_k=5, mode="hybrid_rerank", material_filter="SUS316L")
    assert all(h.material == "SUS316L" for h in filtered)


def test_offline_retriever_finds_page2_and_scan_chunks(offline_retriever: HybridRetriever) -> None:
    hits = offline_retriever.search("Inconel-625 高温镍基合金针型阀 SQ-VLV-INC-DN25", top_k=5)
    assert any(h.source == "14_inconel_needle_valve_scan.png" for h in hits)

    hits_p2 = offline_retriever.search("SQ-PMP-316L-15KW NPSHr 振动标准", top_k=5)
    assert any(h.source == "08_sanitary_pump_15kw.pdf" for h in hits_p2)
