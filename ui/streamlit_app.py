"""Interactive Streamlit demo UI for Spec2Quote (OpenCV deskew, SSE Agent trace, RAG ablation)."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "eval" / "results"

st.set_page_config(page_title="Spec2Quote - 复杂规格书混合 RAG 与智能报价 Agent", layout="wide")

API_BASE = st.sidebar.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")
API_TOKEN = st.sidebar.text_input(
    "API Token（服务端配置 API_TOKEN 时必填）", type="password"
)
HEADERS = {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}

st.title("Spec2Quote：面向复杂规格书的混合 RAG 与智能报价 Agent")
st.caption(
    "图片准入（仅接受正常图片，倾斜/残缺直接报错）+ pdfplumber 表格还原 + "
    "FAISS/BM25/Rerank + Function Calling 确定性报价 + SSE 流式输出"
)

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.subheader("1. 文档解析预览（正常图片 / 文本 PDF / MD / TXT）")
    uploaded = st.file_uploader(
        "上传正常扫描件 (.png/.jpg)、文本型 PDF 或 MD/TXT（倾斜或残缺图片会返回错误）",
        type=["png", "jpg", "jpeg", "pdf", "md", "txt"],
    )
    if uploaded is not None and st.button("运行解析", key="btn_parse"):
        with st.spinner("正在校验图片并解析表格..."):
            resp = httpx.post(
                f"{API_BASE}/api/v1/docs/parse-preview",
                files={"file": (uploaded.name, uploaded.getvalue())},
                headers=HEADERS,
                timeout=60.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.success(
                    f"解析完成：{data['filename']} | "
                    f"切块数：{data['chunk_count']}"
                )
                if data.get("before_image_base64") and data.get("after_image_base64"):
                    c1, c2 = st.columns(2)
                    c1.image(
                        base64.b64decode(data["before_image_base64"]),
                        caption="原图（已通过水平校验）",
                        use_container_width=True,
                    )
                    c2.image(
                        base64.b64decode(data["after_image_base64"]),
                        caption="OCR 前处理（去噪 + 轻微校正）",
                        use_container_width=True,
                    )
                for chk in data.get("chunks", [])[:5]:
                    with st.expander(f"[{chk['chunk_type']}] Page {chk['page']} - {chk['title']}"):
                        st.markdown(chk["text"])
            else:
                is_json = resp.headers.get("content-type", "").startswith("application/json")
                body = resp.json() if is_json else {}
                code = body.get("code", "")
                detail = body.get("detail", resp.text)
                st.error(f"图片/文档校验未通过{f'（{code}）' if code else ''}：{detail}")

with right_col:
    st.subheader("2. 智能报价 Agent（SSE 实时流式轨迹 + 确定性报价）")
    presets = [
        "采购 60 台 SQ-VLV-316L-DN50 SUS316L 法兰气动球阀，FOB Shanghai 报价",
        "双相钢高压闸阀 SQ-VLV-DUP-DN100 需要 30 台，核对下 EN10204 3.1，FOB Qingdao",
        "采购 40 台 Inconel-625 高温针型阀 SQ-VLV-INC-DN25，FOB Shanghai",
        "请问 SQ-VLV-316L-DN50 法兰气动球阀怎么卖？（测试缺参反问）",
    ]
    selected_preset = st.selectbox("选择示例询盘或自定义输入", presets)
    inquiry = st.text_area("客户询盘文本", value=selected_preset, height=90)
    mode = st.selectbox("检索消融模式", ["hybrid_rerank", "hybrid", "faiss", "bm25"])

    if st.button("发起 SSE 流式报价", type="primary"):
        trace_box = st.empty()
        token_box = st.empty()
        quote_box = st.empty()
        steps_log: list[str] = []
        streamed_text = ""

        try:
            with httpx.stream(
                "POST",
                f"{API_BASE}/api/v1/quote/stream",
                json={"inquiry": inquiry, "retrieval_mode": mode},
                headers=HEADERS,
                timeout=60.0,
            ) as resp:
                current_evt = ""
                for line in resp.iter_lines():
                    if line.startswith("event:"):
                        current_evt = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        if current_evt == "step":
                            steps_log.append(
                                f"Step {payload['step_index']} "
                                f"[{payload['stage']}]: {payload['detail']}"
                            )
                            trace_box.info("\n\n".join(steps_log))
                        elif current_evt == "token":
                            streamed_text += payload.get("text", "")
                            token_box.markdown(f"**Agent 回复：**\n\n{streamed_text}")
                        elif current_evt == "quotation":
                            quote_box.json(payload)
        except Exception as exc:
            st.error(f"请求失败（请确认 FastAPI 服务已在 {API_BASE} 启动）：{exc}")

st.divider()
st.subheader("3. 评测报告与 RAG 消融实验对比")
ablation_path = RESULTS_DIR / "rag_ablation.json"
ocr_path = RESULTS_DIR / "ocr_eval.json"
agent_path = RESULTS_DIR / "agent_eval.json"

m1, m2, m3 = st.columns(3)
if ablation_path.exists():
    ab_data = json.loads(ablation_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(ab_data["results"])
    with m1:
        st.markdown("**RAG 四模式消融对比 (Recall@5 & MRR)**")
        st.bar_chart(df.set_index("mode")[["recall_at_5", "mrr_at_5"]])
if ocr_path.exists():
    ocr_data = json.loads(ocr_path.read_text(encoding="utf-8"))
    with m2:
        st.markdown("**OpenCV 预处理前后 OCR 识别率**")
        st.metric(
            "OpenCV 纠偏后字段准确率",
            f"{ocr_data['opencv_ocr_field_accuracy'] * 100:.1f}%",
            delta=f"+{ocr_data['accuracy_gain_pct']:.1f}% vs 原始扫描",
        )
        st.metric("平均倾斜角误差", f"{ocr_data['mean_skew_abs_error_deg']:.2f}°")
if agent_path.exists():
    ag_data = json.loads(agent_path.read_text(encoding="utf-8"))
    with m3:
        st.markdown("**Agent 评测核心指标**")
        st.metric("工具轨迹准确率", f"{ag_data['tool_trajectory_accuracy'] * 100:.1f}%")
        st.metric("零误差计算准确率", f"{ag_data['zero_error_calc_accuracy'] * 100:.1f}%")
        st.metric("护栏反问准确率", f"{ag_data['clarification_guardrail_accuracy'] * 100:.1f}%")
