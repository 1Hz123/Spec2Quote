# Spec2Quote

**面向复杂工业规格书的混合 RAG（BM25 + FAISS + Cross-Encoder）与确定性报价 Agent。**

输入一份正常扫描图片、文本型 PDF 或 Markdown/TXT 规格书，输出一份可审计、可复算的结构化报价单：
检索到哪一页、哪张表、哪个材质条款，单价与折扣如何计算，全部有据可查。

> **图片准入原则**：本程序只接受「正常图片」（完整、水平、清晰）。倾斜或残缺的扫描件会直接返回
> `image_error`，不会被"尽力修复"。OpenCV 纠偏/去噪/OCR 已拆到独立组件
> [`../opencv-preprocessor`](#opencv-组件已分离)，主程序不再依赖 OpenCV。

---

## 1. 核心能力

| 能力 | 实现要点 |
| --- | --- |
| 文档准入 | Markdown / TXT（UTF-8）、带文本层的 PDF、正常 PNG/JPEG；扫描版 PDF 与坏图直接拒绝 |
| 图片校验（外部组件） | 独立 `opencv-preprocessor`：完整性/尺寸检查 + 倾斜角检测（默认 ±1°），不合格返回 `image_error` |
| OCR 与版面还原（外部组件） | RapidOCR 检测框按行聚类为 Markdown 表格，保留表头；跨页续表继承上一页表头与产品标题 |
| 混合检索 | jieba 分词 BM25 + FAISS 内积向量检索 + RRF 融合 + `bge-reranker-base` Cross-Encoder 重排 |
| 四模式消融 | `bm25` / `faiss` / `hybrid` / `hybrid_rerank` 一键切换，对比文档级与页面级 Recall@1/5、MRR |
| Agent 工具链 | Function Calling 三工具：`search_spec_docs` → `query_sku_info` → `calculate_quotation`；缺槽位时 `ask_clarification` |
| 确定性报价 | 纯 Python `Decimal` 计算阶梯折扣、贸易术语系数、MOQ/库存告警；**禁止 LLM 做任何算术** |
| 数值护栏 | Pydantic 校验 + 用 SKU 主数据重算三方比对；不一致转 `manual_review` |
| 高可用 | 429/5xx 指数退避重试 + 连续失败熔断，熔断后降级 `manual_review` 而非 500 |
| SSE 流式 | `step` / `token` / `quotation` / `done` 事件；SQLite 开启 WAL + `busy_timeout`，支撑高并发写入 |
| 可复现评测 | 20 份仿真规格书 + 9 份拒绝样本、36 题黄金集、RAG 消融、Pass@5、并发压测全部落盘 `eval/results/` |

---

## 2. 评测结果（本机真实运行，非模拟数字）

### 2.1 图片准入校验（坏图必须被拒绝）

`data/specs/` 放 7 份正常扫描图，`data/eval/rejected/` 放 9 份故意的坏样本
（7 份 3.4°~4.6° 倾斜 + 阴影噪点，2 份无文本层的扫描 PDF）：

| 指标 | 结果 |
| --- | --- |
| 坏样本拒绝率 | **100%**（9/9，7 份 `image_error` + 2 份 `scanned_pdf`） |
| 正常图片接受率 | **100%**（7/7，全部通过 ±1° 水平校验并成功 OCR） |
| 接受样本最大检测倾斜角 | **0.00°** |

> 明细见 `eval/results/image_guard_eval.json`；拒绝/接受的逐文件原因都在里面。

### 2.2 四模式 RAG 消融（真实 `BAAI/bge-small-zh-v1.5` + `BAAI/bge-reranker-base`）

语料 73 个切块（20 份规格书），评测 34 条带标准文档的询盘，`top_k=5`：

| 模式 | Recall@1 | Recall@5 | MRR@5 | Page Recall@1 | Page Recall@5 | P50 延迟 | P95 延迟 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25（jieba） | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.38 ms | 0.69 ms |
| FAISS（bge-small-zh） | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10.29 ms | 14.43 ms |
| Hybrid（RRF） | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8.48 ms | 11.04 ms |
| Hybrid + Rerank | 1.0000 | 1.0000 | 1.0000 | 0.9706 | 1.0000 | 2834.83 ms | 3188.19 ms |

**如何解读（诚实结论）**：

- 黄金集询盘里带有完整 SKU（如 `SQ-VLV-316L-DN50`），而 SKU 在目标规格书中逐字出现，
  因此**四种模式在文档级指标上全部饱和**，该数据集无法区分检索质量；
- 收紧到**页面级**（文档 + 页码同时命中）后，Cross-Encoder 重排把 Page Recall@1 从 1.0 拉到 0.9706
  —— 它可能把同一文档里相邻页的切块排到第一；
- 代价是 P50 延迟从 ~10 ms 涨到 ~2.8 s（CPU、20 候选 × 512 token），在当前 20 份规格书的
  小语料上**不划算**。这类重排只有在语料规模大、且需要细粒度段落定位时才值得上；
- 结论已写入 `eval/results/rag_ablation.json`，`--offline-fast` 可零下载复跑同一流程。

### 2.3 Agent 36 题黄金评测集（Mock LLM，确定性可复现）

| 指标 | 结果 |
| --- | --- |
| 工具轨迹准确率（36 题） | **100%**（36/36） |
| 零误差计算准确率（30 题报价） | **100%**（30/30） |
| 澄清 / 越库拒绝护栏准确率（6 题） | **100%**（6/6） |
| 平均 Faithfulness（引用 + 计算工具 + 数值可复算） | **1.00** |
| Pass@5 稳定性（10 个核心询盘 × 5 次） | **100%**，同一询盘 5 次报价完全一致 |

> 本轮修复了一个真实缺陷：询盘未命中任何 SKU / 产品关键词时，Mock Agent 会把 RAG 首条结果
> 直接当成本次报价产品（Q36「工业量子冷却反应堆核心部件」被误报为气动执行器）。
> 现在只有检索片段与询盘共享 `DN50`、`SUS316L` 这类具体工程参数时才允许引用，否则强制澄清。
> 明细见 `eval/results/agent_eval.json` 与 `eval/results/stability_eval.json`。

### 2.4 SSE 并发与限流韧性

| 并发 | 成功率 | 吞吐 (req/s) | TTFT P50 | TTFT P95 | E2E P95 |
| --- | --- | --- | --- | --- | --- |
| 5 | 100% | 69.90 | 57.55 ms | 68.25 ms | 68.28 ms |
| 10 | 100% | 106.50 | 92.38 ms | 93.03 ms | 93.06 ms |
| 20 | 100% | 110.97 | 176.83 ms | 178.74 ms | 178.76 ms |

429 韧性：瞬时 429 在第 3 次尝试恢复；持续 429 触发熔断，接口返回 `manual_review` 而非 5xx。
明细见 `eval/results/sse_benchmark.json`。

### 2.5 工程门禁

| 检查 | 结果 |
| --- | --- |
| `pytest`（解析 / 图片准入 / 检索 / 计算器 / 数据库 / SSE / Agent / 护栏 / 安全） | **25 passed**，总覆盖率 **89%** |
| `pytest`（外部组件 `opencv-preprocessor`） | **5 passed**（接受正常图、拒绝倾斜/残缺/过小） |
| `ruff check app tests eval scripts ui` + 组件 | **All checks passed** |
| `bandit -r app -ll` | 1 条 `B104`（监听 `0.0.0.0`，服务端预期行为），无高危 |
| `docker compose config` | 校验通过（3 个服务：mysql / api / ui） |
| 端到端 API 冒烟（真实索引 + Mock LLM） | `/health`、`/api/v1/quote`、`/quote/stream`、`/retrieve`、`/products` 全部通过 |

> 说明：本机 Docker daemon 未启动，因此只做了 Compose 配置校验，未执行镜像构建；
> 首次在有 Docker 的机器上运行 `docker compose up -d --build` 即可。

---

## 3. 架构

```
  data/specs/*.md / *.txt ──→ UTF-8 读取 ─────────────────────────┐
  data/specs/*.pdf        ──→ pdfplumber（无文本层 → 422 拒绝）──┼─→ chunk_markdown_document
  data/specs/*.png / *.jpg ─→ opencv-preprocessor（外部独立包）──┘        ↓ 表头继承 / 元数据
                               ├─ 残缺 / 倾斜 > 1° / 无文字 → 422 image_error
                               └─ 正常 → 去噪 + OCR → Markdown
                                                                        ↓
                                                     ┌──────────────────┴──────────────────┐
                                                     │ FAISS (bge-small-zh)                │
                                                     │ BM25  (jieba + rank_bm25)           │
                                                     └──────────────────┬──────────────────┘
                                                                        ↓
  POST /api/v1/quote[/stream]                                           │
        │                                                               ▼
        ▼                                                   HybridRetriever
  QuoteAgent ── tool: search_spec_docs ───────────────────→（BM25 + FAISS + RRF + rerank）
        │
        ├── tool: query_sku_info ─────→ MySQL / SQLite（products + tier_discounts）
        ├── tool: calculate_quotation → Decimal 确定性计算（折扣 / 运费 / MOQ / 库存）
        ├── tool: ask_clarification ──→ 缺数量 / 贸易术语 / 目的港 / 型号不明
        │
        ▼
  QuotationPayload 校验 ──→ 与 SKU 主数据重算比对 ──(不一致)──→ manual_review
        │
        ▼
  SSE: step … token … quotation … done        + quote_records 审计落库
```

---

## 4. 目录结构

```
Spec2Quote/
├─ app/
│  ├─ parser/            # 文本/PDF 解析、图片网关（懒加载外部组件）、跨页表格切块
│  ├─ retrieval/         # BGE embedder、FAISS、BM25、RRF 混合检索、Cross-Encoder 重排
│  ├─ agent/             # Function Calling Agent、工具、Decimal 计算器、LLM 客户端/熔断
│  ├─ api/               # FastAPI 路由（SSE / 检索 / 上传解析 / 主数据）
│  ├─ db/                # SQLAlchemy 模型、会话（WAL）、仓储、MySQL init.sql
│  ├─ config.py          # pydantic-settings 配置
│  └─ main.py            # 应用入口与 lifespan（建库 + 建索引）
├─ data/
│  ├─ specs/             # 20 份可用规格书（6 MD / 7 文本 PDF / 7 正常 PNG）
│  ├─ eval/              # 36 题黄金集；rejected/ 存 9 份坏样本；quarantine/ 存无关文件
│  ├─ models/            # 本地 BGE 权重（gitignored）
│  └─ index/             # FAISS 索引 + 切块元数据（gitignored）
├─ eval/                 # 评测脚本与结果（run_image_guard_eval / run_rag_ablation /
│                        #   run_agent_eval / load_test_sse / locustfile）
├─ scripts/              # 数据生成、索引构建、模型下载
├─ tests/                # pytest 套件
├─ ui/streamlit_app.py   # Streamlit 演示界面（SSE 流式）
├─ Dockerfile / docker-compose.yml / .github/workflows/ci.yml
└─ pyproject.toml

../opencv-preprocessor/      # 外部独立组件（不在本仓库内，与本仓库同级）
├─ opencv_preprocessor/  # 校验 + 纠偏 + 去噪 + RapidOCR + 表格重建
│  ├─ api.py             # process_image / repair_image（唯一对外入口）
│  ├─ preprocess.py      # OpenCV 预处理与倾斜角检测
│  ├─ ocr.py             # RapidOCR 封装与 Markdown 表格还原
│  └─ cli.py             # 单图校验 / 离线纠偏命令
├─ tests/                # 组件自身的测试
└─ pyproject.toml        # 依赖 OpenCV / RapidOCR / Pillow
```

### OpenCV 组件已分离

主程序的 `pyproject.toml` **不再包含** `opencv-python-headless`、`rapidocr-onnxruntime`；
图片处理全部走 `../opencv-preprocessor`（独立包，按需导入）。
只跑文本型文档（MD/TXT/文本 PDF）时**完全不需要安装它**；需要读图片时再装：

```powershell
pip install -e ../opencv-preprocessor
```

---

## 5. 快速开始

### 5.1 环境

- Python **3.12**
- 可选：Docker Desktop（运行 MySQL / 容器化部署）

```powershell
# 方式 A：uv（推荐，仓库内含 uv.lock）
uv sync --extra dev

# 方式 B：pip
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

> **Windows 提示**：若 `uv sync` 因跨盘符 `.venv` 出现 `_ssl`/DLL 加载错误，
> 请把虚拟环境建在系统盘同一盘符下，或用 `pip install -e ".[dev]"` 安装。

### 5.2 模型与数据

```powershell
# 下载 BGE 权重到 data/models（支持断点续传，可反复执行）
python scripts/download_models.py

# 生成 20 份可用规格书 + 9 份坏样本（data/eval/rejected）+ 36 题黄金集
python scripts/generate_dataset.py

# 构建 FAISS + BM25 索引（也可由 API 启动时自动构建）
python scripts/build_index.py
```

完全离线时可跳过模型下载，改用确定性降级后端：

```powershell
$env:EMBEDDING_BACKEND="hash"; $env:RERANKER_BACKEND="lexical"
```

> 数据规则：`data/specs/` 只放**可用文档**；任何倾斜/残缺图片都会让 `parse_directory`
> 抛错、`/api/v1/ingest` 返回 422。坏样本放 `data/eval/rejected/`，不要混进语料目录。

### 5.3 启动服务

```powershell
# API（默认 SQLite；首次启动自动建表、写入 20 个 SKU 与示例报价单）
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 演示 UI
streamlit run ui/streamlit_app.py
```

- Swagger：<http://127.0.0.1:8000/docs>
- 健康检查：`GET /health`

> 若服务端配置了 `API_TOKEN`，在 Streamlit 侧边栏填入同一 Token 即可；API 调用需带
> `Authorization: Bearer <token>`。

### 5.4 Docker Compose（MySQL + API + UI）

```powershell
docker compose up -d --build
# API  → http://127.0.0.1:8000
# UI   → http://127.0.0.1:8501
```

Compose 会用 `app/db/init.sql` 初始化 MySQL，并把 `DATABASE_URL` 指向 `mysql` 服务；
`data/` 目录以卷挂载，索引与模型复用宿主机文件。

> 镜像默认**不含 OpenCV**：容器里只支持 MD/TXT/文本 PDF。需要图片解析时，请在构建阶段
> 安装 `opencv-preprocessor`（见 Dockerfile 注释），否则图片会返回 `image_error`。

---

## 6. API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 数据库类型、索引切块数、检索模式、LLM 模式（唯一免鉴权端点） |
| POST | `/api/v1/quote` | 非流式报价，返回 `AgentResponse`（含 `tool_trace`、`steps`、`citations`） |
| POST | `/api/v1/quote/stream` | SSE 流式报价，事件：`step` / `token` / `quotation` / `done` |
| POST | `/api/v1/retrieve` | 指定 `mode` 的检索调试接口（4 种消融模式） |
| POST | `/api/v1/docs/parse-preview` | 上传正常图片/文本 PDF/MD/TXT，返回预览图与切块；坏图返回 422 `image_error` |
| POST | `/api/v1/ingest` | 重新解析 `SPEC_DIR` 并重建 FAISS + BM25 索引 |
| GET | `/api/v1/products` | SKU 主数据 + 阶梯折扣规则 |
| GET | `/api/v1/quotes` | 历史报价单审计记录 |

> 配置 `API_TOKEN` 后，除 `/health` 外所有 `/api/v1/*` 端点都要求
> `Authorization: Bearer <token>`（未配置则保持开发模式直通）。

请求示例：

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/quote/stream \
  -H "Content-Type: application/json" \
  -d '{"inquiry":"采购 60 台 SQ-VLV-316L-DN50 法兰气动球阀，FOB Shanghai"}'
```

返回的报价单核心字段：`sku`、`quantity`、`trade_term`、`unit_price`、`discount_rate`、
`freight_factor`、`total_price`、`moq_met`、`warnings`、`citations`。

---

## 7. 关键配置

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./data/spec2quote.db` | 生产可换 `mysql+pymysql://...` |
| `RETRIEVAL_MODE` | `hybrid_rerank` | `bm25` / `faiss` / `hybrid` / `hybrid_rerank` |
| `EMBEDDING_BACKEND` | `bge` | `bge` 或 `hash`（离线确定性） |
| `RERANKER_BACKEND` | `bge` | `bge` 或 `lexical`（离线确定性） |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 模型下载/加载镜像 |
| `API_TOKEN` | 空（关闭） | 配置后 `/api/v1/*` 需 `Authorization: Bearer` |
| `IMAGE_MAX_SKEW_DEG` | `1.0` | 图片倾斜超过该角度即拒绝（需 opencv-preprocessor） |
| `LLM_MODE` | `mock` | `mock` 为确定性规则模拟；`openai` 走 OpenAI 兼容接口 |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | DeepSeek 默认 | `LLM_MODE=openai` 时生效 |
| `CIRCUIT_BREAKER_THRESHOLD` | `5` | 连续失败多少次熔断 |
| `CIRCUIT_BREAKER_RESET_SECONDS` | `30` | 熔断恢复窗口 |

完整清单见 `.env.example`。

---

## 8. 复现评测

```powershell
# 单元/集成测试
pytest -q

# 图片准入校验（7 份正常图必须通过，9 份坏样本必须拒绝）
python eval/run_image_guard_eval.py

# 四模式 RAG 消融（真实 BGE；--use-index 复用已落盘索引，--offline-fast 零下载跑通）
python eval/run_rag_ablation.py
python eval/run_rag_ablation.py --use-index
python eval/run_rag_ablation.py --offline-fast

# 36 题 Agent 轨迹 + 精确计算 + Pass@5 稳定性
python eval/run_agent_eval.py

# SSE 并发压测 5 / 10 / 20 + 429 熔断恢复
python eval/load_test_sse.py

# Locust 压测（可选）
locust -f eval/locustfile.py --host http://127.0.0.1:8000
```

---

## 9. 设计取舍

- **LLM 不参与算术**：单价、折扣、运费、总价全部由 `calculate_quotation` 用 `Decimal` 计算，
  LLM 只负责选工具与组织语言。Pydantic 在出口处重算一遍，不一致即判失败。
- **拒绝"看起来相关"的检索结果**：询盘未命中 SKU/产品关键词时，只有检索片段与询盘共享
  `DN50`、`SUS316L`、`PN40` 一类具体工程参数才允许引用，否则强制澄清或拒绝，
  避免把无关规格书当成报价依据。
- **默认 Mock LLM**：CI 与评测不依赖外部 API，结果确定可复现；接真实模型只需 `LLM_MODE=openai`。
- **SQLite 也要能扛并发**：SSE 并发压测暴露写锁竞争后，启用 WAL、`busy_timeout=30000`
  并缩短事务持锁窗口。
- **索引可持久化**：`data/index` 保存 FAISS 与切块元数据，冷启动直接加载；文档变更后
  调 `/api/v1/ingest` 重建。
- **坏图不修复，直接拒绝**：倾斜/残缺的扫描件不会进入 RAG。宁可让调用方重新扫描，
  也不把 OCR 猜出来的错误参数喂给报价链路。需要修复时用组件提供的
  `python -m opencv_preprocessor.cli skewed.png --repair-out fixed.png` 离线处理。
- **OpenCV 与主程序解耦**：主程序只依赖 Pillow/pdfplumber/检索栈；图片能力在
  `../opencv-preprocessor` 中按需加载。文本型部署可以不装 OpenCV。

---

## 10. 已知限制

- 默认 SQLite 适合单机演示；多实例部署请使用 Compose 中的 MySQL。
- `bge-reranker-base` 约 1.06 GB，首次需联网下载；离线环境请使用 `--offline-fast` 组合。
- Mock LLM 仅覆盖内置 20 个 SKU 的意图；开放域询盘需接入真实 LLM。
- **扫描版 PDF 不支持**：无文本层即返回 `scanned_pdf`，请先 OCR 成图片或文本。
- **图片能力依赖外部组件**：未安装 `opencv-preprocessor` 时，图片输入返回
  `image_error`；Docker 镜像默认不含 OpenCV，容器内需要图片解析时请自行构建含组件的镜像。
- 图片准入阈值为 ±1°，真实低质量扫描（折痕、阴影、透视变形）可能被误拒。

---

## 11. 安全审计

审计范围：`app/`、`eval/`、`scripts/`、Docker/Compose、CI。工具：人工逐模块审阅 +
`bandit -r app -ll` + `pip-audit`（对已安装环境与 `uv.lock` 导出清单各跑一次）。

### 11.1 已修复

| # | 问题 | 类型 | 位置 | 处理 |
| --- | --- | --- | --- | --- |
| 1 | 上传文件名路径穿越：`..\..\x.png` 或 `C:\Windows\Temp\x.png` 会被直接拼到临时目录，写出目录之外，可覆盖 `data/specs/*.md` 污染知识库 | CWE-22 任意文件写入 | `api/routes.py` | `sanitize_upload_filename()` 只取 basename + 扩展名白名单 |
| 2 | 报价数值可被 LLM 伪造：Pydantic 只校验"算式自洽"，1 USD/台 也能过 | 业务逻辑 / 价格篡改 | `agent/quote_agent.py` | `verify_quote_provenance()` 用 SKU 主数据**重算**，与报价、工具输出、引用来源三方比对，不一致转人工复核 |
| 3 | 工具调用参数非法 JSON 直接 500 | 健壮性 | `agent/quote_agent.py` | 解析失败回传错误给模型自我修正 |
| 4 | 上传无大小限制、图片解压炸弹、PDF 页数无上限 | CWE-400 资源耗尽 | `api/routes.py`、`parser/` | 20 MB 上传上限、100 页 PDF 上限；像素上限随图片处理移到组件（40 MP） |
| 5 | `PIL.Image.open` 按文件内容分派解析器：把 XBM/TIFF 改名成 `.png` 就能进 Pillow 的漏洞路径（如 XBM 头正则 ReDoS） | CWE-409 / 解析器混淆 | `opencv-preprocessor/preprocess.py` | 自写 PNG/JPEG 固定头部解析，只认这两种格式，不把不可信字节交给 PIL |
| 6 | 所有接口无鉴权，`/ingest` 可被任意触发重建索引 | 访问控制缺失 | `api/routes.py` | 可选 `API_TOKEN`：配置后 `/api/v1/*` 需 Bearer，`/health` 保持开放 |
| 7 | `/api/v1/quotes?limit=` 无上限 | CWE-400 | `api/routes.py` | `Query(20, ge=1, le=200)` |
| 8 | 损坏 PDF/图片导致 500 与内部异常信息外泄 | 信息泄露 | `api/routes.py` | 解析边界统一 422，返回通用提示 |
| 9 | CI 未声明权限 | 供应链 / 最小权限 | `.github/workflows/ci.yml` | `permissions: contents: read` |
| 10 | `cryptography<46.0` 锁死安全补丁版本 | 依赖 | `pyproject.toml` | 放宽为 `>=46.0.5,<47`，`uv.lock` 升至 46.0.7 |
| 11 | SSE `error` 事件直接回传 `str(exc)`，可能泄露 SQL 片段/路径 | 信息泄露 | `agent/quote_agent.py` | 服务端 `logger.exception` 记录，客户端只收通用错误 + 异常类型 |
| 12 | 缺少安全响应头 | 加固 | `main.py` | 纯 ASGI 中间件注入 `nosniff` / `DENY` / `no-referrer`（不缓冲 SSE） |
| 13 | 同步 OCR/解析阻塞事件循环，一次上传可让 `/health` 卡住数秒至数分钟 | CWE-400 可用性 | `api/routes.py` | `asyncio.to_thread` 卸载 `parse_document`、`parse_directory`、索引构建 |

### 11.2 审计确认不存在

- **SQL 注入**：全部走 SQLAlchemy 参数化查询；`ilike(f"%{q}%")` 只影响匹配范围，不拼接 SQL。
- **命令注入 / 代码执行**：无 `subprocess`、`os.system`、`eval`、`exec`、`pickle`。
- **反序列化**：模型权重为 `safetensors`（非 pickle）；未开启 `trust_remote_code`。
- **SSRF**：没有任何由请求参数控制的出站 URL。
- **SSE 注入**：事件数据统一 `json.dumps`，换行被转义，无法伪造额外事件。
- **硬编码密钥**：仓库内只有占位符；`.env` 被 gitignore。
- **时序攻击**：Token 比较使用 `secrets.compare_digest`。

### 11.3 依赖面收敛（OpenCV 分离）

主程序 `pyproject.toml` 已移除 `opencv-python-headless`、`rapidocr-onnxruntime`，
`uv.lock` 同步清理（`rapidocr` / `pyclipper` / `shapely` / `six` 已从锁文件消失）。
OpenCV 与 ONNX Runtime 只存在于 `../opencv-preprocessor` 的依赖里，
攻击面从"每次启动都加载"变成"只有收到图片时才按需导入"。

### 11.4 残余风险（未在代码中修改，属部署侧责任）

- **容器以 root 运行**：建议生产 Dockerfile 增加非 root 用户（本次未改，避免在无 Docker
  daemon 的环境里改坏卷挂载权限）。
- **Compose 口令**：已改为从环境变量读取（`${MYSQL_PASSWORD:-...}`，默认为本地开发值），
  且 3306 只绑定 `127.0.0.1`，不再暴露到局域网；生产仍建议改用 secrets 管理。
- **无限流**：接入真实 LLM 后，报价接口可被刷成成本放大攻击，建议在网关层限流。
- **依赖 CVE**（`pip-audit` 结果）：`pillow` 完整修复需 13.0.0、`transformers` 部分修复需 5.x、
  `cryptography` 部分修复需 48+/50。当前版本命中的路径为字体/PSD/TIFF/WMF 等格式，
  本服务只解码 PNG/JPEG 且不加载远程模型，实际不可达；升级到 13/5.x 需同步验证
  `pypdfium2` 与 `sentence-transformers` 兼容性，故未强行跨大版本。
- **模型权重无校验和**：`scripts/download_models.py` 仅依赖 HTTPS，建议生产加 sha256 校验。
- **无结构化审计日志**：报价落库有记录，但缺少登录/鉴权失败等安全事件日志。

### 11.5 复现

```powershell
bandit -r app -ll
pip-audit            # 审计当前环境
uv export --format requirements-txt --no-hashes -o req.txt; pip-audit -r req.txt
```
