# MedResearch Agentic RAG

面向科研与医学文献场景的 **Agentic RAG** 检索与证据综合系统。基于 **LangGraph** 编排自适应检索与证据评估闭环，结合 **BM25 + 向量混合检索（RRF）**、**MCP（Model Context Protocol）** 实时文献工具、**FastAPI + SSE** 流式服务，以及完整的消融对比评测框架。

---

## 核心特性

- **多路混合检索与重排**：按论文结构（摘要与章节）切片保留 `doc_id` / `chunk_id` 元数据；融合词法检索（BM25）与稠密向量检索，通过 **RRF（Reciprocal Rank Fusion）** 解决医学缩写与跨语言术语匹配问题。
- **LangGraph 自适应状态机**：构建 `query_rewrite → retrieve → grade_evidence → synthesize` 条件循环；当证据评分不足时自动改写关键词发起二次补充检索（受 `MAX_RETRIEVE_ITERS` 约束）。
- **引用溯源与幻觉拦截**：结合 **Pydantic** 结构化输出与代码层 `chunk_id` 硬校验，过滤未出现在当前检索上下文中的无效引用，保证结论可回溯至原文片段。
- **MCP 工具解耦**：基于官方 `mcp` SDK（stdio）封装 `search_arxiv` 与 `search_pubmed` 实时检索服务端，支持与标准 MCP 客户端复用。
- **流式服务与消融评测**：提供 **FastAPI + SSE** 流式接口与单页交互前端，并内置 `Naive vs Hybrid vs Agentic` 三组对比评测脚本与 JSONL 链路追踪。

---

## 系统架构

```mermaid
flowchart TD
    Q[用户科研提问] --> RW[query_rewrite: 学术关键词改写]
    RW --> RT[retrieve: BM25 + 向量 RRF 混合检索]
    RT --> GR[grade_evidence: 证据充分性评分]
    GR -->|证据不足 & iter < max_iters| RW
    GR -->|证据充分 或 达到上限| SY[synthesize: Pydantic 结构化引用生成]
    SY --> VF[chunk_id 真实性校验过滤幻觉引用]
    VF --> OUT[FastAPI SSE 流式输出 + JSONL 轨迹日志]
```

## 目录结构

```text
project2_med_research_agent/
├── data/
│   └── sample_papers.json   # 示例医学影像与 Agent 科研文献库
├── eval/
│   ├── dataset.jsonl        # 15 条含缩写、跨语言与多篇对比的评测集
│   └── run_eval.py          # Naive / Hybrid / Agentic 消融对比评测脚本
├── src/
│   ├── config.py            # 配置与环境变量加载
│   ├── rag.py               # 文献切片、BM25 + 向量混合检索与 RRF 重排
│   ├── graph_agent.py       # LangGraph Agentic RAG 状态机与基线统一入口
│   ├── mcp_server.py        # MCP 服务端（arXiv / PubMed 检索）
│   ├── mcp_client.py        # MCP 客户端调用示例
│   └── server.py            # FastAPI + SSE 流式后端
├── static/
│   └── index.html           # 轻量级单页交互前端
├── tests/
│   └── test_rag.py          # 切片与混合检索单元测试
├── .gitignore
├── env.example
├── requirements.txt
└── README.md
```

---

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/<your-username>/project2_med_research_agent.git
cd project2_med_research_agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp env.example .env
```

编辑 `.env` 文件填入兼容 OpenAI 接口的模型配置：

```ini
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

### 3. 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

### 4. 启动 Web 服务（FastAPI + SSE）

```bash
uvicorn src.server:app --host 0.0.0.0 --port 8000
```

启动后访问 `http://localhost:8000`，可在页面中切换 `Naive RAG`、`Hybrid RAG` 与 `Agentic RAG` 模式并实时查看节点执行轨迹与原文引用。

### 5. 测试 MCP 文献工具（可选）

```bash
python3 -m src.mcp_client
```

### 6. 运行消融评测

```bash
# 快速试跑前 5 条样本
python3 -m eval.run_eval --limit 5

# 全量运行 15 条样本并生成 eval/results_summary.md
python3 -m eval.run_eval
```

---

## 消融评测结果

在 15 条科研问答评测集（`deepseek-chat`, `Top-K=4`）上的实测对比如下：

| 方案 | 命中率 (Hit Rate) | 多篇全召回率 (Full Recall) | 有效引用率 | LLM-as-Judge 准确率 | 平均延迟 (s) | 平均总 Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive RAG | 86.7% | 66.7% | 86.7% | 66.7% | 1.28 | 829 |
| Hybrid RAG (BM25 + RRF) | 93.3% | 80.0% | 93.3% | 80.0% | 1.30 | 854 |
| Agentic RAG (LangGraph) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 3.56 | 2160 |

**结果分析**：
- 引入 **BM25 + RRF** 后，医学缩写与专有名词召回明显改善，多篇全召回率与准确率均提升 **+13.3%**，且延迟几乎不变（1.28s → 1.30s）。
- 引入 **LangGraph 查询改写与证据评估回退循环** 后，跨语言检索与多篇对比任务全部命中，准确率进一步提升至 **100.0%**，代价是平均延迟增加至 3.56s、Token 消耗约 2.5 倍；线上可通过 Query Routing（简单问题走 Hybrid、复杂问题走 Agentic）平衡效果与成本。
