"""基于 LangGraph 的科研文献 Agentic RAG 编排，以及 Naive / Hybrid 基线对比接口。"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field

from src.config import ProjectConfig
from src.rag import DocumentChunk, LiteratureIndex


# ============================================================================
# 结构化输出 Schema（Pydantic 约束）
# ============================================================================


class RewriteOutput(BaseModel):
    search_query: str = Field(..., description="优化后的英文或中英混合学术检索关键词")


class EvidenceGradeOutput(BaseModel):
    sufficient: bool = Field(..., description="当前检索到的文献片段是否足以准确回答用户问题")
    reason: str = Field(..., description="判断理由")
    next_query: str = Field(default="", description="若证据不足，建议补充检索的英文关键词")


class CitationItem(BaseModel):
    chunk_id: str = Field(..., description="引用的文献切片 ID，必须严格来自上下文中提供的 chunk_id")
    doc_id: str = Field(..., description="对应的论文 doc_id")
    quote: str = Field(..., description="支撑该结论的原文关键句或短语")


class SynthesizedResponse(BaseModel):
    answer: str = Field(..., description="基于检索证据生成的中文回答，关键结论后用 [doc_id] 标注来源")
    citations: list[CitationItem] = Field(default_factory=list, description="可追溯的引用列表")


# ============================================================================
# LangGraph 全局状态定义
# ============================================================================


class AgentState(TypedDict):
    query: str
    search_query: str
    iteration: int
    retrieved_chunks: list[dict[str, Any]]
    grade_sufficient: bool
    grade_reason: str
    answer: str
    citations: list[dict[str, str]]
    prompt_tokens: int
    completion_tokens: int
    node_trace: list[dict[str, Any]]


@dataclass
class PipelineResult:
    mode: str
    query: str
    answer: str
    citations: list[dict[str, str]]
    retrieved_doc_ids: list[str]
    retrieved_chunk_ids: list[str]
    iterations: int
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    node_trace: list[dict[str, Any]] = field(default_factory=list)


class ResearchAgentRunner:
    """统一封装 Naive RAG、Hybrid RAG 与 LangGraph Agentic RAG，便于公平消融对比。"""

    def __init__(self, config: ProjectConfig, index: LiteratureIndex) -> None:
        self.config = config
        self.index = index
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        self.graph = self._build_graph()

    def _call_json_llm(
        self, model: str, system_prompt: str, user_prompt: str
    ) -> tuple[str, int, int]:
        resp = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.config.temperature,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        p_tok = resp.usage.prompt_tokens if resp.usage else 0
        c_tok = resp.usage.completion_tokens if resp.usage else 0
        return content, p_tok, c_tok

    def _format_context(self, chunks: list[dict[str, Any]]) -> str:
        blocks = []
        for c in chunks:
            blocks.append(
                f"[chunk_id: {c['chunk_id']} | doc_id: {c['doc_id']} | {c['venue']} ({c['year']})]\n"
                f"{c['text']}"
            )
        return "\n\n".join(blocks)

    def _filter_valid_citations(
        self, raw_citations: list[CitationItem], chunks: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """校验引用的 chunk_id 是否真实存在于检索结果中，拦截模型编造引用。"""
        valid_ids = {c["chunk_id"]: c["doc_id"] for c in chunks}
        verified: list[dict[str, str]] = []
        for item in raw_citations:
            if item.chunk_id in valid_ids:
                verified.append(
                    {
                        "chunk_id": item.chunk_id,
                        "doc_id": valid_ids[item.chunk_id],
                        "quote": item.quote,
                    }
                )
        return verified

    # ------------------------------------------------------------------------
    # LangGraph 节点定义
    # ------------------------------------------------------------------------

    def _node_query_rewrite(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sys_prompt = (
            "你是学术文献检索专家。请将用户的中文或英文科研问题改写为适合检索英文医学影像/AI论文的精准关键词。\n"
            "注意保留专有名词缩写（如 FSCM, 3D V-Net, RRF, DSC, MRI）。\n"
            '请严格返回 JSON：{"search_query": "..."}'
        )
        user_prompt = f"原始问题：{state['query']}"
        if state["iteration"] > 0 and state.get("search_query"):
            user_prompt += f"\n上一轮检索词：{state['search_query']}\n上一轮不足原因：{state.get('grade_reason', '')}"

        raw, pt, ct = self._call_json_llm(self.config.fast_model, sys_prompt, user_prompt)
        try:
            parsed = RewriteOutput.model_validate_json(raw)
            new_q = parsed.search_query
        except Exception:
            new_q = state["query"]

        trace = list(state["node_trace"])
        trace.append(
            {
                "node": "query_rewrite",
                "latency_sec": round(time.perf_counter() - t0, 3),
                "detail": f"search_query={new_q}",
            }
        )
        return {
            "search_query": new_q,
            "prompt_tokens": state["prompt_tokens"] + pt,
            "completion_tokens": state["completion_tokens"] + ct,
            "node_trace": trace,
        }

    def _node_retrieve(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        hits = self.index.search_hybrid(state["search_query"], top_k=self.config.top_k)

        existing = {c["chunk_id"]: c for c in state["retrieved_chunks"]}
        for chunk, score in hits:
            if chunk.chunk_id not in existing:
                existing[chunk.chunk_id] = {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "year": chunk.year,
                    "venue": chunk.venue,
                    "heading": chunk.heading,
                    "text": chunk.text,
                    "score": round(score, 4),
                }

        merged = list(existing.values())
        new_iter = state["iteration"] + 1
        trace = list(state["node_trace"])
        trace.append(
            {
                "node": "retrieve",
                "latency_sec": round(time.perf_counter() - t0, 3),
                "detail": f"iter={new_iter}, total_chunks={len(merged)}",
            }
        )
        return {"retrieved_chunks": merged, "iteration": new_iter, "node_trace": trace}

    def _node_grade_evidence(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sys_prompt = (
            "你是严谨的科研证据评审员。判断当前检索到的文献片段是否足够回答用户问题。\n"
            '请严格返回 JSON：{"sufficient": true/false, "reason": "...", "next_query": "若不足则给出补充检索关键词"}'
        )
        ctx = self._format_context(state["retrieved_chunks"])
        user_prompt = f"用户问题：{state['query']}\n\n已检索证据：\n{ctx}"

        raw, pt, ct = self._call_json_llm(self.config.fast_model, sys_prompt, user_prompt)
        try:
            grade = EvidenceGradeOutput.model_validate_json(raw)
        except Exception:
            grade = EvidenceGradeOutput(sufficient=True, reason="解析降级，直接进入综合回答")

        trace = list(state["node_trace"])
        trace.append(
            {
                "node": "grade_evidence",
                "latency_sec": round(time.perf_counter() - t0, 3),
                "detail": f"sufficient={grade.sufficient} ({grade.reason})",
            }
        )
        updates: dict[str, Any] = {
            "grade_sufficient": grade.sufficient,
            "grade_reason": grade.reason,
            "prompt_tokens": state["prompt_tokens"] + pt,
            "completion_tokens": state["completion_tokens"] + ct,
            "node_trace": trace,
        }
        if not grade.sufficient and grade.next_query:
            updates["search_query"] = grade.next_query
        return updates

    def _route_after_grade(self, state: AgentState) -> str:
        if not state["grade_sufficient"] and state["iteration"] < self.config.max_retrieve_iters:
            return "query_rewrite"
        return "synthesize"

    def _node_synthesize(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sys_prompt = (
            "你是医学与 AI 科研综述助手。请严格依据提供的文献证据回答用户问题，严禁编造未出现的数字或结论。\n"
            "每个关键结论后用 [doc_id] 标注来源。\n"
            '请严格返回 JSON：{"answer": "...", "citations": [{"chunk_id": "...", "doc_id": "...", "quote": "..."}]}'
        )
        ctx = self._format_context(state["retrieved_chunks"])
        user_prompt = f"用户问题：{state['query']}\n\n可用文献证据：\n{ctx}"

        raw, pt, ct = self._call_json_llm(self.config.model, sys_prompt, user_prompt)
        try:
            syn = SynthesizedResponse.model_validate_json(raw)
        except Exception:
            syn = SynthesizedResponse(answer=raw, citations=[])

        verified_citations = self._filter_valid_citations(syn.citations, state["retrieved_chunks"])
        trace = list(state["node_trace"])
        trace.append(
            {
                "node": "synthesize",
                "latency_sec": round(time.perf_counter() - t0, 3),
                "detail": f"citations={len(verified_citations)}",
            }
        )
        return {
            "answer": syn.answer,
            "citations": verified_citations,
            "prompt_tokens": state["prompt_tokens"] + pt,
            "completion_tokens": state["completion_tokens"] + ct,
            "node_trace": trace,
        }

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("query_rewrite", self._node_query_rewrite)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("grade_evidence", self._node_grade_evidence)
        builder.add_node("synthesize", self._node_synthesize)

        builder.add_edge(START, "query_rewrite")
        builder.add_edge("query_rewrite", "retrieve")
        builder.add_edge("retrieve", "grade_evidence")
        builder.add_conditional_edges(
            "grade_evidence",
            self._route_after_grade,
            {"query_rewrite": "query_rewrite", "synthesize": "synthesize"},
        )
        builder.add_edge("synthesize", END)
        return builder.compile()

    # ------------------------------------------------------------------------
    # 统一运行入口：naive / hybrid / agentic
    # ------------------------------------------------------------------------

    def _save_trace(self, result: PipelineResult) -> None:
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d")
        log_file = self.config.log_dir / f"runs_{ts}.jsonl"
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")

    def run(
        self,
        query: str,
        mode: Literal["naive", "hybrid", "agentic"] = "agentic",
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> PipelineResult:
        t0 = time.perf_counter()

        if mode in ("naive", "hybrid"):
            hits = self.index.retrieve(query, mode=mode, top_k=self.config.top_k)
            chunks = [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "year": c.year,
                    "venue": c.venue,
                    "heading": c.heading,
                    "text": c.text,
                    "score": round(score, 4),
                }
                for c, score in hits
            ]
            ctx = self._format_context(chunks)
            sys_prompt = (
                "你是科研文献助手。请严格依据给定文献片段回答问题，并在结论后用 [doc_id] 标注来源。\n"
                '请严格返回 JSON：{"answer": "...", "citations": [{"chunk_id": "...", "doc_id": "...", "quote": "..."}]}'
            )
            raw, pt, ct = self._call_json_llm(
                self.config.model, sys_prompt, f"问题：{query}\n\n文献证据：\n{ctx}"
            )
            try:
                syn = SynthesizedResponse.model_validate_json(raw)
            except Exception:
                syn = SynthesizedResponse(answer=raw, citations=[])

            res = PipelineResult(
                mode=mode,
                query=query,
                answer=syn.answer,
                citations=self._filter_valid_citations(syn.citations, chunks),
                retrieved_doc_ids=list(dict.fromkeys(c["doc_id"] for c in chunks)),
                retrieved_chunk_ids=[c["chunk_id"] for c in chunks],
                iterations=1,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_sec=round(time.perf_counter() - t0, 3),
                node_trace=[{"node": f"{mode}_rag", "latency_sec": round(time.perf_counter() - t0, 3)}],
            )
            self._save_trace(res)
            return res

        # Agentic RAG (LangGraph 流式执行)
        init_state: AgentState = {
            "query": query,
            "search_query": query,
            "iteration": 0,
            "retrieved_chunks": [],
            "grade_sufficient": False,
            "grade_reason": "",
            "answer": "",
            "citations": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "node_trace": [],
        }

        final_state: dict[str, Any] = dict(init_state)
        for event in self.graph.stream(init_state, stream_mode="updates"):
            for node_name, node_output in event.items():
                final_state.update(node_output)
                if on_event:
                    on_event({"type": "node_update", "node": node_name, "trace": final_state.get("node_trace", [])[-1:]})

        chunks = final_state.get("retrieved_chunks", [])
        res = PipelineResult(
            mode="agentic",
            query=query,
            answer=final_state.get("answer", ""),
            citations=final_state.get("citations", []),
            retrieved_doc_ids=list(dict.fromkeys(c["doc_id"] for c in chunks)),
            retrieved_chunk_ids=[c["chunk_id"] for c in chunks],
            iterations=final_state.get("iteration", 1),
            prompt_tokens=final_state.get("prompt_tokens", 0),
            completion_tokens=final_state.get("completion_tokens", 0),
            latency_sec=round(time.perf_counter() - t0, 3),
            node_trace=final_state.get("node_trace", []),
        )
        self._save_trace(res)
        return res
