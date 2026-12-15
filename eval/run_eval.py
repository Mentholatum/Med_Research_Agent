"""消融对比评测脚本：对比 Naive RAG vs Hybrid RAG vs LangGraph Agentic RAG。"""

import argparse
import json
from pathlib import Path
import time

from openai import OpenAI
from pydantic import BaseModel, Field

from src.config import ProjectConfig, load_config
from src.graph_agent import ResearchAgentRunner
from src.rag import LiteratureIndex


class JudgeScore(BaseModel):
    accurate: bool = Field(..., description="模型回答是否准确覆盖了参考答案的核心事实且无明显幻觉")
    reason: str = Field(..., description="简短评分理由")


def judge_answer(
    client: OpenAI, model: str, query: str, reference: str, prediction: str
) -> bool:
    """使用 LLM-as-Judge 判断回答准确性（带明确参考答案锚定，减少偏差）。"""
    sys_prompt = (
        "你是客观的评测裁判。请对比[参考答案]和[模型回答]，判断模型回答是否准确涵盖了核心事实且没有编造错误数据。\n"
        '严格返回 JSON：{"accurate": true/false, "reason": "..."}'
    )
    user_prompt = f"问题：{query}\n参考答案：{reference}\n模型回答：{prediction}"
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        return JudgeScore.model_validate_json(raw).accurate
    except Exception:
        return False


def evaluate_mode(
    runner: ResearchAgentRunner,
    judge_client: OpenAI,
    cfg: ProjectConfig,
    dataset: list[dict],
    mode: str,
) -> dict:
    total = len(dataset)
    hit_count = 0
    full_recall_count = 0
    citation_valid_count = 0
    accurate_count = 0
    total_latency = 0.0
    total_tokens = 0

    for idx, item in enumerate(dataset, start=1):
        res = runner.run(item["query"], mode=mode)  # type: ignore[arg-type]
        expected = set(item["expected_doc_ids"])
        retrieved = set(res.retrieved_doc_ids)

        if expected & retrieved:
            hit_count += 1
        if expected.issubset(retrieved):
            full_recall_count += 1
        if res.citations:
            citation_valid_count += 1

        is_acc = judge_answer(
            judge_client, cfg.fast_model, item["query"], item["reference_answer"], res.answer
        )
        if is_acc:
            accurate_count += 1

        total_latency += res.latency_sec
        total_tokens += res.prompt_tokens + res.completion_tokens
        print(
            f"[{mode}] ({idx}/{total}) {item['id']} | recall_full={expected.issubset(retrieved)} "
            f"| acc={is_acc} | latency={res.latency_sec}s"
        )

    return {
        "mode": mode,
        "hit_rate": round(hit_count / total * 100, 1),
        "full_recall": round(full_recall_count / total * 100, 1),
        "citation_rate": round(citation_valid_count / total * 100, 1),
        "accuracy": round(accurate_count / total * 100, 1),
        "avg_latency_sec": round(total_latency / total, 2),
        "avg_tokens": round(total_tokens / total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Naive / Hybrid / Agentic RAG 消融评测")
    parser.add_argument("--limit", type=int, default=15, help="评测样本数量（默认全部 15 条）")
    args = parser.parse_args()

    cfg = load_config()
    index = LiteratureIndex.from_json(cfg.data_path)
    runner = ResearchAgentRunner(cfg, index)
    judge_client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    lines = Path("eval/dataset.jsonl").read_text(encoding="utf-8").strip().splitlines()
    dataset = [json.loads(line) for line in lines[: args.limit]]

    summaries = []
    for mode in ("naive", "hybrid", "agentic"):
        print(f"\n>>> 开始评测模式：{mode}（共 {len(dataset)} 条）")
        summaries.append(evaluate_mode(runner, judge_client, cfg, dataset, mode))
        time.sleep(0.5)

    md_lines = [
        "# 消融评测对比报告",
        "",
        f"评测样本数：{len(dataset)} 条 | 模型：`{cfg.model}` | Top-K：`{cfg.top_k}`",
        "",
        "| 方案 | 命中率 (Hit Rate) | 多篇全召回率 (Full Recall) | 有效引用率 | LLM-as-Judge 准确率 | 平均延迟 (s) | 平均总 Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| {s['mode']} | {s['hit_rate']}% | {s['full_recall']}% | "
            f"{s['citation_rate']}% | {s['accuracy']}% | {s['avg_latency_sec']} | {s['avg_tokens']} |"
        )

    out_path = Path("eval/results_summary.md")
    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n评测完成！对比报告已保存至 {out_path}")


if __name__ == "__main__":
    main()
