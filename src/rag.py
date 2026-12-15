"""文献切片、BM25 + 向量混合检索（RRF 融合）与轻量重排模块。"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass
class DocumentChunk:
    """带元数据的文献切片，用于精确引用溯源。"""

    chunk_id: str
    doc_id: str
    title: str
    year: int
    venue: str
    heading: str
    text: str


def tokenize_text(text: str) -> list[str]:
    """中英文混合分词：英文/数字按词切分，中文按双字切片 + 单字，兼顾缩写精确匹配与中文召回。"""
    lowered = text.lower()
    en_tokens = re.findall(r"[a-z0-9][a-z0-9\-_\.]*", lowered)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


class LocalDenseEmbedder:
    """确定性本地稠密向量编码器（基于字符/词 N-gram 哈希投影，无需下载外部权重，开箱即用）。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_text(text)
        # 补充 3-gram 字符特征以提升形态相近词匹配
        compact = re.sub(r"\s+", " ", text.lower())
        char_ngrams = [compact[i : i + 3] for i in range(max(0, len(compact) - 2))]

        for feat in tokens + char_ngrams:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def load_and_chunk_papers(data_path: Path) -> list[DocumentChunk]:
    """按论文结构（摘要 + 各章节）切分文献，保留 doc_id 与章节名便于引用溯源。"""
    papers = json.loads(data_path.read_text(encoding="utf-8"))
    chunks: list[DocumentChunk] = []

    for paper in papers:
        doc_id = paper["doc_id"]
        title = paper["title"]
        year = int(paper["year"])
        venue = paper["venue"]

        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}#Abstract",
                doc_id=doc_id,
                title=title,
                year=year,
                venue=venue,
                heading="Abstract",
                text=f"{title}. {paper['abstract']}",
            )
        )
        for idx, sec in enumerate(paper.get("sections", []), start=1):
            heading = sec["heading"]
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#Sec{idx}-{heading}",
                    doc_id=doc_id,
                    title=title,
                    year=year,
                    venue=venue,
                    heading=heading,
                    text=f"{title} ({heading}): {sec['content']}",
                )
            )
    return chunks


class LiteratureIndex:
    """支持朴素向量检索、BM25 词法检索与 RRF 混合重排的文献索引。"""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.embedder = LocalDenseEmbedder(dim=512)

        tokenized_corpus = [tokenize_text(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.embeddings = np.vstack([self.embedder.encode(c.text) for c in chunks])

    @classmethod
    def from_json(cls, data_path: Path) -> "LiteratureIndex":
        return cls(load_and_chunk_papers(data_path))

    def search_vector(self, query: str, top_k: int = 4) -> list[tuple[DocumentChunk, float]]:
        """朴素 RAG：仅使用稠密向量余弦相似度。"""
        q_vec = self.embedder.encode(query)
        scores = self.embeddings @ q_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top_indices]

    def search_bm25(self, query: str, top_k: int = 4) -> list[tuple[DocumentChunk, float]]:
        """纯词法检索：对医学缩写、模型名（如 FSCM、3D V-Net）精确匹配敏感。"""
        q_tokens = tokenize_text(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top_indices]

    def search_hybrid(
        self, query: str, top_k: int = 4, rrf_k: int = 60
    ) -> list[tuple[DocumentChunk, float]]:
        """混合检索 + 重排：BM25 与向量多路召回 -> RRF 倒数排名融合 -> 关键词覆盖重排。"""
        pool_k = min(len(self.chunks), max(top_k * 3, 10))
        vec_hits = self.search_vector(query, top_k=pool_k)
        bm25_hits = self.search_bm25(query, top_k=pool_k)

        rrf_scores: dict[int, float] = {}
        chunk_to_idx = {c.chunk_id: idx for idx, c in enumerate(self.chunks)}

        for rank, (chunk, _) in enumerate(vec_hits, start=1):
            idx = chunk_to_idx[chunk.chunk_id]
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            idx = chunk_to_idx[chunk.chunk_id]
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        # 轻量重排：结合 Query 词元命中覆盖率微调排序
        q_token_set = set(tokenize_text(query))
        reranked: list[tuple[int, float]] = []
        for idx, base_score in rrf_scores.items():
            doc_tokens = set(tokenize_text(self.chunks[idx].text))
            overlap = len(q_token_set & doc_tokens) / max(1, len(q_token_set))
            final_score = base_score + 0.015 * overlap
            reranked.append((idx, final_score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in reranked[:top_k]]

    def retrieve(
        self,
        query: str,
        mode: Literal["naive", "hybrid"] = "hybrid",
        top_k: int = 4,
    ) -> list[tuple[DocumentChunk, float]]:
        if mode == "naive":
            return self.search_vector(query, top_k=top_k)
        return self.search_hybrid(query, top_k=top_k)
