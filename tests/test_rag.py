"""RAG 切片、混合检索与引用校验单元测试（无需外部 API Key）。"""

from pathlib import Path
import unittest

from src.rag import LiteratureIndex, load_and_chunk_papers


class TestRAG(unittest.TestCase):
    def setUp(self) -> None:
        self.data_path = Path("data/sample_papers.json")
        self.chunks = load_and_chunk_papers(self.data_path)
        self.index = LiteratureIndex(self.chunks)

    def test_chunk_metadata_integrity(self) -> None:
        self.assertGreaterEqual(len(self.chunks), 20)
        for c in self.chunks:
            self.assertIn("#", c.chunk_id)
            self.assertTrue(c.doc_id)

    def test_hybrid_search_recalls_exact_acronym(self) -> None:
        hits = self.index.search_hybrid("FSCM 跨中心 前列腺 MRI DSC", top_k=3)
        doc_ids = [chunk.doc_id for chunk, _ in hits]
        self.assertIn("MedSeg-2025-JBHI", doc_ids)

    def test_hybrid_search_recalls_rrf(self) -> None:
        hits = self.index.search_hybrid("RRF reciprocal rank fusion BM25", top_k=3)
        doc_ids = [chunk.doc_id for chunk, _ in hits]
        self.assertIn("HybridRAG-2024-RRF", doc_ids)


if __name__ == "__main__":
    unittest.main()
