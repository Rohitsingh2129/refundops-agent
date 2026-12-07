"""Hybrid policy search: keyword (BM25) and vector search, merged with reciprocal rank fusion.

BM25 is good at exact words like "BlendPro" or "Canada", vectors are good at meaning
("money back" vs "refund"). Fusing the two ranked lists gets the best of both.
"""
import re
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from rank_bm25 import BM25Okapi

from app import config
from app.rag.ingest import health_check, load_policies

RRF_K = 60


class FastEmbedder(Embeddings):
    """Small local embedding model on CPU (onnx), so no API key and no GPU needed when deployed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        cache = Path(config.DATA_DIR) / "models"
        cache.mkdir(parents=True, exist_ok=True)
        self.model = TextEmbedding(model_name=model_name, cache_dir=str(cache))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


# without these bm25 was ranking chunks on words like "how" and "my" and pushing the right one out
_STOPWORDS = set(
    "a an and are as at be been by can could did do does for from had has have how i if in into is it "
    "its me my of on or our so than that the their them then there these they this to until was we "
    "were what when where which who will with would you your".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


_embedder: FastEmbedder | None = None


def get_embedder() -> FastEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = FastEmbedder()
    return _embedder


class PolicyRetriever:
    def __init__(self, inject_policy_line: bool = False):
        self.docs, self.report = load_policies(inject_policy_line=inject_policy_line)
        health_check(self.docs, self.report)
        self.by_id = {d.id: d for d in self.docs}
        self.store = InMemoryVectorStore(get_embedder())
        self.store.add_documents(self.docs)
        self.bm25 = BM25Okapi([_tokens(d.page_content) for d in self.docs])

    def _allowed(self, doc: Document, region: str, doc_ids: list[str] | None) -> bool:
        # region filter is access control, not relevance. an india customer never sees canada terms
        if doc.metadata["region"] not in ("ALL", region):
            return False
        return not doc_ids or doc.metadata["doc_id"] in doc_ids

    def vector_ranked(self, query: str, region: str, doc_ids: list[str] | None = None) -> list[str]:
        hits = self.store.similarity_search_with_score(
            query, k=len(self.docs), filter=lambda d: self._allowed(d, region, doc_ids))
        return [d.id for d, _ in hits]

    def bm25_ranked(self, query: str, region: str, doc_ids: list[str] | None = None) -> list[str]:
        scores = self.bm25.get_scores(_tokens(query))
        ranked = sorted(zip(self.docs, scores), key=lambda p: p[1], reverse=True)
        return [d.id for d, s in ranked if s > 0 and self._allowed(d, region, doc_ids)]

    def search(self, query: str, region: str, doc_ids: list[str] | None = None, k: int = 4,
               mode: str = "hybrid") -> list[Document]:
        if mode == "vector":
            ids = self.vector_ranked(query, region, doc_ids)
        elif mode == "bm25":
            ids = self.bm25_ranked(query, region, doc_ids)
        else:
            fused: dict[str, float] = {}
            for ranked in (self.vector_ranked(query, region, doc_ids), self.bm25_ranked(query, region, doc_ids)):
                for rank, chunk_id in enumerate(ranked):
                    fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            ids = sorted(fused, key=fused.get, reverse=True)
        return [self.by_id[i] for i in ids[:k]]


_default: PolicyRetriever | None = None


def get_retriever() -> PolicyRetriever:
    global _default
    if _default is None:
        _default = PolicyRetriever()
    return _default
