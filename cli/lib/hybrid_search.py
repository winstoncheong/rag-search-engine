"""Hybrid search — combines BM25 keyword and chunked semantic search."""

import os

from sentence_transformers import CrossEncoder

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    """Weighted blend of normalized BM25 and semantic scores."""
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = 60) -> float:
    """Reciprocal Rank Fusion score for a 1-based rank."""
    return 1 / (k + rank)


def normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize scores into the 0-1 range."""
    if not scores:
        return []
    lo = min(scores)
    hi = max(scores)
    if hi == lo:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def rerank_cross_encoder(
    query: str,
    docs: list[dict],
    model_name: str = "cross-encoder/ms-marco-TinyBERT-L2-v2",
) -> list[tuple[dict, float]]:
    """Score (query, document) pairs with a cross-encoder, best first."""
    try:
        encoder = CrossEncoder(model_name)
    except (OSError, RuntimeError):
        encoder = CrossEncoder(model_name, device="cpu")
    pairs: list[tuple[str, str]] = [
        (query, f"{doc['title']} - {doc.get('document', '')}") for doc in docs
    ]
    scores = encoder.predict(pairs)
    ranked = sorted(
        ((doc, float(score)) for doc, score in zip(docs, scores)),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def normalize(self, scores: list[float]) -> list[float]:
        """Min-max normalize scores into the 0-1 range."""
        return normalize_scores(scores)

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return [
            {"doc": doc, "bm25_rank": rank, "bm25_score": score}
            for rank, (doc, score) in enumerate(
                self.idx.bm25_search(query, limit), start=1
            )
        ]

    def _semantic_search(self, query: str, limit: int) -> list[dict]:
        results = self.semantic_search.search_chunks(query, limit)
        return [
            {
                "doc": {
                    "id": r["id"],
                    "title": r["title"],
                    "description": r["document"],
                },
                "semantic_rank": rank,
                "semantic_score": r["score"],
            }
            for rank, r in enumerate(results, start=1)
        ]

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        """Blend normalized BM25 and semantic scores with `alpha` weighting."""
        fetch = 500 * limit
        bm25_results = self._bm25_search(query, fetch)
        semantic_results = self._semantic_search(query, fetch)

        norm_bm25 = self.normalize([r["bm25_score"] for r in bm25_results])
        norm_semantic = self.normalize([r["semantic_score"] for r in semantic_results])

        combined: dict[int, dict] = {}
        for r, norm in zip(bm25_results, norm_bm25):
            doc = r["doc"]
            combined[doc["id"]] = {
                "id": doc["id"],
                "title": doc["title"],
                "document": doc["description"][:100],
                "bm25_score": norm,
                "semantic_score": 0.0,
            }
        for r, norm in zip(semantic_results, norm_semantic):
            doc = r["doc"]
            entry = combined.setdefault(
                doc["id"],
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc["description"][:100],
                    "bm25_score": 0.0,
                    "semantic_score": 0.0,
                },
            )
            entry["semantic_score"] = norm

        for entry in combined.values():
            entry["hybrid_score"] = hybrid_score(
                entry["bm25_score"], entry["semantic_score"], alpha
            )
        return sorted(combined.values(), key=lambda e: e["hybrid_score"], reverse=True)

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        """Fuse BM25 and semantic rankings with Reciprocal Rank Fusion."""
        fetch = 500 * limit
        bm25_results = self._bm25_search(query, fetch)
        semantic_results = self._semantic_search(query, fetch)

        combined: dict[int, dict] = {}
        for r in bm25_results:
            doc = r["doc"]
            combined[doc["id"]] = {
                "id": doc["id"],
                "title": doc["title"],
                "document": doc["description"][:100],
                "rrf_score": rrf_score(r["bm25_rank"], k),
                "bm25_rank": r["bm25_rank"],
                "semantic_rank": None,
            }
        for r in semantic_results:
            doc = r["doc"]
            entry = combined.setdefault(
                doc["id"],
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc["description"][:100],
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "semantic_rank": None,
                },
            )
            entry["rrf_score"] += rrf_score(r["semantic_rank"], k)
            entry["semantic_rank"] = r["semantic_rank"]

        return sorted(combined.values(), key=lambda e: e["rrf_score"], reverse=True)
