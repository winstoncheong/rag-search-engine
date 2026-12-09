"""Evaluation metrics over the golden dataset."""

import json
from pathlib import Path

from .hybrid_search import HybridSearch
from .search_utils import load_movies


def _golden_cases() -> list[dict]:
    here = Path(__file__).resolve()
    candidates = [
        Path("data/golden_dataset.json"),
        here.parents[2] / "data" / "golden_dataset.json",
    ]
    for path in candidates:
        if path.exists():
            with open(path) as f:
                return json.load(f)["test_cases"]
    raise FileNotFoundError("data/golden_dataset.json not found")


def precision_at_k(relevant: list[str], retrieved: list[str], k: int) -> float:
    """Fraction of the top-k retrieved titles that are relevant."""
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k


def evaluate_precision(limit: int) -> float:
    """Mean precision@limit of RRF search over the golden dataset."""
    search = HybridSearch(load_movies())
    scores: list[float] = []
    for case in _golden_cases():
        results = search.rrf_search(case["query"], 60, limit)
        titles = [r["title"] for r in results[:limit]]
        score = precision_at_k(case["relevant_docs"], titles, limit)
        scores.append(score)
        print(f"Query: {case['query']} -> Precision@{limit}: {score:.4f}")
    average = sum(scores) / len(scores) if scores else 0.0
    print(f"Average Precision@{limit}: {average:.4f}")
    return average
