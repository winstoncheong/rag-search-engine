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


def recall_at_k(relevant: list[str], retrieved: list[str], k: int) -> float:
    """Fraction of all relevant titles retrieved in the top-k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_precision(limit: int) -> float:
    """Mean precision@limit of RRF search over the golden dataset."""
    search = HybridSearch(load_movies())
    print(f"k={limit}\n")
    scores: list[float] = []
    for i, case in enumerate(_golden_cases()):
        results = search.rrf_search(case["query"], 60, limit)
        titles = [r["title"] for r in results[:limit]]
        precision = precision_at_k(case["relevant_docs"], titles, limit)
        recall = recall_at_k(case["relevant_docs"], titles, limit)
        f1 = f1_score(precision, recall)
        scores.append(precision)
        if i:
            print()
        print(f"- Query: {case['query']}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1:.4f}")
        print(f"  - Retrieved: {', '.join(titles)}")
        print(f"  - Relevant: {', '.join(case['relevant_docs'])}")
    average = sum(scores) / len(scores) if scores else 0.0
    return average
