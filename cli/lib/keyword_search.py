"""Keyword search — the ONE place matching happens."""

import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    # Works both as `lib.keyword_search` (script mode: cli/ on sys.path)
    # and as `cli.lib.keyword_search` (module mode: root on sys.path).
    from .constants import BM25_B, BM25_K1
    from .search_utils import load_movies
    from .text_processing import process_text, tokenize_term
except ImportError:  # pragma: no cover
    from cli.lib.constants import BM25_B, BM25_K1  # type: ignore[no-redef]
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]
    from cli.lib.text_processing import process_text, tokenize_term  # type: ignore[no-redef]


class InvertedIndex:
    """Maps tokens to the document IDs containing them (and back)."""

    index_path = Path("cache/index.pkl")

    def __init__(self) -> None:
        self.index: defaultdict[str, set[int]] = defaultdict(set)
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: defaultdict[int, Counter[str]] = defaultdict(Counter)
        self.doc_lengths: dict[int, int] = {}
        self._avg_doc_length: float | None = None

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = process_text(text)
        self.doc_lengths[doc_id] = len(tokens)
        self._avg_doc_length = None
        for token in tokens:
            self.index[token].add(doc_id)
            self.term_frequencies[doc_id][token] += 1

    def __get_avg_doc_length(self) -> float:
        """Return mean document length (computed once), or 0.0 when empty."""
        if self._avg_doc_length is None:
            self._avg_doc_length = (
                sum(self.doc_lengths.values()) / len(self.doc_lengths)
                if self.doc_lengths
                else 0.0
            )
        return self._avg_doc_length

    def get_documents(self, term: str) -> list[int]:
        """Return sorted doc IDs containing the preprocessed token `term`."""
        return sorted(self.index.get(term, set()))

    def get_tf(self, doc_id: int, term: str) -> int:
        """Return how many times the preprocessed token appears in the doc."""
        counter = self.term_frequencies.get(doc_id)
        if counter is None:
            return 0
        return counter.get(term, 0)

    def get_bm25_tf(
        self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
    ) -> float:
        """Return term frequency with BM25 saturation and length normalization."""
        tf = self.get_tf(doc_id, term)
        avg_len = self.__get_avg_doc_length()
        length_norm = (
            1 - b + b * (self.doc_lengths[doc_id] / avg_len) if avg_len else 1.0
        )
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def get_idf(self, term: str) -> float:
        """Return inverse document frequency for a preprocessed token."""
        total_docs = len(self.docmap)
        matching_docs = len(self.index.get(term, set()))
        return math.log((total_docs + 1) / (matching_docs + 1))

    def get_bm25_idf(self, term: str) -> float:
        """Return the BM25 inverse document frequency for a token.

        log((N - df + 0.5) / (df + 0.5) + 1) — smoothed so rare terms
        stay bounded and the score is always positive.
        """
        n = len(self.docmap)
        df = len(self.index.get(term, set()))
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def bm25(self, doc_id: int, term: str) -> float:
        """Return the full BM25 score for one document and one token."""
        return self.get_bm25_tf(doc_id, term) * self.get_bm25_idf(term)

    def bm25_search(self, query: str, limit: int = 5) -> list[tuple[dict, float]]:
        """Rank documents by total BM25 score for all query tokens."""
        tokens = process_text(query)
        scores: dict[int, float] = {}
        for doc_id in self.docmap:
            scores[doc_id] = sum(self.bm25(doc_id, token) for token in tokens)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [(self.docmap[doc_id], score) for doc_id, score in ranked[:limit]]

    def get_tfidf(self, doc_id: int, term: str) -> float:
        """Return the TF-IDF score of a preprocessed token in a document."""
        return self.get_tf(doc_id, term) * self.get_idf(term)

    def load(self) -> None:
        """Load all cached index artifacts from disk."""
        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)
        with open(Path("cache/docmap.pkl"), "rb") as f:
            self.docmap = pickle.load(f)
        with open(Path("cache/term_frequencies.pkl"), "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(Path("cache/doc_lengths.pkl"), "rb") as f:
            self.doc_lengths = pickle.load(f)
        self._avg_doc_length = None

    def build(self) -> None:
        """Index every movie's title + description, keyed by movie id."""
        for movie in load_movies():
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{movie['title']} {movie['description']}")

    def save(self) -> None:
        """Pickle all index artifacts into cache/ (creating it if needed)."""
        cache_dir = Path("cache")
        cache_dir.mkdir(exist_ok=True)
        with open(cache_dir / "index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open(cache_dir / "docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open(cache_dir / "term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(cache_dir / "doc_lengths.pkl", "wb") as f:
            pickle.dump(self.doc_lengths, f)


def load_index() -> InvertedIndex:
    """Load the index from disk, or exit with a helpful message."""
    idx = InvertedIndex()
    try:
        idx.load()
    except FileNotFoundError:
        print("Error: search index not found. Run `build` first.", file=sys.stderr)
        raise SystemExit(1) from None
    return idx


def build_command() -> None:
    """Build the inverted index and save it to disk."""
    idx = InvertedIndex()
    idx.build()
    idx.save()
    print(f"Indexed {len(idx.docmap)} documents")


def tf_command(doc_id: int, term: str) -> None:
    """Print the term frequency of `term` in document `doc_id`."""
    print(load_index().get_tf(doc_id, tokenize_term(term)))


def idf_command(term: str) -> None:
    """Print the inverse document frequency of `term`."""
    idf = load_index().get_idf(tokenize_term(term))
    print(f"Inverse document frequency of '{term}': {idf:.2f}")


def bm25_idf_command(term: str) -> float:
    """Return the BM25 IDF of `term` (caller formats/prints it)."""
    return load_index().get_bm25_idf(tokenize_term(term))


def bm25_tf_command(
    doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
) -> float:
    """Return the normalized BM25 TF of `term` in document `doc_id`."""
    return load_index().get_bm25_tf(doc_id, tokenize_term(term), k1, b)


def tfidf_command(doc_id: int, term: str) -> None:
    """Print the TF-IDF score of `term` in document `doc_id`."""
    score = load_index().get_tfidf(doc_id, tokenize_term(term))
    print(f"TF-IDF score of '{term}' in document '{doc_id}': {score:.2f}")


def bm25_search_command(query: str, limit: int = 5) -> list[tuple[dict, float]]:
    """Return the top BM25-ranked documents for `query`."""
    return load_index().bm25_search(query, limit)


def search_movies(query: str, limit: int = 5) -> list[dict]:
    """Return up to `limit` movies matching query tokens via the index.

    Loads the on-disk inverted index (built by `build_command`) and looks
    up each processed query token. Unknown tokens are skipped. Results
    are in query-token order, ascending doc ID within a token.
    Exits with an error if the index hasn't been built.
    """
    idx = load_index()
    res: list[dict] = []
    seen: set[int] = set()
    for token in process_text(query):
        for doc_id in idx.get_documents(token):
            if doc_id not in seen:
                seen.add(doc_id)
                res.append(idx.docmap[doc_id])
            if len(res) >= limit:
                return res
    return res


def search_dataset(query: str) -> list[str]:
    """Return all matching titles (no 5-result cap; callers truncate)."""
    return [m["title"] for m in search_movies(query, limit=10_000)]
