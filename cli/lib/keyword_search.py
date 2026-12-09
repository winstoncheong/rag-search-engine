"""Keyword search — the ONE place matching happens."""

import pickle
import sys
from pathlib import Path

try:
    # Works both as `lib.keyword_search` (script mode: cli/ on sys.path)
    # and as `cli.lib.keyword_search` (module mode: root on sys.path).
    from .search_utils import load_movies
    from .text_processing import process_text
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]
    from cli.lib.text_processing import process_text  # type: ignore[no-redef]


class InvertedIndex:
    """Maps tokens to the document IDs containing them (and back)."""

    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}

    def __add_document(self, doc_id: int, text: str) -> None:
        for token in process_text(text):
            self.index.setdefault(token, set()).add(doc_id)

    def get_documents(self, term: str) -> list[int]:
        """Return sorted doc IDs containing the preprocessed token `term`."""
        return sorted(self.index.get(term, set()))

    def load(self) -> None:
        """Load the index and docmap from disk. Raises if files don't exist."""
        with open(Path("cache/index.pkl"), "rb") as f:
            self.index = pickle.load(f)
        with open(Path("cache/docmap.pkl"), "rb") as f:
            self.docmap = pickle.load(f)

    def build(self) -> None:
        """Index every movie's title + description, keyed by movie id."""
        for movie in load_movies():
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, f"{movie['title']} {movie['description']}")

    def save(self) -> None:
        """Pickle the index and docmap into cache/ (creating it if needed)."""
        cache_dir = Path("cache")
        cache_dir.mkdir(exist_ok=True)
        with open(cache_dir / "index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open(cache_dir / "docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)


def build_command() -> None:
    """Build the inverted index and save it to disk."""
    idx = InvertedIndex()
    idx.build()
    idx.save()
    print(f"Indexed {len(idx.docmap)} documents")


def search_movies(query: str, limit: int = 5) -> list[dict]:
    """Return up to `limit` movies matching query tokens via the index.

    Loads the on-disk inverted index (built by `build_command`) and looks
    up each processed query token. Unknown tokens are skipped. Results
    are in query-token order, ascending doc ID within a token.
    Exits with an error if the index hasn't been built.
    """
    idx = InvertedIndex()
    try:
        idx.load()
    except FileNotFoundError:
        print("Error: search index not found. Run `build` first.", file=sys.stderr)
        raise SystemExit(1) from None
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
