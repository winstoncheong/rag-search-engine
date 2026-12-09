"""Keyword search — the ONE place matching happens."""

import pickle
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
    """Build the inverted index, save it, and sanity-check token 'merida'."""
    idx = InvertedIndex()
    idx.build()
    idx.save()
    docs = idx.get_documents("merida")
    print(f"First document for token 'merida' = {docs[0]}")


def search_movies(query: str, limit: int = 5) -> list[dict]:
    """Return up to `limit` movies matching any processed query token.

    Tokenized match: at least one query token is a substring of any
    title token (e.g. `fast` matches `faster`), using the same
    processing as the inverted index. Preserves dataset order
    (ascending ID).
    """
    movies = load_movies()
    query_tokens = process_text(query)
    res: list[dict] = []
    for movie in movies:
        title_tokens = process_text(movie.get("title", ""))
        if any(qt in tt for qt in query_tokens for tt in title_tokens):
            res.append(movie)
        if len(res) >= limit:
            break
    return res


def search_dataset(query: str) -> list[str]:
    """Return all matching titles (no 5-result cap; callers truncate)."""
    return [m["title"] for m in search_movies(query, limit=10_000)]
