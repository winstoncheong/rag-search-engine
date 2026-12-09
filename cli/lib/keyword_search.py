"""Keyword search — the ONE place matching happens."""

try:
    # Works both as `lib.keyword_search` (script mode: cli/ on sys.path)
    # and as `cli.lib.keyword_search` (module mode: root on sys.path).
    from .search_utils import load_movies
    from .text_processing import remove_stopwords, stem_tokens, tokenize
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]
    from cli.lib.text_processing import remove_stopwords, stem_tokens, tokenize  # type: ignore[no-redef]


def search_movies(query: str, limit: int = 5) -> list[dict]:
    """Return up to `limit` movies matching any processed query token.

    Tokenized match: at least one query token is a substring of any
    title token (e.g. `fast` matches `faster`), after normalization,
    stop-word removal, and Porter stemming. Preserves dataset
    order (ascending ID).
    """
    movies = load_movies()
    query_tokens = stem_tokens(remove_stopwords(tokenize(query)))
    res: list[dict] = []
    for movie in movies:
        title_tokens = stem_tokens(remove_stopwords(tokenize(movie.get("title", ""))))
        if any(qt in tt for qt in query_tokens for tt in title_tokens):
            res.append(movie)
        if len(res) >= limit:
            break
    return res


def search_dataset(query: str) -> list[str]:
    """Return all matching titles (no 5-result cap; callers truncate)."""
    return [m["title"] for m in search_movies(query, limit=10_000)]
