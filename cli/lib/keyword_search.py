"""Keyword search — the ONE place matching happens."""

try:
    # Works both as `lib.keyword_search` (script mode: cli/ on sys.path)
    # and as `cli.lib.keyword_search` (module mode: root on sys.path).
    from .search_utils import load_movies
    from .text_processing import normalize_text
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]
    from cli.lib.text_processing import normalize_text  # type: ignore[no-redef]


def search_movies(query: str, limit: int = 5) -> list[dict]:
    """Return up to `limit` movies whose title contains `query`.

    Normalized (lowercased, punctuation-stripped) substring match,
    preserving dataset order (ascending ID).
    """
    movies = load_movies()
    q = normalize_text(query)
    res: list[dict] = []
    for movie in movies:
        if q in normalize_text(movie.get("title", "")):
            res.append(movie)
        if len(res) >= limit:
            break
    return res


def search_dataset(query: str) -> list[str]:
    """Return all matching titles (no 5-result cap; callers truncate)."""
    return [m["title"] for m in search_movies(query, limit=10_000)]
