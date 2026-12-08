"""Keyword search logic (kept separate per lesson suggestion)."""

try:
    # Works both as `lib.keyword_search` (script mode: cli/ on sys.path)
    # and as `cli.lib.keyword_search` (module mode: root on sys.path).
    from .search_utils import load_movies
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]


def search_movies(query: str, limit: int = 5) -> list[dict]:
    """Return up to `limit` movies whose title contains `query`.

    Case-insensitive substring match, preserving dataset order (ascending ID).
    """
    movies = load_movies()
    q = query.lower()
    res: list[dict] = []
    for movie in movies:
        if q in movie.get("title", "").lower():
            res.append(movie)
        if len(res) >= limit:
            break
    return res
