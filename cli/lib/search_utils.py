"""Dataset loading for movie search.

Owns finding and loading data/movies.json. Nothing else.
"""

import json
from pathlib import Path


def _movies_path() -> Path:
    """Resolve data/movies.json robustly regardless of cwd or import mode.

    Boot.dev tests run `uv run cli/keyword_search_cli.py ...` from the
    project root, but resolving relative to this file keeps it working
    when invoked elsewhere too.
    """
    here = Path(__file__).resolve()
    candidates = [
        # cwd-based (normal case: project root is cwd)
        Path("data/movies.json"),
        # <root>/cli/lib/search_utils.py -> <root>/data/movies.json
        here.parents[2] / "data" / "movies.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    # Fall back to cwd-relative so the error message is clear
    return Path("data/movies.json")


def load_movies() -> list[dict]:
    """Load the full movie list from data/movies.json."""
    with open(_movies_path()) as f:
        data = json.load(f)
    return data.get("movies", [])
