"""Text processing pipeline for movie search.

Owns all text prep: normalization, tokenization, stop-word removal,
and Porter stemming.
"""

import string
from pathlib import Path

from nltk.stem import PorterStemmer


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for matching."""
    return text.lower().translate(str.maketrans("", "", string.punctuation))


def _stopwords_path() -> Path:
    """Resolve data/stopwords.txt like _movies_path in search_utils."""
    here = Path(__file__).resolve()
    candidates = [
        # cwd-based (normal case: project root is cwd)
        Path("data/stopwords.txt"),
        # <root>/cli/lib/text_processing.py -> <root>/data/stopwords.txt
        here.parents[2] / "data" / "stopwords.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return Path("data/stopwords.txt")


def _load_stopwords() -> frozenset[str]:
    """Read the wordlist once, preprocessing each word like query text."""
    words = _stopwords_path().read_text().splitlines()
    return frozenset(w for line in words if (w := normalize_text(line)))


#: Preprocessed stop words, loaded once at import and reused.
STOPWORDS: frozenset[str] = _load_stopwords()


def tokenize(text: str) -> list[str]:
    """Split normalized text into word tokens on any whitespace."""
    return normalize_text(text).split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop stop-word tokens. Expects normalized tokens from tokenize()."""
    return [t for t in tokens if t not in STOPWORDS]


_stemmer = PorterStemmer()


def stem_tokens(tokens: list[str]) -> list[str]:
    """Reduce each token to its Porter stem (e.g. running/runs -> run)."""
    return [_stemmer.stem(t) for t in tokens]


def process_text(text: str) -> list[str]:
    """Run the full pipeline: normalize, split, drop stop words, stem."""
    return stem_tokens(remove_stopwords(tokenize(text)))


def tokenize_term(term: str) -> str:
    """Process a single search term; raise unless it yields exactly one token."""
    tokens = process_text(term)
    if len(tokens) != 1:
        raise ValueError(f"Expected a single token, got {len(tokens)}: {term!r}")
    return tokens[0]
