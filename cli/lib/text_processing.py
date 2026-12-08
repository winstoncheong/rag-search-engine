"""Text processing pipeline for movie search.

Owns all text prep: lowercasing + punctuation stripping now;
tokenization, stop words, and stemming land here in later lessons.
"""

import string


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for matching."""
    return text.lower().translate(str.maketrans("", "", string.punctuation))
