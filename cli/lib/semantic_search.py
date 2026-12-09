"""Semantic search powered by a pre-trained embedding model."""

from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class SemanticSearch:
    """Wraps a sentence-transformers model for text embeddings."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name, device="cpu")


def verify_model() -> None:
    """Load the default embedding model and print its details."""
    search = SemanticSearch()
    print(f"Model loaded: {search.model}")
    print(f"Max sequence length: {search.model.max_seq_length}")
