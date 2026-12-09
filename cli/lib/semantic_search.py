"""Semantic search powered by a pre-trained embedding model."""

from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class SemanticSearch:
    """Wraps a sentence-transformers model for text embeddings."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name, device="cpu")

    def generate_embedding(self, text: str):
        """Encode `text` into a single embedding vector."""
        if not text.strip():
            raise ValueError("Text must not be empty or whitespace")
        return self.model.encode([text])[0]


def verify_model() -> None:
    """Load the default embedding model and print its details."""
    search = SemanticSearch()
    print(f"Model loaded: {search.model}")
    print(f"Max sequence length: {search.model.max_seq_length}")


def embed_text(text: str) -> None:
    """Print the embedding details for a single text input."""
    search = SemanticSearch()
    embedding = search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")
