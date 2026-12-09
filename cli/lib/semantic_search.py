"""Semantic search powered by a pre-trained embedding model."""

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from .search_utils import load_movies
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_PATH = Path("cache/movie_embeddings.npy")


class SemanticSearch:
    """Wraps a sentence-transformers model for text embeddings."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name, device="cpu")
        self.embeddings: np.ndarray | None = None
        self.documents: list[dict] | None = None
        self.document_map: dict[int, dict] = {}

    def generate_embedding(self, text: str) -> np.ndarray:
        """Encode `text` into a single embedding vector."""
        if not text.strip():
            raise ValueError("Text must not be empty or whitespace")
        return self.model.encode([text])[0]

    def build_embeddings(self, documents: list[dict]) -> np.ndarray:
        """Embed every movie, save the vectors to disk, and return them."""
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        movie_texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.embeddings = self.model.encode(movie_texts, show_progress_bar=True)
        EMBEDDINGS_PATH.parent.mkdir(exist_ok=True)
        np.save(EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]) -> np.ndarray:
        """Load cached movie embeddings, rebuilding them when stale or absent."""
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        if EMBEDDINGS_PATH.exists():
            embeddings = np.load(EMBEDDINGS_PATH)
            if len(embeddings) == len(documents):
                self.embeddings = embeddings
                return embeddings
        return self.build_embeddings(documents)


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


def embed_query_text(query: str) -> None:
    """Embed a search query and print its details."""
    search = SemanticSearch()
    embedding = search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def verify_embeddings() -> None:
    """Build or load the movie embeddings and print their shape."""
    search = SemanticSearch()
    documents = load_movies()
    embeddings = search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )
