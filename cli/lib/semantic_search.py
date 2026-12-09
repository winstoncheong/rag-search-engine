"""Semantic search powered by a pre-trained embedding model."""

import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from .search_utils import load_movies
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_PATH = Path("cache/movie_embeddings.npy")


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 0) -> list[str]:
    """Split text into word chunks of at most `chunk_size` words.

    When `overlap` > 0, consecutive chunks share that many words.
    """
    words = text.split()
    step = chunk_size - overlap if overlap else chunk_size
    if step < 1:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[str] = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size]))
        start += step
    return chunks


def semantic_chunk_text(
    text: str, max_chunk_size: int = 4, overlap: int = 0
) -> list[str]:
    """Split text into sentence chunks of up to `max_chunk_size` sentences.

    When `overlap` > 0, consecutive chunks share that many sentences.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    step = max_chunk_size - overlap if overlap else max_chunk_size
    if step < 1:
        raise ValueError("overlap must be smaller than max_chunk_size")
    chunks: list[str] = []
    start = 0
    while start < len(sentences):
        chunks.append(" ".join(sentences[start : start + max_chunk_size]))
        start += step
    return chunks


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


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

    def search(self, query: str, limit: int) -> list[dict]:
        """Rank documents by cosine similarity to the query embedding."""
        if self.embeddings is None or self.documents is None:
            raise ValueError(
                "No embeddings loaded. Call `load_or_create_embeddings` first."
            )
        query_embedding = self.generate_embedding(query)
        scored: list[tuple[float, dict]] = []
        for i, doc_embedding in enumerate(self.embeddings):
            score = cosine_similarity(query_embedding, doc_embedding)
            scored.append((score, self.documents[i]))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {"score": score, "title": doc["title"], "description": doc["description"]}
            for score, doc in scored[:limit]
        ]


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


def semantic_search(query: str, limit: int) -> None:
    """Run semantic search for `query` and print the top `limit` results."""
    search = SemanticSearch()
    documents = load_movies()
    search.load_or_create_embeddings(documents)
    results = search.search(query, limit)
    for i, doc in enumerate(results, start=1):
        print(f"{i}. {doc['title']} (score: {doc['score']:.4f})")
        print(f"  {doc['description'][:100]}...")
