"""Semantic search powered by a pre-trained embedding model."""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from .search_utils import load_movies
except ImportError:  # pragma: no cover
    from cli.lib.search_utils import load_movies  # type: ignore[no-redef]

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_PATH = Path("cache/movie_embeddings.npy")
CHUNK_EMBEDDINGS_PATH = Path("cache/chunk_embeddings.npy")
CHUNK_METADATA_PATH = Path("cache/chunk_metadata.json")
# Crash-resume state for the (slow) chunk build. Both are gitignored scratch;
# only the two files above are the real cache. Written atomically via rename.
CHUNK_CHECKPOINT_EMB_PATH = Path("cache/chunk_embeddings.building.npy")
CHUNK_CHECKPOINT_META_PATH = Path("cache/chunk_embeddings.building.json")
# Persist progress this often (chunks); small enough to bound rework,
# large enough that checkpoint writes stay negligible.
CHUNK_CHECKPOINT_EVERY = 1024


def _chunk_list_fingerprint(chunks: list[str]) -> str:
    """Hash chunk-list identity so a stale checkpoint never resumes wrongly."""
    digest = hashlib.sha256(str(len(chunks)).encode())
    for chunk in chunks:
        digest.update(chunk.encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


def _save_chunk_checkpoint(embeddings: np.ndarray, fingerprint: str) -> None:
    """Atomically persist partial chunk embeddings + their fingerprint."""
    tmp_emb = CHUNK_CHECKPOINT_EMB_PATH.with_suffix(".tmp.npy")
    np.save(tmp_emb, embeddings)
    tmp_emb.replace(CHUNK_CHECKPOINT_EMB_PATH)
    tmp_meta = CHUNK_CHECKPOINT_META_PATH.with_suffix(".tmp.json")
    with open(tmp_meta, "w") as f:
        json.dump({"fingerprint": fingerprint}, f)
    tmp_meta.replace(CHUNK_CHECKPOINT_META_PATH)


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
    Surrounding whitespace is ignored; empty input yields no chunks.
    """
    stripped = text.strip()
    if not stripped:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", stripped)
    if len(sentences) == 1 and not sentences[0].endswith((".", "!", "?")):
        sentences = [stripped]
    sentences = [s.strip() for s in sentences if s.strip()]
    step = max_chunk_size - overlap if overlap else max_chunk_size
    if step < 1:
        raise ValueError("overlap must be smaller than max_chunk_size")
    chunks: list[str] = []
    start = 0
    while start < len(sentences) - overlap:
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


class ChunkedSemanticSearch(SemanticSearch):
    """Semantic search over sentence-chunk embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings: np.ndarray | None = None
        self.chunk_metadata: list[dict] | None = None

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        """Embed every 4-sentence (overlap 1) chunk, save to disk, return them."""
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        all_chunks: list[str] = []
        chunk_metadata: list[dict] = []
        for movie_idx, doc in enumerate(documents):
            description = doc.get("description", "")
            if not description:
                continue
            chunks = semantic_chunk_text(description, 4, 1)
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": len(chunks),
                    }
                )
        self.chunk_embeddings = self.encode_chunks_resumable(all_chunks)
        self.chunk_metadata = chunk_metadata
        CHUNK_EMBEDDINGS_PATH.parent.mkdir(exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)},
                f,
                indent=2,
            )
        CHUNK_CHECKPOINT_EMB_PATH.unlink(missing_ok=True)
        CHUNK_CHECKPOINT_META_PATH.unlink(missing_ok=True)
        return self.chunk_embeddings

    def _load_chunk_checkpoint(self, total: int, fingerprint: str) -> int:
        """Resume an interrupted chunk build; returns chunks already embedded."""
        try:
            with open(CHUNK_CHECKPOINT_META_PATH) as f:
                saved = json.load(f)
            if saved.get("fingerprint") != fingerprint:
                return 0
            embeddings = np.load(CHUNK_CHECKPOINT_EMB_PATH)
        except (OSError, ValueError):
            return 0
        if embeddings.ndim != 2 or len(embeddings) > total:
            return 0
        self.chunk_embeddings = embeddings
        print(f"Resuming chunk build from {len(embeddings)}/{total} chunks")
        return len(embeddings)

    def encode_chunks_resumable(self, chunks: list[str]) -> np.ndarray:
        """Encode chunks, checkpointing to cache/ so crashes resume cleanly."""
        if not chunks:
            dim = self.model.get_embedding_dimension()
            assert dim is not None
            return np.empty((0, dim))
        fingerprint = _chunk_list_fingerprint(chunks)
        done = self._load_chunk_checkpoint(len(chunks), fingerprint)
        parts: list[np.ndarray] = []
        if done:
            assert self.chunk_embeddings is not None
            parts.append(self.chunk_embeddings)
        while done < len(chunks):
            print(
                f"Encoding chunks {done}/{len(chunks)}...",
                file=sys.stderr,
            )
            batch = self.model.encode(
                chunks[done : done + CHUNK_CHECKPOINT_EVERY],
                show_progress_bar=True,
                batch_size=64,
            )
            parts.append(batch)
            done += len(batch)
            self.chunk_embeddings = (
                np.concatenate(parts) if len(parts) > 1 else parts[0]
            )
            assert self.chunk_embeddings is not None
            _save_chunk_checkpoint(self.chunk_embeddings, fingerprint)
        assert self.chunk_embeddings is not None
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        """Load cached chunk embeddings, rebuilding them when absent."""
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        if CHUNK_EMBEDDINGS_PATH.exists() and CHUNK_METADATA_PATH.exists():
            embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH) as f:
                metadata = json.load(f)
            self.chunk_embeddings = embeddings
            self.chunk_metadata = metadata["chunks"]
            return embeddings
        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        """Rank movies by best cosine-similar chunk to the query embedding."""
        if (
            self.chunk_embeddings is None
            or self.chunk_metadata is None
            or self.documents is None
        ):
            raise ValueError(
                "No chunk embeddings loaded. "
                "Call `load_or_create_chunk_embeddings` first."
            )
        query_embedding = self.generate_embedding(query)
        norms = np.linalg.norm(self.chunk_embeddings, axis=1)
        query_norm = float(np.linalg.norm(query_embedding))
        with np.errstate(invalid="ignore", divide="ignore"):
            sims = (self.chunk_embeddings @ query_embedding) / (
                norms * query_norm
            )
        sims = np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)
        chunk_scores: list[dict] = []
        for i, meta in enumerate(self.chunk_metadata):
            chunk_scores.append(
                {
                    "chunk_idx": meta["chunk_idx"],
                    "movie_idx": meta["movie_idx"],
                    "score": float(sims[i]),
                }
            )
        best: dict[int, dict] = {}
        for cs in chunk_scores:
            movie_idx = cs["movie_idx"]
            if movie_idx not in best or cs["score"] > best[movie_idx]["score"]:
                best[movie_idx] = cs
        ranked = sorted(best.values(), key=lambda cs: cs["score"], reverse=True)
        results: list[dict] = []
        for cs in ranked[:limit]:
            doc = self.documents[cs["movie_idx"]]
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc["description"][:100],
                    "score": round(cs["score"], 3),
                }
            )
        return results


def embed_chunks() -> None:
    """Build or load chunk embeddings and print how many were generated."""
    search = ChunkedSemanticSearch()
    documents = load_movies()
    embeddings = search.load_or_create_chunk_embeddings(documents)
    print(f"Generated {len(embeddings)} chunked embeddings")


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


def search_chunked(query: str, limit: int) -> None:
    """Run chunked semantic search for `query` and print top `limit` results."""
    search = ChunkedSemanticSearch()
    documents = load_movies()
    search.load_or_create_chunk_embeddings(documents)
    results = search.search_chunks(query, limit)
    for i, doc in enumerate(results, start=1):
        print(f"\n{i}. {doc['title']} (score: {doc['score']:.4f})")
        print(f"   {doc['document']}...")
