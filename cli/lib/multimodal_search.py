"""Multimodal search — CLIP embeddings shared between text and images."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import load_movies

CLIP_TEXT_EMBEDDINGS_PATH = Path("cache/clip_text_embeddings.npy")
CLIP_TEXT_META_PATH = Path("cache/clip_text_embeddings.json")


def _texts_fingerprint(texts: list[str], model_name: str) -> str:
    """Hash text-list identity so a stale cache never loads silently."""
    digest = hashlib.sha256(model_name.encode())
    digest.update(str(len(texts)).encode())
    for text in texts:
        digest.update(text.encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


class MultimodalSearch:
    """Wraps a CLIP model for text and image embeddings."""

    def __init__(
        self, documents: list[dict] | None = None, model_name: str = "clip-ViT-B-32"
    ) -> None:
        self.model = SentenceTransformer(model_name, device="cpu")
        self.model_name = model_name
        self.documents = documents or []
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in self.documents]
        self.text_embeddings = self.load_or_create_text_embeddings()

    def load_or_create_text_embeddings(self) -> np.ndarray:
        """Load cached CLIP text embeddings, rebuilding them when stale."""
        if not self.texts:
            return np.empty((0, 0))
        fingerprint = _texts_fingerprint(self.texts, self.model_name)
        if CLIP_TEXT_EMBEDDINGS_PATH.exists() and CLIP_TEXT_META_PATH.exists():
            try:
                with open(CLIP_TEXT_META_PATH) as f:
                    saved = json.load(f)
                if saved.get("fingerprint") == fingerprint:
                    embeddings = np.load(CLIP_TEXT_EMBEDDINGS_PATH)
                    if len(embeddings) == len(self.texts):
                        print(
                            f"Loaded {len(embeddings)} cached CLIP text embeddings",
                            file=sys.stderr,
                        )
                        return embeddings
            except (OSError, ValueError):
                pass
        return self.build_text_embeddings(fingerprint)

    def build_text_embeddings(self, fingerprint: str) -> np.ndarray:
        """Encode all texts with CLIP, cache them, and return them."""
        embeddings = self.model.encode(self.texts, show_progress_bar=True)
        CLIP_TEXT_EMBEDDINGS_PATH.parent.mkdir(exist_ok=True)
        np.save(CLIP_TEXT_EMBEDDINGS_PATH, embeddings)
        with open(CLIP_TEXT_META_PATH, "w") as f:
            json.dump({"fingerprint": fingerprint, "total": len(self.texts)}, f)
        return embeddings

    def embed_image(self, image_path: str):
        """Encode the image at `image_path` into a single embedding vector."""
        image = Image.open(image_path)
        return self.model.encode([image])[0]

    def search_with_image(self, image_path: str, limit: int = 5) -> list[dict]:
        """Rank movies by cosine similarity to the image embedding."""
        query_embedding = self.embed_image(image_path)
        norms = np.linalg.norm(self.text_embeddings, axis=1)
        query_norm = float(np.linalg.norm(query_embedding))
        with np.errstate(invalid="ignore", divide="ignore"):
            sims = (self.text_embeddings @ query_embedding) / (norms * query_norm)
        sims = np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)
        ranked = sorted(enumerate(sims), key=lambda item: float(item[1]), reverse=True)
        results: list[dict] = []
        for idx, score in ranked[:limit]:
            doc = self.documents[idx]
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "description": doc["description"],
                    "score": float(score),
                }
            )
        return results


def verify_image_embedding(image_path: str) -> None:
    """Print the embedding shape for the image at `image_path`."""
    search = MultimodalSearch()
    embedding = search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search_command(image_path: str, limit: int = 5) -> list[dict]:
    """Search movies with an image; return the top `limit` results."""
    search = MultimodalSearch(load_movies())
    return search.search_with_image(image_path, limit)
