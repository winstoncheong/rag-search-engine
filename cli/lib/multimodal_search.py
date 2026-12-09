"""Multimodal search — CLIP embeddings shared between text and images."""

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import load_movies


class MultimodalSearch:
    """Wraps a CLIP model for text and image embeddings."""

    def __init__(
        self, documents: list[dict] | None = None, model_name: str = "clip-ViT-B-32"
    ) -> None:
        self.model = SentenceTransformer(model_name, device="cpu")
        self.documents = documents or []
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in self.documents]
        self.text_embeddings = (
            self.model.encode(self.texts, show_progress_bar=True)
            if self.texts
            else np.empty((0, 0))
        )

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
