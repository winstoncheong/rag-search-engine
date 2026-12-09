"""Multimodal search — CLIP embeddings shared between text and images."""

from PIL import Image
from sentence_transformers import SentenceTransformer


class MultimodalSearch:
    """Wraps a CLIP model for text and image embeddings."""

    def __init__(self, model_name: str = "clip-ViT-B-32") -> None:
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_image(self, image_path: str):
        """Encode the image at `image_path` into a single embedding vector."""
        image = Image.open(image_path)
        return self.model.encode([image])[0]


def verify_image_embedding(image_path: str) -> None:
    """Print the embedding shape for the image at `image_path`."""
    search = MultimodalSearch()
    embedding = search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")
