"""Local CPU embeddings using the approved BGE-small model."""

from __future__ import annotations

from typing import Any

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384


class BgeEmbeddingService:
    def __init__(self, model_name: str = MODEL_NAME, batch_size: int = 8) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = SentenceTransformer(model_name, device="cpu")
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        if model_name == MODEL_NAME and self.dimension != EMBEDDING_DIMENSION:
            raise ValueError(f"Unexpected embedding dimension for {model_name}")

    @property
    def tokenizer(self) -> Any:
        return self._model.tokenizer

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], query=True)[0]

    def _encode(self, texts: list[str], *, query: bool) -> list[list[float]]:
        if not texts:
            return []
        method = getattr(self._model, "encode_query" if query else "encode_document", None)
        if method is None:
            method = self._model.encode
        vectors = method(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != self.dimension:
            raise ValueError("Embedding model returned an unexpected vector shape")
        return array.tolist()
