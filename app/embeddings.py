"""Local Chinese embedding provider backed by FastEmbed and ONNX Runtime."""

from pathlib import Path
from threading import RLock
from typing import Protocol


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


class EmbeddingProvider(Protocol):
    """Small interface that keeps model code replaceable and easy to test."""

    model_name: str

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedProvider:
    """Lazily load a quantized Chinese embedding model on the local CPU."""

    def __init__(
        self,
        cache_dir: Path,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._lock = RLock()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            model = self._get_model()
            return [vector.tolist() for vector in model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            model = self._get_model()
            return next(model.query_embed(text)).tolist()

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

