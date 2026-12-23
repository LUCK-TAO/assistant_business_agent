"""Cross-encoder reranking for a small set of retrieved candidates."""

from pathlib import Path
from threading import RLock
from typing import Protocol

from app.models import SearchResult


DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


class RerankerProvider(Protocol):
    """Replaceable interface for query-dependent candidate scoring."""

    model_name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class FastEmbedReranker:
    """Lazily load a local ONNX cross encoder through FastEmbed."""

    def __init__(
        self,
        cache_dir: Path,
        model_name: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._lock = RLock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            model = self._get_model()
            return [float(value) for value in model.rerank(query, passages)]

    def _get_model(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model


def rerank_results(
    query: str,
    candidates: list[SearchResult],
    provider: RerankerProvider,
    top_k: int,
) -> list[SearchResult]:
    """Score query-passage pairs jointly and return the strongest candidates."""

    scores = provider.score(query, [candidate.content for candidate in candidates])
    if len(scores) != len(candidates):
        raise ValueError("reranker returned an unexpected number of scores")

    rescored = [
        candidate.model_copy(update={"score": round(score, 6)})
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    return sorted(
        rescored,
        key=lambda result: (-result.score, result.filename, result.chunk_id),
    )[:top_k]
