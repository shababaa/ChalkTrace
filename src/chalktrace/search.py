"""Exact cosine similarity baseline for timestamped transcript retrieval."""
from pathlib import Path
from typing import Sequence
import numpy as np
from .transcript import Segment


def normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("expected a finite two-dimensional embedding matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-length embedding")
    return matrix / norms


class TranscriptIndex:
    def __init__(self, segments: Sequence[Segment], embeddings: np.ndarray):
        self.segments = list(segments)
        self.embeddings = normalize(embeddings)
        if not self.segments or len(self.segments) != len(self.embeddings):
            raise ValueError("one embedding required per nonempty segment")

    @classmethod
    def build(cls, segments: Sequence[Segment], model):
        if not segments:
            raise ValueError("transcript contains no segments")
        return cls(segments, model.encode([s.text for s in segments], batch_size=16))

    def search(self, query: str, model, k: int = 5) -> list[dict]:
        if not query.strip() or k < 1:
            raise ValueError("query must be nonempty and k must be positive")
        embedding = normalize(model.encode([query]))
        if embedding.shape != (1, self.embeddings.shape[1]):
            raise ValueError("query embedding dimension differs from index")
        scores = self.embeddings @ embedding[0]
        indices = np.argsort(-scores, kind="stable")[:k]
        return [{"start": self.segments[i].start, "end": self.segments[i].end,
                 "text": self.segments[i].text, "score": float(scores[i])} for i in indices]

    def save(self, path: Path):
        np.save(path, self.embeddings, allow_pickle=False)

    @classmethod
    def load(cls, segments: Sequence[Segment], path: Path):
        return cls(segments, np.load(path, allow_pickle=False))
