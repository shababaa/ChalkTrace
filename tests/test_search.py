import numpy as np
import pytest
from chalktrace.search import TranscriptIndex
from chalktrace.transcript import Segment


class FakeEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[1, 0] if "gradient" in t else [0, 1] for t in texts])


def test_rank_and_reload(tmp_path):
    segments = [Segment(0, 10, "database indexes"), Segment(10, 20, "gradient descent")]
    model = FakeEncoder()
    index = TranscriptIndex.build(segments, model)
    path = tmp_path / "embeddings.npy"
    index.save(path)
    result = TranscriptIndex.load(segments, path).search("gradient", model, k=1)
    assert result == [{"start": 10, "end": 20, "text": "gradient descent", "score": 1.0}]


def test_invalid_embeddings():
    with pytest.raises(ValueError):
        TranscriptIndex([Segment(0, 1, "a")], np.zeros((1, 2)))
