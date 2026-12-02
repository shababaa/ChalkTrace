import json
import numpy as np
import pytest
from chalktrace.keyframes import distinct_frames, save_keyframes
from chalktrace.video import Frame


def test_dedup_accumulates_changes(tmp_path):
    frames = [Frame(i, np.full((48, 64, 3), x, dtype=np.uint8))
              for i, x in enumerate([0, 2, 4, 4, 40])]
    retained = list(distinct_frames(frames, 0.01))
    assert [f.timestamp for f in retained] == [0, 2, 4]
    records = save_keyframes(retained, tmp_path)
    assert records == json.loads((tmp_path / "keyframes.json").read_text())
    assert all((tmp_path / r["image"]).is_file() for r in records)


def test_empty_frames():
    assert list(distinct_frames([])) == []
    with pytest.raises(ValueError):
        list(distinct_frames([], 0))
