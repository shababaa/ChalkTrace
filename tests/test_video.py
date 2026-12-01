from pathlib import Path
import cv2
import numpy as np
import pytest
from chalktrace.video import sample_frames


def test_samples_video(tmp_path):
    path = tmp_path / "lecture.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG encoder unavailable")
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 5, dtype=np.uint8))
    writer.release()
    frames = list(sample_frames(path, 1))
    assert [f.timestamp for f in frames] == [0, 1, 2]
    assert frames[0].image.shape == (48, 64, 3)


def test_invalid_interval():
    with pytest.raises(ValueError):
        list(sample_frames(Path("unused"), 0))
