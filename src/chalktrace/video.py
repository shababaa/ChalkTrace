"""Sample video frames at approximate, frame-aligned timestamps."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    timestamp: float
    image: np.ndarray


def sample_frames(path: Path, interval: float = 2.0) -> Iterator[Frame]:
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be finite and positive")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video has no usable frame rate")
        stride = max(1, round(interval * fps))
        index = 0
        while capture.grab():
            if index % stride == 0:
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"failed to decode frame {index}")
                yield Frame(index / fps, image)
            index += 1
    finally:
        capture.release()
