"""Retain visually changed frames using downsampled grayscale differences."""
from pathlib import Path
from typing import Iterable, Iterator
import json

import cv2
import numpy as np
from .video import Frame


def fingerprint(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (128, 96), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def distinct_frames(frames: Iterable[Frame], threshold: float = 0.015) -> Iterator[Frame]:
    """Compare against the last retained frame so incremental edits accumulate."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    previous = None
    for frame in frames:
        current = fingerprint(frame.image)
        if previous is None or np.mean(np.abs(current - previous)) >= threshold:
            yield frame
            previous = current


def save_keyframes(frames: Iterable[Frame], destination: Path) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for index, frame in enumerate(frames):
        name = f"frame_{index:06d}.jpg"
        if not cv2.imwrite(str(destination / name), frame.image):
            raise OSError(f"could not write {name}")
        records.append({"timestamp": frame.timestamp, "image": name})
    (destination / "keyframes.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
