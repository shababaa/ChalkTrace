"""Local speech-to-text and timestamp-preserving transcript storage."""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
import json
import math


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str

    def __post_init__(self):
        if not all(math.isfinite(t) for t in (self.start, self.end)) or not 0 <= self.start <= self.end:
            raise ValueError("invalid segment timestamps")
        if not self.text.strip():
            raise ValueError("empty segment")


def transcribe(path: Path, model_name: str = "base", *, model=None) -> list[Segment]:
    if model is None:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(path), beam_size=1)
    return [Segment(float(s.start), float(s.end), s.text.strip())
            for s in segments if s.text.strip()]


def save_transcript(segments: Iterable[Segment], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(s) for s in segments], indent=2), encoding="utf-8")


def load_transcript(path: Path) -> list[Segment]:
    return [Segment(**s) for s in json.loads(path.read_text(encoding="utf-8"))]
