from types import SimpleNamespace
import pytest
from chalktrace.transcript import Segment, transcribe, save_transcript, load_transcript


class FakeWhisper:
    def transcribe(self, path, beam_size):
        return iter([SimpleNamespace(start=1, end=3, text="  Gradient descent. "),
                     SimpleNamespace(start=3, end=4, text=" ")]), None


def test_transcript_round_trip(tmp_path):
    segments = transcribe(tmp_path / "lecture.mp4", model=FakeWhisper())
    assert segments == [Segment(1, 3, "Gradient descent.")]
    path = tmp_path / "transcript.json"
    save_transcript(segments, path)
    assert load_transcript(path) == segments


def test_invalid_segment():
    with pytest.raises(ValueError):
        Segment(4, 1, "bad")
