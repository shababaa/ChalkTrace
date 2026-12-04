import json
import numpy as np
from chalktrace import cli
from chalktrace.transcript import Segment


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1, 0] if "gradient" in t else [0, 1] for t in texts])


def test_cli_roundtrip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "transcribe", lambda *args: [Segment(0, 1, "gradient descent")])
    monkeypatch.setattr(cli, "embedding_model", lambda name: FakeModel())
    output = tmp_path / "index"
    cli.main(["index", "lecture.mp4", str(output)])
    capsys.readouterr()
    cli.main(["search", str(output), "gradient"])
    assert json.loads(capsys.readouterr().out)[0]["start"] == 0
