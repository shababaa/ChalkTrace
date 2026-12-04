# ChalkTrace

Local lecture search for students who need to find an explanation or a board derivation without scrubbing through an entire recording.

This repository is an early-stage prototype. The initial five milestones were scaffolded on December 4, 2026; their author dates represent a reconstructed development sequence, not evidence of work performed on those dates. Committer dates record the actual creation time.

## Scope

- Sample lecture video frames and retain visually distinct frames.
- Transcribe speech with timestamps and index it for semantic retrieval.
- Future: visual embeddings, multimodal fusion, inference optimization and evaluation.

Use only lecture recordings you have permission to process. Recordings and model outputs stay local and are excluded from version control.

## Quick start

Python 3.11 or 3.12 is recommended. In a virtual environment:

```sh
pip install -e '.[ml,dev]'
chalktrace frames lecture.mp4 artifacts/lecture/frames --interval 2
chalktrace index lecture.mp4 artifacts/lecture/speech
chalktrace search artifacts/lecture/speech "why does gradient descent overshoot?"
pytest -q
```

On first use, pretrained Whisper and Sentence Transformer weights may be downloaded. After the weights are cached, processing runs locally on CPU. The `frames` command saves JPEGs and a timestamp manifest. The `index` command stores timestamped speech, normalized embeddings and model metadata. Search currently ranks speech only and returns JSON with timestamps and cosine scores.

## Current state

- [x] Video decoding and periodic frame sampling (constant-frame-rate assumption)
- [x] Change-aware keyframe filtering using grayscale pixel differences
- [x] Local Whisper transcription adapter (INT8 CPU backend)
- [x] Exact cosine similarity transcript retrieval and CLI
- [ ] Visual embeddings and handwriting/OCR evaluation
- [ ] Temporal alignment and visual/speech score fusion
- [ ] Adaptive inference batching and ONNX benchmarks
- [ ] Retrieval quality evaluation on labelled lecture queries
- [ ] Student-facing timestamp playback interface

## Limitations

The change detector is a simple baseline: small handwriting edits can fall below the threshold, and camera motion can trigger unnecessary frames. Video timestamps assume constant frame rate. The transcript search is not yet multimodal; it cannot retrieve purely visual derivations. Index files must be kept together and currently represent one lecture. No claims about speedups or retrieval quality have been measured. Tests use synthetic video and mock model adapters; real pretrained model execution requires a separate integration run with permitted lecture content.
