"""CLI for building and querying a single local lecture index."""
import argparse
import json
from pathlib import Path
from .keyframes import distinct_frames, save_keyframes
from .video import sample_frames
from .transcript import transcribe, save_transcript, load_transcript
from .search import TranscriptIndex

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def embedding_model(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    frames = sub.add_parser("frames", help="extract changed frames only")
    frames.add_argument("video", type=Path)
    frames.add_argument("output", type=Path)
    frames.add_argument("--interval", type=float, default=2.0)
    frames.add_argument("--threshold", type=float, default=0.015)
    build = sub.add_parser("index", help="transcribe and index lecture speech")
    build.add_argument("video", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--whisper-model", default="base")
    search = sub.add_parser("search", help="query an existing transcript index")
    search.add_argument("output", type=Path)
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    if args.command == "frames":
        records = save_keyframes(distinct_frames(sample_frames(args.video, args.interval),
                                                args.threshold), args.output)
        print(f"Saved {len(records)} keyframes to {args.output}")
    elif args.command == "index":
        # Refuse to overwrite an existing index or leave mismatched data behind.
        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output / name).exists() for name in
               ("transcript.json", "embeddings.npy", "metadata.json")):
            parser.error("index files already exist; choose a fresh output directory")
        segments = transcribe(args.video, args.whisper_model)
        index = TranscriptIndex.build(segments, embedding_model(MODEL_NAME))
        save_transcript(segments, args.output / "transcript.json")
        index.save(args.output / "embeddings.npy")
        (args.output / "metadata.json").write_text(json.dumps({"model": MODEL_NAME,
            "segments": len(segments), "source": args.video.name}), encoding="utf-8")
        print(f"Indexed {len(segments)} segments")
    else:
        metadata = json.loads((args.output / "metadata.json").read_text(encoding="utf-8"))
        segments = load_transcript(args.output / "transcript.json")
        index = TranscriptIndex.load(segments, args.output / "embeddings.npy")
        results = index.search(args.query, embedding_model(metadata["model"]), args.top_k)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
