#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.io_utils import load_jsonl, write_jsonl  # noqa: E402
from annotation_modeling.selective_hybrid_semantic import load_model_bundle, predict_rows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run inference with a selective hybrid semantic annotator.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--abstain-below", type=float, default=0.45)
    args = parser.parse_args()

    bundle = load_model_bundle(args.model_dir)
    candidates = load_jsonl(args.candidates)
    predictions = predict_rows(bundle, candidates, abstain_below=args.abstain_below)
    write_jsonl(args.output, predictions)
    print(
        json.dumps(
            {
                "status": "success",
                "model_dir": args.model_dir,
                "candidates": args.candidates,
                "output": args.output,
                "processed": len(predictions),
                "abstained": sum(1 for row in predictions if row["abstained"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
