#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.fine_tuned_semantic import predict_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate semantic annotation predictions from the fine-tuned transformer component.")
    parser.add_argument("--model-dir", required=True, help="Fine-tuned semantic model directory.")
    parser.add_argument("--candidates", required=True, help="Candidate JSONL export from the application.")
    parser.add_argument("--output", required=True, help="Prediction JSONL output.")
    args = parser.parse_args()

    report = predict_dataset(
        model_dir=args.model_dir,
        candidates_path=args.candidates,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
