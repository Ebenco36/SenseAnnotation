#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.baseline_model import predict_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate production-contract predictions from a trained multitask baseline.")
    parser.add_argument("--model", required=True, help="Pickle model artifact from train_multitask_baseline.py.")
    parser.add_argument("--candidates", required=True, help="Candidate JSONL export from the application.")
    parser.add_argument("--output", required=True, help="Prediction JSONL output.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Per-label threshold for multilabel tasks.")
    parser.add_argument("--abstain-below", type=float, default=0.4, help="Overall confidence threshold below which the model abstains.")
    args = parser.parse_args()

    report = predict_dataset(
        model_path=args.model,
        candidates_path=args.candidates,
        output_path=args.output,
        threshold=args.threshold,
        abstain_below=args.abstain_below,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
