#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.heterogeneous_annotator import train_heterogeneous_annotator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the heterogeneous production annotator with separate semantic and extraction components.")
    parser.add_argument("--gold-dataset", required=True, help="Prepared gold JSONL dataset.")
    parser.add_argument("--weak-dataset", required=True, help="Weak-label JSONL dataset.")
    parser.add_argument("--output-model", required=True, help="Output pickle model artifact path.")
    parser.add_argument("--holdout-fraction", type=float, default=0.25, help="Gold holdout fraction for evaluation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--gold-repeats", type=int, default=5, help="Relative weighting for gold examples in training.")
    args = parser.parse_args()

    report = train_heterogeneous_annotator(
        gold_dataset_path=args.gold_dataset,
        weak_dataset_path=args.weak_dataset,
        output_model_path=args.output_model,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        gold_repeats=args.gold_repeats,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
