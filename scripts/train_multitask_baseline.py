#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.baseline_model import train_baseline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a first multitask sklearn baseline on gold JSONL.")
    parser.add_argument("--dataset", required=True, help="Prepared gold JSONL dataset.")
    parser.add_argument("--output-model", required=True, help="Output pickle model artifact path.")
    parser.add_argument("--holdout-fraction", type=float, default=0.2, help="Holdout fraction for baseline evaluation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    report = train_baseline(
        dataset_path=args.dataset,
        output_model_path=args.output_model,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
