#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.production_bundle import build_production_model_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and package the production annotation model (PubMedBERT + LoRA, sliding window)."
    )
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gold-repeats", type=int, default=5)
    parser.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--disable-peft", action="store_true")
    parser.add_argument("--max-weak-to-gold-ratio", type=float, default=None)
    parser.add_argument("--max-weak-examples-per-task", type=int, default=None)
    parser.add_argument("--min-weak-task-confidence", type=float, default=None)
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        help="Subset of tasks to train (default: all 7 semantic tasks)."
    )
    args = parser.parse_args()

    report = build_production_model_bundle(
        gold_dataset_path=args.gold_dataset,
        weak_dataset_path=args.weak_dataset,
        output_dir=args.output_dir,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        gold_repeats=args.gold_repeats,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        max_steps=args.max_steps,
        local_files_only=args.local_files_only,
        use_peft=not args.disable_peft,
        max_weak_to_gold_ratio=args.max_weak_to_gold_ratio,
        max_weak_examples_per_task=args.max_weak_examples_per_task,
        min_weak_task_confidence=args.min_weak_task_confidence,
        tasks=args.tasks,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
