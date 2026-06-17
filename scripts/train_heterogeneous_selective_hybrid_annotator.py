#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.heterogeneous_selective_hybrid_annotator import train_heterogeneous_selective_hybrid_annotator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a heterogeneous selective hybrid annotator.")
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output-model-dir", required=True)
    parser.add_argument("--routed-tasks", nargs="+", default=["revised_outcome"])
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gold-repeats", type=int, default=5)
    parser.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--disable-peft", action="store_true")
    parser.add_argument("--max-weak-to-gold-ratio", type=float, default=None)
    parser.add_argument("--max-weak-examples-per-task", type=int, default=None)
    parser.add_argument("--min-weak-task-confidence", type=float, default=None)
    args = parser.parse_args()

    report = train_heterogeneous_selective_hybrid_annotator(
        gold_dataset_path=args.gold_dataset,
        weak_dataset_path=args.weak_dataset,
        output_model_dir=args.output_model_dir,
        routed_tasks=args.routed_tasks,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        gold_repeats=args.gold_repeats,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        max_steps=args.max_steps,
        local_files_only=args.local_files_only,
        use_peft=not args.disable_peft,
        max_weak_to_gold_ratio=args.max_weak_to_gold_ratio,
        max_weak_examples_per_task=args.max_weak_examples_per_task,
        min_weak_task_confidence=args.min_weak_task_confidence,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
