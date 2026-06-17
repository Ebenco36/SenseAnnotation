#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.heterogeneous_finetuned_annotator import train_heterogeneous_finetuned_annotator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the heterogeneous production annotator with a fine-tuned semantic component.")
    parser.add_argument("--gold-dataset", required=True, help="Prepared gold JSONL dataset.")
    parser.add_argument("--output-model-dir", required=True, help="Output model directory.")
    parser.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext", help="Pretrained backbone identifier or local path.")
    parser.add_argument("--weak-dataset", default=None, help="Optional weak-label JSONL dataset.")
    parser.add_argument("--holdout-fraction", type=float, default=0.25, help="Gold holdout fraction for evaluation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--gold-repeats", type=int, default=3, help="Relative weighting for gold examples in training.")
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device training batch size.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Gradient accumulation steps (effective batch = batch-size × this).")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--max-length", type=int, default=384, help="Max token length.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max train steps.")
    parser.add_argument("--allow-network", action="store_true", help="Allow backbone/model resolution beyond the local Hugging Face cache.")
    parser.add_argument("--disable-peft", action="store_true", help="Disable adapter-based fine-tuning and save full task models instead.")
    parser.add_argument("--max-weak-to-gold-ratio", type=float, default=None, help="Optional cap on weak examples per task relative to repeated gold examples.")
    parser.add_argument("--max-weak-examples-per-task", type=int, default=None, help="Optional hard cap on weak examples per task.")
    parser.add_argument("--min-weak-task-confidence", type=float, default=None, help="Optional minimum task confidence required for a weak label to be used.")
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of semantic tasks to train.")
    args = parser.parse_args()

    report = train_heterogeneous_finetuned_annotator(
        gold_dataset_path=args.gold_dataset,
        output_model_dir=args.output_model_dir,
        backbone=args.backbone,
        weak_dataset_path=args.weak_dataset,
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
        gold_repeats=args.gold_repeats,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        max_steps=args.max_steps,
        local_files_only=not args.allow_network,
        tasks=args.tasks,
        use_peft=not args.disable_peft,
        max_weak_to_gold_ratio=args.max_weak_to_gold_ratio,
        max_weak_examples_per_task=args.max_weak_examples_per_task,
        min_weak_task_confidence=args.min_weak_task_confidence,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
