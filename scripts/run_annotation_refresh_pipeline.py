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

from annotation_modeling.annotation_refresh_pipeline import run_annotation_refresh_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full post-annotation refresh pipeline: validate, refresh gold, and optionally build the production bundle.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--existing-gold", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--merge-strategy", choices=("update", "skip"), default="update")
    parser.add_argument("--allow-missing-text", action="store_true")
    parser.add_argument("--skip-production-bundle", action="store_true")
    parser.add_argument("--weak-dataset")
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
    parser.add_argument("--text-mode", choices=("auto", "title_abstract", "resolved_text", "hybrid_review_focused"), default="auto")
    parser.add_argument("--max-input-chars", type=int, default=2500)
    parser.add_argument("--max-evidence-snippets", type=int, default=8)
    args = parser.parse_args()

    bundle_training_config = {
        "holdout_fraction": args.holdout_fraction,
        "seed": args.seed,
        "gold_repeats": args.gold_repeats,
        "backbone": args.backbone,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "max_steps": args.max_steps,
        "local_files_only": args.local_files_only,
        "use_peft": not args.disable_peft,
        "max_weak_to_gold_ratio": args.max_weak_to_gold_ratio,
        "max_weak_examples_per_task": args.max_weak_examples_per_task,
        "min_weak_task_confidence": args.min_weak_task_confidence,
    }

    manifest = run_annotation_refresh_pipeline(
        annotations_path=args.annotations,
        texts_path=args.texts,
        existing_gold_path=args.existing_gold,
        output_root=args.output_root,
        merge_strategy=args.merge_strategy,
        fail_on_missing_text=not args.allow_missing_text,
        skip_production_bundle=args.skip_production_bundle,
        weak_dataset_path=args.weak_dataset,
        bundle_training_config=bundle_training_config,
        text_mode=args.text_mode,
        max_input_chars=args.max_input_chars,
        max_evidence_snippets=args.max_evidence_snippets,
    )
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
