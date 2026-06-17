#!/usr/bin/env python3
import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.ogmra_ws_model import _load_gold_rows, predict_rows, load_model_bundle, train_ogmra_ws  # noqa: E402
from annotation_modeling.schema import CORE_TASKS  # noqa: E402


MULTILABEL_TASKS = {
    "revised_population",
    "revised_topic",
    "revised_outcome",
    "revised_study_type",
    "revised_review_type",
    "other_diseases",
}
EXTRACTION_TASKS = {"num_studies", "num_participants", "date_of_last_lit"}


def _as_set(value):
    if not value:
        return set()
    if isinstance(value, list):
        return set(value)
    return {value}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run task-level error analysis for OGMRA-WS on a held-out split.")
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gold-repeats", type=int, default=5)
    parser.add_argument("--abstain-below", type=float, default=0.45)
    args = parser.parse_args()

    gold_rows = _load_gold_rows(args.gold_dataset)
    gold_train, gold_validation = train_test_split(gold_rows, test_size=args.holdout_fraction, random_state=args.seed)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "ogmra_ws.pkl"
        train_ogmra_ws(
            gold_dataset_path=args.gold_dataset,
            weak_dataset_path=args.weak_dataset,
            output_model_path=model_path,
            holdout_fraction=args.holdout_fraction,
            seed=args.seed,
            gold_repeats=args.gold_repeats,
        )
        bundle = load_model_bundle(model_path)

    prediction_inputs = []
    for index, row in enumerate(gold_validation, start=1):
        prediction_inputs.append(
            {
                "primary_id": index,
                "doi": row.get("doi"),
                "title": None,
                "abstract": None,
                "journal": (row.get("metadata") or {}).get("journal"),
                "year": (row.get("metadata") or {}).get("year"),
                "source": (row.get("metadata") or {}).get("source"),
                "input_text": row.get("input_text"),
            }
        )

    predictions = predict_rows(bundle, prediction_inputs, abstain_below=args.abstain_below)

    task_summary = {}
    task_examples = defaultdict(list)
    for task in CORE_TASKS:
        overpredicted = Counter()
        underpredicted = Counter()
        wrong_single = Counter()
        abstained = 0

        for gold_row, pred_row in zip(gold_validation, predictions):
            if pred_row["abstained"]:
                abstained += 1
                continue
            predicted_payload = pred_row.get("normalized_payload") or {}
            gold_value = (gold_row.get("labels") or {}).get(task.name)
            pred_value = predicted_payload.get(task.name)

            if task.name in EXTRACTION_TASKS:
                if gold_value != pred_value:
                    task_examples[task.name].append(
                        {
                            "doi": gold_row.get("doi"),
                            "input_text": (gold_row.get("input_text") or "")[:500],
                            "gold": gold_value,
                            "predicted": pred_value,
                        }
                    )
                continue

            if task.name in MULTILABEL_TASKS:
                gold_set = _as_set(gold_value)
                pred_set = _as_set(pred_value)
                fp = sorted(pred_set - gold_set)
                fn = sorted(gold_set - pred_set)
                for label in fp:
                    overpredicted[label] += 1
                for label in fn:
                    underpredicted[label] += 1
                if fp or fn:
                    task_examples[task.name].append(
                        {
                            "doi": gold_row.get("doi"),
                            "input_text": (gold_row.get("input_text") or "")[:500],
                            "gold": sorted(gold_set),
                            "predicted": sorted(pred_set),
                            "false_positive": fp,
                            "false_negative": fn,
                        }
                    )
            else:
                if gold_value != pred_value:
                    wrong_single[f"{gold_value} -> {pred_value}"] += 1
                    task_examples[task.name].append(
                        {
                            "doi": gold_row.get("doi"),
                            "input_text": (gold_row.get("input_text") or "")[:500],
                            "gold": gold_value,
                            "predicted": pred_value,
                        }
                    )

        task_summary[task.name] = {
            "abstained": abstained,
            "overpredicted_labels": overpredicted.most_common(15),
            "underpredicted_labels": underpredicted.most_common(15),
            "wrong_single_label_transitions": wrong_single.most_common(15),
            "example_count": len(task_examples[task.name]),
        }

    report = {
        "status": "success",
        "gold_dataset": args.gold_dataset,
        "weak_dataset": args.weak_dataset,
        "holdout_fraction": args.holdout_fraction,
        "seed": args.seed,
        "validation_examples": len(gold_validation),
        "task_summary": task_summary,
        "examples": task_examples,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
