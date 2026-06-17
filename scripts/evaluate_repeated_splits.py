#!/usr/bin/env python3
import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.baseline_model import train_baseline  # noqa: E402
from annotation_modeling.ogmra_ws_model import train_ogmra_ws  # noqa: E402


def _collect_metric(reports, model_name, task_name, metric_name):
    values = []
    for report in reports:
        task_metrics = report["metrics"].get(task_name) or {}
        value = task_metrics.get(metric_name)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _summarize(values):
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run repeated-split evaluation for the plain baseline and OGMRA-WS.")
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--gold-repeats", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42)
    args = parser.parse_args()

    baseline_reports = []
    ogmra_reports = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        for offset in range(args.repeats):
            seed = args.seed_start + offset
            baseline_path = tmpdir / f"baseline_{seed}.pkl"
            ogmra_path = tmpdir / f"ogmra_{seed}.pkl"

            baseline_reports.append(
                train_baseline(
                    dataset_path=args.gold_dataset,
                    output_model_path=baseline_path,
                    holdout_fraction=args.holdout_fraction,
                    seed=seed,
                )
            )
            ogmra_reports.append(
                train_ogmra_ws(
                    gold_dataset_path=args.gold_dataset,
                    weak_dataset_path=args.weak_dataset,
                    output_model_path=ogmra_path,
                    holdout_fraction=args.holdout_fraction,
                    seed=seed,
                    gold_repeats=args.gold_repeats,
                )
            )

    comparison = {}
    metric_specs = {
        "disease": ["accuracy", "macro_f1"],
        "revised_population": ["micro_f1", "macro_f1"],
        "revised_topic": ["micro_f1", "macro_f1"],
        "revised_outcome": ["micro_f1", "macro_f1"],
        "revised_study_type": ["micro_f1", "macro_f1"],
        "revised_review_type": ["micro_f1", "macro_f1"],
        "other_diseases": ["micro_f1", "macro_f1"],
        "num_studies": ["exact_match", "non_null_prediction_rate"],
        "num_participants": ["exact_match", "non_null_prediction_rate"],
        "date_of_last_lit": ["exact_match", "non_null_prediction_rate"],
    }
    for task_name, metric_names in metric_specs.items():
        comparison[task_name] = {}
        for metric_name in metric_names:
            baseline_values = _collect_metric(baseline_reports, "baseline", task_name, metric_name)
            ogmra_values = _collect_metric(ogmra_reports, "ogmra_ws", task_name, metric_name)
            comparison[task_name][metric_name] = {
                "baseline": _summarize(baseline_values),
                "ogmra_ws": _summarize(ogmra_values),
            }

    report = {
        "status": "success",
        "gold_dataset": args.gold_dataset,
        "weak_dataset": args.weak_dataset,
        "repeats": args.repeats,
        "holdout_fraction": args.holdout_fraction,
        "gold_repeats": args.gold_repeats,
        "comparison": comparison,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
