#!/usr/bin/env python3
"""
evaluate_on_gold.py
───────────────────
Evaluate a trained heterogeneous annotator against the 50 hand-annotated gold
examples and produce a structured per-task metrics report.

Usage:
    cd /Users/awotoroebenezer/Desktop/SenseAnnotation
    python scripts/evaluate_on_gold.py \\
        --model-dir outputs/models/longformer_v1_20260613_120000 \\
        --gold      /path/to/annotation_gold_my50.jsonl \\
        --output    outputs/eval/gold_eval_longformer_v1.json

Optional: compare two models side-by-side:
    python scripts/evaluate_on_gold.py \\
        --model-dir outputs/models/longformer_v1_xxx \\
        --compare   outputs/models/longformer_v1_yyy \\
        --gold      /path/to/annotation_gold_my50.jsonl

Metrics computed per task:
  • Single-label (disease): accuracy, macro-F1
  • Multi-label  (population, topic, etc.): micro-F1, macro-F1, sample-Jaccard
  • Extraction   (num_studies, num_participants): exact-match, ±10% numeric match
  • Extraction   (date_of_last_lit): normalised exact-match

Exit codes: 0 = success, 1 = error
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC  = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.app.field_mapping import clean_payload            # noqa: E402
from annotation_modeling.heterogeneous_finetuned_annotator import (        # noqa: E402
    load_model_bundle,
    predict_rows,
)


# ── Task catalogue ────────────────────────────────────────────────────────────

SINGLE_LABEL_TASKS  = ["disease"]
MULTI_LABEL_TASKS   = [
    "revised_population", "revised_topic", "revised_outcome",
    "revised_study_type", "revised_review_type", "other_diseases",
]
NUMERIC_EXTRACT_TASKS = ["num_studies", "num_participants"]
DATE_EXTRACT_TASKS    = ["date_of_last_lit"]
ALL_TASKS = (
    SINGLE_LABEL_TASKS
    + MULTI_LABEL_TASKS
    + NUMERIC_EXTRACT_TASKS
    + DATE_EXTRACT_TASKS
)

# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a trained annotation model on the gold-50 test set.")
    p.add_argument("--model-dir",  required=True, help="Trained model directory (heterogeneous_finetuned_annotator).")
    p.add_argument("--gold",       required=True, help="Gold-annotated JSONL file (annotation_gold_my50.jsonl).")
    p.add_argument("--output",     default=None,  help="JSON report output path (default: auto).")
    p.add_argument("--compare",    default=None,  help="Optional second model directory for side-by-side comparison.")
    p.add_argument("--abstain-below", type=float, default=0.45, help="Confidence threshold for abstaining. Default: 0.45.")
    p.add_argument("--no-qa",      action="store_true", help="Disable QA extraction (regex-only) during eval.")
    return p.parse_args(argv)


# ── Gold loading ──────────────────────────────────────────────────────────────

def load_gold(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # Normalise: map example_id → primary_id for predict_rows compatibility
            if "primary_id" not in r and "example_id" in r:
                r["primary_id"] = r["example_id"]
            rows.append(r)
    return rows


# ── Prediction → flat label dict (using internal revised_* names) ─────────────

def _prediction_to_label_dict(pred: dict) -> dict[str, Any]:
    """Extract the normalised payload from a predict_rows() output."""
    return dict(pred.get("normalized_payload") or {})


# ── Per-task metric functions ─────────────────────────────────────────────────

def _exact_str(pred: Any, gold: Any) -> bool:
    return str(pred or "").strip().lower() == str(gold or "").strip().lower()


def _normalise_num(value: Any) -> int | None:
    """Convert '1,234' or 1234 → int."""
    try:
        return int(str(value).replace(",", "").replace(".", "").strip())
    except (ValueError, TypeError):
        return None


def _near_match_num(pred: Any, gold: Any, tolerance: float = 0.10) -> bool:
    p, g = _normalise_num(pred), _normalise_num(gold)
    if p is None or g is None:
        return False
    if g == 0:
        return p == 0
    return abs(p - g) / abs(g) <= tolerance


MONTH_MAP = {
    m.lower(): str(i).zfill(2) for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june",
         "july", "august", "september", "october", "november", "december"], 1
    )
}

def _normalise_date(value: Any) -> str:
    """Normalise free-text date to YYYY-MM or YYYY for comparison."""
    raw = str(value or "").strip()
    # Already ISO: 2022-03, 2022-03-15
    if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", raw):
        return raw[:7]
    # "March 2022", "March 2022", "mar 2022"
    m = re.search(r"([a-zA-Z]+)\s+(\d{4})", raw)
    if m:
        month = MONTH_MAP.get(m.group(1).lower())
        if month:
            return f"{m.group(2)}-{month}"
    # bare year
    m = re.fullmatch(r"\d{4}", raw)
    if m:
        return raw
    return raw.lower()


def _set_metrics(pred_sets: list[set], gold_sets: list[set]) -> dict[str, float]:
    """Compute micro-F1, macro-F1, and mean Jaccard over paired label sets."""
    tp_total = fp_total = fn_total = 0
    jaccard_vals: list[float] = []
    per_example_f1: list[float] = []

    for pred, gold in zip(pred_sets, gold_sets):
        tp = len(pred & gold)
        fp = len(pred - gold)
        fn = len(gold - pred)
        tp_total += tp
        fp_total += fp
        fn_total += fn

        denom_j = len(pred | gold)
        jaccard_vals.append(tp / denom_j if denom_j > 0 else 1.0)

        prec  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec   = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1    = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_example_f1.append(f1)

    prec_micro = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    rec_micro  = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    micro_f1   = 2 * prec_micro * rec_micro / (prec_micro + rec_micro) if (prec_micro + rec_micro) > 0 else 0.0
    macro_f1   = sum(per_example_f1) / len(per_example_f1) if per_example_f1 else 0.0
    jaccard    = sum(jaccard_vals) / len(jaccard_vals) if jaccard_vals else 0.0

    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "jaccard":  round(jaccard, 4),
    }


# ── Main evaluation function ──────────────────────────────────────────────────

def evaluate(
    model_dir: str | Path,
    gold_rows: list[dict],
    *,
    abstain_below: float = 0.45,
) -> dict[str, Any]:
    """Load model, run predictions, compute all metrics. Returns metrics dict."""
    print(f"  Loading model: {model_dir}", flush=True)
    bundle = load_model_bundle(model_dir)
    backbone = bundle.get("backbone", "unknown")
    print(f"  Backbone: {backbone}", flush=True)

    # Build input rows for predict_rows()
    input_rows = []
    for r in gold_rows:
        input_rows.append({
            "primary_id": r.get("primary_id") or r.get("example_id"),
            "doi":        r.get("doi"),
            "title":      r.get("metadata", {}).get("title") if isinstance(r.get("metadata"), dict) else None,
            "abstract":   r.get("metadata", {}).get("abstract") if isinstance(r.get("metadata"), dict) else None,
            "input_text": r.get("input_text", ""),
        })

    print(f"  Predicting {len(input_rows)} examples …", flush=True)
    predictions = predict_rows(bundle, input_rows, abstain_below=abstain_below)

    predicted_count = sum(1 for p in predictions if not p["abstained"])
    abstained_count = len(predictions) - predicted_count
    print(f"  Predicted: {predicted_count}  Abstained: {abstained_count}", flush=True)

    task_metrics: dict[str, Any] = {}

    # ── Single-label tasks ────────────────────────────────────────────────────
    for task in SINGLE_LABEL_TASKS:
        golds, preds = [], []
        for gold_row, pred in zip(gold_rows, predictions):
            gold_val = (gold_row.get("labels") or {}).get(task)
            pred_val = _prediction_to_label_dict(pred).get(task)
            if gold_val:
                golds.append(str(gold_val).strip().lower())
                preds.append(str(pred_val or "").strip().lower() if pred_val else "__abstained__")

        if not golds:
            task_metrics[task] = {"status": "no_gold_labels"}
            continue

        correct = sum(1 for g, p in zip(golds, preds) if g == p)
        accuracy = correct / len(golds)

        # Macro-F1: iterate over gold label classes
        classes = sorted(set(golds))
        f1_vals = []
        for cls in classes:
            tp = sum(1 for g, p in zip(golds, preds) if g == cls and p == cls)
            fp = sum(1 for g, p in zip(golds, preds) if g != cls and p == cls)
            fn = sum(1 for g, p in zip(golds, preds) if g == cls and p != cls)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1_vals.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
        macro_f1 = sum(f1_vals) / len(f1_vals) if f1_vals else 0.0

        # Error breakdown: most common misclassifications
        errors: dict[tuple, int] = {}
        for g, p in zip(golds, preds):
            if g != p:
                errors[(g, p)] = errors.get((g, p), 0) + 1
        top_errors = sorted(errors.items(), key=lambda x: -x[1])[:5]

        task_metrics[task] = {
            "type":      "single_label",
            "examples":  len(golds),
            "correct":   correct,
            "accuracy":  round(accuracy, 4),
            "macro_f1":  round(macro_f1, 4),
            "top_errors": [{"gold": g, "pred": p, "count": c} for (g, p), c in top_errors],
        }

    # ── Multi-label tasks ─────────────────────────────────────────────────────
    for task in MULTI_LABEL_TASKS:
        pred_sets: list[set] = []
        gold_sets: list[set] = []
        for gold_row, pred in zip(gold_rows, predictions):
            gold_val = (gold_row.get("labels") or {}).get(task) or []
            pred_val = _prediction_to_label_dict(pred).get(task) or []
            gold_sets.append({str(v).strip().lower() for v in gold_val if v})
            pred_sets.append({str(v).strip().lower() for v in pred_val if v})

        metrics = _set_metrics(pred_sets, gold_sets)
        # Coverage: fraction of examples where model predicted anything
        predicted_anything = sum(1 for s in pred_sets if s)
        task_metrics[task] = {
            "type":        "multi_label",
            "examples":    len(gold_rows),
            "coverage":    round(predicted_anything / len(gold_rows), 4),
            **metrics,
        }

    # ── Numeric extraction tasks ──────────────────────────────────────────────
    for task in NUMERIC_EXTRACT_TASKS:
        exact = near = skipped = predicted = 0
        for gold_row, pred in zip(gold_rows, predictions):
            gold_val = (gold_row.get("labels") or {}).get(task)
            pred_val = _prediction_to_label_dict(pred).get(task)
            if gold_val is None:
                skipped += 1
                continue
            if pred_val is None:
                continue
            predicted += 1
            if _normalise_num(pred_val) == _normalise_num(gold_val):
                exact += 1
            if _near_match_num(pred_val, gold_val):
                near += 1

        total_with_gold = len(gold_rows) - skipped
        task_metrics[task] = {
            "type":               "numeric_extraction",
            "examples_with_gold": total_with_gold,
            "predicted":          predicted,
            "coverage":           round(predicted / total_with_gold, 4) if total_with_gold else 0.0,
            "exact_match":        round(exact / total_with_gold, 4) if total_with_gold else 0.0,
            "near_match_10pct":   round(near  / total_with_gold, 4) if total_with_gold else 0.0,
        }

    # ── Date extraction task ──────────────────────────────────────────────────
    for task in DATE_EXTRACT_TASKS:
        exact = skipped = predicted = 0
        for gold_row, pred in zip(gold_rows, predictions):
            gold_val = (gold_row.get("labels") or {}).get(task)
            pred_val = _prediction_to_label_dict(pred).get(task)
            if not gold_val:
                skipped += 1
                continue
            if not pred_val:
                continue
            predicted += 1
            if _normalise_date(pred_val) == _normalise_date(gold_val):
                exact += 1

        total_with_gold = len(gold_rows) - skipped
        task_metrics[task] = {
            "type":               "date_extraction",
            "examples_with_gold": total_with_gold,
            "predicted":          predicted,
            "coverage":           round(predicted / total_with_gold, 4) if total_with_gold else 0.0,
            "exact_match":        round(exact / total_with_gold, 4) if total_with_gold else 0.0,
        }

    # ── Overall summary ───────────────────────────────────────────────────────
    semantic_f1_vals = []
    for task in SINGLE_LABEL_TASKS:
        if "macro_f1" in task_metrics.get(task, {}):
            semantic_f1_vals.append(task_metrics[task]["macro_f1"])
    for task in MULTI_LABEL_TASKS:
        if "micro_f1" in task_metrics.get(task, {}):
            semantic_f1_vals.append(task_metrics[task]["micro_f1"])

    return {
        "model_dir":        str(model_dir),
        "backbone":         backbone,
        "evaluated_at":     datetime.utcnow().isoformat() + "Z",
        "gold_examples":    len(gold_rows),
        "abstain_below":    abstain_below,
        "overall": {
            "predicted":     predicted_count,
            "abstained":     abstained_count,
            "abstain_rate":  round(abstained_count / len(gold_rows), 4),
            "mean_semantic_f1": round(
                sum(semantic_f1_vals) / len(semantic_f1_vals), 4
            ) if semantic_f1_vals else None,
        },
        "tasks": task_metrics,
    }


# ── Console table ─────────────────────────────────────────────────────────────

def _print_table(report: dict, label: str = "") -> None:
    header = f"\n{'─'*60}\n  {label or Path(report['model_dir']).name}\n  backbone: {report['backbone']}\n{'─'*60}"
    print(header)
    overall = report["overall"]
    print(
        f"  Examples : {report['gold_examples']}   "
        f"Predicted: {overall['predicted']}   "
        f"Abstained: {overall['abstained']}  "
        f"({overall['abstain_rate']*100:.1f}%)"
    )
    if overall.get("mean_semantic_f1") is not None:
        print(f"  Mean semantic F1 : {overall['mean_semantic_f1']:.4f}")
    print()
    print(f"  {'Task':<34} {'Type':<14} {'Primary metric'}")
    print(f"  {'─'*34} {'─'*14} {'─'*20}")
    for task, m in report["tasks"].items():
        if m.get("status") == "no_gold_labels":
            print(f"  {task:<34} {'—':<14} (no gold labels)")
            continue
        ttype = m.get("type", "")
        if ttype == "single_label":
            metric = f"acc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}"
        elif ttype == "multi_label":
            metric = f"microF1={m['micro_f1']:.3f}  macroF1={m['macro_f1']:.3f}  J={m['jaccard']:.3f}"
        elif ttype == "numeric_extraction":
            metric = f"exact={m['exact_match']:.3f}  ±10%={m['near_match_10pct']:.3f}  cov={m['coverage']:.3f}"
        elif ttype == "date_extraction":
            metric = f"exact={m['exact_match']:.3f}  cov={m['coverage']:.3f}"
        elif ttype == "quality_assessment":
            metric = f"acc={m.get('accuracy', 0):.3f}"
        else:
            metric = str(m)
        print(f"  {task:<34} {ttype:<14} {metric}")
    print()


def _compare_table(report_a: dict, report_b: dict) -> None:
    """Print a delta table: model_b minus model_a for each task/metric."""
    print(f"\n{'─'*70}")
    print(f"  COMPARISON")
    print(f"  A = {Path(report_a['model_dir']).name}")
    print(f"  B = {Path(report_b['model_dir']).name}")
    print(f"{'─'*70}")
    print(f"  {'Task':<34} {'Metric':<20} {'A':>7}  {'B':>7}  {'Δ':>7}")
    print(f"  {'─'*34} {'─'*20} {'─'*7}  {'─'*7}  {'─'*7}")

    COMPARISONS: list[tuple[str, str]] = [
        ("disease",             "macro_f1"),
        ("revised_population",  "micro_f1"),
        ("revised_topic",       "micro_f1"),
        ("revised_outcome",     "micro_f1"),
        ("revised_study_type",  "micro_f1"),
        ("revised_review_type", "micro_f1"),
        ("num_studies",         "exact_match"),
        ("num_participants",    "exact_match"),
        ("date_of_last_lit",    "exact_match"),
    ]
    for task, metric in COMPARISONS:
        ma = report_a["tasks"].get(task, {}).get(metric)
        mb = report_b["tasks"].get(task, {}).get(metric)
        if ma is None or mb is None:
            continue
        delta = mb - ma
        sign = "+" if delta >= 0 else ""
        print(f"  {task:<34} {metric:<20} {ma:>7.4f}  {mb:>7.4f}  {sign}{delta:>6.4f}")
    print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    args = parse_args(argv)

    gold_path = Path(args.gold)
    if not gold_path.exists():
        print(f"ERROR: Gold file not found: {gold_path}", file=sys.stderr)
        return 1

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        print(f"ERROR: Model directory not found: {model_dir}", file=sys.stderr)
        return 1

    print(f"Loading gold examples from {gold_path} …", flush=True)
    gold_rows = load_gold(gold_path)
    print(f"Gold examples loaded: {len(gold_rows)}", flush=True)

    # ── Primary model ─────────────────────────────────────────────────────────
    print(f"\nEvaluating primary model: {model_dir}", flush=True)
    report_a = evaluate(model_dir, gold_rows, abstain_below=args.abstain_below)
    _print_table(report_a, label="Primary model")

    # ── Optional comparison model ─────────────────────────────────────────────
    report_b = None
    if args.compare:
        compare_dir = Path(args.compare)
        if not compare_dir.exists():
            print(f"WARNING: Compare model not found: {compare_dir}", file=sys.stderr)
        else:
            print(f"\nEvaluating comparison model: {compare_dir}", flush=True)
            report_b = evaluate(compare_dir, gold_rows, abstain_below=args.abstain_below)
            _print_table(report_b, label="Comparison model")
            _compare_table(report_a, report_b)

    # ── Write JSON report ─────────────────────────────────────────────────────
    if args.output:
        output_path = Path(args.output)
    else:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        output_path = ROOT / "outputs" / "eval" / f"gold_eval_{model_dir.name}_{ts}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_report = {
        "primary":    report_a,
        "comparison": report_b,
    }
    output_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"Report written to: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
