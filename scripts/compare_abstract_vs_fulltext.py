#!/usr/bin/env python3
"""
compare_abstract_vs_fulltext.py
================================
Research comparison: what annotation tasks can be completed from the
abstract alone vs. what requires full text from the PDF?

For every paper that has both a database abstract and a PDF full text,
this script runs the annotation model in two modes:

  abstract_only    — Title + database abstract (no PDF)
  hybrid_review    — Title + abstract + key evidence snippets from PDF

It then compares the predictions against the gold labels and reports
per-task performance metrics (F1 / accuracy) for each mode.

Usage
-----
    python annotation_modeling/scripts/compare_abstract_vs_fulltext.py \
        --texts  outputs/annotation_runs/document_backed_training_texts_400.csv \
        --gold   outputs/annotation_runs/annotation_gold.jsonl \
        --bundle outputs/models/pubmedbert_v1_<timestamp>/manifest.json \
        --output outputs/annotation_runs/abstract_vs_fulltext_comparison.json

    # Without a trained PubMedBERT model, use the baseline OGMRA-WS bundle:
    python annotation_modeling/scripts/compare_abstract_vs_fulltext.py \
        --texts  outputs/annotation_runs/document_backed_training_texts_400.csv \
        --gold   outputs/annotation_runs/annotation_gold.jsonl \
        --bundle outputs/annotation_runs/ogmra_ws_real.pkl \
        --bundle-type ogmra_ws \
        --output outputs/annotation_runs/abstract_vs_fulltext_comparison.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.schema import CORE_TASKS, EXTRACTION_TASK_NAMES, PRIMARY_SEMANTIC_TASK_NAMES  # noqa: E402
from annotation_modeling.text_representation import build_input_text, has_full_text  # noqa: E402


# ── helpers ───────────────────────────────────────────────────────────────────

def _norm_doi(doi: str | None) -> str:
    """Normalise a DOI to lowercase bare form for matching."""
    if not doi:
        return ""
    doi = doi.strip().lower()
    if doi.startswith("http"):
        idx = doi.find("/10.")
        if idx != -1:
            doi = doi[idx + 1:]
    return doi


def _load_gold(gold_path: str) -> dict[str, dict[str, Any]]:
    """
    Return gold rows as a flat dict, keyed by normalised DOI.
    Handles two formats:
      - Nested: ``{"doi": ..., "labels": {...}, "metadata": {...}}``
      - Flat:   ``{"primary_id": ..., "doi": ..., "study_type": ..., ...}``
    """
    index: dict[str, dict[str, Any]] = {}
    with open(gold_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # Flatten nested labels if present
            if "labels" in row and isinstance(row["labels"], dict):
                flat = {**row.get("metadata", {}), **row["labels"]}
                flat["doi"] = row.get("doi", "")
                flat["example_id"] = row.get("example_id", "")
                flat["input_text"] = row.get("input_text", "")
                row = flat
            doi_key = _norm_doi(row.get("doi"))
            pid_key = str(row.get("primary_id") or row.get("x") or "").strip()
            if doi_key:
                index[doi_key] = row
            if pid_key:
                index[pid_key] = row
    return index


def _load_texts(texts_path: str) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Return (pid_index, doi_index) for training-text rows.
    Handles old single-'text' format and new 'abstract_text'/'body_text'/'full_text' format.
    """
    import csv
    pid_index: dict[str, dict[str, Any]] = {}
    doi_index: dict[str, dict[str, Any]] = {}
    csv.field_size_limit(2 ** 31 - 1)
    with open(texts_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = str(row.get("primary_id") or "").strip()
            doi = _norm_doi(row.get("doi"))
            row = dict(row)
            # Normalise: ensure all three text fields are present
            if "full_text" not in row:
                row["full_text"] = row.get("text", "")
            if "abstract_text" not in row:
                row["abstract_text"] = ""
            if "body_text" not in row:
                row["body_text"] = ""
            if pid:
                pid_index[pid] = row
            if doi:
                doi_index[doi] = row
    return pid_index, doi_index


def _label_set(value: Any) -> set[str]:
    if not value:
        return set()
    if isinstance(value, list):
        return {str(v).strip() for v in value if str(v).strip()}
    return {p.strip() for p in str(value).split(";") if p.strip()}


def _f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    precision = tp / len(pred)
    recall = tp / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _exact_match(pred: Any, gold: Any) -> float:
    """1.0 if predictions match exactly, else 0.0."""
    p = str(pred or "").strip().lower()
    g = str(gold or "").strip().lower()
    return 1.0 if p == g else 0.0


# ── load model bundle ─────────────────────────────────────────────────────────

def _load_bundle_predict(bundle_path: str, bundle_type: str):
    """Return a predict(rows) callable depending on bundle type."""
    if bundle_type == "ogmra_ws":
        from annotation_modeling.ogmra_ws_model import load_model_bundle as _load, predict_rows as _predict
        bundle = _load(bundle_path)
        def predict(rows):
            return _predict(bundle, rows)
        return predict

    if bundle_type == "pubmedbert":
        with open(bundle_path, encoding="utf-8") as f:
            manifest = json.load(f)
        from annotation_modeling.heterogeneous_finetuned_annotator import (
            load_model_bundle,
            predict_rows,
        )
        bundle = load_model_bundle(manifest["model_dir"])
        def predict(rows):
            return predict_rows(bundle, rows)
        return predict

    raise ValueError(f"Unknown bundle type: {bundle_type!r}")


# ── comparison logic ──────────────────────────────────────────────────────────

def run_comparison(
    texts_pid_index: dict[str, dict[str, Any]],
    texts_doi_index: dict[str, dict[str, Any]],
    gold_index: dict[str, dict[str, Any]],
    predict_fn,
    max_chars: int = 2500,
    max_evidence_snippets: int = 8,
) -> dict[str, Any]:
    """
    For every paper that has BOTH a gold label AND a full-text PDF, run
    prediction in abstract_only and hybrid_review_focused modes and collect
    per-task metrics.
    """
    # Match gold rows to text rows (by PID or DOI)
    matched_pairs: list[tuple[dict, dict]] = []  # (gold_row, text_row)
    for key, gold_row in gold_index.items():
        text_row = texts_pid_index.get(key) or texts_doi_index.get(key)
        if text_row is None:
            doi_key = _norm_doi(gold_row.get("doi"))
            text_row = texts_doi_index.get(doi_key)
        if text_row and has_full_text({"text": text_row.get("full_text") or text_row.get("text", "")}):
            matched_pairs.append((gold_row, text_row))

    # De-duplicate (gold_index can contain both pid and doi keys for same row)
    seen_dois: set[str] = set()
    unique_pairs: list[tuple[dict, dict]] = []
    for gold_row, text_row in matched_pairs:
        doi_key = _norm_doi(gold_row.get("doi")) or _norm_doi(text_row.get("doi"))
        if doi_key and doi_key in seen_dois:
            continue
        seen_dois.add(doi_key or str(id(gold_row)))
        unique_pairs.append((gold_row, text_row))

    n_with_pdf = sum(1 for r in texts_pid_index.values() if has_full_text({"text": r.get("full_text") or r.get("text", "")}))
    n_gold_dois = len({_norm_doi(r.get("doi")) for r in gold_index.values() if r.get("doi")})
    print(json.dumps({
        "gold_papers": n_gold_dois,
        "papers_with_pdf": n_with_pdf,
        "eligible_for_comparison": len(unique_pairs),
    }), flush=True)

    if not unique_pairs:
        return {"error": "No papers eligible for comparison (need both gold label and PDF text in training-texts CSV)"}

    # Build two input variants for each eligible paper
    abstract_rows = []
    fulltext_rows = []
    gold_rows = []

    for gold_row, text_row in unique_pairs:
        pid = str(text_row.get("primary_id") or gold_row.get("example_id") or "")
        title = text_row.get("title") or gold_row.get("title", "")
        # Abstract: prefer the abstract stored with the gold label (cleaner);
        # fall back to abstract_text from the training texts CSV
        abstract = (
            gold_row.get("abstract")
            or text_row.get("abstract_text")
            or ""
        )
        # Extract abstract from the gold input_text if neither field has it
        if not abstract and gold_row.get("input_text"):
            import re as _re
            m = _re.search(r"Abstract:\s*(.+)", gold_row["input_text"], _re.DOTALL)
            if m:
                abstract = m.group(1).strip()

        full_text = text_row.get("full_text") or text_row.get("text", "")

        abstract_text_row = {
            "primary_id": pid,
            "title": title,
            "abstract": abstract,
        }
        hybrid_text_row = {
            "primary_id": pid,
            "title": title,
            "abstract": abstract,
            "text": full_text,
        }

        abstract_rows.append({
            **abstract_text_row,
            "input_text": build_input_text(
                abstract_text_row,
                text_mode="abstract_only",
                max_chars=max_chars,
            ),
        })
        fulltext_rows.append({
            **hybrid_text_row,
            "input_text": build_input_text(
                hybrid_text_row,
                text_mode="hybrid_review_focused",
                max_chars=max_chars,
                max_evidence_snippets=max_evidence_snippets,
            ),
        })
        gold_rows.append(gold_row)

    print(json.dumps({"status": "predicting_abstract_only"}), flush=True)
    abstract_preds = predict_fn(abstract_rows)
    print(json.dumps({"status": "predicting_fulltext_hybrid"}), flush=True)
    fulltext_preds = predict_fn(fulltext_rows)

    # ── aggregate per-task metrics ─────────────────────────────────────────────
    task_scores: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"abstract_only": [], "fulltext_hybrid": []}
    )

    # CORE_TASKS is a list of TaskSpec objects; use .name for membership checks
    semantic_tasks = [t.name for t in CORE_TASKS if t.name in PRIMARY_SEMANTIC_TASK_NAMES]
    extraction_tasks = [t.name for t in CORE_TASKS if t.name in EXTRACTION_TASK_NAMES]

    def _get_pred(pred_row: dict, task: str) -> Any:
        """Extract task prediction from either flat or normalized_payload format."""
        # Try normalized_payload first (OGMRA format)
        payload = pred_row.get("normalized_payload") or {}
        if task in payload:
            return payload[task]
        # Fall back to flat access (PubMedBERT format)
        return pred_row.get(task)

    for gold, abs_pred, ft_pred in zip(gold_rows, abstract_preds, fulltext_preds):
        # Gold labels may be in a nested 'labels' dict or flat
        gold_labels_dict = gold.get("labels") if isinstance(gold.get("labels"), dict) else gold
        for task in semantic_tasks:
            gold_vals = _label_set(gold_labels_dict.get(task))
            abs_vals = _label_set(_get_pred(abs_pred, task))
            ft_vals = _label_set(_get_pred(ft_pred, task))
            task_scores[task]["abstract_only"].append(_f1(abs_vals, gold_vals))
            task_scores[task]["fulltext_hybrid"].append(_f1(ft_vals, gold_vals))
        for task in extraction_tasks:
            gold_val = gold_labels_dict.get(task, "")
            abs_val = _get_pred(abs_pred, task) or ""
            ft_val = _get_pred(ft_pred, task) or ""
            task_scores[task]["abstract_only"].append(_exact_match(abs_val, gold_val))
            task_scores[task]["fulltext_hybrid"].append(_exact_match(ft_val, gold_val))

    summary: dict[str, Any] = {"n_papers": len(unique_pairs), "tasks": {}}
    for task, scores in task_scores.items():
        abs_scores = scores["abstract_only"]
        ft_scores = scores["fulltext_hybrid"]
        if not abs_scores:
            continue
        abs_mean = sum(abs_scores) / len(abs_scores)
        ft_mean = sum(ft_scores) / len(ft_scores)
        delta = ft_mean - abs_mean
        summary["tasks"][task] = {
            "abstract_only_f1": round(abs_mean, 4),
            "fulltext_hybrid_f1": round(ft_mean, 4),
            "delta": round(delta, 4),
            "fulltext_wins": delta > 0.02,
            "abstract_sufficient": abs(delta) <= 0.02,
            "n": len(abs_scores),
        }

    # Sort tasks by delta descending (biggest gain from full text first)
    summary["tasks"] = dict(
        sorted(summary["tasks"].items(), key=lambda kv: kv[1]["delta"], reverse=True)
    )
    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--texts",       required=True, help="Document-backed training texts CSV.")
    p.add_argument("--gold",        required=True, help="Gold label JSONL.")
    p.add_argument("--bundle",      required=True, help="Model bundle path (pickle or manifest JSON).")
    p.add_argument("--bundle-type", choices=("ogmra_ws", "pubmedbert"), default="ogmra_ws",
                   help="Bundle type. Default: ogmra_ws")
    p.add_argument("--output",      required=True, help="JSON output path for comparison results.")
    p.add_argument("--max-chars",   type=int, default=2500)
    p.add_argument("--max-snippets",type=int, default=8)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    texts_pid_index, texts_doi_index = _load_texts(args.texts)
    gold_index = _load_gold(args.gold)

    predict_fn = _load_bundle_predict(args.bundle, args.bundle_type)

    results = run_comparison(
        texts_pid_index, texts_doi_index, gold_index, predict_fn,
        max_chars=args.max_chars,
        max_evidence_snippets=args.max_snippets,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"status": "done", "output": str(out_path)}, indent=2))

    # Print human-readable summary table
    print("\n=== Abstract-only vs Full-Text Comparison ===")
    print(f"{'Task':<35} {'Abstract':>10} {'FullText':>10} {'Delta':>8} {'Winner':<18}")
    print("-" * 85)
    for task, m in results.get("tasks", {}).items():
        winner = "full_text (+)" if m["fulltext_wins"] else ("tie" if m["abstract_sufficient"] else "abstract (−)")
        print(f"{task:<35} {m['abstract_only_f1']:>10.3f} {m['fulltext_hybrid_f1']:>10.3f} {m['delta']:>+8.3f}  {winner}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
