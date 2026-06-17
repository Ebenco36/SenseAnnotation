#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.annotation_validation import extract_doi_tokens, load_annotation_csv  # noqa: E402
from annotation_modeling.heterogeneous_annotator import load_model_bundle as load_ogmra_bundle, predict_rows as predict_ogmra_rows  # noqa: E402
from annotation_modeling.heterogeneous_selective_hybrid_annotator import (  # noqa: E402
    load_model_bundle as load_hybrid_bundle,
    predict_rows as predict_hybrid_rows,
)
from annotation_modeling.io_utils import write_jsonl  # noqa: E402
from annotation_modeling.schema import CORE_TASKS, EXTRACTION_TASK_NAMES, PRIMARY_SEMANTIC_TASK_NAMES  # noqa: E402
from annotation_modeling.text_representation import build_input_text, infer_text_source, resolve_input_text_mode  # noqa: E402


LEGACY_TO_REVISED = {
    "population": "revised_population",
    "outcome": "revised_outcome",
    "topic": "revised_topic",
    "study_type": "revised_study_type",
    "review_type": "revised_review_type",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate conservative document-backed draft annotations with field-level provenance and review recommendations.")
    parser.add_argument("--annotations", required=True, help="Annotation CSV to pre-annotate.")
    parser.add_argument("--texts", required=True, help="Document-backed text CSV.")
    parser.add_argument("--bundle-manifest", required=True, help="Production bundle manifest JSON.")
    parser.add_argument("--profile", choices=("ogmra_default", "selective_hybrid_outcome_only"), default="ogmra_default")
    parser.add_argument("--output-csv", required=True, help="Draft annotation CSV output.")
    parser.add_argument("--output-jsonl", help="Optional candidate/prediction JSONL output.")
    parser.add_argument("--output-report", required=True, help="Summary report path.")
    parser.add_argument("--text-mode", choices=("auto", "abstract_only", "body_only", "title_abstract", "resolved_text", "hybrid_review_focused"), default="hybrid_review_focused")
    parser.add_argument("--max-input-chars", type=int, default=2500)
    parser.add_argument("--max-evidence-snippets", type=int, default=8)
    parser.add_argument("--abstain-below", type=float, default=0.45)
    parser.add_argument("--single-label-auto-threshold", type=float, default=0.9)
    parser.add_argument("--multilabel-micro-auto-threshold", type=float, default=0.85)
    parser.add_argument("--multilabel-macro-auto-threshold", type=float, default=0.6)
    parser.add_argument("--extraction-auto-threshold", type=float, default=0.8)
    return parser.parse_args(argv)


def _normalize_header_row(row: dict[str, str]) -> dict[str, str]:
    normalized = dict(row)
    for legacy_key, revised_key in LEGACY_TO_REVISED.items():
        if revised_key not in normalized:
            normalized[revised_key] = str(normalized.get(legacy_key) or "").strip()
    return normalized


def _load_text_index(texts_path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    csv.field_size_limit(sys.maxsize)
    with Path(texts_path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    doi_index: dict[str, dict[str, Any]] = {}
    id_index: dict[str, dict[str, Any]] = {}
    for row in rows:
        for token in extract_doi_tokens(row.get("doi")):
            doi_index[token] = row
        pid = str(row.get("primary_id") or "").strip()
        if pid:
            id_index[pid] = row
    return doi_index, id_index


def _candidate_rows(
    annotation_rows: list[dict[str, str]],
    text_doi_index: dict[str, dict[str, Any]],
    text_id_index: dict[str, dict[str, Any]],
    *,
    text_mode: str,
    max_input_chars: int,
    max_evidence_snippets: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for row in annotation_rows:
        upgraded = _normalize_header_row(row)
        doi = str(upgraded.get("doi") or "").strip()
        text_row = None
        for token in extract_doi_tokens(doi):
            text_row = text_doi_index.get(token)
            if text_row:
                break
        # Fallback: match by primary_id (x) when DOI is absent or unmatched
        if not text_row:
            pid = str(upgraded.get("x") or "").strip()
            if pid:
                text_row = text_id_index.get(pid)
        if not text_row:
            unmatched.append({"x": upgraded.get("x"), "doi": doi, "reason": "missing_text_record"})
            continue
        input_text = build_input_text(
            text_row,
            text_mode=text_mode,
            max_chars=max_input_chars,
            max_evidence_snippets=max_evidence_snippets,
        )
        if not input_text:
            unmatched.append({"x": upgraded.get("x"), "doi": doi, "reason": "empty_input_text"})
            continue
        candidates.append(
            {
                "primary_id": int(str(upgraded.get("x") or "0")) if str(upgraded.get("x") or "").isdigit() else upgraded.get("x"),
                "example_id": str(upgraded.get("x") or "").strip() or None,
                "doi": doi,
                "title": (text_row.get("title") or "").strip() or None,
                "abstract": (text_row.get("abstract") or "").strip() or None,
                "journal": (text_row.get("journal") or "").strip() or None,
                "year": (text_row.get("year") or "").strip() or None,
                "source": (text_row.get("source") or "").strip() or None,
                "input_text": input_text,
                "metadata": {
                    "text_source": infer_text_source(text_row),
                    "input_text_mode": resolve_input_text_mode(text_row, text_mode),
                },
                "_original_row": upgraded,
            }
        )
    return candidates, unmatched


def _load_profile(bundle_manifest_path: str | Path, profile: str):
    manifest = json.loads(Path(bundle_manifest_path).read_text(encoding="utf-8"))
    profile_info = (manifest.get("allowed_profiles") or {}).get(profile)
    if not profile_info:
        raise ValueError(f"Profile '{profile}' is not present in bundle manifest.")
    artifact_path = Path(profile_info["artifact_path"])
    if not artifact_path.is_absolute():
        artifact_path = Path(bundle_manifest_path).resolve().parent / artifact_path
    if profile == "ogmra_default":
        return manifest, load_ogmra_bundle(artifact_path), predict_ogmra_rows
    return manifest, load_hybrid_bundle(artifact_path), predict_hybrid_rows


def _task_metric(task_name: str, manifest: dict[str, Any], profile: str) -> dict[str, Any]:
    if profile == "ogmra_default":
        return (((manifest.get("reports") or {}).get("ogmra_default") or {}).get("metrics") or {}).get("by_task", {}).get(task_name) or {}
    return ((((manifest.get("reports") or {}).get("selective_hybrid_outcome_only") or {}).get("metrics") or {}).get("semantic") or {}).get(task_name) or {}


def _task_auto_trust(task_name: str, metric: dict[str, Any], args) -> bool:
    status = metric.get("status")
    if task_name in EXTRACTION_TASK_NAMES:
        return status == "rule_evaluated" and float(metric.get("exact_match") or 0.0) >= args.extraction_auto_threshold
    if task_name == "disease":
        return (
            status == "trained"
            and float(metric.get("accuracy") or 0.0) >= args.single_label_auto_threshold
            and float(metric.get("macro_f1") or 0.0) >= args.single_label_auto_threshold
        )
    return (
        status == "trained"
        and float(metric.get("micro_f1") or 0.0) >= args.multilabel_micro_auto_threshold
        and float(metric.get("macro_f1") or 0.0) >= args.multilabel_macro_auto_threshold
    )


def _label_confidence_by_task(labels: list[dict[str, Any]]) -> dict[str, float]:
    best: dict[str, float] = {}
    for item in labels or []:
        task_name = str(item.get("task_name") or "")
        confidence = float(item.get("label_confidence") or 0.0)
        if confidence > best.get(task_name, 0.0):
            best[task_name] = confidence
    return best


def _task_output_index(raw_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for item in (raw_payload or {}).get("task_outputs") or []:
        task_name = str(item.get("task_name") or "")
        if task_name:
            index[task_name] = item
    return index


def _as_csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def _build_draft_row(candidate: dict[str, Any], prediction: dict[str, Any], manifest: dict[str, Any], profile: str, args) -> dict[str, Any]:
    original = dict(candidate["_original_row"])
    payload = prediction.get("normalized_payload") or {}
    raw_payload = prediction.get("raw_payload") or {}
    confidence_by_task = _label_confidence_by_task(prediction.get("labels") or [])
    task_outputs = _task_output_index(raw_payload)

    review_required_fields: list[str] = []
    auto_accept_fields: list[str] = []

    for task in CORE_TASKS:
        task_name = task.name
        predicted_value = payload.get(task_name)
        metric = _task_metric(task_name, manifest, profile)
        auto_trust = _task_auto_trust(task_name, metric, args)
        task_confidence = confidence_by_task.get(task_name)
        if task_confidence is None and task_outputs.get(task_name):
            task_confidence = float(task_outputs[task_name].get("confidence") or 0.0)
        task_status = (task_outputs.get(task_name) or {}).get("status") or ("predicted" if predicted_value else "no_answer")

        original[task_name] = _as_csv_value(predicted_value)
        if task_name in LEGACY_TO_REVISED.values():
            for legacy_key, revised_key in LEGACY_TO_REVISED.items():
                if revised_key == task_name:
                    original[legacy_key] = original[task_name]
                    break

        original[f"{task_name}__confidence"] = "" if task_confidence is None else f"{float(task_confidence):.4f}"
        original[f"{task_name}__status"] = str(task_status)
        original[f"{task_name}__auto_trust"] = "yes" if auto_trust else "no"
        original[f"{task_name}__metric_status"] = str(metric.get("status") or "")
        original[f"{task_name}__metric_summary"] = json.dumps(metric, ensure_ascii=True, sort_keys=True)

        if predicted_value and auto_trust and prediction.get("prediction_status") != "abstained":
            auto_accept_fields.append(task_name)
        else:
            review_required_fields.append(task_name)

    original["prediction_status"] = str(prediction.get("prediction_status") or "")
    original["overall_confidence"] = f"{float(prediction.get('overall_confidence') or 0.0):.4f}"
    original["model_profile"] = profile
    original["text_source"] = str((candidate.get("metadata") or {}).get("text_source") or "")
    original["input_text_mode"] = str((candidate.get("metadata") or {}).get("input_text_mode") or "")
    original["auto_accept_fields"] = ", ".join(auto_accept_fields)
    original["review_required_fields"] = ", ".join(review_required_fields)
    original["record_recommendation"] = "review_required" if review_required_fields else "low_risk_auto_accept"
    return original


def main(argv=None) -> int:
    args = parse_args(argv)
    annotation_rows, _missing_columns = load_annotation_csv(args.annotations)
    text_doi_index, text_id_index = _load_text_index(args.texts)
    candidates, unmatched = _candidate_rows(
        annotation_rows,
        text_doi_index,
        text_id_index,
        text_mode=args.text_mode,
        max_input_chars=args.max_input_chars,
        max_evidence_snippets=args.max_evidence_snippets,
    )
    manifest, model_bundle, predictor = _load_profile(args.bundle_manifest, args.profile)
    predictions = predictor(model_bundle, candidates, abstain_below=args.abstain_below)

    draft_rows = [_build_draft_row(candidate, prediction, manifest, args.profile, args) for candidate, prediction in zip(candidates, predictions)]
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in draft_rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in draft_rows:
            writer.writerow(row)

    if args.output_jsonl:
        jsonl_rows = []
        for candidate, prediction in zip(candidates, predictions):
            jsonl_rows.append(
                {
                    "example_id": candidate.get("example_id"),
                    "doi": candidate.get("doi"),
                    "prediction": prediction,
                    "metadata": candidate.get("metadata"),
                }
            )
        write_jsonl(args.output_jsonl, jsonl_rows)

    abstained = sum(1 for prediction in predictions if prediction.get("abstained"))
    review_required = sum(1 for row in draft_rows if row.get("record_recommendation") == "review_required")
    report = {
        "status": "success",
        "annotations": str(Path(args.annotations).resolve()),
        "texts": str(Path(args.texts).resolve()),
        "bundle_manifest": str(Path(args.bundle_manifest).resolve()),
        "profile": args.profile,
        "candidate_rows": len(candidates),
        "unmatched_rows": len(unmatched),
        "abstained_rows": abstained,
        "review_required_rows": review_required,
        "low_risk_auto_accept_rows": len(draft_rows) - review_required,
        "output_csv": str(output_csv.resolve()),
        "output_jsonl": str(Path(args.output_jsonl).resolve()) if args.output_jsonl else None,
        "unmatched_samples": unmatched[:25],
    }
    report_path = Path(args.output_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
