from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from annotation_modeling.annotation_validation import (
    extract_doi_tokens,
    load_annotation_csv,
    normalize_annotation_row,
)
from annotation_modeling.io_utils import load_jsonl, write_jsonl
from annotation_modeling.production_bundle import build_production_model_bundle
from annotation_modeling.text_source_analysis import analyze_text_source_coverage, load_text_index
from annotation_modeling.text_representation import build_input_text, infer_text_source, resolve_input_text_mode


MULTI_LABEL_FIELDS = {
    "revised_population",
    "revised_outcome",
    "revised_topic",
    "revised_study_type",
    "revised_review_type",
    "other_diseases",
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _compact_text_source_analysis(report: dict[str, Any]) -> dict[str, Any]:
    compact = {key: value for key, value in report.items() if key != "row_diagnostics"}
    compact["row_diagnostics_count"] = len(report.get("row_diagnostics") or [])
    return compact


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _normalize_labels_for_jsonl(value: str | None) -> list[str]:
    normalized = str(value or "").strip()
    if not normalized or normalized == "NA":
        return []
    return [part.strip() for part in normalized.split(",") if part.strip()]


def _row_to_example(
    row: dict[str, Any],
    text_row: dict[str, Any],
    *,
    text_mode: str,
    max_input_chars: int,
    max_evidence_snippets: int,
) -> dict[str, Any]:
    labels: dict[str, Any] = {}
    for key, value in row.items():
        if key in {"x", "doi", "population", "outcome", "topic", "study_type", "review_type"}:
            continue
        if key in MULTI_LABEL_FIELDS:
            labels[key] = _normalize_labels_for_jsonl(value)
        else:
            labels[key] = str(value).strip() or None

    return {
        "example_id": str(row.get("x") or "").strip() or None,
        "doi": row["doi"],
        "input_text": build_input_text(
            text_row,
            text_mode=text_mode,
            max_chars=max_input_chars,
            max_evidence_snippets=max_evidence_snippets,
        ),
        "metadata": {
            "journal": (text_row.get("journal") or "").strip() or None,
            "year": (text_row.get("year") or "").strip() or None,
            "source": (text_row.get("source") or "").strip() or None,
            "text_source": infer_text_source(text_row),
            "input_text_mode": resolve_input_text_mode(text_row, text_mode),
        },
        "labels": labels,
    }


def _load_text_index(texts_path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(texts_path).open(newline="", encoding="utf-8-sig") as handle:
        text_rows = list(csv.DictReader(handle))
    index: dict[str, dict[str, Any]] = {}
    for row in text_rows:
        for doi in extract_doi_tokens(row.get("doi")):
            index[doi] = row
    return index


def _validate_annotations(annotations_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, missing_columns = load_annotation_csv(annotations_path)
    fatal_errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    normalized_rows: list[dict[str, Any]] = []
    doi_counts: Counter[str] = Counter()

    if missing_columns:
        fatal_errors.append({"row": None, "errors": [f"missing_columns:{','.join(missing_columns)}"]})

    for index, row in enumerate(rows, start=2):
        normalized, row_errors, row_warnings = normalize_annotation_row(row)
        normalized_rows.append(normalized)
        doi = str(normalized.get("doi") or "").strip().lower()
        if doi:
            doi_counts[doi] += 1
        if row_errors:
            fatal_errors.append({"row": index, "doi": normalized.get("doi"), "errors": row_errors})
        if row_warnings:
            warnings.append({"row": index, "doi": normalized.get("doi"), "warnings": row_warnings})

    duplicate_dois = sorted([doi for doi, count in doi_counts.items() if count > 1])
    if duplicate_dois:
        fatal_errors.append({"row": None, "errors": [f"duplicate_dois:{','.join(duplicate_dois)}"]})

    report = {
        "status": "success" if not fatal_errors else "failed",
        "annotations": str(annotations_path),
        "row_count": len(rows),
        "fatal_error_count": len(fatal_errors),
        "warning_count": len(warnings),
        "fatal_errors": fatal_errors[:200],
        "warnings": warnings[:200],
        "duplicate_doi_count": len(duplicate_dois),
    }
    return normalized_rows, report


def _refresh_gold(
    *,
    normalized_rows: list[dict[str, Any]],
    texts_path: str | Path,
    existing_gold_path: str | Path,
    output_gold_path: str | Path,
    merge_strategy: str,
    fail_on_missing_text: bool,
    text_mode: str,
    max_input_chars: int,
    max_evidence_snippets: int,
) -> dict[str, Any]:
    text_index = _load_text_index(texts_path)
    existing = load_jsonl(existing_gold_path)
    existing_index = {str(item.get("doi") or "").strip().lower(): item for item in existing if item.get("doi")}
    added = 0
    updated = 0
    missing_text: list[str] = []

    for row in normalized_rows:
        doi_tokens = extract_doi_tokens(row.get("doi"))
        text_row = None
        for token in doi_tokens:
            text_row = text_index.get(token)
            if text_row:
                break
        if not text_row:
            missing_text.append(str(row.get("doi") or ""))
            continue
        example = _row_to_example(
            row,
            text_row,
            text_mode=text_mode,
            max_input_chars=max_input_chars,
            max_evidence_snippets=max_evidence_snippets,
        )
        key = str(example["doi"] or "").strip().lower()
        if key in existing_index:
            if merge_strategy == "update":
                existing_index[key] = example
                updated += 1
            continue
        existing_index[key] = example
        added += 1

    merged_rows = sorted(existing_index.values(), key=lambda item: str(item.get("doi") or ""))
    write_jsonl(output_gold_path, merged_rows)

    status = "success"
    if missing_text and fail_on_missing_text:
        status = "failed"

    return {
        "status": status,
        "texts": str(texts_path),
        "existing_gold": str(existing_gold_path),
        "output_gold": str(output_gold_path),
        "row_count": len(normalized_rows),
        "added": added,
        "updated": updated,
        "missing_text_count": len(missing_text),
        "missing_text_dois": missing_text[:200],
        "merge_strategy": merge_strategy,
        "text_mode": text_mode,
        "max_input_chars": max_input_chars,
        "max_evidence_snippets": max_evidence_snippets,
    }


def run_annotation_refresh_pipeline(
    *,
    annotations_path: str | Path,
    texts_path: str | Path,
    existing_gold_path: str | Path,
    output_root: str | Path,
    merge_strategy: str = "update",
    fail_on_missing_text: bool = True,
    skip_production_bundle: bool = False,
    production_bundle_builder: Callable[..., dict[str, Any]] = build_production_model_bundle,
    weak_dataset_path: str | Path | None = None,
    bundle_training_config: dict[str, Any] | None = None,
    text_mode: str = "auto",
    max_input_chars: int = 2500,
    max_evidence_snippets: int = 8,
) -> dict[str, Any]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)

    validation_report_path = root / "annotation_validation_report.json"
    normalized_csv_path = root / "annotations_normalized.csv"
    refreshed_gold_path = root / "annotation_gold_refreshed.jsonl"
    gold_refresh_report_path = root / "gold_refresh_report.json"
    text_source_analysis_report_path = root / "text_source_analysis_report.json"
    pipeline_manifest_path = root / "annotation_refresh_pipeline_manifest.json"

    normalized_rows, validation_report = _validate_annotations(annotations_path)
    _write_json(validation_report_path, validation_report)
    _write_csv(normalized_csv_path, normalized_rows)

    if validation_report["status"] != "success":
        manifest = {
            "status": "failed",
            "stage": "validation",
            "annotations": str(annotations_path),
            "texts": str(texts_path),
            "existing_gold": str(existing_gold_path),
            "output_root": str(root),
            "artifacts": {
                "validation_report": str(validation_report_path),
                "normalized_annotations_csv": str(normalized_csv_path),
            },
        }
        _write_json(pipeline_manifest_path, manifest)
        return manifest

    gold_refresh_report = _refresh_gold(
        normalized_rows=normalized_rows,
        texts_path=texts_path,
        existing_gold_path=existing_gold_path,
        output_gold_path=refreshed_gold_path,
        merge_strategy=merge_strategy,
        fail_on_missing_text=fail_on_missing_text,
        text_mode=text_mode,
        max_input_chars=max_input_chars,
        max_evidence_snippets=max_evidence_snippets,
    )
    _write_json(gold_refresh_report_path, gold_refresh_report)

    if gold_refresh_report["status"] != "success":
        manifest = {
            "status": "failed",
            "stage": "gold_refresh",
            "annotations": str(annotations_path),
            "texts": str(texts_path),
            "existing_gold": str(existing_gold_path),
            "output_root": str(root),
            "text_policy": {
                "text_mode": text_mode,
                "max_input_chars": max_input_chars,
                "max_evidence_snippets": max_evidence_snippets,
            },
            "artifacts": {
                "validation_report": str(validation_report_path),
                "normalized_annotations_csv": str(normalized_csv_path),
                "refreshed_gold": str(refreshed_gold_path),
                "gold_refresh_report": str(gold_refresh_report_path),
            },
        }
        _write_json(pipeline_manifest_path, manifest)
        return manifest

    text_source_analysis_report = analyze_text_source_coverage(normalized_rows, load_text_index(texts_path))
    compact_text_source_analysis_report = _compact_text_source_analysis(text_source_analysis_report)
    _write_json(text_source_analysis_report_path, text_source_analysis_report)

    bundle_report = None
    if not skip_production_bundle:
        if not weak_dataset_path:
            raise ValueError("weak_dataset_path is required unless skip_production_bundle=True.")
        bundle_output_dir = root / "production_bundle"
        bundle_kwargs = dict(bundle_training_config or {})
        bundle_report = production_bundle_builder(
            gold_dataset_path=refreshed_gold_path,
            weak_dataset_path=weak_dataset_path,
            output_dir=bundle_output_dir,
            **bundle_kwargs,
        )

    manifest = {
        "status": "success",
        "stage": "completed",
        "annotations": str(annotations_path),
        "texts": str(texts_path),
        "existing_gold": str(existing_gold_path),
        "output_root": str(root),
        "skip_production_bundle": skip_production_bundle,
        "text_policy": {
            "text_mode": text_mode,
            "max_input_chars": max_input_chars,
            "max_evidence_snippets": max_evidence_snippets,
        },
        "artifacts": {
            "validation_report": str(validation_report_path),
            "normalized_annotations_csv": str(normalized_csv_path),
            "refreshed_gold": str(refreshed_gold_path),
            "gold_refresh_report": str(gold_refresh_report_path),
            "production_bundle_dir": str(root / "production_bundle") if bundle_report else None,
            "text_source_analysis_report": str(text_source_analysis_report_path),
        },
        "reports": {
            "validation": validation_report,
            "gold_refresh": gold_refresh_report,
            "text_source_analysis": compact_text_source_analysis_report,
            "production_bundle": bundle_report,
        },
    }
    _write_json(pipeline_manifest_path, manifest)
    return manifest
