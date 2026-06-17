#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.annotation_validation import extract_doi_tokens, load_annotation_csv, normalize_annotation_row  # noqa: E402
from annotation_modeling.io_utils import load_jsonl, write_jsonl  # noqa: E402
from annotation_modeling.text_representation import build_input_text, infer_text_source, resolve_input_text_mode  # noqa: E402


MULTI_LABEL_FIELDS = {
    "revised_population",
    "revised_outcome",
    "revised_topic",
    "revised_study_type",
    "revised_review_type",
    "other_diseases",
}

def _normalize_labels_for_jsonl(value: str | None) -> list[str]:
    normalized = str(value or "").strip()
    if not normalized or normalized == "NA":
        return []
    return [part.strip() for part in normalized.split(",") if part.strip()]


def _row_to_example(
    row: dict,
    text_row: dict,
    *,
    text_mode: str,
    max_input_chars: int,
    max_evidence_snippets: int,
) -> dict:
    labels = {}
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a newly annotated CSV and merge it into the gold JSONL dataset.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--existing-gold", required=True)
    parser.add_argument("--output-gold", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--output-normalized-csv")
    parser.add_argument("--merge-strategy", choices=("update", "skip"), default="update")
    parser.add_argument("--text-mode", choices=("auto", "title_abstract", "resolved_text", "hybrid_review_focused"), default="auto")
    parser.add_argument("--max-input-chars", type=int, default=2500)
    parser.add_argument("--max-evidence-snippets", type=int, default=8)
    args = parser.parse_args()

    rows, missing_columns = load_annotation_csv(args.annotations)
    fatal_errors: list[dict] = []
    warnings: list[dict] = []
    normalized_rows: list[dict] = []
    doi_seen: set[str] = set()
    duplicate_dois: set[str] = set()

    if missing_columns:
        fatal_errors.append({"row": None, "errors": [f"missing_columns:{','.join(missing_columns)}"]})

    for index, row in enumerate(rows, start=2):
        normalized, row_errors, row_warnings = normalize_annotation_row(row)
        normalized_rows.append(normalized)
        doi = str(normalized.get("doi") or "").strip().lower()
        if doi in doi_seen:
            duplicate_dois.add(doi)
        elif doi:
            doi_seen.add(doi)
        if row_errors:
            fatal_errors.append({"row": index, "doi": normalized.get("doi"), "errors": row_errors})
        if row_warnings:
            warnings.append({"row": index, "doi": normalized.get("doi"), "warnings": row_warnings})

    if duplicate_dois:
        fatal_errors.append({"row": None, "errors": [f"duplicate_dois:{','.join(sorted(duplicate_dois))}"]})

    if fatal_errors:
        report = {
            "status": "failed",
            "annotations": args.annotations,
            "fatal_error_count": len(fatal_errors),
            "warning_count": len(warnings),
            "fatal_errors": fatal_errors[:200],
            "warnings": warnings[:200],
        }
        Path(args.output_report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    with Path(args.texts).open(newline="", encoding="utf-8-sig") as handle:
        text_rows = list(csv.DictReader(handle))
    text_index = {}
    for row in text_rows:
        for doi in extract_doi_tokens(row.get("doi")):
            text_index[doi] = row

    existing = load_jsonl(args.existing_gold)
    existing_index = {str(item.get("doi") or "").strip().lower(): item for item in existing if item.get("doi")}
    added = 0
    updated = 0
    missing_text = []

    for row in normalized_rows:
        doi_tokens = extract_doi_tokens(row.get("doi"))
        text_row = None
        for token in doi_tokens:
            text_row = text_index.get(token)
            if text_row:
                break
        if not text_row:
            missing_text.append(row.get("doi"))
            continue
        example = _row_to_example(
            row,
            text_row,
            text_mode=args.text_mode,
            max_input_chars=args.max_input_chars,
            max_evidence_snippets=args.max_evidence_snippets,
        )
        key = str(example["doi"] or "").strip().lower()
        if key in existing_index:
            if args.merge_strategy == "update":
                existing_index[key] = example
                updated += 1
            continue
        existing_index[key] = example
        added += 1

    merged_rows = sorted(existing_index.values(), key=lambda item: (str(item.get("doi") or "")))
    write_jsonl(args.output_gold, merged_rows)

    if args.output_normalized_csv:
        output_csv = Path(args.output_normalized_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(normalized_rows[0].keys()) if normalized_rows else []
        with output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in normalized_rows:
                writer.writerow(row)

    report = {
        "status": "success",
        "annotations": args.annotations,
        "existing_gold": args.existing_gold,
        "output_gold": args.output_gold,
        "row_count": len(rows),
        "added": added,
        "updated": updated,
        "warning_count": len(warnings),
        "warnings": warnings[:200],
        "missing_text_count": len(missing_text),
        "missing_text_dois": missing_text[:200],
        "merge_strategy": args.merge_strategy,
        "text_mode": args.text_mode,
        "max_input_chars": args.max_input_chars,
        "max_evidence_snippets": args.max_evidence_snippets,
    }
    Path(args.output_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
