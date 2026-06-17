#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.annotation_validation import (  # noqa: E402
    extract_doi_tokens,
    load_annotation_csv,
    normalize_annotation_row,
)
from annotation_modeling.text_representation import build_input_text, infer_text_source, resolve_input_text_mode  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Join annotation CSV to text exports and create JSONL for modeling.")
    parser.add_argument("--annotations", required=True, help="Path to annotation CSV.")
    parser.add_argument("--texts", required=True, help="Path to text CSV with at least doi,title,abstract.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--text-mode", choices=("auto", "title_abstract", "resolved_text", "hybrid_review_focused"), default="auto")
    parser.add_argument("--max-input-chars", type=int, default=2500)
    parser.add_argument("--max-evidence-snippets", type=int, default=8)
    args = parser.parse_args()

    annotation_path = Path(args.annotations)
    texts_path = Path(args.texts)
    output_path = Path(args.output)

    annotations, missing_columns = load_annotation_csv(annotation_path)
    if missing_columns:
        raise ValueError(f"Annotation CSV is missing required columns: {', '.join(missing_columns)}")

    with texts_path.open(newline="", encoding="utf-8-sig") as handle:
        text_rows = list(csv.DictReader(handle))

    text_index = {}
    for row in text_rows:
        for doi in extract_doi_tokens(row.get("doi")):
            text_index[doi] = row

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    missing = 0
    invalid = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for row in annotations:
            normalized_row, row_errors, _row_warnings = normalize_annotation_row(row)
            if row_errors:
                invalid += 1
                continue
            doi = str(normalized_row.get("doi") or "").strip()
            doi_tokens = extract_doi_tokens(doi)
            text_row = None
            for token in doi_tokens:
                text_row = text_index.get(token)
                if text_row:
                    break
            if not text_row:
                missing += 1
                continue

            input_text = build_input_text(
                text_row,
                text_mode=args.text_mode,
                max_chars=args.max_input_chars,
                max_evidence_snippets=args.max_evidence_snippets,
            )
            if not input_text:
                missing += 1
                continue

            example = {
                "example_id": str(normalized_row.get("x") or "").strip() or None,
                "doi": doi,
                "input_text": input_text,
                "metadata": {
                    "journal": (text_row.get("journal") or "").strip() or None,
                    "year": (text_row.get("year") or "").strip() or None,
                    "source": (text_row.get("source") or "").strip() or None,
                    "text_source": infer_text_source(text_row),
                    "input_text_mode": resolve_input_text_mode(text_row, args.text_mode),
                },
                "labels": {},
            }

            for key, value in normalized_row.items():
                if key in {"x", "doi"}:
                    continue
                if key in {
                    "revised_population",
                    "revised_outcome",
                    "revised_topic",
                    "revised_study_type",
                    "revised_review_type",
                    "other_diseases",
                }:
                    example["labels"][key] = [part.strip() for part in str(value or "").split(",") if part.strip() and part.strip() != "NA"]
                else:
                    example["labels"][key] = str(value).strip() or None

            handle.write(json.dumps(example, ensure_ascii=True) + "\n")
            matched += 1

    print(
        json.dumps(
            {
                "annotations": str(annotation_path),
                "texts": str(texts_path),
                "output": str(output_path),
                "matched_rows": matched,
                "missing_rows": missing,
                "invalid_rows": invalid,
                "text_mode": args.text_mode,
                "max_input_chars": args.max_input_chars,
                "max_evidence_snippets": args.max_evidence_snippets,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
