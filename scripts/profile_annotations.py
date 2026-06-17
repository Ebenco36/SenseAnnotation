#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


DEFAULT_MULTI_LABEL_COLUMNS = {
    "population",
    "revised_population",
    "outcome",
    "revised_outcome",
    "topic",
    "revised_topic",
    "study_type",
    "revised_study_type",
    "review_type",
    "revised_review_type",
    "other_diseases",
}

MISSING_TOKENS = {"", "NA", "N/A", "null", "None"}


def split_labels(value: str) -> list[str]:
    parts = [part.strip() for part in value.split(",")]
    return [part for part in parts if part and part not in MISSING_TOKENS]


def profile_annotations(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    profile = {
        "path": str(path),
        "row_count": len(rows),
        "columns": {},
    }

    for column in fieldnames:
        values = [(row.get(column) or "").strip() for row in rows]
        nonempty = [value for value in values if value and value not in MISSING_TOKENS]
        column_profile = {
            "nonempty_count": len(nonempty),
            "unique_nonempty_count": len(set(nonempty)),
            "top_values": Counter(nonempty).most_common(15),
        }
        if column in DEFAULT_MULTI_LABEL_COLUMNS:
            atomic = []
            for value in nonempty:
                atomic.extend(split_labels(value))
            column_profile["atomic_label_count"] = len(atomic)
            column_profile["atomic_unique_count"] = len(set(atomic))
            column_profile["atomic_top_values"] = Counter(atomic).most_common(20)
        profile["columns"][column] = column_profile

    return profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile annotation columns and label space.")
    parser.add_argument("--annotations", required=True, help="Path to annotation CSV.")
    parser.add_argument("--output", required=False, help="Optional output JSON path.")
    args = parser.parse_args()

    profile = profile_annotations(Path(args.annotations))
    text = json.dumps(profile, indent=2)
    print(text)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
