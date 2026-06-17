#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.io_utils import load_jsonl, write_jsonl  # noqa: E402
from annotation_modeling.weak_supervision import infer_weak_labels  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate weak labels from exported annotation candidates.")
    parser.add_argument("--input", required=True, help="Candidate JSONL export from the application.")
    parser.add_argument("--output", required=True, help="Weak-label JSONL output.")
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    outputs = []
    with_any_signal = 0

    for row in rows:
        weak = infer_weak_labels(row.get("input_text") or "")
        has_signal = bool(weak.labels.get("disease")) or any(weak.labels.get(task) for task in [
            "revised_population", "revised_topic", "revised_outcome", "revised_study_type", "revised_review_type"
        ])
        if has_signal:
            with_any_signal += 1
        outputs.append(
            {
                **row,
                "weak_labels": weak.labels,
                "weak_votes": weak.votes,
                "weak_task_confidences": weak.task_confidences,
                "has_weak_signal": has_signal,
            }
        )

    write_jsonl(args.output, outputs)
    print(json.dumps({"input": args.input, "output": args.output, "processed": len(outputs), "rows_with_signal": with_any_signal}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
